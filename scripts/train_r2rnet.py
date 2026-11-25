"""Train R2RNet (Hai et al., JVCIR 2023) on one dataset with its OFFICIAL R2RNet.train() method (3 phases).

Official (models/R2RNet/train.py + model.py), kept: the three phases Decom -> Denoise -> Relight, each trained by
R2RNet.train() (its own patch sampling: batch 4, patch 96, flips/rotations; its own losses incl. the VGG16 perceptual
and frequency losses; Adam betas (0.9, 0.999), weight decay 1e-4, lr 1e-4 divided by 10 after half of the epochs
(official: 20 epochs, /10 from epoch 10)); checkpoints written by its own save() as <phase>/<iteration>.tar, which its
own load() uses to resume (weights only: the official code does not save optimizer states).
Changed by the protocol / compatibility, all in this script:
  * data: our split as file lists (official: LSRW Huawei/Nikon *.jpg folders); seed 42;
  * epochs per phase = budget (official 20, the same number for each phase), lr drop at half of them;
  * load_vgg16 is cached: the official compute_vgg_loss reloads the 59 MB VGG16 file from disk on every call (3x per
    step). Same frozen weights, same loss values, only faster;
  * evaluation: the official evaluate() crashes in the Decom phase (R and I concatenated vs the ground truth); it is
    replaced by our validation (PSNR/SSIM of the full Decom->Denoise->Relight output on our held-out split), run in the
    Relight phase only (earlier phases have an untrained relight network); best validation PSNR is selected;
  * the earlier phases' final weights are loaded before each phase, so a restarted run continues correctly (the
    official script relies on the networks still being in memory);
  * output saved as PNG at test time (the official predict() writes lossy JPG).
Kept and reported as official behaviour: the training list "shuffle" works on a copy (order never changes); every step
computes all three phases' losses.

Usage: python scripts/train_r2rnet.py --dataset LOL-v2-Real [--bench 100 | --trial 2]
"""
import argparse
import functools
import os
import sys
import time

import numpy as np
import torch

from common import CKPT, MODELS, SEED, list_images, seed_everything, split_dir
from train_common import Run, ValSet, checkpoint_steps, get_budget, time_validation, write_bench

REPO = MODELS / "R2RNet"
NAME = "R2RNet"
PHASES = ["Decom", "Denoise", "Relight"]
OFFICIAL_EPOCHS = 20
N_CKPT = 10  # per phase
BATCH, PATCH = 4, 96
# UHD-LL: one 1024x1024 tile needs 12.3 GB in R2RNet's forward (> 12 GB RTX 3060; Windows spills into shared memory,
# ~43 s per tile). Decision (user, 2026-11-23): R2RNet only uses 768x768 tiles at test time, and validates on the central
# 768x768 region of our 1024x1024 validation crops. The other five models keep 1024 tiles.
UHD_TILE = 768


def central_crop(val, size):
    """Central size x size region of every validation pair (in place)."""
    def c(a):
        h, w = a.shape[:2]
        y, x = (h - size) // 2, (w - size) // 2
        return a[y:y + size, x:x + size]
    val.low = [c(a) for a in val.low]
    val.high = [c(a) for a in val.high]
    return val


def import_r2rnet(workdir):
    """Import the official model.py with cwd = workdir (its module-level SummaryWriter('./runs') writes there)."""
    os.makedirs(workdir, exist_ok=True)
    os.chdir(workdir)
    sys.path.insert(0, str(REPO))
    import model as M
    load = M.load_vgg16

    @functools.lru_cache(maxsize=None)
    def cached(model_dir):
        return load(str(REPO / "model"))  # official file models/R2RNet/model/vgg16.weight

    M.load_vgg16 = cached
    return M


def enhance_fn(net):
    def f(x):  # official inference path (forward() without the losses)
        R_low, I_low = net.DecomNet(x)
        denoise_R = net.DenoiseNet(I_low, R_low)
        I_delta = net.RelightNet(I_low, denoise_R)
        return denoise_R * torch.cat((I_delta, I_delta, I_delta), dim=1)
    return f


def free_training_graph(net):
    """The official forward() stores the last step's losses as attributes (self.loss_Decom, self.loss_Denoise, ...); the
    losses of the phases not being trained are never backpropagated, so their whole autograd graphs (several GB of
    activations) stay on the GPU. Validation in the same process then exceeds the 12 GB and Windows falls back to slow
    shared memory (47 min instead of ~4 min for one SDSD validation pass). Dropping them changes no weights."""
    for k, v in list(vars(net).items()):
        if torch.is_tensor(v):
            delattr(net, k)
    torch.cuda.empty_cache()


# Decom collapse (found 2026-11-25): the official Decom loss (reconstruction + mutual reconstruction + VGG) has no
# reflectance-consistency or smoothness term (RetinexNet, whose code R2RNet builds on, has both), so for some random
# inits the sigmoid reflectance of the LOW image saturates at R = 1 within 2-4 epochs: I (1 channel) then carries the
# whole image, the sigmoid gradient vanishes, and every output is grey. Seed test on LOL-v2 (3 epochs): 2 of 4 seeds
# collapsed (100 % of pixels saturated), 2 stayed healthy (0 %, mean R ~0.5). Both first LOL-v2/SDSD runs collapsed.
# Rule (as for HVI-CIDNet's collapse): at every Decom checkpoint, if R_low > 0.99 on more than DECOM_SAT_MAX of the
# val pixels, or R_low is spatially constant (std < R_STD_MIN), the attempt is stopped and Decom restarts from a fresh
# init with a new seed. Collapsed LOL-v2 run: Decom/318 sat 0 %, R std 0.32; Decom/636 sat 100 %, R std 0.000.
DECOM_SAT_MAX = 0.5
MAX_DECOM_ATTEMPTS = 8


class DecomCollapsed(Exception):
    def __init__(self, epoch, sat, r_std):
        super().__init__(f"Decom collapsed at epoch {epoch} ({sat:.0%} saturated, R std {r_std:.3f})")
        self.epoch, self.sat, self.r_std = epoch, sat, r_std


R_STD_MIN = 0.05  # a (nearly) constant R (e.g. the R = 0.5 start plateau) carries no reflectance -> grey output
# CPU seed test 2026-11-25 (LOL-v2, 3 epochs): seed 1042 stayed flat (R std 0.038 -> 0.022), seed 2042 saturated at
# epoch 3; healthy seed-42 Decom/318 had R std 0.31. A failed attempt only costs its Decom epochs, so more attempts.


@torch.no_grad()
def decom_saturation(net, val, n=8):
    """(share of val pixels whose low-light reflectance is saturated (all channels > 0.99), mean std of R_low)."""
    idx = np.linspace(0, len(val.low) - 1, min(n, len(val.low))).astype(int)
    fracs, stds = [], []
    for i in idx:
        x = torch.from_numpy(val.low[i]).permute(2, 0, 1)[None].float().div(255).cuda()
        R, _ = net.DecomNet(x)
        fracs.append((R.min(1)[0] > 0.99).float().mean().item())
        stds.append(R.std().item())
    return float(np.mean(fracs)), float(np.mean(stds))


def final_ckpt(phase_dir):
    files = sorted((p for p in phase_dir.glob("*.tar")), key=lambda p: int(p.stem)) if phase_dir.exists() else []
    return files[-1] if files else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--bench", type=int, default=0, help="time N steps per phase and exit")
    ap.add_argument("--trial", type=int, default=0, help="test run with N epochs per phase")
    args = ap.parse_args()
    seed_everything()
    run_name = NAME + ("_trial" if args.trial else "")
    run_dir = CKPT / run_name / args.dataset
    M = import_r2rnet(run_dir)
    net = M.R2RNet().cuda()

    low = [str(p) for p in list_images(split_dir(args.dataset, "train", "low"))]
    high = [str(p) for p in list_images(split_dir(args.dataset, "train", "high"))]
    ipe = len(low) // BATCH

    if args.bench:
        M.R2RNet.evaluate = lambda self, *a, **k: None
        M.R2RNet.save = lambda self, *a, **k: None
        times = {}
        for phase in PHASES:
            n = args.bench * BATCH
            net.train(low[:BATCH * 5], high[:BATCH * 5], [], [], batch_size=BATCH, patch_size=PATCH, epoch=1,
                      lr=1e-4 * np.ones(1), vis_dir="", ckpt_dir=str(run_dir / "_bench"), eval_every_epoch=1,
                      train_phase=phase)  # warm-up (5 steps)
            torch.cuda.synchronize(); t = time.perf_counter()
            net.train(low[:n], high[:n], [], [], batch_size=BATCH, patch_size=PATCH, epoch=1, lr=1e-4 * np.ones(1),
                      vis_dir="", ckpt_dir=str(run_dir / "_bench"), eval_every_epoch=1, train_phase=phase)
            torch.cuda.synchronize()
            times[phase] = (time.perf_counter() - t) / args.bench
        free_training_graph(net)
        write_bench(NAME, args.dataset, {"unit": "epoch_per_phase", "s_per_iter_phase": times,
                                         "val_s": time_validation(args.dataset, enhance_fn(net)),
                                         "s_per_iter": float(np.mean(list(times.values()))), "iters_per_epoch": ipe,
                                         "official_epochs": OFFICIAL_EPOCHS})
        return

    epochs = args.trial or get_budget(NAME, args.dataset)["epochs"]
    run = Run(run_name, args.dataset)
    val = ValSet(args.dataset)
    if args.dataset == "UHD-LL":
        central_crop(val, UHD_TILE)
    every = max(1, epochs // N_CKPT)
    lr = 1e-4 * np.ones(epochs)
    lr[epochs // 2:] = lr[0] / 10.0  # official: lr[10:] = lr[0] / 10 for 20 epochs
    run.info(f"{NAME} | {args.dataset} | {len(low)} train pairs | {ipe} it/epoch | {epochs} epochs per phase "
             f"(official {OFFICIAL_EPOCHS}) | lr drop after epoch {epochs // 2} | checkpoint every {every} epoch(s)")

    for phase in PHASES:
        # weights of the phases already trained (needed when the run restarts in a later phase)
        for prev in PHASES[:PHASES.index(phase)]:
            ck = final_ckpt(run_dir / prev)
            getattr(net, prev + "Net").load_state_dict(torch.load(ck, map_location="cpu"))
            run.info(f"{phase}: loaded {prev} weights {ck.name}")

        def evaluate(self, epoch_num, eval_low, eval_high, vis_dir, train_phase, _phase=phase):
            # official hook after each save(): only logged here; validation runs after training (below), so a crash
            # between saving and validating can never leave a checkpoint unvalidated
            step = epoch_num * ipe
            run.row(stage=_phase, step=step, epoch=epoch_num, lr=f"{self.lr:.3e}", checkpoint=f"{_phase}/{step}.tar")
            run.save_state()
            run.info(f"{_phase} epoch {epoch_num}/{epochs} | checkpoint {_phase}/{step}.tar")
            if _phase == "Decom":
                sat, r_std = decom_saturation(self, val)
                run.info(f"Decom epoch {epoch_num}: low-light reflectance saturated (R > 0.99) on {sat:.0%} of val "
                         f"pixels, R std {r_std:.3f}")
                if sat > DECOM_SAT_MAX or r_std < R_STD_MIN:
                    raise DecomCollapsed(epoch_num, sat, r_std)

        M.R2RNet.evaluate = evaluate
        done = final_ckpt(run_dir / phase)
        if done is not None and int(done.stem) >= epochs * ipe:
            getattr(net, phase + "Net").load_state_dict(torch.load(done, map_location="cpu"))
            run.info(f"--- phase {phase} already finished ({done.name}), skipped")
            continue
        run.info(f"--- phase {phase}")
        attempt = run.state.get("decom_attempt", 1)
        while True:
            try:
                net.train(low, high, [], [], batch_size=BATCH, patch_size=PATCH, epoch=epochs, lr=lr, vis_dir="",
                          ckpt_dir=str(run_dir), eval_every_epoch=every, train_phase=phase)
                break
            except DecomCollapsed as e:
                bad = run_dir / f"_collapsed_Decom_attempt{attempt}"
                (run_dir / "Decom").rename(bad)
                run.info(f"Decom attempt {attempt} (seed {SEED + 1000 * (attempt - 1)}) COLLAPSED at epoch {e.epoch}: "
                         f"R_low saturated on {e.sat:.0%} of val pixels, R std {e.r_std:.3f} (no reflectance, "
                         f"colour lost); moved to {bad.name}")
                if attempt >= MAX_DECOM_ATTEMPTS:
                    raise SystemExit(f"R2RNet Decom collapsed in all {MAX_DECOM_ATTEMPTS} attempts")
                attempt += 1
                run.state["decom_attempt"] = attempt
                run.save_state()
                del net
                torch.cuda.empty_cache()
                seed_everything(SEED + 1000 * (attempt - 1))
                net = M.R2RNet().cuda()
                run.info(f"Decom attempt {attempt}: fresh init with seed {SEED + 1000 * (attempt - 1)}")
        if epochs % every:  # make sure the last epoch is checkpointed and validated
            net.save(epochs * ipe, str(run_dir))
            evaluate(net, epochs, [], [], "", phase)
        run.state["stages_done"] = sorted(set(run.state.get("stages_done", [])) | {phase})
        run.save_state()

    # validation of every Relight checkpoint (full Decom -> Denoise -> Relight output), best PSNR selected
    best = None
    free_training_graph(net)
    for ck in sorted((run_dir / "Relight").glob("*.tar"), key=lambda p: int(p.stem)):
        net.RelightNet.load_state_dict(torch.load(ck, map_location="cpu"))
        # no .eval(): R2RNet.train() shadows nn.Module.train(); its networks have no mode-dependent layers
        with torch.no_grad():
            p, s = val.evaluate(enhance_fn(net))
        step = int(ck.stem)
        run.row(stage="Relight_val", step=step, epoch=step // ipe, val_psnr=f"{p:.4f}", val_ssim=f"{s:.4f}",
                checkpoint=f"Relight/{ck.name}")
        run.info(f"Relight/{ck.name}: val PSNR {p:.3f} SSIM {s:.4f}")
        if best is None or p > best["val_psnr"]:
            best = {"checkpoint": f"Relight/{ck.name}", "decom": f"Decom/{final_ckpt(run_dir / 'Decom').name}",
                    "denoise": f"Denoise/{final_ckpt(run_dir / 'Denoise').name}", "stage": "Relight", "step": step,
                    "val_psnr": p, "val_ssim": s}
    run.state["best"] = best
    run.finish()


if __name__ == "__main__":
    main()
