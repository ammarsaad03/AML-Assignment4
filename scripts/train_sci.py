"""Train SCI, TPAMI 2025 version ("Learning With Self-Calibrator ...", Ma et al.), official training step.

Official (models/SCI/TPAMI/train.py), kept: Network(stage=3) (illumination estimator Ha, Hb and self-calibrator),
unsupervised loss model._loss_Jiaoti (fidelity + smoothness, no ground truth), two Adam optimizers (lr 3e-4,
betas (0.9, 0.999), weight decay 3e-4): Ha is updated on steps with total_step % 10 < 7 (loss1), Hb + calibrator on the
other steps (loss2 + loss3); clip_grad_norm_(5) after optimizer.step() (official order: it has no effect); batch 1;
whole images; MemoryFriendlyLoader without shuffling (official shuffle=False).
Inference = the first illumination block only: r = clamp(x / Ha(x), 0, 1) (official TPAMI test.py, Finetunemodel).
Changed by the protocol: our data paths; seed 42 (official 2); number of epochs = budget (official 3000); UHD-LL only:
random 600x400 crops (a 4K frame does not fit in 12 GB; 600x400 = batch_w x batch_h defined in the official loader);
20 checkpoints with validation PSNR logged. SCI is unsupervised, so the FINAL checkpoint is used (no selection).

Usage: python scripts/train_sci.py --dataset LOL-v2-Real [--bench 300 | --trial 2]
"""
import argparse
import random
import sys

import torch
import torch.nn as nn

from common import MODELS, seed_everything, split_dir
from train_common import Progress, Run, StepTimer, ValSet, checkpoint_steps, get_budget, time_validation, write_bench

sys.path.insert(0, str(MODELS / "SCI" / "TPAMI"))
from model import Network  # noqa: E402
from multi_read_data import MemoryFriendlyLoader  # noqa: E402

NAME = "SCI"
OFFICIAL_EPOCHS = 3000
N_CKPT = 20
CROP_W, CROP_H = 600, 400  # UHD-LL only


class CroppedLoader(MemoryFriendlyLoader):
    """Official loader + random 600x400 crop (used for UHD-LL only)."""

    def __getitem__(self, index):
        low, name = super().__getitem__(index)
        _, h, w = low.shape
        y, x = random.randint(0, h - CROP_H), random.randint(0, w - CROP_W)
        return low[:, y:y + CROP_H, x:x + CROP_W].contiguous(), name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--trial", type=int, default=0)
    args = ap.parse_args()
    seed_everything()
    torch.backends.cudnn.benchmark = True

    cls = CroppedLoader if args.dataset == "UHD-LL" else MemoryFriendlyLoader
    train_set = cls(img_dir=str(split_dir(args.dataset, "train", "low")), task="train")
    loader = torch.utils.data.DataLoader(train_set, batch_size=1, shuffle=False, num_workers=4,
                                         persistent_workers=True, pin_memory=True)
    ipe = len(loader)

    model = Network(stage=3).cuda()
    opt_a = torch.optim.Adam(model.ha.parameters(), lr=3e-4, betas=(0.9, 0.999), weight_decay=3e-4)
    opt_b = torch.optim.Adam(list(model.hb.parameters()) + list(model.calibrate.parameters()), lr=3e-4,
                             betas=(0.9, 0.999), weight_decay=3e-4)
    group_b = list(model.hb.parameters()) + list(model.calibrate.parameters())

    def train_step(x, total_step):
        x = x.cuda(non_blocking=True).requires_grad_(True)
        _, loss1, loss2, loss3 = model._loss_Jiaoti(x)
        if total_step % 10 < 7:
            for p in model.ha.parameters():
                p.requires_grad = True
            for p in group_b:
                p.requires_grad = False
            opt_a.zero_grad()
            loss = loss1
            loss.backward()
            opt_a.step()
        else:
            for p in model.ha.parameters():
                p.requires_grad = False
            for p in group_b:
                p.requires_grad = True
            opt_b.zero_grad()
            loss = loss2 + loss3
            loss.backward()
            opt_b.step()
        nn.utils.clip_grad_norm_(model.parameters(), 5)  # official position (after step)
        return loss.item()

    if args.bench:
        timer, n = StepTimer(), 0
        model.train()
        while n < args.bench + timer.warmup:
            for x, _ in loader:
                n += 1
                train_step(x, n)
                timer.tick()
                if n >= args.bench + timer.warmup:
                    break
        model.eval()
        write_bench(NAME, args.dataset, {"unit": "epoch", "s_per_iter": timer.s_per_iter, "iters_per_epoch": ipe,
                                         "val_s": time_validation(args.dataset, lambda x: model(x)[1][0], multiple=1),
                                         "official_epochs": OFFICIAL_EPOCHS})
        return

    epochs = args.trial or get_budget(NAME, args.dataset)["epochs"]
    run = Run(NAME + ("_trial" if args.trial else ""), args.dataset)
    val = ValSet(args.dataset)
    ckpt_epochs = set(checkpoint_steps(epochs, N_CKPT))
    start, total_step = 0, 0
    res = run.load_resume()
    if res:
        model.load_state_dict(res["model"]); opt_a.load_state_dict(res["opt_a"]); opt_b.load_state_dict(res["opt_b"])
        torch.set_rng_state(res["rng"]); torch.cuda.set_rng_state(res["cuda_rng"]); random.setstate(res["py_rng"])
        start, total_step = res["epoch"], res["total_step"]
        run.info(f"resumed after epoch {start}")
    run.info(f"{NAME} (TPAMI) | {args.dataset} | {len(train_set)} train images | {ipe} it/epoch | {epochs} epochs "
             f"(official {OFFICIAL_EPOCHS}) = {epochs * ipe} iterations | checkpoints after epochs {sorted(ckpt_epochs)}")

    def enhance(x):
        return model(x)[1][0]  # r of the first illumination block = official TPAMI inference

    prog = Progress(run, epochs * ipe, start * ipe, every=500)
    last = None
    for epoch in range(start, epochs):
        model.train()
        losses = []
        for x, _ in loader:
            total_step += 1
            losses.append(train_step(x, total_step))
            prog.step(total_step, losses[-1])
        if epoch + 1 in ckpt_epochs:
            model.eval()
            v = val.evaluate(enhance, multiple=1)
            last = run.checkpoint(total_step, model.state_dict(), v, epoch=epoch + 1, lr="3.000e-04",
                                  train_loss=f"{sum(losses) / len(losses):.5f}", select=False)
            run.save_resume({"model": model.state_dict(), "opt_a": opt_a.state_dict(), "opt_b": opt_b.state_dict(),
                             "epoch": epoch + 1, "total_step": total_step, "rng": torch.get_rng_state(),
                             "cuda_rng": torch.cuda.get_rng_state(), "py_rng": random.getstate()})
    run.finish(final_checkpoint=last)  # unsupervised: the final checkpoint is the one tested


if __name__ == "__main__":
    main()
