"""Train URetinex-Net++ (Wu et al., IEEE TPAMI 2025) with its four OFFICIAL training scripts, in order.

  1. decom_training.py --img_light low     (official README: 2000 epochs, patch 48, batch 4)
  2. decom_training.py --img_light high    (official README: 300 epochs)
  3. unfolding_training.py                 (unfolding_training.sh: 2000 epochs, patch 48, batch 4, MultiStepLR at
                                            iteration 30000, losses RL2 + RSSIM + RVGG + Ltv, 3 rounds)
  4. adjust_L_training.py                  (fusion_adjust_training.sh: 100 epochs, patch 96, batch 4, weight3 fusion
                                            of rounds 1 2 3, loss rec + grad + spatial, MultiStepLR at 12300/25000/60000)
All arguments are the official ones from the .sh files / README. Changed by the protocol:
  * paths (our split; stage outputs under checkpoints/URetinex-Net++/<dataset>/), --n_cpu 4, --gpu_id 0;
  * epochs per stage = budget: the 4 h are split over the stages in the official proportion of iterations;
  * LR milestones (counted in iterations) keep their relative position: official milestone / official iterations on
    LOL (121 iterations per epoch) x our iterations. The adjustment stage's milestones lie beyond its official run
    (12300 > 100 x 121), so its learning rate stays constant, as in the official run;
  * eval_epoch = epochs / 10 (10 checkpoints per stage); the official validation of stage 4 derives the illumination
    ratio from the ground truth, so it is NOT used for selection. Instead every stage-4 checkpoint is validated on our
    held-out split with a fixed ratio (5), and the ratio of the selected checkpoint is then chosen on the same split
    from RATIOS (the official test.py has no fixed default: ratio=None means "ratio from the ground-truth image");
  * run through scripts/run_official.py (Windows-safe names, torch.load default), so no repo file is edited;
  * UHD-LL: trained on the 960x540 sub-images of our training split (see train_dirs()).

Usage: python scripts/train_uretinex.py --dataset LOL-v2-Real [--bench 150 | --trial 1]
"""
import argparse
import re
import subprocess
import sys
import time

import torch

from common import CKPT, DATA, LOGS, MODELS, ROOT, list_images, seed_everything, split_dir
from train_common import Run, ValSet, time_validation, write_bench

NAME = "URetinex-Net++"
REPO = MODELS / "URetinex-Net-PLUS"
LOL_IPE = 485 // 4  # iterations per epoch of the official LOL training set (milestones were set for it)
STAGES = {  # name: (script, official epochs, patch size)
    "decom_low": ("decom_training.py", 2000, 48),
    "decom_high": ("decom_training.py", 300, 48),
    "unfolding": ("unfolding_training.py", 2000, 48),
    "adjust": ("adjust_L_training.py", 100, 96),
}
UNFOLD_MILESTONES = [30000]
ADJUST_MILESTONES = [12300, 25000, 60000]
RATIOS = [2, 3, 4, 5, 6, 8, 10, 12, 15]
N_CKPT = 10
MAX_RATIO = 20  # adjustment stage: training ratio capped (run_official.cap_adjust_ratio; UHD-LL diverged to NaN on
# near-black patches, 26 Nov; user decision). LOL-v2 was trained before the cap (no divergence there).
MAX_INIT_ATTEMPTS = 3  # unfolding stage: fresh random inits allowed when the illumination net is dead (run_stage)


def train_dirs(ds):
    """UHD-LL: the 960x540 sub-images of our training split (scripts/make_uhd_subimages.py). The official loader ships
    whole images to the GPU for one random patch each, which on 4K JPGs made a step 0.69 s (0.9 % of the official
    schedule in 4 h). Same pixels and pairs, smaller files. Other datasets: our training split as is."""
    if ds == "UHD-LL":
        sub = DATA / "UHD-LL" / "split_train_sub"
        return sub / "low", sub / "high"
    return split_dir(ds, "train", "low"), split_dir(ds, "train", "high")


def stage_args(stage, ds, rd, epochs, eval_epoch, ipe, inputs):
    tr_l, tr_h = train_dirs(ds)
    va_l, va_h = split_dir(ds, "val", "low"), split_dir(ds, "val", "high")
    common = ["--epoch", str(epochs), "--batch_size", "4", "--eval_epoch", str(eval_epoch), "--n_cpu", "4",
              "--patch_low", str(tr_l), "--patch_high", str(tr_h), "--eval_low", str(va_l), "--eval_high", str(va_h)]
    if stage.startswith("decom"):
        return common + ["--size", "48", "--saving_eval_dir", str(rd / "eval_decom") + "/",
                         "--decom_model_dir", str(rd / "decom") + "/", "--img_light", stage.split("_")[1]]
    factor = epochs * ipe / (STAGES[stage][1] * LOL_IPE)
    if stage == "unfolding":
        ms = [str(max(1, round(m * factor))) for m in UNFOLD_MILESTONES]
        return common + ["--R_model", "HalfDnCNNSE", "--gamma", "0.5", "--L_model", "Illumination_Alone",
                         "--lamda", "0.5", "--loss_options", "RL2(1.0)-RSSIM(1.0)-RVGG(1.0)-Ltv(20)", "--round", "3",
                         "--init", "normal", "--size", "48", "--lr", "1e-4", "--write_imgs", "10",
                         "--l_R_l2", "1.0", "--l_R_vgg", "1.0", "--l_R_ssim", "1.0", "--l_Ltv", "20",
                         "--l_Pconstraint", "1", "--l_Qconstraint", "1", "--Loffset", "0.05", "--Roffset", "0.05",
                         "--milestones", *ms, "--freeze_decom", "--second_stage", "False",
                         "--Decom_model_low_path", str(inputs["decom_low"]),
                         "--Decom_model_high_path", str(inputs["decom_high"]),
                         "--unfolding_model_dir", str(rd / "unfolding") + "/",
                         "--saving_eval_dir", str(rd / "eval_unfolding") + "/", "--log_dir", str(rd / "log"),
                         "--gpu_id", "0", "--pretrain_unfolding_model_path", ""]
    ms = [str(max(1, round(m * factor))) for m in ADJUST_MILESTONES]
    return common + ["--size", "96", "--fusion_model", "weight3", "--A_model", "naive", "--fusion_layers", "1", "2",
                     "3", "--gpu_id", "0", "--adjust_L_loss", "rec-grad-spatial", "--l_grad", "1", "--l_spa", "10",
                     "--saving_eval_dir", str(rd / "eval_adjust"), "--adjust_model_dir", str(rd / "adjust") + "/",
                     "--milestones", *ms, "--min_ratio", "1",
                     "--pretrain_unfolding_model_path", str(inputs["unfolding"]),
                     "--Decom_model_low_path", str(inputs["decom_low"]),
                     "--Decom_model_high_path", str(inputs["decom_high"])]


def stage_output(stage, rd):
    """Final checkpoint written by the official script of `stage` (None if absent)."""
    pats = {"decom_low": "decom/low/decom_model.pth", "decom_high": "decom/high/decom_model.pth",
            "unfolding": "unfolding/*one_step_model.pth", "adjust": "adjust/*.pth"}
    hits = sorted(rd.glob(pats[stage]))
    hits = [h for h in hits if not re.search(r"ep\d+(\.pth)?$", h.name)]
    return hits[0] if hits else None


DEAD_L = re.compile(r"^Train: Epoch (\d+): (\d+)/(\d+) .*L_tv_loss : ([0-9.]+)")


def run_stage(script, args, log_path, stop_after=None, dead_l_check=False):
    """Run an official script through run_official.py; returns (exit code, timestamps of its per-iteration lines,
    dead flag). dead_l_check (unfolding stage): the illumination net Illumination_Alone ends in a plain ReLU and the
    official scripts set no seed, so a random init can leave its output at 0 for every pixel (dead ReLU: zero
    gradient, L never recovers; seen on SDSD-indoor, 25 Nov). The printed losses are epoch running means, so an
    L_tv_loss of exactly 0 at the last iteration of an epoch means L was 0 everywhere for the whole epoch; the
    stage is then stopped and dead=True is returned."""
    cmd = [sys.executable, str(ROOT / "scripts" / "run_official.py"), str(REPO / script)] + args
    stamps, dead = [], False
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)} =====\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", bufsize=1, env={**__import__("os").environ, "PYTHONUNBUFFERED": "1",
                                     **({"URETINEX_MAX_RATIO": str(MAX_RATIO)} if script == "adjust_L_training.py" else {})})
        for line in proc.stdout:
            log.write(line)
            if line.startswith("Train: Epoch"):
                stamps.append(time.perf_counter())
                if stop_after and len(stamps) >= stop_after:
                    proc.kill()
                    break
                m = DEAD_L.match(line) if dead_l_check else None
                if m and int(m.group(2)) == int(m.group(3)) - 1 and float(m.group(4)) == 0.0:
                    log.write(f"[train_uretinex] epoch {m.group(1)}: L_tv_loss = 0 over the whole epoch -> "
                              f"illumination net dead (L = 0), stage stopped\n")
                    proc.kill()
                    dead = True
                    break
            elif "Evaling" in line or "saving to" in line or "Error" in line or "Traceback" in line or "ratio cap" in line:
                sys.stdout.write(line)
        code = proc.wait()
    return code, stamps, dead


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--bench", type=int, default=0, help="time N steps of every stage and exit")
    ap.add_argument("--trial", type=int, default=0, help="test run with N epochs per stage")
    args = ap.parse_args()
    seed_everything()
    ds = args.dataset
    n_train = len(list_images(train_dirs(ds)[0]))
    ipe = n_train // 4  # drop_last=True in the official loaders

    if args.bench:
        rd = CKPT / NAME / "_bench" / ds
        pre = REPO / "pretrained_model"  # official weights, ONLY to give stages 3-4 inputs for timing
        inputs = {"decom_low": pre / "decom/decom_low_light.pth", "decom_high": pre / "decom/decom_high_light.pth",
                  "unfolding": pre / "unfolding/unfolding_model.pth"}
        times = {}
        for stage, (script, off, _) in STAGES.items():
            code, st, _ = run_stage(script, stage_args(stage, ds, rd, 1, 10 ** 6, ipe, inputs),
                                 LOGS / "bench" / f"{NAME}_{ds}.log", stop_after=args.bench + 10)
            steady = st[10:]
            times[stage] = (steady[-1] - steady[0]) / (len(steady) - 1)
            print(f"{stage}: {times[stage]:.3f} s/it")
        import shutil
        shutil.rmtree(CKPT / NAME / "_bench", ignore_errors=True)
        from uretinex_infer import URetinexEnhancer
        enh = URetinexEnhancer(inputs["unfolding"], pre / "fusion_enhance/fusion.pth", ratio=5,
                               decom_paths=(inputs["decom_low"], inputs["decom_high"])).cuda().eval()
        write_bench(NAME, ds, {"unit": "epoch_per_stage", "s_per_iter_stage": times, "iters_per_epoch": ipe,
                               "val_s": time_validation(ds, enh),
                               "official_epochs": {s: v[1] for s, v in STAGES.items()}})
        return

    from train_common import get_budget
    epochs = ({s: args.trial for s in STAGES} if args.trial else get_budget(NAME, ds)["epochs"])
    run_name = NAME + ("_trial" if args.trial else "")
    rd = CKPT / run_name / ds
    run = Run(run_name, ds)
    run.info(f"{NAME} | {ds} | {n_train} train pairs | {ipe} it/epoch | epochs per stage {epochs} "
             f"(official { {s: v[1] for s, v in STAGES.items()} })")
    inputs = {}
    for stage, (script, off, _) in STAGES.items():
        done = stage_output(stage, rd)
        if done is not None and torch.load(done, map_location="cpu", weights_only=False)["epoch"] >= epochs[stage]:
            run.info(f"stage {stage}: already finished ({done.name}), skipped")
        else:
            e = epochs[stage]
            run.info(f"stage {stage}: {e} epochs = {e * ipe} iterations, checkpoint every {max(1, e // N_CKPT)} epoch(s)")
            for attempt in range(1, MAX_INIT_ATTEMPTS + 1):
                code, _, dead = run_stage(script, stage_args(stage, ds, rd, e, max(1, e // N_CKPT), ipe, inputs),
                                          LOGS / "train" / f"{run_name}_{ds}.official.log",
                                          dead_l_check=(stage == "unfolding"))
                if not dead:
                    break
                bad = rd / f"_dead_L_{stage}_attempt{attempt}"
                if (rd / stage).exists():
                    (rd / stage).rename(bad)
                run.info(f"stage {stage}: attempt {attempt} stopped, illumination net dead at init (L = 0, "
                         f"L_tv = 0 over a whole epoch); restarted with a fresh random init"
                         + (f" (partial outputs moved to {bad.name})" if bad.exists() else ""))
            else:
                raise SystemExit(f"stage {stage}: illumination net dead in all {MAX_INIT_ATTEMPTS} inits")
            done = stage_output(stage, rd)
            if code or done is None:
                raise SystemExit(f"stage {stage} failed (exit code {code}), see logs/train/{run_name}_{ds}.official.log")
            run.row(stage=stage, step=e * ipe, epoch=e, checkpoint=str(done.relative_to(rd)))
            run.state["stages_done"] = sorted(set(run.state.get("stages_done", [])) | {stage})
            run.save_state()
        inputs[stage] = done

    # selection on our validation split with a fixed ratio (see docstring)
    from uretinex_infer import URetinexEnhancer
    val = ValSet(ds)
    cands = sorted((p for p in (rd / "adjust").glob("*ep*.pth")), key=lambda p: int(re.search(r"ep(\d+)", p.name).group(1)))
    cands.append(inputs["adjust"])
    best = None
    for ck in cands:
        ep = int(re.search(r"ep(\d+)", ck.name).group(1)) if re.search(r"ep(\d+)", ck.name) else epochs["adjust"]
        enh = URetinexEnhancer(inputs["unfolding"], ck, ratio=5).cuda().eval()
        p, s = val.evaluate(enh)
        run.row(stage="adjust_val_ratio5", step=ep * ipe, epoch=ep, val_psnr=f"{p:.4f}", val_ssim=f"{s:.4f}",
                checkpoint=str(ck.relative_to(rd)))
        run.info(f"adjust {ck.name}: val PSNR {p:.3f} SSIM {s:.4f} (ratio 5)")
        if best is None or p > best["val_psnr"]:
            best = {"checkpoint": str(ck.relative_to(rd)), "unfolding": str(inputs["unfolding"].relative_to(rd)),
                    "stage": "adjust", "step": ep * ipe, "val_psnr": p, "val_ssim": s, "ratio": 5}
        del enh
        torch.cuda.empty_cache()
    for r in RATIOS:
        enh = URetinexEnhancer(inputs["unfolding"], rd / best["checkpoint"], ratio=r).cuda().eval()
        p, s = val.evaluate(enh)
        run.row(stage=f"ratio_{r}", step=best["step"], val_psnr=f"{p:.4f}", val_ssim=f"{s:.4f}", checkpoint=best["checkpoint"])
        run.info(f"ratio {r}: val PSNR {p:.3f} SSIM {s:.4f}")
        if p > best["val_psnr"]:
            best.update(val_psnr=p, val_ssim=s, ratio=r)
        del enh
        torch.cuda.empty_cache()
    run.state["best"] = best
    run.finish()


if __name__ == "__main__":
    main()
