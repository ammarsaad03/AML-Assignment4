"""Train Retinexformer (Cai et al., ICCV 2023) with the OFFICIAL basicsr/train.py and a generated option file.

Base option file (official): LOL-v2-Real -> Options/RetinexFormer_LOL_v2_real.yml (150k it, batch 8, patch 256);
SDSD-indoor -> Options/RetinexFormer_SDSD_indoor.yml (50k it, batch 4, patch 128); UHD-LL (no official config) ->
the LOL-v2-Real file. Kept: network, L1 loss, Adam 2e-4, CosineAnnealingRestartCyclicLR, geometric augmentation, mixup,
batch/patch size, grad clipping. Changed fields only:
  * name, manual_seed 42, data paths (our split; val = our held-out split, official val = the TEST set);
  * SDSD: Dataset_PairedImage on our 960x512 PNGs (official: Dataset_SDSDImage reading the same frames from .npy and
    resizing them to 960x512 on the fly; scripts/prepare_data.py applied that resize once);
  * total_iter = budget (configs/budget.json); the two cosine periods are scaled by budget / official;
  * val_freq = save_checkpoint_freq = total_iter / 20 (20 checkpoints); num_worker_per_gpu 4;
    dataset_enlarge_ratio so that an epoch has >= 1000 iterations (Windows re-spawns loader workers every epoch;
    sampling and iterations are unchanged, see Assignment 2); tensorboard/wandb off; print_freq 100.
basicsr auto-resumes from checkpoints/Retinexformer/<name>/training_states. basicsr saves its best-validation-PSNR
model as best_psnr_*.pth; that file is the one tested.

Usage: python scripts/train_retinexformer.py --dataset LOL-v2-Real [--bench 300 | --trial 400]
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime

import yaml

from common import CKPT, CONFIGS, LOGS, MODELS, ROOT, list_images, split_dir
from train_common import Run, get_budget, time_validation, write_bench

NAME = "Retinexformer"
RF = MODELS / "Retinexformer"
BASE = {"LOL-v2-Real": "RetinexFormer_LOL_v2_real.yml", "SDSD-indoor": "RetinexFormer_SDSD_indoor.yml",
        "UHD-LL": "RetinexFormer_LOL_v2_real.yml"}
N_CKPT = 20


def make_cfg(dataset, total_iter, exp_name, bench=False):
    opt = yaml.safe_load(open(RF / "Options" / BASE[dataset], encoding="utf-8"))
    official = int(opt["train"]["total_iter"])
    tr, va = opt["datasets"]["train"], opt["datasets"]["val"]
    if dataset == "SDSD-indoor":  # same frames, read from our PNGs instead of the .npy files
        for d in (tr, va):
            d["type"] = "Dataset_PairedImage"
            d["filename_tmpl"] = "{}"
            d["io_backend"] = {"type": "disk"}
            for k in ("cache_keys", "cache_data", "train_size", "testing_dir", "padding", "N_frames", "data_type",
                      "GT_size", "use_flip", "use_rot", "color", "batch_size", "n_workers"):
                d.pop(k, None)
        tr["geometric_augs"] = True
    if BASE[dataset] == "RetinexFormer_LOL_v2_real.yml":
        # batch 8 x 256x256 needs 12.5 GB (> 12 GB RTX 3060; Windows then spills to system RAM at ~1.6 s/it).
        # User decision 2026-11-22: keep the official 256x256 patches, batch 4 (9.7 GB, 0.31 s/it); lr unchanged.
        tr["batch_size_per_gpu"] = 4
        tr["mini_batch_sizes"] = [4]
    opt["name"] = exp_name
    opt["manual_seed"] = 42
    tr["dataroot_lq"], tr["dataroot_gt"] = (split_dir(dataset, "train", q).as_posix() for q in ("low", "high"))
    va["dataroot_lq"], va["dataroot_gt"] = (split_dir(dataset, "val", q).as_posix() for q in ("low", "high"))
    tr["num_worker_per_gpu"] = 4
    n_train = len(list_images(split_dir(dataset, "train", "low")))
    tr["dataset_enlarge_ratio"] = max(1, math.ceil(1000 * tr["batch_size_per_gpu"] / n_train))
    sched = opt["train"]["scheduler"]
    factor = total_iter / official
    periods = [max(1, round(p * factor)) for p in sched["periods"]]
    periods[-1] = total_iter - sum(periods[:-1])  # periods must add up to total_iter
    sched["periods"] = periods
    opt["train"]["total_iter"] = total_iter
    every = max(1, total_iter // N_CKPT)
    opt["val"]["val_freq"] = 10 ** 9 if bench else every
    opt["logger"]["save_checkpoint_freq"] = 10 ** 9 if bench else every
    opt["logger"]["print_freq"] = 10 if bench else 100
    opt["logger"]["use_tb_logger"] = False
    if "wandb" in opt["logger"]:
        opt["logger"]["wandb"]["project"] = None
    out = CONFIGS / "retinexformer" / f"{exp_name}.yml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(opt, sort_keys=False), encoding="utf-8")
    return out, official


def run_basicsr(cfg, log_path):
    exp = RF / "experiments"  # basicsr writes to <repo>/experiments -> junction to checkpoints/Retinexformer
    target = CKPT / NAME
    target.mkdir(parents=True, exist_ok=True)
    if not exp.exists():
        subprocess.run(["cmd", "/c", "mklink", "/J", str(exp), str(target)], check=True, capture_output=True)
    env = dict(os.environ, PYTHONPATH=str(RF), TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYTHONUNBUFFERED="1",
               OPENBLAS_NUM_THREADS="1")
    # official train.py through our launcher: persistent loader workers (BasicSR restarts them every epoch)
    cmd = [sys.executable, str(ROOT / "scripts" / "basicsr_launch.py"), "basicsr/train.py", "--opt", str(cfg)]
    lines = []
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(cmd)} =====\n")
        proc = subprocess.Popen(cmd, cwd=RF, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
            lines.append(line)
        code = proc.wait()
    if code:
        raise SystemExit(f"basicsr/train.py exited with code {code}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--trial", type=int, default=0)
    args = ap.parse_args()

    if args.bench:
        exp = f"RetinexFormer_{args.dataset}_bench"
        shutil.rmtree(CKPT / NAME / exp, ignore_errors=True)
        cfg, official = make_cfg(args.dataset, args.bench + 100, exp, bench=True)
        lines = run_basicsr(cfg, LOGS / "bench" / f"{NAME}_{args.dataset}.log")
        stamps = [(int(m.group(2)), datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f"))
                  for l in lines if (m := re.search(r"^(\S+ \S+) INFO: \[.*iter:\s*(\d+),", l))]
        (i0, t0), (i1, t1) = stamps[len(stamps) // 3], stamps[-1]  # skip the first third (warm-up)
        n_train = len(list_images(split_dir(args.dataset, "train", "low")))
        sys.path.insert(0, str(RF))
        from basicsr.models.archs.RetinexFormer_arch import RetinexFormer
        net_opt = {k: v for k, v in yaml.safe_load(open(cfg, encoding="utf-8"))["network_g"].items() if k != "type"}
        net = RetinexFormer(**net_opt).cuda().eval()
        write_bench(NAME, args.dataset, {"unit": "iteration", "s_per_iter": (t1 - t0).total_seconds() / (i1 - i0),
                                         "val_s": time_validation(args.dataset, net),
                                         "official_iters": official, "train_pairs": n_train})
        shutil.rmtree(CKPT / NAME / exp, ignore_errors=True)
        return

    total = args.trial or get_budget(NAME, args.dataset)["iters"]
    run_name = NAME + ("_trial" if args.trial else "")
    exp = f"RetinexFormer_{args.dataset}" + ("_trial" if args.trial else "")
    cfg, official = make_cfg(args.dataset, total, exp)
    run = Run(run_name, args.dataset)
    run.info(f"{NAME} | {args.dataset} | {total} iterations (official {official}) | option file {cfg.name}")
    run_basicsr(cfg, LOGS / "train" / f"{run_name}_{args.dataset}.basicsr.log")

    # record validation history and the best model in our run files
    exp_dir = CKPT / NAME / exp
    best = sorted(exp_dir.glob("best_psnr_*.pth"))
    metric = exp_dir / "metric.csv"
    for row in (metric.read_text(encoding="utf-8").splitlines() if metric.exists() else []):
        m = re.search(r"(\d+),([\d.]+)$", row)
        if m:
            run.row(stage="", step=int(m.group(1)), val_psnr=m.group(2), checkpoint=f"models/net_g_{m.group(1)}.pth")
    if best:
        m = re.search(r"best_psnr_([\d.]+)_(\d+)\.pth", best[-1].name)
        run.state["best"] = {"checkpoint": f"{exp}/{best[-1].name}", "step": int(m.group(2)),
                             "val_psnr": float(m.group(1))}
    run.finish()


if __name__ == "__main__":
    main()
