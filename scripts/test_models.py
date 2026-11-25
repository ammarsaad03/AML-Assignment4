"""Test the trained models on the official test sets (docs/protocol.md section 4) and score them.

For every (model, dataset): load the selected checkpoint (best validation PSNR; SCI: final checkpoint), enhance every
test image, save it as 8-bit PNG in results/<model>/<dataset>/, and score it with eval/metrics.py (PSNR, SSIM, LPIPS;
no GT-mean correction, no self-ensemble, no test-time tuning).
  * LOL-v2-Real (600x400), SDSD-indoor (960x512): the whole image in one pass (reflect-padded to a multiple of 16 and
    cropped back).
  * UHD-LL (3840x2160): the same tiled inference for every model: 1024x1024 tiles, 128 px overlap, outputs averaged
    in the overlaps. Exception (memory, user decision 2026-11-23): R2RNet uses 768x768 tiles (1024 needs 12.3 GB).
Also records the GPU time per image. Results: results/<model>_<dataset>_metrics.csv, results/test_summary.csv.

Usage: python scripts/test_models.py [--models ...] [--datasets ...] [--trial]
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import (CKPT, CONFIGS, DATASETS, MODELS, RESULTS, list_images, load_rgb01, metrics_module, save_rgb01,
                    split_dir, use_repo)
from train_common import pad_to

evaluate_folder = metrics_module().evaluate_folder

TILE, OVERLAP = 1024, 128
ALL = ["Retinexformer", "SCI", "URetinex-Net++", "HVI-CIDNet", "R2RNet", "LYT-Net"]


def _path(sub):
    use_repo(MODELS / sub)


def load_model(model, dataset, run):
    """Returns (enhance_fn, description of the checkpoint)."""
    rd = CKPT / run / dataset
    state = json.loads((rd / "run_state.json").read_text(encoding="utf-8"))
    if not state.get("done"):
        raise SystemExit(f"{run} / {dataset} has not finished training")
    # paths written on Windows may use backslashes; normalise so the states also load on Linux
    best = {k: v.replace("\\", "/") if isinstance(v, str) else v for k, v in state["best"].items()}
    if model == "LYT-Net":
        _path("LYT-Net/PyTorch")
        from model import LYT
        net = LYT()
        net.load_state_dict(torch.load(rd / best["checkpoint"], map_location="cpu"))
        net = net.cuda().eval()
        return net, best["checkpoint"]
    if model == "SCI":
        _path("SCI/TPAMI")
        from model import Network
        net = Network(stage=3)
        net.load_state_dict(torch.load(rd / state["final"], map_location="cpu"))
        net = net.cuda().eval()
        return (lambda x: net(x)[1][0]), state["final"]
    if model == "HVI-CIDNet":
        _path("HVI-CIDNet")
        from net.CIDNet import CIDNet
        net = CIDNet()
        net.load_state_dict(torch.load(rd / best["checkpoint"], map_location="cpu"))
        net = net.cuda().eval()  # trans.gated / gated2 stay False: no test-time scaling
        return net, best["checkpoint"]
    if model == "R2RNet":
        _path("R2RNet")
        from train_r2rnet import enhance_fn, import_r2rnet
        cwd = os.getcwd()
        M = import_r2rnet(rd)
        os.chdir(cwd)
        net = M.R2RNet().cuda()
        for sub, key in (("DecomNet", "decom"), ("DenoiseNet", "denoise"), ("RelightNet", "checkpoint")):
            getattr(net, sub).load_state_dict(torch.load(rd / best[key], map_location="cpu"))
        return enhance_fn(net), f"{best['decom']} + {best['denoise']} + {best['checkpoint']}"
    if model == "URetinex-Net++":
        from uretinex_infer import URetinexEnhancer
        net = URetinexEnhancer(rd / best["unfolding"], rd / best["checkpoint"], ratio=best["ratio"]).cuda().eval()
        return net, f"{best['checkpoint']} (ratio {best['ratio']})"
    if model == "Retinexformer":
        import yaml
        _path("Retinexformer")
        from basicsr.models.archs.RetinexFormer_arch import RetinexFormer
        exp = best["checkpoint"].split("/")[0]
        opt = yaml.safe_load(open(CONFIGS / "retinexformer" / f"{exp}.yml", encoding="utf-8"))
        net = RetinexFormer(**{k: v for k, v in opt["network_g"].items() if k != "type"})
        sd = torch.load(CKPT / "Retinexformer" / best["checkpoint"], map_location="cpu")
        net.load_state_dict(sd.get("params", sd))
        net = net.cuda().eval()
        return net, best["checkpoint"]
    raise ValueError(model)


@torch.no_grad()
def run_whole(fn, x):
    xp, (h, w) = pad_to(x, 16)
    return fn(xp)[..., :h, :w]


def tile_for(model):
    """R2RNet does not fit a 1024x1024 tile in 12 GB (12.3 GB) -> 768 (user decision, train_r2rnet.UHD_TILE)."""
    return 768 if model == "R2RNet" else TILE


@torch.no_grad()
def run_tiled(fn, x, tile=TILE):
    TILE = tile
    _, _, H, W = x.shape
    step = TILE - OVERLAP
    ys = list(range(0, max(H - TILE, 0) + 1, step))
    xs = list(range(0, max(W - TILE, 0) + 1, step))
    if ys[-1] + TILE < H:
        ys.append(H - TILE)
    if xs[-1] + TILE < W:
        xs.append(W - TILE)
    out = torch.zeros_like(x)
    cnt = torch.zeros_like(x[:, :1])
    for y in ys:
        for xx in xs:
            tile = x[..., y:y + TILE, xx:xx + TILE]
            out[..., y:y + TILE, xx:xx + TILE] += run_whole(fn, tile).clamp(0, 1)
            cnt[..., y:y + TILE, xx:xx + TILE] += 1
    return out / cnt


def finish_training(models, datasets):
    """Before testing, run the training queue for every requested run that is not done (e.g. a run reset for a
    re-run while the queue was busy elsewhere: URetinex-Net++ / SDSD-indoor, 25 Nov). run_queue.py skips finished
    runs, so this costs nothing when all are done; it runs on its own, so testing never shares the GPU."""
    import subprocess

    def done(m, d):
        f = CKPT / m / d / "run_state.json"
        return f.exists() and json.loads(f.read_text(encoding="utf-8")).get("done", False)

    todo = [(m, d) for d in datasets for m in models if not done(m, d)]
    if not todo:
        return
    print(f"unfinished training runs, finishing them first: {todo}", flush=True)
    for m, d in todo:
        subprocess.run([sys.executable, str(Path(__file__).with_name("run_queue.py")), "--datasets", d, "--models", m])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=ALL)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--trial", action="store_true", help="test the *_trial runs")
    ap.add_argument("--no-finish", action="store_true", help="do not first finish unfinished training runs")
    args = ap.parse_args()
    if not args.trial and not args.no_finish:
        finish_training(args.models, args.datasets)
    summary_path = RESULTS / ("test_summary_trial.csv" if args.trial else "test_summary.csv")
    rows = list(csv.DictReader(open(summary_path, encoding="utf-8"))) if summary_path.exists() else []
    for model in args.models:
        for ds in args.datasets:
            run = model + ("_trial" if args.trial else "")
            try:
                fn, ck = load_model(model, ds, run)
            except (SystemExit, FileNotFoundError) as e:  # unfinished/failed training: test the others
                print(f"SKIPPED {model} / {ds}: {e}", flush=True)
                continue
            out_dir = RESULTS / run / ds
            out_dir.mkdir(parents=True, exist_ok=True)
            times = []
            for p in list_images(split_dir(ds, "test", "low")):
                x = load_rgb01(p).cuda()
                torch.cuda.synchronize()
                t = time.perf_counter()
                y = run_tiled(fn, x, tile_for(model)) if ds == "UHD-LL" else run_whole(fn, x)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
                save_rgb01(y, out_dir / f"{p.stem}.png")
            _, means = evaluate_folder(out_dir, split_dir(ds, "test", "high"), RESULTS / f"{run}_{ds}_metrics.csv")
            row = {"model": model, "dataset": ds, "checkpoint": ck, "n": len(times), **{k: f"{v:.4f}" for k, v in means.items()},
                   "s_per_image": f"{np.mean(times[1:] if len(times) > 1 else times):.4f}"}
            rows = [r for r in rows if not (r["model"] == model and r["dataset"] == ds)] + [row]
            print(f"{model:15s} {ds:12s} PSNR {means['psnr']:.3f} SSIM {means['ssim']:.4f} LPIPS {means['lpips']:.4f} | "
                  f"{row['s_per_image']} s/img | {ck}", flush=True)
            del fn
            torch.cuda.empty_cache()
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "checkpoint", "n", "psnr", "ssim", "lpips", "s_per_image"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
