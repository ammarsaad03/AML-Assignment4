"""Sanity checks on the saved test outputs (CPU only, reads results/<model>/<dataset>/*.png).

1. Colour cast: for each output vs. its ground truth, the mean gain per RGB channel (mean(out_c) / mean(gt_c)) and the
   shift of the mean CIELAB a* (green-red) and b* (blue-yellow): da, db and their length cast = sqrt(da^2 + db^2). A
   cast of ~5 or more is clearly visible. chroma_ratio = mean CIELAB chroma of the output / of the GT (saturation:
   < 1 washed-out, e.g. R2RNet's near-grey outputs, which a mean shift alone understates). UHD-LL images are reduced 4x for this (the means do not need 4K).
2. Tile seams (UHD-LL, tiled inference of test_models.run_tiled): at every column / row where the tile coverage
   changes, the mean absolute step between the two neighbouring columns (rows), divided by the median step of the
   8 columns (rows) on either side. ~1 = no seam. The same ratio on the ground truth, at the same positions, is the
   control (natural edges that happen to fall there). Every tile edge here is a multiple of 8, i.e. a JPEG 8x8 block
   edge of the UHD-LL images (GT ratio ~2.1, not 1), so the main control is seam_ctrl: the same ratio on the same
   output at the other multiples of 8 away from tile edges. seam_excess_share = share of images with
   seam_out > 1.5 x seam_ctrl.

The low-light input itself is checked too (model "input"), to tell a cast the model adds from one it keeps.
Writes results/output_checks.csv (one row per run) and results/output_checks_per_image.csv.
Usage: python scripts/check_outputs.py [--models ...] [--datasets ...]
"""
import argparse
import csv

import numpy as np
from PIL import Image
from skimage.color import rgb2lab

from common import DATASETS, RESULTS, list_images, split_dir
from test_models import ALL, OVERLAP, tile_for

NB = 8  # neighbour columns / rows on each side for the seam ratio


def load(path, reduce=1):
    im = Image.open(path).convert("RGB")
    if reduce > 1:
        im = im.reduce(reduce)
    return np.asarray(im, dtype=np.float32) / 255.0


def colour(out, gt):
    gain = out.reshape(-1, 3).mean(0) / np.maximum(gt.reshape(-1, 3).mean(0), 1e-6)
    lo, lg = rgb2lab(out), rgb2lab(gt)
    dL, da, db = (lo.reshape(-1, 3).mean(0) - lg.reshape(-1, 3).mean(0)).tolist()
    chroma = float(np.hypot(lo[..., 1], lo[..., 2]).mean() / max(np.hypot(lg[..., 1], lg[..., 2]).mean(), 1e-6))
    return gain.tolist(), dL, da, db, chroma


def edges(n, tile):
    """Indices c where the coverage changes between c-1 and c (same tile grid as test_models.run_tiled)."""
    if n <= tile:
        return []
    step = tile - OVERLAP
    starts = list(range(0, n - tile + 1, step))
    if starts[-1] + tile < n:
        starts.append(n - tile)
    return sorted({s for s in starts if s > 0} | {s + tile for s in starts if s + tile < n})


def control(n, cuts):
    """Control positions: multiples of 8 (JPEG block edges, like every tile edge here) >= 3*NB from any tile edge."""
    return [c for c in range(8 * NB, n - 8 * NB, 8) if all(abs(c - e) >= 3 * NB for e in cuts)]


def seam_ratio(img, cuts, axis):
    """axis=1: vertical seams (columns), axis=0: horizontal seams (rows)."""
    d = np.abs(np.diff(img, axis=axis)).mean(axis=(0, 2) if axis == 1 else (1, 2)) * 255  # d[c-1] = |x[c]-x[c-1]|
    rs = []
    for c in cuts:
        k = c - 1
        nb = np.r_[d[max(k - NB, 0):k], d[k + 1:k + 1 + NB]]
        rs.append(d[k] / max(np.median(nb), 1e-6))
    return rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["input"] + ALL)  # input = the low-light test input (baseline)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    a = ap.parse_args()
    per_img, runs = [], []
    for ds in a.datasets:
        gts = {p.stem: p for p in list_images(split_dir(ds, "test", "high"))}
        uhd = ds == "UHD-LL"
        for model in a.models:
            outs = list_images(split_dir(ds, "test", "low") if model == "input" else RESULTS / model / ds)
            if not outs:
                print(f"{model} {ds}: no outputs, skipped")
                continue
            rows = []
            for p in outs:
                gt_path = gts[p.stem]
                out, gt = load(p, 4 if uhd else 1), load(gt_path, 4 if uhd else 1)
                gain, dL, da, db, chroma = colour(out, gt)
                r = {"model": model, "dataset": ds, "image": p.stem, "gain_R": gain[0], "gain_G": gain[1],
                     "gain_B": gain[2], "dL": dL, "da": da, "db": db, "cast": float(np.hypot(da, db)), "chroma_ratio": chroma}
                if uhd and model != "input":
                    out, gt = load(p), load(gt_path)
                    t = tile_for(model)
                    cx, cy = edges(out.shape[1], t), edges(out.shape[0], t)
                    so = seam_ratio(out, cx, 1) + seam_ratio(out, cy, 0)
                    sg = seam_ratio(gt, cx, 1) + seam_ratio(gt, cy, 0)
                    kx, ky = control(out.shape[1], cx), control(out.shape[0], cy)
                    sc = seam_ratio(out, kx, 1) + seam_ratio(out, ky, 0)
                    r.update(seam_out=float(np.mean(so)), seam_out_max=float(np.max(so)), seam_gt=float(np.mean(sg)),
                             seam_ctrl=float(np.mean(sc)))
                rows.append(r)
            per_img += rows
            m = lambda k: float(np.mean([r[k] for r in rows]))
            s = {"model": model, "dataset": ds, "n": len(rows),
                 **{k: round(m(k), 4) for k in ("gain_R", "gain_G", "gain_B", "dL", "da", "db", "cast", "chroma_ratio")},
                 "cast_ge5_share": round(float(np.mean([r["cast"] >= 5 for r in rows])), 3)}
            if uhd and model != "input":
                s.update(seam_out=round(m("seam_out"), 3), seam_ctrl=round(m("seam_ctrl"), 3), seam_gt=round(m("seam_gt"), 3),
                         seam_excess_share=round(float(np.mean([r["seam_out"] > 1.5 * r["seam_ctrl"] for r in rows])), 3),
                         seam_out_max=round(max(r["seam_out_max"] for r in rows), 3))
            runs.append(s)
            print(s, flush=True)
    for name, data in (("output_checks.csv", runs), ("output_checks_per_image.csv", per_img)):
        keys = list(dict.fromkeys(k for r in data for k in r))
        with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(data)


if __name__ == "__main__":
    main()
