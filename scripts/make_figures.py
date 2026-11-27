"""Figures and tables of the report (CPU only; reads results/ and logs/train/, writes results/figures/).

Charts (300 dpi PNG): test metrics, accuracy-vs-cost, validation curves, colour cast.
Image figures: per dataset, two test scenes x (input, the 6 models, ground truth); per model, one scene per dataset x
(input, output, ground truth); one tile-seam crop. Scenes are not hand-picked: per dataset, the test images are ranked
by their mean PSNR over the 6 models and the images at the 40th and 60th percentile are taken (SDSD-indoor: the second
one from another scene), i.e. typical cases, neither the easiest nor the hardest.

Usage: python scripts/make_figures.py
"""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

from common import DATASETS, LOGS, RESULTS, list_images, split_dir
from test_models import ALL

OUT = RESULTS / "figures"
DPI = 300
PAGE_W = 6.5  # inches, Word A4/Letter text width
# Categorical palette (dataviz reference, slots 1-6 in fixed order; one colour per model in every chart)
COL = dict(zip(ALL, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
INPUT_COL = "#9a9996"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def legend_top(fig, models=ALL, extra=()):
    handles = [Line2D([], [], color=c, marker="s", ls="", ms=7, label=n) for n, c in extra]
    handles += [Line2D([], [], color=COL[m], marker="s", ls="", ms=7, label=m) for m in models]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), fontsize=7.5,
               handletextpad=0.3, columnspacing=1.0)


# ----------------------------------------------------------------------------------------------------------- charts
def test_metrics():
    rows = {(r["model"], r["dataset"]): r for r in read_csv(RESULTS / "test_summary.csv")}
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.3))
    w = 0.13
    for ax, (key, title) in zip(axes, [("psnr", "PSNR (dB) ↑"), ("ssim", "SSIM ↑"), ("lpips", "LPIPS ↓")]):
        for i, m in enumerate(ALL):
            x = np.arange(len(DATASETS)) + (i - 2.5) * w
            ax.bar(x, [float(rows[m, d][key]) for d in DATASETS], w, color=COL[m], edgecolor="white", linewidth=0.6)
        ax.set_xticks(range(len(DATASETS)), ["LOL-v2\nReal", "SDSD\nindoor", "UHD-LL"])
        ax.set_title(title, loc="left")
        if key == "psnr":
            ax.set_ylim(10, 30)
    legend_top(fig)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_test_metrics")


def tradeoff():
    summ = read_csv(RESULTS / "test_summary.csv")
    cx = {r["model"]: r for r in read_csv(RESULTS / "complexity.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 2.6))
    for ax, (key, xlabel) in zip(axes, [("s_4K_tiled", "Runtime per 3840×2160 image, tiled (s, log)"),
                                        ("params_M", "Parameters (M, log)")]):
        for m in ALL:
            y = np.mean([float(r["psnr"]) for r in summ if r["model"] == m])
            x = float(cx[m][key])
            ax.scatter(x, y, s=60, color=COL[m], edgecolor="white", linewidth=1.5, zorder=3)
            off = ({"HVI-CIDNet": (-8, 5, "right"), "LYT-Net": (7, -10, "left")} if key == "s_4K_tiled" else
                   {"HVI-CIDNet": (7, -10, "left"), "LYT-Net": (-8, 4, "right")}).get(m, (7, 3, "left"))
            ax.annotate(m, (x, y), xytext=off[:2], textcoords="offset points", fontsize=7.5, color=INK, ha=off[2])
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.grid(True, axis="both")
        ax.margins(x=0.25, y=0.15)
    axes[0].set_ylabel("Mean test PSNR, 3 datasets (dB)")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_tradeoff")


def val_curve(model, ds):
    """(progress %, val PSNR, index of the selected checkpoint) of the validated (last) training stage."""
    rows = read_csv(LOGS / "train" / f"{model}_{ds}.csv")
    keep = {"R2RNet": "Relight_val", "URetinex-Net++": "adjust_val_ratio5"}.get(model, "")
    pts = {}
    for r in rows:
        if r["val_psnr"] and r["stage"] == keep:
            pts[int(r["step"])] = float(r["val_psnr"])  # last row per step wins (resumed runs)
    steps = sorted(pts)
    x = np.array(steps) / steps[-1] * 100
    y = np.array([pts[s] for s in steps])
    sel = len(y) - 1 if model == "SCI" else int(np.argmax(y))
    ratio = max((float(r["val_psnr"]) for r in rows if r["stage"].startswith("ratio_")), default=None)
    return x, y, sel, ratio


def val_curves():
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.3), sharex=True)
    for ax, ds in zip(axes, DATASETS):
        for m in ALL:
            x, y, sel, ratio = val_curve(m, ds)
            ax.plot(x, y, color=COL[m], lw=1.4)
            ax.scatter(x[sel], y[sel], s=34, facecolor=COL[m], edgecolor="white", linewidth=1.2, zorder=3)
            if m == "URetinex-Net++" and ratio is not None:  # value after the post-training ratio selection
                ax.plot([x[sel]] * 2, [y[sel], ratio], color=COL[m], lw=0.8, ls=":")
                ax.scatter(x[sel], ratio, s=30, marker="D", facecolor="white", edgecolor=COL[m], linewidth=1.3,
                           zorder=4)
        ax.set_title(ds, loc="left")
        ax.set_xlim(0, 104)
    axes[0].set_ylabel("Validation PSNR (dB)")
    fig.supxlabel("Training progress of the validated stage (%)", fontsize=8, y=0.02)
    legend_top(fig)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_val_curves")


def colour_cast():
    rows = {(r["model"], r["dataset"]): r for r in read_csv(RESULTS / "output_checks.csv")}
    names = ["input"] + ALL
    fig, ax = plt.subplots(figsize=(PAGE_W, 2.2))
    w = 0.115
    for i, m in enumerate(names):
        x = np.arange(len(DATASETS)) + (i - 3) * w
        ax.bar(x, [float(rows[m, d]["cast"]) for d in DATASETS], w, color=COL.get(m, INPUT_COL),
               edgecolor="white", linewidth=0.6)
    ax.axhline(5, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.text(len(DATASETS) - 0.5, 5.2, "clearly visible (≈5)", ha="right", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(range(len(DATASETS)), DATASETS)
    ax.set_ylabel("Mean colour shift vs GT\n(CIELAB Δa*b*)")
    legend_top(fig, extra=[("Low-light input", INPUT_COL)])
    fig.tight_layout()
    save(fig, "fig_colour_cast")


# ---------------------------------------------------------------------------------------------------- image figures
def per_image_psnr(ds):
    """{stem: {model: (psnr, ssim)}}"""
    out = {}
    for m in ALL:
        for r in read_csv(RESULTS / f"{m}_{ds}_metrics.csv"):
            if r["name"] != "MEAN":
                out.setdefault(r["name"].rsplit(".", 1)[0], {})[m] = (float(r["psnr"]), float(r["ssim"]))
    return out


def pick_scenes(ds):
    scores = per_image_psnr(ds)
    order = sorted(scores, key=lambda s: np.mean([v[0] for v in scores[s].values()]))
    a = order[int(0.4 * (len(order) - 1))]
    rest = order[int(0.6 * (len(order) - 1)):]
    if ds == "SDSD-indoor":  # second scene from another video
        rest = [s for s in rest if s.split("_")[0] != a.split("_")[0]]
    return [a, rest[0]], scores


def load_view(path, ds):
    im = Image.open(path).convert("RGB")
    if ds == "UHD-LL":
        im = im.reduce(4)  # 960x540 for the page
    return np.asarray(im)


def scene_images(ds, stem):
    low = {p.stem: p for p in list_images(split_dir(ds, "test", "low"))}[stem]
    gt = {p.stem: p for p in list_images(split_dir(ds, "test", "high"))}[stem]
    ims = {"Input": load_view(low, ds), "Ground truth": load_view(gt, ds)}
    for m in ALL:
        ims[m] = load_view(RESULTS / m / ds / f"{stem}.png", ds)
    return ims


def image_grid(cells, ncol, aspect, name, row_labels=None, gap_rows=()):
    """cells: list of rows; each cell = (image, title, caption or None). aspect = H/W of the images."""
    lab_w = 0.22 if row_labels else 0.0
    cw = (PAGE_W - lab_w) / ncol
    ih, th, ch, sep = cw * aspect, 0.17, 0.15, 0.12
    heights = [th + ih + (ch if any(c[2] for c in row) else 0.03) for row in cells]
    H = sum(heights) + sep * len(gap_rows)
    fig = plt.figure(figsize=(PAGE_W, H))
    y = H
    for r, row in enumerate(cells):
        if r in gap_rows:
            y -= sep
        top = y
        for c, (img, title, cap) in enumerate(row):
            x0 = lab_w + c * cw
            ax = fig.add_axes([(x0 + 0.02) / PAGE_W, (top - th - ih) / H, (cw - 0.04) / PAGE_W, ih / H])
            ax.imshow(img, interpolation="lanczos" if img.shape[0] > 600 else "antialiased")
            ax.set_axis_off()
            fig.text((x0 + cw / 2) / PAGE_W, (top - 0.02) / H, title, ha="center", va="top", fontsize=7.5,
                     fontweight="bold" if title in ("Input", "Ground truth") else "normal")
            if cap:
                fig.text((x0 + cw / 2) / PAGE_W, (top - th - ih - 0.02) / H, cap, ha="center", va="top",
                         fontsize=6.8, color=INK2)
        if row_labels and row_labels[r]:
            fig.text(0.1 / PAGE_W, (top - th - ih / 2) / H, row_labels[r], rotation=90, ha="center",
                     va="center", fontsize=7, color=INK2)
        y -= heights[r]
    fig.savefig(OUT / f"{name}.png", dpi=DPI, bbox_inches=None)
    plt.close(fig)
    print("wrote", name)


def comparisons(scenes):
    for ds in DATASETS:
        stems, scores = scenes[ds]
        rows, labels, gaps = [], [], []
        for k, stem in enumerate(stems):
            ims = scene_images(ds, stem)
            cap = lambda m: f"{scores[stem][m][0]:.2f} dB / {scores[stem][m][1]:.3f}"
            order = ["Input"] + ALL + ["Ground truth"]
            cells = [(ims[n], n, cap(n) if n in ALL else None) for n in order]
            rows += [cells[:4], cells[4:]]
            labels += [stem, ""]
            if k:
                gaps.append(len(rows) - 2)
        h, w = rows[0][0][0].shape[:2]
        image_grid(rows, 4, h / w, f"fig_compare_{ds}", row_labels=labels, gap_rows=gaps)


def per_model(scenes):
    for m in ALL:
        rows, labels = [], []
        for ds in DATASETS:
            stem = scenes[ds][0][0]
            ims = scene_images(ds, stem)
            p, s = scenes[ds][1][stem][m]
            rows.append([(ims["Input"], "Input", None), (ims[m], m, f"{p:.2f} dB / {s:.3f}"),
                         (ims["Ground truth"], "Ground truth", None)])
            labels.append(ds)
        # rows have different aspects: draw each dataset as its own grid row with its aspect
        figs = []
        for row, lab, ds in zip(rows, labels, DATASETS):
            h, w = row[0][0].shape[:2]
            image_grid([row], 3, h / w, f"_tmp_{m}_{ds}", row_labels=[lab])
            figs.append(Image.open(OUT / f"_tmp_{m}_{ds}.png").convert("RGB"))
        W = max(f.width for f in figs)
        canvas = Image.new("RGB", (W, sum(f.height for f in figs)), "white")
        yy = 0
        for f in figs:
            canvas.paste(f, (0, yy))
            yy += f.height
        safe = m.replace("+", "p")
        canvas.save(OUT / f"fig_model_{safe}.png", dpi=(DPI, DPI))
        for ds in DATASETS:
            (OUT / f"_tmp_{m}_{ds}.png").unlink()
        print("wrote", f"fig_model_{safe}")


def seams(stem="1558_UHD_LL"):
    """Crop around a tile corner (1024 tiles, overlap 128: x edges 896/1024, y edges 1024/1136)."""
    box = (800, 920, 1120, 1240)
    gt = {p.stem: p for p in list_images(split_dir("UHD-LL", "test", "high"))}[stem]
    cells = [(np.asarray(Image.open(gt).convert("RGB").crop(box)), "Ground truth", None)]
    for m in ["Retinexformer", "HVI-CIDNet", "LYT-Net"]:
        cells.append((np.asarray(Image.open(RESULTS / m / "UHD-LL" / f"{stem}.png").convert("RGB").crop(box)), m, None))
    image_grid([cells], 4, 1.0, "fig_tile_seams")


def main():
    import sys
    OUT.mkdir(parents=True, exist_ok=True)
    if "--charts" in sys.argv:
        test_metrics(); tradeoff(); val_curves(); colour_cast()
        return
    test_metrics()
    tradeoff()
    val_curves()
    colour_cast()
    scenes = {ds: pick_scenes(ds) for ds in DATASETS}
    (OUT / "scenes.json").write_text(json.dumps({d: s[0] for d, s in scenes.items()}, indent=2), encoding="utf-8")
    comparisons(scenes)
    per_model(scenes)
    seams()


if __name__ == "__main__":
    main()
