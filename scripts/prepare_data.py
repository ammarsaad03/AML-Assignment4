"""Build the Assignment 4 datasets in one common layout: data/<name>/<split>/{low,high}/*.png

    LOL-v2-Real  : copy of LOLv2/Real_captured (689 train / 100 test pairs, 600x400).
    SDSD-indoor  : static .npy version (SNR-Aware / Retinexformer release). Frames are BGR uint8 1920x1080;
                   converted to RGB PNG and resized to 960x512 with cv2.resize (bilinear), exactly as
                   Retinexformer's loader does (train_size [960, 512]). Test split = Retinexformer's
                   testing_dir (pair11, pair21, pair1, pair19, pair4, pair9) plus their "_2" clips, which
                   that loader also removes from training. Low/GT frames are paired by sorted order (as in
                   the official loader), because 32 "_2" folders number GT and input frames differently.
    UHD-LL       : official split (2,000 train / 150 test pairs, 3840x2160 JPG), read straight from the Google
                   Drive zips (training_set split over two zips) and copied byte-for-byte (no re-encoding).
                   input -> low, gt -> high.

Usage (from the project root):  python scripts/prepare_data.py [--only LOL-v2-Real SDSD-indoor]
"""
import argparse
import os
import shutil

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(ROOT, "data", "_downloads")
OUT = os.path.join(ROOT, "data")

SDSD_TEST = ["pair11", "pair21", "pair1", "pair19", "pair4", "pair9"]
SDSD_SIZE = (960, 512)  # (width, height), as in Retinexformer's RetinexFormer_SDSD_indoor.yml


def fresh(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path)


def prep_lolv2():
    src = os.path.join(DL, "LOLv2_extracted", "LOLv2", "Real_captured")
    for split, sub in (("train", "Train"), ("test", "Test")):
        for q, sq in (("low", "Low"), ("high", "Normal")):
            dst = os.path.join(OUT, "LOL-v2-Real", split, q)
            fresh(dst)
            for f in sorted(os.listdir(os.path.join(src, sub, sq))):
                shutil.copy2(os.path.join(src, sub, sq, f), os.path.join(dst, f))
        n = len(os.listdir(os.path.join(OUT, "LOL-v2-Real", split, "low")))
        print(f"LOL-v2-Real {split}: {n} pairs")


def prep_sdsd():
    src = os.path.join(DL, "SDSD_extracted", "indoor_static_np")
    for split in ("train", "test"):
        for q in ("low", "high"):
            fresh(os.path.join(OUT, "SDSD-indoor", split, q))
    counts = {"train": 0, "test": 0}
    folders = sorted(os.listdir(os.path.join(src, "GT")))
    for folder in folders:
        split = "test" if folder.split("_2")[0] in SDSD_TEST else "train"
        gts = sorted(os.listdir(os.path.join(src, "GT", folder)))
        lqs = sorted(os.listdir(os.path.join(src, "input", folder)))
        assert len(gts) == len(lqs), folder
        for g, l in zip(gts, lqs):
            name = f"{folder}_{os.path.splitext(g)[0]}.png"  # named after the GT frame
            for q, sub, f in (("low", "input", l), ("high", "GT", g)):
                bgr = np.load(os.path.join(src, sub, folder, f))
                bgr = cv2.resize(bgr, SDSD_SIZE)  # default bilinear, same call as the official loader
                cv2.imwrite(os.path.join(OUT, "SDSD-indoor", split, q, name), bgr)  # cv2 writes BGR -> RGB file
            counts[split] += 1
    print(f"SDSD-indoor: train {counts['train']} pairs, test {counts['test']} pairs, size {SDSD_SIZE}")


def prep_uhdll():
    import glob
    import zipfile
    zips = {"train": sorted(glob.glob(os.path.join(DL, "training_set-*.zip"))),
            "test": sorted(glob.glob(os.path.join(DL, "testing_set-*.zip")))}
    for split, paths in zips.items():
        for q in ("low", "high"):
            fresh(os.path.join(OUT, "UHD-LL", split, q))
        n = 0
        for zp in paths:
            with zipfile.ZipFile(zp) as z:
                for m in z.infolist():
                    parts = m.filename.split("/")
                    if len(parts) != 3 or not parts[2].lower().endswith(".jpg"):
                        continue
                    q = {"input": "low", "gt": "high"}[parts[1]]
                    with z.open(m) as src, open(os.path.join(OUT, "UHD-LL", split, q, parts[2]), "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    n += 1
        print(f"UHD-LL {split}: {n // 2} pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["LOL-v2-Real", "SDSD-indoor", "UHD-LL"])
    args = ap.parse_args()
    if "LOL-v2-Real" in args.only:
        prep_lolv2()
    if "SDSD-indoor" in args.only:
        prep_sdsd()
    if "UHD-LL" in args.only:
        prep_uhdll()
