"""Split each official training set into our training and validation parts (seed 42), see docs/protocol.md section 2.

    LOL-v2-Real : 50 random validation pairs.
    SDSD-indoor : 3 random whole SCENES held out (a scene = pairN plus its second clip pairN_2), so no frame of a
                  validation scene is ever trained on.
    UHD-LL      : 100 random validation pairs, stored as their central 1024x1024 crop (lossless PNG of the decoded JPG):
                  validating on full 4K frames would cost too much of the 4 h budget.

Output: data/<dataset>/split_train/{low,high}  (hard links to data/<dataset>/train, no copy)
        data/<dataset>/split_val/{low,high}
        configs/splits/<dataset>_{train,val}.txt  (file names)

Usage: python scripts/make_splits.py
"""
import os
import random
import shutil

from PIL import Image

from common import CONFIGS, DATA, DATASETS, SEED, list_images

N_VAL = {"LOL-v2-Real": 50, "UHD-LL": 100}
N_VAL_SCENES_SDSD = 3
UHD_VAL_CROP = 1024


def sdsd_scene(name):
    return name.split("_")[0]  # 'pair10_2_0286.png' -> 'pair10', 'pair10_0001.png' -> 'pair10'


def make(dataset):
    names = [p.name for p in list_images(DATA / dataset / "train" / "low")]
    rng = random.Random(SEED)
    if dataset == "SDSD-indoor":
        scenes = sorted({sdsd_scene(n) for n in names})
        val_scenes = sorted(rng.sample(scenes, N_VAL_SCENES_SDSD))
        val = [n for n in names if sdsd_scene(n) in val_scenes]
        print(f"{dataset}: validation scenes {val_scenes} (of {len(scenes)} training scenes)")
    else:
        val = sorted(rng.sample(names, N_VAL[dataset]))
    val_set = set(val)
    train = [n for n in names if n not in val_set]

    for split in ("split_train", "split_val"):
        for q in ("low", "high"):
            d = DATA / dataset / split / q
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
    for n in train:
        for q in ("low", "high"):
            os.link(DATA / dataset / "train" / q / n, DATA / dataset / "split_train" / q / n)
    for n in val:
        for q in ("low", "high"):
            src = DATA / dataset / "train" / q / n
            dst = DATA / dataset / "split_val" / q / n
            if dataset == "UHD-LL":
                img = Image.open(src).convert("RGB")
                w, h = img.size
                left, top = (w - UHD_VAL_CROP) // 2, (h - UHD_VAL_CROP) // 2
                img.crop((left, top, left + UHD_VAL_CROP, top + UHD_VAL_CROP)).save(dst.with_suffix(".png"))
            else:
                os.link(src, dst)

    out = CONFIGS / "splits"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{dataset}_train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out / f"{dataset}_val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    print(f"{dataset}: train {len(train)} | val {len(val)} | test {len(list_images(DATA / dataset / 'test' / 'low'))}")


if __name__ == "__main__":
    for ds in DATASETS:
        make(ds)
