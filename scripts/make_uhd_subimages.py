"""UHD-LL training sub-images for URetinex-Net++ only (docs/protocol.md, "UHD-LL loading").

URetinex-Net++'s official loader (data/load_patch.py: PatchLoading) returns WHOLE training images; the training scripts
move a batch of 4 whole images to the GPU and cut ONE random 48x48 (stage 4: 96x96) patch from each. On 3840x2160 JPGs
this makes a step 0.69 s (LOL-v2: 0.02-0.08 s), so in 4 h the model would see 0.9 % of its official schedule. Every
training image of our split is therefore cut once into a 4 x 4 grid of 960x540 sub-images (no overlap, lossless PNG of
the decoded JPG pixels): same pixels, same pairs, same "one random patch per image per step" rule; only the files are
smaller. The validation and test sets are not touched; the other five models keep the original 4K files.

Output: data/UHD-LL/split_train_sub/{low,high}/<stem>_r<row>c<col>.png
Usage: python scripts/make_uhd_subimages.py
"""
from multiprocessing import Pool

from PIL import Image

from common import DATA, list_images, split_dir

OUT = DATA / "UHD-LL" / "split_train_sub"
GRID_W, GRID_H = 4, 4


def cut(args):
    src, quality = args
    im = Image.open(src).convert("RGB")
    W, H = im.size
    if (W, H) != (3840, 2160):
        return f"{src.name}: unexpected size {W}x{H}"
    w, h = W // GRID_W, H // GRID_H
    for r in range(GRID_H):
        for c in range(GRID_W):
            dst = OUT / quality / f"{src.stem}_r{r}c{c}.png"
            if not dst.exists():
                im.crop((c * w, r * h, (c + 1) * w, (r + 1) * h)).save(dst, compress_level=1)
    return None


def main():
    jobs = []
    for q in ("low", "high"):
        (OUT / q).mkdir(parents=True, exist_ok=True)
        jobs += [(p, q) for p in list_images(split_dir("UHD-LL", "train", q))]
    errors = []
    with Pool(3) as pool:
        for i, e in enumerate(pool.imap_unordered(cut, jobs, chunksize=8), 1):
            if e:
                errors.append(e)
            if i % 400 == 0:
                print(f"{i}/{len(jobs)} images", flush=True)
    n_low, n_high = len(list(OUT.glob("low/*.png"))), len(list(OUT.glob("high/*.png")))
    print(f"done: {n_low} low / {n_high} high sub-images; errors: {errors or 'none'}")
    if errors or n_low != n_high or n_low != len(jobs) // 2 * GRID_W * GRID_H:
        raise SystemExit("sub-image set incomplete")


if __name__ == "__main__":
    main()
