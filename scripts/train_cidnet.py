"""Train HVI-CIDNet (Yan et al., CVPR 2025) on one dataset, official training step.

Official (models/HVI-CIDNet/train.py + data/options.py defaults), kept: CIDNet(); Adam lr 1e-4; batch 8; random
256x256 crop + horizontal/vertical flips (transform1, same random parameters for the low and normal image); loss =
loss_rgb + 1.0 * loss_hvi with each = L1 (1.0) + SSIM (0.5) + Edge (50) + 0.01 * VGG19 perceptual; gradient clipping
called before zero_grad()/backward() (official order: it acts on the previous step's gradients); scheduler = 3-epoch
GradualWarmupScheduler followed by CosineAnnealingRestartLR(periods=[epochs - 3], eta_min=1e-7), stepped per epoch.
Changed by the protocol: our data paths with the real number of pairs (the official LOL-v2 loader hard-codes 685);
seed 42 (official: random seed); 4 persistent loader workers; number of epochs = budget (official 1000), which sets
the cosine period; validation on our held-out split with plain PSNR and NO test-time gating (official validation uses
the TEST set and, for LOL-v2, scales the output by 0.8); 20 checkpoints; best validation PSNR selected.

Usage: python scripts/train_cidnet.py --dataset LOL-v2-Real [--bench 300 | --trial 5]
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import MODELS, list_images, seed_everything, split_dir
from train_common import Progress, Run, StepTimer, ValSet, checkpoint_steps, get_budget, time_validation, write_bench

CID = MODELS / "HVI-CIDNet"
sys.path.insert(0, str(CID))
from data.data import transform1  # noqa: E402
from data.scheduler import CosineAnnealingRestartLR, GradualWarmupScheduler  # noqa: E402
from loss.losses import EdgeLoss, L1Loss, PerceptualLoss, SSIM  # noqa: E402
from net.CIDNet import CIDNet  # noqa: E402

NAME = "HVI-CIDNet"
OFFICIAL_EPOCHS = 1000
WARMUP_EPOCHS = 3
N_CKPT = 20


class PairedFolder(Dataset):
    """Same sampling as the official LOLv2DatasetFromFolder (one seed reused for both images' transforms), but over
    our split folders and with the real number of pairs."""

    def __init__(self, dataset, size=256):
        self.low = list_images(split_dir(dataset, "train", "low"))
        self.high = list_images(split_dir(dataset, "train", "high"))
        assert [p.name for p in self.low] == [p.name for p in self.high]
        self.transform = transform1(size)

    def __len__(self):
        return len(self.low)

    def __getitem__(self, i):
        im1, im2 = Image.open(self.low[i]).convert("RGB"), Image.open(self.high[i]).convert("RGB")
        seed = np.random.randint(random.randint(1, 1000000))
        random.seed(seed); torch.manual_seed(seed)
        im1 = self.transform(im1)
        random.seed(seed); torch.manual_seed(seed)
        im2 = self.transform(im2)
        return im1, im2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--trial", type=int, default=0)
    args = ap.parse_args()
    seed_everything()
    torch.backends.cudnn.benchmark = True  # official train_init() also sets it

    os.chdir(CID)  # PerceptualLoss looks for an optional local VGG file relative to the repo
    train_set = PairedFolder(args.dataset)
    loader = DataLoader(train_set, batch_size=8, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True)
    ipe = len(loader)

    model = CIDNet().cuda()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    L1_loss = L1Loss(loss_weight=1.0, reduction="mean").cuda()
    D_loss = SSIM(weight=0.5).cuda()
    E_loss = EdgeLoss(loss_weight=50.0).cuda()
    P_loss = PerceptualLoss({"conv1_2": 1, "conv2_2": 1, "conv3_4": 1, "conv4_4": 1}, perceptual_weight=1.0,
                            criterion="mse").cuda()
    P_weight, HVI_weight = 1e-2, 1.0

    def train_step(im1, im2):
        output_rgb = model(im1)
        gt_rgb = im2
        output_hvi = model.HVIT(output_rgb)
        gt_hvi = model.HVIT(gt_rgb)
        loss_hvi = L1_loss(output_hvi, gt_hvi) + D_loss(output_hvi, gt_hvi) + E_loss(output_hvi, gt_hvi) + \
            P_weight * P_loss(output_hvi, gt_hvi)[0]
        loss_rgb = L1_loss(output_rgb, gt_rgb) + D_loss(output_rgb, gt_rgb) + E_loss(output_rgb, gt_rgb) + \
            P_weight * P_loss(output_rgb, gt_rgb)[0]
        loss = loss_rgb + HVI_weight * loss_hvi
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01, norm_type=2)  # official position
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()

    if args.bench:
        timer, n = StepTimer(), 0
        model.train()
        while n < args.bench + timer.warmup:
            for im1, im2 in loader:
                train_step(im1.cuda(non_blocking=True), im2.cuda(non_blocking=True))
                timer.tick()
                n += 1
                if n >= args.bench + timer.warmup:
                    break
        model.eval()
        write_bench(NAME, args.dataset, {"unit": "epoch", "s_per_iter": timer.s_per_iter, "iters_per_epoch": ipe,
                                         "val_s": time_validation(args.dataset, lambda x: model(x)),
                                         "official_epochs": OFFICIAL_EPOCHS})
        return

    epochs = args.trial or get_budget(NAME, args.dataset)["epochs"]
    after = CosineAnnealingRestartLR(optimizer=optimizer, periods=[epochs - WARMUP_EPOCHS], restart_weights=[1],
                                     eta_min=1e-7)
    scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=WARMUP_EPOCHS, after_scheduler=after)
    run = Run(NAME + ("_trial" if args.trial else ""), args.dataset)
    val = ValSet(args.dataset)
    ckpt_epochs = set(checkpoint_steps(epochs, N_CKPT))
    start = 0
    res = run.load_resume()
    if res:
        model.load_state_dict(res["model"]); optimizer.load_state_dict(res["optimizer"])
        scheduler.load_state_dict(res["scheduler"]); after.load_state_dict(res["after"])
        torch.set_rng_state(res["rng"]); torch.cuda.set_rng_state(res["cuda_rng"])
        start = res["epoch"]
        run.info(f"resumed after epoch {start}")
    run.info(f"{NAME} | {args.dataset} | {len(train_set)} train pairs | {ipe} it/epoch | {epochs} epochs "
             f"(official {OFFICIAL_EPOCHS}, warm-up {WARMUP_EPOCHS}) = {epochs * ipe} iterations | "
             f"checkpoints after epochs {sorted(ckpt_epochs)}")

    def enhance(x):
        return model(x)  # gated / gated2 stay False: no test-time scaling

    prog = Progress(run, epochs * ipe, start * ipe, every=200)
    for epoch in range(start, epochs):
        model.train()
        losses = []
        lr = optimizer.param_groups[0]["lr"]
        for i, (im1, im2) in enumerate(loader):
            losses.append(train_step(im1.cuda(non_blocking=True), im2.cuda(non_blocking=True)))
            prog.step(epoch * ipe + i + 1, losses[-1], lr)
        scheduler.step()  # official: once per epoch, after training
        if epoch + 1 in ckpt_epochs:
            model.eval()
            v = val.evaluate(enhance)
            run.checkpoint((epoch + 1) * ipe, model.state_dict(), v, epoch=epoch + 1, lr=f"{lr:.3e}",
                           train_loss=f"{sum(losses) / len(losses):.5f}")
            run.save_resume({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "scheduler": scheduler.state_dict(), "after": after.state_dict(), "epoch": epoch + 1,
                             "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()})
            torch.cuda.empty_cache()
    run.finish()


if __name__ == "__main__":
    main()
