"""Train LYT-Net (Brateanu et al., IEEE SPL 2025) on one dataset, official PyTorch training step.

Official (models/LYT-Net/PyTorch/train.py), kept: LYT() network, CombinedLoss (smooth-L1, VGG perceptual, histogram,
PSNR, colour, MS-SSIM; official weights), Adam lr 2e-4, CosineAnnealingLR(T_max = number of epochs, stepped per
epoch), batch 1, random 256x256 crop, no augmentation, GradScaler, criterion called as criterion(outputs, targets).
Changed by the protocol: our data paths; 4 persistent loader workers; seed 42; number of epochs = budget
(configs/budget.json; official 1500) with T_max set to it; validation on our held-out split with plain PSNR (the
official script validates on the TEST set with GT-mean correction and keeps the best test-PSNR model); 20 checkpoints.

Usage: python scripts/train_lyt.py --dataset LOL-v2-Real [--bench 60]
"""
import argparse
import sys

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from common import MODELS, seed_everything, split_dir
from train_common import Progress, Run, StepTimer, ValSet, checkpoint_steps, get_budget, time_validation, write_bench

sys.path.insert(0, str(MODELS / "LYT-Net" / "PyTorch"))
from dataloader import PairedDataset  # noqa: E402
from losses import CombinedLoss  # noqa: E402
from model import LYT  # noqa: E402
import torchvision.transforms as transforms  # noqa: E402

NAME = "LYT-Net"
OFFICIAL_EPOCHS = 1500
N_CKPT = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--bench", type=int, default=0, help="time N training steps and exit")
    ap.add_argument("--trial", type=int, default=0, help="test run with N epochs (saved under <model>_trial)")
    args = ap.parse_args()
    seed_everything()
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")

    train_set = PairedDataset(str(split_dir(args.dataset, "train", "low")), str(split_dir(args.dataset, "train", "high")),
                              transform=transforms.Compose([transforms.ToTensor()]), crop_size=256, training=True)
    loader = DataLoader(train_set, batch_size=1, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True)
    ipe = len(loader)

    model = LYT().to(dev)
    criterion = CombinedLoss(dev)
    optimizer = optim.Adam(model.parameters(), lr=2e-4)
    scaler = torch.cuda.amp.GradScaler()

    def train_step(inputs, targets):
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        return loss.item()

    if args.bench:
        timer, n = StepTimer(), 0
        model.train()
        while n < args.bench + timer.warmup:
            for inputs, targets in loader:
                train_step(inputs.to(dev, non_blocking=True), targets.to(dev, non_blocking=True))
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
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    run = Run(NAME + ("_trial" if args.trial else ""), args.dataset)
    val = ValSet(args.dataset)
    ckpt_epochs = set(checkpoint_steps(epochs, N_CKPT))
    start = 0
    res = run.load_resume()
    if res:
        model.load_state_dict(res["model"]); optimizer.load_state_dict(res["optimizer"])
        scheduler.load_state_dict(res["scheduler"]); scaler.load_state_dict(res["scaler"])
        torch.set_rng_state(res["rng"]); torch.cuda.set_rng_state(res["cuda_rng"])
        start = res["epoch"]
        run.info(f"resumed after epoch {start}")
    run.info(f"{NAME} | {args.dataset} | {len(train_set)} train pairs | {ipe} it/epoch | {epochs} epochs "
             f"(official {OFFICIAL_EPOCHS}) = {epochs * ipe} iterations | checkpoints after epochs {sorted(ckpt_epochs)}")

    prog = Progress(run, epochs * ipe, start * ipe, every=500)
    for epoch in range(start, epochs):
        model.train()
        losses = []
        for i, (inputs, targets) in enumerate(loader):
            losses.append(train_step(inputs.to(dev, non_blocking=True), targets.to(dev, non_blocking=True)))
            prog.step(epoch * ipe + i + 1, losses[-1], optimizer.param_groups[0]["lr"])
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        if epoch + 1 in ckpt_epochs:
            model.eval()
            v = val.evaluate(lambda x: model(x))
            run.checkpoint((epoch + 1) * ipe, model.state_dict(), v, epoch=epoch + 1, lr=f"{lr:.3e}",
                           train_loss=f"{sum(losses) / len(losses):.5f}")
            run.save_resume({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch + 1,
                             "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()})
    run.finish()


if __name__ == "__main__":
    main()
