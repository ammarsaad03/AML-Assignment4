"""Shared training helper used by every model's training script (see docs/protocol.md).

It never replaces a model's official training step. It only adds what all 18 runs share:
  * the fixed iteration budget (configs/budget.json, set by scripts/benchmark.py before any training);
  * the timing benchmark mode (--bench), which measures seconds/iteration of the real training step;
  * checkpoints at fixed fractions of the run, each validated on our held-out split (PSNR, SSIM);
  * the CSV/text training log, the best-checkpoint record and the resume checkpoint.

Layout per run:  checkpoints/<model>/<dataset>/   ckpt_<step>.pth, resume.pth, run_state.json
                 logs/train/<model>_<dataset>.log, .csv
"""
import csv
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import (BUDGET_HOURS, CKPT, CONFIGS, LOGS, ROOT, get_logger, list_images, load_budget, log_environment,
                    split_dir)

sys.path.insert(0, str(ROOT))
from eval.metrics import psnr, ssim  # noqa: E402

VAL_RESERVE = 0.10  # share of the 4 h budget kept for validation passes
CSV_FIELDS = ["stage", "step", "epoch", "lr", "train_loss", "val_psnr", "val_ssim", "checkpoint", "elapsed_s"]


# ----------------------------------------------------------------------------------------------------- budget
def checkpoint_steps(total, n):
    """n checkpoint positions spread evenly over a run of `total` steps (always includes the last step)."""
    n = max(1, min(n, total))
    return sorted({max(1, round(total * k / n)) for k in range(1, n + 1)})


def budget_iters(official_iters, s_per_iter, share=1.0):
    """min(official, what fits in the budget); `share` = this stage's share of the run's time."""
    fit = int(BUDGET_HOURS * 3600 * (1 - VAL_RESERVE) * share / s_per_iter)
    return min(int(official_iters), max(fit, 1))


def get_budget(model, dataset):
    b = load_budget().get(model, {}).get(dataset)
    if b is None:
        raise SystemExit(f"No budget for {model} / {dataset} in configs/budget.json: run scripts/benchmark.py first.")
    return b


def time_validation(dataset, enhance_fn, multiple=16):
    """Seconds of one validation pass on our held-out split (used by the timing benchmark)."""
    val = ValSet(dataset)
    torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.no_grad():
        val.evaluate(enhance_fn, multiple=multiple)
    torch.cuda.synchronize()
    return time.perf_counter() - t


def write_bench(model, dataset, record):
    """Result of a --bench run: configs/bench/<model>_<dataset>.json (read by scripts/benchmark.py)."""
    out = CONFIGS / "bench"
    out.mkdir(parents=True, exist_ok=True)
    record = {"model": model, "dataset": dataset, "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
              **record}
    (out / f"{model}_{dataset}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("BENCH", json.dumps(record))


class StepTimer:
    """Wall-clock seconds per training step (data loading included). The first `warmup` steps are not counted."""

    def __init__(self, warmup=10):
        self.warmup, self.times, self.t = warmup, [], None

    def tick(self):
        torch.cuda.synchronize()
        now = time.perf_counter()
        if self.t is not None:
            self.times.append(now - self.t)
        self.t = now

    @property
    def s_per_iter(self):
        steady = self.times[self.warmup:] if len(self.times) > self.warmup + 5 else self.times
        return float(np.mean(steady))


# ----------------------------------------------------------------------------------------------------- validation
def pad_to(x, multiple):
    """Reflect-pad H and W of a (B, C, H, W) tensor up to a multiple; returns padded tensor and the original size."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, (h, w)


class ValSet:
    """Our held-out validation pairs (data/<dataset>/split_val), kept in memory as uint8."""

    def __init__(self, dataset):
        lows = list_images(split_dir(dataset, "val", "low"))
        highs = {p.stem: p for p in list_images(split_dir(dataset, "val", "high"))}
        self.names = [p.name for p in lows]
        self.low = [np.array(Image.open(p).convert("RGB")) for p in lows]
        self.high = [np.array(Image.open(highs[p.stem]).convert("RGB")) for p in lows]

    @torch.no_grad()
    def evaluate(self, enhance_fn, multiple=16, device="cuda"):
        """enhance_fn: (1, 3, H, W) tensor in [0, 1] -> same shape. Output rounded to 8 bit as in testing.
        Returns mean PSNR and SSIM (eval/metrics.py, no GT-mean correction)."""
        p_all, s_all = [], []
        for low, high in zip(self.low, self.high):
            x = torch.from_numpy(low).permute(2, 0, 1)[None].float().div(255).to(device)
            xp, (h, w) = pad_to(x, multiple)
            out = enhance_fn(xp)[..., :h, :w].clamp(0, 1)
            out = np.round(out[0].permute(1, 2, 0).cpu().numpy() * 255) / 255
            gt = high.astype(np.float64) / 255
            p_all.append(psnr(out, gt))
            s_all.append(ssim(out, gt))
        return float(np.mean(p_all)), float(np.mean(s_all))


# ----------------------------------------------------------------------------------------------------- run records
class Run:
    """Checkpoints, logs, best record and resume state of one (model, dataset) run."""

    def __init__(self, model, dataset):
        self.model, self.dataset = model, dataset
        self.dir = CKPT / model / dataset
        self.dir.mkdir(parents=True, exist_ok=True)
        stem = LOGS / "train" / f"{model}_{dataset}"
        self.log = get_logger(stem.with_suffix(".log"))
        self.csv_path = stem.with_suffix(".csv")
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_FIELDS)
        self.state_path = self.dir / "run_state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "model": model, "dataset": dataset, "done": False, "best": None, "stages_done": []}
        self.t0 = time.perf_counter()
        self.elapsed0 = self.state.get("elapsed_s", 0.0)
        log_environment(self.log)

    # --- logging
    def info(self, msg):
        self.log.info(msg)

    def elapsed(self):
        return self.elapsed0 + time.perf_counter() - self.t0

    def row(self, **values):
        values.setdefault("elapsed_s", f"{self.elapsed():.0f}")
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([values.get(k, "") for k in CSV_FIELDS])

    def save_state(self):
        self.state["elapsed_s"] = self.elapsed()
        self.state_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    # --- checkpoints
    def checkpoint(self, step, weights, val=None, stage="", epoch="", lr="", train_loss="", select=True):
        """Save weights as ckpt_<stage>_<step>.pth, log validation, keep track of the best (val PSNR).
        Stops the run if the weights contain NaN/inf (a diverged run must not use up its budget silently)."""
        bad = [k for k, v in weights.items() if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()]
        if bad:
            self.info(f"ERROR non-finite weights at step {step}: {bad[:5]}")
            raise SystemExit(f"{self.model}/{self.dataset}: non-finite weights at step {step}")
        name = f"ckpt_{stage + '_' if stage else ''}{step:07d}.pth"
        torch.save(weights, self.dir / name)
        p, s = val if val else ("", "")
        self.row(stage=stage, step=step, epoch=epoch, lr=lr, train_loss=train_loss,
                 val_psnr=f"{p:.4f}" if val else "", val_ssim=f"{s:.4f}" if val else "", checkpoint=name)
        if val and select and (self.state["best"] is None or p > self.state["best"]["val_psnr"]):
            self.state["best"] = {"checkpoint": name, "stage": stage, "step": step, "val_psnr": p, "val_ssim": s}
        self.save_state()
        self.info(f"checkpoint {name}" + (f" | val PSNR {p:.3f} SSIM {s:.4f}" if val else "") +
                  (f" | best {self.state['best']['checkpoint']} ({self.state['best']['val_psnr']:.3f})"
                   if self.state["best"] else ""))
        return name

    def save_resume(self, payload):
        tmp = self.dir / "resume.tmp"
        torch.save(payload, tmp)
        tmp.replace(self.dir / "resume.pth")
        self.save_state()

    def load_resume(self):
        path = self.dir / "resume.pth"
        return torch.load(path, map_location="cpu", weights_only=False) if path.exists() else None

    def finish(self, final_checkpoint=None):
        self.state["done"] = True
        if final_checkpoint:
            self.state["final"] = final_checkpoint
        self.save_state()
        self.info(f"DONE {self.model} / {self.dataset} | elapsed {self.elapsed() / 3600:.2f} h | best {self.state['best']}")


class Progress:
    """Logs 'stage | step i/N | loss | s/it | ETA' every `every` steps."""

    def __init__(self, run, total, start, every=100, stage=""):
        self.run, self.total, self.every, self.stage = run, total, every, stage
        self.t0, self.i0, self.losses, self.nonfinite = time.perf_counter(), start, [], 0

    def step(self, it, loss, lr=None):
        loss = float(loss)
        if not math.isfinite(loss):
            self.nonfinite += 1
            self.run.info(f"WARNING non-finite loss at step {it}: {loss}")
        else:
            self.losses.append(loss)
        if it % self.every == 0 or it == self.total:
            s_it = (time.perf_counter() - self.t0) / max(it - self.i0, 1)
            eta = s_it * (self.total - it)
            mean = f"{np.mean(self.losses):.5f}" if self.losses else "n/a"
            self.run.info(f"{self.stage + ' | ' if self.stage else ''}step {it}/{self.total} | loss {mean}"
                          + (f" | lr {lr:.3e}" if lr is not None else "") + f" | {s_it:.3f} s/it | ETA {eta / 3600:.2f} h"
                          + (f" | non-finite losses so far {self.nonfinite}" if self.nonfinite else ""))
            self.losses = []


def infinite(loader):
    """Endless iterator over a DataLoader (new shuffle every pass); yields (epoch, batch)."""
    epoch = 0
    while True:
        for batch in loader:
            yield epoch, batch
        epoch += 1


def scaled(values, factor):
    """Compress schedule milestones/periods to the budget run length."""
    return [max(1, int(math.ceil(v * factor))) for v in values]
