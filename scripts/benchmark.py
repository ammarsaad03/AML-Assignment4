"""Timing benchmark -> configs/budget.json (run once, BEFORE any training; see docs/protocol.md section 1).

For every (model, dataset) it runs the model's training script with --bench, which times the real official training
step (data loading included, warm-up excluded) and one validation pass. The training length is then

    min(official length, what fits in 4 h after subtracting the run's validation passes)

expressed in the unit each official script uses (iterations, epochs, epochs per phase/stage). Multi-stage models get
the same fraction of every official stage. The resulting numbers are FIXED: training never looks at the clock.

Usage: python scripts/benchmark.py [--models ...] [--datasets ...] [--reuse]   (--reuse: only recompute budget.json
       from the existing configs/bench/*.json files)
"""
import argparse
import json
import math
import subprocess
import sys

from common import BUDGET_HOURS, CONFIGS, DATASETS, LOGS, ROOT

SCRIPTS = {"Retinexformer": ("train_retinexformer.py", 300), "SCI": ("train_sci.py", 300),
           "URetinex-Net++": ("train_uretinex.py", 150), "HVI-CIDNet": ("train_cidnet.py", 200),
           "R2RNet": ("train_r2rnet.py", 60), "LYT-Net": ("train_lyt.py", 300)}
N_VAL = {"Retinexformer": 20, "SCI": 20, "HVI-CIDNet": 20, "LYT-Net": 20,
         "R2RNet": 11,            # 10 Relight checkpoints (+1 if the last epoch is not on the grid)
         "URetinex-Net++": 20}    # 11 stage-4 checkpoints at ratio 5 + 9 ratios


def budget_for(b):
    total = BUDGET_HOURS * 3600 - N_VAL[b["model"]] * b["val_s"]
    unit = b["unit"]
    if unit == "iteration":
        return {"iters": min(b["official_iters"], int(total / b["s_per_iter"])), "unit": unit}
    if unit == "epoch":
        s_epoch = b["s_per_iter"] * b["iters_per_epoch"]
        return {"epochs": max(1, min(b["official_epochs"], int(total / s_epoch))), "unit": unit,
                "iters": None}
    if unit == "epoch_per_phase":  # R2RNet: same number of epochs for the 3 phases
        s_epoch = sum(b["s_per_iter_phase"].values()) * b["iters_per_epoch"]
        return {"epochs": max(1, min(b["official_epochs"], int(total / s_epoch))), "unit": unit}
    if unit == "epoch_per_stage":  # URetinex-Net++: same fraction of each official stage
        full = sum(b["official_epochs"][s] * b["s_per_iter_stage"][s] * b["iters_per_epoch"] for s in b["official_epochs"])
        f = min(1.0, total / full)
        return {"epochs": {s: max(1, int(f * e)) for s, e in b["official_epochs"].items()}, "unit": unit,
                "fraction_of_official": round(f, 4)}
    raise ValueError(unit)


def estimate_hours(b, budget):
    if b["unit"] == "iteration":
        train = budget["iters"] * b["s_per_iter"]
    elif b["unit"] == "epoch":
        train = budget["epochs"] * b["iters_per_epoch"] * b["s_per_iter"]
    elif b["unit"] == "epoch_per_phase":
        train = budget["epochs"] * b["iters_per_epoch"] * sum(b["s_per_iter_phase"].values())
    else:
        train = sum(budget["epochs"][s] * b["iters_per_epoch"] * b["s_per_iter_stage"][s] for s in budget["epochs"])
    return (train + N_VAL[b["model"]] * b["val_s"]) / 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(SCRIPTS))
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    if not args.reuse:
        for m in args.models:
            for d in args.datasets:
                script, n = SCRIPTS[m]
                print(f"=== bench {m} / {d}", flush=True)
                with open(LOGS / "bench" / "benchmark_runs.log", "a", encoding="utf-8") as log:
                    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--dataset", d, "--bench", str(n)],
                                       stdout=log, stderr=subprocess.STDOUT)
                if r.returncode:
                    raise SystemExit(f"bench failed: {m} / {d} (see logs/bench/benchmark_runs.log)")
    budget, rows = {}, []
    for f in sorted((CONFIGS / "bench").glob("*.json")):
        b = json.loads(f.read_text(encoding="utf-8"))
        bud = budget_for(b)
        bud["est_hours"] = round(estimate_hours(b, bud), 2)
        budget.setdefault(b["model"], {})[b["dataset"]] = bud
        rows.append((b["model"], b["dataset"], bud))
    (CONFIGS / "budget.json").write_text(json.dumps(budget, indent=2), encoding="utf-8")
    total = 0
    for m, d, bud in rows:
        total += bud["est_hours"]
        print(f"{m:15s} {d:12s} {json.dumps({k: v for k, v in bud.items() if k != 'est_hours'})}  ~{bud['est_hours']:.2f} h")
    print(f"total estimated training time: {total:.1f} h")


if __name__ == "__main__":
    (LOGS / "bench").mkdir(parents=True, exist_ok=True)
    main()
