"""Run all 18 trainings back to back (docs/protocol.md section 7).

Order: dataset by dataset (LOL-v2-Real, SDSD-indoor, UHD-LL), each with the 6 models. A run whose
checkpoints/<model>/<dataset>/run_state.json says "done" is skipped, so the queue can simply be restarted after any
interruption: unfinished runs continue from their resume checkpoint. A failed run is retried once (resuming); if it
fails again the queue moves on and the failure is listed in logs/queue_status.json.

Usage: python scripts/run_queue.py [--datasets ...] [--models ...]
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime

from common import CKPT, DATASETS, LOGS, ROOT

SCRIPTS = {"LYT-Net": "train_lyt.py", "SCI": "train_sci.py", "HVI-CIDNet": "train_cidnet.py",
           "R2RNet": "train_r2rnet.py", "URetinex-Net++": "train_uretinex.py", "Retinexformer": "train_retinexformer.py"}


def done(model, dataset):
    f = CKPT / model / dataset / "run_state.json"
    return f.exists() and json.loads(f.read_text(encoding="utf-8")).get("done", False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--models", nargs="*", default=list(SCRIPTS))
    args = ap.parse_args()
    status_path = LOGS / "queue_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    LOGS.mkdir(exist_ok=True)

    def log(msg):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
        print(line, flush=True)
        with open(LOGS / "queue.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save():
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    log(f"queue start: datasets {args.datasets} | models {args.models}")
    for ds in args.datasets:
        for model in args.models:
            key = f"{model} / {ds}"
            if done(model, ds):
                log(f"skip (done): {key}")
                status[key] = status.get(key, {}) | {"state": "done"}
                save()
                continue
            for attempt in (1, 2):
                log(f"start: {key} (attempt {attempt})")
                status[key] = {"state": "running", "attempt": attempt, "started": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}
                save()
                t = time.time()
                out = LOGS / "train" / f"{model}_{ds}.stdout.log"
                out.parent.mkdir(parents=True, exist_ok=True)
                with open(out, "a", encoding="utf-8") as f:
                    f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} attempt {attempt} =====\n")
                    f.flush()
                    code = subprocess.run([sys.executable, str(ROOT / "scripts" / SCRIPTS[model]), "--dataset", ds],
                                          stdout=f, stderr=subprocess.STDOUT).returncode
                hours = (time.time() - t) / 3600
                if code == 0 and done(model, ds):
                    status[key] = {"state": "done", "hours": round(hours, 2), "finished": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}
                    save()
                    log(f"done: {key} in {hours:.2f} h")
                    break
                status[key] = {"state": "failed", "exit_code": code, "attempt": attempt, "hours": round(hours, 2)}
                save()
                log(f"FAILED: {key} (exit code {code}, attempt {attempt}) - see {out.relative_to(ROOT)}")
    failed = [k for k, v in status.items() if v.get("state") == "failed"]
    log("queue finished" + (f" | FAILED: {failed}" if failed else " | all runs done"))


if __name__ == "__main__":
    main()
