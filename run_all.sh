#!/usr/bin/env bash
# Assignment 4: full pipeline in one command (timing benchmark -> 18 trainings -> testing -> efficiency).
# Linux equivalent of run_all.ps1.
#
#   conda activate aml4 && bash run_all.sh          (or: PY=/path/to/python bash run_all.sh)
#
# Safe to re-run at any time: the benchmark is skipped once configs/budget.json exists, finished trainings are
# skipped, an interrupted training continues from its resume checkpoint, and testing is repeated (overwrites results).
# Progress: logs/queue.log (one line per run), logs/train/<model>_<dataset>.log (details), logs/queue_status.json.
set -euo pipefail
PY="${PY:-python}"
cd "$(dirname "$(readlink -f "$0")")"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1

step() {
    local title="$1"; shift
    echo; echo "=== $title  ($(date '+%Y-%m-%d %H:%M:%S'))"
    "$PY" "$@" || { echo "$title failed (exit code $?)"; exit 1; }
}

if [ ! -f configs/budget.json ]; then
    step "1/4 Timing benchmark (~1 h)" scripts/benchmark.py
else
    echo "=== 1/4 Timing benchmark: already done (configs/budget.json)"
    "$PY" scripts/benchmark.py --reuse
fi
step "2/4 Training queue: 18 runs (~3 days)" scripts/run_queue.py
step "3/4 Testing on the official test sets" scripts/test_models.py
step "4/4 Parameters, FLOPs, runtime" scripts/measure_complexity.py
echo; echo "=== ALL DONE $(date '+%Y-%m-%d %H:%M:%S'): results/test_summary.csv, results/complexity.csv"
