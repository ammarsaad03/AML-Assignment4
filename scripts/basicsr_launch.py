"""Run Retinexformer's official basicsr/train.py UNCHANGED, with persistent DataLoader workers.

    python scripts/basicsr_launch.py basicsr/train.py --opt <config.yml>     (cwd = models/Retinexformer)

BasicSR's training loop calls prefetcher.reset() -> iter(train_loader) at every epoch (~1,100-1,400 iterations in our
configs), so PyTorch restarts the 4 worker processes each time (Windows spawn: ~20-37 s). persistent_workers=True is our
speed setting for every model (docs/protocol.md section 1); same data and steps, only the workers stay alive.
"""
import os
import runpy
import sys

from run_official import keep_workers_alive

if __name__ == "__main__":
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    sys.path[0] = os.path.dirname(script)  # as `python basicsr/train.py` would have it
    keep_workers_alive()
    runpy.run_path(script, run_name="__main__")
