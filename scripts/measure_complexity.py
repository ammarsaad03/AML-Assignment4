"""Parameters, FLOPs and GPU runtime of the six models' full TEST-TIME computation (as in Assignment 2).

- Parameters: every network used at test time (URetinex-Net++: decom-low + unfolding R/L + adjustment + fusion;
  R2RNet: Decom + Denoise + Relight; SCI: only the first illumination block Ha, as in its official inference).
- FLOPs: fvcore FlopCountAnalysis on 1x3x256x256 (the input size of the Retinexformer paper's table). fvcore counts one
  multiply-add as one "flop" (= MACs); unsupported element-wise ops are skipped and listed.
- Runtime: mean GPU time of one 600x400 image (10 warm-up passes, 30 timed) and of one 3840x2160 UHD-LL image with the
  tiled inference used in testing (1 warm-up, 3 timed).
Architecture only, so the trained weights of the LOL-v2-Real runs are used where available (values do not matter).

Usage: python scripts/measure_complexity.py
"""
import csv
import time

import torch
import torch.nn as nn

from common import RESULTS
from test_models import ALL, load_model, run_tiled, run_whole, tile_for


class Wrap(nn.Module):
    def __init__(self, fn, modules):
        super().__init__()
        self.fn, self.mods = fn, nn.ModuleList(modules)

    def forward(self, x):
        return self.fn(x)


def test_modules(model, fn):
    """The nn.Modules actually used at test time."""
    if model == "SCI":
        return [fn.__closure__[0].cell_contents.ha]
    if model == "R2RNet":
        net = fn.__closure__[0].cell_contents
        return [net.DecomNet, net.DenoiseNet, net.RelightNet]
    if model == "URetinex-Net++":
        return [fn.model_Decom_low, fn.model_R, fn.model_L, fn.adjust_model] + ([fn.fusion_model] if fn.fusion_model else [])
    return [fn]


@torch.no_grad()
def timeit(f, x, warm, n):
    for _ in range(warm):
        f(x)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        f(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n


def main():
    from fvcore.nn import FlopCountAnalysis
    rows = []
    for model in ALL:
        fn, _ = load_model(model, "LOL-v2-Real", model)
        mods = test_modules(model, fn)
        if model == "SCI":
            # the test output (rlist[0] = clamp(x / Ha(x), 0, 1)) uses only Ha: the tester's net(x) also runs the
            # calibration/Hb stages, which do not change it. Measured as the official inference (Ha only).
            ha = mods[0]
            fn = lambda x, ha=ha: torch.clamp(x / ha(x), 0, 1)
        for m in mods:
            m.requires_grad_(False)  # jit tracing (fvcore) rejects captured tensors that require grad
            for sub in m.modules():
                # R2RNet model.py:226 `nn.LeakyReLU(True)` sets negative_slope=True (= 1.0, an identity activation;
                # probably meant inplace=True). Eager PyTorch accepts the bool, jit tracing does not: same value as float
                if isinstance(sub, nn.LeakyReLU) and isinstance(sub.negative_slope, bool):
                    sub.negative_slope = float(sub.negative_slope)
        params = sum(p.numel() for m in mods for p in m.parameters())
        w = Wrap(fn, mods).eval()
        fca = FlopCountAnalysis(w, torch.rand(1, 3, 256, 256).cuda())
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        gflops = fca.total() / 1e9
        skipped = ";".join(sorted(fca.unsupported_ops()))
        t_small = timeit(lambda x: run_whole(fn, x), torch.rand(1, 3, 400, 600).cuda(), 10, 30)
        t_4k = timeit(lambda x: run_tiled(fn, x, tile_for(model)), torch.rand(1, 3, 2160, 3840).cuda(), 1, 3)
        rows.append({"model": model, "params_M": f"{params / 1e6:.4f}", "GFLOPs_256": f"{gflops:.3f}",
                     "s_600x400": f"{t_small:.4f}", "s_4K_tiled": f"{t_4k:.3f}", "fvcore_skipped_ops": skipped})
        print(rows[-1], flush=True)
        del fn, w
        torch.cuda.empty_cache()
    with open(RESULTS / "complexity.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
