"""URetinex-Net++ inference with a FIXED illumination ratio, built from the official test.py `Inference` class.

The official Inference.__init__ loads the authors' checkpoints by algorithm name; here the same official loaders
(utils.load_unfolding / load_AdjustFusion / load_decom) load OUR trained checkpoints. Everything else (unfolding,
adjustment, fusion) is the official code. `input_high_img=None` -> ratio = constant (official ratio_maker); the
official default ratio=None would instead derive the ratio from the ground-truth image, which is not available at
test time.
"""
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn

from common import MODELS

REPO = MODELS / "URetinex-Net-PLUS"


def _import_official():
    cwd = os.getcwd()
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    try:
        import test as T  # official test.py (argparse only under __main__)
        from utils import load_AdjustFusion, load_decom, load_unfolding
    finally:
        os.chdir(cwd)
    return T, load_unfolding, load_AdjustFusion, load_decom


class URetinexEnhancer(nn.Module):
    def __init__(self, unfolding_path, adjust_path, ratio=5.0, decom_paths=None):
        super().__init__()
        T, load_unfolding, load_AdjustFusion, load_decom = _import_official()
        self.T = T
        self.opts = SimpleNamespace(pretrain_unfolding_model_path=str(unfolding_path),
                                    fusion_model_A_path=str(adjust_path), ratio=float(ratio))
        self.unfolding_model_opts, self.model_R, self.model_L = load_unfolding(self.opts)
        self.fusion_opts, self.adjust_model, self.fusion_model = load_AdjustFusion(self.opts)
        if decom_paths:  # only for the timing benchmark with the authors' weights (their paths are not on this PC)
            self.fusion_opts.Decom_model_low_path, self.fusion_opts.Decom_model_high_path = map(str, decom_paths)
        self.model_Decom_low, self.model_Decom_high = load_decom(self.fusion_opts)
        self.P, self.Q = T.P(), T.Q()

    # the official methods, bound to this object
    def unfolding(self, *a, **k):
        return self.T.Inference.unfolding(self, *a, **k)

    def unfolding_inference(self, *a, **k):
        return self.T.Inference.unfolding_inference(self, *a, **k)

    def adjust_and_fusion(self, *a, **k):
        return self.T.Inference.adjust_and_fusion(self, *a, **k)

    def ratio_maker(self, L, input_high_img):
        return self.T.Inference.ratio_maker(self, L, input_high_img)

    @torch.no_grad()
    def forward(self, x):
        out, _ = self.T.Inference.forward(self, x, None)  # None -> fixed ratio self.opts.ratio
        return out
