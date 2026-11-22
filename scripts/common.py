"""Shared paths and helpers for every Assignment 4 script (identical I/O, logging and seeding for all models)."""
import os

# Before numpy is imported: OpenBLAS otherwise reserves buffers for all 12 CPU threads in every process (incl. each
# data-loader worker). Kept from Assignment 2; model computation runs in torch and is not affected.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# PyTorch >= 2.6 defaults torch.load to weights_only=True, which rejects some official checkpoints (argparse objects).
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import json  # noqa: E402
import logging  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
CKPT = ROOT / "checkpoints"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
CONFIGS = ROOT / "configs"

SEED = 42
DATASETS = ["LOL-v2-Real", "SDSD-indoor", "UHD-LL"]
MODEL_NAMES = ["Retinexformer", "SCI", "URetinex-Net++", "HVI-CIDNet", "R2RNet", "LYT-Net"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
BUDGET_HOURS = 4.0


def split_dir(dataset, split, quality):
    """split: 'train' / 'val' (our split of the official training set, scripts/make_splits.py) or 'test' (official).
    quality: 'low' or 'high'."""
    sub = {"train": "split_train", "val": "split_val", "test": "test"}[split]
    return DATA / dataset / sub / quality


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_rgb01(path):
    """RGB float32 tensor (1, 3, H, W) in [0, 1] (same values as torchvision ToTensor)."""
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def save_rgb01(tensor, path):
    """Clip a (1, 3, H, W) tensor to [0, 1] and save it as an 8-bit RGB PNG (rounded to nearest)."""
    arr = tensor[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    Image.fromarray(np.round(arr * 255.0).astype(np.uint8)).save(path)


def get_logger(log_path, mode="a"):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(str(log_path))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(log_path, mode=mode, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def log_environment(logger):
    logger.info(f"python {platform.python_version()} | torch {torch.__version__} | CUDA build {torch.version.cuda} | "
                f"GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")


CLASHING_MODULES = ("model", "models", "losses", "loss", "dataloader", "net", "network", "utils", "data", "test",
                    "eval", "measure", "multi_read_data", "operations", "genotypes")


def use_repo(folder):
    """Put one official repo first on sys.path and forget already-imported modules whose names several repos share
    (e.g. SCI's loss.py vs URetinex-Net++'s loss/ package), so the next import loads this repo's module."""
    # remove every other official repo from the path: some repos use folders without __init__.py (namespace packages,
    # e.g. URetinex-Net++'s loss/), which lose against a plain module of the same name ANYWHERE on sys.path
    p = str(folder)
    models_root = str(MODELS)
    sys.path[:] = [q for q in sys.path if q != p and not q.startswith(models_root)]
    sys.path.insert(0, p)
    for name in list(sys.modules):
        if name.split(".")[0] in CLASHING_MODULES:
            sys.modules.pop(name, None)


def metrics_module():
    """Our eval/metrics.py, loaded from its file under a unique name: several official repos have a top-level
    module called 'eval' (e.g. HVI-CIDNet's eval.py), which would shadow our package."""
    import importlib.util
    if "a4_metrics" not in sys.modules:
        spec = importlib.util.spec_from_file_location("a4_metrics", ROOT / "eval" / "metrics.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["a4_metrics"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["a4_metrics"]


def load_budget():
    """configs/budget.json: iteration counts fixed by scripts/benchmark.py before any training."""
    path = CONFIGS / "budget.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
