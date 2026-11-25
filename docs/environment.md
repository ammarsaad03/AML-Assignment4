# Software environment (2026-11-25)

## Versions used for all runs

| Item | Version |
|---|---|
| OS | Windows 11 Home (10.0.26200) |
| GPU | NVIDIA GeForce RTX 3060, 12 GB |
| NVIDIA driver | 610.88 |
| Python | 3.10.21 (conda env `aml4`, Miniconda) |
| PyTorch | 2.7.1, CUDA 11.8 build (`+cu118`) |
| CUDA runtime | 11.8, bundled in the PyTorch wheels (no separate CUDA toolkit installed) |
| cuDNN | 9.1.0, bundled in the PyTorch wheels |
| torchvision / torchaudio | 0.22.1+cu118 / 2.7.1+cu118 |
| NumPy | 2.2.6 |
| OpenCV | 5.0.0.93 (`opencv-python` and `opencv-python-headless`) |

The full list (124 packages, exact versions) is in `requirements_aml4.txt`.

## Packages the code actually uses

| Group | Packages |
|---|---|
| Deep learning | torch, torchvision, einops, timm, complexPyTorch (R2RNet) |
| Images and data | numpy, opencv-python, pillow, scikit-image, scipy, lmdb, natsort, PyYAML, addict, yapf (BasicSR, Retinexformer) |
| Losses and metrics | lpips, pytorch-msssim, torchmetrics |
| Complexity | fvcore (our FLOPs counter), thop (HVI-CIDNet), torchsummary (URetinex-Net++) |
| Logging and plots | tensorboard, tensorboardX (R2RNet), tqdm, matplotlib, seaborn, pandas |
| HVI-CIDNet model loading | huggingface_hub, safetensors |

Imported by the official repos but **not needed** (code paths we never run, not installed): wandb, dlib, h5py and ipdb
(Retinexformer); gradio and imquality (HVI-CIDNet); torchprofile, and tensorflow/keras in the `TensorFlow/` folder
(LYT-Net: we use its PyTorch version).
Retinexformer's `basicsr` is not pip-installed: it is used from `models/Retinexformer` (launched by `scripts/basicsr_launch.py`).

## Setting it up on Linux

1. NVIDIA driver >= 520 (any recent driver; `nvidia-smi` must work). No CUDA toolkit needed.
2. System libraries for OpenCV (Debian/Ubuntu): `sudo apt install libgl1 libglib2.0-0`
3. Environment:
   ```bash
   conda env create -f environment_aml4.yml
   conda activate aml4
   ```
   or, with any Python 3.10: `pip install -r requirements_aml4.txt` (the file contains the PyTorch cu118 index).
4. Check: `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`
   should print `2.7.1+cu118 11.8 True`.
5. Copy the whole project folder (code, `models/`, `data/`, `checkpoints/`, `configs/`, `logs/`). All paths are
   relative to the project root, so the location does not matter.
6. Run: `bash run_all.sh` (Linux version of `run_all.ps1`; same steps, re-runnable).

Notes for moving between Windows and Linux:
* Checkpoints (`.pth`, `.tar`) load on either OS. The URetinex-Net++ `run_state.json` files store checkpoint paths
  with Windows backslashes; testing on Linux would need these changed to `/` first.
* The Retinexformer option files in `configs/retinexformer/` contain absolute paths, but `train_retinexformer.py`
  regenerates them on every run, so they adapt to the new location.
* Timing and runtime numbers (benchmark, `measure_complexity.py`) depend on OS, driver and GPU. Measure every model
  for the report on the **same** machine, and don't mix Windows training times with Linux runtimes in one table
  without saying so.
* The equal-compute budget (`configs/budget.json`) was timed on the Windows RTX 3060 and is kept fixed in
  iterations/epochs. Keep it as is on Linux (`benchmark.py --reuse`); don't re-benchmark in the middle of the study.
