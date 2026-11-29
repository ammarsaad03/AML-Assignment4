# Retinex-Centred Low-Light Image Enhancement under an Equal Compute Budget

Advanced Machine Learning — Assignment 4 (Option 1: Recent Models and Datasets) · Ammar Saad · November 2026

Six recent low-light image enhancement (LLIE) models are trained **from scratch** with their official code on three
recent paired datasets (18 runs) under one protocol — the same budget of 4 GPU-hours per run, checkpoint selection on a
held-out validation split, no ground-truth-mean correction at test time — and compared on accuracy, colour fidelity and
efficiency.

**Report:** [report/AML_Assignment4_Report.pdf](report/AML_Assignment4_Report.pdf)
(Word version: [report/AML_Assignment4_Report.docx](report/AML_Assignment4_Report.docx)) ·
**Protocol and every deviation:** [docs/protocol.md](docs/protocol.md)

## Models

| Model | Paper | Official code (commit used) |
|---|---|---|
| Retinexformer | ICCV 2023, doi:10.1109/ICCV51070.2023.01149 | [caiyuanhao1998/Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) @ 1e9a0ef |
| SCI | IEEE TPAMI 2025, doi:10.1109/TPAMI.2025.3586712 | [vis-opt-group/SCI](https://github.com/vis-opt-group/SCI) @ f6f88fd (TPAMI version) |
| URetinex-Net++ | IEEE TPAMI 2025, doi:10.1109/TPAMI.2024.3524538 | [AndersonYong/URetinex-Net-PLUS](https://github.com/AndersonYong/URetinex-Net-PLUS) @ 94926c2 |
| HVI-CIDNet | CVPR 2025, doi:10.1109/CVPR52734.2025.00533 | [Fediory/HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet) @ eb43d7d |
| R2RNet | JVCIR 2023, doi:10.1016/j.jvcir.2022.103712 | [JianghaiSCU/R2RNet](https://github.com/JianghaiSCU/R2RNet) @ cf59012 |
| LYT-Net | IEEE SPL 2025, doi:10.1109/LSP.2025.3563125 | [albrateanu/LYT-Net](https://github.com/albrateanu/LYT-Net) @ cf9037f (PyTorch version) |

## Datasets

| Dataset | Source | Pairs (train / test) | Resolution | Our split (train / val / test) |
|---|---|---|---|---|
| LOL-v2-Real | IEEE TIP 2021, doi:10.1109/TIP.2021.3050850 | 689 / 100 | 600×400 | 639 / 50 / 100 |
| SDSD-indoor | ICCV 2021, doi:10.1109/ICCV48922.2021.00956 (static version of SNR-Aware, CVPR 2022) | 1,655 / 308 frames | 1920×1080 → 960×512 | 1,505 / 150 (3 whole scenes) / 308 |
| UHD-LL | ICLR 2023, arXiv:2302.11831 | 2,000 / 150 | 3840×2160 | 1,900 / 100 / 150 |

## Results (test sets, best per column in bold)

| Model | LOL-v2-Real PSNR / SSIM / LPIPS | SDSD-indoor PSNR / SSIM / LPIPS | UHD-LL PSNR / SSIM / LPIPS |
|---|---|---|---|
| Retinexformer | **20.88** / **0.830** / 0.181 | **28.86** / 0.868 / 0.140 | 21.86 / 0.832 / 0.286 |
| SCI | 15.47 / 0.525 / 0.336 | 17.50 / 0.696 / 0.317 | 16.21 / 0.576 / 0.524 |
| URetinex-Net++ | 16.38 / 0.773 / 0.189 | 20.44 / 0.750 / 0.207 | 18.02 / 0.807 / 0.345 |
| HVI-CIDNet | 19.66 / 0.817 / **0.171** | 26.24 / **0.878** / **0.129** | **22.26** / **0.870** / **0.219** |
| R2RNet | 18.06 / 0.712 / 0.565 | 25.34 / 0.815 / 0.318 | 16.51 / 0.787 / 0.512 |
| LYT-Net | 19.60 / 0.810 / 0.176 | 28.03 / 0.870 / 0.139 | 20.06 / 0.834 / 0.301 |

Efficiency of the test-time networks (RTX 3060):

| Model | Params (M) | GFLOPs (256×256) | 600×400 (s) | 4K tiled (s) |
|---|---|---|---|---|
| Retinexformer | 1.6057 | 16.72 | 0.104 | 6.82 |
| SCI | 0.0003 | 0.02 | 0.006 | 0.36 |
| URetinex-Net++ | 0.3724 | 57.78 | 0.088 | 5.64 |
| HVI-CIDNet | 1.9756 | 7.91 | 0.090 | 5.31 |
| R2RNet | 21.0287 | 611.57 | 0.653 | 37.73 |
| LYT-Net | 0.0449 | 1.84 | 0.032 | 18.37 |

Figures (comparisons of all six models, per-model input/output/ground truth, training curves, colour checks, tile
seams) are in [results/figures/](results/figures/); per-image metrics are in `results/*_metrics.csv`.

## Protocol in short

* Official architecture, loss, optimiser, batch and patch size for every model; only the schedule length differs:
  `min(official, what fits in 4 GPU-hours)`, fixed in iterations by a timing benchmark before training
  (`configs/budget.json`). Learning-rate schedules are compressed, warm-ups kept. Seed 42.
* Validation splits are held out from the official training sets; the test sets are never used for selection.
* Testing: PSNR, SSIM, LPIPS (AlexNet) on 8-bit outputs; no GT-mean correction, no self-ensemble, no test-time tuning.
  UHD-LL is processed in 1024×1024 tiles with 128-pixel overlap (R2RNet: 768×768, memory limit).
* The official repositories are never edited; fixes for bugs and Windows issues live in our wrapper scripts
  (listed in [docs/protocol.md](docs/protocol.md), section 5).

## Repository layout

```
scripts/        training wrappers (train_<model>.py), benchmark.py, run_queue.py, test_models.py,
                measure_complexity.py, check_outputs.py, make_figures.py, make_report.py, export_report.ps1
configs/        budget.json, timing benchmarks, data splits, per-model option files
eval/metrics.py PSNR / SSIM / LPIPS (as in Assignment 2)
docs/           protocol.md (setting, rules, incidents), environment.md
results/        test_summary.csv, complexity.csv, output_checks*.csv, per-image metrics, figures/
logs/           training logs and per-checkpoint CSVs (logs/train), queue and benchmark logs
report/         the report (PDF and Word)
run_all.ps1     the full pipeline: benchmark -> 18 trainings -> testing -> complexity
```

## Reproducing

1. Environment: `conda env create -f environment_aml4.yml` (Python 3.10, PyTorch 2.7.1 + CUDA 11.8);
   see [docs/environment.md](docs/environment.md).
2. Clone the six official repositories into `models/` at the commits listed above (folder names as in the table;
   URetinex-Net++ in `models/URetinex-Net-PLUS`). R2RNet's VGG-16 weights come from the link in its README.
3. Datasets into `data/_downloads/`: LOL-v2 and SDSD-indoor from the links in the Retinexformer README, UHD-LL from its
   [project page](https://li-chongyi.github.io/UHDFour/). Then `python scripts/prepare_data.py` and
   `python scripts/make_splits.py` (and `python scripts/make_uhd_subimages.py` for URetinex-Net++ on UHD-LL).
4. `powershell -ExecutionPolicy Bypass -File run_all.ps1` (Linux: `run_all.sh`) — about three days on one RTX 3060.
5. `python scripts/check_outputs.py`, `python scripts/make_figures.py`, `python scripts/make_report.py`, then
   `scripts/export_report.ps1` for the PDF.

Hardware used: NVIDIA RTX 3060 12 GB, Intel i5-10500, 16 GB RAM, Windows 11.
