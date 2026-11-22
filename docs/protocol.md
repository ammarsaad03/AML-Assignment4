# Training and evaluation protocol (draft, 2026-11-22)

**Status: approved 2026-11-22 (4 h budget, checkpoint plan).** Everything here is fixed **before any training result is seen**. Numbers marked
"est." come from the smoke tests (`aml4`, RTX 3060 12 GB, 16 GB RAM). The exact iteration counts are measured by a timing
benchmark before training (step 3) and recorded here.

## 1. Setting: equal-compute (budget-matched) benchmark

All 6 models are trained **from scratch** on each of the 3 datasets (18 runs). No official LLIE checkpoint is used. Only the
frozen ImageNet VGG networks inside the official perceptual losses are pretrained (URetinex-Net++, R2RNet, HVI-CIDNet, LYT-Net).

Every run gets the **same training budget: 4 GPU-hours on one RTX 3060**. A run is never longer than its model's official
schedule: `iterations = min(official iterations, iterations that fit in 4 h)`. This compares the methods **at equal
training cost**, a common benchmark design. It also measures how quickly each architecture learns, which matters in
practice. In the report this is the experimental setting. It is not presented as a shortcut. Our absolute numbers are not
directly comparable to the papers' numbers (those use the full schedules, other GPUs and sometimes test-set
selection). The model-vs-model comparison is fair because the conditions are identical.

Everything else is **official**: architecture, loss and loss weights, optimizer and learning rate, batch size, patch size,
augmentation.

| Rule | How |
|---|---|
| Shorter schedule | The iteration count `N` comes from the 4 h budget (≈ 10 % is reserved for validation). `N` is **measured once by a timing benchmark before any training and then fixed**: the budget is a number of iterations, not a wall-clock limit, so other use of the PC during training only stretches the wall time and never changes how much a model is trained. |
| Settings on datasets without an official config | No model has an official UHD-LL configuration, and only Retinexformer has one for SDSD. Each model uses its own **LOL-v2-Real settings** (or its only/default settings) wherever no dataset-specific official configuration exists; Retinexformer uses its official SDSD-indoor settings on SDSD. |
| LR schedule | Compressed to `N`: every milestone, period or `T_max` is multiplied by `N / N_official`. The shape (cosine, restarts, steps) is unchanged. |
| Warm-up | Kept at its **official absolute length**. It is a stability mechanism, not a schedule length: without it HVI-CIDNet collapsed to black outputs in the smoke test. |
| Multi-stage models | The budget is split across stages in the official proportion (URetinex-Net++: 3 stages; R2RNet: 3 phases). |
| Seed | 42 everywhere (data split, crops, initialisation). |
| Training code | Each model's **official** training step (network, loss, optimizer update) wrapped by one shared helper of ours (budget, schedule compression, checkpoints, validation, logging, resume) and one queue runner. No generic trainer framework: re-writing the official loops (SCI's alternating optimizers, URetinex-Net++'s 4 sequential trainings, R2RNet's phases, BasicSR for Retinexformer) would risk departing from the official methods. |
| Speed settings (all models) | Data-loader workers 4 with `persistent_workers`, `pin_memory`, cuDNN autotune (except where the official code disables cuDNN: URetinex-Net++, kept). **No mixed precision**: it changes the arithmetic, and divisions by illumination (SCI, Retinex models) and HVI's `atan2`/`pow` risk fp16 overflow; applying it to only some models would break equal compute. |

## 2. Data

| Dataset | Train | Validation (held out from train) | Test | Training input |
|---|---|---|---|---|
| LOL-v2-Real | 639 | 50 random pairs (seed 42) | 100 (official) | official crops per model (600×400 images) |
| SDSD-indoor | train folders minus val scenes | **3 whole scenes (both clips)**, seed 42: no frame of a val scene in training | 308 frames, 12 folders (Retinexformer split) | 960×512 frames |
| UHD-LL | 1,900 | 100 random pairs (seed 42) | 150 (official) | official random crops from the 3840×2160 JPGs |

* Validation on UHD-LL uses the **central 1024×1024 crop** of each val image (full 4K validation would eat the budget).
* Full-image models: SCI (TPAMI) trains on whole images. That is kept for LOL-v2 and SDSD. On UHD-LL a 4K image does not fit in 12 GB, so
  SCI uses random **600×400** crops, the size its own loader defines (`batch_w = 600`, `batch_h = 400` in `multi_read_data.py`).
* Memory (16 GB RAM, i5-10500 with 12 threads; checked 2026-11-22): up to 4 data-loader workers (fixed per model by the
  timing benchmark), `OPENBLAS_NUM_THREADS=1` kept from Assignment 2.

## 3. Checkpoints, validation and selection

| Model | Checkpoints per run (each one validated) |
|---|---|
| Retinexformer, SCI, HVI-CIDNet, LYT-Net | 20 (every 5 % of the run) |
| URetinex-Net++ | 40 = 10 per training step (decom-low, decom-high, unfolding, adjustment + fusion) |
| R2RNet | 30 = 10 per phase (Decom, Denoise, Relight) |

≈ 450 checkpoints in total (≈ 4 GB). Each run also keeps one **resume checkpoint** (weights + optimizer + scheduler +
step, overwritten), so a crashed run continues where it stopped. Training loss is logged continuously and validation
PSNR/SSIM at every checkpoint (CSV) for the training curves.

* Supervised models (Retinexformer, URetinex-Net++, HVI-CIDNet, R2RNet, LYT-Net): checkpoint with the **best validation PSNR**.
  Multi-stage models pass the **final** checkpoint of each earlier stage to the next one (as the official pipelines do);
  selection is done in the last stage.
* SCI is unsupervised (trained without ground truth), so its **final checkpoint** is used, as in Assignment 2.
* The test set is never used for any choice.

## 4. Testing (identical for all models)

* Metrics: **PSNR, SSIM, LPIPS** (Assignment 2's `eval/metrics.py`), RGB, [0, 1].
* **No GT-mean correction, no self-ensemble, no test-time tuning.** HVI-CIDNet's dataset-specific test-time scaling
  (LOL-v1 saturation ×1.3, LOL-v2 brightness ×0.8) is **switched off** for every dataset.
* LOL-v2-Real (600×400) and SDSD (960×512): whole image in one pass.
* UHD-LL (3840×2160): **the same tiled inference for all 6 models**: 1024×1024 tiles, 128 px overlap, averaged in the overlaps.
  Inputs are reflect-padded to each network's required multiple and cropped back.
* Efficiency: parameters, FLOPs (256×256), runtime at 600×400 (as in Assignment 2) and at 4K (tiled).

## 5. Official-code issues fixed in our scripts (repos are never edited)

| Model | Issue | Our handling |
|---|---|---|
| LYT-Net | Validates on the **test set**, keeps the best **test-PSNR** checkpoint, PSNR/SSIM with **GT-mean** | Our val split, plain PSNR |
| HVI-CIDNet | Validates on the **test set**; LOL-v2 loader length hard-coded to 685 (4 pairs never used) | Our val split; real length |
| HVI-CIDNet | Test-time dataset-specific scaling | Off (section 4) |
| R2RNet | Decom-phase evaluation always crashes (R and I concatenated vs GT width) | Skip that monitoring-only PSNR |
| R2RNet, LYT-Net, SCI | Hard-coded or placeholder data paths; R2RNet expects LSRW's `Huawei/Nikon/*.jpg` | Paths passed by our scripts |
| URetinex-Net++ | Checkpoint names with `:` and > 260 characters (Windows) | `scripts/run_official.py` (names only) |
| all | PyTorch ≥ 2.6 `torch.load` default | `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` |

Kept as official behaviour, reported as notes: gradient clipping placed where it has no effect (HVI-CIDNet: before
`backward()`; SCI: after `step()`); R2RNet's shuffle works on a copy, so the order is fixed.

## 6. Time estimates

Official-schedule times are estimated from the smoke-test speeds (est.). Budget runs are ≤ 4 h by construction.

| Model | Official schedule | Official time est. LOL-v2 / SDSD / UHD-LL | Our run |
|---|---|---|---|
| Retinexformer | 150k it (LOL-v2, patch 256, batch 8); 50k it (SDSD, patch 128, batch 4) | ~21 h / **~1.5 h** / ~21 h+ | 4 h / **official** / 4 h |
| SCI (TPAMI) | 3,000 epochs, batch 1, whole images | ~69 h / ~250 h / ~200 h | 4 h each |
| URetinex-Net++ | 3 stages: decom 2,000 (+300) ep, unfolding 2,000 ep, adjustment 100 ep, batch 4 | tens of hours each (measured in step 3) | 4 h each (split over stages) |
| HVI-CIDNet | 1,000 epochs, batch 8, crop 256, 3-epoch warm-up | ~19 h / ~48 h / ~56 h | 4 h each |
| R2RNet | 3 phases × 20 epochs, batch 4, patch 96 | **~2 h** / ~5 h / ~6 h | **official** / 4 h / 4 h |
| LYT-Net | 1,500 epochs, batch 1, crop 256 | ~72 h / ~170 h / ~210 h | 4 h each |

**Total ≈ 66 h of training + ≈ 8 h validation/testing ≈ 3.1 days of GPU time.** Running the official schedules would take
over 1,000 h (6+ weeks).

## 7. Calendar (deadline 30 November)

| Day | Work |
|---|---|
| Sun 23 Nov | Write the 6 training wrappers, the tiled tester and a queue runner. Timing benchmark (~1 h) to fix every `N`, recorded here **before** training. Start the queue in the evening. |
| 23 to 26 Nov | Queue runs the 18 trainings back to back, unattended (LOL-v2 first, then SDSD, then UHD-LL). Meanwhile: write the model and dataset sections of the report. |
| Thu 27 Nov | Buffer for any failed run. Test all 18 models; metrics and efficiency. |
| Fri 28 Nov | Tables, model–dataset comparison table, figures, analysis. |
| Sat 29 Nov | Finish the report. |
| Sun 30 Nov | Submit. |

The queue is started from the Claude Code session as a background job (decision 2026-11-22), so VS Code must stay
open. Every run is resumable from its resume checkpoint, and finished runs are skipped on restart. During the queue:
**disable sleep/hibernate and pause Windows Update** (either stops training); other use of the PC is allowed (iteration
counts are fixed, see section 1).
