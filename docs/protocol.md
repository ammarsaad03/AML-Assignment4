# Training and evaluation protocol (2026-11-22)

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
| Shorter schedule | The iteration count `N` comes from the 4 h budget **including validation**: the benchmark also times one validation pass, and `N` = what fits in 4 h minus the run's validation passes (`scripts/benchmark.py`, `configs/budget.json`). `N` is **measured once by a timing benchmark before any training and then fixed**: the budget is a number of iterations, not a wall-clock limit, so other use of the PC during training only stretches the wall time and never changes how much a model is trained. |
| Settings on datasets without an official config | No model has an official UHD-LL configuration, and only Retinexformer has one for SDSD. Each model uses its own **LOL-v2-Real settings** (or its only/default settings) wherever no dataset-specific official configuration exists; Retinexformer uses its official SDSD-indoor settings on SDSD. |
| Retinexformer memory limit | The official LOL-v2-Real setting (batch 8, 256×256) needs 12.5 GB of GPU memory (> 12 GB RTX 3060; Windows then spills into system RAM: 1.6–2.7 s/it, ~3 % of the official iterations in 4 h). Decision (user, 2026-11-22): on LOL-v2-Real and UHD-LL Retinexformer keeps the official 256×256 patches with **batch 4** (9.7 GB, 0.31 s/it); learning rate and everything else unchanged. SDSD uses its official setting (batch 4, 128×128). |
| R2RNet memory limit (UHD-LL) | Measured 2026-11-23 (fresh process): R2RNet's inference needs 2.9 GB at 600×400, 5.8 GB at 960×512 and **12.3 GB for one 1024×1024 tile** (> 12 GB; spills, ~43 s per tile, ~27 h to test UHD-LL). Decision (user, 2026-11-23): **R2RNet only** uses **768×768 tiles** on UHD-LL (test) and validates on the central 768×768 region of the validation crops; the other five models keep 1024 tiles. |
| UHD-LL loading (URetinex-Net++) | The official loader returns **whole** images; the scripts move 4 whole images to the GPU per step and cut one random 48×48 (stage 4: 96×96) patch from each. On 4K JPGs a step took 0.69 s (LOL-v2 0.02–0.08 s; the other models run at the same speed on LOL-v2 and UHD-LL), i.e. 0.9 % of the official schedule in 4 h. Decision (user, 2026-11-23): **for URetinex-Net++ only**, each UHD-LL training image is cut once into a 4×4 grid of **960×540 sub-images** (lossless PNG, `scripts/make_uhd_subimages.py`): same pixels and pairs, same "one random patch per image per step" rule. Its step times are taken from its SDSD-indoor benchmark (same pipeline, 960×512 PNGs, ×540/512) instead of re-timing next to the running queue. Not applied to the other models: their speed is not limited by loading, and 16× longer epochs would distort epoch-based schedules (HVI-CIDNet's 3-epoch warm-up, R2RNet's lr drop at half of the epochs, LYT-Net's epoch-wise cosine and checkpoints). |
| LR schedule | Compressed to `N`: every milestone, period or `T_max` is multiplied by `N / N_official`. The shape (cosine, restarts, steps) is unchanged. |
| Warm-up | Kept at its **official absolute length**. It is a stability mechanism, not a schedule length: without it HVI-CIDNet collapsed to black outputs in the smoke test. |
| Multi-stage models | Every stage gets the same fraction of its official length (URetinex-Net++: 4 trainings, decom-low 2000 / decom-high 300 / unfolding 2000 / adjustment 100 epochs; R2RNet: 3 phases × 20 epochs). |
| Safeguards | Non-finite losses are counted in the log; a checkpoint with non-finite weights stops the run with an error. |
| HVI-CIDNet collapse rule | The official recipe is **seed-sensitive**: with some initialisations the intensity output is pushed below 0 early in training, its clamp then blocks all gradients and the model outputs black for the rest of the run (trial on LOL-v2-Real, 4 epochs: seeds 42 and 1 collapsed to validation SSIM 0.007, seed 7 reached 15.0 dB; the official script itself uses a random seed). Fixed rule, decided before any real run: right after the 3-epoch warm-up (epoch 4) the validation output is checked; if validation SSIM < 0.05 (black image) the run is discarded and restarted from scratch with the next seed (43, 44, ..., at most 5). Only the validation split is used; every attempt is logged (`collapsed_seeds` in run_state.json) and reported. The final run still has exactly its budgeted epochs. |
| Seed | 42 everywhere (data split, crops, initialisation). |
| Training code | Each model's **official** training step (network, loss, optimizer update) wrapped by one shared helper of ours (budget, schedule compression, checkpoints, validation, logging, resume) and one queue runner. No generic trainer framework: re-writing the official loops (SCI's alternating optimizers, URetinex-Net++'s 4 sequential trainings, R2RNet's phases, BasicSR for Retinexformer) would risk departing from the official methods. |
| Speed settings (all models) | Data-loader workers 4 with `persistent_workers`, `pin_memory`, cuDNN autotune (except where the official code disables cuDNN: URetinex-Net++, kept). **No mixed precision**: it changes the arithmetic, and divisions by illumination (SCI, Retinex models) and HVI's `atan2`/`pow` risk fp16 overflow; applying it to only some models would break equal compute. |

## 2. Data

Splits are made by `scripts/make_splits.py` (lists in `configs/splits/`). SDSD validation scenes: pair10, pair14, pair31 (150 frames).


| Dataset | Train | Validation (held out from train) | Test | Training input |
|---|---|---|---|---|
| LOL-v2-Real | 639 | 50 random pairs (seed 42) | 100 (official) | official crops per model (600×400 images) |
| SDSD-indoor | 1,505 | **3 whole scenes (both clips)**, seed 42: no frame of a val scene in training | 308 frames, 12 folders (Retinexformer split) | 960×512 frames |
| UHD-LL | 1,900 | 100 random pairs (seed 42) | 150 (official) | official random crops from the 3840×2160 JPGs (URetinex-Net++: from 960×540 sub-images of them, section 1) |

* Validation on UHD-LL uses the **central 1024×1024 crop** of each val image (full 4K validation would eat the budget).
* Full-image models: SCI (TPAMI) trains on whole images. That is kept for LOL-v2 and SDSD. On UHD-LL a 4K image does not fit in 12 GB, so
  SCI uses random **600×400** crops, the size its own loader defines (`batch_w = 600`, `batch_h = 400` in `multi_read_data.py`).
* Memory (16 GB RAM, i5-10500 with 12 threads; checked 2026-11-22): up to 4 data-loader workers (fixed per model by the
  timing benchmark), `OPENBLAS_NUM_THREADS=1` kept from Assignment 2.

## 3. Checkpoints, validation and selection

| Model | Checkpoints per run (each one validated) |
|---|---|
| Retinexformer, SCI, HVI-CIDNet, LYT-Net | 20 (every 5 % of the run; validated when saved) |
| URetinex-Net++ | 10 per training step (decom-low, decom-high, unfolding, adjustment + fusion). The 10 adjustment checkpoints are validated after training (see below). |
| R2RNet | 10 per phase (Decom, Denoise, Relight); fewer if a phase has < 10 epochs (it saves once per epoch). The Relight checkpoints are validated **after** training, so a crash between saving and validating can never leave a checkpoint unvalidated. |

≈ 450 checkpoints in total (≈ 4 GB). Each run also keeps one **resume checkpoint** (weights + optimizer + scheduler +
step, overwritten), so a crashed run continues where it stopped. Training loss is logged continuously and validation
PSNR/SSIM at every checkpoint (CSV) for the training curves.

* Supervised models (Retinexformer, URetinex-Net++, HVI-CIDNet, R2RNet, LYT-Net): checkpoint with the **best validation PSNR**.
  Multi-stage models pass the **final** checkpoint of each earlier stage to the next one (as the official pipelines do);
  selection is done in the last stage. Validation PSNR is our `eval/metrics.py` on 8-bit outputs, except Retinexformer,
  which is selected by BasicSR's own validation PSNR on the same held-out split.
* **URetinex-Net++ illumination ratio.** The network needs a target brightness ratio. Its official validation and
  `test.py` default (`ratio=None`) derive it from the **ground-truth** image, which is unavailable at test time. We use a
  **fixed ratio chosen on our validation split**: first the best adjustment checkpoint at ratio 5 (Assignment 2's value
  for URetinex-Net), then the ratio for that checkpoint from {2, 3, 4, 5, 6, 8, 10, 12, 15}. Training itself uses the
  ground truth as the official code does (supervised training).
* SCI is unsupervised (trained without ground truth), so its **final checkpoint** is used, as in Assignment 2.
* The test set is never used for any choice.

## 4. Testing (identical for all models)

* Metrics: **PSNR, SSIM, LPIPS** (Assignment 2's `eval/metrics.py`), RGB, [0, 1].
* **No GT-mean correction, no self-ensemble, no test-time tuning.** HVI-CIDNet's dataset-specific test-time scaling
  (LOL-v1 saturation ×1.3, LOL-v2 brightness ×0.8) is **switched off** for every dataset.
* LOL-v2-Real (600×400) and SDSD (960×512): whole image in one pass.
* UHD-LL (3840×2160): **the same tiled inference for all 6 models**: 1024×1024 tiles, 128 px overlap, averaged in the overlaps
  (R2RNet: 768×768 tiles, memory limit, section 1).
  Inputs are reflect-padded to each network's required multiple and cropped back.
* Output checks (`scripts/check_outputs.py`, 27 Nov, CPU, results/output_checks*.csv): colour cast vs GT (RGB gains, CIELAB a*/b* shift; the low-light input as baseline) and UHD-LL tile seams. The uniform overlap average leaves **visible seams** for the 5 models that use tile-wide context (step at the tile edges 2.6–3.8× the step at other 8-aligned positions of the same output; SCI, a per-pixel curve, none). Feathered blending (linear ramp over the overlap) tested on 10 test images: PSNR within ±0.08 dB of the uniform average (HVI-CIDNet 23.57 / 23.56 / 23.48 with ramp 128 / 256; Retinexformer 22.53 / 22.51 / 22.59), so the test protocol is kept and the seams are reported as a limitation of tiled 4K inference. The UHD-LL val→test gap is mostly the data: the test inputs are harder than our val crops (input PSNR 9.93 vs 11.06 dB; GT/low brightness ratio 2.98 vs 2.65), and Retinexformer, HVI-CIDNet and LYT-Net under-brighten the test set (gains 0.91–0.98; URetinex-Net++ 1.01–1.04).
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
| URetinex-Net++ | Validation and `test.py` default derive the illumination ratio from the ground truth | Fixed ratio chosen on validation (section 3) |
| URetinex-Net++ | Loaders created once but PyTorch restarts the 4 worker processes at every epoch (Windows spawn: ~20 s alone, ~37 s next to training, vs ~3 s of training per LOL-v2 epoch). The timing benchmark (150 steps < 1 epoch) did not see it; the LOL-v2 decom-low stage ran at ~40 s/epoch | `run_official.py` sets `persistent_workers=True` (our speed setting for all models) from 2026-11-23 20:30. LOL-v2 run: attempt 1 (slow loader, stopped at decom-low epoch 454 of 816 by user decision 2026-11-23 21:57) discarded; attempt 2 from scratch with the fix (~3.5 s/epoch). All later runs use the fix |
| Retinexformer | BasicSR's loop calls `prefetcher.reset()` (a new loader iterator) every epoch (~1,100-1,400 iterations in our configs), restarting the 4 workers (~20-37 s each time, ~1 h over the 3 runs) | `scripts/basicsr_launch.py` runs the official `basicsr/train.py` unchanged with persistent workers (trial 2026-11-23: no pause at the epoch boundary). Checked for the others: LYT-Net, SCI, HVI-CIDNet already use persistent workers in our scripts; R2RNet loads in the main process (LOL-v2 runs matched the planned time within 2 %) |
| URetinex-Net++ | Dead illumination net. `Illumination_Alone` ends in a plain ReLU and the official scripts set no seed. In the SDSD-indoor run (24–25 Nov) its random init gave L = 0 at every pixel from the first unfolding iteration (`L_tv_loss` exactly 0 for all 238 epochs; zero gradient, so no recovery). The official GT-derived ratio L_high / (L + 0.0001) then reached ~4,000–5,000, against 3–9 on LOL-v2, and the adjustment stage diverged at epoch 7 (loss ~10^21). Best val 7.20 dB. LOL-v2 was unaffected: L alive by iteration 40 | `train_uretinex.py` checks every unfolding epoch: if the epoch-average `L_tv_loss` is exactly 0, it stops the stage and restarts it from a fresh random init (max 3; partial outputs kept as `_dead_L_*`). Checked offline on both logs: SDSD flagged at epoch 0, none of LOL-v2's 816 epochs flagged. SDSD run 1 (4.87 h) is archived in `checkpoints/URetinex-Net++/SDSD-indoor/_failed_run1_dead_L` and its CSV in `logs/train/*.failed_run1.csv`. Re-run of unfolding + adjustment only, after the queue: the two decomposition stages were healthy and are kept. Wasted iterations of a dead init are not counted in the budget, which counts the iterations of the run that is used |
| (all) | Retinexformer SDSD-indoor: a diagnostic script of ours used the GPU next to the run on 25 Nov. Memory oversubscribed, and the run stalled from 04:36 to 12:21 at iteration 42,100 of 50,000 | Diagnostic stopped. No GPU diagnostics while the queue runs. Iterations and weights are unaffected; its logged wall time is not a training-time measurement (complexity and time figures come from `measure_complexity.py` and the benchmark) |
| URetinex-Net++ | Adjustment-stage ratio blow-up. The official `AdjustModel.get_ratio` uses mean(L_high / (L_low + 0.0001)) of each training patch as the target ratio. On near-black patches L_low ≈ 0, so the ratio reaches thousands. UHD-LL run 1 (26 Nov): healthy decomposition and unfolding stages (unfolding train PSNR 21.1 dB), then the adjustment stage diverged (batch loss ~5·10² at step 6,087, ~4·10⁸ at 6,280, NaN from 6,973 of 7,600) and every val PSNR was NaN. LOL-v2 (trained before this fix) never diverged (running loss ≤ 0.84) | User decision 26 Nov: `scripts/run_official.py` caps the training ratio at **20** for the adjustment stage (`MAX_RATIO` in `train_uretinex.py`). Realistic ratios are 3–9 on LOL-v2, and the test ratio is chosen from 2–15. Every capped patch is logged in `logs/train/URetinex-Net++_<dataset>.official.log`. Applies to the UHD-LL adjustment re-run and the SDSD re-run; LOL-v2 is not re-trained. UHD-LL run 1's adjustment stage is archived in `checkpoints/URetinex-Net++/UHD-LL/_failed_run1_adjust_nan`; the other three stages are kept |
| URetinex-Net++ | Official adjustment-stage `reload` never triggers (looks for the file name without `.pth`) | Resume at stage level: finished stages are skipped |
| R2RNet | `compute_vgg_loss` reloads the 59 MB VGG16 file from disk on every call (3× per step) | Loaded once and cached: same frozen weights and loss values, only faster |
| R2RNet | `R2RNet.train()` shadows PyTorch's `train(mode)`, so `.eval()` fails | Not needed: its networks have no mode-dependent layers (no BatchNorm/Dropout) |
| R2RNet | Each phase relies on earlier phases still being in memory; resume restores weights only | Earlier phases' final weights loaded before each phase (official limitation on optimizer state noted) |
| R2RNet | `predict()` saves lossy JPG | PNG for every model |
| R2RNet | `forward()` stores the last step's losses as attributes; the losses of the phases not being trained are never backpropagated, so their autograd graphs (5.2 GB) stay on the GPU. Validation in the same process then spilled into shared memory (timing benchmark: 47 min per SDSD validation pass, 3.2 h on UHD-LL) | `free_training_graph()` drops these tensors before validation (0.15 GB left); no weights change. The benchmark's spilled validation times were replaced by the clean LOL-v2 per-pixel rate (`val_s_note` in `configs/bench/`) |
| R2RNet | Decom collapse (found by the val health check, 25 Nov: every LOL-v2 and SDSD output was **grey**). The official Decom loss (reconstruction + 0.1 × mutual reconstruction + 0.1 × VGG) has no reflectance-consistency or smoothness term. RetinexNet, whose code R2RNet extends, has both. So nothing stops the sigmoid reflectance of the low image from saturating at R = 1. The 1-channel I then carries the whole image, the sigmoid gradient vanishes, and colour is lost for good. Depends on the init: 2 of 4 seeds collapsed within 3 epochs. LOL-v2 run 1: Decom/318 healthy (R std 0.31), from Decom/636 on R = 1 on 100 % of val pixels. SDSD run 1: collapsed by its first checkpoint (Decom/752). The grey outputs still scored 17.3 / 23.3 dB val PSNR | Rule in the style of the HVI-CIDNet rule (v2, user decision 26 Nov). `train_r2rnet.py` checks R_low on 8 val images: **saturation** (R > 0.99 on > 50 % of the pixels) at every Decom checkpoint, so the attempt stops at once since the collapse is permanent; **flatness** (R std < 0.05, a nearly constant R, so grey output) only at the end of the Decom phase. R starts on a flat plateau that a run can still leave (CPU seed test: seed 2042 went from R std 0.021 to 0.073 between epochs 1 and 2). Rule v1 checked flatness at every checkpoint (max 8 attempts), and it stopped all of the first UHD-LL attempts at epoch 1 (R std 0.014–0.048, archived as `_collapsed_Decom_attemptN`). A flagged attempt is archived (`_collapsed_Decom_tryN`) and Decom restarts from a fresh init with seed 42 + 1000·(N−1), up to 4 attempts. The 4th is **kept even if flagged** (`decom_kept_despite` in run_state.json) and reported as a failure of the method, so R2RNet still has a result on every dataset. Checked on the real checkpoints: all collapsed ones flagged, Decom/318 not flagged. Restart path tested end to end in a trial. Both runs are archived in `checkpoints/R2RNet/<dataset>/_failed_run1_decom_collapse` (logs in `logs/train/*.failed_run1.*`) and re-trained in full after the queue. As for URetinex-Net++, the budget counts the iterations of the run that is used |
| R2RNet | Dead Relight output (found 26 Nov: LOL-v2 run 2 gave 6.27 dB / SSIM 0.007 on **all** 10 Relight checkpoints, a black image). `RelightNet` ends in conv1×1 → **ReLU**; for most random inits conv1 is negative on every pixel from step 0, so the illumination is exactly 0 and the ReLU passes no gradient (never recovers). CPU test on LOL-v2 inputs: the init of the first runs (`R2RNet()` after seed 42) is alive; `R2RNet()` after seeds 1042/2042/3042 (the Decom-retry seeds) is dead; stand-alone `RelightNet()` draws after seed 42 + 1000 k are dead for 8 of 12 seeds. The Decom retry rule had therefore silently given LOL-v2 a dead Relight | Rule (user decision 2026-11-26, `train_r2rnet.py`): before the Relight phase the share of val pixels with output 0 is measured; above 50 % only `RelightNet` is re-drawn (stand-alone, seed 42 + 1000 k, up to 20 draws: no training is spent, and with ~70 % dead draws 4 would all fail 1 time in 4). The same share is checked at every Relight checkpoint; a run that dies during training is archived (`_dead_Relight_tryN`) and Relight restarts from a new checked draw (max 3 attempts, the last kept and reported). LOL-v2: Decom and Denoise of run 2 kept, Relight archived (`_failed_run2_relight_dead`) and redone. UHD-LL (seed-42 init, alive) unaffected |
| R2RNet | Near-grey outputs on all 3 datasets (found 27 Nov in the comparison figures; mean output CIELAB chroma 0.40 / 0.50 / 0.44 of the GT on LOL-v2 / SDSD / UHD-LL, the other supervised models 0.72–1.76, `results/output_checks.csv`). Not a pipeline bug: training and testing both feed PIL RGB / 255. Stage-by-stage check (normalised chroma = channel std / channel mean): LOL-v2 00768 input 1.00 → R_low 0.105 → denoised R 0.069 = output 0.069 (GT 0.43); UHD-LL 2142 input 0.95 → R_low 0.19 → 0.059 (GT 0.81); the reflectance of the **GT** is equally grey (R_high 0.058 / 0.106), so the Denoise phase is trained towards a grey target. With a 1-channel illumination all colour must sit in R, but the official Decom loss (L1 reconstruction of the dark low image, where colour differences are tiny in absolute value, + mutual terms + VGG) does not penalise an achromatic R enough. LOL-v2 had the full official 20 epochs per phase, so it is not a budget effect. The collapse rule checks saturation and spatial flatness of R, not its chroma | Reported as a failure of the method (critical analysis); no re-training (deadline) |
| R2RNet | SDSD-indoor run 2 (26 Nov), Decom try 2: ~15 min per epoch instead of 2.7 from epoch 3 on. The training process held 11.25 GB of GPU memory + 1 GB in shared memory (the desktop compositor held ~3 GB), i.e. the run spilled into slow shared memory | `free_training_graph()` now also runs before the per-checkpoint Decom/Relight checks. The run was stopped right after Decom/5264 (epoch 14) and resumed by the official `load()` (weights only, Adam state reset, as for any restart); ~2 min of training lost. Iterations unaffected; its wall time is not a training-time measurement. The run's `elapsed_s` (7.26 h, which also counted Decom tries 1–3 = 3.64 h) was corrected on 27 Nov to the **kept run only: 3.63 h** (Decom try 4 + Denoise + Relight + validation; train log 13094 → 26154 s); the logged value is kept as `elapsed_s_logged` |

Kept as official behaviour, reported as notes: SCI trains without shuffling (`shuffle=False`); LYT-Net calls `criterion(outputs, targets)` with the loss defined as `(y_true, y_pred)`; gradient clipping placed where it has no effect (HVI-CIDNet: before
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

The queue runs as a background job started by `run_all.ps1` (decision 2026-11-22), so its console window must stay
open. Every run is resumable from its resume checkpoint, and finished runs are skipped on restart. During the queue:
**disable sleep/hibernate and pause Windows Update** (either stops training); other use of the PC is allowed (iteration
counts are fixed, see section 1).
