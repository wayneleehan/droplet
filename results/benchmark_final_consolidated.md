# Droplet 3D source estimation — consolidated final report

Compiled from the six benchmark reports (`results/benchmark_step1_step2.md`, `benchmark_step3a.md`, `benchmark_step3b_final.md`, `benchmark_stage1_external.md`, `benchmark_stage2_retrain.md`, `benchmark_stage2c_encoder.md`) and their summary / per-scene files. No training was run for this report. The test-100 numbers in §2c and in the figure were recomputed from the per-scene CSVs (joined on scene id, with GT checked to agree across stages). They match the stage reports to 2 dp. All distances are in mm. E_XY is the planar error, |dZ| = |ẑ − Z0|, E_3D is the 3D Euclidean error, and Z bias = mean signed ẑ − Z0.

## 1. Executive summary

**Task.** Estimate the 3D source point (X0, Y0, Z0) of a blood-spatter-like droplet pattern from a single top-down image of an A4 page. Most sources lie off the page, and Z0 ranges from 100 to 300 mm. **Data:** synthetic renders from one generator, with 96 "old" scenes plus 290 "new" scenes (different seed, no duplicates or leakage, same distributions). The locked test set is **test-100**: 100 of the new scenes, Z0-stratified, fixed before any model saw the new data and never used for training or selection. The development path ran from a naive image regressor (23.1 mm CV) to a physics-structured, zero-GT pipeline: drop detector → per-drop micro-physics encoder (direction, α, W, L, tail, counts) → differentiable Cauchy-IRLS ray intersection for XY plus a Set Transformer (ST) for Z ("hybrid").

**Best model:** Stage 2c Phase 3, a 5-model ensemble with 4-rotation TTA. **Test-100 E_3D = 2.99 mm** (bootstrap 95 % CI [2.50, 3.52], median 2.06), with E_XY 0.82, |dZ| 2.67 and Z bias +0.39. The best single model reaches 3.67 mm.

**Main levers, by effect size on held-out data:**
1. Physics-structured per-drop pipeline instead of a whole-image regressor: 23.1 → 5–6 mm (CV).
2. Ensembling the 5 fold models: −1.1 to −1.6 mm.
3. More training scenes for the ST: −0.5 to −1.2 mm.
4. Encoder retrain on 3× more drops: −0.5 to −0.6 mm (single).
5. Phase 3 end-to-end fine-tuning: −0.3 to −1.0 mm, depending on stage.
6. TTA: −0.16 to −0.77 mm for single models, ≈ 0 once ensembled.

Z dominates the remaining error everywhere.

## 2. Progress table

Each sub-table uses one evaluation set. **Do not compare numbers across sub-tables without these labels**: the CV fold sd describes different scenes per fold, while the external "± sd" is the spread of 5 models on the same scenes.

### 2a. 96-scene 5-fold CV (OOF, one prediction per scene; mean ± sd of 5 fold means, (pooled median))

| Milestone | GT at test time | E_XY | \|dZ\| | E_3D | Z bias |
|---|---|---|---|---|---|
| Train-fold mean predictor | — | 230.62 | 51.79 | 239.39 ± 14.45 (246.25) | −0.01 |
| 0A pure geometry (RANSAC + r·tanα), noisy oracle input | noisy drop metadata | 11.90 | 46.87 | 50.01 ± 7.91 (47.56) | +46.82 |
| Step 2 naive E2E ConvNeXt-S (final epoch) | none | 18.09 | 12.46 | 23.12 ± 3.13 (19.26) | +0.86 |
| 0B-3 oracle full physics ST, noisy input (3°/5 %) | noisy drop metadata | 10.15 | 8.64 | 14.54 ± 3.26 (10.20) | +0.36 |
| 0B-3 oracle full physics ST, clean input | exact drop metadata | 0.00 | 3.47 | 3.47 ± 0.87 (2.21) | −0.49 |
| Step 3A hybrid (ConvNeXt-S encoder + TTA, IRLS XY + ST Z) | GT drop centres | 1.41 | 4.68 | 5.14 ± 1.10 (3.76) | +0.25 |
| Step 3A hybrid, no TTA (attribution A2) | GT drop centres | 2.27 | 5.79 | 6.59 ± 1.06 (5.26) | — |
| Step 3B Phase 2 (frozen detector + encoder), hybrid | none | 1.79 | 5.31 | 5.94 ± 1.05 (3.62) | +0.67 |
| Step 3B Phase 2 + TTA | none | 1.17 | 4.93 | 5.29 ± 1.66 (3.27) | +1.02 |
| Step 3B Phase 3 (joint E2E fine-tune), hybrid | none | 1.78 | 4.80 | 5.43 ± 1.21 (4.29) | +0.07 |
| Step 3B Phase 3 + TTA | none | 1.18 | 4.51 | 4.81 ± 1.26 (3.86) | +0.65 |

### 2b. All 290 new scenes, external test of the 96-scene CV models (Stage 1, no retraining)

Single = mean ± sd over the 5 fold models. Ens = per-scene mean of the 5 predictions.

| Model (hybrid) | single E_XY / \|dZ\| | single E_3D | ens E_XY / \|dZ\| | ens E_3D [95 % CI] | Z bias |
|---|---|---|---|---|---|
| Naive E2E | 20.58 / 14.74 | 26.46 ± 1.03 | 19.00 / 14.36 | 24.83 [23.14, 26.63] | +0.47 |
| 0B-3 oracle noisy / clean | 9.29 / 10.05 · 0 / 3.25 | 15.07 · 3.25 | — | 14.65 · 3.12 | — |
| Stage 1 Phase 2 | 2.10 / 5.69 | 6.50 ± 0.56 | 1.42 / 4.37 | 4.86 [4.40, 5.35] | +0.96 |
| Stage 1 Phase 2 + TTA | 1.32 / 5.43 | 5.85 ± 0.62 | 1.04 / 4.12 | 4.46 [4.03, 4.91] | +0.99 |
| Stage 1 Phase 3 | 2.05 / 4.99 | 5.81 ± 0.37 | 1.43 / 3.62 | 4.23 [3.82, 4.65] | +0.52 |
| Stage 1 Phase 3 + TTA | 1.34 / 4.81 | 5.26 ± 0.37 | 1.10 / 3.74 | 4.12 [3.74, 4.52] | +0.63 |

### 2c. Locked test-100 (single = per-scene mean over the 5 models; CI = 10 000-scene bootstrap)

| Model (hybrid) | train scenes | single E_XY / \|dZ\| | single E_3D [CI] | ens E_XY / \|dZ\| | **ens E_3D** [CI] | Z bias |
|---|---|---|---|---|---|---|
| Naive E2E | 77/fold | 20.69 / 15.34 | 26.73 | 19.12 / 14.89 | 25.09 [21.94, 28.47] | +0.57 |
| 0A geometry, noisy (deterministic) | — | — | — | 12.53 / 47.48 | 52.29 | +46.93 |
| 0B-3 oracle, noisy input | 77/fold | 8.52 / 9.91 | 14.33 | 8.33 / 9.64 | 13.91 | −2.49 |
| 0B-3 oracle, clean input ("floor") | 77/fold | 0 / 3.20 | 3.20 | 0 / 3.11 | 3.11 | +0.34 |
| Stage 1 P2 / + TTA | 77/fold | 2.21 / 5.25 · 1.36 / 4.99 | 6.14 · 5.48 | 1.69 / 3.83 · 1.10 / 3.55 | 4.54 · 3.99 | +0.57 · +0.90 |
| Stage 1 P3 / + TTA | 77/fold | 2.20 / 4.54 · 1.39 / 4.40 | 5.52 · 4.92 | 1.75 / 3.16 · 1.17 / 3.26 | 4.01 · 3.74 [3.17, 4.37] | +0.11 · +0.28 |
| Stage 2 P2 / + TTA (ST retrain) | 286 | 2.21 / 4.08 · 1.36 / 3.75 | 5.04 · 4.27 | 1.69 / 3.09 · 1.10 / 3.06 | 3.84 · 3.49 | +0.16 · +0.33 |
| Stage 2 P3 / + TTA | 286 | 1.89 / 3.77 · 1.24 / 3.74 | 4.58 · 4.18 | 1.52 / 2.89 · 1.08 / 2.73 | 3.52 · 3.17 [2.66, 3.73] | +0.03 · +0.09 |
| Stage 2c P2 / + TTA (encoder retrain) | 286 | 1.42 / 4.11 · 1.15 / 4.11 | 4.64 · 4.48 | 1.16 / 3.65 · 1.05 / 3.72 | 4.04 · 4.04 | +0.79 · +0.91 |
| **Stage 2c P3 / + TTA** | 286 | 1.37 / 3.41 · 0.97 / 3.33 | 3.95 · **3.67** [3.21, 4.17] | 1.03 / 2.58 · 0.82 / 2.67 | 3.01 · **2.99** [2.50, 3.52] | +0.35 · +0.39 |

Paired on test-100 (Stage 2c P3 ens + TTA minus B): vs Stage 1 P3 ens + TTA −0.74 [−1.25, −0.21]; vs Stage 2 P3 ens + TTA −0.18 [−0.58, +0.23] (n.s.); vs the same ensemble without TTA −0.02 [−0.28, +0.25]; vs its own single + TTA −0.67 [−0.83, −0.53]. Figure: `qc/final/progress.png` (values in `qc/final/progress_values.csv`).

## 3. Overfitting and learning-rate findings

- **CV vs external (Stage 1).** On 290 unseen scenes, single-model E_3D is 0.4–0.6 mm (8–10 %) above the CV estimate in every configuration. Every 95 % CI of the difference includes 0 (Mann–Whitney p 0.08–0.33), and half the gap comes from a higher Z0 mix in the new batch. On test-100 the gap is ≤ 0.13 mm for Phase 3. The **naive E2E regressor degrades most** (+3.35 mm [−0.05, +6.56]), which points to image-level memorisation. The physics pipeline and the oracles transfer cleanly.
- **Phase 2 ST (Stage 2 / 2c).** In loss terms the ST overfits early: held-out val loss bottoms out at epochs 11–45 and then rises by 0.02–0.07, mostly in the ST x/y residuals, which the hybrid does not use. Held-out **val E_3D keeps falling to epochs 360–490**, and the final epoch is within 0.03–0.10 mm of the minimum, so the final-epoch checkpoints show no late degradation. The train/val loss ratio shrinks with data (9.4× → 5.5× → 2.9× for N = 77/150/243), the signature of a variance-limited model. Over-training N = 77 to 2160 epochs (train loss 0.007, val/train ratio 42×) still leaves val E_3D flat.
- **Phase 3 (E2E) and encoders do not overfit.**
  - Phase 3 held-out val: Stage 2 ratio 1.15, minimum at the final epoch. Stage 2c ratio 1.04, final within +0.015 of the minimum.
  - Stage 2c encoders: val minimum in the last 4 epochs, train/val gap ≤ 0.05 (stage A was still improving at the end).
  - Phase 3 shows an optimisation transient at the LR peak (epochs 1–4, visible on the training scenes too) that recovers well before the final epoch.
- **LR schedules.** These were checked per optimizer step in every Stage 2 / 2b / 2c run:
  - Phase 2: cosine 1e-3 → ≤ 3e-10.
  - Phase 3: 1-epoch warm-up, then cosine to 0 for all 5 param groups.
  - Encoders: 5 % warm-up, then cosine to the recipe's 1 % floor. This is by design and is not decayed to 0.

  The Step 2–3B runs used final-epoch weights, but their reports do not document an LR check.
- **Data vs steps.** The Phase 2 learning curve is still falling at N = 286 (single |dZ| 4.82 → 4.08; N286 − N243 −0.20 no-TTA, −0.39 TTA). The equal-step control (all N at 10 800 steps, plus N = 286 at 3006 steps) leaves the gain essentially unchanged (N286 − N77 −0.60 to −0.75 mm). More steps at fixed N give nothing (|Δ| ≤ 0.22, n.s.). **The gain comes from data.**

## 4. What mattered and what did not

**Mattered (ranked by held-out effect):**

| # | Lever | Effect on E_3D | Evidence |
|---|---|---|---|
| 0 | Physics-structured per-drop pipeline (detector + micro-encoder + IRLS/ST) vs naive E2E | 23.12 → 5.94 (P2) / 5.14 (GT centres) | CV; per-drop vision beats the 3°/5 % oracle noise (axial median 0.31° vs 1.96°) |
| 1 | 5-model ensemble | −1.1 to −1.6 (Stage 1, 290 scenes, 100 % of scenes improved, p ≈ 3e-49); −0.67 to −0.94 (Stage 2c P3, test-100) | §2b/§2c |
| 2 | More scenes for the ST (77 → 286) | single −0.75 to −1.21, ens −0.49 to −0.71 (all 8 cells significant) | Stage 2; confirmed by the equal-step control |
| 3 | Encoder retrain on about 6k drops (from 2.1k) | P3 single −0.63 / −0.51, ens −0.51 (no TTA); ens + TTA −0.18 n.s. Per-drop axial −43 %, α −27 % | Stage 2c |
| 4 | Phase 3 E2E fine-tuning | CV −0.50 (n.s.); 290 external −0.64 ens (p 4e-6); Stage 2 −0.31 ens (n.s.); Stage 2c −0.7 to −1.05 (partly repairs the Phase 2 stacking problem) | §2 |
| 5 | 4-rot TTA | single −0.16 to −0.77 (test-100); after ensembling −0.41 (S1 P2), −0.11 (S1 P3, n.s.), −0.02 (S2c P3) | TTA and ensembling largely overlap |

**Did not matter or hurt:**
- **Train-time feature jitter** (2°/2 %) roughly doubles E_3D (5.15 → 10.59) when the real errors are smaller than the jitter.
- **The 128-d embedding input to the ST** overfits (20.73 mm).
- **ST attention** is near-uniform (attention × K 0.92–1.12), so the ST pools almost evenly and the IRLS weights carry the selectivity.
- **The detector is not a bottleneck:**
  - P@4 0.998, R@4 0.973, centre error 0.1 mm.
  - GT centres instead of detected ones change E_3D by +0.01 mm (n.s.).
  - Using all raw detections is no worse than the matched-only oracle subset.
- **Other things with no gain:**
  - More optimizer steps.
  - A 10-model P2 + P3 ensemble (+0.03 to +0.18 vs P3 alone).
  - A median ensemble (worse than the mean ensemble).
  - DINOv3-S + LoRA (worse than ConvNeXt-S: 8.26 vs 5.15).
  - STs retrained on TTA features (5.99 vs 5.29).
  - The learnable IRLS scalars (stayed at their init values).

## 5. Caveats and limitations

- **Synthetic only.** One generator, with a different seed for the new batch. Generalisation to new scenes is shown, domain shift is not. No real photograph has been evaluated.
- **Edge margin uses a generator labelling rule.** `truncated` is True exactly when the drop centre is ≤ 191.5 px from the page edge. The detector's 190–200 px margin exploits this (it drops about 1 % of legitimate drops; fold 2's 190 px margin admits FPs). This will not transfer to real photos.
- **"D4 TTA" is 4-rotation TTA** (rot90 × 4, no flips) in every report.
- **Phase 3 uses one seed per k.** Single-model spread (Stage 2: 4.24–5.08) is comparable to several of the reported differences. The Phase 3 ensemble effectively mixes the fold and seed effects.
- **Phase 2 stacking in Stage 2c.** With clean OOF features, all 15 STs see identical training inputs. This loses ensemble diversity and the ST_k ↔ encoder_k adaptation. Stage 2c P2 ensemble Z degrades (|dZ| 3.65 vs 3.09, Z bias +0.8, ens + TTA +0.55 worse than Stage 2), although held-out val improved. Phase 3 masks the problem; it is not fixed.
- **Noise-rule threshold edge case.** The Phase 3 per-drop-noise switch (in-sample axial error < 0.63°) flipped ON only for Stage 2c k3 (0.623°). k3 is the weakest Phase 3 model (4.45 vs 3.69–4.01).
- **Z bias.** It is positive in almost every configuration. Stage 2c P3 ens shows +0.35 / +0.39, versus +0.03 / +0.09 for Stage 2 P3. Errors grow with Z0 and with few drops (< 15 drops: 5–7 mm).
- **The "floor" is not a floor any more.** The 0B-3 clean oracle (test-100 ens 3.11) was trained on 77 scenes per fold. The best vision model (2.99) now beats it, so it is not a lower bound for 286-scene training.
- **Phase 3 per-drop outputs drift** (α MAE about 2×, L / tail 2–3× worse): the Phase 3 per-drop heads are no longer reliable physical measurements.
- **Latency** (RTX 4080 SUPER, bf16, batch 1, K = 27 drops): single model about 70 ms without TTA and 235 ms with TTA. A 5-model ensemble costs 5× (about 0.35 s / 1.2 s). Latency scales roughly linearly with K (145 ms at K = 62). It was measured on Stage 1 checkpoints; Stage 2c uses the same architecture but was not re-timed.

## 6. Recommended next steps (prioritised)

1. **More data.** The learning curve is not saturated at 286 scenes and the gain is from data, not steps. Generate more scenes, retrain encoder + ST, and keep test-100 locked.
2. **Multi-seed Phase 3** (≥ 3 seeds per k) to separate seed and fold variance, and fix the noise rule's hard threshold (k3).
3. **Fix Phase 2 stacking.** Options: per-encoder OOF features (train ST_k on encoder_k-style features), a mix of OOF and encoder_k features, or feature-noise matching. **Select only on the internal val**, never on test-100.
4. **Real-photo domain test:** a small labelled set of real stains on paper (lighting, texture, perspective, page cropping), before any further synthetic tuning.
5. **Edge handling without the generator rule:** learned truncation / validity at the page border, evaluated on scenes with drops touching the edge.
6. Secondary items: Z-bias correction (calibrated on internal val), a cheaper deployment (distil the ensemble or share the detector), and anti-forgetting for Phase 3 per-drop heads if physical outputs are needed.

## 7. Artefact index

- **Reports:** `results/benchmark_step1_step2.md`, `benchmark_step3a.md`, `benchmark_step3b_final.md`, `benchmark_stage1_external.md`, `benchmark_stage2_retrain.md`, `benchmark_stage2c_encoder.md`, this file.
- **Summaries / per-scene:**
  - `results/stage1_external/{summary.json,per_scene_single.csv,per_scene_ensemble.csv,latency_*.json}`
  - `results/stage2_retrain/{summary.json,phase{2,3}_per_scene_{single,ensemble}.csv,phase{2,3}_lr_steps.csv}`
  - `results/stage2c_encoder/{summary.json,tables.txt,phase{2,3}_per_scene_*.csv,perdrop_*.csv.gz}`
  - `results/stage2b_lc_control/{summary.json,tables.txt}`
  - `results/{oracle,naive_e2e,step3a,step3b}/`
- **Checkpoints:**
  - `runs/naive_e2e/`, `runs/step3a/{convnext_small,dinov3_s_lora}/`
  - `runs/step3b/{detector,micro_refine,phase2_frozen,phase3_e2e}/` (Stage 1 models)
  - `runs/stage2/{phase2,phase3}/`, `runs/stage2b/`
  - **`runs/stage2c/{encoder,phase2,phase3}/` (best model: `runs/stage2c/phase3/`)**
- **Splits:** `data/meta/splits_5fold.json` (96-scene CV), `new10k_split.json` (locked test-100 / train-pool 190), `stage2_internal_val.json` (43 scenes), `stage2_subsets.json`, `stage2c_folds.json`. Canonical tables: `data/meta/{scenes_canonical,new10k_scenes_canonical}.csv`.
- **Figures:**
  - `qc/final/progress.png` (this report)
  - `qc/step3b/{waterfall_3d_error,detector_pr_and_errors,e2e_attention_and_rays}.png`
  - `qc/stage1/*.png` (error vs Z0 / n_drops, CV-vs-new histograms)
  - `qc/stage2/{learning_curve,curves_phase*,lr_phase*}.png`
  - `qc/stage2c/{encoder_stage{A,B}_curves,curves_phase*,lc_control*,lr_phase*}.png`
- **Script for this report's figure:** `scripts/final_progress_figure.py`.

### Inconsistencies noted while consolidating

- The reports call the 0B-3 clean oracle a "floor", but the best model is now below it (2.99 vs 3.11 ens on test-100). The oracle was trained on 77 scenes per fold only.
- Bootstrap CIs for the same Stage 1 test-100 rows differ slightly between reports (e.g. P2 ens [3.82, 5.34] in Stage 1 vs [3.84, 5.33] in Stage 2): different resamples, immaterial.
- Step 3B latencies (145 ms, ~533 ms TTA estimate) are at K = 62. Stage 1 latencies (63–70 / 209–235 ms) are at K ≈ 24–27. Both are correct, but they should not be compared directly.
- Step 3B's "TTA is the single largest step" (+1.45 mm, CV, single model) does not hold after ensembling (−0.02 to −0.11 mm).
- Stage 2c P2 ensemble E_3D is 4.04 both with and without TTA (4.038 vs 4.041). This was verified as a coincidence: E_XY and |dZ| differ.
- The Stage 2c report states that the "LR decays as intended in every run". For the encoders this means decay to a 1 % floor, not to 0.

## 8. Stage 2d addendum (Phase 2 stacking fixes, Phase 3 multi-seed) — details in `results/benchmark_stage2d.md`

- **Updated best (test-100, hybrid): Stage 2d Phase 3, 15-model ensemble (3 seeds × 5 k), E_3D 2.92 mm [2.47, 3.41] with 4-rot TTA and 2.90 [2.45, 3.39] without.** Stage 2c was 2.99 / 3.01. The paired difference vs Stage 2c is −0.07 [−0.21, +0.05] p=0.38 with TTA and −0.11 [−0.25, +0.03] p=0.16 without, so the ensemble improvement is not significant. Mean single-model error is 3.61 ± 0.32 (TTA) and 3.79 ± 0.22 (no-TTA), against 3.67 / 3.95; −0.16 p=0.04 without TTA. A per-k 3-seed ensemble (3.26 TTA) beats a Stage 2c single model by 0.41 mm (p=7e-8).
- **Phase 3 noise rule corrected.** The 0.63° threshold was 0.5 × the *old* encoders' OOF axial error. The new threshold is 0.5 × the Stage 2c encoders' OOF axial error, 0.344°, which gives noise OFF for all k. On N=243 val, OFF beat forced ON: 3.25 vs 4.23 (k0) and 3.71 vs 3.89 (k3). k3 was re-run with noise OFF. The init stays Stage 2c Phase 2, chosen on val.
- **Phase 2 stacking (Task A):** bootstrap-bagged STs won on internal val (ens 4.24 vs 4.42, n.s.) but not on test-100 (ens 4.10 vs 4.04 without TTA, n.s.). Per-encoder stacking was rejected on the honest fold-matched val, where it was worse by +0.63, p=0.046. The Phase 2 test Z bias (+0.7 to +0.9, against +0.3 on val) remains. It looks like a val/test shift.
- **Z offset:** a constant +0.325 mm estimated on N=243 held-out val removes the Phase 3 Z bias, but E_3D changes by ≤ 0.02 mm (n.s.). It is not adopted.
- **Overfitting / LR:** no harmful overfitting in any new run, and the LR decays to 0 everywhere. `qc/final/progress.png` now includes a Stage 2d bar group.

## 9. Stage 3 addendum (375 new scenes: fresh holdout, retrain on 561, learning curve) — details in `results/benchmark_stage3.md`

- **Data.** 375 new scenes from the same generator (seed 20261202). No duplicates or leakage against any earlier batch (image hashes, source_mm, drop centres, seeds). New locked **testB-100** (`data/meta/dec375_split.json`). test-100 stays locked. Training pool 286 + 275 = 561.
- **Step A (unbiased estimate, frozen models, all 375 new scenes):** Stage 2d 15-ens **3.15 [2.81, 3.54] (no-TTA) / 3.16 [2.81, 3.57] (TTA)**, against 2.90 / 2.92 on test-100. The gap of +0.25 [−0.38, +0.85] is not significant, so reusing test-100 was at most mildly optimistic. On the 375 scenes, Stage 2d 15-ens beats Stage 2c 5-ens (−0.16 to −0.20, p ≤ 1e-4). Z bias +0.63.
- **New best (full stack retrained on 561: encoders 5-fold OOF, Phase 2, Phase 3 3 seeds × 5 k): Stage 3 Phase 3 15-ens.**
  - test-100: **2.62 [2.20, 3.07] with TTA, 2.53 [2.10, 2.98] without**.
  - testB-100: **2.81 [2.37, 3.28] with TTA, 2.80 without**.
  - Paired vs Stage 2d 15-ens (Holm over 4): test-100 −0.30 (TTA, Holm p 0.12) / −0.38 (no-TTA, Holm p 0.09); testB −0.48 (TTA, **Holm p 0.016**) / −0.48 (no-TTA, Holm p 0.12). All bootstrap CIs exclude 0.
  - Mean single model improves by −0.53 to −0.77 (p ≤ 3e-5).
- **Learning curve (seed-0 5-ens, test-100 + testB combined, TTA):** 3.26 (N=286) → 2.95 (424) → 2.74 (561). N561 − N286 = −0.52 [−0.81, −0.25] (Holm p 0.003). The second step (424 → 561, −0.10 to −0.21) is not significant on its own. **Still falling, with diminishing returns.** The gain is mostly in Z, plus some XY through the better encoders (OOF axial error 0.69° → 0.54°).
- **Overfitting / LR.**
  - Encoders and Phase 3 (held-out N477 diagnostics) show no overfitting, and their final epochs sit at or within 0.02 mm of the val minimum.
  - The Phase 2 ST overfits in loss as before. Its held-out val E_3D now ends 0.25 mm above its minimum (was 0.03–0.10), but Phase 3 removes this.
  - All LR schedules decay as designed: Phase 2 and Phase 3 to 0, encoders to the 1 % floor.
