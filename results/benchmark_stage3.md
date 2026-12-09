# Benchmark: Stage 3 — 375 new scenes: fresh-holdout test, retrain on 561 scenes, learning curve and overfitting

Scripts: `scripts/stage3_download.sh` (resumable curl/drive.usercontent download, crops/ skipped), `stage3_prepare.py` (validation, leakage checks, canonical table, locked testB split), `stage3_stepA.py` (frozen-model evaluation), `stage3_splits.py` (internal val / subsets / encoder folds), `stage3_prep.py` (encoder page cache), `stage3_encoder.py`, `stage3_features.py`, `stage3_phase2.py`, `stage3_phase3.py` (thin wrappers around the unchanged Stage 2c/2d code), `stage3_common.py` (third batch "dec"), `stage3_pipeline.sh`, `stage3_p3queue.sh`, `stage3_chainB_resume.sh`, `stage3_janitor.sh`, `stage3_report.py`. Results: `results/stage3/` (`stepA/`, `tables.txt`, `summary.json`, per-scene CSVs). Figures: `qc/stage3/`. Conventions are unchanged: hybrid output (IRLS XY + ST Z), final-epoch checkpoints only, distances in mm, 10 000-scene bootstrap CIs, Wilcoxon signed-rank test for paired comparisons. **No choice was made on test-100 or testB-100.**

## 1. Data

- **New batch.** `data/drive_raw/expanded_public_trial_10k_dec_20261202` has 375 scenes. It uses the same generator and config as the 290-scene batch: the config diff is only `seed` (20261202 vs 20261125), `n_scenes` and `name`.
- **Downloaded:** labels, scenes, masks, satellite_masks and the 4 root files: 1503 files, 0 failures. All PNGs decode at 2100×2970, all JSONs parse, and the labels match `index.csv` exactly.
- **Duplicates / leakage vs all 6 earlier batches: none.**
  - Image hashes: 0 identical file sha1 and 0 identical pixel md5.
  - Sources: 0 source pairs within 1 mm. The minimum source distance is 2.5 mm, to the 290-scene batch.
  - Drops and seeds: 0 shared drop centres and 0 shared `seed_seq`.
  - Within the batch: 0 duplicate images.
- **Distributions match the 290-scene batch** (KS p ≥ 0.08 for X0, Y0, Z0, drops and candidates). Details are in `results/stage3/data_checks.json`. The canonical table is `data/meta/dec375_scenes_canonical.csv` (label `scene_{i+1:05d}.json` ↔ `scene_index` i, plus hashes).
- **Locked splits, written before any training:**
  - `data/meta/dec375_split.json`: testB-100 (Z0 quintiles 20/20/20/20/20, seed 42, same method as test-100) and dec_train-275.
  - Training pool = 286 + 275 = **561**. test-100 stays locked.
  - Internal val (`stage3_internal_val.json`): the 43 Stage 2 val scenes plus 41 dec scenes, 84 in total.
  - Nested subsets (`stage3_subsets.json`): 286 ⊂ 424 ⊂ 561, plus 477 = 561 − val (held-out diagnostic).
  - Encoder folds (`stage3_folds.json`): old and new scenes keep their earlier folds; dec_train scenes use a stratified 5-fold split.

## 2. Step A — fresh-holdout evaluation of the frozen Stage 2c/2d models (all 375 dec scenes)

Run before any training on dec scenes. Re-evaluating test-100 through the same code reproduces the Stage 2d per-scene results exactly: 2.903, max per-scene |Δ| 0.0000.

| model | TTA | dec-375 E_3D [CI] | median | E_XY | \|dZ\| | Z bias | test-100 E_3D |
|---|---|---|---|---|---|---|---|
| **Stage 2d P3 15-ens** | no | **3.15** [2.81, 3.54] | 2.07 | 1.04 | 2.75 | +0.63 | 2.90 |
| **Stage 2d P3 15-ens** | yes | **3.16** [2.81, 3.57] | 2.11 | 0.93 | 2.83 | +0.63 | 2.92 |
| Stage 2c P3 5-ens | no / yes | 3.35 [3.00, 3.71] / 3.32 [2.98, 3.72] | 2.24 / 2.32 | 1.05 / 0.96 | 2.99 / 3.02 | +0.78 / +0.67 | 3.01 / 2.99 |
| Stage 2d mean single (15) | no / yes | 4.23 [3.88, 4.65] / 3.90 [3.56, 4.31] (model sd 0.23 / 0.20) | | 1.34 / 1.03 | 3.71 / 3.54 | +0.63 | 3.79 / 3.61 |
| Stage 2c mean single (5) | no / yes | 4.36 / 4.01 | | | | +0.78 / +0.67 | 3.95 / 3.67 |

- **Unbiased estimate of the Stage 2d best model: 3.15–3.16 mm.** Test-100 gave 2.90 / 2.92.
- The gap of +0.24 to +0.25 mm (CI [−0.41, +0.85], Mann–Whitney p ≥ 0.9) is **not significant** and is consistent with sampling variation of a 100-scene set. Reusing test-100 across stages did not measurably inflate the numbers, but it did read about 8 % optimistic.
- The Z bias is larger on dec (+0.63 vs +0.33).
- On dec-375, the 15-model ensemble beats Stage 2c 5-ens: −0.20 [−0.31, −0.08] p=1e-4 without TTA, and −0.16 p=2e-5 with TTA. This confirms the Stage 2d gain, which was not significant on test-100. TTA changes nothing after ensembling (+0.01, p=0.98).
- Error by Z0 quintile (15-ens, TTA): 2.73 / 2.35 / 2.82 / 4.34 / 3.56.

## 3. What was retrained (full stack, Stage 2c/2d recipes unchanged)

| step | runs | notes |
|---|---|---|
| Micro-encoder, 5-fold OOF | N561 and N424, 5 folds each | stage A 60 + stage B 30 epochs. About 115 min per fold at N561 (11.8k training drops per fold) and 90 min at N424 |
| OOF features | N561, N424 | old-CV detector_k (frozen) + new encoder_k. Pooled OOF axial error **0.54°** at N561 (Stage 2c: 0.69°) |
| Phase 2 (CPU) | 3 seeds × 5 k at N561, N477 (val held out) and N424 | 600 epochs, cosine to 0 |
| Phase 3 | **3 seeds × 5 k at N561 (15 models)**, 1 seed × 5 k at N424, diagnostic N477 k0/k3 | 12 epochs. Noise rule 'oof' with threshold 0.5 × the new encoders' OOF axial (0.27° / 0.29°): **noise OFF in all 22 runs** |

## 4. Learning curve (Phase 3, seed-0 5-model ensemble; whole stack retrained at each N) — `qc/stage3/learning_curve.png`

| N | TTA | test-100 ens [CI] | testB-100 ens [CI] | both (200) | test-100 mean single | testB mean single |
|---|---|---|---|---|---|---|
| 286 (Stage 2d) | no | 3.03 [2.55, 3.54] | 3.54 [2.86, 4.34] | 3.29 | 3.87 | 4.46 |
| 424 | no | 2.77 [2.35, 3.22] | 2.93 [2.41, 3.57] | 2.85 | 3.46 | 3.81 |
| 561 | no | 2.61 [2.17, 3.07] | 2.90 [2.43, 3.43] | 2.75 | 3.31 | 3.64 |
| 286 (Stage 2d) | yes | 3.04 [2.56, 3.56] | 3.47 [2.87, 4.16] | 3.26 | 3.66 | 4.11 |
| 424 | yes | 2.78 [2.35, 3.24] | 3.12 [2.58, 3.78] | 2.95 | 3.18 | 3.66 |
| 561 | yes | 2.69 [2.26, 3.14] | 2.79 [2.35, 3.29] | 2.74 | 3.04 | 3.38 |

Paired steps on both test sets combined (n = 200, A − B; Holm across all 18 learning-curve tests):

| step | no TTA | TTA |
|---|---|---|
| 424 − 286 | −0.44 [−0.74, −0.16], Holm p 0.20 | −0.31 [−0.58, −0.05], Holm p 0.78 |
| 561 − 424 | −0.10 [−0.37, +0.16], n.s. | −0.21 [−0.48, +0.05], n.s. |
| **561 − 286** | **−0.54 [−0.88, −0.22], Holm p 0.022** | **−0.52 [−0.81, −0.25], Holm p 0.003** |

**Verdict: the error is still falling, with diminishing returns.**
- Every metric decreases monotonically from 286 to 424 to 561 on both test sets, for ensembles and single models alike.
- The second step of 137 scenes gives roughly half the gain of the first (ens −0.10 to −0.21 vs −0.31 to −0.44 mm). It is not significant on its own.
- The gain is mostly in Z (|dZ| 2.74 → 2.48 on test-100, 3.25 → 2.56 on testB, TTA). XY also improves (0.79 → 0.62) through the better encoders.
- testB-100 is a harder draw than test-100 at N=286 (3.47 vs 3.04, Z bias +0.80). Most of the testB gain is the removal of that Z bias (+0.80 → +0.23).

## 5. Overfitting and LR — `qc/stage3/{encoder,phase2,phase3}_curves.png`

| component | held-out signal | finding | verdict |
|---|---|---|---|
| Encoders (20 runs: N561, N424 × 5 folds × A/B) | held-out fold (honest) | Val loss is at its minimum within the last 3 epochs in 20/20 runs; final − min ≤ 0.008. Train(eval)/val gap small. Monitor-set val axial (500 drops) final 0.33–0.94°, noisy. | **No overfitting** |
| Phase 2 STs, N477 (val held out) | honest | Loss overfits early, as in Stages 2/2c: val loss minimum at epoch 54–164 (median 93), then +0.028; val/train loss 3.2×. **Val hybrid E_3D minimum at epoch ≈ 322, final 0.25 mm above it (max 0.50).** This is larger than in Stage 2/2c (0.03–0.10). | **Mild late degradation** of the Phase 2 ST. It only matters as the Phase 3 init; Phase 3 below is clean |
| Phase 2, N561 / N424 | val in train (N424: 41 of the 84 val scenes held out) | final − min of val E_3D +0.10 / +0.23 | same pattern |
| Phase 3, N477 k0 / k3 (val held out) | honest | val E_3D minimum at epoch 12 / 11; final − min +0.00 / +0.02; val L3D final − min +0.02; train L3D 4.6 → 2.9 | **No overfitting, no final-epoch degradation** |
| Phase 3, N561 (15) and N424 (5) | val in train | val E_3D final − min mean +0.04 (max +0.24, N424 k2, whose val minimum is at the epoch-0 init). The early-epoch LR-peak transient recovers by epoch 9. One run (N561 s2 k2) ends with a high augmented-train L3D (5.0 vs 2.7–3.4) but normal val/test: optimisation noise. | no harmful overfitting |

**LR schedules decay as scheduled in every run (verified per optimizer step):**
- **Phase 2:** cosine 1e-3 → ≤ 9.4e-12 (45 runs).
- **Phase 3:** linear warm-up to its peak at step 140/1692 (N561), 119/1440 (N477) and 105/1272 (N424), i.e. the end of epoch 1. Then cosine to ≤ 9e-10 at the last step and 0 after it, in all param groups.
- **Encoders:** 5 % warm-up, then cosine to the recipe's 1 % floor (last/peak = 0.010), by design.

## 6. Primary comparisons — new best vs Stage 2d (pre-specified; Holm over the 4 tests)

Stage 3 Phase 3 15-ens (N=561) − Stage 2d Phase 3 15-ens (N=286), paired per scene:

| test set | TTA | Stage 3 | Stage 2d | Δ [bootstrap CI] | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|
| test-100 | yes | **2.62** [2.20, 3.07] | 2.92 | −0.30 [−0.60, −0.01] | 0.11 | 0.12 |
| testB-100 | yes | **2.81** [2.37, 3.28] | 3.29 | −0.48 [−0.95, −0.03] | 0.004 | **0.016** |
| test-100 | no | **2.53** [2.10, 2.98] | 2.90 | −0.38 [−0.69, −0.07] | 0.029 | 0.086 |
| testB-100 | no | **2.80** [2.37, 3.28] | 3.28 | −0.48 [−0.97, −0.04] | 0.061 | 0.12 |

- All four bootstrap CIs exclude 0, but only testB/TTA survives Holm on the Wilcoxon test. The improvement is consistent but modest relative to per-scene noise on 100 scenes.
- **Single models improve strongly** (mean single, 15 vs 15):
  - test-100: −0.58 [−0.82, −0.36] p=3e-6 (TTA) and −0.53 p=2e-5 (no TTA).
  - testB: −0.64 p=3e-5 (TTA) and −0.77 p=2e-5 (no TTA).
- Mean single model at N561 is 3.02 / 3.35 (TTA, test-100 / testB), against 3.61 / 3.98 for Stage 2d. The model sd falls to 0.14–0.19.
- **15 vs 5 models** (N561): −0.07 to +0.02, n.s. **TTA vs no TTA** (15-ens): ±0.09, n.s.

**New best: Stage 3 Phase 3 15-model ensemble (runs/stage3/phase3_E561/s{0,1,2}/N561/k{0..4}).**
- test-100: 2.53 [2.10, 2.98] without TTA, 2.62 [2.20, 3.07] with TTA.
- testB-100: 2.80 [2.37, 3.28] without TTA, 2.81 [2.37, 3.28] with TTA.
- TTA is not needed after ensembling. A 5-model ensemble (one seed) is equivalent: 2.61 / 2.90 without TTA.

## 7. Caveats and deviations

- **Middle learning-curve point.** It is a full-stack retrain (own encoders at N424), but only 1 seed × 5 k Phase 3. The N=286 point uses the existing Stage 2d models: seed-0 set = Stage 2c k0/1/2/4 + Stage 2d s0 k3.
- **Phase 3 (N561) ran 2–3 jobs in parallel** after a first attempt crashed with CUDA OOM next to the 12 GB N424 encoder training. Those runs were simply restarted; there was no partial checkpoint and the recipe was unchanged.
- **Phase 2 N424 val monitoring** uses 43 val scenes. The 41 dec val scenes are outside the 424 subset and have no OOF features. This is monitoring only.
- **Learning-curve family.** The Holm family of 18 tests is conservative. The combined-200 rows are the intended summary.
- **testB-100 is much harder than test-100 for the old models** (3.29 vs 2.92), less so for the new ones (2.81 vs 2.62). The two test sets together (n = 200) give the most reliable estimate: about **2.7 mm** for Stage 3.
- **Step A** shows the Stage 2d numbers on test-100 were about 0.25 mm optimistic (n.s.). By analogy, Stage 3 test numbers should be read as ±0.3 mm.
- **Disk.** Stage-A encoder checkpoints and the 15 GB page cache were deleted after use (rebuild with `stage3_prep.py`). Phase 2 assembled checkpoints and all Phase 3 checkpoints are kept.
- **Shared code edits** (backward compatible): `stage2_common.DS/CANON` and `stage2_phase3.BCODE` gained "dec", and candidate-index loading in `stage2_phase3.py` / `stage2c_features.py` now loops over `C.DS`.
- Synthetic data only, one generator. The same domain-shift caveats as in the consolidated report apply.
