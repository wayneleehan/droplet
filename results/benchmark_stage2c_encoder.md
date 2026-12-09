# Benchmark: Stage 2c micro-encoder retrain on 286 scenes (clean OOF stacking) + Stage 2b learning-curve step control

Scripts: `scripts/stage2c_common.py` (folds, drop meta, page cache), `stage2c_encoder.py` (5-fold encoder training), `stage2c_features.py` (OOF / test features, per-drop encoder diagnostics), `stage2c_phase2.py`, `stage2c_phase3.py` (wrappers that reuse the Stage 2 recipes unchanged), `stage2c_pipeline.sh`, `stage2c_report.py` (tables, figures, summaries), `stage2b_lc_control.py` (Task B). Per-scene and per-drop CSVs keyed by `id` (+ `drop_id`) are in `results/stage2c_encoder/`, with `summary.json` and the full tables in `tables.txt`. Task B outputs are in `results/stage2b_lc_control/` and runs in `runs/stage2b/`. Figures are in `qc/stage2c/`. All distances are in mm. Test = the locked 100 new scenes, which were never used for training, tuning or selection. Only final-epoch checkpoints are used. All val and test curves are monitoring only. Conventions are the same as `benchmark_stage2_retrain.md`: single = mean ± sd over the 5 per-model means, with a bootstrap CI over scenes; ens = per-scene mean of the 5 models; paired = Wilcoxon plus a bootstrap CI of the mean difference; hybrid = IRLS XY + ST Z.

## 1. What was trained

- **Folds** (`data/meta/stage2c_folds.json`): 5 scene-level folds of the 286 training scenes, stratified by batch × Z0 quintile, seed 42. Each fold has 57–58 scenes: about 19 old and 38 new. The old scenes keep their original CV fold (`splits_5fold.json`, StratifiedKFold seed 42 on Z0 quintiles), and the new train-pool scenes are split with StratifiedKFold(5, shuffle, 42) on Z0 quintiles. Keeping the old folds means the frozen old detector_f is also out-of-fold for every old scene of fold f, so the features "detector_f + new encoder_f" are clean OOF features for **every** training scene.
- **Encoder k** is trained on the drops of the other 4 folds: 6.0–6.4k drops (about 229 scenes), versus 2.1k drops / 77 scenes before. It replicates the recipe behind the current PhysicsOriginNet encoders:
  - Stage A = Step 3A base (`train_micro_encoder.py`: ConvNeXt-S in22k, GT-centred 448 px crops, 60 epochs, batch 32, lr 1e-4 / 1e-3, 5 % warm-up + cosine to 1 %).
  - Stage B = Step 3B jitter/validity refine (`train_micro_jitter_refine.py`: 30 epochs, batch 32, sigma 8 px, 20 % negatives, lr 3e-5 / 3e-4), initialised from stage A of the same fold.
  - Deviations, all documented in the script header: (i) crops are cut on the fly from padded pages, using the existing `cache/step3b/pages_pad448.npy` plus a new 6.2 GB cache for the 190 new scenes. The geometry is identical, and only the synthetic paper outside the page differs; it was checked against Step 3A windows and against `roi_crops`, with max diff 0.02 grey levels. (ii) The training forward pass uses `torch.compile` (194 vs 148 img/s). (iii) Per-epoch monitoring runs on fixed 500-drop subsets of the held-out fold (honest val) and of the training drops, and the LR of every step is logged.
- **Features**: detector_f + encoder_f are used on the held-out scenes of fold f (286 OOF scenes, the same for every model k). Test-100 uses detector_k + encoder_k, both no-TTA and 4-rot TTA.
- **Phase 2**: the `stage2_phase2` recipe unchanged (600 epochs, 3 seeds × 5 k), on N = 286 plus N = 243 (internal val held out, giving an honest ST curve).
- **Phase 3**: the `stage2_phase3` recipe unchanged, 5 models initialised from the new Phase 2 models (N = 286), plus one N = 243 diagnostic model (k = 0, val held out).
- **GPU time**: encoders 5.0 h (stage A about 36 min and stage B about 24 min per fold), features 0.2 h, Phase 3 1.2 h, N = 243 diagnostic 0.25 h. Total ≈ 6.7 h, so no model count had to be reduced. The temporary page cache (6.2 GB) has been deleted, leaving 11 MB in `cache/stage2c/`.

## 2. Encoder per-drop metrics (GT centres; old = old 77-scene CV encoder_k, new = Stage 2c encoder_k)

| set (all held out from the encoder) | TTA | encoder | n | axial mean / median (°) | flip % | α MAE (°) | W rel med % | L rel med % |
|---|---|---|---|---|---|---|---|---|
| held-out folds (286 training scenes) | no | old | 7780 | 1.26 / 0.43 | 0.22 | 0.69 | 0.77 | 0.64 |
| held-out folds | no | **new** | 7780 | **0.72 / 0.25** | 0.08 | **0.51** | 0.52 | 0.54 |
| held-out folds | yes | old | 7780 | 1.00 / 0.29 | 0.14 | 0.60 | 0.73 | 0.55 |
| held-out folds | yes | **new** | 7780 | **0.61 / 0.20** | 0.05 | **0.44** | 0.49 | 0.46 |
| test-100 (drop × 5 models) | no | old | 14585 | 1.21 / 0.43 | 0.22 | 0.70 | 0.77 | 0.64 |
| test-100 | no | **new** | 14585 | **0.68 / 0.26** | 0.10 | **0.51** | 0.52 | 0.52 |
| test-100 | yes | old | 14585 | 0.92 / 0.30 | 0.12 | 0.61 | 0.71 | 0.55 |
| test-100 | yes | **new** | 14585 | **0.57 / 0.21** | 0.03 | **0.44** | 0.48 | 0.45 |

Paired per drop (new − old, test-100, no-TTA): axial −0.53° [−0.63, −0.42], α −0.19° [−0.20, −0.17], L rel −0.20 pp [−0.22, −0.17]. All p < 1e-40, and TTA is similar. The held-out folds show the same gains: −0.53°, −0.18° and −0.20 pp. The improvement is about the same for old and new held-out scenes (axial 1.30 → 0.81 and 1.24 → 0.68) and holds in every fold (fold 4 is the hardest for both encoders: 1.47 → 0.93). On test-100 matched detections (the deployed path), axial goes 1.21 → 0.67° and α 0.68 → 0.50°. **The extra drops cut axial error by about 43 % and α error by about 27 %.**

## 3. Test-100 results (hybrid; single / ens)

| model | TTA | E_XY | \|dZ\| | **E_3D single** ± sd [CI] | **E_3D ens** [CI] | Z bias |
|---|---|---|---|---|---|---|
| Stage 1 P2 | no | 2.21 / 1.69 | 5.25 / 3.83 | 6.14 ± 0.61 [5.45, 6.89] | 4.54 [3.84, 5.33] | +0.57 |
| Stage 2 P2 (N=286) | no | 2.21 / 1.69 | 4.08 / 3.09 | 5.04 ± 0.15 [4.44, 5.71] | 3.84 [3.20, 4.53] | +0.16 |
| **Stage 2c P2** | no | **1.42 / 1.16** | 4.11 / 3.65 | 4.64 ± 0.23 [4.09, 5.22] | 4.04 [3.46, 4.65] | +0.79 |
| Stage 1 P3 | no | 2.20 / 1.75 | 4.54 / 3.16 | 5.52 ± 0.33 [4.88, 6.19] | 4.01 [3.35, 4.72] | +0.11 |
| Stage 2 P3 (N=286) | no | 1.89 / 1.52 | 3.77 / 2.89 | 4.58 ± 0.31 [4.03, 5.16] | 3.52 [2.97, 4.14] | +0.03 |
| **Stage 2c P3** | no | **1.37 / 1.03** | **3.41 / 2.58** | **3.95 ± 0.31** [3.47, 4.45] | **3.01** [2.53, 3.53] | +0.35 |
| Stage 1 P2 | yes | 1.36 / 1.10 | 4.99 / 3.55 | 5.48 ± 0.84 [4.87, 6.16] | 3.99 [3.35, 4.72] | +0.90 |
| Stage 2 P2 (N=286) | yes | 1.36 / 1.10 | 3.75 / 3.06 | 4.27 ± 0.23 [3.73, 4.87] | 3.49 [2.91, 4.12] | +0.33 |
| **Stage 2c P2** | yes | **1.15 / 1.05** | 4.11 / 3.72 | 4.48 ± 0.21 [3.93, 5.06] | 4.04 [3.46, 4.65] | +0.91 |
| Stage 1 P3 | yes | 1.39 / 1.17 | 4.40 / 3.26 | 4.92 ± 0.37 [4.38, 5.51] | 3.74 [3.19, 4.35] | +0.28 |
| Stage 2 P3 (N=286) | yes | 1.24 / 1.08 | 3.74 / 2.73 | 4.18 ± 0.30 [3.73, 4.65] | 3.17 [2.66, 3.72] | +0.09 |
| **Stage 2c P3** | yes | **0.97 / 0.82** | **3.33 / 2.67** | **3.67 ± 0.36** [3.21, 4.17] | **2.99** [2.50, 3.52] | +0.39 |

Paired E_3D differences (A − B; mean [95 % CI], Wilcoxon p):

| A − B | no-TTA single | no-TTA ens | TTA single | TTA ens |
|---|---|---|---|---|
| S2c P3 − S2 P3 | **−0.63** [−0.98, −0.28] p=3e-4 | **−0.51** [−0.92, −0.10] p=0.018 | **−0.51** [−0.83, −0.18] p=2e-4 | −0.18 [−0.58, +0.23] p=0.27 |
| S2c P3 − S1 P3 | −1.57 [−2.01, −1.12] p=3e-9 | −1.00 [−1.56, −0.45] p=0.001 | −1.25 [−1.68, −0.82] p=5e-8 | −0.74 [−1.25, −0.21] p=9e-4 |
| S2c P2 − S2 P2 | −0.40 [−0.78, −0.03] p=0.009 | +0.20 [−0.29, +0.69] p=0.53 | +0.21 [−0.23, +0.63] p=0.18 | **+0.55** [+0.03, +1.07] p=0.023 |
| S2c P2 − S1 P2 | −1.49 [−1.98, −1.01] p=2e-8 | −0.51 [−1.10, +0.06] p=0.09 | −1.00 [−1.51, −0.49] p=7e-5 | +0.05 [−0.56, +0.65] p=0.57 |
| S2c P3 − S2c P2 | −0.69 [−1.06, −0.33] p=3e-4 | −1.03 [−1.44, −0.60] p=8e-6 | −0.81 [−1.26, −0.36] p=4e-4 | −1.05 [−1.59, −0.50] p=3e-4 |

E_XY and |dZ| paired results are in `tables.txt`.

- **XY:** the new encoder improves IRLS XY in every cell. S2c P2 − S2 P2 E_XY is −0.79 single / −0.53 ens without TTA and −0.22 / −0.06 with TTA. S2c P3 − S2 P3 is −0.52 / −0.49 and −0.27 / −0.26, all p ≤ 4.5e-4.
- **Phase 2 (frozen) does not gain Z.** Single |dZ| is unchanged (4.11 vs 4.08). The ensemble loses most of its Z gain (|dZ| ens 3.65 vs 3.09), and the Z bias rises to +0.8. As a result, S2c P2 is better single without TTA (−0.40) but worse for ens with TTA (+0.55). The likely cause is the stacking design: all 15 STs now see identical OOF training features, so they differ only by seed. In Stage 2 the new scenes entered ST_k through encoder_k's own features, which gave ensemble diversity and adapted ST_k to encoder_k. Per-model test Z bias ranges from −0.15 to +1.34 (k2). On the internal held-out val (N = 243), the new P2 is better than Stage 2 P2 N = 243 (E_3D 4.54 vs 5.31, |dZ| 4.25 vs 4.60), so this is a test-time train/test feature mismatch rather than worse features.
- **Phase 3 removes the problem.** It improves on the new P2 by −0.7 to −1.05 in all cells, mostly in Z. **Stage 2c P3 beats Stage 2 P3 significantly in 3 of 4 cells.** The TTA-ensemble gain (−0.18) is not significant. **Best configuration: Stage 2c P3, 5-model ensemble + TTA, E_3D 2.99 mm** (Stage 2: 3.17; Stage 1: 3.74). The best single model is 3.67 with TTA (Stage 2: 4.18). The ens Z bias of +0.35 to +0.39 is higher than Stage 2 P3 (+0.03 / +0.09).

## 4. Overfitting and LR verdicts

| run (curve figure) | held-out signal | train vs val (final) | val minimum → final | verdict |
|---|---|---|---|---|
| Encoder stage A, 5 folds (`encoder_stageA_curves.png`) | held-out fold (500 drops) | loss gap +0.01 to +0.03 (fold 3: val < train); axial train 0.63–0.87 vs val 0.50–1.12° | min at epoch 59–60, final − min ≤ 0.001, late slope < 0 | **no overfitting**; still improving at the end |
| Encoder stage B, 5 folds (`encoder_stageB_curves.png`) | held-out fold (500 pos + 125 neg) | gap +0.01 to +0.05 (fold 3: val < train); axial train 0.46–0.72 vs val 0.34–1.02° | min at epoch 27–30, final − min ≤ 0.002 | **no overfitting** |
| Phase 2 N=243 (`curves_phase2_N243.png`) | internal val held out | loss 0.058 vs 0.209 (3.6×); E_3D 3.85 vs 4.91 | val loss min at epoch 11, +0.05 at the end; **val E_3D min at epoch 449, final +0.03** | ST overfits in loss terms, mostly in the x/y residuals that hybrid does not use; no late degradation of the hybrid metric (same pattern as Stage 2) |
| Phase 2 N=286 (`curves_phase2_N286.png`) | val in train | — | — | no held-out signal; use N=243 |
| Phase 3 N=243 k0 (`curves_phase3_N243.png`) | internal val held out | L3D 2.65 vs 2.76 (1.04×); E_3D 2.92 vs 3.25 | val E_3D 5.10 at init → 3.25; min 3.24 at epoch 11, final +0.015 | **no overfitting** |
| Phase 3 N=286, 5 models (`curves_phase3_N286.png`) | val in train | L3D 2.68 vs 2.62 | min at epoch 12 | same LR-peak transient as Stage 2 (epochs 1–4, also on training scenes), recovered by epoch 9 |

LR (`lr_phase2.png`, `lr_phase3.png`, LR panels in the encoder figures): the encoders use 5 % linear warm-up and then cosine to the recipe's **1 % floor**. The last-step LR / peak is 0.0100 in all 10 runs, as designed: it is not decayed to 0, the same as the original Step 3A/3B recipe. Phase 2 uses per-step cosine 1e-3 → 0 (last-step LR ≤ 3e-10 in all 30 runs). Phase 3 uses 1-epoch warm-up and cosine to 0 for all param groups (0 after the final step). **The LR decays as intended in every run.**

## 5. Task B: learning-curve step-confound control (old-encoder features, Phase 2, test-100, hybrid)

Equal step budget: N = 77 / 150 / 243 were rerun with 2160 / 1080 / 675 epochs, which is 10 800 steps, the same as N = 286 at 600 epochs. The cosine runs over the full budget, with 5 k × 3 seeds each. An extra run used N = 286 with 167 epochs (3006 steps ≈ the N = 77 budget). Figures: `qc/stage2c/lc_control.png` and `lc_control_curves.png`.

| N | epochs | steps | \|dZ\| single / ens (no-TTA) | E_3D single / ens (no-TTA) | E_3D single / ens (TTA) |
|---|---|---|---|---|---|
| 77 | 600 (Stage 2) | 3000 | 4.82 / 3.75 | 5.74 / 4.48 | 5.24 / 4.35 |
| 77 | **2160** | 10 800 | 4.70 / 3.69 | 5.65 / 4.45 | 5.02 / 4.22 |
| 150 | 600 (Stage 2) | 6000 | 4.49 / 3.51 | 5.47 / 4.25 | 4.89 / 4.07 |
| 150 | **1080** | 10 800 | 4.51 / 3.51 | 5.45 / 4.23 | 4.83 / 4.01 |
| 243 | 600 (Stage 2) | 9600 | 4.30 / 3.38 | 5.25 / 4.09 | 4.66 / 3.82 |
| 243 | **675** | 10 800 | 4.21 / 3.37 | 5.19 / 4.09 | 4.61 / 3.87 |
| 286 | 600 (Stage 2) | 10 800 | 4.08 / 3.09 | 5.04 / 3.84 | 4.27 / 3.49 |
| 286 | **167** | 3006 | 4.02 / 3.17 | 5.03 / 3.94 | 4.34 / 3.67 |

Paired E_3D differences, with the cells in the order no-TTA single, no-TTA ens, TTA single, TTA ens:
- At equal steps, N286 − N77 is −0.60 [−1.01, −0.21] p=0.004, −0.61 p=0.007, −0.75 p=2e-4 and −0.73 p=0.005.
- At equal steps, N286 − N150 is −0.40, −0.39, −0.56 and −0.52 (all p < 0.04).
- At equal steps, N286 − N243 is −0.14 (n.s.), −0.25 (p=0.06), −0.34 (p=8e-4) and −0.38 (p=0.005).
- More steps at fixed N give nothing: 77 at 2160 vs 600 epochs: −0.09 / −0.03 / −0.22 / −0.13, all n.s. 150 and 243: |Δ| ≤ 0.06, n.s.
- Fewer steps at N = 286 give the same result: 167 vs 600 epochs: −0.01 / +0.11 / +0.07 / +0.18 (p ≥ 0.05).
- N = 286 at 3006 steps beats N = 77 at 3000 steps by −0.71 / −0.53 / −0.91 / −0.68.

**Verdict: the learning-curve gain survives step equalisation essentially unchanged.** The gain comes from data, not from optimizer steps. Over-training small N (N = 77 at 2160 epochs) drives the train loss to 0.007 (val/train loss ratio 42×), but the held-out val E_3D stays flat (final − min +0.07). All 60 control runs decay the LR to ≤ 2.7e-10.

## 6. Caveats

- **Phase 2 stacking design.** With clean OOF features, every ST_k is trained on identical inputs. Ensemble diversity and the ST adaptation to encoder_k's test features are lost, which costs Z in Phase 2 (§3). Options to test, none of them run here because test-100 must not drive choices: training ST_k on a mix of OOF features and encoder_k features, or a per-encoder feature calibration, selected on internal val.
- **Phase 3 noise rule** (unchanged): the in-sample epoch-0 axial error is now near the 0.63° threshold. Noise was **ON for k3** (0.623°) and OFF for k0/k1/k2/k4 (0.641–0.674°) and for the N=243 diagnostic (0.660°). The models were trained with the rule as specified. k3 is the weakest Phase 3 model (test E_3D 4.45 vs 3.69–4.01; monitoring only).
- One Phase 3 seed per k. The N=243 Phase 3 and Phase 2 held-out curves are diagnostics. The internal val set is in the training set at N=286.
- The encoder recipe was replicated except for the page-crop source (synthetic fill outside the page), torch.compile and per-epoch monitoring. The stage A LR floor is 1 % by recipe. The detector is the old 77-scene CV detector (not retrained).
- The old-encoder test metrics come from the Stage 1 raw outputs (same checkpoints, same drops). Old-encoder held-out metrics were recomputed with the same code path as the new encoders.
- Code changes: new files only (`stage2c_*`, `stage2b_lc_control.py`). The existing Stage 2 scripts are reused through imports and module-path overrides, and their recipes are untouched. The Phase 2 assembled-checkpoint forward reproduces the pipeline predictions to 1.6e-5 mm (`results/stage2c_encoder/phase2_equivalence.csv`).
