# Benchmark: Stage 2 retrain with more data (96 old + 190 new = 286 scenes), locked test-100

Scripts: `scripts/stage2_common.py` (ids, splits, feature store, stats), `stage2_phase2.py` (Phase 2 learning curve), `stage2_phase3.py` (Phase 3 end-to-end fine-tune), `stage2_report.py` (tables, figures, `results/stage2_retrain/summary.json`). Per-scene CSVs and logs are in `results/stage2_retrain/`, figures in `qc/stage2/`. All distances are in mm. Test = the locked 100 new scenes (`data/meta/new10k_split.json`), which were never used for training or selection.

**Protocol.** Only final-epoch checkpoints are used. The internal val set has 43 scenes (`data/meta/stage2_internal_val.json`, 15 % of the 286, stratified by batch × Z0 quintile, seed 2026). It is held out for N = 77/150/243 but is part of the N = 286 training set. Val and test-100 curves are logged per epoch for monitoring only; neither was used for any choice. The nested learning-curve subsets are in `data/meta/stage2_subsets.json`.

**Conventions (same as Stage 1).** *Single* = model k (k = 0..4: detector_k + encoder_k of the old 5-fold CV + 3-seed ST average for Phase 2; one fine-tuned network for Phase 3). It is reported as the mean ± std over the 5 per-model means; the 95 % CI is a 10 000-resample bootstrap over test scenes of the per-scene 5-model-average error. *Ens* = per-scene mean of the 5 models' predicted (X0, Y0, Z0). Hybrid = IRLS XY + ST Z. Paired tests: Wilcoxon signed-rank on per-scene E_3D, plus a bootstrap CI of the mean difference (single: per-scene mean over the 5 models; ens: per-scene ensemble error). Stage 1 baseline = the existing models trained on 77 old scenes per fold (`results/benchmark_stage1_external.md`).

## 1. Learning curve (Phase 2, frozen detector + encoder, hybrid, test-100)

Cells show single / ens. CIs are for E_3D. Hybrid E_XY comes from IRLS, which does not depend on the ST training set, so it is identical for every N.

| N (old+new) | TTA | E_XY | \|dZ\| | **E_3D** single ± sd [95 % CI] | **E_3D** ens [95 % CI] | Z bias (ens) |
|---|---|---|---|---|---|---|
| Stage 1 (77 old) | no | 2.21 / 1.69 | 5.25 / 3.83 | 6.14 ± 0.61 [5.45, 6.89] | 4.54 [3.84, 5.33] | +0.57 |
| 77 | no | 2.21 / 1.69 | 4.82 / 3.75 | 5.74 ± 0.26 [5.00, 6.57] | 4.48 [3.69, 5.34] | −0.43 |
| 150 | no | 2.21 / 1.69 | 4.49 / 3.51 | 5.47 ± 0.35 [4.78, 6.23] | 4.25 [3.54, 5.02] | +0.16 |
| 243 | no | 2.21 / 1.69 | 4.30 / 3.38 | 5.25 ± 0.32 [4.55, 6.01] | 4.09 [3.37, 4.87] | +0.05 |
| **286** | no | 2.21 / 1.69 | 4.08 / 3.09 | **5.04 ± 0.15** [4.44, 5.71] | **3.84** [3.20, 4.53] | +0.16 |
| Stage 1 (77 old) | yes | 1.36 / 1.10 | 4.99 / 3.55 | 5.48 ± 0.84 [4.87, 6.16] | 3.99 [3.35, 4.72] | +0.90 |
| 77 | yes | 1.36 / 1.10 | 4.79 / 3.93 | 5.24 ± 0.20 [4.59, 5.95] | 4.35 [3.66, 5.11] | −0.60 |
| 150 | yes | 1.36 / 1.10 | 4.39 / 3.69 | 4.89 ± 0.22 [4.27, 5.58] | 4.07 [3.41, 4.80] | +0.01 |
| 243 | yes | 1.36 / 1.10 | 4.17 / 3.44 | 4.66 ± 0.52 [4.06, 5.33] | 3.82 [3.19, 4.53] | +0.25 |
| **286** | yes | 1.36 / 1.10 | 3.75 / 3.06 | **4.27 ± 0.23** [3.73, 4.87] | **3.49** [2.91, 4.12] | +0.33 |

Paired differences in E_3D (A − B, negative means A is better):

| comparison | no-TTA single | no-TTA ens | TTA single | TTA ens |
|---|---|---|---|---|
| N286 − N77 | −0.69 [−1.10, −0.29] p=0.001 | −0.64 [−1.08, −0.22] p=0.009 | −0.97 [−1.35, −0.60] p<1e-6 | −0.87 [−1.33, −0.43] p=3e-4 |
| N286 − N150 | −0.42 [−0.72, −0.14] p=0.04 | −0.41 [−0.72, −0.12] p=0.02 | −0.62 [−0.90, −0.34] p=5e-5 | −0.58 [−0.91, −0.26] p=5e-4 |
| N286 − N243 | −0.20 [−0.47, +0.04] p=0.23 | −0.25 [−0.53, +0.00] p=0.15 | −0.39 [−0.61, −0.18] p=9e-4 | −0.33 [−0.59, −0.09] p=0.03 |
| N77 (mixed) − Stage 1 (77 old) | −0.40 [−0.78, −0.01] p=0.06 | −0.07 [−0.53, +0.41] p=0.90 | −0.24 [−0.64, +0.16] p=0.47 | +0.36 [−0.21, +0.93] p=0.38 |

Error falls steadily with N, and the curve is still dropping at 286, with no plateau yet (|dZ| single 4.82 → 4.08 no-TTA). At equal N = 77, the old/new mix is no better than Stage 1, so the gain comes from more data and not from the different scene mix. Figure: `qc/stage2/learning_curve.png`.

## 2. Retrain vs Stage 1 baseline (test-100, hybrid, like-for-like)

| model | TTA | E_XY single / ens | \|dZ\| single / ens | **E_3D single** ± sd [CI] | **E_3D ens** [CI] |
|---|---|---|---|---|---|
| Stage 1 Phase 2 | no | 2.21 / 1.69 | 5.25 / 3.83 | 6.14 ± 0.61 [5.45, 6.89] | 4.54 [3.84, 5.33] |
| **Stage 2 Phase 2 (N=286)** | no | 2.21 / 1.69 | 4.08 / 3.09 | 5.04 ± 0.15 [4.44, 5.71] | 3.84 [3.20, 4.53] |
| Stage 1 Phase 3 | no | 2.20 / 1.75 | 4.54 / 3.16 | 5.52 ± 0.33 [4.88, 6.19] | 4.01 [3.35, 4.72] |
| **Stage 2 Phase 3 (N=286)** | no | 1.89 / 1.52 | 3.77 / 2.89 | **4.58 ± 0.31** [4.03, 5.16] | **3.52** [2.97, 4.14] |
| Stage 1 Phase 2 | yes | 1.36 / 1.10 | 4.99 / 3.55 | 5.48 ± 0.84 [4.87, 6.16] | 3.99 [3.35, 4.72] |
| **Stage 2 Phase 2 (N=286)** | yes | 1.36 / 1.10 | 3.75 / 3.06 | 4.27 ± 0.23 [3.73, 4.87] | 3.49 [2.91, 4.12] |
| Stage 1 Phase 3 | yes | 1.39 / 1.17 | 4.40 / 3.26 | 4.92 ± 0.37 [4.38, 5.51] | 3.74 [3.19, 4.35] |
| **Stage 2 Phase 3 (N=286)** | yes | 1.24 / 1.08 | 3.74 / 2.73 | **4.18 ± 0.30** [3.73, 4.65] | **3.17** [2.66, 3.72] |
| *Stage 2 Phase 3 (N=243, k=0 only, diagnostic)* | no / yes | 2.08 / 1.40 | 3.55 / 3.69 | 4.53 / 4.25 (one model) | — |

ST-XY variant (single / ens E_3D): Stage 2 P3 N=286 4.59 / 3.47 (no-TTA), 4.27 / 3.25 (TTA); Stage 2 P2 N=286 4.95 / 3.76, 4.38 / 3.57. Ens Z bias: Stage 1 P2 +0.57 / +0.90 → Stage 2 P2 +0.16 / +0.33 → Stage 2 P3 +0.03 / +0.09 (no-TTA / TTA).

Paired E_3D differences on test-100 (A − B; mean [95 % CI], Wilcoxon p):

| A − B | no-TTA single | no-TTA ens | TTA single | TTA ens |
|---|---|---|---|---|
| S2 P2 − S1 P2 | −1.09 [−1.44, −0.75] p=4e-8 | −0.71 [−1.12, −0.31] p=0.002 | −1.21 [−1.54, −0.89] p=8e-10 | −0.50 [−0.87, −0.13] p=0.009 |
| S2 P3 − S1 P3 | −0.94 [−1.27, −0.60] p=3e-7 | −0.49 [−0.87, −0.11] p=0.013 | −0.75 [−1.08, −0.43] p=3e-5 | −0.57 [−0.95, −0.18] p=0.006 |
| S2 P3 − S2 P2 | −0.47 [−0.77, −0.18] p=0.004 | −0.31 [−0.67, +0.02] p=0.16 | −0.09 [−0.44, +0.22] p=0.77 | −0.32 [−0.70, +0.05] p=0.18 |
| S2 P3 − S1 P2 | −1.56 [−2.03, −1.13] p=6e-10 | −1.02 [−1.54, −0.54] p=6e-4 | −1.31 [−1.76, −0.89] p=2e-8 | −0.82 [−1.34, −0.33] p=0.003 |

The retrain is significantly better than its Stage 1 counterpart in all 8 like-for-like cells. Nearly all of the gain is in Z (Phase 2: E_XY unchanged, |dZ| −1.2 single; Phase 3: E_XY −0.15 to −0.31 and |dZ| −0.5 to −0.8). On top of the retrained Phase 2, Phase 3 is significant only for single no-TTA (−0.47). Its ensemble gain (−0.31 / −0.32) has CIs that touch 0. The best configuration is **Stage 2 Phase 3, 5-model ensemble + TTA: E_3D 3.17 mm** (Stage 1 best: 3.74). By number of detections (ens TTA hybrid), the largest gain is in sparse scenes (<15 drops: Stage 1 P3 6.06 → Stage 2 P3 5.33 mm).

## 3. Overfitting check (train vs val curves, all runs)

Figures: `qc/stage2/curves_phase2_N{77,150,243,286}.png` (15 runs each; band = min..max) and `qc/stage2/curves_phase3_N{286,243}.png`.

**Phase 2 (ST, 600 epochs).** Final values below are means over the 15 runs. Train = un-augmented eval loss on the training scenes.

| N | train loss | val loss (held out) | ratio | val-loss min (epoch) | final − min | train E_3D | val E_3D | val E_3D min epoch, final − min |
|---|---|---|---|---|---|---|---|---|
| 77 | 0.032 | 0.301 | 9.4× | 0.226 (43) | +0.074 | 3.79 | 6.47 | 464, +0.05 |
| 150 | 0.049 | 0.269 | 5.5× | 0.212 (34) | +0.057 | 4.18 | 5.88 | 362, +0.10 |
| 243 | 0.076 | 0.221 | 2.9× | 0.197 (39) | +0.024 | 4.40 | 5.80 | 493, +0.03 |
| 286 | 0.053 | 0.053 (val in train) | 1.0× | — | — | 4.27 | 4.06 (in train) | — |

Verdict: the STs **do overfit in loss terms**. Held-out val loss bottoms out around epoch 35–45 and then rises by 0.02–0.07. Most of that rise is in the ST x/y residual components; hybrid predictions do not use ST-XY, since XY comes from IRLS. The z component plateaus without a clear rise. The metric that matters, held-out **val E_3D, keeps falling or stays flat to the end** (minimum at epoch 360–490, final within 0.03–0.10 mm of it), so the final-epoch checkpoints show no late degradation. The train–val gap shrinks steadily with data (loss ratio 9.4× → 5.5× → 2.9×; E_3D gap 2.7 → 1.7 → 1.4 mm), the classic signature of variance-limited models that gain from more data. At N=286 the val set is part of training, so its curve says nothing about generalisation there. Use N=243 as the honest held-out curve.

**Phase 3 (end-to-end, 12 epochs).** N=286 (5 models, val in train): train-subset L3D 2.99 vs val 3.20; E_3D 3.25 vs 3.50. N=243 (k=0, val held out): train-subset L3D 3.45 vs **held-out val 3.95 (ratio 1.15)**; E_3D 3.83 vs 4.10 mm. Held-out val reaches its minimum at the final epoch (late slope −0.07 mm/epoch), so there is **no overfitting**. All Phase 3 runs show a transient while the LR is at its peak: errors rise in epochs 1–4 (train-subset E_3D roughly 4 → 6–9 mm, also on the training scenes, so this is optimisation and not overfitting) and recover as the cosine decays. Final-epoch weights are well past the transient. Test-100 monitoring curves track val and were not used.

## 4. LR schedule check

Figures: `qc/stage2/lr_phase2.png`, `qc/stage2/lr_phase3.png`, plus the LR panel in every curves figure. LR is logged per optimizer step.

- **Phase 2:** per-step cosine from 1e-3 to 0, no warm-up, in all 60 runs (3000 / 6000 / 9600 / 10 800 steps for N = 77 / 150 / 243 / 286). The LR at the last step is ≤ 2.7e-10 in every run (≤ 3e-7 × base), and 0 after the final step. **The LR decays as intended.**
- **Phase 3:** 1-epoch linear warm-up then cosine to 0 for all 5 param groups (encoder 1e-5, IRLS 5e-4, STs 1e-4; 72 / 61 steps per epoch for N = 286 / 243; 864 / 732 steps). Peak at the end of warm-up (step 71 / 60), last-step encoder LR 3.9e-11 / 5.5e-11, and 0 after the final step, identical for all models. **The LR decays as intended.**

## 5. Caveats

- **600 Phase 2 epochs for every N** means larger N gets proportionally more optimizer steps (3000 → 10 800). The learning curve mixes the effect of more data with that of more steps. Larger N also has a smaller train–val gap, so under-training of small N is unlikely to be what drives the curve, but this was not tested separately.
- **Phase 3: one seed per k** (5 models at N=286), and the N=243 held-out diagnostic is a single model (k=0). Single-model test E_3D at N=286 ranges from 4.24 to 5.08 (no-TTA), so model-to-model spread is comparable to the Phase 3 vs Phase 2 difference.
- **Micro-encoder retraining (step 3c) was skipped.** Detector and encoder are still the old 96-scene CV checkpoints. Clean out-of-fold features for the new scenes would need a 5-fold encoder retrain, estimated at 4–6 GPU h. Phase 3 does fine-tune the encoder end to end (lr 1e-5), which is where its E_XY gain comes from.
- Phase 3 noise rule (unchanged from `train_step3b_e2e.py`): the in-sample axial error at epoch 0 was 1.14° (N=286) / 0.92° (N=243), above the 0.63° threshold, so noise was **OFF** for all Stage 2 Phase 3 runs. The old encoders never saw the new scenes, which is the expected outcome under the rule.
- Old-scene ST input features are Phase 2 OOF features (encoder_j of the scene's own fold). New and test scenes use encoder_k. The checkpoint forward pass reproduces the pipeline predictions to 1.4e-5 mm (`results/stage2_retrain/phase2_equivalence.csv`), and old Phase 2 STs pushed through this pipeline reproduce the Stage 1 predictions (`phase2_verify_vs_stage1.csv`).
- The val set has a harder mix than test (held-out val E_3D ~5.8 vs test ~5.3–5.6 for Phase 2 at N=243), so absolute val and test numbers are not comparable. Only the train–val trends are used here.
- Code changes in this session: `stage2_phase3.py` gained a `--smoke` flag (8 scenes, 1 epoch, separate output directory; used once for a pipeline check, recipe untouched). `stage2_report.py` got a JSON print fix (numpy bool) and a legend placement fix. No bug affected any result.
