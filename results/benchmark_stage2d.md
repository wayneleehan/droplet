# Benchmark: Stage 2d — Phase 2 stacking fixes (Task A) and Phase 3 multi-seed with a corrected noise rule (Task B)

Scripts: `scripts/stage2d_features.py` (in-sample perception-k features), `stage2d_noise_stats.py` (OOF vs in-sample encoder error), `stage2d_phase2.py` (Task A candidates, val pairing check, assembly), `stage2d_phase3.py` (Phase 3 wrapper: seed / init / noise-rule threshold), `stage2d_run_phase3.sh` (seed queue), `stage2d_report.py` (tables, figures, summary). Runs: `runs/stage2d/`. Results: `results/stage2d/` (per-scene CSVs keyed by `id`, `tables.txt`, `summary.json`, `decisions.json`, `noise_stats.json`). Figures: `qc/stage2d/`. Conventions are the same as `benchmark_stage2c_encoder.md`: hybrid = IRLS XY + ST Z, final-epoch checkpoints only, mm. Test = the locked 100 new scenes, which were used for no choice. Every decision below was taken on the internal val set (43 scenes, held out at N = 243) and is recorded in `results/stage2d/decisions.json` before the test-100 numbers were read.

## 1. What was run (GPU ≈ 3.7 h of the 5 h budget)

- **In-sample features and the encoder error gap.** Perception k = detector_k + Stage 2c encoder_k was run on the training scenes of the other 4 folds, no-TTA (`cache/stage2d/insample_features.pkl`, 4 MB, 3 min). On matched detections the in-sample axial error is **0.64°**, against **0.69°** OOF. The robust-sd gaps are tiny: direction 0.06°, α 0.07°, log W 0.001, log L 0.002 (`noise_stats.json`). The retrained encoders are hardly overfit. Per-fold OOF axial varies more between folds (0.44–0.93°) than the in-sample/OOF gap does.
- **Task A** (CPU): 4 candidates × 5 k × 3 seeds were trained at N = 243 (60 runs, Stage 2 Phase 2 recipe unchanged). The winner was retrained at N = 286 (15 runs).
- **Task B** (GPU): Phase 3 noise-rule diagnostics at N = 243 (k0 / k3, rule on vs off) and init diagnostics (b_bag init vs Stage 2c init). At N = 286: seeds 1 and 2 for k = 0..4, plus k3 seed 0 re-run under the corrected rule. That is 11 new models, run 3 at a time (≈ 37 min per model at that concurrency).

## 2. Task A: Phase 2 stacking candidates (internal val, N = 243, hybrid E_3D in mm)

| candidate | what changes | single (per-k model, mean ± sd) | **15-ST ens** (OOF val features) | ens \|dZ\| / Z bias | fold-matched (ST_k on fold-k val scenes, honest test-like pairing) | encoder-paired ens (diagnostic, in-sample feats) |
|---|---|---|---|---|---|---|
| base (Stage 2c P2) | — | 4.54 ± 0.24 | 4.42 | 4.13 / +0.26 | 4.51 | 4.11 |
| a1_noise | OOF + gap-matched Gaussian feature noise | 4.55 ± 0.35 | 4.39 | 4.12 / +0.23 | 4.19 | 4.30 |
| a1s_noise | OOF + Phase 3-rule noise (1°, 0.01) | 5.23 ± 0.13 | 4.96 | 4.75 / +1.61 | 5.27 | 4.62 |
| a2_perenc | ST_k: fold k OOF, other folds encoder_k in-sample + per-k gap noise | 4.63 ± 0.45 | **4.11** | 3.80 / +0.24 | **5.14** | 3.82 |
| **b_bag** | bootstrap scenes per (k, seed) | **4.46 ± 0.25** | 4.24 | 3.96 / +0.32 | 4.40 | 4.01 |

Paired val ensemble differences vs base (bootstrap CI, Wilcoxon): a1 −0.03 [−0.33, +0.27] p=0.78; a2 −0.31 [−0.86, +0.24] p=0.32; b_bag −0.18 [−0.58, +0.28] p=0.14; a1s +0.54 (n.s.). Fold-matched: a2 **+0.63 [−0.22, +1.43] p=0.046**, b_bag −0.10 (p=0.62), a1 −0.31 (p=0.27). Candidate (c), feeding ST_k the mean of the 5 encoders' test features, was **not run**. It cannot be validated honestly: every val scene is in-sample for 4 of the 5 encoders. Choosing it would have meant choosing on test.

**Winner: b_bag.** a2 has the lowest OOF-ensemble number, but that number pairs ST_k with *other* encoders' features. In the only honest test-like pairing (ST_k fed encoder_k's own OOF features) a2 is significantly worse (+0.63, p = 0.046), so it was rejected. b_bag improves on base in every val variant, but none of its improvements are significant. Rule and numbers are recorded in `decisions.json`.

**Test-100, winner retrained at N = 286 (reported once):**

| model | TTA | E_3D single ± sd | E_3D ens | Z bias |
|---|---|---|---|---|
| Stage 2c P2 (base) | no / yes | 4.64 ± 0.23 / 4.48 ± 0.21 | 4.04 / 4.04 | +0.79 / +0.91 |
| Stage 2d P2 (b_bag) | no / yes | 4.82 ± 0.12 / 4.71 ± 0.27 | 4.10 / 4.17 | +0.73 / +0.87 |

Paired b_bag − base: single +0.18 [−0.04, +0.41] p=0.21 and ens +0.06 [−0.18, +0.32] p=0.88 without TTA; single +0.23 [−0.00, +0.47] p=0.11 and ens +0.13 [−0.11, +0.39] p=0.48 with TTA. **The val gain did not transfer, and the Phase 2 Z bias on test (+0.7 to +0.9) is not fixed.** The val Z bias is only +0.3, so the test bias looks like a val/test shift (test-100 is all new-batch scenes) rather than a stacking artefact. The low-diversity hypothesis is not supported either: bagging adds diversity on val but does not help on test.

## 3. Task B: Phase 3 multi-seed with a corrected noise rule

**Noise rule.** `train_step3b_e2e.py` adds noise when the epoch-0 in-sample axial error is < 0.5 × "Phase 2 OOF axial". The intent is to detect an encoder whose training-scene error is less than half its held-out error. The constant 1.26° is the *old* encoders' OOF error. With the Stage 2c encoders (OOF 0.69°) it is stale: the 0.63° threshold now sits inside the in-sample spread (0.62–0.67°). That turned noise ON for k3 only, by chance. The corrected rule (`--rule oof`) uses the pooled held-out-fold axial error of the Stage 2c encoders on matched detections: threshold 0.5 × 0.689 = 0.344°. It is applied uniformly and gives noise OFF for every k. Per-k fold thresholds (0.22–0.47°) give the same decision. Val check at N = 243 (Stage 2c P2 init): **OFF 3.25 (k0) / 3.71 (k3) vs forced ON 4.23 / 3.89**, so OFF is adopted. k3 seed 0 was re-run with noise OFF. The original Stage 2c k3 (noise ON) is kept only in the Stage 2c reference rows.

**Init.** N = 243 Phase 3 from the b_bag Phase 2 init gives val 3.44 (k0) / 4.51 (k3), against 3.25 / 3.71 from the Stage 2c Phase 2 init. **The Stage 2c Phase 2 init is kept** (val decision). Model set: seeds 0–2 × k 0–4, all with noise OFF. Seed 0 is the Stage 2c model for k0/1/2/4 and the re-run for k3.

**Test-100 (hybrid; E_XY and |dZ| given as single / ens):**

| model | TTA | E_XY | \|dZ\| | **E_3D single** mean ± sd over models [scene CI] (range) | **E_3D ens** [CI] | Z bias |
|---|---|---|---|---|---|---|
| Stage 2c P3 (5, seed 0, k3 noise ON) | no | 1.37 / 1.03 | 3.41 / 2.58 | 3.95 ± 0.31 [3.47, 4.45] (3.69–4.45) | 3.01 [2.53, 3.53] | +0.35 |
| **Stage 2d P3, 15 models** | no | 1.29 / 1.03 | 3.29 / 2.50 | **3.79 ± 0.22** [3.35, 4.25] (3.54–4.36) | **2.90** [2.45, 3.39] | +0.33 |
| per-k 3-seed ens (5 units) | no | 1.21 / 1.03 | 2.90 / 2.50 | 3.36 ± 0.11 [2.91, 3.84] (3.17–3.43) | 2.90 | +0.33 |
| 5-model ens, seed 0 / 1 / 2 | no | | | 3.87 / 3.71 / 3.78 | 3.03 / 3.01 / 2.94 | +0.25 / +0.29 / +0.44 |
| Stage 2c P3 (5, seed 0) | yes | 0.97 / 0.82 | 3.33 / 2.67 | 3.67 ± 0.36 [3.21, 4.17] (3.22–4.14) | 2.99 [2.50, 3.52] | +0.39 |
| **Stage 2d P3, 15 models** | yes | 0.92 / 0.82 | 3.28 / 2.60 | **3.61 ± 0.32** [3.19, 4.05] (3.20–4.27) | **2.92** [2.47, 3.41] | +0.40 |
| per-k 3-seed ens (5 units) | yes | 0.89 / 0.82 | 2.92 / 2.60 | 3.26 ± 0.18 [2.82, 3.73] (3.06–3.48) | 2.92 | +0.40 |
| 5-model ens, seed 0 / 1 / 2 | yes | | | 3.66 / 3.58 / 3.58 | 3.04 / 3.02 / 3.01 | +0.42 / +0.20 / +0.57 |

Per-k 3-seed ensembles, E_3D no-TTA / TTA (seed E_3D in `tables.txt`): k0 3.17 / 3.09, k1 3.35 / 3.06, k2 3.43 / 3.48, k3 3.41 / 3.34, k4 3.43 / 3.33. Single models still spread widely within a k: k4 seeds 3.71 / 3.76 / 4.36 and k2 4.01 / 3.89 / 3.62 without TTA. The k3 re-run with noise OFF scores 4.04 without TTA, against 4.45 for the Stage 2c k3 with noise ON (test monitoring only; the rule itself was decided on val).

**Paired vs Stage 2c P3 on test-100 (like-for-like; A − B, bootstrap CI, Wilcoxon):**

| comparison | no-TTA | TTA |
|---|---|---|
| single: 15-model mean error − Stage 2c 5-model mean error | **−0.16 [−0.31, −0.02] p=0.039** | −0.06 [−0.19, +0.07] p=0.52 |
| ensemble: 15-model − Stage 2c 5-model | −0.11 [−0.25, +0.03] p=0.16 | −0.07 [−0.21, +0.05] p=0.38 |
| per-k 3-seed ens − Stage 2c single | −0.59 [−0.75, −0.44] p=1e-10 | −0.41 [−0.54, −0.27] p=7e-8 |
| ens E_XY / \|dZ\| | +0.00 / −0.08 (n.s.) | −0.00 / −0.07 (n.s.) |

**Z-offset check.** The constant is estimated from the N = 243 held-out val of the Phase 3 diagnostics trained with the adopted init and rule: Stage 2c k0 +0.41 and k3-off +0.24, giving **+0.325 mm**. No test data was used. Subtracting it on test-100 moves the Z bias from +0.33 to 0.00 (no-TTA) and from +0.40 to +0.07 (TTA). E_3D: ens 2.90 → 2.89 (−0.01 [−0.07, +0.04] p=0.29) and 2.92 → 2.91 (p=0.87); single 3.79 → 3.77 and 3.61 → 3.59 (p ≥ 0.38). **Subtracting the offset is not worth it.** The bias is about 10 % of |dZ| (≈ 2.5 mm), so removing it barely changes E_3D. It is not adopted, and the headline numbers are without it.

## 4. Overfitting and LR (`qc/stage2d/phase2_candidates_curves.png`, `qc/stage2d/phase3_curves_lr.png`)

| run | held-out signal | verdict |
|---|---|---|
| Phase 2 a1 / b_bag (N=243) | val held out | Same pattern as Stage 2/2c. The ST overfits in loss (val/train 2–3×, val-loss minimum at epoch 11–20), but hybrid val E_3D (per-ST) is flat at the end: final − min +0.08 / +0.07, minimum at epoch 441 / 282. **No harmful overfitting.** For b_bag the train loss includes out-of-bag scenes. |
| Phase 2 a2 / a1s (N=243) | val held out | Late rise in val E_3D: final − min +0.14 / +0.18. a2 fits the in-sample features and a1s is hurt by the large noise. **Both rejected.** |
| Phase 2 b_bag (N=286) | val in train | No held-out signal; the N=243 run stands in. |
| Phase 3 N=243 diagnostics (6 runs) | val held out | val E_3D minimum at epoch 8–12, final − min ≤ +0.06 (within noise). **No overfitting.** Noise ON roughly doubles the train L3D (≈ 14.7 vs 7.1 at epoch 2) and gives a worse val. |
| Phase 3 N=286, 11 new runs | val in train | The same LR-peak transient as Stage 2c in epochs 1–4 (also on training scenes), recovered by epoch 9. Final − min of train_sub / val(in-train) ≤ +0.13. Two runs (k0 s1, k3 s0) end 0.09 / 0.19 above their train_sub minimum: optimisation noise on in-sample scenes, not overfitting. |

LR: Phase 2 per-step cosine to 0 (last-step LR ≤ 2.7e-11 in all 75 runs). Phase 3 1-epoch warm-up (peak at step 71 of 864), then cosine to 0 in every param group (last logged step LR 2e-9, then 0). **The LR decays as intended in every run.**

## 5. New best and caveats

- **Best test-100 configuration: Stage 2d Phase 3, 15-model ensemble (3 seeds × 5 k), E_3D 2.92 mm [2.47, 3.41] with TTA**, against 2.99 for Stage 2c (paired −0.07 [−0.21, +0.05], p = 0.38, n.s.). The no-TTA ensemble is 2.90 [2.45, 3.39]; the two are equal within noise, and TTA remains the nominal deployed configuration. Best single-model unit: per-k 3-seed ensemble, 3.26 ± 0.18 with TTA.
- The significant gains are in single-model reliability: mean single error −0.16 (no-TTA, p = 0.04), and a 3-seed per-k ensemble beats a Stage 2c single model by 0.4–0.6 mm (p < 1e-7). The ensemble gain from 5 to 15 members is small and not significant. 5-model ensembles of one seed already range 2.94–3.04.
- Task A did not help on test. All Task A val differences are within noise (43 val scenes), and the N = 243 diagnostics are single-seed.
- The Phase 3 init and noise decisions rest on 2 k values × 1 seed at N = 243.
- The Z offset was estimated from 2 models on 43 scenes, and only from no-TTA.
- Seed 0 for k0/1/2/4 is reused from Stage 2c (same recipe, and the corrected rule gives the same OFF decision).
- 15 models cost 3× the inference of the 5-model ensemble.
- Disk: Phase 3 checkpoints (3.4 GB) are kept. The assembled Phase 2 and diagnostic checkpoints were deleted; they can be rebuilt from the saved ST weights and `result.pkl`.
