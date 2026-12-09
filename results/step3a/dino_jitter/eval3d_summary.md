# Step 3A -- 3D evaluation (dino_jitter)

Input: results/step3a/dinov3_s_lora/oof_drop_preds.csv. 96 scenes (folds 0,1,2,3,4). Cell: pooled mean ± std of fold means (pooled median), mm. IRLS: T=3, delta=5.0 deg, residual=angular, r0=20.0 mm; IRLS Z = median r·tan(min(α̂,80°)) (biased, reference only).

| method | E_XY | E_Z | E_3D | Z bias mean / median |
|---|---|---|---|---|
| ST_ens | 4.24 ± 0.97 (2.41) | 8.13 ± 1.17 (7.08) | 9.89 ± 1.53 (8.00) | -0.23 / -0.87 |
| IRLS_full | 2.97 ± 0.56 (2.17) | 49.79 ± 5.44 (44.03) | 49.93 ± 5.48 (44.07) | +49.79 / +44.03 |
| IRLS_cos | 3.43 ± 0.96 (2.31) | 49.72 ± 5.37 (42.43) | 49.92 ± 5.47 (42.62) | +49.72 / +42.43 |
| IRLS_uniform | 3.60 ± 1.07 (2.72) | 49.72 ± 5.58 (41.46) | 49.94 ± 5.67 (41.89) | +49.72 / +41.46 |
| IRLS_full_distance | 3.08 ± 0.50 (2.17) | 49.40 ± 5.70 (44.30) | 49.57 ± 5.74 (44.68) | +49.40 / +44.30 |
| IRLS_uniform_distance | 3.27 ± 0.56 (2.33) | 49.73 ± 5.83 (43.12) | 49.92 ± 5.85 (43.32) | +49.73 / +43.12 |
| WLS_full_T0 | 3.20 ± 0.65 (2.03) | 49.49 ± 5.43 (44.86) | 49.66 ± 5.48 (45.19) | +49.49 / +44.86 |
| 0A_RANSAC | 3.29 ± 0.51 (2.35) | 51.25 ± 5.04 (46.49) | 51.43 ± 5.07 (46.52) | +51.25 / +46.49 |

IRLS_full: w0 = exp(-log_var)·cos α̂; IRLS_cos: w0 = cos α̂; IRLS_uniform: w0 = 1; *_distance / *_angular: the other residual type (delta 5); WLS_full_T0: no Cauchy reweighting; 0A_RANSAC: run_oracle_baselines.geometry on the same predicted inputs.

Set Transformer: 110531 params, 600 epochs, seeds 0,1,2 averaged, final epoch, 17 geometric features, flip aug on, w0=full, train noise fixed per scene (as in a real OOF CSV) + train jitter dir 2.0 deg / rel 0.02; 69 s/model.

Per fold E_3D (ST_ens): f0 9.27, f1 10.06, f2 12.30, f3 9.72, f4 8.13

Per-seed pooled E_3D: s0 9.94, s1 11.42, s2 10.12

Per fold E_XY (IRLS_full): f0 3.58, f1 2.79, f2 3.42, f3 2.85, f4 2.16

## Breakdowns

Scene terciles (mean errors):

| split | tercile | range | n | IRLS_full_E_XY | IRLS_full_E_3D | ST_ens_E_XY | ST_ens_E_3D |
|---|---|---|---|---|---|---|---|
| overlap | low | 0.00–0.34 | 32 | 4.30 | 69.95 | 5.90 | 12.62 |
| overlap | mid | 0.35–0.56 | 32 | 2.76 | 47.33 | 4.75 | 10.45 |
| overlap | high | 0.58–0.95 | 32 | 1.84 | 32.51 | 2.08 | 6.60 |
| ndrops | low | 5.00–16.00 | 32 | 5.05 | 67.06 | 6.72 | 14.43 |
| ndrops | mid | 17.00–31.00 | 32 | 2.59 | 50.01 | 4.20 | 8.44 |
| ndrops | high | 32.00–75.00 | 32 | 1.26 | 32.72 | 1.81 | 6.80 |

Spearman ρ (p): IRLS_full_E_XY~overlap_frac -0.46 (2.5e-06); IRLS_full_E_3D~overlap_frac -0.59 (3.6e-10); ST_ens_E_XY~overlap_frac -0.44 (6.4e-06); ST_ens_E_3D~overlap_frac -0.34 (0.00077); IRLS_full_E_XY~n_drops -0.63 (8.7e-12); IRLS_full_E_3D~n_drops -0.55 (4.7e-09); ST_ens_E_XY~n_drops -0.54 (1.2e-08); ST_ens_E_3D~n_drops -0.44 (8.1e-06)

Per drop (IRLS_full on full scenes):

| drops | n | resid mm mean / median | ang resid ° median | dir err ° mean / median | flipped | ray sign < 0 |
|---|---|---|---|---|---|---|
| isolated | 1114 | 2.11 / 1.50 | 0.42 | 1.44 / 0.45 | 0.004 | 0.004 |
| overlap | 1506 | 2.80 / 1.88 | 0.93 | 3.05 / 0.95 | 0.005 | 0.006 |

Notes:
- Predictions are out-of-fold (standard stacking): the inputs of a training scene come from an encoder trained on the other folds (which include the current val fold); val inputs come from an encoder that never saw those scenes. Scalers are fit on the training folds only.
- GT drop centres are used (centre localisation error is not modelled).
- Runtime 89 s total; IRLS 1.128 ms/scene (batched, CPU).
