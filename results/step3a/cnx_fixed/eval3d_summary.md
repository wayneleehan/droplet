# Step 3A -- 3D evaluation (cnx_fixed)

Input: results/step3a/convnext_small/oof_drop_preds.csv. 96 scenes (folds 0,1,2,3,4). Cell: pooled mean ± std of fold means (pooled median), mm. IRLS: T=3, delta=5.0 deg, residual=angular, r0=20.0 mm; IRLS Z = median r·tan(min(α̂,80°)) (biased, reference only).

| method | E_XY | E_Z | E_3D | Z bias mean / median |
|---|---|---|---|---|
| ST_ens | 1.47 ± 0.43 (0.90) | 4.68 ± 0.87 (3.44) | 5.15 ± 0.98 (3.80) | +0.25 / +0.35 |
| IRLS_full | 1.41 ± 0.60 (0.83) | 48.23 ± 4.57 (43.04) | 48.27 ± 4.59 (43.05) | +48.23 / +43.04 |
| IRLS_cos | 1.46 ± 0.62 (0.92) | 48.28 ± 4.64 (42.34) | 48.32 ± 4.66 (42.37) | +48.28 / +42.34 |
| IRLS_uniform | 1.54 ± 0.62 (1.03) | 48.26 ± 4.74 (41.72) | 48.31 ± 4.75 (41.74) | +48.26 / +41.72 |
| IRLS_full_distance | 1.48 ± 0.55 (0.97) | 48.16 ± 4.64 (42.62) | 48.20 ± 4.65 (42.64) | +48.16 / +42.62 |
| IRLS_uniform_distance | 1.45 ± 0.60 (0.90) | 48.26 ± 4.69 (42.33) | 48.30 ± 4.70 (42.35) | +48.26 / +42.33 |
| WLS_full_T0 | 1.50 ± 0.55 (0.95) | 48.20 ± 4.58 (42.80) | 48.24 ± 4.59 (42.81) | +48.20 / +42.80 |
| 0A_RANSAC | 1.44 ± 0.57 (0.90) | 49.81 ± 4.37 (44.97) | 49.85 ± 4.38 (45.01) | +49.81 / +44.97 |

IRLS_full: w0 = exp(-log_var)·cos α̂; IRLS_cos: w0 = cos α̂; IRLS_uniform: w0 = 1; *_distance / *_angular: the other residual type (delta 5); WLS_full_T0: no Cauchy reweighting; 0A_RANSAC: run_oracle_baselines.geometry on the same predicted inputs.

Set Transformer: 110531 params, 600 epochs, seeds 0,1,2 averaged, final epoch, 17 geometric features, flip aug on, w0=full, train noise fixed per scene (as in a real OOF CSV); 62 s/model.

Per fold E_3D (ST_ens): f0 5.53, f1 4.69, f2 6.66, f3 4.74, f4 4.12

Per-seed pooled E_3D: s0 5.99, s1 6.04, s2 5.53

Per fold E_XY (IRLS_full): f0 2.22, f1 0.93, f2 1.82, f3 1.25, f4 0.79

## Breakdowns

Scene terciles (mean errors):

| split | tercile | range | n | IRLS_full_E_XY | IRLS_full_E_3D | ST_ens_E_XY | ST_ens_E_3D |
|---|---|---|---|---|---|---|---|
| overlap | low | 0.00–0.34 | 32 | 2.06 | 67.02 | 2.03 | 6.23 |
| overlap | mid | 0.35–0.56 | 32 | 1.54 | 46.18 | 1.68 | 6.00 |
| overlap | high | 0.58–0.95 | 32 | 0.63 | 31.62 | 0.69 | 3.23 |
| ndrops | low | 5.00–16.00 | 32 | 2.36 | 63.47 | 2.31 | 6.21 |
| ndrops | mid | 17.00–31.00 | 32 | 1.36 | 49.38 | 1.43 | 5.43 |
| ndrops | high | 32.00–75.00 | 32 | 0.52 | 31.97 | 0.67 | 3.82 |

Spearman ρ (p): IRLS_full_E_XY~overlap_frac -0.55 (4.7e-09); IRLS_full_E_3D~overlap_frac -0.59 (3.5e-10); ST_ens_E_XY~overlap_frac -0.50 (1.8e-07); ST_ens_E_3D~overlap_frac -0.30 (0.0028); IRLS_full_E_XY~n_drops -0.59 (3.8e-10); IRLS_full_E_3D~n_drops -0.55 (6.3e-09); ST_ens_E_XY~n_drops -0.57 (1.6e-09); ST_ens_E_3D~n_drops -0.30 (0.0026)

Per drop (IRLS_full on full scenes):

| drops | n | resid mm mean / median | ang resid ° median | dir err ° mean / median | flipped | ray sign < 0 |
|---|---|---|---|---|---|---|
| isolated | 1114 | 0.94 / 0.70 | 0.20 | 0.61 / 0.22 | 0.001 | 0.002 |
| overlap | 1506 | 1.39 / 0.91 | 0.39 | 1.72 / 0.44 | 0.002 | 0.003 |

Notes:
- Predictions are out-of-fold (standard stacking): the inputs of a training scene come from an encoder trained on the other folds (which include the current val fold); val inputs come from an encoder that never saw those scenes. Scalers are fit on the training folds only.
- GT drop centres are used (centre localisation error is not modelled).
- Runtime 81 s total; IRLS 1.113 ms/scene (batched, CPU).
