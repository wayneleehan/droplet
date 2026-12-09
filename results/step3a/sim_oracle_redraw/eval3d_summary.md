# Step 3A -- 3D evaluation (sim_oracle_redraw)

Input: simulated oracle noise (0B noisy model). 96 scenes (folds 0,1,2,3,4). Cell: pooled mean ± std of fold means (pooled median), mm. IRLS: T=3, delta=5.0 deg, residual=angular, r0=20.0 mm; IRLS Z = median r·tan(min(α̂,80°)) (biased, reference only).

| method | E_XY | E_Z | E_3D | Z bias mean / median |
|---|---|---|---|---|
| ST_ens | 9.75 ± 2.19 (5.80) | 9.52 ± 2.07 (6.07) | 15.45 ± 3.04 (10.69) | -0.08 / +1.25 |
| IRLS_full | 11.19 ± 3.51 (7.48) | 46.36 ± 7.93 (41.44) | 49.34 ± 7.78 (45.81) | +42.05 / +41.17 |
| IRLS_cos | 11.19 ± 3.51 (7.48) | 46.36 ± 7.93 (41.44) | 49.34 ± 7.78 (45.81) | +42.05 / +41.17 |
| IRLS_uniform | 10.95 ± 3.65 (6.28) | 46.14 ± 8.07 (41.36) | 49.08 ± 7.89 (45.37) | +41.79 / +40.83 |
| IRLS_full_distance | 11.92 ± 3.32 (8.33) | 47.54 ± 6.64 (42.84) | 50.76 ± 6.35 (46.63) | +43.27 / +41.52 |
| IRLS_uniform_distance | 11.24 ± 3.42 (7.40) | 46.91 ± 7.56 (43.04) | 49.91 ± 7.30 (45.25) | +42.74 / +42.57 |
| WLS_full_T0 | 12.14 ± 3.92 (7.47) | 46.62 ± 7.13 (42.41) | 50.35 ± 7.67 (46.62) | +42.22 / +42.15 |
| 0A_RANSAC | 11.90 ± 3.04 (7.94) | 46.87 ± 8.46 (42.93) | 50.01 ± 7.91 (47.56) | +46.82 / +42.93 |

IRLS_full: w0 = exp(-log_var)·cos α̂; IRLS_cos: w0 = cos α̂; IRLS_uniform: w0 = 1; *_distance / *_angular: the other residual type (delta 5); WLS_full_T0: no Cauchy reweighting; 0A_RANSAC: run_oracle_baselines.geometry on the same predicted inputs.

Set Transformer: 110531 params, 600 epochs, seeds 0,1,2 averaged, final epoch, 17 geometric features, flip aug on, w0=full, train noise redrawn per sample (0B protocol); 68 s/model.

Per fold E_3D (ST_ens): f0 14.45, f1 16.60, f2 18.29, f3 17.30, f4 10.64

Per-seed pooled E_3D: s0 16.13, s1 16.40, s2 15.62

Per fold E_XY (IRLS_full): f0 15.20, f1 12.33, f2 13.22, f3 7.89, f4 7.09

## Breakdowns

Scene terciles (mean errors):

| split | tercile | range | n | IRLS_full_E_XY | IRLS_full_E_3D | ST_ens_E_XY | ST_ens_E_3D |
|---|---|---|---|---|---|---|---|
| overlap | low | 0.00–0.33 | 32 | 17.41 | 71.21 | 14.81 | 21.80 |
| overlap | mid | 0.33–0.57 | 32 | 10.71 | 47.86 | 7.42 | 13.25 |
| overlap | high | 0.57–0.93 | 32 | 5.45 | 28.93 | 7.00 | 11.29 |
| ndrops | low | 5.00–16.00 | 32 | 20.50 | 64.52 | 16.94 | 21.41 |
| ndrops | mid | 17.00–31.00 | 32 | 9.89 | 53.23 | 9.21 | 16.21 |
| ndrops | high | 32.00–75.00 | 32 | 3.17 | 30.26 | 3.09 | 8.72 |

Spearman ρ (p): IRLS_full_E_XY~overlap_frac -0.58 (7.3e-10); IRLS_full_E_3D~overlap_frac -0.64 (1.6e-12); ST_ens_E_XY~overlap_frac -0.52 (5.9e-08); ST_ens_E_3D~overlap_frac -0.46 (1.9e-06); IRLS_full_E_XY~n_drops -0.73 (5.9e-17); IRLS_full_E_3D~n_drops -0.61 (3.9e-11); ST_ens_E_XY~n_drops -0.70 (2.5e-15); ST_ens_E_3D~n_drops -0.56 (2e-09)

Per drop (IRLS_full on full scenes):

| drops | n | resid mm mean / median | ang resid ° median | dir err ° mean / median | flipped | ray sign < 0 |
|---|---|---|---|---|---|---|
| isolated | 1138 | 7.91 / 5.61 | 1.88 | 2.36 / 1.97 | 0.000 | 0.000 |
| overlap | 1482 | 5.27 / 3.43 | 1.91 | 2.38 / 1.96 | 0.000 | 0.000 |

Notes:
- Predictions are out-of-fold (standard stacking): the inputs of a training scene come from an encoder trained on the other folds (which include the current val fold); val inputs come from an encoder that never saw those scenes. Scalers are fit on the training folds only.
- GT drop centres are used (centre localisation error is not modelled).
- Sim mode: val noise = run_oracle_baselines.val_input (identical to the 0B-3 noisy val inputs); `overlap` proxy = visible bbox intersects another visible bbox; crop_clipped_satellite = False; no spread factor (0B-3 FullPhysics used it). Reference 0B-3 noisy: E_XY 10.15, E_Z 8.64, E_3D 14.54 ± 3.26 (10.20), 0A RANSAC E_XY 11.90.
- Runtime 89 s total; IRLS 1.087 ms/scene (batched, CPU).
