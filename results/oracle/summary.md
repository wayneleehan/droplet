# Oracle baselines (Task 3)

Pooled over 96 val scenes (folds 0,1,2,3,4); mean ± std / median, mm. 0B = ensemble mean of seeds 0,1,2, 600 epochs, final-epoch model.

| method | cond | E_XY | E_Z | E_3D | Z bias mean / median | latency ms |
|---|---|---|---|---|---|---|
| 0A_median | clean | 0.00 ± 0.00 / 0.00 | 50.33 ± 25.59 / 47.13 | 50.33 ± 25.59 / 47.13 | +50.33 / +47.13 | 0.74 |
| 0A_median | noisy | 11.90 ± 11.29 / 7.94 | 46.87 ± 30.94 / 42.93 | 50.01 ± 30.33 / 47.56 | +46.82 / +42.93 | 1.83 |
| 0A_trim20 | clean | 0.00 ± 0.00 / 0.00 | 54.89 ± 24.40 / 54.33 | 54.89 ± 24.40 / 54.33 | +54.89 / +54.33 | 0.74 |
| 0A_trim20 | noisy | 11.90 ± 11.29 / 7.94 | 122.97 ± 363.64 / 51.94 | 125.81 ± 363.03 / 53.21 | +122.97 / +51.94 | 1.83 |
| 0B_DistOnly | clean | 34.06 ± 41.41 / 19.95 | 9.62 ± 8.68 / 7.10 | 37.00 ± 40.90 / 23.99 | -0.91 / +1.24 | 1.43 |
| 0B_DistOnly | noisy | 51.81 ± 42.64 / 37.04 | 13.15 ± 11.97 / 9.08 | 54.78 ± 42.62 / 40.24 | -0.87 / -1.42 | 1.85 |
| 0B_FullPhysics | clean | 0.00 ± 0.00 / 0.00 | 3.47 ± 4.38 / 2.21 | 3.47 ± 4.38 / 2.21 | -0.49 / -0.31 | 3.09 |
| 0B_FullPhysics | noisy | 10.15 ± 10.03 / 6.74 | 8.64 ± 8.69 / 6.01 | 14.54 ± 11.91 / 10.20 | +0.36 / +0.80 | 3.55 |
| 0B_Geom | clean | 0.00 ± 0.00 / 0.00 | 4.13 ± 5.57 / 2.70 | 4.13 ± 5.57 / 2.70 | -0.53 / -0.26 | 4.11 |
| 0B_Geom | noisy | 10.87 ± 11.22 / 6.79 | 13.46 ± 12.84 / 9.46 | 19.34 ± 14.68 / 16.96 | -1.55 / +0.15 | 5.27 |

0A diagnostic -- Z estimator evaluated at the GT (X0,Y0) (pure drag/gravity bias of r·tanα):

- clean: median-Z signed error mean +50.33 mm (median +47.13); trim20 mean +54.89 mm; RANSAC fallbacks 0
- noisy: median-Z signed error mean +53.59 mm (median +49.45); trim20 mean +130.60 mm; RANSAC fallbacks 0

Per-seed spread of pooled mean error (std over seeds), params, train time per model:

- 0B_DistOnly/clean: E_XY 37.72±0.62, E_Z 10.55±0.43, E_3D 40.84±0.69; 109763 params; 87s/model
- 0B_DistOnly/noisy: E_XY 54.02±2.38, E_Z 13.95±0.55, E_3D 57.28±2.47; 109763 params; 89s/model
- 0B_Geom/clean: E_XY 0.00±0.00, E_Z 4.21±0.09, E_3D 4.21±0.09; 110147 params; 137s/model
- 0B_Geom/noisy: E_XY 11.04±0.23, E_Z 13.77±0.20, E_3D 19.66±0.34; 110147 params; 203s/model
- 0B_FullPhysics/clean: E_XY 0.00±0.00, E_Z 3.55±0.05, E_3D 3.55±0.05; 110403 params; 130s/model
- 0B_FullPhysics/noisy: E_XY 10.46±0.18, E_Z 9.36±0.29, E_3D 15.33±0.32; 110403 params; 182s/model
