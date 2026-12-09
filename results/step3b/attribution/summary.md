# Step 3B error attribution (all 5 folds, OOF, same ST protocol, 3 seeds, final epoch)

Cell: pooled mean ± std of fold means (pooled median), mm. A3/A4/A4b use only detections matched to GT (Hungarian 4 mm on refined centres; diagnostics-level oracle on WHICH drops are kept). A5 = P2.

| set | description | hybrid E_XY | hybrid E_Z | **hybrid E_3D** | ST-XY E_XY | ST-XY E_3D | IRLS E_XY |
|---|---|---|---|---|---|---|---|
| A1 | GT centres + Step 3A encoder 4-rot TTA (stored results/step3a/cnx_fixed) | 1.41 ± 0.60 (0.83) | 4.68 ± 0.87 (3.44) | **5.14 ± 1.10 (3.76)** | 1.47 ± 0.43 (0.90) | 5.15 ± 0.98 (3.80) | 1.41 ± 0.60 (0.83) |
| A1r | A1 recomputed with this script's ST code (sanity check) | 1.41 ± 0.60 (0.83) | 4.68 ± 0.87 (3.44) | **5.14 ± 1.10 (3.76)** | 1.47 ± 0.43 (0.90) | 5.15 ± 0.98 (3.80) | 1.41 ± 0.60 (0.83) |
| A2 | GT centres + Step 3A encoder, no TTA | 2.27 ± 0.63 (1.53) | 5.79 ± 0.98 (4.46) | **6.59 ± 1.06 (5.26)** | 2.57 ± 0.78 (1.83) | 6.76 ± 1.22 (5.17) | 2.27 ± 0.63 (1.53) |
| A4b | matched detections, Step 3A encoder at RAW detected centres | 2.13 ± 0.76 (1.42) | 5.84 ± 1.55 (4.91) | **6.50 ± 1.59 (5.11)** | 2.19 ± 0.64 (1.40) | 6.57 ± 1.61 (5.22) | 2.13 ± 0.76 (1.42) |
| A3 | matched detections, refined encoder at RAW detected centres (positions not refined) | 1.76 ± 0.28 (1.22) | 6.16 ± 1.34 (4.10) | **6.64 ± 1.20 (4.63)** | 1.95 ± 0.16 (1.52) | 6.80 ± 1.33 (4.84) | 1.76 ± 0.28 (1.22) |
| A4 | matched detections, refined encoder, REFINED positions | 1.76 ± 0.28 (1.21) | 6.25 ± 0.86 (4.17) | **6.73 ± 0.78 (4.46)** | 1.92 ± 0.14 (1.29) | 6.86 ± 0.84 (4.69) | 1.76 ± 0.28 (1.21) |
| A5a | all raw detections (FPs + misses), refined positions, Step 3A 17 features, w0 = exp(-s)cos a | 1.75 ± 0.30 (1.21) | 5.62 ± 1.18 (4.01) | **6.13 ± 1.03 (4.50)** | 2.00 ± 0.17 (1.48) | 6.28 ± 1.08 (4.61) | 1.75 ± 0.30 (1.21) |
| P2 | = A5: all raw detections, 20 features (+conf, valid, nn_dist), w0 = conf*valid*exp(-s)cos a | 1.79 ± 0.31 (1.25) | 5.31 ± 1.22 (3.17) | **5.94 ± 1.05 (3.62)** | 2.03 ± 0.27 (1.53) | 6.11 ± 1.24 (4.15) | 1.79 ± 0.31 (1.25) |

A1r reproduces the stored A1 hybrid E_3D: 5.143 vs 5.143 mm.

Step deltas (hybrid E_3D mean): A1→A2 +1.45; A2→A4b -0.09; A4b→A3 +0.14; A3→A4 +0.09; A4→A5a -0.60; A5a→P2 -0.20
