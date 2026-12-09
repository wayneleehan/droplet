# Naive end-to-end baseline: cnxs_rgb_aug

backbone `convnext_small` (convnext_small.fb_in22k_ft_in1k), img 512, aug default_train_augment, dye False, epochs 300, bs 8, seed 0. Wall time 98.9 min.

All errors in mm. 'best' = best-val-E_3D checkpoint (val fold is the test fold -> optimistically biased); 'final' = last epoch (unbiased); 'train_mean' = predict train-fold mean source.

## Pooled over all val scenes

| model | n | E_XY mean ± std (median) | E_Z | E_3D | Z bias |
|---|---|---|---|---|---|
| best | 96 | 17.5 ± 13.2 (13.3) | 12.0 ± 9.3 (10.3) | 22.4 ± 14.5 (19.2) | +0.6 |
| final | 96 | 18.1 ± 12.5 (14.7) | 12.5 ± 9.9 (11.9) | 23.1 ± 14.2 (19.3) | +0.9 |
| train_mean | 96 | 230.6 ± 85.2 (235.7) | 51.8 ± 28.1 (52.1) | 239.4 ± 81.4 (246.2) | -0.0 |

## Per fold

| fold | model | n | E_XY | E_Z | E_3D | Z bias |
|---|---|---|---|---|---|---|
| 0 | best | 20 | 21.0 ± 12.2 (19.4) | 10.7 ± 8.4 (8.6) | 24.5 ± 13.3 (21.4) | -3.0 |
| 0 | final | 20 | 21.6 ± 11.1 (22.1) | 12.2 ± 8.7 (10.5) | 25.6 ± 12.6 (26.3) | -4.6 |
| 0 | train_mean | 20 | 251.7 ± 95.0 (281.5) | 50.7 ± 26.7 (51.7) | 259.0 ± 92.8 (283.6) | -2.4 |
| 1 | best | 19 | 14.6 ± 10.7 (11.8) | 11.6 ± 11.1 (12.6) | 19.4 ± 14.4 (17.2) | +2.8 |
| 1 | final | 19 | 15.8 ± 10.8 (12.6) | 11.2 ± 11.7 (7.6) | 20.0 ± 15.1 (16.0) | +4.9 |
| 1 | train_mean | 19 | 225.3 ± 73.8 (226.8) | 51.2 ± 29.8 (43.3) | 233.9 ± 70.8 (232.3) | +2.5 |
| 2 | best | 19 | 16.8 ± 11.2 (14.1) | 10.7 ± 7.6 (8.3) | 20.7 ± 12.3 (17.1) | +1.6 |
| 2 | final | 19 | 17.7 ± 11.1 (14.1) | 11.0 ± 9.3 (9.0) | 21.9 ± 12.8 (17.8) | +4.0 |
| 2 | train_mean | 19 | 225.5 ± 100.6 (244.5) | 52.5 ± 29.3 (52.0) | 236.6 ± 92.8 (249.8) | -2.5 |
| 3 | best | 19 | 21.3 ± 17.1 (16.3) | 14.3 ± 9.2 (15.4) | 26.7 ± 18.0 (21.0) | +3.8 |
| 3 | final | 19 | 21.2 ± 14.3 (16.9) | 15.2 ± 9.7 (13.6) | 27.2 ± 15.5 (24.1) | +2.0 |
| 3 | train_mean | 19 | 238.7 ± 67.7 (228.1) | 51.6 ± 27.8 (52.7) | 246.3 ± 66.1 (243.3) | +6.3 |
| 4 | best | 19 | 13.5 ± 12.1 (9.0) | 12.8 ± 9.2 (11.8) | 20.4 ± 12.6 (18.4) | -1.9 |
| 4 | final | 19 | 14.0 ± 13.3 (8.7) | 12.8 ± 9.0 (12.0) | 20.9 ± 13.5 (17.8) | -1.7 |
| 4 | train_mean | 19 | 210.7 ± 77.9 (222.0) | 53.1 ± 27.0 (53.8) | 220.2 ± 74.3 (233.1) | -3.8 |

Best epochs: fold 0: 237, fold 1: 246, fold 2: 228, fold 3: 210, fold 4: 285

Latency (batch 1, GPU, incl. letterbox of a pre-loaded full-res image): mean 16.6 ms, median 14.5 ms (model+H2D only: mean 5.3, median 4.4 ms).
Mean s/epoch: 3.9.
