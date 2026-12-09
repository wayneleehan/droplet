# Naive end-to-end baseline: cnxs_rgb_noaug_f0

backbone `convnext_small` (convnext_small.fb_in22k_ft_in1k), img 512, aug off, dye False, epochs 300, bs 8, seed 0. Wall time 5.8 min.

All errors in mm. 'best' = best-val-E_3D checkpoint (val fold is the test fold -> optimistically biased); 'final' = last epoch (unbiased); 'train_mean' = predict train-fold mean source.

## Pooled over all val scenes

| model | n | E_XY mean ± std (median) | E_Z | E_3D | Z bias |
|---|---|---|---|---|---|
| best | 20 | 28.9 ± 19.9 (19.9) | 15.6 ± 12.5 (11.9) | 35.4 ± 19.3 (31.2) | -8.4 |
| final | 20 | 31.9 ± 20.8 (23.1) | 17.1 ± 13.1 (11.8) | 38.9 ± 20.0 (34.0) | -9.3 |
| train_mean | 20 | 251.7 ± 95.0 (281.5) | 50.7 ± 26.7 (51.7) | 259.0 ± 92.8 (283.6) | -2.4 |

## Per fold

| fold | model | n | E_XY | E_Z | E_3D | Z bias |
|---|---|---|---|---|---|---|
| 0 | best | 20 | 28.9 ± 19.9 (19.9) | 15.6 ± 12.5 (11.9) | 35.4 ± 19.3 (31.2) | -8.4 |
| 0 | final | 20 | 31.9 ± 20.8 (23.1) | 17.1 ± 13.1 (11.8) | 38.9 ± 20.0 (34.0) | -9.3 |
| 0 | train_mean | 20 | 251.7 ± 95.0 (281.5) | 50.7 ± 26.7 (51.7) | 259.0 ± 92.8 (283.6) | -2.4 |

Best epochs: fold 0: 144

Latency (batch 1, GPU, incl. letterbox of a pre-loaded full-res image): mean 20.7 ms, median 20.8 ms (model+H2D only: mean 7.3, median 7.1 ms).
Mean s/epoch: 1.1.
