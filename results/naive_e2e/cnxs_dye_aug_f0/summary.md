# Naive end-to-end baseline: cnxs_dye_aug_f0

backbone `convnext_small` (convnext_small.fb_in22k_ft_in1k), img 512, aug default_train_augment, dye True, epochs 300, bs 8, seed 0. Wall time 28.5 min.

All errors in mm. 'best' = best-val-E_3D checkpoint (val fold is the test fold -> optimistically biased); 'final' = last epoch (unbiased); 'train_mean' = predict train-fold mean source.

## Pooled over all val scenes

| model | n | E_XY mean ± std (median) | E_Z | E_3D | Z bias |
|---|---|---|---|---|---|
| best | 20 | 20.0 ± 14.8 (15.3) | 11.9 ± 10.3 (8.3) | 24.3 ± 16.6 (18.1) | -5.8 |
| final | 20 | 23.1 ± 13.8 (18.9) | 12.7 ± 10.6 (9.9) | 27.2 ± 16.1 (23.6) | -5.9 |
| train_mean | 20 | 251.7 ± 95.0 (281.5) | 50.7 ± 26.7 (51.7) | 259.0 ± 92.8 (283.6) | -2.4 |

## Per fold

| fold | model | n | E_XY | E_Z | E_3D | Z bias |
|---|---|---|---|---|---|---|
| 0 | best | 20 | 20.0 ± 14.8 (15.3) | 11.9 ± 10.3 (8.3) | 24.3 ± 16.6 (18.1) | -5.8 |
| 0 | final | 20 | 23.1 ± 13.8 (18.9) | 12.7 ± 10.6 (9.9) | 27.2 ± 16.1 (23.6) | -5.9 |
| 0 | train_mean | 20 | 251.7 ± 95.0 (281.5) | 50.7 ± 26.7 (51.7) | 259.0 ± 92.8 (283.6) | -2.4 |

Best epochs: fold 0: 234

Latency (batch 1, GPU, incl. letterbox of a pre-loaded full-res image): mean 28.2 ms, median 27.4 ms (model+H2D only: mean 10.3, median 9.3 ms).
Mean s/epoch: 5.6.
