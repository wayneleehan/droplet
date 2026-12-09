# Step 3B micro_refine — folds [0, 1, 2, 3, 4]
Total train time 77.0 min; inference throughput {'crops_per_s_bs32_bf16': 232.68398002745505}; train args {'epochs': 30, 'sigma': 8.0, 'clip': 20.0, 'zero_frac': 0.1, 'neg_frac': 0.2, 'flat_p': 0.5, 'lr_backbone': 3e-05, 'lr_head': 0.0003, 'batch_size': 32, 'accum': 1, 'w_ctr': 1.0, 'w_val': 0.5}
Crops: roi_align from full-res page, flat paper fill off-page (downstream inference path). Jitter per axis N(0, σ) px clipped to ±3σ (seeded); centre error = |crop centre (+ predicted delta) − GT| in mm.

## Per-drop metrics vs crop-centre jitter

| model | TTA | σ px | n | axial mean ° | axial med ° | flip % | α MAE ° | W rel% med | L rel% med | tail rel% med | ctr err before mean/med mm | ctr err after mean/med/p95 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step3a | notta | 0 | 2620 | 1.34 | 0.47 | 0.19 | 0.70 | 0.83 | 0.70 | 1.34 | 0.000 / 0.000 | — |
| step3a | notta | 4 | 2620 | 1.34 | 0.49 | 0.23 | 0.72 | 0.90 | 0.77 | 1.38 | 0.501 / 0.472 | — |
| step3a | notta | 8 | 2620 | 1.46 | 0.54 | 0.15 | 0.77 | 1.12 | 0.97 | 1.57 | 1.003 / 0.943 | — |
| step3a | notta | 12 | 2620 | 1.53 | 0.59 | 0.08 | 0.82 | 1.41 | 1.29 | 1.89 | 1.481 / 1.380 | — |
| refined | notta | 0 | 2620 | 1.29 | 0.42 | 0.19 | 0.67 | 0.75 | 0.63 | 1.28 | 0.000 / 0.000 | 0.088 / 0.076 / 0.155 |
| refined | notta | 4 | 2620 | 1.28 | 0.41 | 0.11 | 0.68 | 0.77 | 0.65 | 1.29 | 0.501 / 0.472 | 0.091 / 0.077 / 0.157 |
| refined | notta | 8 | 2620 | 1.26 | 0.43 | 0.19 | 0.71 | 0.84 | 0.71 | 1.33 | 1.003 / 0.943 | 0.107 / 0.082 / 0.209 |
| refined | notta | 12 | 2620 | 1.39 | 0.48 | 0.23 | 0.75 | 0.84 | 0.77 | 1.44 | 1.481 / 1.380 | 0.180 / 0.091 / 0.651 |
| step3a | tta | 0 | 2620 | 1.14 | 0.30 | 0.19 | 0.61 | 0.76 | 0.57 | 1.13 | 0.000 / 0.000 | — |
| step3a | tta | 4 | 2620 | 1.15 | 0.31 | 0.15 | 0.62 | 0.84 | 0.64 | 1.15 | 0.501 / 0.472 | — |
| step3a | tta | 8 | 2620 | 1.26 | 0.34 | 0.15 | 0.67 | 1.03 | 0.84 | 1.30 | 1.003 / 0.943 | — |
| step3a | tta | 12 | 2620 | 1.27 | 0.36 | 0.11 | 0.73 | 1.39 | 1.18 | 1.72 | 1.481 / 1.380 | — |
| refined | tta | 0 | 2620 | 1.03 | 0.28 | 0.19 | 0.58 | 0.72 | 0.54 | 1.02 | 0.000 / 0.000 | 0.083 / 0.073 / 0.139 |
| refined | tta | 4 | 2620 | 1.07 | 0.27 | 0.19 | 0.58 | 0.73 | 0.56 | 1.04 | 0.501 / 0.472 | 0.086 / 0.075 / 0.142 |
| refined | tta | 8 | 2620 | 1.12 | 0.30 | 0.15 | 0.60 | 0.77 | 0.58 | 1.04 | 1.003 / 0.943 | 0.102 / 0.077 / 0.195 |
| refined | tta | 12 | 2620 | 1.13 | 0.31 | 0.11 | 0.65 | 0.78 | 0.65 | 1.15 | 1.481 / 1.380 | 0.173 / 0.088 / 0.632 |

## Validity head (refined, no-TTA, held-out val-scene negatives)

| negative type | n | AUC vs pos (GT+N(0,8px)) | AUC vs pos (exact GT) | reject rate @0.5 |
|---|---|---|---|---|
| sat | 4000 | 0.9990 | 0.9992 | 0.992 |
| trunc | 642 | 0.6267 | 0.6966 | 0.238 |
| mid | 860 | 0.9989 | 0.9994 | 0.981 |
| gtjit | 2620 | 0.9989 | 0.9997 | 0.910 |
| empty | 1920 | 1.0000 | 1.0000 | 1.000 |

All negatives pooled: AUC 0.9753; precision@0.5 0.7711, recall@0.5 0.9977 (n_pos 2620, n_neg 10042); recall at exact GT 1.0000
