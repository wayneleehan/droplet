# Step 3B micro_refine — folds [0]
Total train time 0.8 min; inference throughput {'crops_per_s_bs32_bf16': 312.5738351885697}; train args {'epochs': 1, 'sigma': 8.0, 'clip': 20.0, 'zero_frac': 0.1, 'neg_frac': 0.2, 'flat_p': 0.5, 'lr_backbone': 3e-05, 'lr_head': 0.0003, 'batch_size': 32, 'accum': 1, 'w_ctr': 1.0, 'w_val': 0.5}
Crops: roi_align from full-res page, flat paper fill off-page (downstream inference path). Jitter per axis N(0, σ) px clipped to ±3σ (seeded); centre error = |crop centre (+ predicted delta) − GT| in mm.

## Per-drop metrics vs crop-centre jitter

| model | TTA | σ px | n | axial mean ° | axial med ° | flip % | α MAE ° | W rel% med | L rel% med | tail rel% med | ctr err before mean/med mm | ctr err after mean/med/p95 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step3a | notta | 0 | 562 | 1.04 | 0.46 | 0.18 | 0.69 | 0.79 | 0.68 | 1.36 | 0.000 / 0.000 | — |
| step3a | notta | 4 | 562 | 1.03 | 0.49 | 0.18 | 0.70 | 0.86 | 0.72 | 1.38 | 0.509 / 0.466 | — |
| step3a | notta | 8 | 562 | 1.12 | 0.51 | 0.00 | 0.76 | 1.00 | 0.88 | 1.50 | 1.013 / 0.961 | — |
| step3a | notta | 12 | 562 | 1.12 | 0.58 | 0.00 | 0.82 | 1.26 | 1.13 | 1.81 | 1.496 / 1.386 | — |
| refined | notta | 0 | 562 | 1.40 | 0.83 | 0.18 | 0.73 | 1.14 | 1.20 | 2.21 | 0.000 / 0.000 | 0.195 / 0.148 / 0.531 |
| refined | notta | 4 | 562 | 1.34 | 0.82 | 0.18 | 0.73 | 1.12 | 1.19 | 2.00 | 0.509 / 0.466 | 0.195 / 0.151 / 0.536 |
| refined | notta | 8 | 562 | 1.49 | 0.86 | 0.18 | 0.80 | 1.21 | 1.31 | 2.28 | 1.013 / 0.961 | 0.242 / 0.169 / 0.653 |
| refined | notta | 12 | 562 | 1.49 | 0.87 | 0.00 | 0.86 | 1.15 | 1.23 | 2.13 | 1.496 / 1.386 | 0.345 / 0.205 / 1.159 |
| step3a | tta | 0 | 562 | 0.76 | 0.32 | 0.18 | 0.59 | 0.72 | 0.56 | 1.21 | 0.000 / 0.000 | — |
| step3a | tta | 4 | 562 | 0.80 | 0.29 | 0.18 | 0.63 | 0.76 | 0.59 | 1.22 | 0.509 / 0.466 | — |
| step3a | tta | 8 | 562 | 0.94 | 0.39 | 0.18 | 0.67 | 0.97 | 0.77 | 1.22 | 1.013 / 0.961 | — |
| step3a | tta | 12 | 562 | 0.89 | 0.38 | 0.00 | 0.74 | 1.23 | 1.00 | 1.69 | 1.496 / 1.386 | — |
| refined | tta | 0 | 562 | 0.82 | 0.44 | 0.18 | 0.65 | 1.04 | 1.08 | 2.03 | 0.000 / 0.000 | 0.174 / 0.131 / 0.480 |
| refined | tta | 4 | 562 | 0.84 | 0.46 | 0.18 | 0.67 | 1.03 | 1.11 | 2.07 | 0.509 / 0.466 | 0.178 / 0.130 / 0.483 |
| refined | tta | 8 | 562 | 0.90 | 0.45 | 0.18 | 0.71 | 1.09 | 1.17 | 2.03 | 1.013 / 0.961 | 0.223 / 0.150 / 0.668 |
| refined | tta | 12 | 562 | 0.96 | 0.44 | 0.00 | 0.77 | 1.10 | 1.19 | 2.00 | 1.496 / 1.386 | 0.319 / 0.185 / 1.069 |

## Validity head (refined, no-TTA, held-out val-scene negatives)

| negative type | n | AUC vs pos (GT+N(0,8px)) | AUC vs pos (exact GT) | reject rate @0.5 |
|---|---|---|---|---|
| sat | 800 | 0.9886 | 0.9895 | 0.909 |
| trunc | 139 | 0.5913 | 0.6072 | 0.029 |
| mid | 205 | 0.9136 | 0.9220 | 0.263 |
| gtjit | 562 | 0.7362 | 0.7501 | 0.085 |
| empty | 400 | 1.0000 | 1.0000 | 1.000 |

All negatives pooled: AUC 0.8899; precision@0.5 0.3904, recall@0.5 0.9947 (n_pos 562, n_neg 2106); recall at exact GT 1.0000
