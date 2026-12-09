# Step 3B Phase 3 -- joint end-to-end fine-tuning of PhysicsOriginNet

Cell: mean ± std of the 5 fold means (pooled median), mm, 96 val scenes. All rows evaluated through the identical path (cv2 image -> PhysicsOriginNet.perceive -> forward_from_perception). Phase 2 TTA rows = Phase 2 checkpoint (no-TTA-trained STs) on 4-rot TTA encoder outputs (not the separately trained P2_tta STs).

| model | xy | TTA | E_XY | E_Z | **E_3D** | Z bias mean / median |
|---|---|---|---|---|---|---|
| phase3 | hybrid | no | 1.78 ± 0.48 (1.10) | 4.80 ± 1.01 (3.82) | **5.43 ± 1.21 (4.29)** | +0.07 / +0.24 |
| phase3 | st | no | 1.86 ± 0.45 (1.26) | 4.80 ± 1.01 (3.82) | **5.43 ± 1.18 (4.10)** | +0.07 / +0.24 |
| phase3 | hybrid | yes | 1.18 ± 0.42 (0.82) | 4.51 ± 1.20 (3.64) | **4.81 ± 1.26 (3.86)** | +0.65 / +1.16 |
| phase3 | st | yes | 1.42 ± 0.35 (1.02) | 4.51 ± 1.20 (3.64) | **4.91 ± 1.29 (3.72)** | +0.65 / +1.16 |
| phase2 | hybrid | no | 1.79 ± 0.31 (1.25) | 5.31 ± 1.22 (3.17) | **5.94 ± 1.05 (3.62)** | +0.67 / +0.17 |
| phase2 | st | no | 2.03 ± 0.27 (1.53) | 5.31 ± 1.22 (3.17) | **6.11 ± 1.24 (4.15)** | +0.67 / +0.17 |
| phase2 | hybrid | yes | 1.17 ± 0.35 (0.81) | 4.93 ± 1.58 (2.93) | **5.29 ± 1.66 (3.27)** | +1.02 / +0.49 |
| phase2 | st | yes | 1.54 ± 0.48 (1.07) | 4.93 ± 1.58 (2.93) | **5.47 ± 1.86 (3.50)** | +1.02 / +0.49 |

Per fold (no-TTA; fold means, mm): E_XY / E_Z / E_3D / signed Z bias

| fold | P3 hybrid | P2 hybrid | P3 ST-XY | P2 ST-XY |
|---|---|---|---|---|
| 0 | 2.23 / 5.25 / 5.99 / +0.75 | 2.16 / 5.25 / 5.97 / +0.15 | 2.18 / 5.25 / 5.95 / +0.75 | 2.38 / 5.25 / 6.07 / +0.15 |
| 1 | 1.83 / 5.14 / 5.91 / -0.40 | 1.47 / 5.20 / 5.68 / +3.95 | 1.93 / 5.14 / 5.85 / -0.40 | 1.74 / 5.20 / 5.83 / +3.95 |
| 2 | 2.20 / 6.04 / 6.86 / +1.38 | 1.57 / 7.29 / 7.67 / +1.29 | 2.36 / 6.04 / 6.89 / +1.38 | 1.98 / 7.29 / 8.12 / +1.29 |
| 3 | 1.46 / 3.95 / 4.52 / +0.54 | 2.06 / 3.95 / 4.85 / +1.36 | 1.32 / 3.95 / 4.40 / +0.54 | 1.81 / 3.95 / 4.70 / +1.36 |
| 4 | 1.13 / 3.57 / 3.85 / -1.96 | 1.66 / 4.86 / 5.50 / -3.36 | 1.47 / 3.57 / 4.03 / -1.96 | 2.23 / 4.86 / 5.82 / -3.36 |

## Paired per-scene E_3D, Phase 3 - Phase 2 (Wilcoxon signed-rank, two-sided)

| xy / TTA | mean diff mm | median diff mm | frac improved | p |
|---|---|---|---|---|
| hybrid | -0.504 | -0.036 | 0.51 | 0.532 |
| st | -0.680 | -0.272 | 0.57 | 0.155 |
| hybrid_tta | -0.481 | -0.142 | 0.55 | 0.39 |
| st_tta | -0.553 | -0.142 | 0.53 | 0.241 |

Phase 2 reproduction vs results/step3b/phase2_frozen/predictions.csv (P2): hybrid max |diff| 2.74e-05 mm, st max |diff| 2.74e-05 mm

## Learned IRLS scalars and noise rule

| fold | gamma init→final | eta init→final | delta° init→final | train axial° (epoch 0) | noise | train min | peak GB |
|---|---|---|---|---|---|---|---|
| 0 | 1.000→0.985 | 1.000→0.997 | 5.00→4.98 | 1.265 | off | 5.6 | 3.52 |
| 1 | 1.000→0.985 | 1.000→0.994 | 5.00→4.99 | 1.151 | off | 4.1 | 3.52 |
| 2 | 1.000→0.987 | 1.000→0.982 | 5.00→5.03 | 1.123 | off | 4.1 | 3.52 |
| 3 | 1.000→0.983 | 1.000→0.991 | 5.00→5.01 | 1.274 | off | 4.2 | 3.53 |
| 4 | 1.000→0.993 | 1.000→0.995 | 5.00→5.05 | 1.007 | off | 4.1 | 3.51 |

## Per-drop metrics on matched val detections (no-TTA; forgetting check)

| model | n matched | axial mean/med ° | flip % | α MAE ° | W rel med % | L rel med % | tail rel med % | ctr err ref mm | valid AUC |
|---|---|---|---|---|---|---|---|---|---|
| phase2 | 2545 | 1.257/0.412 | 0.16 | 0.665 | 0.75 | 0.62 | 1.24 | 0.086 | 0.8281 |
| phase3 | 2545 | 1.301/0.405 | 0.16 | 1.223 | 0.90 | 1.56 | 2.98 | 0.088 | 0.9684 |

## Training curves (train-scene, augmented, mean per epoch: L3D / train hybrid E_3D mm)

- fold 0: 8.46/6.75, 10.03/7.30, 8.36/6.99, 7.61/6.12, 8.31/6.52, 7.58/6.30, 7.31/6.32, 7.66/6.34, 5.30/5.35, 5.64/5.16, 5.52/5.03, 6.74/5.69
- fold 1: 8.53/7.40, 9.61/7.60, 9.88/7.42, 8.70/6.85, 8.61/6.91, 7.12/5.95, 6.82/5.95, 6.91/5.89, 6.37/5.80, 5.98/5.40, 4.28/4.32, 5.42/5.11
- fold 2: 6.67/5.66, 8.94/7.01, 11.56/8.61, 9.11/6.97, 9.37/7.35, 8.63/6.77, 7.84/6.40, 7.70/6.21, 6.74/5.83, 5.86/5.14, 5.31/5.00, 5.40/5.16
- fold 3: 8.12/6.80, 7.76/6.45, 11.30/8.54, 8.47/6.73, 9.67/7.37, 8.62/6.90, 9.16/7.07, 7.44/6.38, 7.25/6.37, 6.52/5.53, 4.92/4.65, 6.08/5.61
- fold 4: 7.87/6.19, 11.43/8.38, 9.77/7.51, 9.56/7.29, 8.19/6.31, 7.06/5.86, 7.85/6.44, 6.61/5.59, 7.08/5.84, 5.40/4.98, 6.21/5.78, 4.62/4.44

## Latency (scripts/infer_single_image.py, Phase 3 fold 0, val scene 0, K = 62)

Batch-1 on NVIDIA GeForce RTX 4080 SUPER (bf16): mean 156.2 ms, median 156.2 ms; stages (synced, mean): detector 14.8, paper 1.5, crops 2.5, encoder 129.3, irls_st 15.5 ms; peak 1.69 GB.

Recipe: see summary.json['notes'] / scripts/train_step3b_e2e.py docstring. Checkpoints: runs/step3b/phase3_e2e/fold{k}/physics_origin_net.pt (final epoch).
