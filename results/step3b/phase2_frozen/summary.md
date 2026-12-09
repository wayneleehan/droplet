# Step 3B Phase 2 (frozen detector + encoder, ST on zero-GT-centre OOF features)

Cell: pooled mean ± std of the 5 fold means (pooled median), mm; 96 scenes, 5 folds; ST = 3 seeds averaged, 600 epochs, final epoch, drop subsampling U(0.6,1) + {id,hflip,vflip,rot180}, IRLS recomputed, no extra jitter. hybrid = IRLS XY + ST Z; ST-XY = ST residual XY + ST Z.

| set | description | hybrid E_XY | hybrid E_Z | **hybrid E_3D** | ST-XY E_XY | ST-XY E_3D | IRLS E_XY |
|---|---|---|---|---|---|---|---|
| P2 | = A5: all raw detections, 20 features (+conf, valid, nn_dist), w0 = conf*valid*exp(-s)cos a | 1.79 ± 0.31 (1.25) | 5.31 ± 1.22 (3.17) | **5.94 ± 1.05 (3.62)** | 2.03 ± 0.27 (1.53) | 6.11 ± 1.24 (4.15) | 1.79 ± 0.31 (1.25) |
| P2_tta | P2 with the 4-rot TTA encoder outputs | 1.17 ± 0.35 (0.81) | 5.71 ± 1.68 (4.47) | **5.99 ± 1.67 (4.77)** | 1.32 ± 0.35 (0.98) | 6.04 ± 1.65 (4.83) | 1.17 ± 0.35 (0.81) |

Reference (Step 3A, GT centres + TTA, hybrid): E_3D 5.14 ± 1.10 (3.76).

## Detector + refinement (matched detections, Hungarian 4 mm on refined centres)

Detections 2551, GT drops 2620, matched 2545 (P 0.998, R 0.971).

| centres | mean mm | median mm | p90 mm | p99 mm | σx px | σy px | robust σx/σy px | >1 mm | >2 mm |
|---|---|---|---|---|---|---|---|---|---|
| raw | 0.098 | 0.077 | 0.141 | 0.590 | 1.18 | 0.83 | 0.30/0.29 | 0.2% | 0.0% |
| refined | 0.086 | 0.078 | 0.122 | 0.365 | 0.61 | 0.60 | 0.29/0.30 | 0.1% | 0.0% |
| refined_tta | 0.082 | 0.074 | 0.111 | 0.304 | 0.58 | 0.59 | 0.23/0.23 | 0.2% | 0.0% |

Encoder training jitter σ = 8 px/axis; measured raw σ / 8 px = 0.13 -> MISMATCH > 2x.

Per-drop metrics:

| encoder @ centres | n | axial mean / median ° | flip % | α MAE ° | W rel med % | L rel med % | tail rel med % |
|---|---|---|---|---|---|---|---|
| refined_enc@det (no-TTA) | 2545 | 1.26 / 0.41 | 0.16 | 0.67 | 0.75 | 0.62 | 1.24 |
| refined_enc@det (TTA) | 2545 | 1.02 / 0.27 | 0.24 | 0.57 | 0.70 | 0.53 | 1.01 |
| step3a_enc@det (no-TTA) | 2545 | 1.31 / 0.46 | 0.24 | 0.69 | 0.81 | 0.69 | 1.33 |
| step3a_enc@GT, same drops (no-TTA) | 2545 | 1.34 / 0.47 | 0.20 | 0.69 | 0.81 | 0.69 | 1.32 |
| step3a_enc@GT, same drops (TTA) | 2545 | 1.14 / 0.30 | 0.16 | 0.59 | 0.75 | 0.56 | 1.10 |
| step3a_enc@GT, all 2620 (no-TTA) | 2620 | 1.35 / 0.48 | 0.19 | 0.70 | 0.82 | 0.70 | 1.34 |

valid_prob: matched mean 0.970, unmatched (FP) mean 0.891 (n=6); AUC valid 0.828, AUC conf 0.885.

## Equivalence (PhysicsOriginNet.forward end-to-end vs CSV pipeline)

max |diff| 2.736e-05 mm (mean 9.05e-06), per method {'hybrid': 2.7358372250319007e-05, 'st': 2.7358372250319007e-05}; 96 scenes; detection-count mismatches 0; max refined-centre diff 8.53e-14 mm.

## Latency (scripts/infer_single_image.py, fold 0 val scene 0, K = 62)

Batch-1 end-to-end on NVIDIA GeForce RTX 4080 SUPER (bf16, image already on GPU): mean 145.1 ms, median 145.0 ms (30 runs after 5 warm-up); peak 1.69 GB. Stage breakdown (mean, with cuda syncs, total 146.4 ms): detector 8.0, paper 1.4, crops 2.5, encoder 129.5, irls_st 4.7 ms.
Prediction on that scene: hybrid E_3D 0.82 mm.

Notes: standard stacking caveat -- a training scene's OOF features come from the detector/encoder of its own val fold (trained on folds including the current val fold); val inputs come from models that never saw them. Checkpoints: runs/step3b/phase2_frozen/fold{k}/physics_origin_net.pt.
