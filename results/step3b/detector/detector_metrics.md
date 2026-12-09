# Step 3B Task 1 - drop-centre detector (5-fold OOF)

Model: `scripts/models/center_detector.py` DropCenterDetector (convnext_tiny + FPN, stride-4 heatmap + offset, letterbox long edge 1024). Final-epoch weights; tau_k / margin / r_nms chosen by F0.5 (4 mm Hungarian) on the OOF detections of each fold's TRAINING scenes only.

## Overall (96 scenes, 2620 candidate drops)

| match radius | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| 4mm | 0.9976 | 0.9714 | 0.9843 | 2545 | 6 | 75 |
| 2mm | 0.9973 | 0.9710 | 0.9839 | 2544 | 7 | 76 |

Matched centre error (mm): mean 0.097, median 0.077, p90 0.141

## Centre-error distribution (native px, det - GT)

n=2545; bias dx +0.45, dy +0.50; sigma dx 1.16, dy 0.83 (robust 1.4826*MAD: 0.30, 0.29); radial p50 0.77, p90 1.41, p99 5.58, max 39.0; frac <= 8 px 0.996, <= 16 px 1.000

## Missed drops by overlap

| flag | isolated n / missed / rate | overlapping n / missed / rate |
|---|---|---|
| overlap | 1114 / 9 / 0.0081 | 1506 / 66 / 0.0438 |
| overlap_recomputed | 1118 / 8 / 0.0072 | 1502 / 67 / 0.0446 |

(step3a `overlap` vs recomputed flag agreement: 0.992)

## FP by type (kept, unmatched @4 mm)

| satellite | merged | truncated | other |
|---|---|---|---|
| 0 | 4 | 2 | 0 |

## Per fold

| fold | tau | margin px | r_nms mm | train F0.5 | val P@4 | R@4 | F1@4 | P@2 | R@2 | F1@2 | med err mm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.14 | 200 | 3 | 0.9934 | 1.0000 | 0.9680 | 0.9837 | 1.0000 | 0.9680 | 0.9837 | 0.080 |
| 1 | 0.05 | 200 | 3 | 0.9937 | 0.9981 | 0.9653 | 0.9814 | 0.9981 | 0.9653 | 0.9814 | 0.076 |
| 2 | 0.14 | 190 | 2 | 0.9934 | 0.9937 | 0.9895 | 0.9916 | 0.9937 | 0.9895 | 0.9916 | 0.076 |
| 3 | 0.14 | 200 | 2 | 0.9945 | 0.9952 | 0.9631 | 0.9789 | 0.9929 | 0.9608 | 0.9766 | 0.072 |
| 4 | 0.14 | 200 | 2 | 0.9933 | 1.0000 | 0.9716 | 0.9856 | 1.0000 | 0.9716 | 0.9856 | 0.077 |

## Latency (batch 1, full-res input, incl. resize + decode)

GPU-resident uint8: median 141.4 ms; incl. H2D from pinned: median 141.1 ms. batch 1, RTX 4080 SUPER (shared with another training job), bf16 autocast, full-res 2970x2100 uint8 input incl. internal letterbox resize + decode

QC: qc/step3b/detector/qc_val_scenes.png (scenes [70, 80, 88]), qc/step3b/detector/recall_vs_threshold.png

## Notes

- **misses_breakdown**: 75 misses = 28 candidates whose centre lies inside the tuned edge margin (150-200 px from the page edge; no candidate is <150 px from an edge in this dataset, truncated drops are) + 45 drops whose centre is <4 mm (median ~2 mm) from another candidate centre (one peak for two co-located centres at stride 4 = 1.16 mm/cell + NMS) + 2 others.
- **centre_bias**: Detections are biased by about +0.5 px in both x and y (det - GT) even though training used all 8 D4 elements. That pattern fits GT centres being in pixel-centre convention (visual = 10*x_mm + 0.5, 2970 - 10*y_mm + 0.5) rather than the pixel-edge convention in coord_convention.json; under that hypothesis the D4 flips in scene_augment introduce +-0.5 px (0.05 mm) label inconsistencies. Negligible for matching and for the 8 px jitter.
- **margin_policy**: The F0.5 selection picks margin 190-200 px. This is an interior optimum of the grid 0..250, chosen on train-fold OOF only. It removes the edge FPs on truncated drops.
- **tau_floor**: For fold 1, tau=0.05 equals the raw-detection floor, so its optimum may be lower than 0.05.
- **latency**: Measured while the other agent's ConvNeXt-S job held the GPU at 100% util -> median ~141 ms. An identical-architecture measurement earlier (GPU shared only with this detector's own training) gave median 22.3 ms (GPU-resident) / 22.6 ms (incl. pinned H2D); ~22 ms is the representative figure.

Training: 5 folds x 160 epochs (76-77 scenes, bs 4, AdamW lr 4e-4 wd 0.05, cosine, bf16, clip 5), 12.1-13.2 min/fold, 62 min total; peak 4.7 GB allocated. Quick-val F1@tau0.3 plateaued from ~epoch 80.
