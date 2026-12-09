# Photo pipeline tests (synthetic testB-100; no retraining; Stage 3 Phase 3 15-model ensemble)

## (a) --already-rectified on the original scene PNGs

| variant | E_3D mean [CI] | median | E_XY | abs dZ | Z bias | mean K | max abs diff vs Stage 3 per-scene pred (mm) |
|---|---|---|---|---|---|---|---|
| synthetic_notta | 2.799 [2.36, 3.28] | 2.04 | 0.79 | 2.51 | +0.41 | 25.4 | 4.99e-05 (Stage 3 E_3D 2.799) |
| synthetic_tta | 2.808 [2.37, 3.28] | 2.01 | 0.68 | 2.58 | +0.16 | 25.4 | 4.99e-05 (Stage 3 E_3D 2.808) |
| real_notta | 2.741 [2.24, 3.36] | 2.05 | 0.75 | 2.48 | -0.22 | 28.7 |  |
| real_tta | 2.901 [2.35, 3.57] | 1.98 | 0.66 | 2.68 | -0.52 | 28.8 |  |

## Edge-margin rule cost (clean pages, paired over the 100 scenes, real - synthetic)

| TTA | synthetic E_3D | real E_3D | diff [CI] | Wilcoxon p | E_XY syn/real | abs dZ syn/real | K syn/real |
|---|---|---|---|---|---|---|---|
| notta | 2.799 | 2.741 | -0.058 [-0.50, +0.42] | 0.34 | 0.79 / 0.75 | 2.51 / 2.48 | 25.4 / 28.7 |
| tta | 2.808 | 2.901 | +0.093 [-0.32, +0.59] | 0.59 | 0.68 / 0.66 | 2.58 / 2.68 | 25.4 / 28.8 |

## (b) Full photo path on synthetic photos (cache/photo_sim/photos)

| variant | photo E_3D [CI] | median | clean E_3D | photo - clean [CI] | Wilcoxon p | failed | with warnings |
|---|---|---|---|---|---|---|---|
| synthetic_notta | 2.828 [2.39, 3.31] | 2.05 | 2.799 | +0.029 [-0.06, +0.12] | 0.45 | 0 | 3 |
| synthetic_tta | 2.833 [2.38, 3.32] | 2.02 | 2.808 | +0.025 [-0.07, +0.12] | 0.74 | 0 | 3 |
| real_notta | 2.575 [2.14, 3.09] | 2.05 | 2.741 | -0.166 [-0.41, +0.05] | 0.66 | 0 | 3 |
| real_tta | 2.763 [2.29, 3.28] | 2.15 | 2.901 | -0.138 [-0.44, +0.13] | 0.74 | 0 | 3 |

Warnings (3 photos): low resolution 0, low confidence 1, orientation 0, strong perspective 2.

## Rectification: upright synthetic photos (n=100)

- failures: 0; corner error mean 0.032 px, max-corner median 0.033, worst 0.34 px (orientation-agnostic worst 0.34 px); page displacement max 0.028 mm; mean |RGB| diff to the clean render 3.12; 1.2 s/photo

## Rectification: rotated / EXIF photos, default rule (rotate 0) (n=33)

- failures: 0; corner error mean 2541.603 px, max-corner median 3736.372, worst 4969.91 px (orientation-agnostic worst 0.09 px); page displacement max 363.607 mm; mean |RGB| diff to the clean render 14.30; 1.2 s/photo
  - exif3: page top correct in 1/1; orientation warnings 0/1
  - exif6: page top correct in 1/1; orientation warnings 0/1
  - exif8: page top correct in 1/1; orientation warnings 0/1
  - rot180: page top correct in 0/10; orientation warnings 0/10
  - rot90ccw: page top correct in 10/10; orientation warnings 10/10
  - rot90cw: page top correct in 0/10; orientation warnings 10/10

## Rectification: rotated photos with the correct --rotate (n=33)

- failures: 0; corner error mean 0.024 px, max-corner median 0.027, worst 0.09 px (orientation-agnostic worst 0.09 px); page displacement max 0.009 mm; mean |RGB| diff to the clean render 3.26; 1.2 s/photo
  - exif3: page top correct in 1/1 (rotate given 0); orientation warnings 0/1
  - exif6: page top correct in 1/1 (rotate given 0); orientation warnings 0/1
  - exif8: page top correct in 1/1 (rotate given 0); orientation warnings 0/1
  - rot180: page top correct in 10/10 (rotate given 180); orientation warnings 0/10
  - rot90ccw: page top correct in 10/10 (rotate given 90); orientation warnings 0/10
  - rot90cw: page top correct in 10/10 (rotate given 270); orientation warnings 0/10
