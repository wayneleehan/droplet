<div align="center">

# Droplet3D: Physics-Structured 3D Source Estimation of Spray Droplets from a Single Top-Down Image

**`<AUTHOR>`**

[[Code](https://github.com/<GITHUB_USER>/droplet)] · [Paper (coming soon)] · [[BibTeX](#citation)] · [[中文摘要](README_zh-TW.md)]

<img src="assets/teaser.jpg" width="85%" alt="teaser"/>

<sub><b>Photo-to-source pipeline on a <i>simulated</i> phone photo of a held-out testB page.</b> (a) The A4 page is detected and rectified to 10 px/mm. (b) The detected drops (green) and their estimated flight directions are shown with the predicted source (red arrow: the source lies below the page). GT (41.6, −36.1, 155.6) mm, prediction (41.8, −36.0, 154.0) mm, E_3D = 1.56 mm. The photo is synthetic. Accuracy on real photographs has not been validated (see <a href="#limitations">Limitations</a>).</sub>

</div>

---

## Abstract

We estimate the 3D source point **(X0, Y0, Z0)** of a spray or blood-spatter-like droplet pattern from **one top-down image of an A4 page**. In most scenes the source lies off the page, and its height ranges from 100 to 300 mm. Regressing the source directly from the whole image with a strong CNN plateaus at **23–25 mm** 3D error, and it memorises images: its error rises the most on unseen scenes. We therefore use a **physics-structured, zero-ground-truth pipeline**:

1. A high-resolution **ConvNeXt-T + FPN CenterNet** detector finds every drop.
2. A per-drop **micro-physics encoder** reads each stain's flight direction, impact angle α, width and length, and tail. Its outputs have physical meaning.
3. A **differentiable Cauchy-IRLS ray intersection** back-projects the stains to estimate the planar source position (X0, Y0).
4. A **Set Transformer** predicts the height Z0 as a residual on a ballistic prior. We call this combination the "hybrid" model.

The system is trained in two phases: frozen perception (Phase 2), then end-to-end fine-tuning (Phase 3). Our final model is a 15-model ensemble (3 seeds × 5 folds) trained on 561 synthetic scenes. On two locked 100-scene test sets it reaches a mean 3D error of **2.62 mm on test-100 and 2.81 mm on testB-100** (4-rotation TTA). That is about **9.6× lower** than the naive end-to-end regressor on the same test set (25.09 mm). Its learning curve is still falling (3.26 → 2.95 → 2.74 mm for N = 286 / 424 / 561 training scenes). All results are on **synthetic renders from a single generator**. Accuracy on real photographs has **not** been validated.

## Method overview

<div align="center">
<img src="assets/pipeline.svg" width="95%" alt="pipeline"/>
</div>

| Component | What it does | Code |
|---|---|---|
| **Drop detector** | timm `convnext_tiny` + FPN decoder to stride 4. It predicts a CenterNet heatmap and a sub-cell offset on a 1024-px letterbox of the 2970 × 2100 page. P 0.998 / R 0.973 at 4 mm, centre error ≈ 0.1 mm. | `scripts/models/center_detector.py`, `scripts/train_center_detector.py` |
| **Micro-physics encoder** | ConvNeXt-S on native-resolution 448-px crops (10 px/mm) around each detection. It outputs unit flight direction plus heteroscedastic log-variance, impact angle α, log W, log L, log1p tail / spine / satellite counts, centre refinement and a validity logit. | `scripts/models/micro_encoder.py`, `scripts/train_micro_encoder.py`, `scripts/train_micro_jitter_refine.py` |
| **Differentiable IRLS** | Unrolled Cauchy-IRLS intersection of the back-projected 2D rays (closed-form 2 × 2 solves, T = 3, float64, proximal regularisation for degenerate bundles). Weights are w0 = p_det^γ · valid^η · e^(−s) · cos α. | `scripts/models/diff_irls.py` |
| **Set Transformer (Z)** | SAB × 2 + PMA over standardised per-drop features. It predicts the residual Z0 − Z_med, where Z_med = median_k r_k tan α_k. The final output is "hybrid": XY from IRLS, Z from the ST. | `scripts/models/physics_origin_net.py` |
| **PhysicsOriginNet** | One `nn.Module` from raw page to (X0, Y0, Z0). Used for Phase 3 end-to-end fine-tuning and for deployment. | `scripts/models/physics_origin_net.py` |

**Training.**
- **Phase 2:** the detector and encoder are frozen. Set Transformers (3 seeds per fold) are trained on out-of-fold drop features: 600 epochs, AdamW 1e-3, cosine to 0.
- **Phase 3:** end-to-end fine-tuning of encoder + IRLS scalars + ST, with the detector frozen. 12 epochs, warm-up then cosine to 0. The loss combines SmoothL1 on hybrid XY and on Z with the per-drop physics loss as an auxiliary term.
- **Inference:** the final model averages 15 Phase 3 models (3 seeds × 5 k). TTA uses 4 rotations (rot90 × 4, no flips). Reports call this "D4 TTA", but it is 4-rotation TTA.
- **Selection:** checkpoints are final-epoch only. No choice was ever made on test-100 or testB-100.

## Main results

All distances are in mm. E_3D is the 3D Euclidean error and E_XY the planar error. |dZ| = |Ẑ − Z0|, and Z bias = mean(Ẑ − Z0). CIs are 10 000-scene bootstrap CIs of the mean. Every number below is copied from the reports in [`results/`](results/). The main sources are [`benchmark_final_consolidated.md`](results/benchmark_final_consolidated.md) (§2, §8, §9), [`benchmark_stage3.md`](results/benchmark_stage3.md) and [`photo_pipeline/summary.md`](results/photo_pipeline/summary.md).

### 1. Progress on the locked test-100 (hybrid, ensemble)

| Model | Train scenes | Ensemble | E_3D (no TTA) | E_3D (4-rot TTA) [95 % CI] |
|---|---|---|---|---|
| Naive E2E ConvNeXt-S regressor | 77 / fold | 5 | — | 25.09 [21.94, 28.47] ¹ |
| 0B-3 oracle ST, *noisy* GT drop metadata (3° / 5 %) | 77 / fold | 5 | 13.91 | — |
| 0B-3 oracle ST, *exact* GT drop metadata | 77 / fold | 5 | 3.11 | — |
| Stage 1: Phase 3 | 77 / fold | 5 | 4.01 | 3.74 [3.17, 4.37] |
| Stage 2: ST retrain | 286 | 5 | 3.52 | 3.17 [2.66, 3.73] |
| Stage 2c: + encoder retrain | 286 | 5 | 3.01 | 2.99 [2.50, 3.52] |
| Stage 2d: Phase 3 multi-seed | 286 | 15 | 2.90 [2.45, 3.39] | 2.92 [2.47, 3.41] |
| **Stage 3: full-stack retrain (ours, final)** | **561** | **15** | **2.53 [2.10, 2.98]** | **2.62 [2.20, 3.07]** |

¹ The naive E2E ensemble uses no TTA (§2c of the consolidated report). The vision rows use zero GT at test time, while the oracle rows take GT drop metadata as input. On 96-scene 5-fold CV the naive regressor scores 23.12 ± 3.13 mm, and on 290 external scenes its 5-model ensemble scores 24.83 mm.

<div align="center">
<img src="assets/progress_test100.png" width="90%" alt="progress"/><br>
<sub>Test-100 E_3D for Stages 1 to 2d (single model vs ensemble, Phase 2 / Phase 3, with and without TTA). The dashed line is the 0B-3 clean-oracle "floor", which the vision pipeline now beats. Stage 3 (2.62 / 2.53 mm) is reported in the tables.</sub>
</div>

### 2. Final model: Stage 3 Phase 3, 15-model ensemble (N = 561)

| Test set | TTA | E_3D [95 % CI] | median | E_XY | \|dZ\| | Z bias | mean single model |
|---|---|---|---|---|---|---|---|
| test-100 | no | 2.53 [2.10, 2.98] | 1.80 | 0.72 | 2.28 | +0.29 | 3.26 |
| test-100 | yes | **2.62** [2.20, 3.07] | 2.13 | 0.61 | 2.41 | +0.19 | 3.02 |
| testB-100 | no | 2.80 [2.37, 3.28] | 2.04 | 0.79 | 2.51 | +0.41 | 3.61 |
| testB-100 | yes | **2.81** [2.37, 3.28] | 2.01 | 0.68 | 2.58 | +0.16 | 3.35 |

Paired against the Stage 2d 15-ensemble (Holm over 4 tests), the differences are −0.30 / −0.38 on test-100 (TTA / no TTA) and −0.48 / −0.48 on testB-100. All four bootstrap CIs exclude 0. Only testB/TTA survives Holm on the Wilcoxon test (Holm p = 0.016). Taking both test sets together (n = 200), the best estimate is **about 2.7 mm**. Read the numbers as ±0.3 mm. Once the models are ensembled, TTA and the jump from 5 to 15 models change the error by less than 0.1 mm (n.s.).

### 3. Learning curve (whole stack retrained at each N; seed-0 5-model ensemble)

| N train scenes | test-100 (TTA) | testB-100 (TTA) | **both, n = 200 (TTA)** | both (no TTA) |
|---|---|---|---|---|
| 286 | 3.04 [2.56, 3.56] | 3.47 [2.87, 4.16] | **3.26** | 3.29 |
| 424 | 2.78 [2.35, 3.24] | 3.12 [2.58, 3.78] | **2.95** | 2.85 |
| 561 | 2.69 [2.26, 3.14] | 2.79 [2.35, 3.29] | **2.74** | 2.75 |

<img align="right" src="assets/learning_curve_stage3.png" width="55%" alt="learning curve"/>

- N561 − N286 = **−0.52 [−0.81, −0.25]** mm (TTA, Holm p 0.003).
- The second step (424 → 561, −0.10 to −0.21) is not significant on its own.
- **The error is still falling, with diminishing returns.**
- Most of the gain is in Z. XY also improves through the better encoders: pooled OOF axial direction error falls from 0.69° to 0.54°.
- An equal-step control (Stage 2b) shows the gain comes from data, not from more optimizer steps.

<br clear="right"/>

### 4. What mattered (held-out effect on E_3D)

| Lever | Effect |
|---|---|
| Physics-structured per-drop pipeline vs naive E2E regressor | 23.12 → 5.94 (Phase 2) on 96-scene CV |
| 5-model ensembling | −1.1 to −1.6 (Stage 1, 290 scenes) · −0.67 to −0.94 (Stage 2c P3, test-100) |
| More scenes for the ST (77 → 286) | single −0.75 to −1.21, ensemble −0.49 to −0.71 |
| Encoder retrain on ~6k drops (from 2.1k) | P3 single −0.63 / −0.51; per-drop axial error −43 %, α −27 % |
| Phase 3 end-to-end fine-tuning | −0.3 to −1.05, depending on stage |
| 4-rotation TTA | single −0.16 to −0.77; ≈ 0 after ensembling |

<div align="center">
<img src="assets/waterfall_cv96.png" width="90%" alt="CV waterfall"/><br>
<sub>96-scene 5-fold CV (Step 3B): naive E2E regressor (23.12 mm) vs the physics-structured pipeline (Phase 2 5.94, Phase 3 + TTA 4.81 mm) and oracle references. Right: per-scene error distributions (log scale).</sub>
</div>

**Did not help:**
- Train-time feature jitter: 5.15 → 10.59.
- 128-d embeddings as ST input: 20.73.
- DINOv3-S + LoRA instead of ConvNeXt-S: 8.26 vs 5.15.
- A median ensemble, a 10-model P2 + P3 ensemble, and more optimizer steps at fixed N.

The detector is **not** a bottleneck: replacing detected centres with GT centres changes E_3D by +0.01 mm. Set Transformer attention is near-uniform, so the IRLS weights carry the selectivity. See below and [`benchmark_final_consolidated.md` §4](results/benchmark_final_consolidated.md).

<div align="center">
<img src="assets/rays_irls_vs_attention.jpg" width="95%" alt="IRLS weights vs ST attention"/><br>
<sub>Phase 3 (Step 3B, 96-scene CV) on four validation scenes. Top: per-drop IRLS weights and back-projected rays converging on the predicted source. Bottom: Set Transformer PMA attention × K is near-uniform (0.92–1.12).</sub>
</div>

### 5. Photo pipeline (synthetic testB-100, no retraining)

`scripts/predict_photos.py` rectifies a top-down photo of a white A4 sheet to the training frame (2100 × 2970 px, 10 px/mm). It then runs the Stage 3 ensemble. We tested it on **simulated** photos made with `scripts/photo_sim.py`: random background, ≤ 15° tilt, ≤ 10° rotation, 10–14 px/mm, illumination gradients and shadows, blur, JPEG q85.

| Edge rule | TTA | clean pages E_3D | simulated photos E_3D [CI] | photo − clean [CI] |
|---|---|---|---|---|
| synthetic (reproduces Stage 3) | no | 2.799 | 2.828 [2.39, 3.31] | +0.029 [−0.06, +0.12] |
| synthetic | yes | 2.808 | 2.833 [2.38, 3.32] | +0.025 [−0.07, +0.12] |
| real (default) | no | 2.741 | 2.575 [2.14, 3.09] | −0.166 [−0.41, +0.05] |
| real | yes | 2.901 | 2.763 [2.29, 3.28] | −0.138 [−0.44, +0.13] |

Rectification succeeded on 100/100 upright photos, with mean corner error 0.032 px (worst 0.34 px). Photos rotated 180° or 90° clockwise need `--rotate`, because the page carries no orientation cue. These tests validate geometry, lighting and JPEG robustness only. They do **not** validate real stains (see [Limitations](#limitations)).

## Installation

```bash
git clone https://github.com/<GITHUB_USER>/droplet.git
cd droplet
python3.10 -m venv .venv && source .venv/bin/activate
# PyTorch matching your CUDA (developed with torch 2.11.0 + CUDA 12.8)
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

We developed on one RTX 4080 SUPER (16 GB). Inference loads one ensemble member at a time (about 1.5 GB GPU each).

> Most scripts call `.venv/bin/python` and resolve paths relative to the repository root. Run them from the root.

## Quick start

**Predict from photos** (full usage notes, in Traditional Chinese, are in [`docs/predict_photos.md`](docs/predict_photos.md)):

```bash
python scripts/predict_photos.py --input real_photos/ --out results/real_preds.csv \
    [--tta] [--save-rectified cache/rectified] [--rotate {0,90,180,270}] [--edge-mode real|synthetic]
```

- The **top of the photo must be the top edge of the page** (y = 297 mm).
- Optional sidecar `<stem>.json` files with `{"source_mm": [X0, Y0, Z0]}` add error columns to the CSV.
- QC overlays are written to `results/real_preds_qc/`.

**Predict on synthetic pages** (already in the 2100 × 2970 page frame):

```bash
python scripts/predict_photos.py --input data/drive_raw/<batch>/scenes/ --out results/preds.csv \
    --already-rectified --edge-mode synthetic
python scripts/infer_single_image.py --ckpt runs/stage3/phase3_E561/s0/N561/k0/physics_origin_net.pt \
    --image data/drive_raw/<batch>/scenes/scene_00001.png        # one model + latency breakdown
```

**Web demo** (Gradio, binds to 127.0.0.1 by default and never creates a public share link):

```bash
scripts/run_webapp.sh --host 127.0.0.1 --port 7860      # stop: scripts/run_webapp.sh stop
```

Latency on an RTX 4080 SUPER (bf16, batch 1, K ≈ 27 drops) is about 70 ms per model without TTA and 235 ms with TTA. A 15-model ensemble costs 15×, and latency grows roughly linearly with K. With 15 models and no TTA, 100 photos take about 15–20 min.

## Training and reproduction

The project went through numbered stages. Each stage has a report in `results/` and a matching set of scripts. All splits are written **before** training and stored in [`splits/`](splits/) (copy them to `data/meta/`, where the scripts expect them). test-100 (`new10k_split.json`) and testB-100 (`dec375_split.json`) are Z0-quintile-stratified (seed 42) and were never used for training or selection.

| Stage | Report | Main entry points |
|---|---|---|
| Step 1 / 2: data audit, oracle baselines (0A geometry, 0B-3 ST), naive E2E | `benchmark_step1_step2.md` | `inspect_and_prepare.py`, `run_oracle_baselines.py`, `train_naive_e2e.py`, `summarize_step1_step2.py` |
| Step 3A: per-drop micro encoder with GT centres | `benchmark_step3a.md` | `run_step3a_fold0.sh`, `run_step3a_5fold.sh` (`train_micro_encoder.py`), `eval_step3a_3d.py` |
| Step 3B: detector, jitter-robust encoder, Phase 2 / Phase 3 | `benchmark_step3b_final.md` | `run_center_detector_5fold.sh`, `train_micro_jitter_refine.py`, `run_phase2_frozen.sh` (`phase2_frozen.py`), `train_step3b_e2e.py` |
| Stage 1: external test on 290 new scenes (no training) | `benchmark_stage1_external.md` | `stage1_prepare.py`, `stage1_{naive,oracle,physics}.py`, `stage1_analyze.py` |
| Stage 2 / 2b: ST retrain on 286 scenes, equal-step control | `benchmark_stage2_retrain.md` | `stage2_phase2.py`, `stage2_phase3.py`, `stage2b_lc_control.py`, `stage2_report.py` |
| Stage 2c: encoder retrain (5-fold OOF) | `benchmark_stage2c_encoder.md` | `stage2c_pipeline.sh` (`stage2c_{encoder,features,phase2,phase3}.py`) |
| Stage 2d: stacking fixes, Phase 3 multi-seed | `benchmark_stage2d.md` | `stage2d_phase2.py`, `stage2d_run_phase3.sh`, `stage2d_report.py` |
| **Stage 3: 375 new scenes, retrain on 561, learning curve** | `benchmark_stage3.md` | see below |
| Photo pipeline | `photo_pipeline/summary.md` | `photo_rectify.py`, `photo_sim.py`, `photo_eval_rectify.py`, `predict_photos.py`, `photo_report.py` |

**Stage 3 (final model)**:

```bash
python scripts/stage3_prepare.py check split        # validation, leakage checks, locked testB-100
python scripts/stage3_stepA.py infer && python scripts/stage3_stepA.py analyze   # frozen-model fresh-holdout test
python scripts/stage3_splits.py                     # internal val, nested subsets 286 ⊂ 424 ⊂ 561, encoder folds
python scripts/stage3_prep.py                       # encoder page cache (~15 GB)
bash   scripts/stage3_pipeline.sh                   # encoders (5-fold OOF) → features → Phase 2 → Phase 3 (3 seeds × 5 k)
python scripts/stage3_report.py                     # tables, learning curve, overfitting / LR checks
```

Compute: one micro-encoder fold at N = 561 takes about 115 min on an RTX 4080 SUPER (stage A 60 + stage B 30 epochs). Phase 2 runs on CPU. Each Phase 3 run is 12 epochs. Unit tests are `scripts/test_*.py`; run them as scripts, they exit 1 on failure.

## Model zoo

Checkpoints are **not released yet**. The final model is 15 × `physics_origin_net.pt` (≈ 305 MB each; each file bundles detector, encoder, IRLS scalars, Set Transformers and scalers):

```
runs/stage3/phase3_E561/s{0,1,2}/N561/k{0..4}/physics_origin_net.pt
```

A one-seed 5-model ensemble (s0) is statistically equivalent (2.61 / 2.90 mm without TTA on test-100 / testB-100). The release location is TBD.

## Data

Every training and test scene comes from **one synthetic generator** (`splash_sim_version 0.1.0`, ruleset `literature_v1`, `mode: spray`). Each scene is a full A4 page with a single spray source. Drops follow gravity plus quadratic drag (Schiller–Naumann C_d) from the source. Impact physics produces the stain's ellipse, tail, spines and satellites, and rendering adds paper texture, lighting, noise, blur and JPEG artefacts. The dataset is **not** distributed with this repository.

| Batch | Scenes | Seed | Role |
|---|---|---|---|
| `expanded_public_trial_2500` ("old") | 96 | 20261112 | 5-fold CV (Steps 1–3B) and training |
| `expanded_public_trial_10k_add` ("new") | 290 | 20261125 | **test-100** (locked) + 190 training |
| `expanded_public_trial_10k_dec` ("dec") | 375 | 20261202 | **testB-100** (locked) + 275 training |

Training pool: 96 + 190 + 275 = **561** scenes, with about 25–30 usable drops per scene (mean 25.4 detections per testB page). We checked for leakage: across batches there are 0 identical images, 0 source pairs within 1 mm, 0 shared drop centres and 0 shared seeds (`results/stage3/data_checks.json`).

**Layout of one batch** (expected under `data/drive_raw/<batch>/`):

```
scenes/scene_00001.png            RGB page, 2100 (W) × 2970 (H) px, 10 px/mm, A4 portrait
masks/scene_00001.png             uint16 instance id (body + tail + spines)
satellite_masks/scene_00001.png   uint16, value = parent instance id
labels/scene_00001.json           scene label (below)
index.csv                         one row per drop (all label fields flattened)
candidate_index.csv               drops with truncated == False and visible (training targets)
config_snapshot.yaml, meta.json   generator configuration
```

**Label JSON** (`labels/scene_{i+1:05d}.json` ↔ `scene_index = i`):

```jsonc
{
  "scene_index": 0, "mode": "spray", "seed_seq": [20261202, 0],
  "source_mm": [31.76, -55.71, 115.29],          // (X0, Y0, Z0): the regression target
  "drops": [{
      "center_mm": [38.97, 86.94],                // impact centre on the page
      "direction_deg": 87.11,                     // flight direction, atan2(vy, vx) in the mm frame
      "impact_angle_deg": 43.72,                  // α; width/length = sin α
      "width_mm": 11.12, "length_mm": 16.10, "tail_length_mm": 3.22,
      "spine_count": 5, "satellite_count": 0,
      "impact_velocity_m_s": [...], "launch_velocity_m_s": [...], "diameter_mm": 3.0,
      "bbox_px": [x0, y0, x1, y1],                // visible-mask bbox, pixel coords (y down)
      "truncated": false, "instance_id": 1, ...
  }, ...]
}
```

**Coordinate convention** ([`splits/coord_convention.json`](splits/coord_convention.json)):
- The origin is the **bottom-left page corner**. x points right, y points **up** and z points up out of the page, in mm.
- Page size is 210 × 297 mm.
- Pixel mapping: `x_px = 10·x_mm`, `y_px = 2970 − 10·y_mm` (y is flipped).
- Sources are mostly off the page, so X0 and Y0 may be negative or exceed 210 / 297. Z0 is in [100, 300] mm.
- The spray cone has a 30° half-angle and launch speed is 0.5–5 m/s.

To obtain the data, generate it with the same generator or contact the authors. The optional download helpers (`scripts/dl_10k_curl.sh`, `scripts/stage3_download.sh`) read their source IDs from `config/data_sources.env`; see `config/data_sources.example.env`.

## Limitations

- **Synthetic data only; real-photo accuracy is NOT validated.** Every number above comes from renders of one generator. New-seed batches show that the model generalises to unseen scenes. They do not test domain shift. No real photograph of real stains with a known source has been evaluated. The simulated-photo test covers rectification, lighting and JPEG only. It does not cover real ink or blood colour and texture, paper fibre, curl, lens distortion, or whether real droplet physics matches the simulator. **Do not use the outputs for forensic or other consequential conclusions** before validating on real spatter experiments with ground-truth sources.
- **Edge rule.** In the generator, a drop is labelled `truncated` exactly when its centre is ≤ 191.5 px from the page edge, and the detector's 190–200 px margin exploits this rule. The photo pipeline's default `--edge-mode real` replaces it with a footprint rule, which on synthetic pages costs no significant accuracy (2.74 vs 2.80 mm, n.s.). Proper edge handling would require regenerating labels and retraining.
- **Z dominates the error.** Z0 has a residual positive bias in almost every configuration. Error grows with Z0 and with few drops: scenes with < 15 drops reach 5–7 mm.
- **Orientation.** A photo rotated 180° cannot be detected automatically, because the page carries no orientation cue. Mark the top edge of the page when photographing.
- **Test-set reuse.** test-100 was reused across stages. A fresh holdout (Stage 3 Step A) showed this was about 0.25 mm (≈ 8 %) optimistic, though not significantly. Read Stage 3 test numbers as ±0.3 mm.
- **Phase 3 per-drop heads drift** (α MAE about 2× worse). After end-to-end fine-tuning they are no longer reliable physical measurements.

## Project layout

```
droplet/
├── README.md, README_zh-TW.md, requirements.txt
├── assets/                    figures used in this README (pipeline.svg, teaser, results plots)
├── config/                    data_sources.example.env (placeholders for the download helpers)
├── docs/predict_photos.md     photo-prediction user guide (Traditional Chinese)
├── splits/                    locked test splits, CV folds, internal val, nested subsets, coordinate convention
├── results/                   benchmark reports (*.md) + small per-scene / summary tables (csv, json)
└── scripts/
    ├── models/                center_detector, micro_encoder, diff_irls, physics_origin_net
    ├── train_*.py, eval_*.py  Steps 2–3B (naive E2E, micro encoder, detector, Phase 2/3)
    ├── stage1_* … stage3_*    stage pipelines (external test, retrains, learning curve)
    ├── photo_*.py, predict_photos.py, webapp.py, run_webapp.sh   photo → source inference
    ├── scene_augment.py       geometry-exact scene augmentations
    ├── test_*.py              unit / integration tests
    └── legacy/ + make_masks.py, train_lora.py, seg_metrics.py, ...   earlier stain-segmentation prototype (not used by the final model)
```

These are not tracked in git: `data/` (datasets), `runs/` (checkpoints), `cache/` (feature and page caches), `logs/`, `qc/` (full QC figure dumps) and `.venv/`.

## Citation

```bibtex
@misc{droplet3d,
  title        = {Droplet3D: Physics-Structured 3D Source Estimation of Spray Droplets from a Single Top-Down Image},
  author       = {<AUTHOR>},
  year         = {2026},
  howpublished = {\url{https://github.com/<GITHUB_USER>/droplet}},
  note         = {Code and benchmark reports}
}
```

## Acknowledgements

This project builds on [PyTorch](https://pytorch.org/), [timm](https://github.com/huggingface/pytorch-image-models) (ConvNeXt), [Hugging Face Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft) (DINOv3 / LoRA ablations), [OpenCV](https://opencv.org/) and [Gradio](https://gradio.app/). The architecture draws on ConvNeXt (Liu et al., 2022), CenterNet (Zhou et al., 2019), FPN (Lin et al., 2017), Set Transformer (Lee et al., 2019) and DINOv3 (Siméoni et al., 2025). The README layout follows facebookresearch/vggt, facebookresearch/dinov2 and ultralytics.

## License

License: TBD.
