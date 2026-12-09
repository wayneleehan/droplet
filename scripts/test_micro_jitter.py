"""Unit tests for Step 3B jitter / centre-refinement geometry (scripts/train_micro_jitter_refine.py)
and the importable model (scripts/models/micro_encoder.py).

(a) synthetic page with an asymmetric dark blob whose true centre g is sub-pixel; for random
    jitter j (N(0, 8) clipped 20 px, plus fixed extreme values), rotation phi and h-flip,
    page_crop() returns (crop, delta_mm).  The blob's centroid measured in the crop must equal
    crop centre + delta (converted mm y-up -> image) within 0.5 px; delta must equal R(phi)(-j)
    in the mm frame when there is no flip; a y-sign / rotation-sign error is detectably wrong.
    Also: flat off-page fill near the page border.
(b) rot90 TTA path: torch.rot90(k) of the crop moves the blob to R(90k) delta (mm frame), i.e.
    predict_tta's un-rotation by -90k is right.
(c) roi_crops (torchvision roi_align, downstream inference path) == page_crop at phi = 0 on a
    real scene incl. off-page flat fill (mean |diff| < 1 grey level).
(d) model: Step 3A fold-0 checkpoint loads into the new module; raw head outputs equal the
    Step 3A class on the same crops (normalisation now inside the model); output dict shapes.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from train_micro_jitter_refine import CROP, page_crop  # noqa: E402

TOL_PX = 0.5


def blob_page(H=1000, W=900, P=448, g=(500.37, 480.81)):
    ss = 4
    page = np.full((H + 2 * P, W + 2 * P, 3), 240, np.float32)
    lo_v, lo_u = int(g[1]) - 60, int(g[0]) - 60
    n = 120
    xs = (np.arange(lo_u * ss, (lo_u + n) * ss) + 0.5) / ss - 0.5
    ys = (np.arange(lo_v * ss, (lo_v + n) * ss) + 0.5) / ss - 0.5
    X, Y = np.meshgrid(xs, ys)
    ink = ((X - g[0]) / 35) ** 2 + ((Y - g[1]) / 22) ** 2 <= 1      # symmetric about g -> centroid == g
    cov = ink.reshape(n, ss, n, ss).mean((1, 3))
    page[P + lo_v:P + lo_v + n, P + lo_u:P + lo_u + n] -= cov[..., None] * np.array([40, 200, 180], np.float32)
    return np.clip(np.rint(page), 0, 255).astype(np.uint8), np.array(g), H, W, P


def centroid(crop):
    w = np.clip(240.0 - crop.astype(np.float64).mean(2), 0, None)
    w[w < 3] = 0
    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    return (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()


def delta_from_crop(crop):
    c = (crop.shape[0] - 1) / 2
    cx, cy = centroid(crop)
    return np.array([(cx - c) / 10, -(cy - c) / 10])


def rot(v, deg):
    a = math.radians(deg)
    return np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])


def test_synthetic(rng):
    page, g, H, W, P = blob_page()
    worst, worst_an, n = 0.0, 0.0, 0
    js = [np.array([0.0, 0.0]), np.array([20.0, -20.0]), np.array([-17.3, 6.1])]
    js += [np.clip(rng.normal(0, 8, 2), -20, 20) for _ in range(60)]
    for j in js:
        for _ in range(3):
            phi = float(rng.uniform(0, 360))
            fl = bool(rng.random() < 0.5)
            crop, d = page_crop(page, g, j, CROP, phi, fl, None, P, 704, H, W)
            e = np.linalg.norm(delta_from_crop(crop) - d) * 10
            worst = max(worst, e)
            n += 1
            if not fl:
                j_mm = np.array([j[0] / 10, -j[1] / 10])
                worst_an = max(worst_an, np.linalg.norm(rot(-j_mm, phi) - d) * 10)
                if np.linalg.norm(j) > 5 and 10 < phi % 180 < 170:   # wrong conventions must fail
                    assert np.linalg.norm(rot(-np.array([j[0], j[1]]) / 10, phi) - d) * 10 > 1.0
                    assert np.linalg.norm(rot(-j_mm, -phi) - d) * 10 > 1.0
    # flat off-page fill: crop centred 40 px from the left page edge
    gl = np.array([40.0, 500.0])
    crop, _ = page_crop(page, gl, np.zeros(2), CROP, 0.0, False, np.array([10, 20, 30]), P, 704, H, W)
    left = crop[:, :CROP // 2 - 45]
    flat_ok = bool((np.abs(left.astype(int) - [10, 20, 30]).max() == 0))
    ok = worst < TOL_PX and worst_an < 0.05 and flat_ok
    print(f"(a) synthetic: {n} (jitter, phi, flip) draws: |blob centroid - (crop centre + target delta)| worst "
          f"{worst:.3f} px (tol {TOL_PX}); |delta - R(phi)(-j)| worst {worst_an:.4f} px; wrong-sign variants "
          f"rejected; flat fill {'ok' if flat_ok else 'BAD'} -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_rot90(rng):
    page, g, H, W, P = blob_page()
    worst = 0.0
    for _ in range(10):
        j = np.clip(rng.normal(0, 8, 2), -20, 20)
        crop, d = page_crop(page, g, j, CROP, 0.0, False, None, P, 704, H, W)
        x = torch.from_numpy(crop).permute(2, 0, 1)
        for k in (1, 2, 3):
            ck = torch.rot90(x, k, dims=(1, 2)).permute(1, 2, 0).numpy()
            dk = delta_from_crop(ck)               # what the model should predict on the rotated view
            worst = max(worst, np.linalg.norm(rot(dk, -90 * k) - d) * 10)   # predict_tta un-rotation
    ok = worst < TOL_PX
    print(f"(b) rot90 TTA un-rotation of delta: worst {worst:.3f} px -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_roi(rng):
    from scene_augment import load_scene
    from models.micro_encoder import roi_crops
    s = load_scene(0)
    img = s["image"]
    H, W = img.shape[:2]
    P = 448
    flat = np.array([231, 228, 221])
    page = np.empty((H + 2 * P, W + 2 * P, 3), np.uint8)
    page[:] = flat
    page[P:P + H, P:P + W] = img
    cen = np.array([[1000.3, 1500.7], [12.2, 30.9], [2090.6, 2960.1], [700.0, 5.5], [1500.49, 2000.51]])
    t = torch.from_numpy(img).permute(2, 0, 1).float() / 255
    rc = (roi_crops(t, torch.tensor(cen + 0.5, dtype=torch.float32), CROP, torch.tensor(flat) / 255) * 255).numpy()
    worst = 0.0
    for i, c in enumerate(cen):
        pc, _ = page_crop(page, c, np.zeros(2), CROP, 0.0, False, flat, P, 704, H, W)
        worst = max(worst, np.abs(rc[i].transpose(1, 2, 0) - pc.astype(np.float64)).mean())
    ok = worst < 1.0
    print(f"(c) roi_align crops vs training page_crop (phi 0, flat fill, incl. page corners): worst mean |diff| "
          f"{worst:.3f} grey levels -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_model():
    from models.micro_encoder import MicroPhysicsEncoder
    from train_micro_encoder import MicroPhysicsEncoder as Old, to_input
    ck = REPO / "runs/step3a/convnext_small/fold0/final.pt"
    new = MicroPhysicsEncoder.from_checkpoint(ck).cuda().eval()
    sd = torch.load(ck, map_location="cpu", weights_only=False)
    old = Old("convnext_small", drop_path=0.1)
    old.load_state_dict(sd["model"])
    old = old.cuda().eval()
    x = torch.rand(3, 3, CROP, CROP, device="cuda") * 0.3 + 0.6
    with torch.no_grad():
        _, ro = old(to_input((x * 255).round().to(torch.uint8)))
        o = new((x * 255).round() / 255, return_raw=True)
    diff = (ro - o["raw"]).abs().max().item()
    mu, sdv = torch.tensor(sd["mu"]), torch.tensor(sd["sd"])
    lw = (ro[:, 4].cpu() * sdv[1] + mu[1])
    d2 = (lw - o["log_W"].cpu()).abs().max().item()
    shapes = {k: tuple(v.shape) for k, v in o.items()}
    ok = diff < 1e-3 and d2 < 1e-3 and shapes["center_delta_mm"] == (3, 2) and shapes["valid_logit"] == (3,)
    print(f"(d) model: Step 3A ckpt -> new module raw max|diff| {diff:.2e}, log_W destandardisation |diff| {d2:.2e}; "
          f"shapes {shapes} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    rng = np.random.default_rng(0)
    ok = test_synthetic(rng)
    ok = test_rot90(rng) and ok
    ok = test_roi(rng) and ok
    if "--no-model" not in sys.argv:
        ok = test_model() and ok
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
