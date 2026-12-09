"""Unit test of the Step 3A rotation / flip augmentation (scripts/train_micro_encoder.py).

(a) synthetic: oriented ellipse + forward tail with known mm-frame direction theta, rendered with
    4x4 supersampling into a 640 window at a sub-pixel centre; after make_crop(phi, hflip) the
    orientation re-estimated by image moments (axis) + darkness-centroid side (tail) must match
    rotate_theta(theta, phi, hflip) within 0.5 deg (full circle).  Also checks the TTA rot90 path.
(b) real crops (alpha < 60 deg): the drop's own main mask is transformed with the same affine; its
    principal axis + centroid side vs the transformed label must keep the same error as before the
    transform (|delta axial error| < 0.5 deg) and the moment axis must be equivariant
    (axis_after == axis_before + phi, flipped).  Absolute mask-axis vs label error is reported (it is
    not 0: occlusion, spines, satellites).  QC grid with GT arrows -> qc/step3a/augment/.
Exit code != 0 on failure.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from train_micro_encoder import (CACHE, axial_err, full_err, load_cache, make_crop,  # noqa: E402
                                 rotate_theta, wrap_deg)

QC = REPO / "qc/step3a/augment"


def moments_dir(wgt, cx, cy):
    """principal axis of weight image (image coords) -> mm-frame angle; sign from centroid offset
    relative to (cx, cy) along the axis.  Returns (axis_deg_mm in (-90,90], full_deg_mm)."""
    h, w = wgt.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    m = wgt.sum()
    mx, my = (wgt * xx).sum() / m, (wgt * yy).sum() / m
    dx, dy = xx - mx, yy - my
    mu20, mu02, mu11 = (wgt * dx * dx).sum() / m, (wgt * dy * dy).sum() / m, (wgt * dx * dy).sum() / m
    ang_img = 0.5 * math.atan2(2 * mu11, mu20 - mu02)       # image coords (y down)
    ex, ey = math.cos(ang_img), -math.sin(ang_img)           # axis unit vector in mm frame (flip y)
    ox, oy = mx - cx, -(my - cy)                             # centroid offset in mm frame
    if ex * ox + ey * oy < 0:
        ex, ey = -ex, -ey
    full = math.degrees(math.atan2(ey, ex))
    return float(wrap_deg(math.degrees(-ang_img))), full


def synth_window(theta, WIN=640, a=70.0, b=35.0, sub=(0.37, -0.21)):
    """dark ellipse (semi-axes a along flight, b across) + tail ellipse ahead, paper background."""
    ss = 4
    cu, cv = WIN / 2 + sub[0], WIN / 2 + sub[1]
    lo, hi = int(cv - 160), int(cv + 160)
    xs = (np.arange(lo * ss, hi * ss) + 0.5) / ss - 0.5
    X, Y = np.meshgrid(xs, xs)
    dxm, dym = X - cu, -(Y - cv)                               # mm-frame offsets (px units)
    t = math.radians(theta)
    along = dxm * math.cos(t) + dym * math.sin(t)
    across = -dxm * math.sin(t) + dym * math.cos(t)
    ink = ((along / a) ** 2 + (across / b) ** 2 <= 1) | (((along - a - 18) / 28) ** 2 + (across / 9) ** 2 <= 1)
    cov = ink.reshape(hi - lo, ss, hi - lo, ss).mean((1, 3))
    win = np.full((WIN, WIN, 3), 245, np.float32)
    win[lo:hi, lo:hi] -= cov[..., None] * np.array([55, 215, 195], np.float32)
    return np.clip(np.rint(win), 0, 255).astype(np.uint8), cu, cv


def darkness(crop):
    return np.clip(245.0 - crop.astype(np.float64).mean(2), 0, None)


def test_synthetic(rng, C=448):
    worst = 0.0
    n = 0
    for theta in (-150.0, -37.0, 0.0, 12.5, 90.0, 133.0, 179.0):
        win, cu, cv = synth_window(theta)
        c = (C - 1) / 2
        base_full = moments_dir(darkness(make_crop(win, cu, cv, C)), c, c)[1]
        assert full_err(base_full, theta) < 0.5, (theta, base_full)
        for _ in range(12):
            phi = float(rng.uniform(0, 360))
            fl = bool(rng.random() < 0.5)
            crop = make_crop(win, cu, cv, C, phi, fl)
            est = moments_dir(darkness(crop), c, c)[1]
            e = float(full_err(est, rotate_theta(theta, phi, fl)))
            worst = max(worst, e)
            n += 1
            # wrong-sign conventions must be detectably wrong (guards against a vacuous test)
            if 10 < phi % 180 < 170:
                assert full_err(est, rotate_theta(theta, -phi, fl)) > 5
        # TTA path: torch.rot90 k=1 on (C,H,W) == CCW 90 -> theta + 90
        x = torch.from_numpy(make_crop(win, cu, cv, C)).permute(2, 0, 1)
        xr = torch.rot90(x, 1, dims=(1, 2)).permute(1, 2, 0).numpy()
        est = moments_dir(darkness(xr), c, c)[1]
        assert full_err(est, theta + 90) < 0.5, ("rot90", theta, est)
        diff = np.abs(xr.astype(int) - make_crop(win, cu, cv, C, 90.0).astype(int)).mean()
        assert diff < 1.0, ("rot90 vs warp 90", diff)
    print(f"(a) synthetic: {n} random (phi, flip) draws, worst full-circle error {worst:.3f} deg (tol 0.5) "
          f"-> {'PASS' if worst < 0.5 else 'FAIL'}; rot90 TTA path PASS")
    return worst < 0.5


def test_real(rng, C=448, n_drops=400, n_aug=3):
    rep, meta, wins = load_cache()
    codes = np.load(CACHE / f"codes_{rep['win']}.npy", mmap_mode="r")
    c = (C - 1) / 2
    el = np.nonzero(meta.impact_angle_deg.values < 60)[0]
    pick = rng.choice(el, size=min(n_drops, len(el)), replace=False)
    d_err, eqv, abs0, fullok = [], [], [], []
    qc = []
    for r in pick:
        cu, cv, th = meta.cu[r], meta.cv[r], meta.direction_deg[r]
        own = (np.asarray(codes[r]) == 1).astype(np.float32)
        ax0, f0 = moments_dir(make_crop(own, cu, cv, C), c, c)
        e0 = float(axial_err(ax0, th))
        abs0.append(e0)
        fullok.append(full_err(f0, th) < 90)
        for j in range(n_aug):
            phi = float(rng.uniform(0, 360))
            fl = bool(rng.random() < 0.5)
            m1 = make_crop(own, cu, cv, C, phi, fl)
            ax1, f1 = moments_dir(m1, c, c)
            th1 = rotate_theta(th, phi, fl)
            d_err.append(abs(float(axial_err(ax1, th1)) - e0))
            eqv.append(float(axial_err(ax1, rotate_theta(ax0, phi, fl))))
            if len(qc) < 24 and j == 0:
                qc.append((r, phi, fl, th1, ax1))
    d_err, eqv, abs0 = map(np.asarray, (d_err, eqv, abs0))
    ok = d_err.max() < 0.5 and eqv.max() < 0.5
    print(f"(b) real alpha<60: {len(pick)} drops x {n_aug} draws: |delta axial err vs label| max {d_err.max():.3f} "
          f"p99 {np.percentile(d_err, 99):.3f} deg; axis equivariance err max {eqv.max():.3f} deg (tol 0.5) -> "
          f"{'PASS' if ok else 'FAIL'}")
    print(f"    (info) unrotated mask-axis vs GT axial error: median {np.median(abs0):.2f}, p90 "
          f"{np.percentile(abs0, 90):.2f} deg; centroid-side agrees with GT direction for {np.mean(fullok)*100:.1f}%")
    # QC grid
    QC.mkdir(parents=True, exist_ok=True)
    tiles = []
    for r, phi, fl, th1, ax1 in qc:
        crop = make_crop(np.asarray(wins[r]), meta.cu[r], meta.cv[r], C, phi, fl).copy()
        crop = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        L = 150
        t = math.radians(th1)
        p0 = (int(round(c)), int(round(c)))
        cv2.arrowedLine(crop, p0, (int(round(c + L * math.cos(t))), int(round(c - L * math.sin(t)))),
                        (0, 200, 0), 3, tipLength=0.2)
        ta = math.radians(ax1)
        for s in (-1, 1):
            cv2.line(crop, p0, (int(round(c + s * 120 * math.cos(ta))), int(round(c - s * 120 * math.sin(ta)))),
                     (255, 0, 0), 1)
        cv2.putText(crop, f"s{meta.scene_index[r]} d{meta.drop_id[r]} phi{phi:.0f}{' F' if fl else ''} th'{th1:.0f}",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        tiles.append(cv2.resize(crop, (300, 300), interpolation=cv2.INTER_AREA))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    cv2.imwrite(str(QC / "rotated_crops_gt_arrows.png"), np.vstack(rows))
    print(f"    QC grid (green = rotated GT direction, blue = mask principal axis): {QC / 'rotated_crops_gt_arrows.png'}")
    return ok


def main():
    rng = np.random.default_rng(0)
    ok = test_synthetic(rng)
    ok = test_real(rng) and ok
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
