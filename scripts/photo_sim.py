#!/usr/bin/env python
"""Synthetic "phone photos" of the testB-100 pages, to test scripts/photo_rectify.py + predict_photos.py.

Each page (2100 x 2970 render) is projected with a pinhole camera onto a random background: camera tilt up to 15 deg
(random azimuth), in-plane rotation up to +-10 deg, page sampled at 10-14 px/mm, random position; then a brightness
gradient + soft shadow, white-balance tint, Gaussian blur (sigma 0.4-1.0), noise (sigma 2) and JPEG q 85.
GT page corners (TL, TR, BR, BL of the page, pixel-centre convention of the photo) -> gt_corners.json.

Sets (cache/photo_sim/):
  photos/       100 upright photos  scene_XXXXX.jpg + scene_XXXXX.json ({"source_mm": [...]}, copied label)
  orient/       10 scenes x {rot90cw, rot90ccw, rot180} (pixels rotated) + 3 EXIF-orientation photos
                (pixels stored rotated, EXIF Orientation=6/8/3 so that a viewer shows them upright)

    python scripts/photo_sim.py
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEC = ROOT / "data/drive_raw/expanded_public_trial_10k_dec_20261202"
OUT = ROOT / "cache/photo_sim"
PW, PH = 2100, 2970


def background(rng, h, w):
    kind = rng.choice(["wood", "gray", "dark", "fabric", "light"], p=[0.3, 0.25, 0.2, 0.15, 0.1])
    lo = lambda s: cv2.resize(rng.normal(0, 1, (max(2, h // s), max(2, w // s))).astype(np.float32), (w, h),  # noqa: E731
                              interpolation=cv2.INTER_CUBIC)
    if kind == "wood":
        base = np.array([rng.uniform(90, 160), rng.uniform(60, 110), rng.uniform(30, 70)], np.float32)
        yy = np.arange(h, dtype=np.float32)[:, None]
        stripes = np.sin(yy / rng.uniform(15, 40) + 3 * lo(64)) * 18 + lo(16) * 6
        img = base[None, None, :] + stripes[..., None]
    elif kind == "gray":
        g = rng.uniform(90, 170)
        img = np.full((h, w, 3), g, np.float32) + (lo(32) * 8)[..., None] + rng.uniform(-10, 10, 3)
    elif kind == "dark":
        g = rng.uniform(25, 80)
        img = np.full((h, w, 3), g, np.float32) + (lo(64) * 6)[..., None] + rng.uniform(-8, 8, 3)
    elif kind == "fabric":
        c = rng.uniform(40, 170, 3).astype(np.float32)
        img = c[None, None, :] + (lo(4) * 12 + lo(32) * 10)[..., None]
    else:                                   # light beige / gray table: low contrast to the paper
        c = np.array([rng.uniform(175, 200), rng.uniform(165, 190), rng.uniform(140, 170)], np.float32)
        img = c[None, None, :] + (lo(32) * 6)[..., None]
    img += rng.normal(0, 3, img.shape).astype(np.float32)
    return np.clip(img, 0, 255), str(kind)


def camera_corners(rng, canvas_long):
    """-> page corner positions (4,2) photo continuous coords (before translation), ppm, params."""
    ppm = rng.uniform(10.0, 14.0)
    tilt = math.radians(rng.uniform(0, 15))
    az = rng.uniform(0, 2 * math.pi)
    roll = math.radians(rng.uniform(-10, 10))
    f = canvas_long * rng.uniform(0.75, 1.1)
    D = f / ppm                                          # mm (px/mm at the page centre = f / D)
    ax = np.array([math.cos(az), math.sin(az), 0.0])
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Rt = np.eye(3) + math.sin(tilt) * K + (1 - math.cos(tilt)) * K @ K
    Rz = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
    R = Rt @ Rz
    pc = np.array([[-105, -148.5, 0], [105, -148.5, 0], [105, 148.5, 0], [-105, 148.5, 0]], float)  # TL TR BR BL (y down)
    P = pc @ R.T + np.array([0, 0, D])
    uv = f * P[:, :2] / P[:, 2:3]
    return uv, ppm, dict(ppm=ppm, tilt_deg=math.degrees(tilt), az_deg=math.degrees(az), roll_deg=math.degrees(roll),
                         f=f)


def make_photo(page_rgb, rng):
    long_ = int(rng.uniform(1.18, 1.45) * 2970 * 1.2)    # canvas long side (px)
    for _ in range(50):
        uv, ppm, par = camera_corners(rng, long_)
        span = uv.max(0) - uv.min(0)
        W = int(max(span[0] * rng.uniform(1.12, 1.4), long_ * 0.75))
        H = int(max(span[1] * rng.uniform(1.10, 1.3), W * 4 / 3))
        free = np.array([W, H]) - span
        if (free > 0.04 * np.array([W, H])).all():
            break
    off = -uv.min(0) + rng.uniform(0.02, 0.98, 2) * (free - 0.0)
    off = np.clip(off, -uv.min(0) + 0.015 * np.array([W, H]), np.array([W, H]) - uv.max(0) - 0.015 * np.array([W, H]))
    corners = uv + off                                    # continuous coords of the page corners
    src = np.array([[0, 0], [PW, 0], [PW, PH], [0, PH]], np.float32) - 0.5
    Hm = cv2.getPerspectiveTransform(src, (corners - 0.5).astype(np.float32))
    bg, kind = background(rng, H, W)
    pg = cv2.warpPerspective(page_rgb.astype(np.float32), Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpPerspective(np.ones((PH, PW), np.float32), Hm, (W, H), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    img = pg * m[..., None] + bg * (1 - m[..., None])
    # lighting: linear gradient + soft shadow + tint
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    th = rng.uniform(0, 2 * math.pi)
    t = (xx * math.cos(th) + yy * math.sin(th))
    t = (t - t.min()) / max(t.max() - t.min(), 1)
    gmin = rng.uniform(0.72, 0.95)
    light = gmin + (1 - gmin) * t
    if rng.random() < 0.7:
        sh = np.zeros((H // 8, W // 8), np.float32)
        c = (int(rng.uniform(0, W // 8)), int(rng.uniform(0, H // 8)))
        ax_ = (int(rng.uniform(0.15, 0.5) * W // 8), int(rng.uniform(0.15, 0.5) * H // 8))
        cv2.ellipse(sh, c, ax_, rng.uniform(0, 180), 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), rng.uniform(4, 15))
        sh = cv2.resize(sh, (W, H), interpolation=cv2.INTER_LINEAR)
        light *= 1 - rng.uniform(0.12, 0.3) * sh
    tint = rng.uniform(0.95, 1.05, 3).astype(np.float32)
    img = img * light[..., None] * tint[None, None, :] * rng.uniform(0.92, 1.05)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.0))
    img += rng.normal(0, 2.0, img.shape).astype(np.float32)
    img = np.clip(img + 0.5, 0, 255).astype(np.uint8)
    par.update(kind=kind, W=W, H=H, shadow_gmin=float(gmin))
    return img, corners - 0.5, par                         # corners in pixel-centre convention


def rot_pts(c, k, W, H):
    """np.rot90(img, k) point mapping (pixel-centre coords) for k in {1 (ccw), -1 (cw), 2}."""
    c = np.asarray(c, float)
    if k == 1:
        return np.stack([c[:, 1], W - 1 - c[:, 0]], 1)
    if k == -1:
        return np.stack([H - 1 - c[:, 1], c[:, 0]], 1)
    if k == 2:
        return np.stack([W - 1 - c[:, 0], H - 1 - c[:, 1]], 1)
    return c


def save_jpg(path, rgb, exif_orient=None):
    im = Image.fromarray(rgb)
    if exif_orient:
        ex = Image.Exif()
        ex[0x0112] = exif_orient
        im.save(path, quality=85, exif=ex.tobytes())
    else:
        im.save(path, quality=85)


def main():
    test = json.loads((ROOT / "data/meta/dec375_split.json").read_text())["testB"]
    (OUT / "photos").mkdir(parents=True, exist_ok=True)
    (OUT / "orient").mkdir(parents=True, exist_ok=True)
    gt = {}
    orient_ids = test[:10]
    for n, si in enumerate(test):
        stem = f"scene_{si + 1:05d}"
        rng = np.random.default_rng([20261209, si])
        page = cv2.cvtColor(cv2.imread(str(DEC / "scenes" / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        img, corners, par = make_photo(page, rng)
        lab = json.loads((DEC / "labels" / f"{stem}.json").read_text())
        src = {"source_mm": lab["source_mm"]}
        save_jpg(OUT / "photos" / f"{stem}.jpg", img)
        (OUT / "photos" / f"{stem}.json").write_text(json.dumps(src))
        gt[f"photos/{stem}.jpg"] = dict(corners=corners.tolist(), page_top_rotate=0, **par)
        if si in orient_ids:
            H, W = img.shape[:2]
            # pixels rotated: page top ends up on the right (cw), left (ccw), bottom (180); R = rotate needed
            for tag, k, R in (("rot90cw", -1, 270), ("rot90ccw", 1, 90), ("rot180", 2, 180)):
                r = np.ascontiguousarray(np.rot90(img, k))
                save_jpg(OUT / "orient" / f"{stem}_{tag}.jpg", r)
                (OUT / "orient" / f"{stem}_{tag}.json").write_text(json.dumps(src))
                gt[f"orient/{stem}_{tag}.jpg"] = dict(corners=rot_pts(corners, k, W, H).tolist(), page_top_rotate=R)
            if si in orient_ids[:3]:
                # EXIF: stored pixels rotated, tag makes the viewer show the upright photo
                ex_tag, k = [(6, 1), (8, -1), (3, 2)][orient_ids.index(si)]
                save_jpg(OUT / "orient" / f"{stem}_exif{ex_tag}.jpg", np.ascontiguousarray(np.rot90(img, k)), ex_tag)
                (OUT / "orient" / f"{stem}_exif{ex_tag}.json").write_text(json.dumps(src))
                gt[f"orient/{stem}_exif{ex_tag}.jpg"] = dict(corners=corners.tolist(), page_top_rotate=0)
        print(f"{n + 1}/100 {stem} {par['W']}x{par['H']} ppm {par['ppm']:.1f} tilt {par['tilt_deg']:.1f} "
              f"roll {par['roll_deg']:.1f} bg {par['kind']}", flush=True)
    (OUT / "gt_corners.json").write_text(json.dumps(gt, indent=1))


if __name__ == "__main__":
    main()
