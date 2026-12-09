#!/usr/bin/env python
"""Rectify a phone photo of a white A4 sheet to the synthetic page frame (2100 x 2970 px portrait, 10 px/mm).

Page frame: x_px = 10 x_mm, y_px = 2970 - 10 y_mm (origin = bottom-left page corner, y up).  The top row of the
rectified PNG is the y = 297 mm edge.

Steps
-----
1. load (PIL, EXIF orientation applied -> the image as a phone/viewer displays it).
2. page detection on a ~1000 px copy: "whiteness" map (min RGB channel minus saturation term), several binary masks
   (Otsu, Otsu +-, Canny-closed), largest external contours -> convex hull -> maximum-area inscribed 4-gon.  Every
   candidate is scored (area fraction, solidity, aspect ratio vs 297/210, not touching the photo border).
3. sub-pixel refinement at full resolution: for each side, 1-D whiteness profiles along the side normal, the
   strongest inside->outside step (parabolic sub-pixel), robust (Huber) line fit, 2 iterations with a shrinking
   band; corners = intersections of adjacent side lines.
4. orientation rule (default): the photo's top is the page top (y = 297 mm edge).  The page top must be a short
   side: the short side whose outward normal points most "up" in the photo is used.  If the page lies landscape in
   the photo (both short sides left/right), the photo's LEFT side is taken as the page top (= rotating the photo
   90 deg clockwise) and a warning is emitted.  ``rotate`` R (0/90/180/270) first rotates the photo clockwise by R
   (e.g. 180 for an upside-down photo).  Manual corners (TL, TR, BR, BL of the PAGE, in the EXIF-corrected photo,
   pixel units) define the orientation literally; they are snapped to the page edges when the snap is small.
5. perspective warp to 2100 x 2970 (anti-alias blur when the photo is > 1.25x the target resolution),
   optional illumination flattening (grey closing 25 mm + blur; paper -> synthetic paper colour (244, 245, 239)), and an optional thin border
   band (default 8 px = 0.8 mm) painted with the paper colour so background slivers from small corner errors do
   not appear as stains.

    python scripts/photo_rectify.py real_photos/ --out cache/rectified [--rotate 180] [--corners corners.json]
    -> <out>/<stem>.png (rectified page), <out>/qc/<stem>_quad.jpg (detected quad), <out>/rectify_info.json

corners.json: {"IMG_0001.jpg": [[x,y],[x,y],[x,y],[x,y]], "IMG_0002.jpg": {"corners": [...], "rotate": 180},
               "IMG_0003.jpg": {"rotate": 90}}   (corners = TL, TR, BR, BL of the page; keys = file names)
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PAGE_W, PAGE_H = 2100, 2970
PX_PER_MM = 10.0
A4_ASPECT = 297.0 / 210.0
PAPER_RGB = (244.0, 245.0, 239.0)          # median paper colour of the synthetic renders
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
# warning thresholds
MIN_PX_PER_MM = 10.0
MIN_AREA_FRAC = 0.15
MAX_ASPECT_DEV = 0.12
MIN_SOLIDITY = 0.93
MAX_EDGE_RMS = 2.0
MAX_PERSPECTIVE = 1.30


# ----------------------------------------------------------------------------- io
def load_photo(path):
    """-> uint8 RGB (H, W, 3) with EXIF orientation applied."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return np.ascontiguousarray(np.asarray(im.convert("RGB")))


def list_images(inp):
    p = Path(inp)
    if p.is_file():
        return [p]
    return sorted(q for q in p.iterdir() if q.is_file() and q.suffix.lower() in IMG_EXT and not q.name.startswith("."))


def load_corners_json(path):
    if not path:
        return {}
    d = json.loads(Path(path).read_text())
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = dict(corners=v.get("corners"), rotate=v.get("rotate"))
        else:
            out[k] = dict(corners=v, rotate=None)
    return out


# ----------------------------------------------------------------------------- detection
def whiteness(rgb):
    """High on white paper, low on coloured / dark surfaces (float32)."""
    f = rgb.astype(np.float32)
    mn, mx = f.min(2), f.max(2)
    return mn - 0.5 * (mx - mn)


def _max_area_quad(pts):
    """pts (n,2) convex polygon (ordered) -> the 4 vertices of maximum enclosed area (ordered)."""
    n = len(pts)
    if n <= 4:
        return pts
    idx = np.array(list(itertools.combinations(range(n), 4)))
    q = pts[idx]                                           # (m,4,2)
    x, y = q[..., 0], q[..., 1]
    area = 0.5 * np.abs((x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1))
    return q[int(np.argmax(area))]


def _quad_from_contour(cnt):
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    eps = 0.002 * peri
    ap = cv2.approxPolyDP(hull, eps, True)[:, 0, :].astype(np.float64)
    while len(ap) > 28:
        eps *= 1.6
        ap = cv2.approxPolyDP(hull, eps, True)[:, 0, :].astype(np.float64)
    if len(ap) < 4:
        return None
    return _max_area_quad(ap)


def order_cw(q):
    """Order 4 points clockwise as seen in the image (y down), starting anywhere."""
    q = np.asarray(q, np.float64)
    c = q.mean(0)
    a = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    return q[np.argsort(a)]


def quad_stats(q, shape):
    """q (4,2) ordered cw -> dict(aspect, area_frac, perspective, sides, touches_border)."""
    H, W = shape[:2]
    s = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
    a, b = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
    x, y = q[:, 0], q[:, 1]
    area = 0.5 * abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())
    persp = max(max(s[0], s[2]) / max(min(s[0], s[2]), 1e-6), max(s[1], s[3]) / max(min(s[1], s[3]), 1e-6))
    m = 0.004 * max(H, W)
    touch = bool(((x < m) | (x > W - 1 - m) | (y < m) | (y > H - 1 - m)).any())
    return dict(aspect=max(a, b) / max(min(a, b), 1e-6), area_frac=area / (H * W), perspective=persp,
                sides=s.tolist(), touches_border=touch, area=area)


def _score(st, solidity):
    asp = abs(st["aspect"] / A4_ASPECT - 1)
    sc = math.sqrt(st["area_frac"]) * max(0.0, 1 - 2.5 * asp) * max(0.0, solidity) ** 4
    if st["touches_border"]:
        sc *= 0.3
    return sc


def detect_quad_coarse(rgb, long_side=1000, max_cands=5):
    """-> list of up to max_cands distinct (quad (4,2) full-res px ordered cw, info), best score first."""
    H, W = rgb.shape[:2]
    s = long_side / max(H, W)
    small = cv2.resize(rgb, (max(8, round(W * s)), max(8, round(H * s))), interpolation=cv2.INTER_AREA)
    w = cv2.GaussianBlur(whiteness(small), (5, 5), 0)
    w8 = np.clip(w, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(w8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks = {}
    for d in (0, -20, 20, 40):
        t = float(np.clip(otsu + d, 5, 250))
        masks[f"otsu{d:+d}"] = (w8 > t).astype(np.uint8) * 255
    hi = w8[w8 > otsu]                      # second-level Otsu (dark stains / background / paper = 3 classes)
    if hi.size > 1000:
        otsu2, _ = cv2.threshold(hi.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for d in (0, -15, 15):
            t = float(np.clip(otsu2 + d, 5, 250))
            masks[f"otsu2{d:+d}"] = (w8 > t).astype(np.uint8) * 255
    ed = cv2.Canny(w8, 20, 60)
    ed = cv2.dilate(ed, np.ones((3, 3), np.uint8))
    ff = 255 - ed
    masks["canny"] = ff
    best, cands = None, []
    k = np.ones((7, 7), np.uint8)
    for name, m in masks.items():
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL if name != "canny" else cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:3]
        for c in cnts:
            ca = cv2.contourArea(c)
            if ca < 0.03 * m.size or ca > 0.97 * m.size:
                continue
            q = _quad_from_contour(c)
            if q is None:
                continue
            q = order_cw(q)
            st = quad_stats(q, small.shape)
            if st["area"] <= 0:
                continue
            sol = ca / st["area"]
            sc = _score(st, min(sol, 1.0 / max(sol, 1e-6)))
            cands.append((sc, name, q, st, sol, c))
    if not cands:
        return []
    cands.sort(key=lambda t: -t[0])
    out, diag = [], math.hypot(*small.shape[:2])
    for sc, name, q, st, sol, cnt in cands:
        q2 = fit_sides(cnt[:, 0, :].astype(np.float64), q)
        q = order_cw(q2) if q2 is not None else q
        if any(np.abs(q - o[0]).max() < 0.01 * diag for o in out):
            continue                                       # duplicate of a better-scored candidate
        out.append((q, dict(method=name, score=float(sc), solidity=float(sol), n_cand=len(cands))))
        if len(out) >= max_cands:
            break
    return [(order_cw((q + 0.5) / s - 0.5), inf) for q, inf in out]


def fit_sides(pts, q, iters=3):
    """Robust 4-line fit of contour points to the sides of quad q (cw); recovers corners hidden by stains / notches."""
    q = np.asarray(q, np.float64).copy()
    pts = np.asarray(pts, np.float64)
    if len(pts) < 40:
        return None
    for it in range(iters):
        D, T, Ls = [], [], []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            L = np.linalg.norm(b - a)
            t = (b - a) / max(L, 1e-9)
            n = np.array([-t[1], t[0]])
            D.append(np.abs((pts - a) @ n))
            T.append((pts - a) @ t / max(L, 1e-9))
            Ls.append(L)
        D, T = np.stack(D, 1), np.stack(T, 1)
        D = np.where((T > 0.03) & (T < 0.97), D, np.inf)
        side = np.argmin(D, 1)
        dmin = D[np.arange(len(pts)), side]
        lines = []
        for i in range(4):
            tol = max(2.0, (0.03 if it == 0 else 0.012) * Ls[i])
            sel = pts[(side == i) & (dmin < tol)]
            if len(sel) < 10:
                return None
            lines.append(cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
        newq = []
        for i in range(4):
            p = _line_intersect(lines[(i - 1) % 4], lines[i])
            if p is None or np.linalg.norm(p - q[i]) > 0.25 * min(Ls):
                return None
            newq.append(p)
        q = np.array(newq)
    return q


def _line_intersect(l1, l2):
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]])
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    t = np.linalg.solve(A, np.array([x2 - x1, y2 - y1]))
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def refine_quad(wmap, q, iters=((None, 80), (6.0, 120)), min_contrast=12.0):
    """Sub-pixel side-line refinement. wmap float32 whiteness (full res); q (4,2) cw.
    -> (q_refined (4,2), rms px (mean over sides), n_ok_sides)."""
    q = np.asarray(q, np.float64).copy()
    rms_all = []
    for band, nsamp in iters:
        c0 = q.mean(0)
        lines, rms_all = [], []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            L = np.linalg.norm(b - a)
            t = (b - a) / max(L, 1e-9)
            n = np.array([t[1], -t[0]])
            if np.dot((a + b) / 2 - c0, n) < 0:
                n = -n                                   # outward
            bw = band if band is not None else max(10.0, 0.02 * L)
            ts = np.linspace(0.06, 0.94, nsamp)
            ss = np.arange(-bw, bw + 1e-9, 0.5)
            P = a[None, None, :] + (ts[:, None, None] * (b - a)[None, None, :]) + ss[None, :, None] * n[None, None, :]
            prof = cv2.remap(wmap, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
            prof = cv2.GaussianBlur(prof, (5, 1), 1.0) if prof.shape[1] >= 5 else prof
            g = -(prof[:, 2:] - prof[:, :-2]) / 2            # positive where inside (bright) -> outside (dark)
            pts = []
            for j in range(len(ts)):
                h = len(ss) // 4
                ins, out = np.median(prof[j, :h]), np.median(prof[j, -h:])
                if ins - out < min_contrast:
                    continue
                k = int(np.argmax(g[j]))
                if 0 < k < g.shape[1] - 1:
                    y0, y1, y2 = g[j, k - 1], g[j, k], g[j, k + 1]
                    den = y0 - 2 * y1 + y2
                    off = 0.5 * (y0 - y2) / den if abs(den) > 1e-9 else 0.0
                    off = float(np.clip(off, -1, 1))
                else:
                    off = 0.0
                s_ = ss[k + 1] + off * 0.5
                pts.append(P[j, 0] + (s_ - ss[0]) * n)
            if len(pts) < max(8, nsamp // 5):
                lines.append(None)
                continue
            pts = np.array(pts, np.float32)
            ln = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            d = np.abs((pts[:, 0] - ln[2]) * ln[1] - (pts[:, 1] - ln[3]) * ln[0])
            keep = d < max(1.5, 3 * np.median(d) + 0.5)
            if keep.sum() >= 8:
                ln = cv2.fitLine(pts[keep], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
                d = np.abs((pts[keep, 0] - ln[2]) * ln[1] - (pts[keep, 1] - ln[3]) * ln[0])
            rms_all.append(float(np.sqrt(np.mean(d ** 2))))
            lines.append(ln)
        newq = q.copy()
        for i in range(4):                               # corner i = side (i-1) x side i
            l1, l2 = lines[(i - 1) % 4], lines[i]
            if l1 is None or l2 is None:
                continue
            p = _line_intersect(l1, l2)
            if p is not None and np.linalg.norm(p - q[i]) < 0.15 * np.linalg.norm(q[i] - q[(i + 1) % 4]):
                newq[i] = p
        q = newq
        n_ok = sum(l is not None for l in lines)
    return q, (float(np.mean(rms_all)) if rms_all else float("nan")), n_ok


# ----------------------------------------------------------------------------- orientation
def _rot_dir(v, deg):
    """Rotate a direction by deg clockwise as seen in the image (y down)."""
    r = math.radians(deg)
    return np.array([v[0] * math.cos(r) - v[1] * math.sin(r), v[0] * math.sin(r) + v[1] * math.cos(r)])


def assign_orientation(q_cw, rotate=0):
    """q_cw (4,2) clockwise in the photo -> (TL, TR, BR, BL) of the page, warnings.
    Page top = the short side facing 'up' after rotating the photo clockwise by ``rotate``."""
    warns = []
    q = np.asarray(q_cw, np.float64)
    s = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
    short = [0, 2] if (s[0] + s[2]) < (s[1] + s[3]) else [1, 3]
    c = q.mean(0)
    up = _rot_dir(np.array([0.0, -1.0]), -rotate)       # photo direction that becomes 'up'
    left = _rot_dir(np.array([0.0, -1.0]), -(rotate + 90))

    def normal(i):
        m = (q[i] + q[(i + 1) % 4]) / 2 - c
        return m / max(np.linalg.norm(m), 1e-9)
    dots = [float(np.dot(normal(i), up)) for i in short]
    if max(dots) >= math.cos(math.radians(45)):
        top = short[int(np.argmax(dots))]
    else:
        dl = [float(np.dot(normal(i), left)) for i in short]
        top = short[int(np.argmax(dl))]
        warns.append("orientation: page lies landscape in the photo -> assumed the photo's LEFT side"
                     f"{' (after --rotate %d)' % rotate if rotate else ''} is the page top (y=297 mm); "
                     "check the QC image, override with --rotate")
    return np.stack([q[(top + j) % 4] for j in range(4)]), warns


# ----------------------------------------------------------------------------- warp + photometric
def page_homography(corners_tlbr):
    """Photo px (pixel-centre convention) -> rectified page px (pixel-centre convention)."""
    dst = np.array([[0, 0], [PAGE_W, 0], [PAGE_W, PAGE_H], [0, PAGE_H]], np.float64) - 0.5
    return cv2.getPerspectiveTransform(np.asarray(corners_tlbr, np.float32), dst.astype(np.float32))


def flatten_illumination(page, target=PAPER_RGB, f=8, k=31, sig=3.0):
    """Divide by a smooth paper-background estimate -> paper = target colour.  Background = grey-level closing of the
    1/8 page (ellipse 31 px = 25 mm: removes stains smaller than that, keeps shadows / gradients) + Gaussian blur."""
    H, W = page.shape[:2]
    small = cv2.resize(page, (W // f, H // f), interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), sig)
    bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_LINEAR)
    r = page.astype(np.float32) / np.maximum(bg, 8.0)
    # global correction so that the paper median equals the target exactly
    rs = r[::4, ::4].reshape(-1, 3)
    med = np.median(rs, 0)
    near = np.abs(rs - med).max(1) < 0.04
    med = np.median(rs[near], 0) if near.sum() > 100 else med
    out = r / med * np.asarray(target, np.float32)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def paper_rgb_estimate(page):
    rs = page[::8, ::8].reshape(-1, 3).astype(np.float32)
    med = np.median(rs, 0)
    near = np.abs(rs - med).max(1) < 15
    return np.median(rs[near], 0) if near.sum() > 100 else med


def rectify(rgb, corners=None, rotate=None, flatten=True, border_px=8, refine=True):
    """rgb uint8 (H,W,3) photo (EXIF already applied).
    -> dict(page uint8 (2970,2100,3), corners (4,2) TL,TR,BR,BL photo px, H 3x3, px_per_mm, warnings, info)."""
    warns, info = [], {}
    H, W = rgb.shape[:2]
    wmap = whiteness(rgb)
    rotate = int(rotate or 0) % 360
    assert rotate in (0, 90, 180, 270), rotate
    if corners is not None:
        q0 = np.asarray(corners, np.float64).reshape(4, 2)
        info["method"] = "manual"
        tl = q0
        if refine:
            # refine on the cw-ordered quad, then map back to the manual labelling
            cw = order_cw(q0)
            qr, rms, n_ok = refine_quad(wmap, cw)
            move = np.linalg.norm(qr - cw, axis=1).max()
            side = np.linalg.norm(cw - np.roll(cw, -1, 0), axis=1).min()
            if n_ok == 4 and move < 0.02 * side:
                mp = [int(np.argmin(np.linalg.norm(cw - p, axis=1))) for p in q0]
                tl = qr[mp]
                info.update(snap_px=float(move), edge_rms_px=rms)
            else:
                info.update(snap_px=None, edge_rms_px=rms)
                warns.append(f"manual corners not snapped to page edges (move {move:.0f}px); used as given")
        q_tl = tl
        conf = dict(score=None)
    else:
        cl = detect_quad_coarse(rgb)
        if not cl:
            raise RuntimeError("no page quadrilateral found (try --corners)")
        # full-resolution check: first candidate whose 4 sides are found as sharp straight edges wins
        best = None
        for rank, (q, conf) in enumerate(cl if refine else cl[:1]):
            if refine:
                qr, rms, n_ok = refine_quad(wmap, q)
            else:
                qr, rms, n_ok = q, float("nan"), 4
            key = (n_ok, -(rms if np.isfinite(rms) else 99.0))
            if best is None or key > best[0]:
                best = (key, q, qr, rms, n_ok, conf, rank)
            if n_ok == 4 and np.isfinite(rms) and rms <= MAX_EDGE_RMS:
                break
        _, q0, q, rms, n_ok, conf, rank = best
        info.update(method=conf.get("method"), coarse_corners=q0.tolist(), candidate_rank=rank, n_candidates=len(cl))
        if refine:
            info.update(edge_rms_px=rms, sides_refined=n_ok)
            if n_ok < 4:
                warns.append(f"low confidence: only {n_ok}/4 page sides found at full resolution")
            if np.isfinite(rms) and rms > MAX_EDGE_RMS:
                warns.append(f"low confidence: page edges not straight/sharp (fit rms {rms:.1f}px)")
        q = order_cw(q)
        q_tl, w2 = assign_orientation(q, rotate)
        warns += w2
    st = quad_stats(order_cw(q_tl), rgb.shape)
    s = np.linalg.norm(q_tl - np.roll(q_tl, -1, 0), axis=1)        # TL-TR (top), TR-BR (right), BR-BL, BL-TL
    ppm = float(np.sqrt(((s[0] + s[2]) / 2 / 210.0) * ((s[1] + s[3]) / 2 / 297.0)))
    asp_dev = ((s[1] + s[3]) / 2) / max((s[0] + s[2]) / 2, 1e-6) / A4_ASPECT - 1
    info.update(px_per_mm=ppm, aspect_dev=float(asp_dev), area_frac=float(st["area_frac"]),
                perspective=float(st["perspective"]), touches_border=st["touches_border"], score=conf.get("score"),
                solidity=conf.get("solidity"), photo_hw=[H, W], rotate=rotate)
    if ppm < MIN_PX_PER_MM:
        warns.append(f"low resolution: page sampled at {ppm:.1f} px/mm < 10 px/mm (model trained at 10); "
                     "small satellites / tails may be lost -> get closer or use a higher-resolution photo")
    if abs(asp_dev) > MAX_ASPECT_DEV:
        warns.append(f"low confidence: quad aspect deviates {100 * asp_dev:+.0f}% from A4 297:210 "
                     "(wrong quad, folded/cut page or strong perspective)")
    if st["area_frac"] < MIN_AREA_FRAC:
        warns.append(f"low confidence: page covers only {100 * st['area_frac']:.0f}% of the photo")
    if st["touches_border"]:
        warns.append("low confidence: page quad touches the photo border (page may be cut off)")
    if conf.get("solidity") is not None and conf["solidity"] < MIN_SOLIDITY:
        warns.append(f"low confidence: page mask fills only {100 * conf['solidity']:.0f}% of the quad "
                     "(occlusion, shadow or low contrast to the background)")
    if st["perspective"] > MAX_PERSPECTIVE:
        warns.append(f"strong perspective (opposite sides differ x{st['perspective']:.2f}); "
                     "shoot more from straight above")
    Hm = page_homography(q_tl)
    src = rgb
    scale = 1.0 / max(ppm / PX_PER_MM, 1e-6)                   # page px per photo px (<1 = downsampling)
    if scale < 0.8:
        sig = 0.4 * math.sqrt(1.0 / scale ** 2 - 1)
        src = cv2.GaussianBlur(rgb, (0, 0), sig)
    page = cv2.warpPerspective(src, Hm, (PAGE_W, PAGE_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if flatten:
        page = flatten_illumination(page)
    if border_px > 0:
        col = np.asarray(PAPER_RGB if flatten else paper_rgb_estimate(page), np.float32)
        b = int(border_px)
        page[:b], page[-b:], page[:, :b], page[:, -b:] = col, col, col, col
    return dict(page=page, corners=np.asarray(q_tl), H=Hm, px_per_mm=ppm, warnings=warns, info=info)


def qc_image(rgb, corners, warnings=(), long_side=1200, title=""):
    H, W = rgb.shape[:2]
    s = long_side / max(H, W)
    im = cv2.resize(rgb, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    q = (np.asarray(corners) + 0.5) * s - 0.5
    for i in range(4):
        a, b = tuple(np.round(q[i]).astype(int)), tuple(np.round(q[(i + 1) % 4]).astype(int))
        cv2.line(im, a, b, (0, 0, 255) if i == 0 else (0, 200, 0), 5 if i == 0 else 2, cv2.LINE_AA)
    for lab, p in zip(("TL", "TR", "BR", "BL"), q):
        cv2.circle(im, tuple(np.round(p).astype(int)), 6, (255, 0, 0), -1)
        cv2.putText(im, lab, tuple(np.round(p).astype(int) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    y = 26
    for t in [title, "red = page top (y=297 mm)"] + list(warnings):
        if not t:
            continue
        for line in [t[i:i + 90] for i in range(0, len(t), 90)]:
            cv2.putText(im, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(im, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            y += 22
    return im


def rectify_file(path, out_dir=None, qc_dir=None, corners=None, rotate=None, flatten=True, border_px=8):
    rgb = load_photo(path)
    r = rectify(rgb, corners=corners, rotate=rotate, flatten=flatten, border_px=border_px)
    stem = Path(path).stem
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(out_dir) / f"{stem}.png"), cv2.cvtColor(r["page"], cv2.COLOR_RGB2BGR))
    if qc_dir:
        Path(qc_dir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(qc_dir) / f"{stem}_quad.jpg"),
                    qc_image(rgb, r["corners"], r["warnings"], title=f"{Path(path).name}  {r['px_per_mm']:.1f} px/mm"),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder")
    ap.add_argument("--out", required=True, help="output folder (rectified PNGs; QC in <out>/qc)")
    ap.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270),
                    help="rotate the photo clockwise by this before applying 'photo top = page top'")
    ap.add_argument("--corners", help="JSON {file name: [[x,y]x4 TL,TR,BR,BL] | {corners, rotate}}")
    ap.add_argument("--no-flatten", action="store_true", help="disable illumination flattening")
    ap.add_argument("--border-px", type=int, default=8, help="paint this many border px with paper colour")
    a = ap.parse_args()
    cj = load_corners_json(a.corners)
    res = {}
    for p in list_images(a.input):
        e = cj.get(p.name, {})
        rot = e.get("rotate") if e.get("rotate") is not None else a.rotate
        try:
            r = rectify_file(p, a.out, Path(a.out) / "qc", corners=e.get("corners"), rotate=rot,
                             flatten=not a.no_flatten, border_px=a.border_px)
        except Exception as ex:                                    # noqa: BLE001
            print(f"{p.name}: FAILED {ex}", file=sys.stderr)
            res[p.name] = dict(error=str(ex))
            continue
        res[p.name] = dict(corners_TL_TR_BR_BL=r["corners"].tolist(), px_per_mm=r["px_per_mm"],
                           warnings=r["warnings"], info=r["info"])
        print(f"{p.name}: {r['px_per_mm']:.1f} px/mm, method {r['info'].get('method')}"
              + ("".join(f"\n   WARNING {w}" for w in r["warnings"])))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "rectify_info.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
