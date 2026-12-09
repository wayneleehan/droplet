"""Unit tests for scene_augment.py (pytest-compatible; also runnable as a script).

    .venv/bin/python scripts/test_scene_augment.py      # tests + QC images + timings
    .venv/bin/python -m pytest scripts/test_scene_augment.py

The pixel maps used for checking are derived here independently from numpy's
array semantics (continuous pixel coords, pixel (r,c) covers [c,c+1)x[r,r+1)),
not from the module's mm rules.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_augment as sa  # noqa: E402

SCENES = [0, 3, 80, 86]       # 0: off-page source (X0=-9 mm), 86: far off-page, 3/80: on-page
QC_DIR = sa.REPO / "qc/step1_step2/augment"
ANG_TOL = 1e-3                # deg
PX_TOL = 1e-6                 # px
STATS = {"max_angle_err_deg": 0.0, "max_centroid_err_px": 0.0, "max_bbox_err_px": 0.0,
         "max_center_err_px": 0.0, "n_instance_checks": 0, "n_angle_checks": 0}


@functools.lru_cache(maxsize=None)
def scene(i):
    return sa.load_scene(i)


def _digest(s):
    h = hashlib.md5()
    for k in ("image", "mask", "sat_mask", "source_mm"):
        h.update(np.ascontiguousarray(s[k]).tobytes())
    for k in sorted(s["drops"]):
        h.update(np.ascontiguousarray(s["drops"][k]).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- maps
def pix_map_d4(uv, k, W, H):
    """Independent continuous-pixel map of numpy D4 ops on a W x H (px) image."""
    u, v = uv[..., 0], uv[..., 1]
    m = {0: (u, v),
         1: (v, W - u),            # np.rot90(M, 1): out[r', c'] = M[c', W-1-r']
         2: (W - u, H - v),        # np.rot90(M, 2)
         3: (H - v, u),            # np.rot90(M, -1): out[r', c'] = M[H-1-c', r']
         4: (W - u, v),            # fliplr
         5: (u, H - v),            # flipud
         6: (v, u),                # M.T
         7: (H - v, W - u)}[k]     # rot90(M, 2).T
    return np.stack(m, -1)


def chain_map(uv, history, wh0):
    """Map continuous pixel points through the logged transforms."""
    W, H = wh0
    uv = np.asarray(uv, np.float64)
    for h in history:
        if h["op"] == "d4":
            uv = pix_map_d4(uv, h["k"], W, H)
            if h["k"] in (1, 3, 6, 7):
                W, H = H, W
        elif h["op"] == "shift":
            uv = uv + np.array([h["du"], h["dv"]], np.float64)
    return uv, (W, H)


def map_bbox(bb, history, wh0):
    corners = np.stack([bb[:, [0, 1]], bb[:, [2, 1]], bb[:, [0, 3]], bb[:, [2, 3]]], 1).astype(np.float64)
    m, _ = chain_map(corners, history, wh0)
    return np.concatenate([m.min(1), m.max(1)], 1)


def inst_stats(mask, ids):
    """counts, centroid (u, v) in continuous px, bbox [x0,y0,x1,y1] per id."""
    H, W = mask.shape
    nz = np.flatnonzero(mask)
    lab = mask.ravel()[nz].astype(np.int64)
    n = int(max(ids.max(initial=0), lab.max(initial=0))) + 1
    cnt = np.bincount(lab, minlength=n)
    su = np.bincount(lab, (nz % W).astype(np.float64), minlength=n)
    sv = np.bincount(lab, (nz // W).astype(np.float64), minlength=n)
    c = cnt[ids]
    with np.errstate(invalid="ignore", divide="ignore"):
        cen = np.stack([su[ids] / c + 0.5, sv[ids] / c + 0.5], 1)
    bb = sa._bbox_from_mask(mask, ids)
    return c, cen, bb


def ang_err(a, b):
    return np.abs(sa.wrap_deg(np.asarray(a) - np.asarray(b)))


# --------------------------------------------------------------------------- core check
def check_consistency(orig, aug, label=""):
    """Geometry checks valid for any chain of D4 / shift / dropout."""
    hist = aug["history"][len(orig["history"]):]
    H0, W0 = orig["mask"].shape
    Ha, Wa = aug["mask"].shape
    _, (Wm, Hm) = chain_map(np.zeros((1, 2)), hist, (W0, H0))
    assert (Wm, Hm) == (Wa, Ha), label
    assert aug["image"].shape == (Ha, Wa, 3)
    p = aug["px_per_mm"]
    do, da = orig["drops"], aug["drops"]
    src0, srca = orig["source_mm"], aug["source_mm"]
    # Z0, impact angle, scalar labels unchanged
    assert srca[2] == src0[2], label
    assert np.array_equal(da["impact_angle_deg"], do["impact_angle_deg"], equal_nan=True)
    assert np.array_equal(da["instance_id"], do["instance_id"])
    # source + centers: mm label -> px equals independent pixel map of original px
    for a_mm, o_mm in ((srca[None, :2], src0[None, :2]), (da["center_mm"], do["center_mm"])):
        exp, _ = chain_map(sa.mm_to_px(o_mm, H0, p), hist, (W0, H0))
        err = np.abs(sa.mm_to_px(a_mm, Ha, p) - exp).max(initial=0)
        STATS["max_center_err_px"] = max(STATS["max_center_err_px"], err)
        assert err < PX_TOL, (label, err)
    # velocity directions rotate with the frame
    th = np.degrees(np.arctan2(da["impact_velocity_m_s"][:, 1], da["impact_velocity_m_s"][:, 0]))
    assert ang_err(th, da["direction_deg"]).max(initial=0) < 1e-2, label
    # direction == atan2(center - source) for every remaining visible drop
    vis = da["visible"]
    assert np.all(da["direction_deg"] > -180) and np.all(da["direction_deg"] <= 180)
    exp_th = np.degrees(np.arctan2(da["center_mm"][vis, 1] - srca[1], da["center_mm"][vis, 0] - srca[0]))
    e = ang_err(da["direction_deg"][vis], exp_th).max(initial=0)
    STATS["max_angle_err_deg"] = max(STATS["max_angle_err_deg"], e)
    STATS["n_angle_checks"] += int(vis.sum())
    assert e < ANG_TOL, (label, e)
    # flags
    assert not np.any(da["candidate"] & ~da["visible"]), label
    assert not np.any(da["candidate"] & da["truncated"]), label
    assert np.all(da["truncated"] >= do["truncated"]), label
    assert not np.any(da["visible"] & ~do["visible"]), label
    ids = do["instance_id"]
    c0, cen0, bb0 = inst_stats(orig["mask"], ids)
    ca, cena, bba = inst_stats(aug["mask"], ids)
    assert np.array_equal(ca > 0, da["visible"]), label          # visibility == presence
    assert np.array_equal(da["bbox_px"], bba), label             # bbox label == mask bbox
    assert np.all(ca <= c0), label
    clipped = vis & (ca < c0)
    assert np.all(da["truncated"][clipped]), label
    # pixel <-> mm alignment for visible, unclipped instances
    ok = vis & (ca == c0)
    if ok.any():
        ecen, _ = chain_map(cen0[ok], hist, (W0, H0))
        err = np.abs(cena[ok] - ecen).max()
        ebb = np.abs(bba[ok] - map_bbox(bb0[ok], hist, (W0, H0))).max()
        STATS["max_centroid_err_px"] = max(STATS["max_centroid_err_px"], err)
        STATS["max_bbox_err_px"] = max(STATS["max_bbox_err_px"], ebb)
        STATS["n_instance_checks"] += int(ok.sum())
        assert err < PX_TOL and ebb < PX_TOL, (label, err, ebb)
    # satellites (by parent id), when none was cut
    s0, scen0, sbb0 = inst_stats(orig["sat_mask"], ids)
    s1, scen1, sbb1 = inst_stats(aug["sat_mask"], ids)
    sok = vis & (s0 > 0) & (s1 == s0)
    if sok.any():
        ecen, _ = chain_map(scen0[sok], hist, (W0, H0))
        assert np.abs(scen1[sok] - ecen).max() < PX_TOL, label
        assert np.abs(sbb1[sok] - map_bbox(sbb0[sok], hist, (W0, H0))).max() < PX_TOL, label
    # dropped instances fully gone
    dropped = da["dropped"]
    if dropped.any():
        assert not np.isin(aug["mask"], ids[dropped]).any(), label
        assert not np.isin(aug["sat_mask"], ids[dropped]).any(), label


# --------------------------------------------------------------------------- tests
def test_load():
    root = sa.DEFAULT_ROOT
    cand = {}
    with open(root / "candidate_index.csv") as f:
        for r in csv.DictReader(f):
            cand.setdefault(int(r["scene_index"]), set()).add(int(r["instance_id"]))
    for i in SCENES:
        s = scene(i)
        d = s["drops"]
        assert s["image"].shape == (2970, 2100, 3) and s["image"].dtype == np.uint8
        assert np.array_equal(sa._bbox_from_mask(s["mask"], d["instance_id"]), d["bbox_px"])
        assert set(d["instance_id"][d["candidate"]].tolist()) == cand.get(i, set()), i
        exp = np.degrees(np.arctan2(d["center_mm"][:, 1] - s["source_mm"][1],
                                    d["center_mm"][:, 0] - s["source_mm"][0]))
        assert ang_err(d["direction_deg"], exp).max() < ANG_TOL
        sc = sa.load_scene(i, only_candidates=True)
        assert sc["drops"]["candidate"].all() and len(sc["drops"]["candidate"]) == d["candidate"].sum()
    s0 = scene(0)["source_mm"]
    assert not (0 <= s0[0] <= 210 and 0 <= s0[1] <= 297), "scene 0 should have an off-page source"


def test_d4_numpy_equivalence():
    s = scene(SCENES[0])
    for k in range(8):
        for key in ("image", "mask", "sat_mask"):
            assert np.array_equal(sa.d4_array(s[key], k), sa.d4_array_numpy(s[key], k)), (k, key)


def test_d4_elements_and_inverse():
    rng = np.random.default_rng(0)
    for i in SCENES:
        s = scene(i)
        dg = _digest(s)
        for k in range(8):
            a = sa.D4(k)(s, rng)
            check_consistency(s, a, f"scene{i} d4={sa.D4_NAMES[k]}")
            assert a["drops"]["visible"].sum() == s["drops"]["visible"].sum()
            if k in (1, 3, 6, 7):
                assert a["image"].shape[:2] == s["image"].shape[1::-1]
            b = sa.D4(sa.D4_INVERSE[k])(a, rng)
            for key in ("image", "mask", "sat_mask"):
                assert np.array_equal(b[key], s[key]), (i, k, key)
            assert np.allclose(b["source_mm"], s["source_mm"], rtol=0, atol=1e-9)
            assert np.allclose(b["drops"]["center_mm"], s["drops"]["center_mm"], rtol=0, atol=1e-9)
            assert ang_err(b["drops"]["direction_deg"], s["drops"]["direction_deg"]).max() < 1e-9
            assert np.array_equal(b["drops"]["bbox_px"], s["drops"]["bbox_px"])
        assert _digest(s) == dg, "input sample was mutated"


def _bg_stats(s):
    e = sa.empty_map(s["mask"], s["sat_mask"])
    px = s["image"][e]
    return px.mean(0), px.std(0)


def test_shift():
    rng = np.random.default_rng(1)
    shifts = [(0, 0), (37, -11), (-200, 150), (180, 200), (-5, -190)]
    for i in SCENES:
        s = scene(i)
        dg = _digest(s)
        bg_mean, bg_std = _bg_stats(s)
        sh = shifts + [tuple(int(x) for x in rng.integers(-250, 251, 2)) for _ in range(3)]
        for du, dv in sh:
            a = sa.RandomShiftPad(shift=(du, dv))(s, rng)
            check_consistency(s, a, f"scene{i} shift=({du},{dv})")
            assert a["image"].shape == s["image"].shape
            assert np.allclose(a["source_mm"][:2] - s["source_mm"][:2], [du / 10, -dv / 10], atol=1e-12)
            H, W = s["mask"].shape
            pad = np.ones((H, W), bool)
            pad[max(dv, 0):H + min(dv, 0), max(du, 0):W + min(du, 0)] = False
            if pad.any():
                assert not a["mask"][pad].any() and not a["sat_mask"][pad].any()
                pp = a["image"][pad].astype(np.float64)
                assert np.all(pp.std(0) > 0.5), "padded region is constant"
                assert len(np.unique(pp[:, 0])) > 5
                assert np.all(np.abs(pp.mean(0) - bg_mean) < 6), (pp.mean(0), bg_mean)
                assert np.all(pp.std(0) < 3 * bg_std + 2)
            # content outside pad is an exact copy
            sy = slice(max(-dv, 0), H - max(dv, 0))
            sx = slice(max(-du, 0), W - max(du, 0))
            assert np.array_equal(a["image"][~pad], s["image"][sy, sx].reshape(-1, 3))
            # fully shifted-out drops invisible; cut drops truncated & not candidate
            d0, d1 = s["drops"], a["drops"]
            gone = d0["visible"] & ~d1["visible"]
            assert not np.isin(a["mask"], d0["instance_id"][gone]).any()
        assert _digest(s) == dg
    # random shift magnitudes respect the bound
    t = sa.RandomShiftPad(30)
    for _ in range(20):
        h = t(scene(SCENES[3]), rng)["history"][-1]
        assert abs(h["du"]) <= 30 and abs(h["dv"]) <= 30


def _eligible_reference(s, r=2):
    """Independent eligibility (scipy binary dilation with a disk)."""
    m, st = s["mask"], s["sat_mask"]
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(bool)
    out = []
    for i in s["drops"]["instance_id"][s["drops"]["visible"]]:
        own = (m == i) | (st == i)
        ys, xs = np.nonzero(own)
        y0, y1 = max(ys.min() - r - 1, 0), ys.max() + r + 2
        x0, x1 = max(xs.min() - r - 1, 0), xs.max() + r + 2
        o = own[y0:y1, x0:x1]
        mm, ss = m[y0:y1, x0:x1], st[y0:y1, x0:x1]
        other = ((mm > 0) & (mm != i)) | ((ss > 0) & (ss != i))
        if not (ndimage.binary_dilation(o, disk) & other).any():
            out.append(int(i))
    return sorted(out)


def test_dropout():
    lo, hi = 0.15, 0.30
    for i in SCENES:
        s = scene(i)
        dg = _digest(s)
        t = sa.DropletDropout(p_range=(lo, hi))
        el, _ = t.eligible_ids(s)
        assert sorted(el.tolist()) == _eligible_reference(s), i
        n = len(el)
        a_int, b_int = math.ceil(lo * n - 1e-9), math.floor(hi * n + 1e-9)
        for seed in range(4):
            rng = np.random.default_rng(100 + seed)
            a = t(s, rng)
            check_consistency(s, a, f"scene{i} dropout seed{seed}")
            dropped = a["drops"]["dropped"]
            ids = s["drops"]["instance_id"][dropped]
            k = len(ids)
            assert set(ids.tolist()) <= set(el.tolist())
            if a_int <= b_int:
                assert lo - 1e-9 <= k / n <= hi + 1e-9, (i, k, n)
            else:
                assert math.floor(lo * n) <= k <= math.ceil(hi * n), (i, k, n)
            assert np.array_equal(a["source_mm"], s["source_mm"])
            assert not a["drops"]["visible"][dropped].any() and not a["drops"]["candidate"][dropped].any()
            # untouched instances keep their mask pixels exactly
            keep = ~np.isin(s["mask"], ids)
            assert np.array_equal(a["mask"][keep], s["mask"][keep])
            if k == 0:
                continue
            own = np.isin(s["mask"], ids) | np.isin(s["sat_mask"], ids)
            filled = a["image"][own].astype(np.float64)
            assert filled.min() > 0, "black pixels in filled region"
            changed = np.any(a["image"] != s["image"], -1)
            assert changed[own].mean() > 0.9
            # changes confined to the 4-px dilation of the dropped instances
            reg = cv2.dilate(own.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            assert not changed[~reg].any()
            # colour statistics vs local clean paper
            emp = sa.empty_map(s["mask"], s["sat_mask"])
            ring = (cv2.dilate(own.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0) & emp
            ref = s["image"][ring].astype(np.float64)
            assert np.all(np.abs(filled.mean(0) - ref.mean(0)) < 3.0), (filled.mean(0), ref.mean(0))
            r = filled.std(0) / ref.std(0)
            assert np.all((r > 0.5) & (r < 2.0)), r
        # fixed ids
        if n:
            a = sa.DropletDropout(ids=[int(el[0])])(s, np.random.default_rng(0))
            assert a["drops"]["dropped"].sum() == 1
        assert _digest(s) == dg


def test_compositions():
    for i in SCENES:
        s = scene(i)
        dg = _digest(s)
        for seed in range(6):
            rng = np.random.default_rng(1000 + seed)
            aug = sa.default_train_augment(dropout_p=1.0 if seed % 2 == 0 else 0.5)
            a = aug(s, rng)
            check_consistency(s, a, f"scene{i} compose seed{seed}")
            # an extra hand-made chain: shift -> d4 -> dropout -> shift -> d4
            c = sa.Compose([sa.RandomShiftPad(120), sa.D4(), sa.DropletDropout(),
                            sa.RandomShiftPad(120), sa.D4()])(s, rng)
            check_consistency(s, c, f"scene{i} chain seed{seed}")
        assert _digest(s) == dg


# --------------------------------------------------------------------------- QC + timing
def _overlay(s, scale=0.25):
    img = cv2.resize(s["image"], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    img = np.ascontiguousarray(img)
    H, W = s["mask"].shape
    p = s["px_per_mm"]
    src = sa.mm_to_px(s["source_mm"][:2], H, p) * scale
    d = s["drops"]
    cpx = sa.mm_to_px(d["center_mm"], H, p) * scale
    m = cv2.resize((s["mask"] > 0).astype(np.uint8), (img.shape[1], img.shape[0]),
                   interpolation=cv2.INTER_NEAREST) > 0
    img[m] = (0.6 * img[m] + 0.4 * np.array([0, 0, 255])).astype(np.uint8)   # main masks tinted blue
    for j in np.flatnonzero(d["visible"]):
        c = cpx[j]
        th = math.radians(d["direction_deg"][j])
        back = c - 25 * np.array([math.cos(th), -math.sin(th)])   # toward the source
        col = (0, 160, 0) if d["candidate"][j] else (255, 140, 0)
        cv2.line(img, tuple(np.int32(np.round(c))), tuple(np.int32(np.round(back))), col, 1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.int32(np.round(c))), 2, col, -1)
    h, w = img.shape[:2]
    if 0 <= src[0] < w and 0 <= src[1] < h:
        cv2.drawMarker(img, tuple(np.int32(np.round(src))), (255, 0, 255), cv2.MARKER_CROSS, 24, 3)
        cv2.circle(img, tuple(np.int32(np.round(src))), 10, (255, 0, 255), 2)
    else:  # arrow from page centre toward the off-page source, ending at the border
        c = np.array([w / 2, h / 2])
        v = src - c
        tmax = min([((w - 1 if v[0] > 0 else 0) - c[0]) / v[0] if v[0] else np.inf,
                    ((h - 1 if v[1] > 0 else 0) - c[1]) / v[1] if v[1] else np.inf])
        end = c + v * tmax * 0.97
        cv2.arrowedLine(img, tuple(np.int32(c)), tuple(np.int32(end)), (255, 0, 255), 3, tipLength=0.05)
        cv2.putText(img, "src off-page", tuple(np.int32(end - [60, 8])), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 0, 255), 1, cv2.LINE_AA)
    return img


def _side_by_side(imgs, titles):
    h = max(i.shape[0] for i in imgs)
    tiles = []
    for im, t in zip(imgs, titles):
        c = np.full((h + 30, im.shape[1] + 10, 3), 255, np.uint8)
        c[30:30 + im.shape[0], 5:5 + im.shape[1]] = im
        cv2.putText(c, t, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(c)
    return np.hstack(tiles)


def save_qc():
    QC_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for i in SCENES:
        s = scene(i)
        rng = np.random.default_rng(7 + i)
        a1 = sa.D4(int(rng.integers(1, 8)))(s, rng)
        a2 = sa.RandomShiftPad(shift=(160, -140))(s, rng)
        a3 = sa.DropletDropout()(s, rng)
        a4 = sa.default_train_augment(dropout_p=1.0)(s, rng)
        names = ["original", a1["history"][-1]["name"], "shift(+160,-140)",
                 f"dropout {len(a3['history'][-1]['ids'])}/{a3['history'][-1]['n_eligible']}",
                 "compose: " + ",".join(h.get("name", h["op"]) for h in a4["history"])]
        img = _side_by_side([_overlay(x) for x in (s, a1, a2, a3, a4)], names)
        f = QC_DIR / f"scene_{i + 1:05d}_augment.png"
        cv2.imwrite(str(f), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        out.append(f)
        # full-res dropout zoom (before/after) on the first dropped drop
        ids = a3["history"][-1]["ids"]
        if ids:
            j = int(np.flatnonzero(s["drops"]["instance_id"] == ids[0])[0])
            x0, y0, x1, y1 = s["drops"]["bbox_px"][j]
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            ys = slice(max(cy - 150, 0), cy + 150)
            xs = slice(max(cx - 150, 0), cx + 150)
            z = np.hstack([s["image"][ys, xs], a3["image"][ys, xs]])
            f = QC_DIR / f"scene_{i + 1:05d}_dropout_zoom.png"
            cv2.imwrite(str(f), cv2.cvtColor(z, cv2.COLOR_RGB2BGR))
            out.append(f)
        # full-res shift pad corner zoom
        z = a2["image"][:400, :500]
        f = QC_DIR / f"scene_{i + 1:05d}_shift_pad_zoom.png"
        cv2.imwrite(str(f), cv2.cvtColor(z, cv2.COLOR_RGB2BGR))
        out.append(f)
    return out


def timings(i=0, n=5):
    s = scene(i)
    rng = np.random.default_rng(0)
    res = {}
    t0 = time.perf_counter()
    for _ in range(n):
        sa.load_scene(i)
    res["load_scene"] = (time.perf_counter() - t0) / n
    for name, t in [("D4 random", sa.D4()), ("D4 rot90_ccw", sa.D4(1)),
                    ("RandomShiftPad(200)", sa.RandomShiftPad(200)),
                    ("DropletDropout", sa.DropletDropout()),
                    ("default_train_augment(dropout_p=1)", sa.default_train_augment(dropout_p=1.0))]:
        t(s, rng)
        t0 = time.perf_counter()
        for _ in range(n):
            t(s, rng)
        res[name] = (time.perf_counter() - t0) / n
    return res


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    order = ["test_load", "test_d4_numpy_equivalence", "test_d4_elements_and_inverse",
             "test_shift", "test_dropout", "test_compositions"]
    tests.sort(key=lambda f: order.index(f.__name__) if f.__name__ in order else 99)
    failed = 0
    for f in tests:
        t0 = time.perf_counter()
        try:
            f()
            print(f"PASS {f.__name__} ({time.perf_counter() - t0:.1f}s)")
        except AssertionError as e:
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {f.__name__}: {e!r}")
    print("stats:", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in STATS.items()})
    for f in save_qc():
        print("qc:", f)
    print(f"timings on full-res scene (2970x2100), {SCENES[0]=}:")
    for k, v in timings(SCENES[0]).items():
        print(f"  {k:40s} {v * 1000:8.1f} ms")
    sys.exit(1 if failed else 0)
