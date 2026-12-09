"""Geometry-exact scene augmentations for the droplet-source benchmark.

Sample dict (see :func:`load_scene`)
------------------------------------
image     (H, W, 3) uint8 RGB
mask      (H, W) uint16, main instance id per pixel (body+tail+spines), 0 = bg
sat_mask  (H, W) uint16, value = parent instance id of satellite pixels
px_per_mm 10.0
source_mm (3,) float64 [X0, Y0, Z0]; X0, Y0 in the page mm frame (may be off-page)
drops     dict of per-drop numpy arrays (aligned, one row per label drop)
history   list of dicts describing the applied transforms (for tests / debugging)

The page size is *always* derived from ``image.shape`` (a 90 deg rotation turns
2100x2970 px into 2970x2100 px).  Coordinate convention (data/meta/coord_convention.json):
mm frame origin = bottom-left page corner, x right, y up;
``x_px = px_per_mm * x_mm``, ``y_px = H_px - px_per_mm * y_mm`` (continuous pixel
coordinates, pixel (r, c) covers [c, c+1) x [r, r+1)).
``direction_deg = atan2(y - Y0, x - X0)`` in the mm frame (away from the source),
wrapped to (-180, 180].

Transforms
----------
Every transform is a callable ``t(sample, rng) -> new_sample`` (``rng`` is a
``numpy.random.Generator``); the input sample is never mutated.

* :class:`D4`             - one of the 8 dihedral symmetries of the pixel grid (exact).
* :class:`RandomShiftPad` - integer pixel translation, same output size, vacated
                            border filled with paper texture from the same scene.
* :class:`DropletDropout` - in-paints a random fraction of isolated drops with paper
                            texture; the source is unchanged.
* :class:`Compose`, :class:`RandomApply`, :func:`default_train_augment`.

CONSTRAINT: no scaling, shear, elastic or sub-pixel/arbitrary-angle warps are
used anywhere.  Stain size/shape (width, length, tail, spines, ellipse aspect)
encodes impact angle and speed, and the px<->mm scale (0.1 mm/px) is a physical
constant of the problem, so only exact isometries of the pixel grid (D4 and
integer shifts) are allowed.  Thus all geometry labels stay exact (no
interpolation of masks).

Dropped drops are FLAGGED, not removed: their rows stay in ``drops`` with
``visible=False, candidate=False, dropped=True, bbox_px=[0,0,0,0]`` and their ids
are zeroed in ``mask``/``sat_mask``.  This keeps row alignment with the label
files; downstream code should select rows by ``visible``/``candidate``.
Drops pushed fully off the page by a shift get ``visible=False``; drops whose
main mask is partially cut get ``truncated=True, candidate=False`` (satellite
cuts are ignored for the truncation flag).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "data/drive_raw/expanded_public_trial_2500_20261111-105236"
PX_PER_MM = 10.0

_SCALAR_FIELDS = [
    ("drop_id", np.int64), ("instance_id", np.int64),
    ("direction_deg", np.float64), ("impact_angle_deg", np.float64),
    ("width_mm", np.float64), ("length_mm", np.float64),
    ("tail_length_mm", np.float64), ("spine_count", np.int64),
    ("satellite_count", np.int64), ("spread_factor", np.float64),
    ("diameter_mm", np.float64), ("speed_m_s", np.float64),
    ("weber", np.float64), ("reynolds", np.float64), ("truncated", bool),
]
_VECTOR_FIELDS = [  # (name, length); xy part of velocities transforms as a vector
    ("center_mm", 2), ("impact_velocity_m_s", 3), ("launch_velocity_m_s", 3),
]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def wrap_deg(a):
    """Wrap angles (deg) to (-180, 180]."""
    a = np.asarray(a, dtype=np.float64)
    return a - 360.0 * np.ceil((a - 180.0) / 360.0)


def page_size_mm(sample):
    """(W_mm, H_mm) of the sample's current page (derived from the image)."""
    h, w = sample["image"].shape[:2]
    p = sample["px_per_mm"]
    return w / p, h / p


def mm_to_px(xy_mm, h_px, px_per_mm=PX_PER_MM):
    xy = np.asarray(xy_mm, dtype=np.float64)
    return np.stack([xy[..., 0] * px_per_mm, h_px - xy[..., 1] * px_per_mm], -1)


def px_to_mm(uv_px, h_px, px_per_mm=PX_PER_MM):
    uv = np.asarray(uv_px, dtype=np.float64)
    return np.stack([uv[..., 0] / px_per_mm, (h_px - uv[..., 1]) / px_per_mm], -1)


def _copy_sample(sample):
    out = dict(sample)
    out["drops"] = {k: np.array(v, copy=True) for k, v in sample["drops"].items()}
    out["source_mm"] = np.array(sample["source_mm"], dtype=np.float64, copy=True)
    out["history"] = list(sample.get("history", []))
    return out


def _bbox_from_mask(mask, ids):
    """bbox [x0,y0,x1,y1] (x1/y1 exclusive) of each id in ids; zeros if absent."""
    out = np.zeros((len(ids), 4), np.int64)
    if len(ids) == 0:
        return out
    sl = ndimage.find_objects(mask, max_label=int(max(ids)))
    for j, i in enumerate(ids):
        s = sl[i - 1] if 0 < i <= len(sl) else None
        if s is not None:
            out[j] = [s[1].start, s[0].start, s[1].stop, s[0].stop]
    return out


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def load_scene(scene_index, root=DEFAULT_ROOT, only_candidates=False):
    """Load scene ``scene_index`` (0-based; file scene_{index+1:05d}).

    drops: instance_id, drop_id, center_mm (N,2), direction_deg, impact_angle_deg,
    width_mm, length_mm, tail_length_mm, spine_count, satellite_count,
    spread_factor, diameter_mm, speed_m_s, weber, reynolds,
    impact_velocity_m_s (N,3), launch_velocity_m_s (N,3), bbox_px (N,4),
    truncated, visible (id present in mask), candidate (= visible & ~truncated),
    dropped (False).  direction_deg is wrapped to (-180, 180] (raw files: [0, 360)).
    """
    root = Path(root)
    name = f"scene_{int(scene_index) + 1:05d}"
    img = cv2.imread(str(root / "scenes" / f"{name}.png"), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(root / "scenes" / f"{name}.png")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(root / "masks" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    sat = cv2.imread(str(root / "satellite_masks" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    assert mask.dtype == np.uint16 and sat.dtype == np.uint16
    assert mask.shape == sat.shape == img.shape[:2]
    lab = json.loads((root / "labels" / f"{name}.json").read_text())
    dl = lab["drops"]
    drops = {}
    for k, dt in _SCALAR_FIELDS:
        drops[k] = np.array([d.get(k, np.nan if dt is np.float64 else 0) for d in dl], dtype=dt)
    for k, n in _VECTOR_FIELDS:
        drops[k] = np.array([d.get(k, [np.nan] * n) for d in dl], dtype=np.float64).reshape(-1, n)
    drops["bbox_px"] = np.array([d["bbox_px"] for d in dl], dtype=np.int64).reshape(-1, 4)
    # raw label files store direction_deg in [0, 360); normalise to (-180, 180]
    drops["direction_deg"] = wrap_deg(drops["direction_deg"])
    present = np.bincount(mask.ravel(), minlength=int(drops["instance_id"].max(initial=0)) + 1) > 0
    drops["visible"] = present[drops["instance_id"]]
    drops["candidate"] = drops["visible"] & ~drops["truncated"]
    drops["dropped"] = np.zeros(len(dl), bool)
    if only_candidates:
        keep = drops["candidate"]
        drops = {k: v[keep] for k, v in drops.items()}
    return {
        "scene_index": int(scene_index), "image": img, "mask": mask, "sat_mask": sat,
        "px_per_mm": PX_PER_MM, "source_mm": np.array(lab["source_mm"], np.float64),
        "drops": drops, "history": [],
    }


# ----------------------------------------------------------------------------
# background texture synthesis
# ----------------------------------------------------------------------------
def empty_map(mask, sat_mask, margin_px=15):
    """True where no mask/satellite pixel lies within ``margin_px`` (Chebyshev)."""
    occ = ((mask > 0) | (sat_mask > 0)).astype(np.uint8)
    k = 2 * margin_px + 1
    occ = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return occ == 0


class _MeanField:
    """Smooth paper-colour field by normalized convolution of empty pixels.

    Fine scale: 1/8 resolution, sigma 8 low-res px (64 px); coarse fallback:
    1/64 resolution, sigma 5 (320 px); final fallback: global empty-pixel mean.
    """

    def __init__(self, image, empty, f=8, scales=((1, 8.0), (8, 5.0))):
        h, w = empty.shape
        self.f = f
        lw, lh = math.ceil(w / f), math.ceil(h / f)
        tmp = image.astype(np.uint16) << 8      # 8 extra bits of precision
        tmp[~empty] = 0
        im0 = cv2.resize(tmp, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32) / 256.0
        wt0 = cv2.resize(empty.astype(np.float32), (lw, lh), interpolation=cv2.INTER_AREA)
        sw = float(wt0.sum())
        gmean = (im0 * wt0[..., None]).sum((0, 1)) / sw if sw > 0 else np.full(3, 240.0)
        field = np.empty((lh, lw, 3), np.float32)
        field[:] = gmean.astype(np.float32)
        done = np.zeros((lh, lw), bool)
        for g, sg in scales:
            gw, gh = max(1, math.ceil(lw / g)), max(1, math.ceil(lh / g))
            im = cv2.resize(im0, (gw, gh), interpolation=cv2.INTER_AREA) if g > 1 else im0
            wt = cv2.resize(wt0, (gw, gh), interpolation=cv2.INTER_AREA) if g > 1 else wt0
            ks = 2 * int(math.ceil(5 * sg)) + 1
            bw = cv2.GaussianBlur(wt, (ks, ks), sg, borderType=cv2.BORDER_REFLECT)
            bi = cv2.GaussianBlur(im, (ks, ks), sg, borderType=cv2.BORDER_REFLECT)
            if bi.ndim == 2:
                bi = bi[..., None]
            ok = bw > 1e-6
            fm = np.where(ok[..., None], bi / np.maximum(bw, 1e-12)[..., None], 0).astype(np.float32)
            if g > 1:
                fm = cv2.resize(fm, (lw, lh), interpolation=cv2.INTER_LINEAR)
                ok = cv2.resize(ok.astype(np.uint8), (lw, lh), interpolation=cv2.INTER_NEAREST) > 0
            sel = ok & ~done
            field[sel] = fm[sel]
            done |= sel
        self.field = field

    def crop(self, y0, y1, x0, x1):
        f = self.f
        xs = ((np.arange(x0, x1, dtype=np.float32) + 0.5) / f - 0.5)
        ys = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / f - 0.5)
        mx, my = np.meshgrid(xs, ys)
        return cv2.remap(self.field, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class _TextureSampler:
    """Zero-mean paper texture by variance-preserving blending of patches cut
    from empty regions of a source image (random D4 per patch)."""

    def __init__(self, image, empty, rng, patch=96, overlap=24):
        self.image, self.rng = image, rng
        self.ys = self.xs = None
        b = 8  # block grid: a patch is valid if all its 8x8 blocks are empty
        H, W = empty.shape
        hb, wb = H // b, W // b
        blk = empty[:hb * b, :wb * b].reshape(hb, b, wb, b).all(axis=(1, 3)).astype(np.uint8)
        for P in (patch, 64, 48, 32, 16, 8):
            n = P // b
            er = cv2.erode(blk, np.ones((n, n), np.uint8), anchor=(0, 0),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)
            ys, xs = np.nonzero(er)
            if len(ys):
                self.P, self.O = P, max(2, min(overlap, P // 4))
                self.ys, self.xs = ys * b, xs * b
                break
        if self.ys is None:  # no clean paper at all: fall back to gaussian noise
            self.P, self.O = patch, overlap
        sub = image[::4, ::4][empty[::4, ::4]]
        self.noise_std = float(sub.std()) if len(sub) else 2.0
        P, O = self.P, self.O
        s = np.arange(P, dtype=np.float32) + 0.5
        w = np.ones(P, np.float32)
        w[:O] = np.sin(0.5 * np.pi * s[:O] / O)
        w[P - O:] = np.cos(0.5 * np.pi * (s[P - O:] - (P - O)) / O)
        self.w2 = (w[:, None] * w[None, :])[..., None]

    def _patch(self):
        P = self.P
        if self.ys is None:
            return self.rng.normal(0, self.noise_std, (P, P, 1)).astype(np.float32).repeat(3, 2)
        j = self.rng.integers(len(self.ys))
        p = self.image[self.ys[j]:self.ys[j] + P, self.xs[j]:self.xs[j] + P].astype(np.float32)
        k = int(self.rng.integers(8))
        p = np.rot90(p, k % 4)
        if k >= 4:
            p = p[:, ::-1]
        return p - p.mean((0, 1), keepdims=True)

    def texture(self, h, w):
        P, O = self.P, self.O
        S = P - O
        ny, nx = math.ceil((h + O) / S), math.ceil((w + O) / S)
        canvas = np.zeros((ny * S + O, nx * S + O, 3), np.float32)
        for iy in range(ny):
            for ix in range(nx):
                canvas[iy * S:iy * S + P, ix * S:ix * S + P] += self._patch() * self.w2
        return canvas[O:O + h, O:O + w]


def _synth_rect(sampler, field, y0, y1, x0, x1):
    tex = sampler.texture(y1 - y0, x1 - x0) + field.crop(y0, y1, x0, x1)
    return np.clip(np.rint(tex), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# transforms
# ----------------------------------------------------------------------------
# D4 elements: (name, A (2x2 linear part in mm y-up), b(W,H), theta sign, theta offset)
D4_NAMES = ["identity", "rot90_ccw", "rot180", "rot90_cw", "hflip", "vflip",
            "transpose", "anti_transpose"]
D4_INVERSE = [0, 3, 2, 1, 4, 5, 6, 7]
_D4_A = [
    ((1, 0), (0, 1)), ((0, -1), (1, 0)), ((-1, 0), (0, -1)), ((0, 1), (-1, 0)),
    ((-1, 0), (0, 1)), ((1, 0), (0, -1)), ((0, -1), (-1, 0)), ((0, 1), (1, 0)),
]
_D4_B = [lambda W, H: (0, 0), lambda W, H: (H, 0), lambda W, H: (W, H),
         lambda W, H: (0, W), lambda W, H: (W, 0), lambda W, H: (0, H),
         lambda W, H: (H, W), lambda W, H: (0, 0)]
_D4_THETA = [(1, 0), (1, 90), (1, 180), (1, -90), (-1, 180), (-1, 0), (-1, -90), (-1, 90)]


_CV2_D4 = {1: lambda M: cv2.rotate(M, cv2.ROTATE_90_COUNTERCLOCKWISE),
           2: lambda M: cv2.rotate(M, cv2.ROTATE_180),
           3: lambda M: cv2.rotate(M, cv2.ROTATE_90_CLOCKWISE),
           4: lambda M: cv2.flip(M, 1), 5: lambda M: cv2.flip(M, 0),
           6: lambda M: cv2.transpose(M),
           7: lambda M: cv2.transpose(cv2.rotate(M, cv2.ROTATE_180))}


def d4_array(M, k):
    """Apply D4 element k to an array with the two leading axes = (rows, cols).

    Equals the numpy reference ops of coord_convention.json (np.rot90 / fliplr /
    flipud / .T on the pixel grid); cv2 is used for speed on uint8/uint16 images.
    """
    if k != 0 and M.dtype in (np.uint8, np.uint16) and M.ndim in (2, 3) \
            and (M.ndim == 2 or M.shape[2] in (1, 3, 4)):
        r = _CV2_D4[k](np.ascontiguousarray(M))
        return r.reshape(r.shape[:2] + M.shape[2:])
    return d4_array_numpy(M, k)


def d4_array_numpy(M, k):
    """Reference numpy implementation of :func:`d4_array`."""
    if k == 0:
        r = M
    elif k in (1, 2, 3):
        r = np.rot90(M, {1: 1, 2: 2, 3: -1}[k], axes=(0, 1))
    elif k == 4:
        r = M[:, ::-1]
    elif k == 5:
        r = M[::-1]
    elif k == 6:
        r = np.swapaxes(M, 0, 1)
    elif k == 7:
        r = np.swapaxes(np.rot90(M, 2, axes=(0, 1)), 0, 1)
    else:
        raise ValueError(k)
    return np.ascontiguousarray(r)


def d4_points_mm(xy, k, W, H):
    """Map mm points (..., 2) on a W x H mm page under D4 element k."""
    A = np.array(_D4_A[k], np.float64)
    b = np.array(_D4_B[k](W, H), np.float64)
    return np.asarray(xy, np.float64) @ A.T + b


def d4_theta(theta, k):
    s, c = _D4_THETA[k]
    return wrap_deg(s * np.asarray(theta, np.float64) + c)


class D4:
    """Dihedral-group element (k in 0..7, see D4_NAMES); random if k is None."""

    def __init__(self, k=None):
        self.k = k

    def __call__(self, sample, rng):
        k = int(rng.integers(8)) if self.k is None else int(self.k)
        out = _copy_sample(sample)
        H_px, W_px = sample["image"].shape[:2]
        p = sample["px_per_mm"]
        W, H = W_px / p, H_px / p
        for key in ("image", "mask", "sat_mask"):
            out[key] = d4_array(sample[key], k)
        nH_px = out["image"].shape[0]
        A = np.array(_D4_A[k], np.float64)
        src = out["source_mm"]
        src[:2] = d4_points_mm(src[:2], k, W, H)
        d = out["drops"]
        d["center_mm"] = d4_points_mm(d["center_mm"], k, W, H)
        d["direction_deg"] = d4_theta(d["direction_deg"], k)
        for key in ("impact_velocity_m_s", "launch_velocity_m_s"):
            d[key][:, :2] = d[key][:, :2] @ A.T
        bb = d["bbox_px"].astype(np.float64)
        nz = bb.any(1)
        c0 = d4_points_mm(px_to_mm(bb[:, :2], H_px, p), k, W, H)
        c1 = d4_points_mm(px_to_mm(bb[:, 2:], H_px, p), k, W, H)
        c0, c1 = mm_to_px(c0, nH_px, p), mm_to_px(c1, nH_px, p)
        nb = np.concatenate([np.minimum(c0, c1), np.maximum(c0, c1)], 1)
        d["bbox_px"] = np.where(nz[:, None], np.rint(nb), 0).astype(np.int64)
        out["history"].append({"op": "d4", "k": k, "name": D4_NAMES[k],
                               "in_wh_px": (W_px, H_px)})
        return out


def _shift_slices(n, s):
    """src, dst slices along an axis of length n for an integer shift s."""
    if s >= 0:
        return slice(0, max(n - s, 0)), slice(min(s, n), n)
    return slice(min(-s, n), n), slice(0, max(n + s, 0))


class RandomShiftPad:
    """Integer translation by (du, dv) px (du right, dv down), same image size.

    ``max_shift_px``: int or (max_du, max_dv); shifts are uniform integers in
    [-max, max].  ``shift=(du, dv)`` fixes the shift (for tests).
    Vacated border = paper texture sampled from empty regions of the scene.
    """

    def __init__(self, max_shift_px=200, shift=None, empty_margin_px=15):
        self.max_shift = (max_shift_px, max_shift_px) if np.isscalar(max_shift_px) else tuple(max_shift_px)
        self.shift = shift
        self.margin = empty_margin_px

    def __call__(self, sample, rng):
        if self.shift is None:
            du = int(rng.integers(-self.max_shift[0], self.max_shift[0] + 1))
            dv = int(rng.integers(-self.max_shift[1], self.max_shift[1] + 1))
        else:
            du, dv = map(int, self.shift)
        img, mask, sat = sample["image"], sample["mask"], sample["sat_mask"]
        H, W = mask.shape
        assert abs(du) < W and abs(dv) < H, "shift larger than the page"
        out = _copy_sample(sample)
        sx, dx = _shift_slices(W, du)
        sy, dy = _shift_slices(H, dv)
        oimg = np.zeros_like(img)
        omask = np.zeros_like(mask)
        osat = np.zeros_like(sat)
        oimg[dy, dx] = img[sy, sx]
        omask[dy, dx] = mask[sy, sx]
        osat[dy, dx] = sat[sy, sx]
        if du or dv:
            empty = empty_map(mask, sat, self.margin)
            sampler = _TextureSampler(img, empty, rng)
            oempty = np.zeros_like(empty)
            oempty[dy, dx] = empty[sy, sx]
            field = _MeanField(oimg, oempty)
            rects = []
            if dv > 0:
                rects.append((0, dv, 0, W))
            elif dv < 0:
                rects.append((H + dv, H, 0, W))
            if du > 0:
                rects.append((dy.start, dy.stop, 0, du))
            elif du < 0:
                rects.append((dy.start, dy.stop, W + du, W))
            for y0, y1, x0, x1 in rects:
                if y1 > y0 and x1 > x0:
                    oimg[y0:y1, x0:x1] = _synth_rect(sampler, field, y0, y1, x0, x1)
        out["image"], out["mask"], out["sat_mask"] = oimg, omask, osat
        p = sample["px_per_mm"]
        out["source_mm"][0] += du / p
        out["source_mm"][1] -= dv / p
        d = out["drops"]
        d["center_mm"][:, 0] += du / p
        d["center_mm"][:, 1] -= dv / p
        ids = d["instance_id"]
        n = int(max(ids.max(initial=0), mask.max())) + 1
        before = np.bincount(mask.ravel(), minlength=n)[ids]
        lost = np.zeros(n, np.int64)  # pixels of the input that leave the page
        strips = [mask[:sy.start], mask[sy.stop:],
                  mask[sy, :sx.start], mask[sy, sx.stop:]]
        for st in strips:
            if st.size:
                lost += np.bincount(st.ravel(), minlength=n)
        after = before - lost[ids]
        gone = d["visible"] & (after == 0)
        cut = d["visible"] & (after > 0) & (after < before)
        d["visible"] &= ~gone
        d["truncated"] |= cut
        d["candidate"] &= ~(gone | cut)
        bb = d["bbox_px"] + np.array([du, dv, du, dv])
        bb[~d["visible"]] = 0
        if cut.any():
            bb[cut] = _bbox_from_mask(omask, ids[cut])
        d["bbox_px"] = bb
        out["history"].append({"op": "shift", "du": du, "dv": dv})
        return out


class DropletDropout:
    """Erase a random fraction of isolated visible drops (main + satellites).

    Eligible: visible instances whose ``elig_dilate_px``-dilated main+satellite
    pixels touch no other instance's main or satellite pixels.  With n eligible
    and p ~ U(p_range), k = round(p*n) clipped to [ceil(lo*n), floor(hi*n)] when
    that interval contains an integer, otherwise k = stochastic rounding of p*n.
    The ``fill_dilate_px``-dilated region (minus other instances' pixels; the
    stain halo extends ~3 px beyond the mask) is replaced by paper texture
    (patches from empty regions of the same scene, mean-matched to the local
    smooth paper colour).  Dropped rows are flagged (see module docstring).
    ``ids``: fixed list of instance ids to drop (for tests; must be eligible).
    """

    def __init__(self, p_range=(0.15, 0.30), elig_dilate_px=2, fill_dilate_px=4,
                 empty_margin_px=15, ids=None):
        self.p_range = p_range
        self.elig = elig_dilate_px
        self.fill = fill_dilate_px
        self.margin = empty_margin_px
        self.ids = ids

    @staticmethod
    def _disk(r):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    def eligible_ids(self, sample):
        mask, sat = sample["mask"], sample["sat_mask"]
        d = sample["drops"]
        ids = d["instance_id"][d["visible"]]
        if len(ids) == 0:
            return np.zeros(0, np.int64), {}
        mx = int(max(ids.max(), mask.max(), sat.max()))
        slm = ndimage.find_objects(mask, max_label=mx)
        sls = ndimage.find_objects(sat, max_label=mx)
        H, W = mask.shape
        pad = max(self.elig, self.fill) + 1
        el, boxes = [], {}
        k = self._disk(self.elig)
        for i in ids:
            ss = [s for s in (slm[i - 1], sls[i - 1]) if s is not None]
            if not ss:
                continue
            y0 = max(min(s[0].start for s in ss) - pad, 0)
            y1 = min(max(s[0].stop for s in ss) + pad, H)
            x0 = max(min(s[1].start for s in ss) - pad, 0)
            x1 = min(max(s[1].stop for s in ss) + pad, W)
            m, s_ = mask[y0:y1, x0:x1], sat[y0:y1, x0:x1]
            own = (m == i) | (s_ == i)
            other = ((m > 0) & (m != i)) | ((s_ > 0) & (s_ != i))
            dil = cv2.dilate(own.astype(np.uint8), k) > 0
            boxes[int(i)] = (y0, y1, x0, x1)
            if not (dil & other).any():
                el.append(int(i))
        return np.array(el, np.int64), boxes

    def choose_k(self, n, rng):
        lo, hi = self.p_range
        p = rng.uniform(lo, hi)
        a, b = math.ceil(lo * n - 1e-9), math.floor(hi * n + 1e-9)
        if a <= b:
            return int(np.clip(round(p * n), a, b))
        x = p * n
        return int(math.floor(x) + (rng.random() < x - math.floor(x)))

    def __call__(self, sample, rng):
        out = _copy_sample(sample)
        el, boxes = self.eligible_ids(sample)
        if self.ids is not None:
            chosen = np.array(self.ids, np.int64)
            assert np.isin(chosen, el).all(), "requested ids are not eligible"
        else:
            k = self.choose_k(len(el), rng)
            chosen = rng.choice(el, size=k, replace=False) if k > 0 else np.zeros(0, np.int64)
        out["history"].append({"op": "dropout", "ids": [int(i) for i in chosen],
                               "n_eligible": int(len(el))})
        if len(chosen) == 0:
            return out
        img, mask, sat = sample["image"], sample["mask"], sample["sat_mask"]
        empty = empty_map(mask, sat, self.margin)
        sampler = _TextureSampler(img, empty, rng)
        field = _MeanField(img, empty)
        oimg, omask, osat = img.copy(), mask.copy(), sat.copy()
        kf = self._disk(self.fill)
        for i in chosen:
            y0, y1, x0, x1 = boxes[int(i)]
            m, s_ = omask[y0:y1, x0:x1], osat[y0:y1, x0:x1]
            own = (m == i) | (s_ == i)
            other = ((m > 0) & (m != i)) | ((s_ > 0) & (s_ != i))
            reg = (cv2.dilate(own.astype(np.uint8), kf) > 0) & ~other
            patch = _synth_rect(sampler, field, y0, y1, x0, x1)
            oimg[y0:y1, x0:x1][reg] = patch[reg]
            m[own & (m == i)] = 0
            s_[own & (s_ == i)] = 0
        out["image"], out["mask"], out["sat_mask"] = oimg, omask, osat
        d = out["drops"]
        sel = np.isin(d["instance_id"], chosen)
        d["visible"][sel] = False
        d["candidate"][sel] = False
        d["dropped"][sel] = True
        d["bbox_px"][sel] = 0
        return out


class RandomApply:
    def __init__(self, t, p=0.5):
        self.t, self.p = t, p

    def __call__(self, sample, rng):
        return self.t(sample, rng) if rng.random() < self.p else sample


class Compose:
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, sample, rng):
        for t in self.transforms:
            sample = t(sample, rng)
        return sample


def default_train_augment(p_d4=1.0, shift_max_px=200, dropout_p=0.5,
                          dropout_range=(0.15, 0.30)):
    """Dropout (prob dropout_p) -> random D4 (prob p_d4) -> random integer shift."""
    return Compose([
        RandomApply(DropletDropout(p_range=dropout_range), dropout_p),
        RandomApply(D4(), p_d4),
        RandomShiftPad(shift_max_px),
    ])
