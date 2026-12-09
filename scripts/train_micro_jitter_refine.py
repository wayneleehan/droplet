"""Step 3B Task 2: fine-tune the Step 3A ConvNeXt-S MicroPhysicsEncoder for crop-centre jitter
robustness + centre-refinement head + validity head (model: scripts/models/micro_encoder.py).

Stages
------
prep   : cache/step3b/pages_pad{P}.npy = every scene padded by P px of synthesized paper texture
         (scene_augment _TextureSampler + _MeanField, as Step 3A), so a rotation window of WIN px
         can be cut around ANY crop centre (jittered GT, negatives) on the fly; flat paper colour
         per scene (median of empty-paper pixels, empty_map margin 15); negative anchors
         (satellite CC centroids, truncated / non-candidate drop centres, overlapping-pair
         midpoints, empty-paper points), all >= 2.5 mm from every candidate centre.
train  : per fold, init from runs/step3a/convnext_small/fold{k}/final.pt (same fold), fine-tune,
         final-epoch weights -> runs/step3b/micro_refine/fold{k}/final.pt, then evaluate on the
         fold's val scenes (refined vs Step 3A weights) and aggregate all finished folds.
report : aggregate finished folds only.
bench  : training memory / speed check.

Geometry (all from one affine, so image / direction / delta are always consistent)
--------
Reference point g (GT centre, page pixel index coords u right, v down; u = 10x - 0.5,
v = 2970 - 10y - 0.5), crop centre q = g + j (j = jitter, image px).  A WIN window centred on
round(q) is cut from the padded page; M = crop_affine(q - win0, C, phi, hflip) (Step 3A: rotation
by phi CCW as displayed about q, then optional h-flip); the true centre lands at M g, so the target
delta = (M g - (C-1)/2) converted to the mm frame: (du / 10, -dv / 10).  With no flip this equals
R(phi) (-j) in the mm frame (y up).  theta' = rotate_theta(theta, phi, hflip) as in Step 3A.

Sampling per epoch: all train candidates as positives (jitter N(0, sigma) per axis clipped to
+-clip px, zero jitter with p = zero_frac) + negatives = neg_frac of all samples, cycling over 5
types: sat, trunc, mid, gtjit (GT + 2.5..5 mm, re-drawn each time, >= 2.5 mm from every candidate),
empty.  Off-page window pixels: flat paper colour (+-3 levels) with p = flat_p, synthesized texture
otherwise.

Loss = Step 3A loss (positives) + w_ctr * SmoothL1(beta 0.05 mm, delta_mm) (positives)
       + w_val * BCE(valid_logit) (all).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from scene_augment import _MeanField, _synth_rect, _TextureSampler, empty_map, load_scene  # noqa: E402
from train_micro_encoder import (compute_loss, crop_affine, rotate_theta, subset_metrics,  # noqa: E402
                                 targets_raw, worker_init, wrap_deg)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from models.micro_encoder import MicroPhysicsEncoder, roi_crops  # noqa: E402

CACHE = REPO / "cache/step3b"
META3A = REPO / "cache/step3a/meta.csv"
SPLITS = REPO / "data/meta/splits_5fold.json"
RUN3A = REPO / "runs/step3a/convnext_small"
RUNS = REPO / "runs/step3b/micro_refine"
RES = REPO / "results/step3b/micro_refine"
IMG_H, IMG_W = 2970, 2100
P_PAD = 448
WIN = 704
CROP = 448
NEG_TYPES = ["sat", "trunc", "mid", "gtjit", "empty"]
MIN_NEG_DIST_PX = 25.0
log = logging.getLogger("refine")


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
def page_crop(page_pad, g_uv, j_uv, C=CROP, phi=0.0, hflip=False, flat_rgb=None, P=P_PAD, win=WIN,
              H=IMG_H, W=IMG_W, interp=cv2.INTER_LINEAR):
    """Crop of side C centred at q = g + j (page index coords) rotated by phi / flipped.
    Returns crop (C,C,3) uint8 and the delta (mm frame, y up) from the crop centre to g."""
    qu, qv = g_uv[0] + j_uv[0], g_uv[1] + j_uv[1]
    ix, iy = int(round(qu)), int(round(qv))
    x0, y0 = ix - win // 2, iy - win // 2
    assert x0 + P >= 0 and y0 + P >= 0 and x0 + win <= W + P and y0 + win <= H + P, (qu, qv)
    w = np.asarray(page_pad[y0 + P:y0 + P + win, x0 + P:x0 + P + win])
    if flat_rgb is not None and (x0 < 0 or y0 < 0 or x0 + win > W or y0 + win > H):
        w = w.copy()
        fl = np.asarray(flat_rgb, np.uint8)
        if y0 < 0:
            w[:-y0] = fl
        if y0 + win > H:
            w[H - y0:] = fl
        if x0 < 0:
            w[:, :-x0] = fl
        if x0 + win > W:
            w[:, W - x0:] = fl
    M = crop_affine(qu - x0, qv - y0, C, phi, hflip)
    crop = cv2.warpAffine(w, M, (C, C), flags=interp, borderMode=cv2.BORDER_REFLECT_101)
    gc = M @ np.array([g_uv[0] - x0, g_uv[1] - y0, 1.0])
    c = (C - 1) / 2.0
    return crop, np.array([(gc[0] - c) / 10.0, -(gc[1] - c) / 10.0])


def sample_jitter(rng, sigma, clip, zero_frac):
    if rng.random() < zero_frac or sigma <= 0:
        return np.zeros(2)
    return np.clip(rng.normal(0.0, sigma, 2), -clip, clip)


# ----------------------------------------------------------------------------
# prep
# ----------------------------------------------------------------------------
def _prep_scene(si, pages, cand_uv):
    s = load_scene(si)
    img, m, sm, d = s["image"], s["mask"], s["sat_mask"], s["drops"]
    H, W = m.shape
    P = P_PAD
    emp = empty_map(m, sm, 15)
    flat = np.median(img[emp], 0)
    sampler = _TextureSampler(img, emp, np.random.default_rng(5000 + si))
    field = _MeanField(img, emp)
    pad = _synth_rect(sampler, field, -P, H + P, -P, W + P)
    pad[P:P + H, P:P + W] = img
    pages[si] = pad
    rng = np.random.default_rng(7000 + si)
    cu = cand_uv[si]

    def far(u, v):
        return len(cu) == 0 or np.hypot(cu[:, 0] - u, cu[:, 1] - v).min() >= MIN_NEG_DIST_PX

    def on_page(u, v, tol=30):
        return -tol <= u <= W - 1 + tol and -tol <= v <= H - 1 + tol

    rows = []
    # (a) satellite connected components
    n, lab, st, cen = cv2.connectedComponentsWithStats((sm > 0).astype(np.uint8), connectivity=8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= 3 and far(*cen[k]):
            rows.append(("sat", si, cen[k, 0], cen[k, 1]))
    # (b) truncated / non-candidate drops
    for k in np.nonzero(~d["candidate"])[0]:
        u, v = 10 * d["center_mm"][k, 0] - 0.5, H - 10 * d["center_mm"][k, 1] - 0.5
        if on_page(u, v) and far(u, v):
            rows.append(("trunc", si, u, v))
    # (c) midpoints of overlapping (touching) candidate pairs
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cids = d["instance_id"][d["candidate"]]
    cmm = d["center_mm"][d["candidate"]]
    cset = set(int(c) for c in cids)
    pairs = set()
    for a, iid in enumerate(cids):
        ys, xs = np.nonzero(m == iid)
        if len(ys) == 0:
            continue
        y0, y1, x0, x1 = max(ys.min() - 3, 0), min(ys.max() + 4, H), max(xs.min() - 3, 0), min(xs.max() + 4, W)
        loc = m[y0:y1, x0:x1]
        dil = cv2.dilate((loc == iid).astype(np.uint8), ker) > 0
        for o in np.unique(loc[dil]):
            if o > 0 and o != iid and int(o) in cset:
                pairs.add((min(int(iid), int(o)), max(int(iid), int(o))))
    idx = {int(c): a for a, c in enumerate(cids)}
    for i1, i2 in sorted(pairs):
        mid = (cmm[idx[i1]] + cmm[idx[i2]]) / 2
        u, v = 10 * mid[0] - 0.5, H - 10 * mid[1] - 0.5
        if far(u, v):
            rows.append(("mid", si, u, v))
    # (e) empty paper: centre with no mask / satellite pixel within 3 mm
    emp30 = empty_map(m, sm, 30)
    ys, xs = np.nonzero(emp30[::4, ::4])
    pick = rng.choice(len(ys), size=min(200, len(ys)), replace=False)
    for k in pick:
        u, v = xs[k] * 4 + rng.uniform(0, 3), ys[k] * 4 + rng.uniform(0, 3)
        if far(u, v):
            rows.append(("empty", si, u, v))
    return si, flat, rows, len(pairs)


def prep(a):
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = pd.read_csv(META3A)
    cand_uv = {si: g[["cu_page", "cv_page"]].values for si, g in meta.groupby("scene_index")}
    for si in range(96):
        cand_uv.setdefault(si, np.zeros((0, 2)))
    pages = np.lib.format.open_memmap(CACHE / f"pages_pad{P_PAD}.npy", mode="w+", dtype=np.uint8,
                                      shape=(96, IMG_H + 2 * P_PAD, IMG_W + 2 * P_PAD, 3))
    flats = np.zeros((96, 3))
    rows, npairs = [], 0
    with ThreadPoolExecutor(a.threads) as ex:
        for si, flat, rr, npr in ex.map(lambda s: _prep_scene(s, pages, cand_uv), range(96)):
            flats[si] = flat
            rows += rr
            npairs += npr
    pages.flush()
    anc = pd.DataFrame(rows, columns=["type", "scene_index", "u", "v"])
    anc.to_csv(CACHE / "neg_anchors.csv", index=False)
    info = {"P": P_PAD, "win": WIN, "crop": CROP, "flat_rgb": flats.tolist(), "n_overlap_pairs": npairs,
            "n_anchors": anc.type.value_counts().to_dict(), "min_neg_dist_px": MIN_NEG_DIST_PX}
    (CACHE / "prep.json").write_text(json.dumps(info, indent=1))
    log.info(f"prep done {time.time() - t0:.0f}s: anchors {info['n_anchors']}, overlapping pairs {npairs}")


def load_prep():
    info = json.loads((CACHE / "prep.json").read_text())
    return info, pd.read_csv(META3A), pd.read_csv(CACHE / "neg_anchors.csv")


# ----------------------------------------------------------------------------
# dataset
# ----------------------------------------------------------------------------
class JitterDS(Dataset):
    """target vector: [cos, sin, 6 Step-3A regs, dx_mm, dy_mm, valid, neg_type_idx]"""

    def __init__(self, info, meta, pos_rows, anchors, scenes, a):
        self.path = CACHE / f"pages_pad{P_PAD}.npy"
        self.pos = np.asarray(pos_rows)
        self.g = meta[["cu_page", "cv_page"]].values
        self.sc = meta.scene_index.values
        self.theta = meta.direction_deg.values
        self.reg = targets_raw(meta)
        self.flat = np.asarray(info["flat_rgb"])
        self.cand = {si: g[["cu_page", "cv_page"]].values for si, g in meta.groupby("scene_index")}
        anc = anchors[anchors.scene_index.isin(scenes)]
        self.anc = {t: anc[anc.type == t][["scene_index", "u", "v"]].values for t in NEG_TYPES}
        self.types = [t for t in NEG_TYPES if t == "gtjit" or len(self.anc[t])]
        self.a = a
        self.n_neg = int(round(a.neg_frac / (1 - a.neg_frac) * len(self.pos)))
        self.pages = None
        self.rng = None

    def __len__(self):
        return len(self.pos) + self.n_neg

    def _far(self, si, u, v):
        c = self.cand[si]
        return np.hypot(c[:, 0] - u, c[:, 1] - v).min() >= MIN_NEG_DIST_PX

    def __getitem__(self, i):
        if self.pages is None:
            self.pages = np.load(self.path, mmap_mode="r")
            self.rng = np.random.default_rng(torch.initial_seed() % (2 ** 63))
        rng, a = self.rng, self.a
        tgt = np.zeros(13, np.float32)
        if i < len(self.pos):
            r = self.pos[i]
            si, g = self.sc[r], self.g[r]
            j = sample_jitter(rng, a.sigma, a.clip, a.zero_frac)
            tgt[10], tgt[11] = 1.0, -1
        else:
            t = self.types[(i - len(self.pos)) % len(self.types)]
            tgt[11] = NEG_TYPES.index(t)
            if t == "gtjit":
                for _ in range(20):
                    r = self.pos[rng.integers(len(self.pos))]
                    si = self.sc[r]
                    ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(25.0, 50.0)
                    g = self.g[r] + rad * np.array([np.cos(ang), np.sin(ang)])
                    if self._far(si, *g):
                        break
                j = np.zeros(2)
            else:
                si, u, v = self.anc[t][rng.integers(len(self.anc[t]))]
                si, g = int(si), np.array([u, v])
                j = np.clip(rng.normal(0, 4.0, 2), -8, 8)
                if not self._far(si, *(g + j)):
                    j = np.zeros(2)
        phi = float(rng.uniform(0.0, 360.0))
        fl = bool(rng.random() < a.hflip_p)
        flat = None
        if rng.random() < a.flat_p:
            flat = np.clip(np.rint(self.flat[si] + rng.uniform(-3, 3, 3)), 0, 255)
        crop, dmm = page_crop(self.pages[si], g, j, CROP, phi, fl, flat)
        if tgt[10] > 0:
            th = math.radians(float(rotate_theta(self.theta[r], phi, fl)))
            tgt[0], tgt[1] = math.cos(th), math.sin(th)
            tgt[2:8] = self.reg[r]
            tgt[8:10] = dmm
        else:
            tgt[2:8] = self.reg[self.pos[0]]   # finite placeholder, masked out of the loss
        tgt[12] = si
        return torch.from_numpy(crop).permute(2, 0, 1).contiguous(), torch.from_numpy(tgt)


def to_input01(x_u8, jitter=False):
    x = x_u8.float() / 255.0
    if jitter:
        B = x.shape[0]
        c = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.9, 1.1)
        b = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.04, 0.04)
        m = x.mean((1, 2, 3), keepdim=True)
        x = ((x - m) * c + m + b).clamp(0, 1)
    return x.contiguous(memory_format=torch.channels_last)


def loss_fn(model, x, t, mu, sd, a):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        e, raw, delta, vlog = model.forward_raw(x)
    raw, delta, vlog = raw.float(), delta.float(), vlog.float()
    pos = t[:, 10] > 0.5
    parts = {}
    l_val = F.binary_cross_entropy_with_logits(vlog, t[:, 10])
    loss = a.w_val * l_val
    parts["bce"] = l_val.item()
    if pos.any():
        l3a, p3a = compute_loss(raw[pos], t[pos][:, :8], mu, sd)
        dp = 3.0 * torch.tanh(delta[pos] / 3.0)
        l_ctr = F.smooth_l1_loss(dp, t[pos][:, 8:10], beta=0.05)
        loss = loss + l3a + a.w_ctr * l_ctr
        parts.update(p3a)
        parts["ctr"] = l_ctr.item()
        parts["ctr_err_mm"] = (dp - t[pos][:, 8:10]).norm(dim=1).mean().item()
    return loss, parts


# ----------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------
def out_to_df(o):
    u = o["unit_dir"]
    return {"pred_direction_deg": wrap_deg(np.degrees(np.arctan2(u[:, 1], u[:, 0]))),
            "pred_log_var": o["log_var"], "pred_impact_angle_deg": o["alpha_deg"],
            "pred_width_mm": np.exp(o["log_W"]), "pred_length_mm": np.exp(o["log_L"]),
            "pred_tail_length_mm": np.expm1(o["log1p_tail"]), "pred_spine_count": np.expm1(o["log1p_spine"]),
            "pred_satellite_count": np.expm1(o["log1p_sat"]),
            "pred_dx_mm": o["center_delta_mm"][:, 0], "pred_dy_mm": o["center_delta_mm"][:, 1],
            "valid_prob": 1 / (1 + np.exp(-o["valid_logit"]))}


@torch.no_grad()
def run_model(model, crops, tta=False, bs=32):
    model.eval()
    acc = {}
    for i in range(0, len(crops), bs):
        xb = (crops[i:i + bs].cuda().float() / 255.0).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model.predict_tta(xb) if tta else model(xb)
        for k, v in o.items():
            acc.setdefault(k, []).append(v.float().cpu())
    return {k: torch.cat(v).numpy() for k, v in acc.items()}


def scene_crops(si, centers_uv, flat_rgb):
    """roi_align crops (the downstream inference path) from the full-res page, flat off-page fill."""
    img = load_scene(si)["image"]
    t = torch.from_numpy(img).cuda().permute(2, 0, 1).float() / 255.0
    cen = torch.as_tensor(np.asarray(centers_uv) + 0.5, dtype=torch.float32)   # index -> continuous px
    out = (roi_crops(t, cen, CROP, torch.as_tensor(flat_rgb) / 255.0) * 255.0).round().to(torch.uint8).cpu()
    del t
    return out


def eval_fold(fold, model_ref, model_3a, info, meta, anchors, a):
    sp = json.loads(SPLITS.read_text())["folds"][str(fold)]
    va_sc = sorted(sp["val"])
    va = np.nonzero(meta.scene_index.isin(va_sc).values)[0]
    flat = np.asarray(info["flat_rgb"])
    g = meta[["cu_page", "cv_page"]].values
    base = meta.iloc[va][["scene_index", "drop_id", "instance_id", "center_mm_x", "center_mm_y"]].copy()
    base.insert(0, "fold", fold)
    base["gt_direction_deg"] = meta.direction_deg.values[va]
    for k in ["impact_angle_deg", "width_mm", "length_mm", "tail_length_mm", "spine_count", "satellite_count"]:
        base["gt_" + k] = meta[k].values[va]
    base["overlap"] = meta.overlap.values[va]
    base["crop_clipped_satellite"] = meta.crop_clipped_satellite.values[va]
    preds = []
    for sig in (0, 4, 8, 12):
        rng = np.random.default_rng(1000 * fold + sig)
        j = np.clip(rng.normal(0, sig, (len(va), 2)), -3 * sig, 3 * sig) if sig else np.zeros((len(va), 2))
        q = g[va] + j
        crops = torch.cat([scene_crops(si, q[meta.scene_index.values[va] == si], flat[si]) for si in va_sc])
        # crops are concatenated in scene order == va order (meta sorted by scene, drop)
        jit_mm = np.stack([j[:, 0] / 10, -j[:, 1] / 10], 1)
        for mname, model in (("refined", model_ref), ("step3a", model_3a)):
            for tta in (False, True):
                df = base.copy()
                df["model"], df["jitter_sigma_px"], df["tta"] = mname, sig, tta
                df["jit_dx_mm"], df["jit_dy_mm"] = jit_mm[:, 0], jit_mm[:, 1]
                o = run_model(model, crops, tta)
                for k, v in out_to_df(o).items():
                    df[k] = v
                preds.append(df)
        del crops
    preds = pd.concat(preds, ignore_index=True)
    # ---- validity negatives on val scenes (held-out) ----
    rng = np.random.default_rng(99 + fold)
    neg = []
    for t in ["sat", "trunc", "mid", "empty"]:
        s = anchors[(anchors.type == t) & anchors.scene_index.isin(va_sc)]
        if t == "empty":
            s = s.groupby("scene_index", group_keys=False).apply(lambda d: d.sample(min(20, len(d)), random_state=fold))
        if t == "sat" and len(s) > 800:
            s = s.sample(800, random_state=fold)
        neg.append(pd.DataFrame({"type": t, "scene_index": s.scene_index.values, "u": s.u.values, "v": s.v.values}))
    cand = {si: gg[["cu_page", "cv_page"]].values for si, gg in meta.groupby("scene_index")}
    rows = []
    for r in va:
        si = meta.scene_index.values[r]
        for _ in range(50):
            ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(25, 50)
            p = g[r] + rad * np.array([np.cos(ang), np.sin(ang)])
            if np.hypot(*(cand[si] - p).T).min() >= MIN_NEG_DIST_PX:
                rows.append(("gtjit", si, p[0], p[1]))
                break
    neg.append(pd.DataFrame(rows, columns=["type", "scene_index", "u", "v"]))
    jp = np.clip(rng.normal(0, 8, (len(va), 2)), -20, 20)
    pos = pd.DataFrame({"type": "pos_j8", "scene_index": meta.scene_index.values[va], "u": g[va, 0] + jp[:, 0],
                        "v": g[va, 1] + jp[:, 1]})
    vd = pd.concat([pos] + neg, ignore_index=True).sort_values("scene_index", kind="stable").reset_index(drop=True)
    crops = torch.cat([scene_crops(si, d[["u", "v"]].values, flat[si]) for si, d in vd.groupby("scene_index")])
    o = run_model(model_ref, crops, False)
    vd["valid_prob"] = 1 / (1 + np.exp(-o["valid_logit"]))
    vd["fold"] = fold
    return preds, vd


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def centre_err(df, after):
    dx, dy = df.jit_dx_mm.values, df.jit_dy_mm.values
    if after:
        dx, dy = dx + df.pred_dx_mm.values, dy + df.pred_dy_mm.values
    return np.hypot(dx, dy)


def cond_metrics(df):
    m = subset_metrics(df)
    keep = ["n", "dir_axial_mean", "dir_axial_median", "flip_rate", "alpha_mae", "width_relerr_median_pct",
            "length_relerr_median_pct", "tail_relerr_median_pct", "dir_full_mean"]
    m = {k: m[k] for k in keep}
    eb, ea = centre_err(df, False), centre_err(df, True)
    m.update({"ctr_err_before_mean_mm": float(eb.mean()), "ctr_err_before_median_mm": float(np.median(eb)),
              "ctr_err_after_mean_mm": float(ea.mean()), "ctr_err_after_median_mm": float(np.median(ea)),
              "ctr_err_after_p95_mm": float(np.percentile(ea, 95))})
    return m


def aggregate():
    folds = sorted(int(p.name[4:]) for p in RUNS.glob("fold*") if (p / "eval_preds.pkl").exists())
    if not folds:
        return None
    RES.mkdir(parents=True, exist_ok=True)
    P = pd.concat([pd.read_pickle(RUNS / f"fold{k}/eval_preds.pkl") for k in folds], ignore_index=True)
    V = pd.concat([pd.read_pickle(RUNS / f"fold{k}/eval_valid.pkl") for k in folds], ignore_index=True)
    res = {"folds": folds, "conditions": {}}
    for (mn, sig, tta), d in P.groupby(["model", "jitter_sigma_px", "tta"]):
        res["conditions"][f"{mn}|j{sig}|{'tta' if tta else 'notta'}"] = cond_metrics(d)
    # OOF csv at GT centres (refined, no-TTA)
    d0 = P[(P.model == "refined") & (P.jitter_sigma_px == 0) & (~P.tta)].sort_values(["scene_index", "drop_id"])
    cols = ["fold", "scene_index", "drop_id", "instance_id", "center_mm_x", "center_mm_y", "gt_direction_deg",
            "pred_direction_deg", "pred_log_var"]
    for k in ["impact_angle_deg", "width_mm", "length_mm", "tail_length_mm", "spine_count", "satellite_count"]:
        cols += ["gt_" + k, "pred_" + k]
    cols += ["overlap", "crop_clipped_satellite", "pred_dx_mm", "pred_dy_mm", "valid_prob"]
    d0[cols].to_csv(RES / "oof_drop_preds_gtcentre.csv", index=False)
    # validity: positives = GT + N(0,8) clipped 20 px; also exact GT centres (refined no-TTA j0)
    pj = V[V.type == "pos_j8"].valid_prob.values
    p0 = d0.valid_prob.values
    vres = {}
    for t in NEG_TYPES:
        nv = V[V.type == t].valid_prob.values
        vres[t] = {"n": int(len(nv)), "auc_vs_pos_j8": auc(pj, nv), "auc_vs_pos_j0": auc(p0, nv),
                   "reject_rate_at_0.5": float((nv < 0.5).mean()) if len(nv) else float("nan")}
    nall = V[V.type != "pos_j8"].valid_prob.values
    tp, fn, fp = (pj >= 0.5).sum(), (pj < 0.5).sum(), (nall >= 0.5).sum()
    vres["all"] = {"n_pos": int(len(pj)), "n_neg": int(len(nall)), "auc_vs_pos_j8": auc(pj, nall),
                   "precision_at_0.5": float(tp / max(tp + fp, 1)), "recall_at_0.5": float(tp / max(tp + fn, 1)),
                   "recall_at_0.5_gt_exact": float((p0 >= 0.5).mean())}
    res["validity"] = vres
    infos = {k: json.loads((RUNS / f"fold{k}/info.json").read_text()) for k in folds}
    res["fold_info"] = infos
    res["total_train_min"] = sum(v["train_s"] for v in infos.values()) / 60
    res["throughput"] = next((v["throughput"] for v in infos.values() if v.get("throughput")), {})
    (RES / "metrics.json").write_text(json.dumps(res, indent=1))
    write_md(res)
    return res


def write_md(res):
    L = [f"# Step 3B micro_refine — folds {res['folds']}",
         f"Total train time {res['total_train_min']:.1f} min; inference throughput {res['throughput']}; train args "
         f"{next(iter(res['fold_info'].values())).get('args_short', '')}",
         "Crops: roi_align from full-res page, flat paper fill off-page (downstream inference path). Jitter per axis "
         "N(0, σ) px clipped to ±3σ (seeded); centre error = |crop centre (+ predicted delta) − GT| in mm.",
         "\n## Per-drop metrics vs crop-centre jitter\n",
         "| model | TTA | σ px | n | axial mean ° | axial med ° | flip % | α MAE ° | W rel% med | L rel% med | "
         "tail rel% med | ctr err before mean/med mm | ctr err after mean/med/p95 mm |", "|" + "---|" * 13]
    for tta in ("notta", "tta"):
        for mn in ("step3a", "refined"):
            for sig in (0, 4, 8, 12):
                m = res["conditions"].get(f"{mn}|j{sig}|{tta}")
                if m is None:
                    continue
                after = (f"{m['ctr_err_after_mean_mm']:.3f} / {m['ctr_err_after_median_mm']:.3f} / "
                         f"{m['ctr_err_after_p95_mm']:.3f}") if mn == "refined" else "—"
                L.append(f"| {mn} | {tta} | {sig} | {m['n']} | {m['dir_axial_mean']:.2f} | {m['dir_axial_median']:.2f} | "
                         f"{m['flip_rate'] * 100:.2f} | {m['alpha_mae']:.2f} | {m['width_relerr_median_pct']:.2f} | "
                         f"{m['length_relerr_median_pct']:.2f} | {m['tail_relerr_median_pct']:.2f} | "
                         f"{m['ctr_err_before_mean_mm']:.3f} / {m['ctr_err_before_median_mm']:.3f} | {after} |")
    L += ["\n## Validity head (refined, no-TTA, held-out val-scene negatives)\n",
          "| negative type | n | AUC vs pos (GT+N(0,8px)) | AUC vs pos (exact GT) | reject rate @0.5 |", "|---|---|---|---|---|"]
    for t in NEG_TYPES:
        v = res["validity"][t]
        L.append(f"| {t} | {v['n']} | {v['auc_vs_pos_j8']:.4f} | {v['auc_vs_pos_j0']:.4f} | {v['reject_rate_at_0.5']:.3f} |")
    v = res["validity"]["all"]
    L.append(f"\nAll negatives pooled: AUC {v['auc_vs_pos_j8']:.4f}; precision@0.5 {v['precision_at_0.5']:.4f}, "
             f"recall@0.5 {v['recall_at_0.5']:.4f} (n_pos {v['n_pos']}, n_neg {v['n_neg']}); recall at exact GT "
             f"{v['recall_at_0.5_gt_exact']:.4f}")
    (RES / "metrics.md").write_text("\n".join(L) + "\n")


@torch.no_grad()
def throughput(model, bs=32, n_iter=30):
    model.eval()
    x = torch.rand(bs, 3, CROP, CROP, device="cuda").contiguous(memory_format=torch.channels_last)
    for _ in range(5):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()
    return {"crops_per_s_bs32_bf16": bs * n_iter / (time.perf_counter() - t0)}


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def build_model(fold, grad_ckpt=False):
    m = MicroPhysicsEncoder.from_checkpoint(RUN3A / f"fold{fold}/final.pt", grad_ckpt=grad_ckpt)
    return m.cuda().to(memory_format=torch.channels_last)


def run_fold(a, fold, info, meta, anchors):
    sp = json.loads(SPLITS.read_text())["folds"][str(fold)]
    tr_sc, va_sc = set(sp["train"]), set(sp["val"])
    assert not tr_sc & va_sc
    tr = np.nonzero(meta.scene_index.isin(tr_sc).values)[0]
    fdir = RUNS / f"fold{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed * 100 + fold)
    np.random.seed(a.seed * 100 + fold)
    ck3a = torch.load(RUN3A / f"fold{fold}/final.pt", map_location="cpu", weights_only=False)
    reg = targets_raw(meta)
    assert np.allclose(ck3a["mu"], reg[tr].mean(0), atol=1e-4), "Step 3A scalers / fold mismatch"
    mu = torch.tensor(ck3a["mu"], device="cuda")
    sd = torch.tensor(ck3a["sd"], device="cuda")
    model = build_model(fold, a.grad_ckpt)
    ds = JitterDS(info, meta, tr, anchors, tr_sc, a)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers,
                    persistent_workers=True, pin_memory=True, worker_init_fn=worker_init, prefetch_factor=4)
    log.info(f"[fold {fold}] train pos {len(tr)} + neg {ds.n_neg} per epoch (types {ds.types}); "
             f"anchors {{t: len(v) for t, v in ds.anc.items()}} = {({t: len(v) for t, v in ds.anc.items()})}")
    opt = torch.optim.AdamW(model.param_groups(a.lr_backbone, a.lr_head, a.wd))
    steps = (len(dl) // a.accum) * a.epochs
    warm = max(1, int(a.warmup_frac * steps))

    def lr_lambda(st):
        if st < warm:
            return (st + 1) / warm
        p = (st - warm) / max(1, steps - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    t0 = time.time()
    hist = []
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1, a.epochs + 1):
        model.train()
        te, agg, cnt, it = time.time(), {}, {}, 0
        opt.zero_grad(set_to_none=True)
        for x, t in dl:
            x = to_input01(x.cuda(non_blocking=True), jitter=True)
            t = t.cuda(non_blocking=True)
            loss, parts = loss_fn(model, x, t, mu, sd, a)
            (loss / a.accum).backward()
            it += 1
            if it % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
                cnt[k] = cnt.get(k, 0) + 1
        rec = {"epoch": ep, **{k: agg[k] / cnt[k] for k in agg}, "s": time.time() - te}
        hist.append(rec)
        if ep == 1 or ep % 5 == 0 or ep == a.epochs:
            log.info(f"[fold {fold}] ep {ep:3d} " + " ".join(f"{k} {v:.4f}" for k, v in rec.items() if k not in ("epoch", "s"))
                     + f" | {rec['s']:.1f}s lr {opt.param_groups[0]['lr']:.2e} peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    train_s = time.time() - t0
    torch.save(model.checkpoint_dict(fold=fold, epochs=a.epochs, args=vars(a), init=str(RUN3A / f"fold{fold}/final.pt")),
               fdir / "final.pt")
    del dl
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    thr = throughput(model) if fold == a.latency_fold else {}
    model_3a = build_model(fold)
    preds, vd = eval_fold(fold, model, model_3a, info, meta, anchors, a)
    preds.to_pickle(fdir / "eval_preds.pkl")
    vd.to_pickle(fdir / "eval_valid.pkl")
    short = {k: getattr(a, k) for k in ("epochs", "sigma", "clip", "zero_frac", "neg_frac", "flat_p", "lr_backbone",
                                        "lr_head", "batch_size", "accum", "w_ctr", "w_val")}
    info_f = {"fold": fold, "train_s": train_s, "s_per_epoch": float(np.mean([h["s"] for h in hist])),
              "peak_mem_gb": peak, "throughput": thr, "n_train_pos": int(len(tr)), "n_neg_per_epoch": ds.n_neg,
              "args_short": short}
    (fdir / "info.json").write_text(json.dumps(info_f, indent=1))
    (fdir / "history.json").write_text(json.dumps(hist, indent=1))
    for mn in ("step3a", "refined"):
        for sig in (0, 8):
            m = cond_metrics(preds[(preds.model == mn) & (preds.jitter_sigma_px == sig) & ~preds.tta])
            log.info(f"[fold {fold}] {mn} j{sig}: axial {m['dir_axial_mean']:.2f}/{m['dir_axial_median']:.2f} flip "
                     f"{m['flip_rate']:.3f} alpha {m['alpha_mae']:.2f} W {m['width_relerr_median_pct']:.2f}% ctr "
                     f"{m['ctr_err_before_mean_mm']:.3f}->{m['ctr_err_after_mean_mm']:.3f} mm")
    log.info(f"[fold {fold}] done {train_s / 60:.1f} min, peak {peak:.2f} GB, {thr}")
    del model, model_3a, opt
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["prep", "train", "report", "bench"])
    p.add_argument("--folds", default="0")
    p.add_argument("--skip-done", action="store_true")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr-backbone", type=float, default=3e-5)
    p.add_argument("--lr-head", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--sigma", type=float, default=8.0, help="crop-centre jitter sd per axis (px)")
    p.add_argument("--clip", type=float, default=20.0, help="jitter clip per axis (px)")
    p.add_argument("--zero-frac", type=float, default=0.1)
    p.add_argument("--neg-frac", type=float, default=0.2)
    p.add_argument("--flat-p", type=float, default=0.5)
    p.add_argument("--hflip-p", type=float, default=0.5)
    p.add_argument("--w-ctr", type=float, default=1.0)
    p.add_argument("--w-val", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--latency-fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="override run/result subdir name (e.g. micro_refine_s12)")
    a = p.parse_args()
    global RUNS, RES
    if a.out:
        RUNS, RES = REPO / "runs/step3b" / a.out, REPO / "results/step3b" / a.out
    cv2.setNumThreads(1)
    (REPO / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(REPO / "logs/train_micro_jitter_refine.log"),
                                  logging.StreamHandler(sys.stdout)])
    if a.stage == "prep":
        cv2.setNumThreads(2)
        return prep(a)
    assert WIN / 2 >= CROP / math.sqrt(2) + 2
    if a.clip > 20:
        log.warning("jitter clip > 2 mm: positives overlap the 'centred within ~2 mm' validity definition")
    info, meta, anchors = load_prep()
    if a.stage == "bench":
        tr = np.nonzero(meta.scene_index.isin(range(80)).values)[0]
        ds = JitterDS(info, meta, tr, anchors, set(range(80)), a)
        dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers, worker_init_fn=worker_init)
        model = build_model(0, a.grad_ckpt)
        opt = torch.optim.AdamW(model.param_groups(3e-5, 3e-4, 0.05))
        ck = torch.load(RUN3A / "fold0/final.pt", map_location="cpu", weights_only=False)
        mu, sd = torch.tensor(ck["mu"]).cuda(), torch.tensor(ck["sd"]).cuda()
        t0, n = time.time(), 0
        for i, (x, t) in enumerate(dl):
            if i == 3:
                torch.cuda.synchronize()
                t0, n = time.time(), 0
            loss, parts = loss_fn(model, to_input01(x.cuda(), True), t.cuda(), mu, sd, a)
            loss.backward()
            opt.step()
            opt.zero_grad()
            n += len(x)
            if i == 20:
                break
        torch.cuda.synchronize()
        log.info(f"bench bs {a.batch_size} ckpt {a.grad_ckpt}: {n / (time.time() - t0):.1f} img/s, peak "
                 f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB, loss {loss.item():.3f} {parts}")
        return
    if a.stage == "train":
        folds = list(range(5)) if a.folds == "all" else [int(f) for f in a.folds.split(",")]
        log.info(f"args {vars(a)}")
        for k in folds:
            if a.skip_done and (RUNS / f"fold{k}/eval_valid.pkl").exists():
                log.info(f"fold {k} done, skipping")
                continue
            run_fold(a, k, info, meta, anchors)
    res = aggregate()
    if res:
        log.info("\n" + (RES / "metrics.md").read_text())


if __name__ == "__main__":
    main()
