"""Step 3A Task 1: per-drop MicroPhysicsEncoder on native-resolution GT-centred crops.

Stages (subcommands)
--------------------
prep   : measure each candidate drop's extent (main mask U own satellites, relative to the GT
         centre), choose the crop size C (smallest of 256/320/384/448/512 containing main+satellites
         for >= 99 % of drops), and cache one rotation window per drop of side WIN >= C*sqrt(2)+4
         (multiple of 32) to cache/step3a/ (RGB uint8 + a uint8 code mask: 1 own main, 2 own
         satellite, 3 other instance main/satellite).  Window parts outside the page are filled with
         synthetic paper (scene_augment _TextureSampler + _MeanField from that scene's empty paper),
         so the final crop never contains border fill.
train  : train/predict per fold (scene-level folds from data/meta/splits_5fold.json), final-epoch
         weights only, then aggregate all finished folds into OOF csv / embeddings / metrics.
report : re-aggregate finished folds only.

Geometry conventions
--------------------
mm frame: origin bottom-left, x right, y up; direction_deg = atan2(vy, vx) in the mm frame.
Pixel index coordinate of a mm point: u = 10 x - 0.5, v = 2970 - 10 y - 0.5 (pixel i covers
[i, i+1) in continuous px, consistent with the D4 rules of scene_augment).  Image v points down, so
an image-space angle is the negative of a mm-frame angle.
Augmentation rotates the crop by phi CCW *as displayed* (cv2.getRotationMatrix2D(+phi)); CCW on
screen == CCW in the mm y-up frame, so theta' = theta + phi.  Optional horizontal flip afterwards:
theta'' = 180 - theta'.  TTA uses torch.rot90(k, dims=(H,W)) == np.rot90 == CCW by 90k ->
predicted vector is un-rotated by -90k.

Loss (documented weights)
-------------------------
u_hat = v/|v| (mm-frame cos, sin), s = log-variance (clamped to [-10, 6]).
L_dir = 1 - u.u_gt, L_axis = 1 - (u.u_gt)^2, w = cos(alpha_gt) + 0.1
L_dir_unc = mean(w * [exp(-s) (L_dir + 0.5 L_axis) + 0.1 s])                     weight 1.0
+ 0.01 * mean((|v| - 1)^2)                                                        (norm anchor)
SmoothL1(beta 0.5) on train-fold-standardised targets:
  impact angle (pred = sigmoid*90 deg)                                            weight 1.0
  log W, log L, log1p tail, log1p spine_count, log1p satellite_count              weight 0.5 each
No spread_factor head: Task 0 shows spread = W / D0 (D0 == 3 mm) up to a +-5 % render jitter
that is not visible in the image.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from scene_augment import (DEFAULT_ROOT, _MeanField, _synth_rect, _TextureSampler,  # noqa: E402
                           empty_map, load_scene)

CACHE = REPO / "cache/step3a"
SPLITS = REPO / "data/meta/splits_5fold.json"
IMG_H = 2970
PX_PER_MM = 10.0
CROP_CHOICES = (256, 320, 384, 448, 512)
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
DINOV3 = "facebook/dinov3-vits16-pretrain-lvd1689m"
REG_KEYS = ["impact_angle_deg", "log_width", "log_length", "log1p_tail", "log1p_spine", "log1p_sat"]
REG_W = [1.0, 0.5, 0.5, 0.5, 0.5, 0.5]
log = logging.getLogger("micro")


# ----------------------------------------------------------------------------
# geometry helpers (shared with scripts/test_micro_augment.py)
# ----------------------------------------------------------------------------
def wrap_deg(a):
    """Wrap to (-180, 180]."""
    a = np.asarray(a, dtype=np.float64)
    r = np.mod(a + 180.0, 360.0) - 180.0
    return np.where(r == -180.0, 180.0, r)


def mm_to_idx(x_mm, y_mm):
    """mm point -> continuous pixel *index* coordinates (u right, v down)."""
    return PX_PER_MM * np.asarray(x_mm) - 0.5, IMG_H - PX_PER_MM * np.asarray(y_mm) - 0.5


def crop_affine(cu, cv, C, phi_deg=0.0, hflip=False):
    """2x3 affine (src window -> dst crop) rotating by phi CCW as displayed about (cu, cv) and
    placing (cu, cv) at the crop centre ((C-1)/2, (C-1)/2); optional horizontal flip after."""
    M = cv2.getRotationMatrix2D((float(cu), float(cv)), float(phi_deg), 1.0)
    c = (C - 1) / 2.0
    M[0, 2] += c - cu
    M[1, 2] += c - cv
    if hflip:
        F = np.array([[-1.0, 0.0, C - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        M = (F @ np.vstack([M, [0, 0, 1]]))[:2]
    return M


def make_crop(win, cu, cv, C, phi_deg=0.0, hflip=False, interp=cv2.INTER_LINEAR):
    M = crop_affine(cu, cv, C, phi_deg, hflip)
    return cv2.warpAffine(win, M, (C, C), flags=interp, borderMode=cv2.BORDER_REFLECT_101)


def rotate_theta(theta_deg, phi_deg=0.0, hflip=False):
    """mm-frame direction after the crop transform of crop_affine."""
    t = np.asarray(theta_deg, dtype=np.float64) + phi_deg
    if hflip:
        t = 180.0 - t
    return wrap_deg(t)


def axial_err(a, b):
    e = np.abs(wrap_deg(np.asarray(a) - np.asarray(b)))
    return np.minimum(e, 180.0 - e)


def full_err(a, b):
    return np.abs(wrap_deg(np.asarray(a) - np.asarray(b)))


# ----------------------------------------------------------------------------
# prep
# ----------------------------------------------------------------------------
def _scene_drops(si):
    s = load_scene(si)
    d = s["drops"]
    m, sm = s["mask"], s["sat_mask"]
    H, W = m.shape
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # 2-px dilation
    rows = []
    for k in np.nonzero(d["candidate"])[0]:
        iid = int(d["instance_id"][k])
        cu, cv = mm_to_idx(*d["center_mm"][k])
        own = (m == iid) | (sm == iid)
        ys, xs = np.nonzero(own)
        ym, xm = np.nonzero(m == iid)
        y0, y1 = max(ys.min() - 4, 0), min(ys.max() + 5, H)
        x0, x1 = max(xs.min() - 4, 0), min(xs.max() + 5, W)
        loc = own[y0:y1, x0:x1].astype(np.uint8)
        dil = cv2.dilate(loc, ker) > 0
        mm_, ss_ = m[y0:y1, x0:x1], sm[y0:y1, x0:x1]
        other = ((mm_ > 0) & (mm_ != iid)) | ((ss_ > 0) & (ss_ != iid))
        rows.append({
            "scene_index": si, "drop_id": int(d["drop_id"][k]), "instance_id": iid,
            "center_mm_x": d["center_mm"][k, 0], "center_mm_y": d["center_mm"][k, 1],
            "cu_page": cu, "cv_page": cv,
            "direction_deg": d["direction_deg"][k], "impact_angle_deg": d["impact_angle_deg"][k],
            "width_mm": d["width_mm"][k], "length_mm": d["length_mm"][k],
            "tail_length_mm": d["tail_length_mm"][k], "spine_count": int(d["spine_count"][k]),
            "satellite_count": int(d["satellite_count"][k]), "spread_factor": d["spread_factor"][k],
            "main_cheb": float(max(np.abs(xm - cu).max(), np.abs(ym - cv).max())),
            "union_cheb": float(max(np.abs(xs - cu).max(), np.abs(ys - cv).max())),
            "main_rad": float(np.hypot(xm - cu, ym - cv).max()),
            "union_rad": float(np.hypot(xs - cu, ys - cv).max()),
            "overlap": bool((dil & other).any()),
        })
    return rows


def _scene_windows(si, sub, WIN):
    s = load_scene(si)
    img, m, sm = s["image"], s["mask"], s["sat_mask"]
    H, W = m.shape
    sampler = field = None
    wins = np.empty((len(sub), WIN, WIN, 3), np.uint8)
    codes = np.zeros((len(sub), WIN, WIN), np.uint8)
    offs = []
    n_fill = 0
    for j, r in enumerate(sub.itertuples()):
        ix, iy = int(round(r.cu_page)), int(round(r.cv_page))
        x0, y0 = ix - WIN // 2, iy - WIN // 2
        x1, y1 = x0 + WIN, y0 + WIN
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if (sx0, sy0, sx1, sy1) != (x0, y0, x1, y1):
            if sampler is None:
                emp = empty_map(m, sm, 15)
                sampler = _TextureSampler(img, emp, np.random.default_rng(1000 + si))
                field = _MeanField(img, emp)
            wins[j] = _synth_rect(sampler, field, y0, y1, x0, x1)
            n_fill += 1
        wins[j, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
        mm_, ss_ = m[sy0:sy1, sx0:sx1], sm[sy0:sy1, sx0:sx1]
        c = np.zeros(mm_.shape, np.uint8)
        c[(mm_ > 0) | (ss_ > 0)] = 3
        c[ss_ == r.instance_id] = 2
        c[mm_ == r.instance_id] = 1
        codes[j, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = c
        offs.append((r.cu_page - x0, r.cv_page - y0))
    return wins, codes, np.array(offs), n_fill


def prep(a):
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        rows = [r for rr in ex.map(_scene_drops, range(96)) for r in rr]
    meta = pd.DataFrame(rows).sort_values(["scene_index", "drop_id"]).reset_index(drop=True)
    cand = pd.read_csv(Path(DEFAULT_ROOT) / "candidate_index.csv")
    assert len(meta) == len(cand) == 2620, (len(meta), len(cand))
    assert (meta[["scene_index", "drop_id"]].values == cand[["scene_index", "drop_id"]].values).all()
    rep = {"n": len(meta)}
    for k in ["main_cheb", "union_cheb", "main_rad", "union_rad"]:
        rep[k] = {f"p{q}": float(np.percentile(meta[k], q)) for q in (50, 95, 99)} | {"max": float(meta[k].max())}
    # a pixel of index offset d from the centre is inside a C-crop centred at (C-1)/2 iff |d| <= (C-1)/2 (+0.5)
    rep["per_crop"] = {}
    for C in CROP_CHOICES:
        lim = C / 2.0
        rep["per_crop"][C] = {"sat_or_main_clipped": int((meta.union_cheb > lim).sum()),
                              "main_clipped": int((meta.main_cheb > lim).sum()),
                              "frac_full": float((meta.union_cheb <= lim).mean()),
                              "clipped_under_some_rotation": int((meta.union_rad > lim).sum())}
    C = a.crop or next(c for c in CROP_CHOICES if rep["per_crop"][c]["frac_full"] >= 0.99)
    WIN = int(math.ceil((C * math.sqrt(2) + 4) / 32) * 32)
    meta["crop_clipped_satellite"] = meta.union_cheb > C / 2.0
    meta["crop_clipped_main"] = meta.main_cheb > C / 2.0
    rep.update({"crop": C, "win": WIN, "n_overlap": int(meta.overlap.sum()),
                "n_clipped_satellite": int(meta.crop_clipped_satellite.sum()),
                "n_clipped_main": int(meta.crop_clipped_main.sum())})
    log.info(f"extent report: {json.dumps(rep, indent=1)}")

    N = len(meta)
    W_ = np.lib.format.open_memmap(CACHE / f"windows_{WIN}.npy", mode="w+", dtype=np.uint8, shape=(N, WIN, WIN, 3))
    K_ = np.lib.format.open_memmap(CACHE / f"codes_{WIN}.npy", mode="w+", dtype=np.uint8, shape=(N, WIN, WIN))
    offs = np.zeros((N, 2))
    groups = {si: g for si, g in meta.groupby("scene_index")}
    n_fill = 0
    with ThreadPoolExecutor(a.threads) as ex:
        futs = {si: ex.submit(_scene_windows, si, g, WIN) for si, g in groups.items()}
        for si, f in futs.items():
            w, k, o, nf = f.result()
            idx = groups[si].index.values
            W_[idx], K_[idx], offs[idx] = w, k, o
            n_fill += nf
    W_.flush()
    K_.flush()
    meta["cu"], meta["cv"] = offs[:, 0], offs[:, 1]
    rep["n_windows_with_paper_fill"] = n_fill
    meta.to_csv(CACHE / "meta.csv", index=False)
    (CACHE / "prep.json").write_text(json.dumps(rep, indent=1))
    out = REPO / "results/step3a"
    out.mkdir(parents=True, exist_ok=True)
    (out / "crop_extent_report.json").write_text(json.dumps(rep, indent=1))
    log.info(f"prep done in {time.time() - t0:.0f}s: crop {C}, window {WIN}, {n_fill} windows needed paper fill")


def load_cache():
    rep = json.loads((CACHE / "prep.json").read_text())
    meta = pd.read_csv(CACHE / "meta.csv")
    wins = np.load(CACHE / f"windows_{rep['win']}.npy", mmap_mode="r")
    return rep, meta, wins


# ----------------------------------------------------------------------------
# dataset / model  (torch imported lazily so the test can use the helpers cheaply)
# ----------------------------------------------------------------------------
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402


def targets_raw(meta):
    """(N, 6) regression targets in their loss space (before standardisation)."""
    return np.stack([meta.impact_angle_deg.values, np.log(meta.width_mm.values), np.log(meta.length_mm.values),
                     np.log1p(meta.tail_length_mm.values), np.log1p(meta.spine_count.values),
                     np.log1p(meta.satellite_count.values)], 1).astype(np.float32)


class CropDS(Dataset):
    def __init__(self, win_path, meta, rows, C, hflip_p=0.5):
        self.win_path, self.C, self.hflip_p = win_path, C, hflip_p
        self.rows = np.asarray(rows)
        self.cu, self.cv = meta.cu.values, meta.cv.values
        self.theta = meta.direction_deg.values
        self.reg = targets_raw(meta)
        self.win = None
        self.rng = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.win is None:
            self.win = np.load(self.win_path, mmap_mode="r")
            self.rng = np.random.default_rng(torch.initial_seed() % (2 ** 63))
        r = self.rows[i]
        phi = float(self.rng.uniform(0.0, 360.0))
        fl = bool(self.rng.random() < self.hflip_p)
        crop = make_crop(np.asarray(self.win[r]), self.cu[r], self.cv[r], self.C, phi, fl)
        th = math.radians(float(rotate_theta(self.theta[r], phi, fl)))
        tgt = np.concatenate([[math.cos(th), math.sin(th)], self.reg[r]]).astype(np.float32)
        return torch.from_numpy(crop).permute(2, 0, 1).contiguous(), torch.from_numpy(tgt)


def worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def to_input(x_u8, jitter=False):
    x = x_u8.float() / 255.0
    if jitter:   # mild brightness / contrast jitter, per sample
        B = x.shape[0]
        c = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.9, 1.1)
        b = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.04, 0.04)
        m = x.mean((1, 2, 3), keepdim=True)
        x = ((x - m) * c + m + b).clamp(0, 1)
    mean = torch.tensor(IMNET_MEAN, device=x.device).view(1, 3, 1, 1)
    sd = torch.tensor(IMNET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / sd


class MicroPhysicsEncoder(nn.Module):
    """backbone feature map -> concat(GAP, GMP) -> MLP -> 128-d embedding -> heads.
    head outputs: [vx, vy, s, alpha_logit, zW, zL, zTail, zSpine, zSat]"""

    def __init__(self, backbone, emb_dim=128, drop_path=0.1, timm_model="convnext_small.fb_in22k_ft_in1k",
                 grad_ckpt=False):
        super().__init__()
        self.kind = backbone
        if backbone == "convnext_small":
            import timm
            self.bb = timm.create_model(timm_model, pretrained=True, num_classes=0, drop_path_rate=drop_path)
            C = self.bb.num_features
            if grad_ckpt:
                self.bb.set_grad_checkpointing(True)
        elif backbone == "dinov3_s_lora":
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModel
            bb = AutoModel.from_pretrained(DINOV3, dtype=torch.bfloat16, attn_implementation="sdpa")
            cfg = bb.config
            self.n_prefix = 1 + cfg.num_register_tokens
            self.patch = cfg.patch_size
            C = cfg.hidden_size
            for p in bb.parameters():
                p.requires_grad_(False)
            bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            bb = get_peft_model(bb, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGETS))
            for _, p in bb.named_parameters():
                if p.requires_grad:
                    p.data = p.data.float()
            self.bb = bb
        else:
            raise ValueError(backbone)
        self.neck = nn.Sequential(nn.LayerNorm(2 * C), nn.Linear(2 * C, 512), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(512, emb_dim))
        self.head = nn.Sequential(nn.GELU(), nn.Linear(emb_dim, 9))

    def fmap(self, x):
        if self.kind == "convnext_small":
            return self.bb.forward_features(x)
        B, _, H, W = x.shape
        h = self.bb(pixel_values=x.to(torch.bfloat16)).last_hidden_state[:, self.n_prefix:]
        return h.transpose(1, 2).reshape(B, -1, H // self.patch, W // self.patch)

    def forward(self, x):
        f = self.fmap(x).float()
        g = torch.cat([f.mean((-2, -1)), f.amax((-2, -1))], 1)
        e = self.neck(g)
        return e, self.head(e)

    def param_groups(self, lr_bb, lr_head, wd):
        groups = {k: [] for k in ("bd", "bn", "hd", "hn")}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            key = ("h" if n.startswith(("neck.", "head.")) else "b") + ("d" if p.ndim >= 2 else "n")
            groups[key].append(p)
        return [{"params": groups["bd"], "lr": lr_bb, "weight_decay": wd},
                {"params": groups["bn"], "lr": lr_bb, "weight_decay": 0.0},
                {"params": groups["hd"], "lr": lr_head, "weight_decay": wd},
                {"params": groups["hn"], "lr": lr_head, "weight_decay": 0.0}]

    def trainable_state_dict(self):
        if self.kind == "convnext_small":
            return self.state_dict()
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in names}


def compute_loss(out, tgt, mu, sd):
    v = out[:, :2].float()
    nv = v.norm(dim=1)
    u = v / nv.clamp_min(1e-6).unsqueeze(1)
    s = out[:, 2].float().clamp(-10.0, 6.0)
    ugt = tgt[:, :2]
    cosd = (u * ugt).sum(1)
    l_dir, l_ax = 1 - cosd, 1 - cosd ** 2
    w = torch.cos(torch.deg2rad(tgt[:, 2])) + 0.1
    l_unc = (w * (torch.exp(-s) * (l_dir + 0.5 * l_ax) + 0.1 * s)).mean()
    l_norm = 0.01 * ((nv - 1) ** 2).mean()
    pred = out[:, 3:9].float()
    alpha = torch.sigmoid(pred[:, :1]) * 90.0
    zp = torch.cat([(alpha - mu[:1]) / sd[:1], pred[:, 1:]], 1)
    zg = (tgt[:, 2:8] - mu) / sd
    lr = F.smooth_l1_loss(zp, zg, beta=0.5, reduction="none").mean(0)
    l_reg = (lr * torch.tensor(REG_W, device=out.device)).sum()
    parts = {"dir_unc": l_unc.item(), "dir": l_dir.mean().item(), "reg": l_reg.item()}
    return l_unc + l_norm + l_reg, parts


def decode(out, mu, sd):
    """raw head outputs (N, 9) (numpy) -> dict of physical predictions."""
    v = out[:, :2]
    alpha = 90.0 / (1.0 + np.exp(-out[:, 3]))
    reg = out[:, 4:9] * sd[1:] + mu[1:]
    return {"pred_direction_deg": wrap_deg(np.degrees(np.arctan2(v[:, 1], v[:, 0]))),
            "pred_log_var": np.clip(out[:, 2], -10, 6), "pred_impact_angle_deg": alpha,
            "pred_width_mm": np.exp(reg[:, 0]), "pred_length_mm": np.exp(reg[:, 1]),
            "pred_tail_length_mm": np.expm1(reg[:, 2]), "pred_spine_count": np.expm1(reg[:, 3]),
            "pred_satellite_count": np.expm1(reg[:, 4])}


@torch.no_grad()
def predict(model, x_u8, bs=64, tta=False):
    """returns (raw outputs with v unit-normalised (N,9), embeddings of the k=0 view (N,128))."""
    model.eval()
    outs, embs = [], []
    for i in range(0, len(x_u8), bs):
        xb = to_input(x_u8[i:i + bs].cuda(non_blocking=True))
        ks = range(4) if tta else [0]
        acc_u, acc_rest = 0, 0
        for k in ks:
            xk = torch.rot90(xb, k, dims=(2, 3)) if k else xb
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e, o = model(xk)
            o = o.float()
            if k == 0:
                embs.append(e.float().cpu())
            u = o[:, :2] / o[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-6)
            a = -math.pi / 2 * k   # un-rotate CCW 90k
            ur = torch.stack([u[:, 0] * math.cos(a) - u[:, 1] * math.sin(a),
                              u[:, 0] * math.sin(a) + u[:, 1] * math.cos(a)], 1)
            acc_u = acc_u + ur
            acc_rest = acc_rest + o[:, 2:]
        n = len(ks)
        outs.append(torch.cat([acc_u / n, acc_rest / n], 1).cpu())
    return torch.cat(outs).numpy(), torch.cat(embs).numpy()


@torch.no_grad()
def measure_latency(model, x_u8, n_warm=10, n_iter=50):
    model.eval()
    res = {}
    for bs in (1, 64):
        xb = to_input(x_u8[:bs].cuda())
        for _ in range(n_warm):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(xb)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        it = n_iter if bs == 1 else max(10, n_iter // 5)
        for _ in range(it):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(xb)
        torch.cuda.synchronize()
        res[f"ms_per_crop_bs{bs}"] = (time.perf_counter() - t0) * 1000 / (it * bs)
    return res


def val_crops(wins, meta, rows, C):
    return torch.stack([torch.from_numpy(make_crop(np.asarray(wins[r]), meta.cu[r], meta.cv[r], C)).permute(2, 0, 1)
                        for r in rows])


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def run_fold(a, fold, rep, meta, wins):
    sp = json.loads(SPLITS.read_text())["folds"][str(fold)]
    tr_sc, va_sc = set(sp["train"]), set(sp["val"])
    assert not tr_sc & va_sc
    tr = np.nonzero(meta.scene_index.isin(tr_sc).values)[0]
    va = np.nonzero(meta.scene_index.isin(va_sc).values)[0]
    C = rep["crop"]
    fdir = REPO / "runs/step3a" / a.backbone / f"fold{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed * 100 + fold)
    np.random.seed(a.seed * 100 + fold)
    reg = targets_raw(meta)
    mu_np, sd_np = reg[tr].mean(0), reg[tr].std(0)
    mu, sd = torch.tensor(mu_np, device="cuda"), torch.tensor(sd_np, device="cuda")
    log.info(f"[{a.backbone} fold {fold}] train drops {len(tr)} ({len(tr_sc)} scenes) val drops {len(va)} "
             f"({len(va_sc)} scenes); crop {C}")
    ds = CropDS(CACHE / f"windows_{rep['win']}.npy", meta, tr, C, hflip_p=a.hflip_p)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers,
                    persistent_workers=True, pin_memory=True, worker_init_fn=worker_init, prefetch_factor=4)
    model = MicroPhysicsEncoder(a.backbone, drop_path=a.drop_path, grad_ckpt=a.grad_ckpt).cuda()
    if a.backbone == "convnext_small":
        model = model.to(memory_format=torch.channels_last)
    lr_bb = a.lr_backbone if a.lr_backbone else (1e-4 if a.backbone == "convnext_small" else 2e-4)
    opt = torch.optim.AdamW(model.param_groups(lr_bb, a.lr_head, a.wd), betas=(0.9, 0.999))
    steps = len(dl) * a.epochs
    warm = max(1, int(a.warmup_frac * steps))

    def lr_lambda(st):
        if st < warm:
            return (st + 1) / warm
        p = (st - warm) / max(1, steps - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    t0 = time.time()
    hist = []
    for ep in range(1, a.epochs + 1):
        model.train()
        te, tw, agg, n = time.time(), 0.0, {}, 0
        tq = time.time()
        for x, t in dl:
            tw += time.time() - tq
            x = to_input(x.cuda(non_blocking=True), jitter=True)
            if a.backbone == "convnext_small":
                x = x.contiguous(memory_format=torch.channels_last)
            t = t.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, out = model(x)
            loss, parts = compute_loss(out, t, mu, sd)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
            tq = time.time()
        rec = {"epoch": ep, **{k: v / n for k, v in agg.items()}, "s": time.time() - te, "wait_s": tw}
        hist.append(rec)
        if ep == 1 or ep % 5 == 0 or ep == a.epochs:
            log.info(f"[{a.backbone} fold {fold}] ep {ep:3d} dir_unc {rec['dir_unc']:+.4f} dir {rec['dir']:.4f} "
                     f"reg {rec['reg']:.4f} | {rec['s']:.1f}s (wait {tw:.1f}s) lr {opt.param_groups[0]['lr']:.2e}")
    train_s = time.time() - t0
    torch.save({"model": model.trainable_state_dict(), "mu": mu_np, "sd": sd_np, "args": vars(a),
                "fold": fold, "crop": C, "epochs": a.epochs}, fdir / "final.pt")
    del dl
    x_va = val_crops(wins, meta, va, C)
    lat = measure_latency(model, x_va) if fold == a.latency_fold else {}
    base = meta.iloc[va][["scene_index", "drop_id", "instance_id", "center_mm_x", "center_mm_y"]].copy()
    base.insert(0, "fold", fold)
    for tag, tta in (("notta", False), ("tta", True)):
        out, emb = predict(model, x_va, tta=tta)
        df = base.copy()
        df["gt_direction_deg"] = meta.direction_deg.values[va]
        for k, v in decode(out, mu_np, sd_np).items():
            df[k] = v
        for k in ["impact_angle_deg", "width_mm", "length_mm", "tail_length_mm", "spine_count", "satellite_count"]:
            df["gt_" + k] = meta[k].values[va]
        df["overlap"] = meta.overlap.values[va]
        df["crop_clipped_satellite"] = meta.crop_clipped_satellite.values[va]
        df.to_csv(fdir / f"val_preds_{tag}.csv", index=False)
        if tag == "notta":
            np.savez(fdir / "val_emb.npz", scene_index=base.scene_index.values, drop_id=base.drop_id.values, emb=emb)
            m0 = drop_metrics(df)["all"]
    info = {"fold": fold, "train_s": train_s, "s_per_epoch": float(np.mean([h["s"] for h in hist])),
            "latency": lat, "n_train": int(len(tr)), "n_val": int(len(va)), "lr_backbone": lr_bb}
    (fdir / "info.json").write_text(json.dumps(info, indent=1))
    (fdir / "history.json").write_text(json.dumps(hist, indent=1))
    log.info(f"[{a.backbone} fold {fold}] done {train_s / 60:.1f} min | dir axial mean {m0['dir_axial_mean']:.2f} "
             f"med {m0['dir_axial_median']:.2f} flip {m0['flip_rate']:.3f} | alpha MAE {m0['alpha_mae']:.2f} | "
             f"W {m0['width_relerr_median_pct']:.2f}% L {m0['length_relerr_median_pct']:.2f}% | lat {lat}")
    del model, opt
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# metrics / aggregation
# ----------------------------------------------------------------------------
def _pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a, b):
    return _pearson(pd.Series(a).rank().values, pd.Series(b).rank().values)


def subset_metrics(d):
    if len(d) == 0:
        return {"n": 0}
    ef = full_err(d.pred_direction_deg, d.gt_direction_deg)
    ea = np.minimum(ef, 180 - ef)
    m = {"n": int(len(d)), "dir_full_mean": float(ef.mean()), "dir_full_median": float(np.median(ef)),
         "dir_axial_mean": float(ea.mean()), "dir_axial_median": float(np.median(ea)),
         "flip_rate": float((ef > 90).mean()), "frac_axial_lt3": float((ea < 3).mean()),
         "frac_full_lt3": float((ef < 3).mean()),
         "alpha_mae": float(np.abs(d.pred_impact_angle_deg - d.gt_impact_angle_deg).mean())}
    for k, nm in [("width_mm", "width"), ("length_mm", "length"), ("tail_length_mm", "tail")]:
        r = np.abs(d["pred_" + k] - d["gt_" + k]) / d["gt_" + k] * 100
        m[f"{nm}_relerr_median_pct"] = float(r.median())
        m[f"{nm}_relerr_mean_pct"] = float(r.mean())
    for k, nm in [("spine_count", "spine"), ("satellite_count", "sat")]:
        m[f"{nm}_mae"] = float(np.abs(d["pred_" + k] - d["gt_" + k]).mean())
        m[f"{nm}_pearson"] = _pearson(d["pred_" + k], d["gt_" + k])
    m["logvar_vs_logfullerr_pearson"] = _pearson(d.pred_log_var, np.log(ef + 1e-3))
    m["logvar_vs_fullerr_spearman"] = _spearman(d.pred_log_var, ef)
    m["logvar_vs_axialerr_spearman"] = _spearman(d.pred_log_var, ea)
    return m


def drop_metrics(df):
    return {"all": subset_metrics(df), "alpha_lt60": subset_metrics(df[df.gt_impact_angle_deg < 60]),
            "alpha_ge60": subset_metrics(df[df.gt_impact_angle_deg >= 60]),
            "overlap": subset_metrics(df[df.overlap.astype(bool)]),
            "isolated": subset_metrics(df[~df.overlap.astype(bool)])}


ORACLE = {"dir_noise_sd_deg": 3.0, "dir_mean_abs": 3.0 * math.sqrt(2 / math.pi), "dir_median_abs": 3.0 * 0.6745,
          "rel_noise_sd_pct": 5.0, "rel_mean_abs_pct": 5.0 * math.sqrt(2 / math.pi), "rel_median_abs_pct": 5.0 * 0.6745}


def aggregate(backbone, main="tta"):
    rdir = REPO / "runs/step3a" / backbone
    out = REPO / "results/step3a" / backbone
    out.mkdir(parents=True, exist_ok=True)
    folds = sorted(int(p.name[4:]) for p in rdir.glob("fold*") if (p / "val_preds_tta.csv").exists())
    if not folds:
        return None
    res = {"backbone": backbone, "folds": folds, "main_pred": main, "oracle_noise_reference": ORACLE}
    for tag in ("tta", "notta"):
        df = pd.concat([pd.read_csv(rdir / f"fold{k}/val_preds_{tag}.csv") for k in folds], ignore_index=True)
        cols = ["fold", "scene_index", "drop_id", "instance_id", "center_mm_x", "center_mm_y", "gt_direction_deg",
                "pred_direction_deg", "pred_log_var"]
        for k in ["impact_angle_deg", "width_mm", "length_mm", "tail_length_mm", "spine_count", "satellite_count"]:
            cols += ["gt_" + k, "pred_" + k]
        cols += ["overlap", "crop_clipped_satellite"]
        df = df[cols].sort_values(["scene_index", "drop_id"])
        df.to_csv(out / ("oof_drop_preds.csv" if tag == main else f"oof_drop_preds_{tag}.csv"), index=False)
        res[tag] = drop_metrics(df)
        res[tag]["per_fold_axial_mean"] = {int(k): subset_metrics(g)["dir_axial_mean"] for k, g in df.groupby("fold")}
    embs = [np.load(rdir / f"fold{k}/val_emb.npz") for k in folds]
    si = np.concatenate([e["scene_index"] for e in embs])
    di = np.concatenate([e["drop_id"] for e in embs])
    em = np.concatenate([e["emb"] for e in embs])
    o = np.lexsort((di, si))
    np.savez(out / "oof_embeddings.npz", scene_index=si[o], drop_id=di[o], emb=em[o].astype(np.float32))
    infos = {k: json.loads((rdir / f"fold{k}/info.json").read_text()) for k in folds}
    res["fold_info"] = infos
    res["total_train_min"] = sum(v["train_s"] for v in infos.values()) / 60
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    return res


def fmt_table(res, tag):
    rows = []
    for sub in ["all", "alpha_lt60", "alpha_ge60", "isolated", "overlap"]:
        m = res[tag][sub]
        rows.append(f"| {sub} | {m['n']} | {m['dir_full_mean']:.2f} / {m['dir_full_median']:.2f} | "
                    f"{m['dir_axial_mean']:.2f} / {m['dir_axial_median']:.2f} | {m['flip_rate']*100:.1f} | "
                    f"{m['frac_axial_lt3']*100:.1f} | {m['alpha_mae']:.2f} | {m['width_relerr_median_pct']:.2f} / "
                    f"{m['width_relerr_mean_pct']:.2f} | {m['length_relerr_median_pct']:.2f} / {m['length_relerr_mean_pct']:.2f} | "
                    f"{m['tail_relerr_median_pct']:.2f} / {m['tail_relerr_mean_pct']:.2f} | {m['spine_mae']:.2f} ({m['spine_pearson']:.2f}) | "
                    f"{m['sat_mae']:.2f} ({m['sat_pearson']:.2f}) | {m['logvar_vs_fullerr_spearman']:.2f} |")
    head = ("| subset | n | dir full mean/med ° | dir axial mean/med ° | flip % | axial<3° % | α MAE ° | "
            "W rel% med/mean | L rel% med/mean | tail rel% med/mean | spine MAE (r) | sat MAE (r) | ρ(logvar,err) |\n"
            "|" + "---|" * 13)
    return head + "\n" + "\n".join(rows)


def write_md(res):
    out = REPO / "results/step3a" / res["backbone"]
    lat = next((v["latency"] for v in res["fold_info"].values() if v["latency"]), {})
    txt = [f"# MicroPhysicsEncoder `{res['backbone']}` — folds {res['folds']}",
           f"Total train time {res['total_train_min']:.1f} min; latency {lat}",
           f"Oracle-noise reference: direction N(0,3°) -> mean |err| {ORACLE['dir_mean_abs']:.2f}°, median "
           f"{ORACLE['dir_median_abs']:.2f}°; 5 % rel noise -> mean |rel| {ORACLE['rel_mean_abs_pct']:.2f} %, median "
           f"{ORACLE['rel_median_abs_pct']:.2f} %."]
    for tag in ("tta", "notta"):
        txt += [f"\n## {tag}" + (" (main: oof_drop_preds.csv)" if tag == res["main_pred"] else ""), fmt_table(res, tag)]
    (out / "metrics.md").write_text("\n\n".join(txt) + "\n")


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["prep", "train", "report", "bench"])
    p.add_argument("--backbone", default="convnext_small", choices=["convnext_small", "dinov3_s_lora"])
    p.add_argument("--folds", default="0")
    p.add_argument("--skip-done", action="store_true")
    p.add_argument("--crop", type=int, default=None)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr-backbone", type=float, default=None, help="default 1e-4 convnext, 2e-4 LoRA")
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--hflip-p", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--grad-ckpt", action="store_true", help="timm gradient checkpointing (convnext)")
    p.add_argument("--latency-fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    cv2.setNumThreads(1)   # cv2 thread pool in the parent deadlocks forked DataLoader workers
    name = "prep" if a.stage == "prep" else a.backbone
    (REPO / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(REPO / f"logs/train_micro_encoder_{name}.log"),
                                  logging.StreamHandler(sys.stdout)])
    if a.stage == "prep":
        cv2.setNumThreads(4)
        return prep(a)
    rep, meta, wins = load_cache()
    if a.stage == "bench":   # quick throughput / memory check
        ds = CropDS(CACHE / f"windows_{rep['win']}.npy", meta, np.arange(len(meta)), rep["crop"])
        dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers, worker_init_fn=worker_init)
        model = MicroPhysicsEncoder(a.backbone, grad_ckpt=a.grad_ckpt).cuda()
        if a.backbone == "convnext_small":
            model = model.to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.param_groups(1e-4, 1e-3, 0.05))
        reg = targets_raw(meta)
        mu, sd = torch.tensor(reg.mean(0)).cuda(), torch.tensor(reg.std(0)).cuda()
        t0, n = time.time(), 0
        for i, (x, t) in enumerate(dl):
            if i == 3:
                torch.cuda.synchronize()
                t0, n = time.time(), 0
            x = to_input(x.cuda(), True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, out = model(x)
            loss, _ = compute_loss(out, t.cuda(), mu, sd)
            opt.zero_grad()
            loss.backward()
            opt.step()
            n += len(x)
            if i == 15:
                break
        torch.cuda.synchronize()
        log.info(f"bench {a.backbone}: {n / (time.time() - t0):.1f} img/s, peak mem "
                 f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB, loss {loss.item():.3f}")
        return
    if a.stage == "train":
        folds = list(range(5)) if a.folds == "all" else [int(f) for f in a.folds.split(",")]
        log.info(f"args {vars(a)}; crop {rep['crop']} win {rep['win']}")
        for k in folds:
            if a.skip_done and (REPO / "runs/step3a" / a.backbone / f"fold{k}/val_preds_tta.csv").exists():
                log.info(f"fold {k} done, skipping")
                continue
            run_fold(a, k, rep, meta, wins)
    res = aggregate(a.backbone)
    if res:
        write_md(res)
        log.info("\n" + fmt_table(res, "notta") + "\n(TTA)\n" + fmt_table(res, "tta"))


if __name__ == "__main__":
    main()
