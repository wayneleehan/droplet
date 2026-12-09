#!/usr/bin/env python
"""Task 3 -- oracle baselines for scene-level 3D droplet-source estimation.

Inputs are GT drop metadata (``candidate_index.csv``), either as-is (``clean``)
or with simulated measurement error (``noisy``).  Two baselines:

0A  pure geometry: weighted MSAC-RANSAC over 2D back-projected rays + Huber
    IRLS for (X0, Y0); Z0 from z_i = r_i * tan(alpha_i) (median / 20% trimmed mean).
0B  oracle Set Transformer (SAB x2 + PMA) with a 3-way feature ablation:
    DistOnly, Geom, FullPhysics.

Leakage guard: only the columns in ``ALLOWED_COLS`` are ever read from the
candidate index (no velocity / speed / weber / reynolds / diameter).

Design choices (also written to summary.json):
* Noisy condition: theta += N(0,3deg); W, L *= (1+N(0,.05)) each; alpha =
  asin(clip(W/L,0,1)); tail, spread *= (1+N(0,.05)); counts/centres unchanged.
  Val noise is a pure function of (VAL_NOISE_SEED, fold, scene_index) and is
  shared by every method; train noise is redrawn for every sample every epoch.
* tan(alpha) uses alpha clipped to <= 89.5 deg (noisy W/L can give alpha=90).
* RANSAC: hypotheses = intersections of ray pairs (all pairs if <= n_hyp, else
  n_hyp random pairs, rng seeded 0 => geometry is a deterministic function of
  its input); pairs with |sin(angle)| < sin(1deg) or whose intersection is not
  behind both drops are rejected.  Score = sum_i w_i * [behind_i] *
  max(0, 1-(d_i/tau)^2) (MSAC, tau=15 mm), w_i = cos(alpha_i).  IRLS: weighted
  LS line intersection with Huber weights (k = 1.345 * 1.4826 * MAD, floor 1e-3
  mm), rays in front of the estimate get weight 0, Tikhonov damping
  (1e-6 * tr(A)) toward the previous iterate for near-parallel ray bundles.
* Z for 0A uses all drops of the scene; trimmed mean = scipy trim_mean(z, 0.2)
  (20% cut from EACH tail, Wilcox convention).
* 0B augmentation: drop subsampling (keep U(0.6,1.0) of drops, min 5) and a
  random element of {id, hflip, vflip, rot180} (the size-preserving subgroup of
  D4; the 90-deg rotations change the page to 297x210 mm, which would put the
  absolute-position features of DistOnly out of distribution, so they are not
  used).  RANSAC features are recomputed after augmentation (and noise).
* 0B targets: DistOnly -> absolute (X0,Y0,Z0); Geom / FullPhysics -> residuals
  (X0-X_ransac, Y0-Y_ransac, Z0-Z_geomedian).  Scalers are fit on the training
  fold only (4 symmetric copies, one fixed noise draw for noisy); target std
  floored at 1 mm (in the clean condition the RANSAC XY residual is ~1e-5 mm).
  Standardised features are clipped to [-10, 10].
* No checkpoint selection: the final-epoch model is evaluated.  Predictions of
  the per-seed models are averaged (ensemble) for the headline numbers; per-seed
  metrics are also reported.
"""
import argparse
import json
import logging
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data/drive_raw/expanded_public_trial_2500_20261111-105236"
SCENES_CSV = ROOT / "data/meta/scenes_canonical.csv"
SPLITS_JSON = ROOT / "data/meta/splits_5fold.json"

PAGE_W, PAGE_H = 210.0, 297.0
ALPHA_MAX_DEG = 89.5
NOISE_DIR_DEG = 3.0
NOISE_REL = 0.05
VAL_NOISE_SEED = 20261125
SCALER_NOISE_SEED = 777
TARGET_STD_FLOOR = 1.0
FEAT_CLIP = 10.0

# Only these columns are ever read (leakage guard).
ALLOWED_COLS = {
    "scene_index": "scene", "center_mm_x": "x", "center_mm_y": "y",
    "direction_deg": "th", "impact_angle_deg": "a", "width_mm": "W",
    "length_mm": "L", "tail_length_mm": "tail", "spine_count": "spine",
    "satellite_count": "sat", "spread_factor": "spread",
}
DROP_KEYS = ["x", "y", "th", "a", "W", "L", "tail", "spine", "sat", "spread"]
NN_METHODS = ["DistOnly", "Geom", "FullPhysics"]
ALL_METHODS = ["0A"] + NN_METHODS

log = logging.getLogger("oracle")


# ----------------------------------------------------------------------------- data
def load_data():
    df = pd.read_csv(DS / "candidate_index.csv", usecols=list(ALLOWED_COLS))
    df = df.rename(columns=ALLOWED_COLS)
    sc = pd.read_csv(SCENES_CSV).set_index("scene_index")
    scenes = {}
    for sid, g in df.groupby("scene"):
        d = {k: g[k].to_numpy(np.float64) for k in DROP_KEYS}
        gt = sc.loc[sid, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy(np.float64)
        scenes[int(sid)] = (d, gt)
    splits = json.load(open(SPLITS_JSON))["folds"]
    folds = {int(k): (list(map(int, v["train"])), list(map(int, v["val"]))) for k, v in splits.items()}
    return scenes, folds


def wrap_deg(t):
    return (t + 180.0) % 360.0 - 180.0


def apply_noise(d, rng):
    n = len(d["x"])
    s = {k: v.copy() for k, v in d.items()}
    s["th"] = wrap_deg(d["th"] + rng.normal(0.0, NOISE_DIR_DEG, n))
    s["W"] = d["W"] * (1.0 + rng.normal(0.0, NOISE_REL, n))
    s["L"] = d["L"] * (1.0 + rng.normal(0.0, NOISE_REL, n))
    s["a"] = np.degrees(np.arcsin(np.clip(s["W"] / s["L"], 0.0, 1.0)))
    s["tail"] = d["tail"] * (1.0 + rng.normal(0.0, NOISE_REL, n))
    s["spread"] = d["spread"] * (1.0 + rng.normal(0.0, NOISE_REL, n))
    return s


def val_input(d, cond, fold, sid):
    if cond == "clean":
        return d
    return apply_noise(d, np.random.default_rng([VAL_NOISE_SEED, fold, sid]))


def transform(d, gt, g):
    """g in {0: id, 1: hflip, 2: vflip, 3: rot180}; consistent on drops + source."""
    if g == 0:
        return d, gt
    s = dict(d)
    gt = gt.copy()
    if g in (1, 3):
        s["x"] = PAGE_W - s["x"]
        gt[0] = PAGE_W - gt[0]
    if g in (2, 3):
        s["y"] = PAGE_H - s["y"]
        gt[1] = PAGE_H - gt[1]
    if g == 1:
        s["th"] = wrap_deg(180.0 - d["th"])
    elif g == 2:
        s["th"] = wrap_deg(-d["th"])
    else:
        s["th"] = wrap_deg(d["th"] + 180.0)
    return s, gt


def subsample(d, rng, lo=0.6, hi=1.0, min_keep=5):
    n = len(d["x"])
    k = int(round(rng.uniform(lo, hi) * n))
    k = min(n, max(min_keep, k))
    if k >= n:
        return d
    idx = np.sort(rng.choice(n, k, replace=False))
    return {kk: v[idx] for kk, v in d.items()}


# ----------------------------------------------------------------------------- geometry (0A)
def ransac_irls(c, u, w, n_hyp=256, tau=15.0, irls_iters=30, seed=0):
    """Robust intersection of back-projected 2D rays.  Returns (p, info)."""
    n = len(c)
    rng = np.random.default_rng(seed)
    nrm = np.stack([-u[:, 1], u[:, 0]], 1)
    if n * (n - 1) // 2 <= n_hyp:
        i, j = np.triu_indices(n, 1)
    else:
        i = rng.integers(0, n, n_hyp)
        j = rng.integers(0, n - 1, n_hyp)
        j = j + (j >= i)
    ui, uj, dd = u[i], u[j], c[j] - c[i]
    cross = ui[:, 0] * uj[:, 1] - ui[:, 1] * uj[:, 0]
    ok = np.abs(cross) > math.sin(math.radians(1.0))
    cs = np.where(ok, cross, 1.0)
    t = (dd[:, 0] * uj[:, 1] - dd[:, 1] * uj[:, 0]) / cs
    s = (dd[:, 0] * ui[:, 1] - dd[:, 1] * ui[:, 0]) / cs
    ok &= (t < 0) & (s < 0)
    fallback = not ok.any()
    if not fallback:
        P = c[i[ok]] + t[ok, None] * ui[ok]                       # (H,2)
        diff = P[:, None, :] - c[None]                             # (H,n,2)
        dist = np.abs((diff * nrm[None]).sum(-1))
        behind = (diff * u[None]).sum(-1) < 0
        score = (w[None] * behind * np.clip(1.0 - (dist / tau) ** 2, 0.0, None)).sum(1)
        p = P[np.argmax(score)].copy()
    else:  # no valid pair: start far behind the mean drop along the mean back-direction
        m = u.mean(0)
        m = m / (np.linalg.norm(m) + 1e-12)
        p = c.mean(0) - 200.0 * m
    # IRLS (Huber) with damping
    for _ in range(irls_iters):
        diff = p[None] - c
        dist = (diff * nrm).sum(1)
        act = (diff * u).sum(1) < 0
        if act.sum() < 2:
            break
        scale = max(1.4826 * np.median(np.abs(dist[act])), 1e-3)
        k = 1.345 * scale
        hw = np.minimum(1.0, k / np.maximum(np.abs(dist), 1e-12))
        ww = w * hw * act
        A = np.einsum("i,ij,ik->jk", ww, nrm, nrm)
        b = np.einsum("i,ij,ik,ik->j", ww, nrm, nrm, c)
        lam = 1e-6 * np.trace(A) + 1e-12
        p_new = np.linalg.solve(A + lam * np.eye(2), b + lam * p)
        if np.linalg.norm(p_new - p) < 1e-7:
            p = p_new
            break
        p = p_new
    return p, {"fallback": fallback}


def geometry(d, n_hyp=256, tau=15.0):
    c = np.stack([d["x"], d["y"]], 1)
    th = np.radians(d["th"])
    u = np.stack([np.cos(th), np.sin(th)], 1)
    a = np.radians(np.minimum(d["a"], ALPHA_MAX_DEG))
    w = np.cos(np.radians(d["a"]))
    w = np.maximum(w, 1e-3)
    p, info = ransac_irls(c, u, w, n_hyp=n_hyp, tau=tau)
    r = np.linalg.norm(c - p[None], axis=1)
    z = r * np.tan(a)
    return {"xy": p, "z_med": float(np.median(z)), "z_trim": float(trim_mean(z, 0.2)),
            "r": r, "zi": z, "fallback": info["fallback"]}


# ----------------------------------------------------------------------------- features
def n_features(method):
    return {"DistOnly": 5, "Geom": 11, "FullPhysics": 15}[method]


def features(d, method, geo):
    cols = [d["x"], d["y"], d["W"], d["L"], d["a"]]
    if method in ("Geom", "FullPhysics"):
        th = np.radians(d["th"])
        cols += [np.cos(th), np.sin(th), d["x"] - geo["xy"][0], d["y"] - geo["xy"][1],
                 geo["r"], geo["zi"]]
    if method == "FullPhysics":
        cols += [d["tail"], d["spine"], d["sat"], d["spread"]]
    return np.stack(cols, 1).astype(np.float64)


def target(gt, method, geo):
    if method == "DistOnly":
        return gt.copy()
    return gt - np.array([geo["xy"][0], geo["xy"][1], geo["z_med"]])


def base_pred(method, geo):
    if method == "DistOnly":
        return np.zeros(3)
    return np.array([geo["xy"][0], geo["xy"][1], geo["z_med"]])


def make_sample(d, gt, method, cond, rng, train, cfg):
    if train:
        if cond == "noisy":
            d = apply_noise(d, rng)
        d, gt = transform(d, gt, int(rng.integers(4)))
        d = subsample(d, rng)
    geo = geometry(d, cfg["ransac_hyp"], cfg["ransac_tau"]) if method != "DistOnly" else None
    return features(d, method, geo), target(gt, method, geo), geo


# ----------------------------------------------------------------------------- model
def build_model(n_in, d=64, heads=4, ff=128):
    import torch
    import torch.nn as nn

    class MAB(nn.Module):
        def __init__(self, ln_q=True):
            super().__init__()
            self.ln_q = nn.LayerNorm(d) if ln_q else nn.Identity()
            self.ln_kv = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
            self.ln_ff = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

        def forward(self, q, kv, pad):
            kvn = self.ln_kv(kv)
            h = q + self.attn(self.ln_q(q), kvn, kvn, key_padding_mask=pad, need_weights=False)[0]
            return h + self.ff(self.ln_ff(h))

    class SetTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d))
            self.sab1, self.sab2 = MAB(), MAB()
            self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.pma = MAB(ln_q=False)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))

        def forward(self, x, pad):
            h = self.embed(x)
            h = self.sab1(h, h, pad)
            h = self.sab2(h, h, pad)
            s = self.pma(self.seed.expand(x.shape[0], -1, -1), h, pad)
            return self.head(s[:, 0])

    return SetTransformer()


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- training job
def fit_scalers(scenes, train_ids, method, cond, cfg):
    F, T = [], []
    for sid in train_ids:
        d0, gt0 = scenes[sid]
        if cond == "noisy":
            d0 = apply_noise(d0, np.random.default_rng([SCALER_NOISE_SEED, sid]))
        for g in range(4):
            d, gt = transform(d0, gt0, g)
            f, t, _ = make_sample(d, gt, method, cond, None, False, cfg)
            F.append(f)
            T.append(t)
    F = np.concatenate(F)
    T = np.stack(T)
    fm, fs = F.mean(0), np.maximum(F.std(0), 1e-6)
    tm, ts = T.mean(0), np.maximum(T.std(0), TARGET_STD_FLOOR)
    return fm, fs, tm, ts


def collate(feats, fm, fs, device):
    import torch
    B = len(feats)
    nmax = max(len(f) for f in feats)
    X = np.zeros((B, nmax, feats[0].shape[1]), np.float32)
    pad = np.ones((B, nmax), bool)
    for b, f in enumerate(feats):
        X[b, :len(f)] = np.clip((f - fm) / fs, -FEAT_CLIP, FEAT_CLIP)
        pad[b, :len(f)] = False
    return torch.from_numpy(X).to(device), torch.from_numpy(pad).to(device)


def run_nn_job(job):
    import torch
    torch.set_num_threads(1)
    method, cond, fold, seed, cfg = job["method"], job["cond"], job["fold"], job["seed"], job["cfg"]
    scenes, folds = load_data()
    train_ids, val_ids = folds[fold]
    device = torch.device(cfg["device"])
    torch.manual_seed(1000 * seed + 17 * fold + 3)
    rng = np.random.default_rng([seed, fold, NN_METHODS.index(method), ["clean", "noisy"].index(cond)])
    fm, fs, tm, ts = fit_scalers(scenes, train_ids, method, cond, cfg)
    tm_t = torch.tensor(tm, dtype=torch.float32, device=device)
    ts_t = torch.tensor(ts, dtype=torch.float32, device=device)
    model = build_model(n_features(method), d=cfg["d"]).to(device)
    npar = n_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    B = cfg["batch"]
    steps_per_ep = math.ceil(len(train_ids) / B)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * steps_per_ep)
    msgs = []
    t0 = time.time()
    model.train()
    for ep in range(cfg["epochs"]):
        perm = rng.permutation(len(train_ids))
        ep_loss = 0.0
        for st in range(steps_per_ep):
            ids = [train_ids[k] for k in perm[st * B:(st + 1) * B]]
            fs_l, ts_l = [], []
            for sid in ids:
                d, gt = scenes[sid]
                f, t, _ = make_sample(d, gt, method, cond, rng, True, cfg)
                fs_l.append(f)
                ts_l.append(t)
            X, pad = collate(fs_l, fm, fs, device)
            Y = (torch.tensor(np.stack(ts_l), dtype=torch.float32, device=device) - tm_t) / ts_t
            loss = torch.nn.functional.smooth_l1_loss(model(X, pad), Y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += loss.item() * len(ids)
        if ep == 0 or (ep + 1) % max(1, cfg["epochs"] // 5) == 0:
            msgs.append(f"  [{method}/{cond}/f{fold}/s{seed}] ep {ep + 1}/{cfg['epochs']} "
                        f"train SmoothL1 {ep_loss / len(train_ids):.4f}")
    train_time = time.time() - t0
    # evaluation (final-epoch model; no selection)
    model.eval()
    preds, lat = [], []
    with torch.no_grad():
        for rep in range(2):  # rep 0 = warm-up for latency
            for sid in val_ids:
                d, gt = scenes[sid]
                dv = val_input(d, cond, fold, sid)
                ts0 = time.perf_counter()
                f, _, geo = make_sample(dv, gt, method, cond, None, False, cfg)
                X, pad = collate([f], fm, fs, device)
                out = model(X, pad)[0] * ts_t + tm_t
                out = out.cpu().numpy().astype(np.float64)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                pr = out + base_pred(method, geo)
                if rep == 1:
                    lat.append((time.perf_counter() - ts0) * 1000)
                    preds.append((sid, pr, gt))
    return {"method": method, "cond": cond, "fold": fold, "seed": seed, "preds": preds,
            "train_time_s": train_time, "latency_ms": float(np.mean(lat)), "n_params": npar,
            "msgs": msgs}


def run_geometry(scenes, folds, fold_list, conditions, cfg):
    rows, lat, diag = [], {}, {}
    for cond in conditions:
        lat[cond] = []
        diag[cond] = {"fallbacks": 0, "zbias_gtxy_med": [], "zbias_gtxy_trim": []}
        for fold in fold_list:
            for sid in folds[fold][1]:
                d, gt = scenes[sid]
                dv = val_input(d, cond, fold, sid)
                t0 = time.perf_counter()
                geo = geometry(dv, cfg["ransac_hyp"], cfg["ransac_tau"])
                lat[cond].append((time.perf_counter() - t0) * 1000)
                diag[cond]["fallbacks"] += int(geo["fallback"])
                for name, z in (("0A_median", geo["z_med"]), ("0A_trim20", geo["z_trim"])):
                    rows.append(dict(method=name, condition=cond, fold=fold, scene_index=sid,
                                     pred_x=geo["xy"][0], pred_y=geo["xy"][1], pred_z=z,
                                     gt_x=gt[0], gt_y=gt[1], gt_z=gt[2]))
                # diagnostic: Z estimator with the GT XY source (isolates drag/gravity bias)
                r = np.hypot(dv["x"] - gt[0], dv["y"] - gt[1])
                zi = r * np.tan(np.radians(np.minimum(dv["a"], ALPHA_MAX_DEG)))
                diag[cond]["zbias_gtxy_med"].append(np.median(zi) - gt[2])
                diag[cond]["zbias_gtxy_trim"].append(trim_mean(zi, 0.2) - gt[2])
    for cond in conditions:
        for k in ("zbias_gtxy_med", "zbias_gtxy_trim"):
            v = np.array(diag[cond][k])
            diag[cond][k] = {"mean": float(v.mean()), "median": float(np.median(v)), "std": float(v.std())}
    return rows, {c: float(np.mean(v)) for c, v in lat.items()}, diag


# ----------------------------------------------------------------------------- metrics
def stats(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "median": float(np.median(v)), "n": int(len(v))}


def metrics(df):
    exy = np.hypot(df.pred_x - df.gt_x, df.pred_y - df.gt_y)
    dz = df.pred_z - df.gt_z
    e3 = np.sqrt(exy ** 2 + dz ** 2)
    return {"E_XY": stats(exy), "E_Z": stats(np.abs(dz)), "E_3D": stats(e3),
            "z_bias": {"mean": float(dz.mean()), "median": float(np.median(dz))}}


def fmt(m):
    return f"{m['mean']:.2f} ± {m['std']:.2f} / {m['median']:.2f}"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--conditions", default="clean,noisy")
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--ransac-hyp", type=int, default=256)
    ap.add_argument("--ransac-tau", type=float, default=15.0)
    ap.add_argument("--device", default="cpu", help="cpu (default; tiny model, parallel workers) or cuda")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "results/oracle"))
    ap.add_argument("--log", default=str(ROOT / "logs/run_oracle_baselines.log"))
    args = ap.parse_args()

    fold_list = [int(x) for x in args.folds.split(",")]
    conditions = args.conditions.split(",")
    methods = args.methods.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    assert all(m in ALL_METHODS for m in methods), methods
    assert all(c in ("clean", "noisy") for c in conditions), conditions
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(args.log, mode="w"), logging.StreamHandler(sys.stdout)])
    cfg = dict(epochs=args.epochs, batch=args.batch, lr=args.lr, wd=args.wd, d=args.d,
               ransac_hyp=args.ransac_hyp, ransac_tau=args.ransac_tau, device=args.device)
    log.info("args: %s", vars(args))

    scenes, folds = load_data()
    log.info("loaded %d scenes, %d drops", len(scenes), sum(len(d["x"]) for d, _ in scenes.values()))
    all_val = sorted(s for f in fold_list for s in folds[f][1])
    assert len(set(all_val)) == len(all_val)

    rows, summary = [], {"config": cfg, "methods": {}, "design_notes": __doc__}
    if "0A" in methods:
        t0 = time.time()
        g_rows, g_lat, g_diag = run_geometry(scenes, folds, fold_list, conditions, cfg)
        rows += g_rows
        summary["geometry_latency_ms"] = g_lat
        summary["geometry_diagnostics"] = g_diag
        log.info("0A done in %.1fs; latency %s; diagnostics (Z with GT XY): %s",
                 time.time() - t0, g_lat, json.dumps(g_diag))

    nn_methods = [m for m in methods if m in NN_METHODS]
    per_seed_rows, job_info = [], {}
    if nn_methods:
        # parameter counts
        for m in nn_methods:
            log.info("model %s: %d input feats, %d params", m, n_features(m),
                     n_params(build_model(n_features(m), d=args.d)))
        jobs = [dict(method=m, cond=c, fold=f, seed=s, cfg=cfg)
                for m in nn_methods for c in conditions for f in fold_list for s in seeds]
        log.info("running %d NN jobs with %d workers on %s", len(jobs), args.workers, args.device)
        t0 = time.time()
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(args.workers, len(jobs))) as pool:
            for k, res in enumerate(pool.imap_unordered(run_nn_job, jobs)):
                for msg in res["msgs"]:
                    log.info(msg)
                log.info("job %d/%d done: %s/%s fold %d seed %d  train %.1fs  latency %.2f ms  (elapsed %.0fs)",
                         k + 1, len(jobs), res["method"], res["cond"], res["fold"], res["seed"],
                         res["train_time_s"], res["latency_ms"], time.time() - t0)
                job_info.setdefault((res["method"], res["cond"]), []).append(res)
                for sid, pr, gt in res["preds"]:
                    per_seed_rows.append(dict(method="0B_" + res["method"], condition=res["cond"],
                                              fold=res["fold"], seed=res["seed"], scene_index=sid,
                                              pred_x=pr[0], pred_y=pr[1], pred_z=pr[2],
                                              gt_x=gt[0], gt_y=gt[1], gt_z=gt[2]))
        log.info("NN jobs finished in %.1fs", time.time() - t0)
        ps = pd.DataFrame(per_seed_rows)
        ps.sort_values(["method", "condition", "fold", "scene_index", "seed"]).to_csv(
            out / "predictions_per_seed.csv", index=False)
        ens = ps.groupby(["method", "condition", "fold", "scene_index"], as_index=False)[
            ["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].mean()
        rows += ens.to_dict("records")

    pred = pd.DataFrame(rows)[["method", "condition", "fold", "scene_index", "pred_x", "pred_y", "pred_z",
                               "gt_x", "gt_y", "gt_z"]]
    pred = pred.sort_values(["method", "condition", "fold", "scene_index"])
    pred.to_csv(out / "predictions.csv", index=False)

    md = ["# Oracle baselines (Task 3)", "",
          f"Pooled over {len(all_val)} val scenes (folds {args.folds}); mean ± std / median, mm. "
          f"0B = ensemble mean of seeds {args.seeds}, {args.epochs} epochs, final-epoch model.", "",
          "| method | cond | E_XY | E_Z | E_3D | Z bias mean / median | latency ms |",
          "|---|---|---|---|---|---|---|"]
    for (meth, cond), g in pred.groupby(["method", "condition"], sort=False):
        m = metrics(g)
        m["per_fold"] = {int(f): metrics(gf) for f, gf in g.groupby("fold")}
        if meth.startswith("0A"):
            m["latency_ms"] = summary["geometry_latency_ms"][cond]
        else:
            info = job_info[(meth[3:], cond)]
            m["latency_ms"] = float(np.mean([r["latency_ms"] for r in info]))
            m["train_time_s_per_model"] = stats([r["train_time_s"] for r in info])
            m["n_params"] = info[0]["n_params"]
            sub = ps[(ps.method == meth) & (ps.condition == cond)]
            per_seed = {int(s): metrics(gs) for s, gs in sub.groupby("seed")}
            m["per_seed_pooled"] = per_seed
            m["per_seed_spread"] = {k: stats([v[k]["mean"] for v in per_seed.values()])
                                    for k in ("E_XY", "E_Z", "E_3D")}
        summary["methods"].setdefault(meth, {})[cond] = m
        md.append(f"| {meth} | {cond} | {fmt(m['E_XY'])} | {fmt(m['E_Z'])} | {fmt(m['E_3D'])} | "
                  f"{m['z_bias']['mean']:+.2f} / {m['z_bias']['median']:+.2f} | {m['latency_ms']:.2f} |")
        log.info("%-16s %-5s E_XY %s | E_Z %s | E_3D %s | zbias %+.2f/%+.2f",
                 meth, cond, fmt(m["E_XY"]), fmt(m["E_Z"]), fmt(m["E_3D"]),
                 m["z_bias"]["mean"], m["z_bias"]["median"])
    if "geometry_diagnostics" in summary:
        md += ["", "0A diagnostic -- Z estimator evaluated at the GT (X0,Y0) (pure drag/gravity bias of r·tanα):", ""]
        for cond, dg in summary["geometry_diagnostics"].items():
            md.append(f"- {cond}: median-Z signed error mean {dg['zbias_gtxy_med']['mean']:+.2f} mm "
                      f"(median {dg['zbias_gtxy_med']['median']:+.2f}); trim20 mean "
                      f"{dg['zbias_gtxy_trim']['mean']:+.2f} mm; RANSAC fallbacks {dg['fallbacks']}")
    if nn_methods:
        md += ["", "Per-seed spread of pooled mean error (std over seeds), params, train time per model:", ""]
        for meth in ["0B_" + m for m in nn_methods]:
            for cond in conditions:
                m = summary["methods"][meth][cond]
                sp = m["per_seed_spread"]
                md.append(f"- {meth}/{cond}: E_XY {sp['E_XY']['mean']:.2f}±{sp['E_XY']['std']:.2f}, "
                          f"E_Z {sp['E_Z']['mean']:.2f}±{sp['E_Z']['std']:.2f}, "
                          f"E_3D {sp['E_3D']['mean']:.2f}±{sp['E_3D']['std']:.2f}; "
                          f"{m['n_params']} params; {m['train_time_s_per_model']['mean']:.0f}s/model")
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    (out / "summary.md").write_text("\n".join(md) + "\n")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
