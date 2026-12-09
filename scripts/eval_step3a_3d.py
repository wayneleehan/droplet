#!/usr/bin/env python
"""Step 3A Task 2 -- 3D source evaluation from per-drop (out-of-fold) vision predictions.

Input: ``--preds results/step3a/<backbone>/oof_drop_preds.csv`` (one row per drop, columns
fold, scene_index, drop_id, instance_id, center_mm_x/y (GT centres), gt_/pred_direction_deg
(mm frame, (-180,180]), pred_log_var, gt_/pred_ impact_angle_deg, width_mm, length_mm,
tail_length_mm, spine_count, satellite_count, overlap, crop_clipped_satellite), optionally
``--emb oof_embeddings.npz`` (scene_index, drop_id, emb [N,128]).
``--simulate-oracle-noise`` instead builds that CSV from candidate_index.csv with the 0B
noise model (3 deg direction, 5 % W/L/tail, alpha = asin(W/L), exact counts, log_var = 0).
The val-scene noise is drawn with run_oracle_baselines.val_input's RNG stream, so the
val inputs are bit-identical to those of the 0B-3 noisy benchmark row.

1. IRLS-only: X_XY from DifferentiableIRLS2D with predicted directions; w0 variants
   full = exp(-log_var) cos(alpha), cos = cos(alpha), uniform (+ distance-residual and
   0A-RANSAC references).
2. Vision-fed Set Transformer (architecture/protocol of 0B: SAB x2 + PMA, SmoothL1, AdamW,
   cosine, final epoch, seeds averaged, 5 folds of splits_5fold.json; scalers fit on the
   training folds with the 4 symmetric copies).  Per-drop features (17):
   [x, y, cos th, sin th, x-X, y-Y, r, log(1+r tan(clamp(alpha,0,80))), IRLS residual d_k,
    ray sign (p-X).u, log_var, alpha, log W, log L, log1p tail, log1p spines, log1p sats]
   (+ Linear(128->16) projection of the embedding with --use-emb).  Targets: residuals
   (X0-X_irls, Y0-Y_irls, Z0-Z_med) with Z_med = median_k r_k tan(clamp(alpha_k, 0, 80)).
   Augmentation: drop subsampling U(0.6,1) (min 5) + {id, hflip, vflip, rot180} applied to
   p, theta and the GT source; IRLS + features are recomputed after augmentation.  With
   --use-emb the flips are off by default (embeddings of the un-flipped crops would be
   inconsistent with flipped geometry); see --flip-aug.
3. Breakdowns: per-scene error vs overlap fraction / number of drops; per-drop IRLS
   residual for overlapping vs isolated drops.

Stacking note: predictions are out-of-fold, so the inputs of a training scene come from an
encoder that was trained on the *other* folds (including the current val fold).  This is
standard stacking; the val-scene inputs are produced by an encoder that never saw them.
"""
import argparse
import json
import logging
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_oracle_baselines as rob  # noqa: E402

DS = rob.DS
PAGE_W, PAGE_H = rob.PAGE_W, rob.PAGE_H
ALPHA_FEAT_MAX = 80.0
DROP_KEYS = ["x", "y", "th", "th_gt", "lv", "a", "W", "L", "tail", "spine", "sat",
             "W_gt", "L_gt", "tail_gt", "ov", "clip", "drop_id"]
GEO_FEATS = ["x", "y", "cos_th", "sin_th", "dx", "dy", "r", "log1p_rtana", "irls_resid", "ray_sign",
             "log_var", "alpha", "log_W", "log_L", "log1p_tail", "log1p_spine", "log1p_sat"]
N_GEO = len(GEO_FEATS)
REQUIRED_COLS = ["fold", "scene_index", "drop_id", "instance_id", "center_mm_x", "center_mm_y",
                 "gt_direction_deg", "pred_direction_deg", "pred_log_var",
                 "gt_impact_angle_deg", "pred_impact_angle_deg", "gt_width_mm", "pred_width_mm",
                 "gt_length_mm", "pred_length_mm", "gt_tail_length_mm", "pred_tail_length_mm",
                 "gt_spine_count", "pred_spine_count", "gt_satellite_count", "pred_satellite_count",
                 "overlap", "crop_clipped_satellite"]

log = logging.getLogger("eval3d")


# ----------------------------------------------------------------------------- inputs
def splits():
    sp = json.load(open(rob.SPLITS_JSON))["folds"]
    return {int(k): (list(map(int, v["train"])), list(map(int, v["val"]))) for k, v in sp.items()}


def bbox_overlap_flags(g):
    """Sim-mode proxy for `overlap`: visible bbox intersects another drop's visible bbox."""
    b = g[["bbox_px_x0", "bbox_px_y0", "bbox_px_x1", "bbox_px_y1"]].to_numpy(float)
    ix = (np.minimum(b[:, None, 2], b[None, :, 2]) > np.maximum(b[:, None, 0], b[None, :, 0]))
    iy = (np.minimum(b[:, None, 3], b[None, :, 3]) > np.maximum(b[:, None, 1], b[None, :, 1]))
    o = ix & iy
    np.fill_diagonal(o, False)
    return o.any(1)


def simulate_oracle_preds():
    ci = pd.read_csv(DS / "candidate_index.csv")
    folds = splits()
    fold_of = {s: f for f, (_, v) in folds.items() for s in v}
    scenes, _ = rob.load_data()
    rows = []
    for sid, g in ci.groupby("scene_index"):
        g = g.sort_values("drop_id")  # load_data keeps file order; check alignment below
        d, _ = scenes[int(sid)]
        assert np.allclose(d["x"], g.center_mm_x.to_numpy()) and np.allclose(d["y"], g.center_mm_y.to_numpy())
        f = fold_of[int(sid)]
        dn = rob.val_input(d, "noisy", f, int(sid))   # same RNG stream as the 0B val inputs
        ov = bbox_overlap_flags(g)
        rows.append(pd.DataFrame(dict(
            fold=f, scene_index=int(sid), drop_id=g.drop_id.to_numpy(), instance_id=g.instance_id.to_numpy(),
            center_mm_x=d["x"], center_mm_y=d["y"],
            gt_direction_deg=rob.wrap_deg(d["th"]), pred_direction_deg=rob.wrap_deg(dn["th"]),
            pred_log_var=0.0,
            gt_impact_angle_deg=d["a"], pred_impact_angle_deg=dn["a"],
            gt_width_mm=d["W"], pred_width_mm=dn["W"], gt_length_mm=d["L"], pred_length_mm=dn["L"],
            gt_tail_length_mm=d["tail"], pred_tail_length_mm=dn["tail"],
            gt_spine_count=d["spine"], pred_spine_count=d["spine"],
            gt_satellite_count=d["sat"], pred_satellite_count=d["sat"],
            overlap=ov, crop_clipped_satellite=False)))
    return pd.concat(rows, ignore_index=True)


def to_bool(s):
    if s.dtype == bool:
        return s.to_numpy()
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"]).to_numpy()


def build_scenes(df, emb=None):
    sc = pd.read_csv(rob.SCENES_CSV).set_index("scene_index")
    folds = splits()
    fold_of = {s: f for f, (_, v) in folds.items() for s in v}
    assert not df.duplicated(["scene_index", "drop_id"]).any(), "duplicate (scene_index, drop_id) rows"
    bad = [(int(s), int(f)) for s, f in df.groupby("scene_index").fold.first().items() if fold_of[int(s)] != int(f)]
    if bad:
        raise SystemExit(f"fold column disagrees with splits_5fold.json for scenes {bad[:10]}")
    emb_map = None
    if emb is not None:
        emb_map = {(int(s), int(d)): i for i, (s, d) in enumerate(zip(emb["scene_index"], emb["drop_id"]))}
    scenes = {}
    for sid, g in df.groupby("scene_index"):
        g = g.sort_values("drop_id")
        s = dict(
            x=g.center_mm_x.to_numpy(float), y=g.center_mm_y.to_numpy(float),
            th=g.pred_direction_deg.to_numpy(float), th_gt=g.gt_direction_deg.to_numpy(float),
            lv=g.pred_log_var.to_numpy(float), a=g.pred_impact_angle_deg.to_numpy(float),
            W=g.pred_width_mm.to_numpy(float), L=g.pred_length_mm.to_numpy(float),
            tail=g.pred_tail_length_mm.to_numpy(float), spine=g.pred_spine_count.to_numpy(float),
            sat=g.pred_satellite_count.to_numpy(float),
            W_gt=g.gt_width_mm.to_numpy(float), L_gt=g.gt_length_mm.to_numpy(float),
            tail_gt=g.gt_tail_length_mm.to_numpy(float),
            ov=to_bool(g.overlap).astype(float), clip=to_bool(g.crop_clipped_satellite).astype(float),
            drop_id=g.drop_id.to_numpy(float))
        if emb_map is not None:
            idx = [emb_map[(int(sid), int(d))] for d in g.drop_id]
            s["emb"] = np.asarray(emb["emb"][idx], np.float64)
        scenes[int(sid)] = dict(drops=s, gt=sc.loc[sid, ["source_x_mm", "source_y_mm", "source_z_mm"]]
                                .to_numpy(np.float64), fold=fold_of[int(sid)], sid=int(sid))
    return scenes, folds


# ----------------------------------------------------------------------------- scene ops
def per_drop_keys(d):
    return [k for k in d if k in DROP_KEYS or k == "emb"]


def transform_scene(d, gt, g):
    if g == 0:
        return d, gt
    s = dict(d)
    gt = gt.copy()
    if g in (1, 3):
        s["x"] = PAGE_W - d["x"]
        gt[0] = PAGE_W - gt[0]
    if g in (2, 3):
        s["y"] = PAGE_H - d["y"]
        gt[1] = PAGE_H - gt[1]
    for k in ("th", "th_gt"):
        s[k] = rob.wrap_deg({1: 180.0 - d[k], 2: -d[k], 3: d[k] + 180.0}[g])
    return s, gt


def subsample_scene(d, rng, lo=0.6, hi=1.0, min_keep=5):
    n = len(d["x"])
    k = min(n, max(min_keep, int(round(rng.uniform(lo, hi) * n))))
    if k >= n:
        return d
    idx = np.sort(rng.choice(n, k, replace=False))
    return {kk: (v[idx] if kk in per_drop_keys(d) else v) for kk, v in d.items()}


def jitter(d, rng, dir_deg, rel):
    """Extra train-time noise on top of fixed (OOF) inputs: th += N(0, dir_deg); W, L, tail *=
    (1+N(0, rel)); sin(alpha) scaled by the same W/L ratio change (== asin(W/L) recomputation
    when alpha = asin(W/L))."""
    n = len(d["x"])
    s = dict(d)
    s["th"] = rob.wrap_deg(d["th"] + rng.normal(0.0, dir_deg, n))
    fw, fl = 1.0 + rng.normal(0.0, rel, n), 1.0 + rng.normal(0.0, rel, n)
    s["W"], s["L"] = d["W"] * fw, d["L"] * fl
    s["a"] = np.degrees(np.arcsin(np.clip(np.sin(np.radians(np.clip(d["a"], 0, 90))) * fw / fl, 0.0, 1.0)))
    s["tail"] = d["tail"] * (1.0 + rng.normal(0.0, rel, n))
    return s


def renoise(d, rng):
    """0B train noise redrawn from the GT columns (sim mode with --sim-redraw-noise only)."""
    n = len(d["x"])
    s = dict(d)
    s["th"] = rob.wrap_deg(d["th_gt"] + rng.normal(0.0, rob.NOISE_DIR_DEG, n))
    s["W"] = d["W_gt"] * (1.0 + rng.normal(0.0, rob.NOISE_REL, n))
    s["L"] = d["L_gt"] * (1.0 + rng.normal(0.0, rob.NOISE_REL, n))
    s["a"] = np.degrees(np.arcsin(np.clip(s["W"] / s["L"], 0.0, 1.0)))
    s["tail"] = d["tail_gt"] * (1.0 + rng.normal(0.0, rob.NOISE_REL, n))
    return s


# ----------------------------------------------------------------------------- IRLS + features
def w0_of(d, mode):
    import torch
    from models.diff_irls import irls_weights_from_predictions
    if mode == "full":
        return irls_weights_from_predictions(torch.tensor(d["lv"]), torch.tensor(d["a"])).numpy()
    if mode == "cos":
        return np.maximum(np.cos(np.radians(np.clip(d["a"], 0.0, 89.5))), 1e-3)
    if mode == "uniform":
        return np.ones(len(d["x"]))
    raise ValueError(mode)


def run_irls(ds, w0_mode, icfg):
    """Batched IRLS over a list of drop dicts.  Returns per scene dict(xy, resid, sign, ang)."""
    import torch
    from models.diff_irls import DifferentiableIRLS2D
    B, N = len(ds), max(len(d["x"]) for d in ds)
    P, U = np.zeros((B, N, 2)), np.zeros((B, N, 2))
    W, M = np.zeros((B, N)), np.zeros((B, N), bool)
    for i, d in enumerate(ds):
        n = len(d["x"])
        P[i, :n, 0], P[i, :n, 1] = d["x"], d["y"]
        th = np.radians(d["th"])
        U[i, :n, 0], U[i, :n, 1] = np.cos(th), np.sin(th)
        W[i, :n] = w0_of(d, w0_mode)
        M[i, :n] = True
    layer = DifferentiableIRLS2D(T=icfg["T"], delta=icfg["delta"], residual=icfg["residual"],
                                 r0=icfg["r0"]).double()
    with torch.no_grad():
        o = layer(torch.tensor(P), torch.tensor(U), torch.tensor(W), torch.tensor(M), return_all=True)
    X = o["X"].numpy()
    res, sg = o["residuals"].numpy(), o["ray_sign"].numpy()
    out = []
    for i, d in enumerate(ds):
        n = len(d["x"])
        rr = np.hypot(d["x"] - X[i, 0], d["y"] - X[i, 1])
        out.append(dict(xy=X[i], resid=res[i, :n], sign=sg[i, :n], r=rr,
                        ang=np.degrees(np.arcsin(np.clip(res[i, :n] / np.maximum(rr, 1e-9), 0, 1)))))
    return out


def scene_features(d, io):
    r = io["r"]
    a = np.clip(d["a"], 0.0, ALPHA_FEAT_MAX)
    zi = r * np.tan(np.radians(a))
    th = np.radians(d["th"])
    cols = [d["x"], d["y"], np.cos(th), np.sin(th), d["x"] - io["xy"][0], d["y"] - io["xy"][1], r,
            np.log1p(zi), io["resid"], io["sign"], d["lv"], d["a"],
            np.log(np.maximum(d["W"], 1e-3)), np.log(np.maximum(d["L"], 1e-3)),
            np.log1p(np.maximum(d["tail"], 0.0)), np.log1p(np.maximum(d["spine"], 0.0)),
            np.log1p(np.maximum(d["sat"], 0.0))]
    F = np.stack(cols, 1)
    if "emb" in d:
        F = np.concatenate([F, d["emb"]], 1)
    return F, np.array([io["xy"][0], io["xy"][1], float(np.median(zi))])


def make_batch(ds, cfg):
    ios = run_irls(ds, cfg["w0"], cfg["irls"])
    feats, bases = zip(*(scene_features(d, io) for d, io in zip(ds, ios)))
    return list(feats), np.stack(bases)


def strip_emb(d, use_emb):
    if use_emb or "emb" not in d:
        return d
    return {k: v for k, v in d.items() if k != "emb"}


# ----------------------------------------------------------------------------- model
def build(cfg, n_in):
    import torch
    import torch.nn as nn
    if not cfg["use_emb"]:
        return rob.build_model(n_in, d=cfg["d"])

    class EmbSetTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(n_in - N_GEO, cfg["emb_dim"])
            self.st = rob.build_model(N_GEO + cfg["emb_dim"], d=cfg["d"])

        def forward(self, x, pad):
            return self.st(torch.cat([x[..., :N_GEO], self.proj(x[..., N_GEO:])], -1), pad)

    return EmbSetTransformer()


def run_job(job):
    import torch
    torch.set_num_threads(1)
    cfg, fold, seed = job["cfg"], job["fold"], job["seed"]
    scenes = job["scenes"]
    folds = splits()
    train_ids, val_ids = folds[fold]
    train_ids = [s for s in train_ids if s in scenes]
    val_ids = [s for s in val_ids if s in scenes]
    torch.manual_seed(1000 * seed + 17 * fold + 5)
    rng = np.random.default_rng([seed, fold, 31])
    D = {s: strip_emb(scenes[s]["drops"], cfg["use_emb"]) for s in scenes}
    G = {s: scenes[s]["gt"] for s in scenes}
    gs = range(4) if cfg["flip"] else [0]
    # scalers: train folds, fixed inputs, symmetric copies, no subsampling
    tr = [transform_scene(D[s], G[s], g) for s in train_ids for g in gs]
    F, base = make_batch([t[0] for t in tr], cfg)
    T = np.stack([t[1] for t in tr]) - base
    Fc = np.concatenate(F)
    fm, fs = Fc.mean(0), np.maximum(Fc.std(0), 1e-6)
    tm, ts = T.mean(0), np.maximum(T.std(0), rob.TARGET_STD_FLOOR)
    tm_t, ts_t = torch.tensor(tm, dtype=torch.float32), torch.tensor(ts, dtype=torch.float32)
    model = build(cfg, Fc.shape[1])
    npar = rob.n_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    B = cfg["batch"]
    spe = math.ceil(len(train_ids) / B)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * spe)
    msgs, t0 = [], time.time()
    model.train()
    for ep in range(cfg["epochs"]):
        perm = rng.permutation(len(train_ids))
        ep_loss = 0.0
        for st in range(spe):
            ids = [train_ids[k] for k in perm[st * B:(st + 1) * B]]
            ds, gts = [], []
            for s in ids:
                d = renoise(D[s], rng) if cfg["redraw_noise"] else D[s]
                if cfg["jitter_dir"] > 0 or cfg["jitter_rel"] > 0:
                    d = jitter(d, rng, cfg["jitter_dir"], cfg["jitter_rel"])
                d, gt = transform_scene(d, G[s], int(rng.choice(list(gs))))
                ds.append(subsample_scene(d, rng))
                gts.append(gt)
            feats, base = make_batch(ds, cfg)
            X, pad = rob.collate(feats, fm, fs, "cpu")
            Y = (torch.tensor(np.stack(gts) - base, dtype=torch.float32) - tm_t) / ts_t
            loss = torch.nn.functional.smooth_l1_loss(model(X, pad), Y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += loss.item() * len(ids)
        if ep == 0 or (ep + 1) % max(1, cfg["epochs"] // 5) == 0:
            msgs.append(f"  [f{fold}/s{seed}] ep {ep + 1}/{cfg['epochs']} SmoothL1 {ep_loss / len(train_ids):.4f}")
    train_time = time.time() - t0
    model.eval()
    with torch.no_grad():
        feats, base = make_batch([D[s] for s in val_ids], cfg)
        X, pad = rob.collate(feats, fm, fs, "cpu")
        out = (model(X, pad) * ts_t + tm_t).numpy().astype(np.float64) + base
    preds = [(s, out[i], G[s]) for i, s in enumerate(val_ids)]
    return dict(fold=fold, seed=seed, preds=preds, train_time_s=train_time, n_params=npar, msgs=msgs)


# ----------------------------------------------------------------------------- metrics
def errs(df):
    exy = np.hypot(df.pred_x - df.gt_x, df.pred_y - df.gt_y).to_numpy()
    dz = (df.pred_z - df.gt_z).to_numpy()
    return exy, dz, np.sqrt(exy ** 2 + dz ** 2)


def stat(v, fold):
    v = np.asarray(v, float)
    fm = pd.Series(v).groupby(np.asarray(fold)).mean()
    return {"mean": float(v.mean()), "std_fold_means": float(fm.std(ddof=1)) if len(fm) > 1 else 0.0,
            "median": float(np.median(v)), "std_scenes": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "per_fold": {int(k): float(x) for k, x in fm.items()}, "n": int(len(v))}


def metrics(df):
    exy, dz, e3 = errs(df)
    f = df.fold.to_numpy()
    return {"E_XY": stat(exy, f), "E_Z": stat(np.abs(dz), f), "E_3D": stat(e3, f),
            "z_bias": {"mean": float(dz.mean()), "median": float(np.median(dz))}}


def fmt(m):
    return f"{m['mean']:.2f} ± {m['std_fold_means']:.2f} ({m['median']:.2f})"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", help="oof_drop_preds.csv")
    ap.add_argument("--emb", help="oof_embeddings.npz (scene_index, drop_id, emb)")
    ap.add_argument("--use-emb", action="store_true")
    ap.add_argument("--emb-dim", type=int, default=16)
    ap.add_argument("--flip-aug", choices=["auto", "on", "off"], default="auto",
                    help="auto = on without embeddings, off with --use-emb")
    ap.add_argument("--simulate-oracle-noise", action="store_true")
    ap.add_argument("--sim-redraw-noise", action="store_true",
                    help="sim mode only: redraw train-scene noise every sample (0B protocol) instead of "
                         "the fixed per-scene draw a real OOF CSV provides")
    ap.add_argument("--jitter-dir-deg", type=float, default=0.0,
                    help="extra train-time direction noise (deg) on top of the fixed inputs")
    ap.add_argument("--jitter-rel", type=float, default=0.0,
                    help="extra train-time relative noise on W, L, tail (and sin alpha via W/L)")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--T", type=int, default=3, help="IRLS iterations")
    ap.add_argument("--delta", type=float, default=5.0, help="Cauchy scale (mm for distance, deg for angular)")
    ap.add_argument("--residual", choices=["angular", "distance"], default="angular")
    ap.add_argument("--r0", type=float, default=20.0)
    ap.add_argument("--w0", choices=["full", "cos", "uniform"], default="full",
                    help="IRLS prior weights used for the Set Transformer's base estimate/features")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--no-st", action="store_true", help="IRLS-only (skip Set Transformer)")
    ap.add_argument("--out-name", help="results/step3a/<out-name>/ (default: backbone dir of --preds or sim_oracle)")
    args = ap.parse_args()

    if args.simulate_oracle_noise == bool(args.preds):
        ap.error("give exactly one of --preds / --simulate-oracle-noise")
    if args.use_emb and not args.emb:
        ap.error("--use-emb needs --emb")
    if args.sim_redraw_noise and not args.simulate_oracle_noise:
        ap.error("--sim-redraw-noise only in --simulate-oracle-noise mode")
    name = args.out_name or ("sim_oracle" if args.simulate_oracle_noise else Path(args.preds).parent.name)
    out = ROOT / "results/step3a" / name
    out.mkdir(parents=True, exist_ok=True)
    qc = ROOT / "qc/step3a"
    qc.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "eval3d.log", mode="w"), logging.StreamHandler(sys.stdout)])
    log.info("args: %s", vars(args))
    T0 = time.time()

    if args.simulate_oracle_noise:
        df = simulate_oracle_preds()
        df.to_csv(out / "oof_drop_preds_sim.csv", index=False)
        log.info("simulated %d drop rows -> %s", len(df), out / "oof_drop_preds_sim.csv")
    else:
        df = pd.read_csv(args.preds)
        miss = [c for c in REQUIRED_COLS if c not in df.columns]
        if miss:
            raise SystemExit(f"missing columns in {args.preds}: {miss}")
    emb = dict(np.load(args.emb)) if args.emb else None
    scenes, folds = build_scenes(df, emb if args.use_emb else None)
    fold_list = [int(x) for x in args.folds.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    eval_ids = sorted(s for f in fold_list for s in folds[f][1] if s in scenes)
    missing = sorted(set(s for f in fold_list for s in folds[f][1]) - set(scenes))
    if missing:
        log.warning("scenes without predictions (skipped): %s", missing)
    icfg = dict(T=args.T, delta=args.delta, residual=args.residual, r0=args.r0)
    flip = {"auto": not args.use_emb, "on": True, "off": False}[args.flip_aug]
    cfg = dict(epochs=args.epochs, batch=args.batch, lr=args.lr, wd=args.wd, d=args.d, irls=icfg,
               w0=args.w0, use_emb=args.use_emb, emb_dim=args.emb_dim, flip=flip,
               redraw_noise=args.sim_redraw_noise, jitter_dir=args.jitter_dir_deg, jitter_rel=args.jitter_rel)
    log.info("%d scenes / %d drops; evaluating %d scenes of folds %s", len(scenes),
             sum(len(s["drops"]["x"]) for s in scenes.values()), len(eval_ids), fold_list)

    def gt_row(s):
        g = scenes[s]["gt"]
        return dict(fold=scenes[s]["fold"], scene_index=s, gt_x=g[0], gt_y=g[1], gt_z=g[2])

    # ---------------- 1. IRLS-only
    rows = []
    ds = [scenes[s]["drops"] for s in eval_ids]
    variants = [(f"IRLS_{w}", w, icfg) for w in ("full", "cos", "uniform")]
    alt = dict(icfg, residual="distance" if args.residual == "angular" else "angular", delta=5.0)
    variants += [(f"IRLS_{w}_{alt['residual']}", w, alt) for w in ("full", "uniform")]
    variants += [("WLS_full_T0", "full", dict(icfg, T=0))]
    irls_main = None
    t0 = time.perf_counter()
    for vname, w, ic in variants:
        ios = run_irls(ds, w, ic)
        if vname == f"IRLS_{args.w0}":
            irls_main = ios
        for s, d, io in zip(eval_ids, ds, ios):
            zi = io["r"] * np.tan(np.radians(np.clip(d["a"], 0, ALPHA_FEAT_MAX)))
            rows.append(dict(method=vname, **gt_row(s), pred_x=io["xy"][0], pred_y=io["xy"][1],
                             pred_z=float(np.median(zi))))
    irls_ms = (time.perf_counter() - t0) * 1000 / (len(variants) * len(eval_ids))
    for s, d in zip(eval_ids, ds):  # 0A RANSAC reference (u from predicted directions, w = cos alpha)
        geo = rob.geometry(dict(x=d["x"], y=d["y"], th=d["th"], a=d["a"]))
        rows.append(dict(method="0A_RANSAC", **gt_row(s), pred_x=geo["xy"][0], pred_y=geo["xy"][1],
                         pred_z=geo["z_med"]))

    # ---------------- 2. Set Transformer
    job_res = []
    per_seed = []
    if not args.no_st:
        jobs = [dict(cfg=cfg, fold=f, seed=sd, scenes=scenes) for f in fold_list for sd in seeds]
        log.info("training %d Set Transformer jobs (%d epochs) on %d CPU workers", len(jobs), args.epochs,
                 min(args.workers, len(jobs)))
        t0 = time.time()
        with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
            for k, r in enumerate(pool.imap_unordered(run_job, jobs)):
                for m in r["msgs"]:
                    log.info(m)
                log.info("job %d/%d fold %d seed %d done: %.0fs train (elapsed %.0fs)", k + 1, len(jobs),
                         r["fold"], r["seed"], r["train_time_s"], time.time() - t0)
                job_res.append(r)
                for s, p, g in r["preds"]:
                    per_seed.append(dict(method="ST", seed=r["seed"], **gt_row(s), pred_x=p[0], pred_y=p[1],
                                         pred_z=p[2]))
        ps = pd.DataFrame(per_seed)
        ens = ps.groupby(["fold", "scene_index"], as_index=False)[
            ["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].mean()
        ens["method"] = "ST_ens"
        rows += ens.to_dict("records")
    pred = pd.DataFrame(rows)[["method", "fold", "scene_index", "pred_x", "pred_y", "pred_z",
                               "gt_x", "gt_y", "gt_z"]].sort_values(["method", "fold", "scene_index"])
    pred.to_csv(out / "eval3d_predictions.csv", index=False)

    # ---------------- metrics
    summary = {"config": dict(cfg, preds=args.preds, emb=args.emb, simulate_oracle_noise=args.simulate_oracle_noise,
                              folds=fold_list, seeds=seeds, n_scenes=len(eval_ids), feature_names=GEO_FEATS),
               "methods": {}, "notes": __doc__, "irls_ms_per_scene": irls_ms}
    for meth, g in pred.groupby("method"):
        summary["methods"][meth] = metrics(g)
    if job_res:
        summary["methods"]["ST_ens"]["per_seed_pooled"] = {
            int(sd): metrics(gs) for sd, gs in ps.groupby("seed")}
        summary["methods"]["ST_ens"]["n_params"] = job_res[0]["n_params"]
        summary["methods"]["ST_ens"]["train_time_s_per_model"] = float(np.mean([r["train_time_s"] for r in job_res]))

    # ---------------- breakdowns
    sc_rows, drop_rows = [], []
    for s, d, io in zip(eval_ids, ds, irls_main):
        n = len(d["x"])
        sc_rows.append(dict(scene_index=s, n_drops=n, overlap_frac=float(d["ov"].mean())))
        dir_err = np.abs(rob.wrap_deg(d["th"] - d["th_gt"]))
        for k in range(n):
            drop_rows.append(dict(scene_index=s, overlap=bool(d["ov"][k]), irls_resid_mm=io["resid"][k],
                                  irls_ang_resid_deg=io["ang"][k], dir_err_deg=dir_err[k],
                                  flipped=bool(dir_err[k] > 90), ray_sign_neg=bool(io["sign"][k] < 0)))
    scd = pd.DataFrame(sc_rows).set_index("scene_index")
    for meth in [f"IRLS_{args.w0}"] + (["ST_ens"] if job_res else []):
        g = pred[pred.method == meth].set_index("scene_index")
        exy, dz, e3 = errs(g)
        # align by scene_index (g is in fold order, scd in eval order) -- positional assignment mis-paired scenes
        scd[f"{meth}_E_XY"] = pd.Series(np.asarray(exy), index=g.index).reindex(scd.index)
        scd[f"{meth}_E_3D"] = pd.Series(np.asarray(e3), index=g.index).reindex(scd.index)
    dd = pd.DataFrame(drop_rows)
    from scipy.stats import spearmanr
    bd = {"spearman": {}, "overlap_terciles": {}, "ndrops_terciles": {}, "per_drop": {}}
    key = "ST_ens_E_3D" if job_res else f"IRLS_{args.w0}_E_XY"
    for xcol in ("overlap_frac", "n_drops"):
        for ycol in [c for c in scd.columns if c.endswith(("_E_XY", "_E_3D"))]:
            rho, pv = spearmanr(scd[xcol], scd[ycol])
            bd["spearman"][f"{ycol}~{xcol}"] = {"rho": float(rho) if np.isfinite(rho) else None,
                                                "p": float(pv) if np.isfinite(pv) else None}
        bins = pd.qcut(scd[xcol].rank(method="first"), 3, labels=["low", "mid", "high"])
        for lab, gg in scd.groupby(bins, observed=True):
            bd[f"{'overlap' if xcol == 'overlap_frac' else 'ndrops'}_terciles"][str(lab)] = {
                "range": [float(gg[xcol].min()), float(gg[xcol].max())], "n_scenes": int(len(gg)),
                **{c: float(gg[c].mean()) for c in scd.columns if c.endswith(("_E_XY", "_E_3D"))}}
    for lab, gg in dd.groupby("overlap"):
        bd["per_drop"]["overlap" if lab else "isolated"] = {
            "n": int(len(gg)), "irls_resid_mm_mean": float(gg.irls_resid_mm.mean()),
            "irls_resid_mm_median": float(gg.irls_resid_mm.median()),
            "irls_ang_resid_deg_median": float(gg.irls_ang_resid_deg.median()),
            "dir_err_deg_median": float(gg.dir_err_deg.median()), "dir_err_deg_mean": float(gg.dir_err_deg.mean()),
            "flipped_frac": float(gg.flipped.mean()), "ray_sign_neg_frac": float(gg.ray_sign_neg.mean())}
    summary["breakdowns"] = bd
    summary["runtime_s"] = time.time() - T0
    json.dump(summary, open(out / "eval3d_summary.json", "w"), indent=1)
    scd.to_csv(out / "eval3d_scene_breakdown.csv")

    # ---------------- markdown
    src = "simulated oracle noise (0B noisy model)" if args.simulate_oracle_noise else args.preds
    md = [f"# Step 3A -- 3D evaluation ({name})", "",
          f"Input: {src}. {len(eval_ids)} scenes (folds {args.folds}). Cell: pooled mean ± std of fold means "
          f"(pooled median), mm. IRLS: T={args.T}, delta={args.delta} "
          f"{'deg' if args.residual == 'angular' else 'mm'}, residual={args.residual}"
          f"{f', r0={args.r0} mm' if args.residual == 'angular' else ''}; IRLS Z = median r·tan(min(α̂,80°)) (biased, "
          f"reference only).", "",
          "| method | E_XY | E_Z | E_3D | Z bias mean / median |", "|---|---|---|---|---|"]
    order = ["ST_ens"] + [v[0] for v in variants] + ["0A_RANSAC"]
    for meth in [m for m in order if m in summary["methods"]]:
        m = summary["methods"][meth]
        md.append(f"| {meth} | {fmt(m['E_XY'])} | {fmt(m['E_Z'])} | {fmt(m['E_3D'])} | "
                  f"{m['z_bias']['mean']:+.2f} / {m['z_bias']['median']:+.2f} |")
    md += ["", "IRLS_full: w0 = exp(-log_var)·cos α̂; IRLS_cos: w0 = cos α̂; IRLS_uniform: w0 = 1; *_distance / "
           "*_angular: the other residual type (delta 5); WLS_full_T0: no Cauchy reweighting; "
           "0A_RANSAC: run_oracle_baselines.geometry on the same predicted inputs.", ""]
    if job_res:
        m = summary["methods"]["ST_ens"]
        md += [f"Set Transformer: {m['n_params']} params, {args.epochs} epochs, seeds {args.seeds} averaged, "
               f"final epoch, {len(GEO_FEATS)} geometric features{' + emb proj ' + str(args.emb_dim) if args.use_emb else ''}, "
               f"flip aug {'on' if flip else 'off'}, w0={args.w0}, train noise "
               f"{'redrawn per sample (0B protocol)' if args.sim_redraw_noise else 'fixed per scene (as in a real OOF CSV)'}"
               f"{f' + train jitter dir {args.jitter_dir_deg} deg / rel {args.jitter_rel}' if args.jitter_dir_deg or args.jitter_rel else ''}; "
               f"{m['train_time_s_per_model']:.0f} s/model.", "",
               "Per fold E_3D (ST_ens): " + ", ".join(f"f{k} {v:.2f}" for k, v in m["E_3D"]["per_fold"].items()),
               "", "Per-seed pooled E_3D: " + ", ".join(f"s{k} {v['E_3D']['mean']:.2f}"
                                                         for k, v in m["per_seed_pooled"].items()), ""]
    md += ["Per fold E_XY (IRLS_" + args.w0 + "): " + ", ".join(
        f"f{k} {v:.2f}" for k, v in summary["methods"][f"IRLS_{args.w0}"]["E_XY"]["per_fold"].items()), "",
        "## Breakdowns", "", "Scene terciles (mean errors):", "",
        "| split | tercile | range | n | " + " | ".join(c for c in scd.columns if c.endswith(("_E_XY", "_E_3D"))) + " |",
        "|---|---|---|---|" + "---|" * sum(c.endswith(("_E_XY", "_E_3D")) for c in scd.columns)]
    for split in ("overlap_terciles", "ndrops_terciles"):
        for lab, v in bd[split].items():
            md.append(f"| {split.split('_')[0]} | {lab} | {v['range'][0]:.2f}–{v['range'][1]:.2f} | {v['n_scenes']} | "
                      + " | ".join(f"{v[c]:.2f}" for c in scd.columns if c.endswith(("_E_XY", "_E_3D"))) + " |")
    md += ["", "Spearman ρ (p): " + "; ".join(f"{k} {v['rho']:+.2f} ({v['p']:.2g})" for k, v in bd["spearman"].items()
                                              if v["rho"] is not None), "",
           "Per drop (IRLS_" + args.w0 + " on full scenes):", "",
           "| drops | n | resid mm mean / median | ang resid ° median | dir err ° mean / median | flipped | ray sign < 0 |",
           "|---|---|---|---|---|---|---|"]
    for lab, v in bd["per_drop"].items():
        md.append(f"| {lab} | {v['n']} | {v['irls_resid_mm_mean']:.2f} / {v['irls_resid_mm_median']:.2f} | "
                  f"{v['irls_ang_resid_deg_median']:.2f} | {v['dir_err_deg_mean']:.2f} / {v['dir_err_deg_median']:.2f} | "
                  f"{v['flipped_frac']:.3f} | {v['ray_sign_neg_frac']:.3f} |")
    md += ["", "Notes:", "- Predictions are out-of-fold (standard stacking): the inputs of a training scene come from "
           "an encoder trained on the other folds (which include the current val fold); val inputs come from an "
           "encoder that never saw those scenes. Scalers are fit on the training folds only.",
           "- GT drop centres are used (centre localisation error is not modelled)."]
    if args.simulate_oracle_noise:
        md += ["- Sim mode: val noise = run_oracle_baselines.val_input (identical to the 0B-3 noisy val inputs); "
               "`overlap` proxy = visible bbox intersects another visible bbox; crop_clipped_satellite = False; "
               "no spread factor (0B-3 FullPhysics used it). Reference 0B-3 noisy: E_XY 10.15, E_Z 8.64, "
               "E_3D 14.54 ± 3.26 (10.20), 0A RANSAC E_XY 11.90."]
    md += [f"- Runtime {summary['runtime_s']:.0f} s total; IRLS {irls_ms:.3f} ms/scene (batched, CPU)."]
    (out / "eval3d_summary.md").write_text("\n".join(md) + "\n")

    # ---------------- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ycols = [c for c in scd.columns if c.endswith(("_E_XY", "_E_3D"))]
    for i, xcol in enumerate(("overlap_frac", "n_drops")):
        for c, mk in zip(ycols, "os^v"):
            ax[i].scatter(scd[xcol], scd[c], s=14, marker=mk, alpha=0.7, label=c)
        ax[i].set_xlabel(xcol.replace("_", " "))
        ax[i].set_ylabel("per-scene error (mm)")
        ax[i].set_yscale("log")
        ax[i].legend(fontsize=7)
    grp = [dd[~dd.overlap].irls_resid_mm.to_numpy(), dd[dd.overlap].irls_resid_mm.to_numpy()]
    ax[2].boxplot([np.maximum(g, 1e-3) for g in grp], showfliers=False)
    ax[2].set_xticks([1, 2], [f"isolated (n={len(grp[0])})", f"overlap (n={len(grp[1])})"])
    ax[2].set_ylabel(f"IRLS_{args.w0} residual d_k (mm)")
    fig.suptitle(f"Step 3A eval ({name}): {key} pooled mean "
                 f"{summary['methods'][key.rsplit('_E_', 1)[0]]['E_' + key.rsplit('_E_', 1)[1]]['mean']:.2f} mm")
    fig.tight_layout()
    fig.savefig(qc / f"eval3d_{name}.png", dpi=110)
    log.info("\n%s", "\n".join(md))
    log.info("wrote %s and %s (%.0fs)", out, qc / f"eval3d_{name}.png", time.time() - T0)


if __name__ == "__main__":
    main()
