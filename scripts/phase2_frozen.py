#!/usr/bin/env python
"""Step 3B Task 3A -- Phase 2 (frozen detector + encoder, Set Transformer on real zero-GT-centre
OOF features) and the error-attribution feature sets.

Stages (run in order; ``all`` = oof report_oof st assemble equiv report):
  oof        For every scene of fold j (val) run detector_j + micro_refine encoder_j through
             PhysicsOriginNet.perceive (no-TTA), plus a 4-rot TTA pass and the Step 3A encoder_j on
             the same crops -> results/step3b/phase2_frozen/oof_det_drop_preds.csv.  GT columns
             (Hungarian 4 mm on refined centres vs candidate_index.csv) are diagnostics only.
  report_oof Detector centre error raw vs refined (vs the encoder's 8 px training jitter), per-drop
             metrics on matched detections vs Step 3A GT-centre numbers -> oof_report.json.
  st         Set Transformer (Step 3A protocol: SmoothL1, AdamW lr 1e-3 wd 1e-2, cosine, 600 epochs,
             final epoch, seeds 0,1,2 averaged, drop subsampling U(0.6,1) + {id,hflip,vflip,rot180}
             with IRLS recomputed, residual targets, no extra jitter) for every feature-set variant
             (VARIANTS), 5 folds -> st_runs.pkl (+ per-variant predictions).
  assemble   runs/step3b/phase2_frozen/fold{k}/physics_origin_net.pt (detector_k + encoder_k +
             IRLS + the 3 seed STs of variant P2 + scalers + fallback) via save_checkpoint.
  equiv      PhysicsOriginNet.forward end-to-end on every val scene vs the CSV-pipeline P2 preds.
  report     results/step3b/phase2_frozen/{predictions.csv,summary.json,summary.md} and
             results/step3b/attribution/{predictions.csv,summary.json,summary.md}.

The CSV pipeline (this file) computes features with numpy on top of scripts/eval_step3a_3d.py
(scene_features, transform_scene, run_irls) -- an implementation independent of the torch one in
PhysicsOriginNet.scene_features, which is what the equivalence check compares.

Stacking caveat: the OOF features of a TRAINING scene of fold k come from the detector/encoder of
that scene's own val fold, which were trained on folds that include fold k's val scenes; the
val-scene inputs come from models that never saw them (standard stacking, as in Step 3A).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_step3a_3d as e3  # noqa: E402
import run_oracle_baselines as rob  # noqa: E402

DS = rob.DS
RES = ROOT / "results/step3b/phase2_frozen"
RES_ATTR = ROOT / "results/step3b/attribution"
RUNS = ROOT / "runs/step3b/phase2_frozen"
DET_RUNS = ROOT / "runs/step3b/detector"
ENC_RUNS = ROOT / "runs/step3b/micro_refine"
ENC3A_RUNS = ROOT / "runs/step3a/convnext_small"
S3A = ROOT / "results/step3a"
OOF_CSV = RES / "oof_det_drop_preds.csv"
MATCH_MM = 4.0
TRAIN_JITTER_PX = 8.0
NN_CAP_MM = 50.0
EXTRA_FEATS = ["p_det_conf", "valid_prob", "nn_dist_mm"]
ENC_COLS = ["pred_direction_deg", "pred_log_var", "pred_impact_angle_deg", "pred_width_mm", "pred_length_mm",
            "pred_tail_length_mm", "pred_spine_count", "pred_satellite_count", "pred_dx_mm", "pred_dy_mm",
            "valid_prob", "valid_logit", "log_W", "log_L", "log1p_tail", "log1p_spine", "log1p_sat"]
GT_COLS = ["direction_deg", "impact_angle_deg", "width_mm", "length_mm", "tail_length_mm", "spine_count",
           "satellite_count"]

# name -> (source, positions, encoder prefix, subset, feature set, w0)
VARIANTS = {
    "A1r": ("gt_tta", None, None, None, "s3a17", "full"),       # Step 3A cnx_fixed recomputed (sanity)
    "A2": ("gt_notta", None, None, None, "s3a17", "full"),
    "A4b": ("det", "raw", "s3a_", "matched", "s3a17", "full"),
    "A3": ("det", "raw", "", "matched", "s3a17", "full"),
    "A4": ("det", "ref", "", "matched", "s3a17", "full"),
    "A5a": ("det", "ref", "", "all", "s3a17", "full"),
    "P2": ("det", "ref", "", "all", "p2", "conf"),             # = A5, the Phase 2 model
    "P2_tta": ("det", "ref", "tta_", "all", "p2", "conf"),
}
VARIANT_DESC = {
    "A1": "GT centres + Step 3A encoder 4-rot TTA (stored results/step3a/cnx_fixed)",
    "A1r": "A1 recomputed with this script's ST code (sanity check)",
    "A2": "GT centres + Step 3A encoder, no TTA",
    "A4b": "matched detections, Step 3A encoder at RAW detected centres",
    "A3": "matched detections, refined encoder at RAW detected centres (positions not refined)",
    "A4": "matched detections, refined encoder, REFINED positions",
    "A5a": "all raw detections (FPs + misses), refined positions, Step 3A 17 features, w0 = exp(-s)cos a",
    "P2": "= A5: all raw detections, 20 features (+conf, valid, nn_dist), w0 = conf*valid*exp(-s)cos a",
    "P2_tta": "P2 with the 4-rot TTA encoder outputs",
}
log = logging.getLogger("phase2")


# ============================================================================ helpers
def splits():
    return e3.splits()


def fold_of_scene():
    return {s: f for f, (_, v) in splits().items() for s in v}


def load_image(si):
    import cv2
    img = cv2.imread(str(DS / "scenes" / f"scene_{si + 1:05d}.png"), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def wrap_deg(t):
    return rob.wrap_deg(t)


def hungarian(a, b, radius):
    from scipy.optimize import linear_sum_assignment
    if len(a) == 0 or len(b) == 0:
        return np.zeros((0, 2), int), np.zeros(0)
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    r, c = linear_sum_assignment(np.where(d <= radius, d, 1e6))
    ok = d[r, c] <= radius
    return np.stack([r[ok], c[ok]], 1), d[r[ok], c[ok]]


def enc_frame(o, prefix=""):
    """encoder output dict (torch, K) -> dict of numpy columns."""
    g = {k: v.detach().float().cpu().numpy().astype(np.float64) for k, v in o.items() if k != "emb"}
    u = g["unit_dir"]
    vl = g["valid_logit"]
    cols = {"pred_direction_deg": wrap_deg(np.degrees(np.arctan2(u[:, 1], u[:, 0]))),
            "pred_log_var": g["log_var"], "pred_impact_angle_deg": g["alpha_deg"],
            "pred_width_mm": np.exp(g["log_W"]), "pred_length_mm": np.exp(g["log_L"]),
            "pred_tail_length_mm": np.expm1(g["log1p_tail"]), "pred_spine_count": np.expm1(g["log1p_spine"]),
            "pred_satellite_count": np.expm1(g["log1p_sat"]),
            "pred_dx_mm": g["center_delta_mm"][:, 0], "pred_dy_mm": g["center_delta_mm"][:, 1],
            "valid_prob": 1.0 / (1.0 + np.exp(-vl)), "valid_logit": vl,
            "u_x": u[:, 0], "u_y": u[:, 1],
            **{k: g[k] for k in ("log_W", "log_L", "log1p_tail", "log1p_spine", "log1p_sat")}}
    return {prefix + k: v for k, v in cols.items()}


def nn_dist_np(x, y, cap=NN_CAP_MM):
    n = len(x)
    if n < 2:
        return np.full(n, cap)
    d = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
    np.fill_diagonal(d, np.inf)
    return np.minimum(d.min(1), cap)


# ============================================================================ stage: oof
def stage_oof(a):
    import torch
    from models.micro_encoder import MicroPhysicsEncoder, roi_crops
    from models.physics_origin_net import PhysicsOriginNet, paper_colour
    torch.backends.cudnn.benchmark = False
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    dev = torch.device("cuda")
    ci = pd.read_csv(DS / "candidate_index.csv")
    ov = pd.read_csv(S3A / "convnext_small/oof_drop_preds.csv")[["scene_index", "drop_id", "overlap",
                                                                 "crop_clipped_satellite"]]
    ci = ci.merge(ov, on=["scene_index", "drop_id"], how="left")
    rows, times = [], []
    for j in a.folds:
        val = splits()[j][1]
        if a.max_scenes:
            val = val[: a.max_scenes]
        det_ck = DET_RUNS / f"fold{j}/final.pt"
        model = PhysicsOriginNet.from_components(det_ck, ENC_RUNS / f"fold{j}/final.pt").to(dev).eval()
        model.encoder.to(memory_format=torch.channels_last)
        enc3a = MicroPhysicsEncoder.from_checkpoint(ENC3A_RUNS / f"fold{j}/final.pt").to(dev).eval()
        enc3a.to(memory_format=torch.channels_last)
        dcfg = model.detector.config
        log.info("fold %d: detector tau %.3f margin %.0f r_nms %s; %d val scenes", j, dcfg["tau"],
                 dcfg["margin_px"], dcfg["r_nms_mm"], len(val))
        for si in val:
            t0 = time.time()
            img = torch.from_numpy(load_image(si)).permute(2, 0, 1).to(dev)
            with torch.no_grad():
                x = img.float()[None] / 255.0
                (c, p), = model.detect(x)
                pad = paper_colour(x[0])
                P = model.perceive_one(x[0], c, p, tta=False, pad_rgb=pad)
                Pt = model.perceive_one(x[0], c, p, tta=True, pad_rgb=pad)
                crops = roi_crops(x[0], c, 448, pad) if len(p) else None
                o3 = {}
                if crops is not None:
                    outs = []
                    for i in range(0, len(crops), 32):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            outs.append({k: v.float() for k, v in
                                         enc3a(crops[i:i + 32].contiguous(memory_format=torch.channels_last)).items()})
                    o3 = {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
            times.append(time.time() - t0)
            K = len(p)
            g = ci[ci.scene_index == si].sort_values("drop_id")
            gxy = g[["center_mm_x", "center_mm_y"]].to_numpy(float)
            raw = P["p_raw_mm"].cpu().numpy().astype(np.float64)
            ref = P["p_ref_mm"].cpu().numpy().astype(np.float64)
            pr = P["p_raw_px"].cpu().numpy().astype(np.float64)
            df = pd.DataFrame(dict(fold=j, scene_index=si, det_id=np.arange(K), x_px=pr[:, 0], y_px=pr[:, 1],
                                   x_mm_raw=raw[:, 0], y_mm_raw=raw[:, 1], x_mm_ref=ref[:, 0], y_mm_ref=ref[:, 1],
                                   conf=P["conf"].cpu().numpy().astype(np.float64),
                                   nn_dist_mm=nn_dist_np(ref[:, 0], ref[:, 1]),
                                   nn_dist_raw_mm=nn_dist_np(raw[:, 0], raw[:, 1])))
            if K:
                for k, v in enc_frame({kk: P[kk] for kk in P if kk in o3}).items():
                    df[k] = v
                for k, v in enc_frame({kk: Pt[kk] for kk in Pt if kk in o3}, "tta_").items():
                    df[k] = v
                tref = (P["p_raw_mm"] + Pt["center_delta_mm"]).cpu().numpy().astype(np.float64)
                df["tta_x_mm_ref"], df["tta_y_mm_ref"] = tref[:, 0], tref[:, 1]
                for k, v in enc_frame(o3, "s3a_").items():
                    df[k] = v
            df["paper_r"], df["paper_g"], df["paper_b"] = (pad.cpu().numpy() * 255).tolist()
            # ---- diagnostics-only GT matching (Hungarian 4 mm on refined centres)
            m, dist = hungarian(ref, gxy, MATCH_MM)
            df["matched"] = False
            df["gt_drop_id"] = -1
            df.loc[m[:, 0], "matched"] = True
            df.loc[m[:, 0], "gt_drop_id"] = g.drop_id.to_numpy()[m[:, 1]]
            gm = g.set_index("drop_id")
            sel = df.matched.to_numpy()
            ids = df.gt_drop_id.to_numpy()[sel]
            for c_ in ["instance_id", "center_mm_x", "center_mm_y"] + GT_COLS + ["overlap", "crop_clipped_satellite"]:
                col = "gt_" + c_ if not c_.startswith("gt_") else c_
                if c_ in ("overlap", "crop_clipped_satellite"):
                    col = c_
                df[col] = np.nan
                df.loc[sel, col] = gm.loc[ids, c_].to_numpy()
            df["n_gt_scene"] = len(g)
            rows.append(df)
            log.info("fold %d scene %d: K=%d (GT %d, matched %d) %.2fs", j, si, K, len(g), len(m), times[-1])
        del model, enc3a
        torch.cuda.empty_cache()
    out = pd.concat(rows, ignore_index=True)
    RES.mkdir(parents=True, exist_ok=True)
    path = Path(a.oof_csv) if a.oof_csv else OOF_CSV
    if path.exists() and a.max_scenes == 0 and set(a.folds) != set(range(5)):
        old = pd.read_csv(path)
        out = pd.concat([old[~old.fold.isin(a.folds)], out], ignore_index=True)
    out.sort_values(["fold", "scene_index", "det_id"]).to_csv(path, index=False)
    log.info("wrote %s (%d rows, %.2f s/scene)", path, len(out), float(np.mean(times)))


# ============================================================================ stage: report_oof
def stage_report_oof(a):
    from train_micro_encoder import subset_metrics
    df = pd.read_csv(Path(a.oof_csv) if a.oof_csv else OOF_CSV)
    ci = pd.read_csv(DS / "candidate_index.csv")
    m = df[df.matched].copy()
    rep = {"n_det": int(len(df)), "n_gt": int(ci[ci.scene_index.isin(df.scene_index.unique())].shape[0]),
           "n_matched": int(len(m)), "match_radius_mm": MATCH_MM, "match_on": "refined centres"}
    rep["precision"] = rep["n_matched"] / max(1, rep["n_det"])
    rep["recall"] = rep["n_matched"] / max(1, rep["n_gt"])
    ce = {}
    for name, (cx, cy) in {"raw": ("x_mm_raw", "y_mm_raw"), "refined": ("x_mm_ref", "y_mm_ref"),
                           "refined_tta": ("tta_x_mm_ref", "tta_y_mm_ref")}.items():
        ex = (m[cx] - m.gt_center_mm_x).to_numpy() * 10.0      # px (x right)
        ey = -(m[cy] - m.gt_center_mm_y).to_numpy() * 10.0     # px (y down)
        e = np.hypot(ex, ey) / 10.0
        mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))  # noqa: E731
        ce[name] = {"mean_mm": float(e.mean()), "median_mm": float(np.median(e)), "p90_mm": float(np.quantile(e, 0.9)),
                    "p99_mm": float(np.quantile(e, 0.99)), "max_mm": float(e.max()),
                    "sigma_px_x": float(ex.std()), "sigma_px_y": float(ey.std()),
                    "robust_sigma_px_x": mad(ex), "robust_sigma_px_y": mad(ey),
                    "bias_px": [float(ex.mean()), float(ey.mean())],
                    "frac_gt_2mm": float((e > 2.0).mean()), "frac_gt_1mm": float((e > 1.0).mean())}
    sig = 0.5 * (ce["raw"]["sigma_px_x"] + ce["raw"]["sigma_px_y"])
    ce["train_jitter_sigma_px"] = TRAIN_JITTER_PX
    ce["raw_sigma_over_train"] = sig / TRAIN_JITTER_PX
    ce["flag_sigma_mismatch_gt2x"] = bool(sig > 2 * TRAIN_JITTER_PX or sig < TRAIN_JITTER_PX / 2)
    rep["centre_error"] = ce

    def as_pred(d, pref):
        out = pd.DataFrame({c: d[pref + c].to_numpy() for c in ENC_COLS if c.startswith("pred_")
                            and pref + c in d})
        for c in GT_COLS:
            out["gt_" + c] = d["gt_" + c].to_numpy()
        out["overlap"] = d["overlap"].astype(bool).to_numpy()
        return out

    s3 = pd.read_csv(S3A / "convnext_small/oof_drop_preds_notta.csv")
    s3t = pd.read_csv(S3A / "convnext_small/oof_drop_preds.csv")
    key = set(zip(m.scene_index, m.gt_drop_id.astype(int)))
    insub = np.array([(s, d) in key for s, d in zip(s3.scene_index, s3.drop_id)])
    insub_t = np.array([(s, d) in key for s, d in zip(s3t.scene_index, s3t.drop_id)])
    pdm = {"refined_enc@det (no-TTA)": as_pred(m, ""), "refined_enc@det (TTA)": as_pred(m, "tta_"),
           "step3a_enc@det (no-TTA)": as_pred(m, "s3a_"),
           "step3a_enc@GT, same drops (no-TTA)": s3[insub], "step3a_enc@GT, same drops (TTA)": s3t[insub_t],
           "step3a_enc@GT, all 2620 (no-TTA)": s3}
    keys = ["n", "dir_axial_mean", "dir_axial_median", "flip_rate", "frac_axial_lt3", "alpha_mae",
            "width_relerr_median_pct", "width_relerr_mean_pct", "length_relerr_median_pct", "length_relerr_mean_pct",
            "tail_relerr_median_pct", "spine_mae", "sat_mae"]
    rep["per_drop"] = {k: {kk: subset_metrics(v).get(kk) for kk in keys} for k, v in pdm.items()}
    # valid_prob separation (matched vs unmatched detections)
    rep["valid_prob"] = {"matched_mean": float(df[df.matched].valid_prob.mean()),
                         "unmatched_mean": float(df[~df.matched].valid_prob.mean()) if (~df.matched).any() else None,
                         "n_unmatched": int((~df.matched).sum())}
    try:
        from sklearn.metrics import roc_auc_score
        if (~df.matched).any():
            rep["valid_prob"]["auc_matched_vs_fp"] = float(roc_auc_score(df.matched, df.valid_prob))
            rep["valid_prob"]["auc_conf_matched_vs_fp"] = float(roc_auc_score(df.matched, df.conf))
    except Exception:  # noqa: BLE001
        pass
    (RES / "oof_report.json").write_text(json.dumps(rep, indent=1, default=float))
    log.info("oof report:\n%s", json.dumps(rep, indent=1, default=float))
    return rep


# ============================================================================ scenes for the ST
def scenes_from_det(df, pos, pref, subset):
    sc = pd.read_csv(rob.SCENES_CSV).set_index("scene_index")
    fo = fold_of_scene()
    out = {}
    for sid, g in df.groupby("scene_index"):
        g = g.sort_values("det_id")
        if subset == "matched":
            g = g[g.matched.astype(bool)]
        if pos == "raw":
            x, y = g.x_mm_raw.to_numpy(float), g.y_mm_raw.to_numpy(float)
        elif pref == "tta_":
            x, y = g.tta_x_mm_ref.to_numpy(float), g.tta_y_mm_ref.to_numpy(float)
        else:
            x, y = g.x_mm_ref.to_numpy(float), g.y_mm_ref.to_numpy(float)
        vcol = (pref if pref != "s3a_" else "") + "valid_prob"
        d = dict(x=x, y=y, th=g[pref + "pred_direction_deg"].to_numpy(float),
                 th_gt=g.gt_direction_deg.to_numpy(float) if "gt_direction_deg" in g else np.full(len(g), np.nan),
                 lv=g[pref + "pred_log_var"].to_numpy(float), a=g[pref + "pred_impact_angle_deg"].to_numpy(float),
                 W=g[pref + "pred_width_mm"].to_numpy(float), L=g[pref + "pred_length_mm"].to_numpy(float),
                 tail=g[pref + "pred_tail_length_mm"].to_numpy(float),
                 spine=g[pref + "pred_spine_count"].to_numpy(float), sat=g[pref + "pred_satellite_count"].to_numpy(float),
                 conf=g.conf.to_numpy(float), valid=g[vcol].to_numpy(float), drop_id=g.det_id.to_numpy(float))
        out[int(sid)] = dict(drops=d, gt=sc.loc[sid, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy(np.float64),
                             fold=fo[int(sid)], sid=int(sid))
    # scenes of the processed folds with zero detections -> empty drop dicts (fallback prediction)
    done_folds = set(df.fold.unique())
    keys = ["x", "y", "th", "th_gt", "lv", "a", "W", "L", "tail", "spine", "sat", "conf", "valid", "drop_id"]
    for sid, f in fo.items():
        if sid not in out and f in done_folds:
            out[sid] = dict(drops={k: np.zeros(0) for k in keys}, fold=f, sid=sid,
                            gt=sc.loc[sid, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy(np.float64))
    return out


def subsample(d, rng, lo=0.6, hi=1.0, min_keep=5):
    """e3.subsample_scene with every per-drop array subsampled (identical RNG consumption)."""
    n = len(d["x"])
    k = min(n, max(min_keep, int(round(rng.uniform(lo, hi) * n))))
    if k >= n:
        return d
    idx = np.sort(rng.choice(n, k, replace=False))
    return {kk: (v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v) for kk, v in d.items()}


def w0_conf_np(d):
    import torch
    from models.physics_origin_net import compute_w0
    t = lambda k: torch.tensor(np.asarray(d[k], np.float64))  # noqa: E731
    one = torch.tensor(1.0, dtype=torch.float64)
    return compute_w0(t("lv"), t("a"), t("conf"), t("valid"), one, one).numpy()


def run_irls_w(ds, w0s, icfg):
    """e3.run_irls with explicit per-scene prior weights."""
    import torch
    from models.diff_irls import DifferentiableIRLS2D
    B, N = len(ds), max(len(d["x"]) for d in ds)
    P, U = np.zeros((B, N, 2)), np.zeros((B, N, 2))
    W, M = np.zeros((B, N)), np.zeros((B, N), bool)
    for i, (d, w) in enumerate(zip(ds, w0s)):
        n = len(d["x"])
        P[i, :n, 0], P[i, :n, 1] = d["x"], d["y"]
        th = np.radians(d["th"])
        U[i, :n, 0], U[i, :n, 1] = np.cos(th), np.sin(th)
        W[i, :n] = w
        M[i, :n] = True
    layer = DifferentiableIRLS2D(T=icfg["T"], delta=icfg["delta"], residual=icfg["residual"], r0=icfg["r0"]).double()
    with torch.no_grad():
        o = layer(torch.tensor(P), torch.tensor(U), torch.tensor(W), torch.tensor(M), return_all=True)
    X = o["X"].numpy()
    res, sg = o["residuals"].numpy(), o["ray_sign"].numpy()
    out = []
    for i, d in enumerate(ds):
        n = len(d["x"])
        rr = np.hypot(d["x"] - X[i, 0], d["y"] - X[i, 1])
        out.append(dict(xy=X[i], resid=res[i, :n], sign=sg[i, :n], r=rr))
    return out


def scene_features_np(d, io, feats):
    F, base = e3.scene_features(d, io)
    if feats == "p2":
        F = np.concatenate([F, np.stack([d["conf"], d["valid"], nn_dist_np(d["x"], d["y"])], 1)], 1)
    return F, base


def make_batch(ds, cfg):
    if cfg["w0"] == "full":
        ios = e3.run_irls(ds, "full", cfg["irls"])
    else:
        ios = run_irls_w(ds, [w0_conf_np(d) for d in ds], cfg["irls"])
    feats, bases = zip(*(scene_features_np(d, io, cfg["feats"]) for d, io in zip(ds, ios)))
    return list(feats), np.stack(bases)


def run_job(job):
    """Step 3A run_job protocol (same seeding / RNG stream), generalised feature sets, returns weights."""
    import torch
    torch.set_num_threads(1)
    cfg, fold, seed = job["cfg"], job["fold"], job["seed"]
    scenes = job["scenes"]
    train_ids, val_ids = job["split"]
    train_ids = [s for s in train_ids if s in scenes and len(scenes[s]["drops"]["x"]) > 0]
    val_all = [s for s in val_ids if s in scenes]
    val_ids = [s for s in val_all if len(scenes[s]["drops"]["x"]) > 0]
    torch.manual_seed(1000 * seed + 17 * fold + 5)
    rng = np.random.default_rng([seed, fold, 31])
    D = {s: scenes[s]["drops"] for s in scenes}
    G = {s: scenes[s]["gt"] for s in scenes}
    gs = range(4)
    tr = [e3.transform_scene(D[s], G[s], g) for s in train_ids for g in gs]
    F, base = make_batch([t[0] for t in tr], cfg)
    T = np.stack([t[1] for t in tr]) - base
    Fc = np.concatenate(F)
    fm, fs = Fc.mean(0), np.maximum(Fc.std(0), 1e-6)
    tm, ts = T.mean(0), np.maximum(T.std(0), rob.TARGET_STD_FLOOR)
    tm_t, ts_t = torch.tensor(tm, dtype=torch.float32), torch.tensor(ts, dtype=torch.float32)
    model = rob.build_model(Fc.shape[1], d=cfg["d"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    B = cfg["batch"]
    spe = math.ceil(len(train_ids) / B)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * spe)
    t0 = time.time()
    model.train()
    last = 0.0
    for ep in range(cfg["epochs"]):
        perm = rng.permutation(len(train_ids))
        ep_loss = 0.0
        for st in range(spe):
            ids = [train_ids[k] for k in perm[st * B:(st + 1) * B]]
            ds, gts = [], []
            for s in ids:
                d, gt = e3.transform_scene(D[s], G[s], int(rng.choice(list(gs))))
                ds.append(subsample(d, rng))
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
        last = ep_loss / len(train_ids)
    train_time = time.time() - t0
    model.eval()
    preds = []
    if val_ids:
        with torch.no_grad():
            feats, base = make_batch([D[s] for s in val_ids], cfg)
            X, pad = rob.collate(feats, fm, fs, "cpu")
            out = (model(X, pad) * ts_t + tm_t).numpy().astype(np.float64) + base
        preds = [(s, out[i], base[i], G[s]) for i, s in enumerate(val_ids)]
    fallback = np.mean([G[s] for s in train_ids], 0)
    preds += [(s, fallback, fallback, G[s]) for s in val_all if s not in val_ids]
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return dict(variant=job["variant"], fold=fold, seed=seed, preds=preds, train_time_s=train_time,
                final_loss=last, state_dict=sd, scalers=(fm, fs, tm, ts), fallback=fallback,
                n_in=int(Fc.shape[1]), n_params=rob.n_params(model))


def variant_scenes(name, det_df):
    src, pos, pref, subset, feats, w0 = VARIANTS[name]
    if src == "gt_tta":
        sc, _ = e3.build_scenes(pd.read_csv(S3A / "convnext_small/oof_drop_preds.csv"))
    elif src == "gt_notta":
        sc, _ = e3.build_scenes(pd.read_csv(S3A / "convnext_small/oof_drop_preds_notta.csv"))
    else:
        sc = scenes_from_det(det_df, pos, pref, subset)
    return sc


def stage_st(a):
    det_df = pd.read_csv(Path(a.oof_csv) if a.oof_csv else OOF_CSV)
    icfg = dict(T=3, delta=5.0, residual="angular", r0=20.0)
    names = a.variants.split(",")
    jobs = []
    sp = splits()
    for name in names:
        sc = variant_scenes(name, det_df)
        _, _, _, _, feats, w0 = VARIANTS[name]
        cfg = dict(epochs=a.epochs, batch=16, lr=1e-3, wd=1e-2, d=64, irls=icfg, w0=w0, feats=feats)
        for f in a.folds:
            split = sp[f]
            if a.smoke:   # fold-0-only smoke: split the available scenes
                av = sorted(s for s in sc if len(sc[s]["drops"]["x"]) > 0)
                split = (av[: int(0.6 * len(av))], av[int(0.6 * len(av)):])
            for seed in a.seeds:
                jobs.append(dict(variant=name, cfg=cfg, fold=f, seed=seed, scenes=sc, split=split))
    log.info("ST: %d jobs (%s), %d epochs, %d workers", len(jobs), names, a.epochs, min(a.workers, len(jobs)))
    res, t0 = [], time.time()
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        for k, r in enumerate(pool.imap_unordered(run_job, jobs)):
            res.append(r)
            log.info("job %d/%d %s f%d s%d: %.0fs, final loss %.4f (elapsed %.0fs)", k + 1, len(jobs), r["variant"],
                     r["fold"], r["seed"], r["train_time_s"], r["final_loss"], time.time() - t0)
    path = RES / ("st_runs_smoke.pkl" if a.smoke else "st_runs.pkl")
    old = []
    if path.exists() and not a.smoke:
        old = [r for r in pickle.load(open(path, "rb")) if not (r["variant"] in names and r["fold"] in a.folds)]
    pickle.dump(old + res, open(path, "wb"))
    log.info("wrote %s", path)


def preds_table(runs):
    """st_runs -> long predictions DataFrame (variant, method in irls/st/hybrid, per scene; seeds averaged)."""
    rows = []
    for r in runs:
        for s, p, b, g in r["preds"]:
            rows.append(dict(variant=r["variant"], fold=r["fold"], seed=r["seed"], scene_index=s,
                             st_x=p[0], st_y=p[1], st_z=p[2], b_x=b[0], b_y=b[1], b_z=b[2],
                             gt_x=g[0], gt_y=g[1], gt_z=g[2]))
    ps = pd.DataFrame(rows)
    ens = ps.groupby(["variant", "fold", "scene_index"], as_index=False).mean(numeric_only=True)
    out = []
    for meth, (cx, cy, cz) in {"st": ("st_x", "st_y", "st_z"), "hybrid": ("b_x", "b_y", "st_z"),
                               "irls": ("b_x", "b_y", "b_z")}.items():
        t = ens[["variant", "fold", "scene_index", "gt_x", "gt_y", "gt_z"]].copy()
        t["method"] = meth
        t["pred_x"], t["pred_y"], t["pred_z"] = ens[cx], ens[cy], ens[cz]
        out.append(t)
    return pd.concat(out, ignore_index=True), ps


# ============================================================================ stage: assemble / equiv
def stage_assemble(a, variant="P2"):
    import torch
    from models.physics_origin_net import FEATS_ALL, STEP3A_FEATS, PhysicsOriginNet
    runs = pickle.load(open(RES / ("st_runs_smoke.pkl" if a.smoke else "st_runs.pkl"), "rb"))
    for f in a.folds:
        rs = sorted([r for r in runs if r["variant"] == variant and r["fold"] == f], key=lambda r: r["seed"])
        assert rs, (variant, f)
        feats = FEATS_ALL if VARIANTS[variant][4] == "p2" else STEP3A_FEATS
        fb = rs[0]["fallback"]
        model = PhysicsOriginNet.from_components(DET_RUNS / f"fold{f}/final.pt", ENC_RUNS / f"fold{f}/final.pt",
                                                 feat_names=feats, n_st=len(rs), fallback_xyz=tuple(map(float, fb)),
                                                 extra_config=dict(variant=variant, fold=f,
                                                                   seeds=[r["seed"] for r in rs]))
        for st, r in zip(model.sts, rs):
            st.load_rob_state_dict(r["state_dict"])
            st.set_scalers(*r["scalers"])
        out = RUNS / f"fold{f}" / ("physics_origin_net_smoke.pt" if a.smoke else "physics_origin_net.pt")
        model.save_checkpoint(out, fold=f, train_scenes=splits()[f][0], val_scenes=splits()[f][1],
                              detector_ckpt=str(DET_RUNS / f"fold{f}/final.pt"),
                              encoder_ckpt=str(ENC_RUNS / f"fold{f}/final.pt"), variant=variant,
                              created=time.strftime("%Y-%m-%d %H:%M"))
        log.info("fold %d: wrote %s (%.0f MB)", f, out, out.stat().st_size / 2 ** 20)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


def stage_equiv(a, variant="P2"):
    import torch
    from models.physics_origin_net import PhysicsOriginNet
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    runs = pickle.load(open(RES / ("st_runs_smoke.pkl" if a.smoke else "st_runs.pkl"), "rb"))
    pt, _ = preds_table([r for r in runs if r["variant"] == variant])
    det_df = pd.read_csv(Path(a.oof_csv) if a.oof_csv else OOF_CSV)
    rows = []
    for f in a.folds:
        ck = RUNS / f"fold{f}" / ("physics_origin_net_smoke.pt" if a.smoke else "physics_origin_net.pt")
        model = PhysicsOriginNet.from_checkpoint(ck).cuda().eval()
        model.encoder.to(memory_format=torch.channels_last)
        sids = sorted(set(pt[pt.fold == f].scene_index))
        for si in sids:
            img = torch.from_numpy(load_image(si)).permute(2, 0, 1).cuda()
            with torch.no_grad():
                P = model.perceive(img)
                oh = model.forward_from_perception(P, xy_mode="hybrid", return_aux=True)
                ost = model.forward_from_perception(P, xy_mode="st")
            g = det_df[det_df.scene_index == si].sort_values("det_id")
            K = int(P[0]["conf"].shape[0])
            dpos = float(np.abs(P[0]["p_ref_mm"].cpu().numpy() - g[["x_mm_ref", "y_mm_ref"]].to_numpy()).max()) \
                if K == len(g) and K else float("nan")
            for meth, o in (("hybrid", oh["pred_xyz"]), ("st", ost)):
                csv = pt[(pt.scene_index == si) & (pt.method == meth)].iloc[0]
                p = o[0].double().cpu().numpy()
                rows.append(dict(fold=f, scene_index=si, method=meth, K_model=K, K_csv=len(g),
                                 max_abs_centre_diff_mm=dpos,
                                 dx=p[0] - csv.pred_x, dy=p[1] - csv.pred_y, dz=p[2] - csv.pred_z,
                                 pred_x=p[0], pred_y=p[1], pred_z=p[2]))
        del model
        torch.cuda.empty_cache()
    eq = pd.DataFrame(rows)
    eq["max_abs"] = eq[["dx", "dy", "dz"]].abs().max(1)
    eq.to_csv(RES / ("equivalence_smoke.csv" if a.smoke else "equivalence.csv"), index=False)
    s = {"max_abs_diff_mm": float(eq.max_abs.max()), "mean_abs_diff_mm": float(eq.max_abs.mean()),
         "per_method_max": {m: float(g.max_abs.max()) for m, g in eq.groupby("method")},
         "n_scenes": int(eq.scene_index.nunique()), "K_mismatch_scenes": int((eq.K_model != eq.K_csv).sum() // 2),
         "max_abs_centre_diff_mm": float(eq.max_abs_centre_diff_mm.max())}
    (RES / ("equivalence_smoke.json" if a.smoke else "equivalence.json")).write_text(json.dumps(s, indent=1))
    log.info("equivalence: %s", s)
    return s


# ============================================================================ stage: report
def a1_stored():
    p = pd.read_csv(S3A / "cnx_fixed/eval3d_predictions.csv")
    st = p[p.method == "ST_ens"].set_index("scene_index")
    ir = p[p.method == "IRLS_full"].set_index("scene_index").reindex(st.index)
    out = []
    for meth in ("st", "hybrid", "irls"):
        t = st[["fold", "gt_x", "gt_y", "gt_z"]].copy()
        src = {"st": (st, st, st), "hybrid": (ir, ir, st), "irls": (ir, ir, ir)}[meth]
        t["pred_x"], t["pred_y"], t["pred_z"] = src[0].pred_x, src[1].pred_y, src[2].pred_z
        t["method"], t["variant"] = meth, "A1"
        out.append(t.reset_index())
    return pd.concat(out, ignore_index=True)


def summarise(pt, variants, ps=None, runs=None):
    summ = {}
    for v in variants:
        summ[v] = {"desc": VARIANT_DESC.get(v, v)}
        for meth in ("hybrid", "st", "irls"):
            g = pt[(pt.variant == v) & (pt.method == meth)]
            if len(g):
                summ[v][meth] = e3.metrics(g)
        if ps is not None and v in set(ps.variant):
            q = ps[ps.variant == v]
            summ[v]["per_seed_st_E3D"] = {}
            for sd, gs in q.groupby("seed"):
                t = gs.rename(columns={"st_x": "pred_x", "st_y": "pred_y", "st_z": "pred_z"})
                summ[v]["per_seed_st_E3D"][int(sd)] = e3.metrics(t)["E_3D"]["mean"]
        if runs:
            rr = [r for r in runs if r["variant"] == v]
            if rr:
                summ[v]["n_params"] = rr[0]["n_params"]
                summ[v]["n_features"] = rr[0]["n_in"]
                summ[v]["train_time_s_per_model"] = float(np.mean([r["train_time_s"] for r in rr]))
    return summ


def table(summ, variants, fmt=e3.fmt):
    L = ["| set | description | hybrid E_XY | hybrid E_Z | **hybrid E_3D** | ST-XY E_XY | ST-XY E_3D | IRLS E_XY |",
         "|---|---|---|---|---|---|---|---|"]
    for v in variants:
        s = summ[v]
        L.append(f"| {v} | {s['desc']} | {fmt(s['hybrid']['E_XY'])} | {fmt(s['hybrid']['E_Z'])} | "
                 f"**{fmt(s['hybrid']['E_3D'])}** | {fmt(s['st']['E_XY'])} | {fmt(s['st']['E_3D'])} | "
                 f"{fmt(s['irls']['E_XY'])} |")
    return L


def stage_report(a):
    runs = pickle.load(open(RES / "st_runs.pkl", "rb"))
    pt, ps = preds_table(runs)
    pt = pd.concat([pt, a1_stored()], ignore_index=True)
    have = set(pt.variant)
    oof = json.loads((RES / "oof_report.json").read_text()) if (RES / "oof_report.json").exists() else {}
    eq = json.loads((RES / "equivalence.json").read_text()) if (RES / "equivalence.json").exists() else {}
    cols = ["variant", "method", "fold", "scene_index", "pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]
    # ---------------- Phase 2
    p2v = [v for v in ("P2", "P2_tta") if v in have]
    s2 = summarise(pt, p2v, ps, runs)
    p2 = pt[pt.variant.isin(p2v)][cols].sort_values(cols[:4])
    p2.to_csv(RES / "predictions.csv", index=False)
    s2_all = {"variants": s2, "oof_report": oof, "equivalence": eq, "notes": __doc__}
    (RES / "summary.json").write_text(json.dumps(s2_all, indent=1, default=float))
    ce = oof.get("centre_error", {})
    pdm = oof.get("per_drop", {})
    md = ["# Step 3B Phase 2 (frozen detector + encoder, ST on zero-GT-centre OOF features)", "",
          "Cell: pooled mean ± std of the 5 fold means (pooled median), mm; 96 scenes, 5 folds; ST = 3 seeds averaged, "
          "600 epochs, final epoch, drop subsampling U(0.6,1) + {id,hflip,vflip,rot180}, IRLS recomputed, no extra "
          "jitter. hybrid = IRLS XY + ST Z; ST-XY = ST residual XY + ST Z.", ""]
    md += table(s2, p2v)
    md += ["", "Reference (Step 3A, GT centres + TTA, hybrid): E_3D 5.14 ± 1.10 (3.76).", ""]
    if oof:
        md += ["## Detector + refinement (matched detections, Hungarian 4 mm on refined centres)", "",
               f"Detections {oof['n_det']}, GT drops {oof['n_gt']}, matched {oof['n_matched']} "
               f"(P {oof['precision']:.3f}, R {oof['recall']:.3f}).", "",
               "| centres | mean mm | median mm | p90 mm | p99 mm | σx px | σy px | robust σx/σy px | >1 mm | >2 mm |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for k in ("raw", "refined", "refined_tta"):
            c = ce[k]
            md.append(f"| {k} | {c['mean_mm']:.3f} | {c['median_mm']:.3f} | {c['p90_mm']:.3f} | {c['p99_mm']:.3f} | "
                      f"{c['sigma_px_x']:.2f} | {c['sigma_px_y']:.2f} | {c['robust_sigma_px_x']:.2f}/"
                      f"{c['robust_sigma_px_y']:.2f} | {100 * c['frac_gt_1mm']:.1f}% | {100 * c['frac_gt_2mm']:.1f}% |")
        md += ["", f"Encoder training jitter σ = {TRAIN_JITTER_PX:.0f} px/axis; measured raw σ / 8 px = "
               f"{ce['raw_sigma_over_train']:.2f} -> {'MISMATCH > 2x' if ce['flag_sigma_mismatch_gt2x'] else 'within 2x'}.",
               "", "Per-drop metrics:", "",
               "| encoder @ centres | n | axial mean / median ° | flip % | α MAE ° | W rel med % | L rel med % | tail rel med % |",
               "|---|---|---|---|---|---|---|---|"]
        for k, m in pdm.items():
            md.append(f"| {k} | {m['n']} | {m['dir_axial_mean']:.2f} / {m['dir_axial_median']:.2f} | "
                      f"{100 * m['flip_rate']:.2f} | {m['alpha_mae']:.2f} | {m['width_relerr_median_pct']:.2f} | "
                      f"{m['length_relerr_median_pct']:.2f} | {m['tail_relerr_median_pct']:.2f} |")
        vp = oof.get("valid_prob", {})
        md += ["", f"valid_prob: matched mean {vp.get('matched_mean', float('nan')):.3f}, unmatched (FP) mean "
               f"{vp.get('unmatched_mean') or float('nan'):.3f} (n={vp.get('n_unmatched')}); AUC valid "
               f"{vp.get('auc_matched_vs_fp', float('nan')):.3f}, AUC conf {vp.get('auc_conf_matched_vs_fp', float('nan')):.3f}."]
    if eq:
        md += ["", f"## Equivalence (PhysicsOriginNet.forward end-to-end vs CSV pipeline)", "",
               f"max |diff| {eq['max_abs_diff_mm']:.4g} mm (mean {eq['mean_abs_diff_mm']:.3g}), per method "
               f"{eq['per_method_max']}; {eq['n_scenes']} scenes; detection-count mismatches {eq['K_mismatch_scenes']}; "
               f"max refined-centre diff {eq['max_abs_centre_diff_mm']:.3g} mm."]
    lat = RES / "infer_fold0.json"
    if lat.exists():
        L = json.loads(lat.read_text())
        t = L["latency_ms"]
        md += ["", f"## Latency (scripts/infer_single_image.py, fold 0 val scene {L.get('scene_index')}, K = {L['K']})", "",
               f"Batch-1 end-to-end on {t['gpu']} ({'bf16' if t['bf16'] else 'fp32'}, image already on GPU): mean "
               f"{t['mean']:.1f} ms, median {t['median']:.1f} ms ({t['runs']} runs after {t['warmup']} warm-up); peak "
               f"{t['peak_mem_gb']:.2f} GB. Stage breakdown (mean, with cuda syncs, total {t['mean_synced']:.1f} ms): "
               + ", ".join(f"{k} {v['mean']:.1f}" for k, v in t["stages"].items()) + " ms.",
               f"Prediction on that scene: hybrid E_3D {L.get('E_3D_hybrid', float('nan')):.2f} mm."]
        s2_all["latency"] = L
        (RES / "summary.json").write_text(json.dumps(s2_all, indent=1, default=float))
    md += ["", "Notes: " + "standard stacking caveat -- a training scene's OOF features come from the detector/encoder of "
           "its own val fold (trained on folds including the current val fold); val inputs come from models that never "
           "saw them. Checkpoints: runs/step3b/phase2_frozen/fold{k}/physics_origin_net.pt."]
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    # ---------------- attribution
    av = [v for v in ("A1", "A1r", "A2", "A4b", "A3", "A4", "A5a", "P2") if v in have]
    sa = summarise(pt, av, ps, runs)
    RES_ATTR.mkdir(parents=True, exist_ok=True)
    pt[pt.variant.isin(av)][cols].sort_values(cols[:4]).to_csv(RES_ATTR / "predictions.csv", index=False)
    (RES_ATTR / "summary.json").write_text(json.dumps({"variants": sa, "notes": __doc__}, indent=1, default=float))
    md = ["# Step 3B error attribution (all 5 folds, OOF, same ST protocol, 3 seeds, final epoch)", "",
          "Cell: pooled mean ± std of fold means (pooled median), mm. A3/A4/A4b use only detections matched to GT "
          "(Hungarian 4 mm on refined centres; diagnostics-level oracle on WHICH drops are kept). A5 = P2.", ""]
    md += table(sa, av)
    if "A1" in sa and "A1r" in sa:
        md += ["", f"A1r reproduces the stored A1 hybrid E_3D: {sa['A1r']['hybrid']['E_3D']['mean']:.3f} vs "
               f"{sa['A1']['hybrid']['E_3D']['mean']:.3f} mm."]
    md += ["", "Step deltas (hybrid E_3D mean): " + "; ".join(
        f"{x}→{y} {sa[y]['hybrid']['E_3D']['mean'] - sa[x]['hybrid']['E_3D']['mean']:+.2f}"
        for x, y in [("A1", "A2"), ("A2", "A4b"), ("A4b", "A3"), ("A3", "A4"), ("A4", "A5a"), ("A5a", "P2")]
        if x in sa and y in sa)]
    (RES_ATTR / "summary.md").write_text("\n".join(md) + "\n")
    log.info("\n%s", (RES / "summary.md").read_text())
    log.info("\n%s", (RES_ATTR / "summary.md").read_text())


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["oof", "report_oof", "st", "assemble", "equiv", "report", "all"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--mem-frac", type=float, default=0.0)
    ap.add_argument("--oof-csv", default=None)
    ap.add_argument("--smoke", action="store_true", help="fold-0-only smoke (split the available scenes)")
    a = ap.parse_args()
    a.folds = [int(x) for x in a.folds.split(",")]
    a.seeds = [int(x) for x in a.seeds.split(",")]
    RES.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs/phase2_frozen.log"), logging.StreamHandler(sys.stdout)])
    log.info("args %s", vars(a))
    stages = ["oof", "report_oof", "st", "assemble", "equiv", "report"] if "all" in a.stages else a.stages
    for s in stages:
        t0 = time.time()
        log.info("==== stage %s", s)
        globals()[f"stage_{s}"](a)
        log.info("==== stage %s done (%.0fs)", s, time.time() - t0)


if __name__ == "__main__":
    main()
