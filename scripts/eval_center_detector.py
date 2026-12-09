"""Step 3B Task 1: OOF inference, per-fold threshold selection (train scenes only),
metrics, QC figures and latency for the drop-centre detector.

  python scripts/eval_center_detector.py            # full pipeline
  python scripts/eval_center_detector.py --skip-infer   # reuse oof_raw_detections.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts/models"))
import scene_augment as sa  # noqa: E402
from center_detector import DropCenterDetector  # noqa: E402

DATA = REPO / "data/drive_raw/expanded_public_trial_2500_20261111-105236"
RUNS = REPO / "runs/step3b/detector"
RES = REPO / "results/step3b/detector"
QC = REPO / "qc/step3b/detector"
H_PX, W_PX, PPM = 2970, 2100, 10.0
RAW_TAU = 0.05
TAU_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
MARGIN_GRID = [0, 25, 50, 75, 100, 125, 150, 160, 170, 180, 190, 200, 225, 250]
NMS_GRID = [0.0, 2.0, 3.0, 4.0]
BETA = 0.5


def folds():
    return json.loads((REPO / "data/meta/splits_5fold.json").read_text())["folds"]


# ----------------------------------------------------------------------------
def run_inference():
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(7.0 / 16.0)
    rows = []
    for k, f in folds().items():
        model = DropCenterDetector.from_checkpoint(RUNS / f"fold{k}" / "final.pt").to(dev).eval()
        for si in f["val"]:
            img = cv2.cvtColor(cv2.imread(str(DATA / "scenes" / f"scene_{si + 1:05d}.png")), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(img).permute(2, 0, 1)[None]
            c, p = model.detect(x, tau=RAW_TAU, k_max=150, r_nms_mm=0, margin_px=0)[0]
            c, p = c.cpu().numpy(), p.cpu().numpy()
            for j in np.argsort(-p):
                rows.append(dict(fold=int(k), scene_index=int(si), x_px=float(c[j, 0]),
                                 y_px=float(c[j, 1]), conf=float(p[j])))
        print(f"fold {k}: inference done", flush=True)
    df = pd.DataFrame(rows)
    df["det_id"] = df.groupby("scene_index").cumcount()
    return df


# ----------------------------------------------------------------------------
def scene_gt():
    """Per scene: candidate centres (px), drop ids, non-candidate centres, overlap neighbours,
    satellite distance map, main mask."""
    cand = pd.read_csv(DATA / "candidate_index.csv")
    allx = pd.read_csv(DATA / "index.csv")
    gt = {}
    for si in range(96):
        c = cand[cand.scene_index == si]
        a = allx[allx.scene_index == si]
        non = a[~a.drop_id.isin(c.drop_id)]
        s = sa.load_scene(si)
        mask, sat = s["mask"], s["sat_mask"]
        cxy = np.stack([c.center_mm_x.values * PPM, H_PX - c.center_mm_y.values * PPM], 1)
        nxy = np.stack([non.center_mm_x.values * PPM, H_PX - non.center_mm_y.values * PPM], 1)
        sat_near = ndimage.distance_transform_edt(sat == 0) <= 1.0 * PPM  # within 1 mm of a satellite px
        # overlap neighbours: 2-px dilated main+sat of each candidate touching another instance
        neigh = {}
        ids = c.instance_id.values
        sl = ndimage.find_objects(np.maximum(mask, sat).astype(np.int32))
        ker = np.ones((5, 5), np.uint8)
        for iid in ids:
            s_ = sl[iid - 1] if iid - 1 < len(sl) else None
            if s_ is None:
                neigh[iid] = set()
                continue
            y0, y1 = max(s_[0].start - 3, 0), min(s_[0].stop + 3, H_PX)
            x0, x1 = max(s_[1].start - 3, 0), min(s_[1].stop + 3, W_PX)
            m, st = mask[y0:y1, x0:x1], sat[y0:y1, x0:x1]
            own = ((m == iid) | (st == iid)).astype(np.uint8)
            dl = cv2.dilate(own, ker) > 0
            others = set(np.unique(m[dl])) | set(np.unique(st[dl]))
            neigh[iid] = {int(o) for o in others if o not in (0, iid)}
        gt[si] = dict(cand_xy=cxy, cand_drop=c.drop_id.values, cand_iid=ids,
                      non_xy=nxy, sat_near=sat_near, mask=mask, neigh=neigh)
    return gt


def hungarian(det_xy, gt_xy, radius_px):
    """Returns (det_match (N,) gt index or -1, dist (N,))."""
    dm = -np.ones(len(det_xy), int)
    dd = np.full(len(det_xy), np.nan)
    if len(det_xy) == 0 or len(gt_xy) == 0:
        return dm, dd
    D = np.linalg.norm(det_xy[:, None] - gt_xy[None], axis=2)
    r, c = linear_sum_assignment(np.where(D <= radius_px, D, 1e9))
    ok = D[r, c] <= radius_px
    dm[r[ok]] = c[ok]
    dd[r[ok]] = D[r[ok], c[ok]]
    return dm, dd


def greedy_nms_mask(xy, conf, r_px):
    """xy sorted by conf descending; keep mask of greedy distance NMS."""
    keep = np.ones(len(xy), bool)
    if r_px <= 0 or len(xy) < 2:
        return keep
    D = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    for i in range(len(xy)):
        if keep[i]:
            sup = D[i] < r_px
            sup[: i + 1] = False
            keep &= ~sup
    return keep


def filter_mask(d, margin, nms_mm):
    xy = d[["x_px", "y_px"]].values
    m = (xy[:, 0] >= margin) & (xy[:, 0] <= W_PX - margin) & (xy[:, 1] >= margin) & (xy[:, 1] <= H_PX - margin)
    keep = np.zeros(len(d), bool)
    idx = np.where(m)[0]
    keep[idx[greedy_nms_mask(xy[idx], d.conf.values[idx], nms_mm * PPM)]] = True
    return keep


def scene_counts(d, gt_xy, radius_px=40.0):
    """TP/FP/FN for every (margin, nms, tau) combination of one scene -> (M, N, T, 3)."""
    d = d.sort_values("conf", ascending=False)
    out = np.zeros((len(MARGIN_GRID), len(NMS_GRID), len(TAU_GRID), 3), np.int64)
    for a, mg in enumerate(MARGIN_GRID):
        for b, nm in enumerate(NMS_GRID):
            km = filter_mask(d, mg, nm)
            xy = d[["x_px", "y_px"]].values[km]
            cf = d.conf.values[km]
            for t, tau in enumerate(TAU_GRID):
                sel = xy[cf >= tau - 1e-9]
                dm, _ = hungarian(sel, gt_xy, radius_px)
                tp = int((dm >= 0).sum())
                out[a, b, t] = (tp, len(sel) - tp, len(gt_xy) - tp)
    return out


def fbeta(tp, fp, fn, beta=BETA):
    p = tp / np.maximum(tp + fp, 1)
    r = tp / np.maximum(tp + fn, 1)
    b2 = beta * beta
    return (1 + b2) * p * r / np.maximum(b2 * p + r, 1e-12)


# ----------------------------------------------------------------------------
def fp_type(q, gt, matched_iids):
    x, y = q
    xi, yi = int(np.clip(np.floor(x), 0, W_PX - 1)), int(np.clip(np.floor(y), 0, H_PX - 1))
    if gt["sat_near"][yi, xi]:
        return "satellite"
    iid = int(gt["mask"][yi, xi])
    if iid in matched_iids:
        return "merged"
    cxy = gt["cand_xy"]
    pos = {int(i): j for j, i in enumerate(gt["cand_iid"])}
    for i, nb in gt["neigh"].items():
        for o in nb:
            if o in pos and i < o:
                a, b = cxy[pos[i]], cxy[pos[o]]
                ab = b - a
                t = np.clip(np.dot(np.array(q) - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
                if 0 < t < 1 and np.linalg.norm(np.array(q) - (a + t * ab)) <= 3.0 * PPM:
                    return "merged"
    if len(gt["non_xy"]) and np.linalg.norm(gt["non_xy"] - np.array(q), axis=1).min() <= 4.0 * PPM:
        return "truncated"
    return "other"


def prf(tp, fp, fn):
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), precision=P, recall=R,
                f1=2 * P * R / max(P + R, 1e-12), f05=float(fbeta(tp, fp, fn)))


# ----------------------------------------------------------------------------
def measure_latency(n_warm=10, n_run=40):
    dev = torch.device("cuda")
    model = DropCenterDetector.from_checkpoint(RUNS / "fold0" / "final.pt").to(dev).eval()
    img = cv2.cvtColor(cv2.imread(str(DATA / "scenes" / "scene_00001.png")), cv2.COLOR_BGR2RGB)
    xc = torch.from_numpy(img).permute(2, 0, 1)[None].contiguous().pin_memory()
    xg = xc.to(dev)
    res = {}
    for name, src in [("gpu_resident_uint8", xg), ("incl_h2d_pinned_uint8", xc)]:
        ts = []
        for i in range(n_warm + n_run):
            torch.cuda.synchronize()
            t = time.perf_counter()
            c, p = model.detect(src)[0]
            _ = c.cpu()
            torch.cuda.synchronize()
            if i >= n_warm:
                ts.append((time.perf_counter() - t) * 1e3)
        res[name] = dict(mean_ms=float(np.mean(ts)), median_ms=float(np.median(ts)),
                         p90_ms=float(np.percentile(ts, 90)))
    res["note"] = ("batch 1, RTX 4080 SUPER (shared with another training job), bf16 autocast, "
                   "full-res 2970x2100 uint8 input incl. internal letterbox resize + decode")
    return res


# ----------------------------------------------------------------------------
def qc_figure(df, gt, scenes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(scenes), figsize=(7 * len(scenes), 10))
    for ax, si in zip(np.atleast_1d(axes), scenes):
        img = cv2.cvtColor(cv2.imread(str(DATA / "scenes" / f"scene_{si + 1:05d}.png")), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        g = gt[si]
        d = df[(df.scene_index == si) & df.kept]
        matched = set(d.matched_drop_id.dropna().astype(int))
        for (x, y), did in zip(g["cand_xy"], g["cand_drop"]):
            col = "lime" if did in matched else "red"
            ax.add_patch(plt.Circle((x, y), 40, fill=False, ec=col, lw=1.5 if col == "lime" else 2.5))
        for x, y in g["non_xy"]:
            ax.plot(x, y, "s", mfc="none", mec="gray", ms=6)
        tp = d[d.matched_drop_id.notna()]
        ax.plot(tp.x_px, tp.y_px, "x", color="blue", ms=7, mew=1.5)
        fpd = d[d.matched_drop_id.isna()]
        ax.plot(fpd.x_px, fpd.y_px, "x", color="orange", ms=12, mew=3)
        for _, r in fpd.iterrows():
            ax.text(r.x_px + 25, r.y_px - 25, r.fp_type, color="orange", fontsize=8, weight="bold")
        nmiss = len(g["cand_xy"]) - len(matched)
        ax.set_title(f"scene {si} (fold {int(d.fold.iloc[0]) if len(d) else '?'}): "
                     f"{len(g['cand_xy'])} GT, {len(tp)} TP, {len(fpd)} FP, {nmiss} missed", fontsize=11)
        ax.set_axis_off()
    fig.suptitle("GT candidates: green circle = found, red = missed; grey square = truncated/non-candidate; "
                 "x blue = matched detection, x orange = FP (type)", fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def curve_figure(curve, taus_k, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve.tau, curve.recall, label="recall (4 mm)")
    ax.plot(curve.tau, curve.precision, label="precision (4 mm)")
    ax.plot(curve.tau, curve.f1, label="F1", ls="--")
    ax.plot(curve.tau, curve.f05, label="F0.5", ls=":")
    for t in taus_k:
        ax.axvline(t, color="gray", lw=0.7)
    ax.set_xlabel("confidence threshold tau (each fold's margin / NMS)")
    ax.set_ylim(0.5, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("OOF detector: P/R vs threshold (grey = selected tau_k)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-infer", action="store_true")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--res", default=None)
    ap.add_argument("--qc", default=None)
    a = ap.parse_args()
    global RUNS, RES, QC
    RUNS = Path(a.runs) if a.runs else RUNS
    RES = Path(a.res) if a.res else RES
    QC = Path(a.qc) if a.qc else QC
    cv2.setNumThreads(4)
    RES.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    raw_path = RES / "oof_raw_detections.csv"
    if a.skip_infer:
        raw = pd.read_csv(raw_path)
    else:
        raw = run_inference()
        raw.to_csv(raw_path, index=False)
    print(f"raw detections: {len(raw)}", flush=True)
    gt = scene_gt()
    print("gt loaded", flush=True)
    fo = folds()
    scene_fold = {si: int(k) for k, f in fo.items() for si in f["val"]}

    # ---- per-scene count tables for every (margin, nms, tau)
    counts = {si: scene_counts(raw[raw.scene_index == si], gt[si]["cand_xy"]) for si in range(96)}
    print("count tables done", flush=True)
    sel = {}
    for k, f in fo.items():
        tot = sum(counts[si] for si in f["train"])
        F = fbeta(tot[..., 0], tot[..., 1], tot[..., 2])
        a_, b_, t_ = np.unravel_index(np.argmax(F), F.shape)
        sel[int(k)] = dict(tau=float(TAU_GRID[t_]), margin_px=float(MARGIN_GRID[a_]),
                           r_nms_mm=float(NMS_GRID[b_]), train_f05=float(F[a_, b_, t_]),
                           train_prf=prf(*tot[a_, b_, t_]))
        print(f"fold {k}: {sel[int(k)]}", flush=True)

    # ---- apply to val scenes, match, type FPs
    out_rows = []
    match2 = []
    for si in range(96):
        k = scene_fold[si]
        s = sel[k]
        d = raw[raw.scene_index == si].sort_values("conf", ascending=False).copy()
        km = filter_mask(d, s["margin_px"], s["r_nms_mm"]) & (d.conf.values >= s["tau"] - 1e-9)
        d["kept"] = km
        g = gt[si]
        xy = d[["x_px", "y_px"]].values
        dm, dd = hungarian(xy[km], g["cand_xy"], 40.0)
        dm2, _ = hungarian(xy[km], g["cand_xy"], 20.0)
        mid = np.full(len(d), np.nan)
        mdist = np.full(len(d), np.nan)
        m2 = np.zeros(len(d), bool)
        ki = np.where(km)[0]
        mid[ki[dm >= 0]] = g["cand_drop"][dm[dm >= 0]]
        mdist[ki[dm >= 0]] = dd[dm >= 0] / PPM
        m2[ki[dm2 >= 0]] = True
        d["matched_drop_id"] = mid
        d["match_dist_mm"] = mdist
        d["matched_2mm"] = m2
        matched_iids = {int(g["cand_iid"][j]) for j in dm[dm >= 0]}
        ft = [""] * len(d)
        for j in ki[dm < 0]:
            ft[j] = fp_type(xy[j], g, matched_iids)
        d["fp_type"] = ft
        match2.append(dict(scene_index=si, fold=k, n_gt=len(g["cand_xy"]), tp2=int(m2.sum()),
                           n_kept=int(km.sum())))
        out_rows.append(d)
    df = pd.concat(out_rows).sort_values(["fold", "scene_index", "det_id"])
    df["x_mm"] = df.x_px / PPM
    df["y_mm"] = (H_PX - df.y_px) / PPM
    cols = ["fold", "scene_index", "det_id", "x_px", "y_px", "x_mm", "y_mm", "conf", "kept",
            "matched_drop_id", "match_dist_mm", "matched_2mm", "fp_type"]
    df = df[cols]
    df["matched_drop_id"] = df.matched_drop_id.astype("Int64")
    df.to_csv(RES / "oof_detections.csv", index=False)

    # ---- per-drop table (misses, overlap)
    cand = pd.read_csv(DATA / "candidate_index.csv")
    ov = pd.read_csv(REPO / "results/step3a/convnext_small/oof_drop_preds.csv")[["scene_index", "drop_id", "overlap"]]
    cand = cand.merge(ov, on=["scene_index", "drop_id"], how="left")
    rec_ov = []
    for _, r in cand.iterrows():
        g = gt[r.scene_index]
        rec_ov.append(len(g["neigh"][int(r.instance_id)]) > 0)
    cand["overlap_recomputed"] = rec_ov
    kept = df[df.kept]
    found = kept.dropna(subset=["matched_drop_id"])
    fset = set(zip(found.scene_index, found.matched_drop_id.astype(int)))
    cand["found_4mm"] = [(s, d) in fset for s, d in zip(cand.scene_index, cand.drop_id)]
    f2 = kept[kept.matched_2mm]
    cand["fold"] = cand.scene_index.map(scene_fold)

    # ---- metrics
    def block(dsub, csub):
        kk = dsub[dsub.kept]
        tp = int(kk.matched_drop_id.notna().sum())
        tp2 = int(kk.matched_2mm.sum())
        n_gt = len(csub)
        e = kk.match_dist_mm.dropna().values
        return dict(n_scenes=int(csub.scene_index.nunique()), n_gt=n_gt, n_kept=int(len(kk)),
                    at_4mm=prf(tp, len(kk) - tp, n_gt - tp), at_2mm=prf(tp2, len(kk) - tp2, n_gt - tp2),
                    centre_err_mm=dict(mean=float(e.mean()), median=float(np.median(e)),
                                       p90=float(np.percentile(e, 90))) if len(e) else None,
                    fp_by_type={t: int((kk.fp_type == t).sum()) for t in ["satellite", "merged", "truncated", "other"]})

    metrics = dict(overall=block(df, cand), per_fold={})
    for k in range(5):
        metrics["per_fold"][str(k)] = dict(selection=sel[k], **block(df[df.fold == k], cand[cand.fold == k]))
    # miss rates by overlap
    for col in ["overlap", "overlap_recomputed"]:
        sub = {}
        for v, name in [(False, "isolated"), (True, "overlapping")]:
            c = cand[cand[col] == v]
            sub[name] = dict(n=int(len(c)), missed=int((~c.found_4mm).sum()),
                             miss_rate=float((~c.found_4mm).mean()) if len(c) else None)
        metrics[f"missed_by_{col}"] = sub
    metrics["overlap_flag_agreement"] = float((cand.overlap == cand.overlap_recomputed).mean())
    # centre-error distribution in native px (matched @4mm)
    mm = found.merge(cand[["scene_index", "drop_id", "center_mm_x", "center_mm_y"]],
                     left_on=["scene_index", "matched_drop_id"], right_on=["scene_index", "drop_id"])
    dx = mm.x_px.values - mm.center_mm_x.values * PPM
    dy = mm.y_px.values - (H_PX - mm.center_mm_y.values * PPM)
    rr = np.hypot(dx, dy)
    mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))  # noqa: E731
    metrics["centre_err_px"] = dict(
        n=int(len(rr)), mean_dx=float(dx.mean()), mean_dy=float(dy.mean()),
        sigma_dx=float(dx.std()), sigma_dy=float(dy.std()),
        robust_sigma_dx=mad(dx), robust_sigma_dy=mad(dy),
        radial_p50=float(np.percentile(rr, 50)), radial_p90=float(np.percentile(rr, 90)),
        radial_p99=float(np.percentile(rr, 99)), radial_max=float(rr.max()),
        frac_le_8px=float((rr <= 8).mean()), frac_le_16px=float((rr <= 16).mean()),
        note="native px (0.1 mm); detection - GT, matched at 4 mm (40 px)")
    np.save(RES / "centre_err_px_dxdy.npy", np.stack([dx, dy], 1))

    # ---- recall curve vs threshold (each fold's margin/nms)
    crow = []
    for t, tau in enumerate(TAU_GRID):
        tot = np.zeros(3, np.int64)
        for si in range(96):
            s = sel[scene_fold[si]]
            tot += counts[si][MARGIN_GRID.index(int(s["margin_px"])), NMS_GRID.index(s["r_nms_mm"]), t]
        crow.append(dict(tau=tau, **prf(*tot)))
    curve = pd.DataFrame(crow)
    curve.to_csv(RES / "recall_vs_threshold.csv", index=False)
    curve_figure(curve, [sel[k]["tau"] for k in range(5)], QC / "recall_vs_threshold.png")

    # ---- latency
    metrics["latency_ms"] = measure_latency()
    metrics["config"] = dict(raw_tau=RAW_TAU, match_radius_mm=[4.0, 2.0], selection="F0.5 on OOF dets of "
                             "each fold's TRAINING scenes", tau_grid=[float(TAU_GRID[0]), float(TAU_GRID[-1]), 0.01],
                             margin_grid_px=MARGIN_GRID, r_nms_grid_mm=NMS_GRID,
                             model=json.loads(json.dumps(DropCenterDetector.from_checkpoint(
                                 RUNS / "fold0" / "final.pt").config, default=str)))
    (RES / "detector_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    # ---- store selection in checkpoints
    for k in range(5):
        p = RUNS / f"fold{k}" / "final.pt"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        s = sel[k]
        ck["config"].update(tau=s["tau"], margin_px=s["margin_px"],
                            r_nms_mm=(s["r_nms_mm"] if s["r_nms_mm"] > 0 else None))
        ck["tau_selection"] = s
        torch.save(ck, p)

    # ---- QC figure: scenes with most errors / median / dense, one per distinct fold where possible
    ps = pd.DataFrame(match2)
    err = df[df.kept & df.matched_drop_id.isna()].groupby("scene_index").size()
    miss = cand[~cand.found_4mm].groupby("scene_index").size()
    ps["errors"] = ps.scene_index.map(err).fillna(0) + ps.scene_index.map(miss).fillna(0)
    worst = int(ps.sort_values(["errors", "n_gt"], ascending=False).scene_index.iloc[0])
    dense = int(ps[ps.scene_index != worst].sort_values("n_gt", ascending=False).scene_index.iloc[0])
    med = ps[~ps.scene_index.isin([worst, dense])]
    medi = int(med.iloc[(med.n_gt - med.n_gt.median()).abs().argsort().iloc[0]].scene_index)
    qc_figure(df, gt, [worst, dense, medi], QC / "qc_val_scenes.png")
    write_md(metrics, sel, [worst, dense, medi])
    print(json.dumps(metrics["overall"], indent=1))


def write_md(m, sel, qc_scenes):
    o = m["overall"]
    L = ["# Step 3B Task 1 - drop-centre detector (5-fold OOF)", "",
         "Model: `scripts/models/center_detector.py` DropCenterDetector (convnext_tiny + FPN, stride-4 "
         "heatmap + offset, letterbox long edge 1024). Final-epoch weights; tau_k / margin / r_nms chosen "
         "by F0.5 (4 mm Hungarian) on the OOF detections of each fold's TRAINING scenes only.", "",
         "## Overall (96 scenes, 2620 candidate drops)", "",
         "| match radius | P | R | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|"]
    for r in ["at_4mm", "at_2mm"]:
        x = o[r]
        L.append(f"| {r[3:]} | {x['precision']:.4f} | {x['recall']:.4f} | {x['f1']:.4f} | {x['tp']} | {x['fp']} | {x['fn']} |")
    e = o["centre_err_mm"]
    L += ["", f"Matched centre error (mm): mean {e['mean']:.3f}, median {e['median']:.3f}, p90 {e['p90']:.3f}", ""]
    c = m["centre_err_px"]
    L += ["## Centre-error distribution (native px, det - GT)", "",
          f"n={c['n']}; bias dx {c['mean_dx']:+.2f}, dy {c['mean_dy']:+.2f}; sigma dx {c['sigma_dx']:.2f}, "
          f"dy {c['sigma_dy']:.2f} (robust 1.4826*MAD: {c['robust_sigma_dx']:.2f}, {c['robust_sigma_dy']:.2f}); "
          f"radial p50 {c['radial_p50']:.2f}, p90 {c['radial_p90']:.2f}, p99 {c['radial_p99']:.2f}, max {c['radial_max']:.1f}; "
          f"frac <= 8 px {c['frac_le_8px']:.3f}, <= 16 px {c['frac_le_16px']:.3f}", ""]
    L += ["## Missed drops by overlap", "", "| flag | isolated n / missed / rate | overlapping n / missed / rate |", "|---|---|---|"]
    for col in ["overlap", "overlap_recomputed"]:
        x = m[f"missed_by_{col}"]
        L.append(f"| {col} | {x['isolated']['n']} / {x['isolated']['missed']} / {x['isolated']['miss_rate']:.4f} | "
                 f"{x['overlapping']['n']} / {x['overlapping']['missed']} / {x['overlapping']['miss_rate']:.4f} |")
    L += [f"", f"(step3a `overlap` vs recomputed flag agreement: {m['overlap_flag_agreement']:.3f})", "",
          "## FP by type (kept, unmatched @4 mm)", "", "| satellite | merged | truncated | other |", "|---|---|---|---|",
          "| " + " | ".join(str(o["fp_by_type"][t]) for t in ["satellite", "merged", "truncated", "other"]) + " |", "",
          "## Per fold", "", "| fold | tau | margin px | r_nms mm | train F0.5 | val P@4 | R@4 | F1@4 | P@2 | R@2 | F1@2 | med err mm |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, f in m["per_fold"].items():
        s = f["selection"]
        L.append(f"| {k} | {s['tau']:.2f} | {s['margin_px']:.0f} | {s['r_nms_mm']:.0f} | {s['train_f05']:.4f} | "
                 f"{f['at_4mm']['precision']:.4f} | {f['at_4mm']['recall']:.4f} | {f['at_4mm']['f1']:.4f} | "
                 f"{f['at_2mm']['precision']:.4f} | {f['at_2mm']['recall']:.4f} | {f['at_2mm']['f1']:.4f} | "
                 f"{f['centre_err_mm']['median']:.3f} |")
    lt = m["latency_ms"]
    L += ["", "## Latency (batch 1, full-res input, incl. resize + decode)", "",
          f"GPU-resident uint8: median {lt['gpu_resident_uint8']['median_ms']:.1f} ms; incl. H2D from pinned: "
          f"median {lt['incl_h2d_pinned_uint8']['median_ms']:.1f} ms. {lt['note']}", "",
          f"QC: qc/step3b/detector/qc_val_scenes.png (scenes {qc_scenes}), qc/step3b/detector/recall_vs_threshold.png"]
    (RES / "detector_metrics.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
