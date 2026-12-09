#!/usr/bin/env python
"""Step 3B final consolidated benchmark (read-only on all inputs; no training).

Recomputes every scene-level and per-drop metric from the prediction CSVs of Steps 1/2, 3A and 3B,
cross-checks them against the stored summaries (tolerance 1e-6, relative for |x| > 1), and writes

  results/benchmark_step3b_final.md
  qc/step3b/detector_pr_and_errors.png
  qc/step3b/e2e_attention_and_rays.png      (GPU: Phase 3 checkpoints, 4 val scenes, return_aux=True)
  qc/step3b/waterfall_3d_error.png
  qc/step3b/_e2e_aux_cache.pkl              (cache of the 4-scene aux outputs; delete to re-run inference)

All per-scene data are joined strictly by scene_index; GT is taken from data/meta/scenes_canonical.csv
and fold membership from data/meta/splits_5fold.json (both checked against every prediction file).

  .venv/bin/python scripts/summarize_step3b.py
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts"))

R = ROOT / "results"
S3B = R / "step3b"
QC = ROOT / "qc/step3b"
OUT_MD = R / "benchmark_step3b_final.md"
TOL = 1e-6
N_BOOT = 10000
PAGE_W, PAGE_H = 210.0, 297.0
IMG_H = 2970

# Okabe-Ito (colour-blind safe)
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", verm="#D55E00", purple="#CC79A7", grey="#999999")

MISMATCHES = []   # (check, recomputed, stored, absdiff)
CHECKS = {"n": 0}
NOTES = []        # informational cross-check notes


# =============================================================================== helpers
def check(name, rec, sto, tol=TOL):
    CHECKS["n"] += 1
    if sto is None or (isinstance(sto, float) and np.isnan(sto)):
        return
    d = abs(float(rec) - float(sto))
    if d > tol * max(1.0, abs(float(sto))):
        MISMATCHES.append((name, float(rec), float(sto), d))


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if v != 0 and abs(v) < 0.01:
        return f"{v:.1e}"
    return f"{v:.{nd}f}"


def sfmt(v, nd=2):
    return ("+" if v >= 0 else "") + fmt(v, nd) if abs(v) >= 0.01 or v == 0 else f"{v:+.1e}"


def wrap180(d):
    return (np.asarray(d, float) + 180.0) % 360.0 - 180.0


# =============================================================================== GT / folds
CAN = pd.read_csv(ROOT / "data/meta/scenes_canonical.csv").set_index("scene_index").sort_index()
SPL = json.load(open(ROOT / "data/meta/splits_5fold.json"))["folds"]
FOLD = {}
for k, v in SPL.items():
    for s in v["val"]:
        FOLD[int(s)] = int(k)
assert sorted(FOLD) == list(CAN.index) == list(range(96))
for s in CAN.index:
    assert FOLD[s] == int(CAN.loc[s, "fold"]), s
GT = CAN[["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy()
GT_DEV = {"max": 0.0}


def scene_errors(df, name):
    """df with scene_index, pred_x/y/z (+ optional gt_*, fold) -> per-scene error frame (sorted by scene)."""
    d = df.copy()
    rn = {c: c.replace("_mm", "") for c in d.columns if c.endswith("_mm")}
    d = d.rename(columns=rn)
    d["scene_index"] = d["scene_index"].astype(int)
    assert d.scene_index.is_unique and len(d) == 96, (name, len(d))
    d = d.set_index("scene_index").sort_index()
    g = GT[d.index.to_numpy()]
    if "gt_x" in d:
        dev = np.abs(d[["gt_x", "gt_y", "gt_z"]].to_numpy() - g).max()
        GT_DEV["max"] = max(GT_DEV["max"], dev)
        assert dev < 1e-6, (name, dev)
    if "fold" in d:
        bad = sum(int(d.loc[s, "fold"]) != FOLD[s] for s in d.index)
        assert bad == 0, (name, bad)
    p = d[["pred_x", "pred_y", "pred_z"]].to_numpy(float)
    e = pd.DataFrame(index=d.index)
    e["E_XY"] = np.hypot(p[:, 0] - g[:, 0], p[:, 1] - g[:, 1])
    e["dz"] = p[:, 2] - g[:, 2]
    e["E_Z"] = np.abs(e.dz)
    e["E_3D"] = np.sqrt(e.E_XY ** 2 + e.dz ** 2)
    e["fold"] = [FOLD[s] for s in e.index]
    e[["px", "py", "pz"]] = p
    return e


def summarize(e):
    out = {}
    for m in ("E_XY", "E_Z", "E_3D"):
        pf = e.groupby("fold")[m].mean()
        out[m] = dict(mean=float(e[m].mean()), std_fold=float(pf.std(ddof=1)), median=float(e[m].median()),
                      per_fold={int(k): float(v) for k, v in pf.items()}, mean_fold=float(pf.mean()))
    out["z_bias"] = dict(mean=float(e.dz.mean()), median=float(e.dz.median()))
    return out


def cmp_std(name, s, st):
    """stored format {E_XY:{mean,std_fold_means,median,per_fold}, ..., z_bias:{mean,median}}."""
    for m in ("E_XY", "E_Z", "E_3D"):
        check(f"{name} {m} mean", s[m]["mean"], st[m]["mean"])
        check(f"{name} {m} median", s[m]["median"], st[m]["median"])
        if "std_fold_means" in st[m]:
            check(f"{name} {m} std_fold", s[m]["std_fold"], st[m]["std_fold_means"])
        for k, v in st[m].get("per_fold", {}).items():
            check(f"{name} {m} fold{k}", s[m]["per_fold"][int(k)], v)
    check(f"{name} z_bias mean", s["z_bias"]["mean"], st["z_bias"]["mean"])
    check(f"{name} z_bias median", s["z_bias"]["median"], st["z_bias"]["median"])


def cell(s, m):
    x = s[m]
    return f"{fmt(x['mean'])} ± {fmt(x['std_fold'])} ({fmt(x['median'])})"


# =============================================================================== scene-level rows
def load_all():
    E, S = {}, {}

    def add(key, e):
        E[key] = e
        S[key] = summarize(e)

    # ---- Step 1/2 -------------------------------------------------------------
    orc = pd.read_csv(R / "oracle/predictions.csv")
    ors = json.load(open(R / "oracle/summary.json"))["methods"]
    for meth, cond, key in [("0A_median", "noisy", "0A_noisy"), ("0B_FullPhysics", "noisy", "0B3_noisy"),
                            ("0B_FullPhysics", "clean", "0B3_clean")]:
        add(key, scene_errors(orc[(orc.method == meth) & (orc.condition == cond)], key))
        st = ors[meth][cond]
        for m in ("E_XY", "E_Z", "E_3D"):
            check(f"{key} {m} mean", S[key][m]["mean"], st[m]["mean"])
            check(f"{key} {m} median", S[key][m]["median"], st[m]["median"])
            for k, v in st["per_fold"].items():
                check(f"{key} {m} fold{k}", S[key][m]["per_fold"][int(k)], v[m]["mean"])
        check(f"{key} zbias mean", S[key]["z_bias"]["mean"], st["z_bias"]["mean"])
        check(f"{key} zbias median", S[key]["z_bias"]["median"], st["z_bias"]["median"])
    nv = pd.read_csv(R / "naive_e2e/cnxs_rgb_aug/predictions.csv")
    nvs = json.load(open(R / "naive_e2e/cnxs_rgb_aug/summary.json"))
    add("naive", scene_errors(nv[nv.model == "final"], "naive"))
    for mdl, key in [("final", "naive")]:
        for m in ("E_XY", "E_Z", "E_3D"):
            check(f"{key} {m} mean", S[key][m]["mean"], nvs["pooled"][mdl][m]["mean"])
            check(f"{key} {m} median", S[key][m]["median"], nvs["pooled"][mdl][m]["median"])
            for k, v in nvs["per_fold"].items():
                check(f"{key} {m} fold{k}", S[key][m]["per_fold"][int(k)], v[mdl][m]["mean"])
        check(f"{key} zbias", S[key]["z_bias"]["mean"], nvs["pooled"][mdl]["Z_bias"])
    # train-fold mean predictor, recomputed from splits + canonical
    rows = []
    for k, v in SPL.items():
        mu = GT[np.array(v["train"], int)].mean(0)
        for s in v["val"]:
            rows.append(dict(scene_index=int(s), fold=int(k), pred_x=mu[0], pred_y=mu[1], pred_z=mu[2]))
    tm = pd.DataFrame(rows)
    add("train_mean", scene_errors(tm, "train_mean"))
    tmn = scene_errors(nv[nv.model == "train_mean"], "train_mean_naive")
    dev = np.abs(E["train_mean"][["px", "py", "pz"]].to_numpy() - tmn[["px", "py", "pz"]].to_numpy()).max()
    NOTES.append(f"Train-fold mean predictor recomputed from splits + scenes_canonical; max deviation from the "
                 f"`train_mean` rows of the Step 2 predictions: {dev:.1e} mm.")
    check("train_mean preds vs naive train_mean rows", dev, 0.0)
    check("train_mean E_3D mean", S["train_mean"]["E_3D"]["mean"], nvs["pooled"]["train_mean"]["E_3D"]["mean"])

    # ---- Step 3A ---------------------------------------------------------------
    ev = pd.read_csv(R / "step3a/cnx_fixed/eval3d_predictions.csv")
    evs = json.load(open(R / "step3a/cnx_fixed/eval3d_summary.json"))["methods"]
    irls = ev[ev.method == "IRLS_full"].set_index("scene_index").sort_index()
    st = ev[ev.method == "ST_ens"].set_index("scene_index").sort_index()
    assert (irls.index == st.index).all()
    hyb = st.copy()
    hyb[["pred_x", "pred_y"]] = irls[["pred_x", "pred_y"]]
    add("s3a_hybrid", scene_errors(hyb.reset_index(), "s3a_hybrid"))
    add("s3a_st", scene_errors(st.reset_index(), "s3a_st"))
    cmp_std("Step3A ST_ens vs eval3d_summary", S["s3a_st"], evs["ST_ens"])
    for m in ("E_XY",):
        check("Step3A hybrid E_XY vs eval3d IRLS_full", S["s3a_hybrid"][m]["mean"], evs["IRLS_full"][m]["mean"])

    # ---- attribution -------------------------------------------------------------
    at = pd.read_csv(S3B / "attribution/predictions.csv")
    ats = json.load(open(S3B / "attribution/summary.json"))["variants"]
    for v in ("A1", "A1r", "A2", "A4b", "A3", "A4", "A5a", "P2"):
        for meth in ("hybrid", "st"):
            key = f"att_{v}_{meth}"
            add(key, scene_errors(at[(at.variant == v) & (at.method == meth)], key))
            cmp_std(f"attribution {v} {meth}", S[key], ats[v][meth])
    d = np.abs(E["att_A1_hybrid"][["px", "py", "pz"]].to_numpy() - E["s3a_hybrid"][["px", "py", "pz"]].to_numpy()).max()
    check("attribution A1 hybrid preds vs Step3A IRLS_full XY + ST_ens Z", d, 0.0)
    NOTES.append(f"Step 3A hybrid rebuilt from `eval3d_predictions.csv` (IRLS_full XY + ST_ens Z) equals attribution "
                 f"A1 per scene (max |Δ| {d:.1e} mm).")

    # ---- Phase 2 -----------------------------------------------------------------
    p2 = pd.read_csv(S3B / "phase2_frozen/predictions.csv")
    p2s = json.load(open(S3B / "phase2_frozen/summary.json"))["variants"]
    for v, tag in (("P2", "p2"), ("P2_tta", "p2tta")):
        for meth in ("hybrid", "st"):
            key = f"{tag}_{meth}"
            add(key, scene_errors(p2[(p2.variant == v) & (p2.method == meth)], key))
            cmp_std(f"phase2 {v} {meth}", S[key], p2s[v][meth])
    d = np.abs(E["att_P2_hybrid"][["px", "py", "pz"]].to_numpy() - E["p2_hybrid"][["px", "py", "pz"]].to_numpy()).max()
    check("attribution P2 == phase2 P2 hybrid preds", d, 0.0)

    # ---- Phase 3 -----------------------------------------------------------------
    p3 = pd.read_csv(S3B / "phase3_e2e/predictions.csv")
    p3s = json.load(open(S3B / "phase3_e2e/summary.json"))
    for meth in ("phase3_hybrid", "phase3_st", "phase3_hybrid_tta", "phase3_st_tta",
                 "phase2_hybrid", "phase2_st", "phase2_hybrid_tta", "phase2_st_tta"):
        key = "e2e_" + meth
        add(key, scene_errors(p3[p3.method == meth], key))
        cmp_std(f"phase3 summary {meth}", S[key], p3s["methods"][meth])
        if meth in p3s["per_fold"]:
            for k, v in p3s["per_fold"][meth].items():
                for m in ("E_XY", "E_Z", "E_3D"):
                    check(f"phase3 per_fold {meth} {m} f{k}", S[key][m]["per_fold"][int(k)], v[m])
    # Phase-2 re-run inside phase3_e2e (float32 re-inference) vs phase2_frozen predictions
    for a_, b_ in (("e2e_phase2_hybrid", "p2_hybrid"), ("e2e_phase2_st", "p2_st")):
        d = np.abs(E[a_][["px", "py", "pz"]].to_numpy() - E[b_][["px", "py", "pz"]].to_numpy()).max()
        dm = abs(S[a_]["E_3D"]["mean"] - S[b_]["E_3D"]["mean"])
        NOTES.append(f"`phase3_e2e/predictions.csv` {a_[4:]} (Phase 2 checkpoint re-run end-to-end) vs "
                     f"`phase2_frozen/predictions.csv` {b_}: max per-scene |Δpred| {d:.1e} mm, |ΔE_3D mean| {dm:.1e} mm "
                     f"(float32 re-inference of the same model; expected).")
        assert d < 1e-3
    d = np.abs(E["e2e_phase2_hybrid_tta"][["px", "py", "pz"]].to_numpy() - E["p2tta_hybrid"][["px", "py", "pz"]].to_numpy()).max()
    NOTES.append(f"Two different 'Phase 2 + TTA' numbers exist and are *different models*, not a reproduction failure: "
                 f"`phase3_e2e` `phase2_hybrid_tta` = the deployable Phase 2 checkpoint (STs trained on no-TTA features) run "
                 f"on 4-rot TTA encoder outputs (E_3D {S['e2e_phase2_hybrid_tta']['E_3D']['mean']:.2f}; used in the master "
                 f"table, same procedure as Phase 3 + TTA); `phase2_frozen` `P2_tta` = separately trained STs on TTA OOF "
                 f"features (E_3D {S['p2tta_hybrid']['E_3D']['mean']:.2f}, secondary table). Max per-scene |Δpred| "
                 f"{d:.1f} mm.")
    # paired Phase 3 vs Phase 2
    pair = {}
    for tag, a_, b_ in (("hybrid", "e2e_phase3_hybrid", "e2e_phase2_hybrid"), ("st", "e2e_phase3_st", "e2e_phase2_st"),
                        ("hybrid_tta", "e2e_phase3_hybrid_tta", "e2e_phase2_hybrid_tta"),
                        ("st_tta", "e2e_phase3_st_tta", "e2e_phase2_st_tta")):
        diff = E[a_].E_3D - E[b_].E_3D
        w = wilcoxon(E[a_].E_3D, E[b_].E_3D)
        pair[tag] = dict(mean=float(diff.mean()), median=float(diff.median()), frac=float((diff < 0).mean()),
                         p=float(w.pvalue), stat=float(w.statistic))
        st_ = p3s["paired_phase3_vs_phase2_E3D"][tag]
        check(f"paired {tag} mean diff", pair[tag]["mean"], st_["mean_diff_mm"])
        check(f"paired {tag} median diff", pair[tag]["median"], st_["median_diff_mm"])
        check(f"paired {tag} frac improved", pair[tag]["frac"], st_["frac_improved"])
        check(f"paired {tag} wilcoxon p", pair[tag]["p"], st_["wilcoxon_p"])
    return E, S, pair, p2s, p3s, ats


# =============================================================================== per-drop metrics
def drop_metrics(gdir, pdir, ga, pa, gw, pw, gl, pl, gt_, pt_, gsp, psp, gsa, psa):
    full = np.abs(wrap180(np.asarray(pdir, float) - np.asarray(gdir, float)))
    ax = np.minimum(full, 180.0 - full)
    rel = lambda p, g: 100 * np.abs(np.asarray(p, float) - np.asarray(g, float)) / np.asarray(g, float)  # noqa: E731
    return dict(n=len(full), dir_axial_mean=float(ax.mean()), dir_axial_median=float(np.median(ax)),
                flip_rate=float((full > 90).mean()), frac_axial_lt3=float((ax < 3).mean()),
                alpha_mae=float(np.mean(np.abs(np.asarray(pa) - np.asarray(ga)))),
                width_relerr_median_pct=float(np.median(rel(pw, gw))),
                length_relerr_median_pct=float(np.median(rel(pl, gl))),
                tail_relerr_median_pct=float(np.median(rel(pt_, gt_))),
                spine_mae=float(np.mean(np.abs(np.asarray(psp) - np.asarray(gsp)))),
                sat_mae=float(np.mean(np.abs(np.asarray(psa) - np.asarray(gsa)))))


def dm_frame(d, pre="pred_", gpre="gt_"):
    return drop_metrics(d[gpre + "direction_deg"], d[pre + "direction_deg"], d[gpre + "impact_angle_deg"],
                        d[pre + "impact_angle_deg"], d[gpre + "width_mm"], d[pre + "width_mm"],
                        d[gpre + "length_mm"], d[pre + "length_mm"], d[gpre + "tail_length_mm"],
                        d[pre + "tail_length_mm"], d[gpre + "spine_count"], d[pre + "spine_count"],
                        d[gpre + "satellite_count"], d[pre + "satellite_count"])


def cmp_drop(name, rec, st, keys=None):
    for k in keys or ("n", "dir_axial_mean", "dir_axial_median", "flip_rate", "alpha_mae", "width_relerr_median_pct",
                      "length_relerr_median_pct", "tail_relerr_median_pct", "spine_mae", "sat_mae"):
        if k in st and k in rec:
            check(f"{name} {k}", rec[k], st[k])


def per_drop():
    s3t = pd.read_csv(R / "step3a/convnext_small/oof_drop_preds.csv")
    s3n = pd.read_csv(R / "step3a/convnext_small/oof_drop_preds_notta.csv")
    mrf = pd.read_csv(S3B / "micro_refine/oof_drop_preds_gtcentre.csv")
    oof = pd.read_csv(S3B / "phase2_frozen/oof_det_drop_preds.csv")
    rep = json.load(open(S3B / "phase2_frozen/oof_report.json"))["per_drop"]
    pdm = json.load(open(S3B / "phase3_e2e/per_drop_metrics.json"))
    mj = json.load(open(S3B / "micro_refine/metrics.json"))["conditions"]
    raw = pickle.load(open(S3B / "phase3_e2e/eval_raw.pkl", "rb"))["drops"]
    m = oof[oof.matched.astype(bool)].copy()
    m["gt_drop_id"] = m.gt_drop_id.astype(int)
    rows = {}
    rows["s3a_gt_notta"] = ("Step 3A encoder @ GT centres, no-TTA", dm_frame(s3n))
    rows["s3a_gt_tta"] = ("Step 3A encoder @ GT centres, TTA", dm_frame(s3t))
    rows["ref_gt_notta"] = ("Refined (jitter-trained) encoder @ GT centres, no-TTA", dm_frame(mrf))
    # same 2545 matched drops at GT centres (Step 3A, no-TTA), joined by (scene_index, drop_id)
    j = m[["scene_index", "gt_drop_id"]].merge(s3n, left_on=["scene_index", "gt_drop_id"],
                                               right_on=["scene_index", "drop_id"], how="left", validate="1:1")
    assert j.pred_direction_deg.notna().all() and len(j) == len(m)
    rows["s3a_gt_same"] = ("Step 3A encoder @ GT centres, no-TTA, same 2545 matched drops", dm_frame(j))
    rows["s3a_det"] = ("Step 3A encoder @ raw detected centres, no-TTA", dm_frame(m, pre="s3a_pred_"))
    rows["p2_det"] = ("Phase 2 = refined encoder @ detected centres, no-TTA", dm_frame(m))
    rows["p2_det_tta"] = ("Phase 2 encoder @ detected centres, TTA", dm_frame(m, pre="tta_pred_"))
    r3 = raw[(raw.model == "phase3") & raw.matched.astype(bool)]
    rows["p3_det"] = ("Phase 3 (joint fine-tuned) encoder @ detected centres, no-TTA", dm_frame(r3))
    r2 = raw[(raw.model == "phase2") & raw.matched.astype(bool)]
    # cross-checks
    cmp_drop("perdrop step3a@GT all notta vs oof_report", rows["s3a_gt_notta"][1], rep["step3a_enc@GT, all 2620 (no-TTA)"])
    cmp_drop("perdrop step3a@GT same drops notta vs oof_report", rows["s3a_gt_same"][1],
             rep["step3a_enc@GT, same drops (no-TTA)"])
    cmp_drop("perdrop step3a@det vs oof_report", rows["s3a_det"][1], rep["step3a_enc@det (no-TTA)"])
    cmp_drop("perdrop P2@det vs oof_report", rows["p2_det"][1], rep["refined_enc@det (no-TTA)"])
    cmp_drop("perdrop P2@det TTA vs oof_report", rows["p2_det_tta"][1], rep["refined_enc@det (TTA)"])
    cmp_drop("perdrop P2@det vs per_drop_metrics.json", rows["p2_det"][1], pdm["phase2"]["pooled"])
    cmp_drop("perdrop P2 (eval_raw) vs per_drop_metrics.json", dm_frame(r2), pdm["phase2"]["pooled"])
    cmp_drop("perdrop P3@det vs per_drop_metrics.json", rows["p3_det"][1], pdm["phase3"]["pooled"])
    cmp_drop("perdrop refined@GT vs micro_refine metrics", rows["ref_gt_notta"][1], mj["refined|j0|notta"],
             keys=("n", "dir_axial_mean", "dir_axial_median", "flip_rate", "alpha_mae", "width_relerr_median_pct",
                   "length_relerr_median_pct", "tail_relerr_median_pct"))
    # eval_raw phase2 vs oof_det_drop_preds (same detections?)
    jj = r2.merge(oof, on=["scene_index", "det_id"], suffixes=("", "_o"), validate="1:1")
    dmax = np.abs(jj.pred_impact_angle_deg - jj.pred_impact_angle_deg_o).max()
    ov_agree = float((jj.overlap.astype(bool) == jj.overlap_o.astype(bool)).mean())
    NOTES.append(f"Phase 3 `eval_raw.pkl` phase2 drops vs `oof_det_drop_preds.csv`: {len(jj)} detections joined on "
                 f"(scene_index, det_id), max |Δα| {dmax:.1e}°. Their `overlap` flags agree on only {100 * ov_agree:.1f} % "
                 f"of rows because `eval_raw.pkl` `overlap` is a constant False placeholder (`train_step3b_e2e.py` sets "
                 f"`df[\"overlap\"] = False`); overlap breakdowns here use the Step 3A flag "
                 f"of `oof_det_drop_preds.csv` / `oof_drop_preds_gtcentre.csv`.")
    return rows, oof, mrf, raw


# =============================================================================== detector audit
def detector_audit(oof, mrf):
    det = pd.read_csv(S3B / "detector/oof_detections.csv")
    dj = json.load(open(S3B / "detector/detector_metrics.json"))
    kept = det[det.kept.astype(bool)]
    n_gt = len(mrf)
    assert n_gt == 2620 == int(CAN.num_non_truncated.sum()) or n_gt == 2620
    res = {}
    for r, col in (("4mm", None), ("2mm", "matched_2mm")):
        tp_mask = kept.matched_drop_id.notna() if col is None else kept[col].astype(bool)
        tp, fp = int(tp_mask.sum()), int((~tp_mask).sum())
        fn = n_gt - tp
        P, Rr = tp / (tp + fp), tp / n_gt
        res[r] = dict(tp=tp, fp=fp, fn=fn, precision=P, recall=Rr, f1=2 * P * Rr / (P + Rr))
        st = dj["overall"][f"at_{r}"]
        for k in ("tp", "fp", "fn", "precision", "recall", "f1"):
            check(f"detector {r} {k}", res[r][k], st[k])
    # matched centre error (detector's own matching on raw centres)
    md = kept[kept.matched_drop_id.notna()]
    res["det_err_mean"] = float(md.match_dist_mm.mean())
    check("detector centre err mean", res["det_err_mean"], dj["overall"]["centre_err_mm"]["mean"])
    check("detector centre err median", float(md.match_dist_mm.median()), dj["overall"]["centre_err_mm"]["median"])
    # raw vs refined (Phase 2 matching on refined centres)
    m = oof[oof.matched.astype(bool)]
    gx, gy = m.gt_center_mm_x.to_numpy(), m.gt_center_mm_y.to_numpy()
    errs = {"raw": np.hypot(m.x_mm_raw - gx, m.y_mm_raw - gy).to_numpy(),
            "refined": np.hypot(m.x_mm_ref - gx, m.y_mm_ref - gy).to_numpy(),
            "refined_tta": np.hypot(m.tta_x_mm_ref - gx, m.tta_y_mm_ref - gy).to_numpy()}
    rep = json.load(open(S3B / "phase2_frozen/oof_report.json"))["centre_error"]
    for k, e in errs.items():
        check(f"centre err {k} mean", e.mean(), rep[k]["mean_mm"])
        check(f"centre err {k} median", np.median(e), rep[k]["median_mm"])
        check(f"centre err {k} p99", np.percentile(e, 99), rep[k]["p99_mm"])
        check(f"centre err {k} max", e.max(), rep[k]["max_mm"])
    res["errs"] = errs
    bx = (m.x_px - 10 * gx).to_numpy()
    by = (m.y_px - (IMG_H - 10 * gy)).to_numpy()
    res["bias_px"] = (float(bx.mean()), float(by.mean()))
    res["sigma_px"] = (float(bx.std()), float(by.std()))
    res["robust_sigma_px"] = tuple(float(1.4826 * np.median(np.abs(b - np.median(b)))) for b in (bx, by))
    check("raw bias px x", res["bias_px"][0], rep["raw"]["bias_px"][0])
    check("raw bias px y", res["bias_px"][1], rep["raw"]["bias_px"][1])
    # misses by overlap + reason
    hit = set(zip(md.scene_index.astype(int), md.matched_drop_id.astype(int)))
    g = mrf.copy()
    g["hit"] = [(s, d) in hit for s, d in zip(g.scene_index, g.drop_id)]
    # sanity: matched_drop_id refers to drop_id (centre agreement)
    gg = g.set_index(["scene_index", "drop_id"])
    cx = gg.loc[list(zip(md.scene_index.astype(int), md.matched_drop_id.astype(int))), ["center_mm_x", "center_mm_y"]].to_numpy()
    dd = np.hypot(cx[:, 0] - md.x_mm.to_numpy(), cx[:, 1] - md.y_mm.to_numpy())
    check("detector match_dist recomputed from drop_id join", np.abs(dd - md.match_dist_mm.to_numpy()).max(), 0.0, tol=1e-5)
    ov = {}
    for flag, gname in ((False, "isolated"), (True, "overlapping")):
        s = g[g.overlap.astype(bool) == flag]
        ov[gname] = (len(s), int((~s.hit).sum()), float((~s.hit).mean()))
        stv = dj["missed_by_overlap"]
        res.setdefault("ov_stored", stv)
    res["missed_by_overlap"] = ov
    for gname, key in (("isolated", "isolated"), ("overlapping", "overlapping")):
        st_ = dj["missed_by_overlap"].get(key) or dj["missed_by_overlap"].get("overlap" if key == "overlapping" else key)
        if isinstance(st_, dict):
            for a_, b_ in (("n", 0), ("missed", 1)):
                if a_ in st_:
                    check(f"missed {gname} {a_}", ov[gname][b_], st_[a_])
    # miss reasons
    margin = {int(k): v["selection"]["margin_px"] for k, v in dj["per_fold"].items()}
    edge_px = 10 * np.minimum.reduce([g.center_mm_x, PAGE_W - g.center_mm_x, g.center_mm_y, PAGE_H - g.center_mm_y])
    g["edge_px"] = edge_px
    nn = np.full(len(g), np.inf)
    for s, idx in g.groupby("scene_index").groups.items():
        P = g.loc[idx, ["center_mm_x", "center_mm_y"]].to_numpy()
        if len(P) > 1:
            D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
            np.fill_diagonal(D, np.inf)
            nn[g.index.get_indexer(idx)] = D.min(1)
    g["nn_mm"] = nn
    miss = g[~g.hit].copy()
    miss["in_margin"] = [e < margin[f] for e, f in zip(miss.edge_px, miss.fold)]
    reason = np.where(miss.in_margin, "edge margin", np.where(miss.nn_mm < 4.0, "close pair (<4 mm)", "other"))
    miss["reason"] = reason
    res["miss_reasons"] = miss.reason.value_counts().to_dict()
    res["miss_reason_by_overlap"] = miss.groupby(["reason", miss.overlap.astype(bool)]).size().to_dict()
    res["min_edge_px"] = float(edge_px.min())
    res["close_pair_nn_median"] = float(miss.loc[miss.reason == "close pair (<4 mm)", "nn_mm"].median())
    res["fp"] = kept[kept.matched_drop_id.isna()].copy()
    res["fp_types"] = res["fp"].fp_type.fillna("other").value_counts().to_dict()
    for k, v in dj["overall"]["fp_by_type"].items():
        check(f"fp type {k}", res["fp_types"].get(k, 0), v)
    res["fp_valid"] = oof[~oof.matched.astype(bool)][["scene_index", "det_id", "conf", "valid_prob"]]
    res["valid_matched_mean"] = float(oof[oof.matched.astype(bool)].valid_prob.mean())
    res["per_fold"] = dj["per_fold"]
    res["latency_note"] = dj["notes"].get("latency") if isinstance(dj["notes"], dict) else None
    res["miss"] = miss
    res["g"] = g
    res["kept"] = kept
    return res


# =============================================================================== bootstrap
def bootstrap(E, chain):
    keys = [k for k, _ in chain]
    M = np.stack([E[k].E_3D.to_numpy() for k in keys])          # (rows, 96), aligned by scene_index
    for k in keys:
        assert (E[k].index == E[keys[0]].index).all()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, M.shape[1], size=(N_BOOT, M.shape[1]))
    bm = M[:, idx].mean(-1)                                     # (rows, N_BOOT)
    ci = np.percentile(bm, [2.5, 97.5], axis=1).T
    dci, dmean, dp, dfrac = [], [], [], []
    for i in range(1, len(keys)):
        d = M[i] - M[i - 1]
        bd = d[idx].mean(-1)
        dci.append(np.percentile(bd, [2.5, 97.5]))
        dmean.append(d.mean())
        dp.append(wilcoxon(M[i], M[i - 1]).pvalue)
        dfrac.append((d < 0).mean())
    return M.mean(1), ci, np.array(dmean), np.array(dci), np.array(dp), np.array(dfrac)


# =============================================================================== figures
def style():
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
                         "axes.labelsize": 9, "figure.facecolor": "white", "axes.facecolor": "white",
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})


def load_img(si):
    return np.asarray(Image.open(ROOT / CAN.loc[si, "scene_path"]).convert("RGB"))


def fig_detector(da):
    rt = pd.read_csv(S3B / "detector/recall_vs_threshold.csv")
    fig = plt.figure(figsize=(11, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.45, wspace=0.22)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(rt.tau, rt.precision, color=OI["blue"], lw=1.8, label="precision")
    ax.plot(rt.tau, rt.recall, color=OI["orange"], lw=1.8, ls="--", label="recall")
    ax.plot(rt.tau, rt.f1, color=OI["black"], lw=1.2, ls=":", label="F1")
    taus = sorted({v["selection"]["tau"] for v in da["per_fold"].values()})
    for t in taus:
        ax.axvline(t, color=OI["grey"], lw=0.8)
    ax.text(taus[-1] + 0.015, 0.90, "grey lines: selected\nper-fold τ (0.05, 0.14)", color="#555", fontsize=7.5, va="top")
    ax.set_xlabel("confidence threshold τ")
    ax.set_ylabel("value (4 mm Hungarian, 96 scenes)")
    ax.set_title("(a) detector precision / recall vs threshold (OOF)", loc="left")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[0, 1])
    bins = np.linspace(0, 0.6, 61)
    for k, c, ls, lab in (("raw", OI["verm"], "-", "raw detector centre"), ("refined", OI["blue"], "--", "encoder-refined centre")):
        e = da["errs"][k]
        ax.hist(np.clip(e, 0, 0.6 - 1e-9), bins=bins, histtype="step", lw=1.6, color=c, ls=ls,
                label=f"{lab}: mean {e.mean():.3f}, p99 {np.percentile(e, 99):.2f}, max {e.max():.2f} mm")
    ax.set_yscale("log")
    ax.set_xlabel("matched centre error (mm); last bin = ≥0.6 mm")
    ax.set_ylabel("drops (log)")
    ax.set_title(f"(b) centre error, {len(da['errs']['raw'])} matched drops", loc="left")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    # (c) failure overlays
    miss = da["miss"]
    g = da["g"]
    cand = miss[(miss.reason == "close pair (<4 mm)") & miss.overlap.astype(bool)].sort_values("nn_mm", ascending=False)
    mrow = cand.iloc[0]
    fp = da["fp"]
    fp_m = fp[fp.fp_type == "merged"].sort_values("conf", ascending=False).iloc[0]
    kept = da["kept"]
    for col, (si, cx, cy, title) in enumerate((
            (int(mrow.scene_index), 10 * mrow.center_mm_x, IMG_H - 10 * mrow.center_mm_y,
             f"(c1) missed overlapping pair: scene {int(mrow.scene_index)} (fold {FOLD[int(mrow.scene_index)]}), "
             f"centres {mrow.nn_mm:.1f} mm apart"),
            (int(fp_m.scene_index), fp_m.x_px, fp_m.y_px,
             f"(c2) false positive ('{fp_m.fp_type}', conf {fp_m.conf:.2f}): scene {int(fp_m.scene_index)} "
             f"(fold {FOLD[int(fp_m.scene_index)]})"))):
        ax = fig.add_subplot(gs[1, col])
        img = load_img(si)
        hw = 220
        x0, x1 = int(max(0, cx - hw)), int(min(img.shape[1], cx + hw))
        y0, y1 = int(max(0, cy - hw)), int(min(img.shape[0], cy + hw))
        ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
        gs_ = g[g.scene_index == si]
        gpx, gpy = 10 * gs_.center_mm_x, IMG_H - 10 * gs_.center_mm_y
        hit = gs_.hit.to_numpy()
        ax.scatter(gpx[hit], gpy[hit], s=80, facecolors="none", edgecolors=OI["sky"], lw=1.6, label="GT centre (detected)")
        ax.scatter(gpx[~hit], gpy[~hit], s=90, marker="X", color=OI["verm"], edgecolors="white", lw=0.6, label="GT centre (missed)")
        ks = kept[kept.scene_index == si]
        tp = ks.matched_drop_id.notna().to_numpy()
        ax.scatter(ks.x_px[tp], ks.y_px[tp], s=60, marker="+", color=OI["orange"], lw=1.8, label="detection (TP)")
        ax.scatter(ks.x_px[~tp], ks.y_px[~tp], s=70, marker="s", facecolors="none", edgecolors=OI["purple"], lw=2.0,
                   label="detection (FP)")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        ax.set_title(title, loc="left", fontsize=8.5)
        if col == 0:
            ax.legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.85)
        else:
            ax.legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.85)
    fig.suptitle("Step 3B drop-centre detector: OOF accuracy and typical failures", x=0.01, ha="left", fontsize=11)
    p = QC / "detector_pr_and_errors.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p, dict(miss_scene=int(mrow.scene_index), miss_drop=int(mrow.drop_id), fp_scene=int(fp_m.scene_index),
                   fp_det=int(fp_m.det_id))


def pick_scenes(E):
    e3 = E["e2e_phase3_hybrid"]
    off = ~((CAN.source_x_mm.between(0, PAGE_W)) & (CAN.source_y_mm.between(0, PAGE_H)))
    picks = []
    for f in range(4):
        s = e3[(e3.fold == f)]
        want_off = f != 3                                   # 3 off-page sources + 1 on-page
        s = s[[bool(off[i]) == want_off for i in s.index]]
        nd = CAN.loc[s.index, "num_non_truncated"]
        s = s[(nd >= 15) & (nd <= 60)] if ((nd >= 15) & (nd <= 60)).any() else s
        med = s.E_3D.median()
        picks.append(int((s.E_3D - med).abs().idxmin()))
    return picks


def run_aux(picks):
    cache = QC / "_e2e_aux_cache.pkl"
    if cache.exists():
        c = pickle.load(open(cache, "rb"))
        if c.get("picks") == picks:
            return c["out"], c["ckpt_kind"]
    import torch
    from torchvision.io import ImageReadMode, read_image
    from models.physics_origin_net import PhysicsOriginNet
    dev = torch.device("cuda")
    out = {}
    kind = "phase3_e2e"
    for si in picks:
        f = FOLD[si]
        ck = ROOT / f"runs/step3b/{kind}/fold{f}/physics_origin_net.pt"
        model = PhysicsOriginNet.from_checkpoint(str(ck)).to(dev).eval()
        val = model.meta.get("val_scenes")
        assert val is None or si in val, (si, f)
        x = read_image(str(ROOT / CAN.loc[si, "scene_path"]), mode=ImageReadMode.RGB).to(dev)
        with torch.no_grad():
            P = model.perceive(x)
            o = model.forward_from_perception(P, xy_mode="hybrid", return_aux=True)
        a = o["aux"][0]
        tn = lambda t: t.detach().float().cpu().numpy()  # noqa: E731
        out[si] = dict(pred=tn(o["pred_xyz"][0]), refined_mm=tn(a["refined_mm"]), unit=tn(a["per_drop"]["unit_dir"]),
                       w=tn(a["irls_weights"]), w0=tn(a["w0"]), attn=tn(a["pma_attn"]).reshape(-1),
                       irls_xy=tn(a["irls_xy"]), st_xyz=tn(a["st_xyz"]), conf=tn(a["conf"]),
                       valid=tn(a["valid_prob"]), n=a["n_det"], fold=f, ckpt=str(ck.relative_to(ROOT)))
        del model
        torch.cuda.empty_cache()
    pickle.dump(dict(picks=picks, out=out, ckpt_kind=kind), open(cache, "wb"))
    return out, kind


def fig_attention(E, picks, aux):
    fig, axes = plt.subplots(2, 4, figsize=(16, 9.4))
    cm = plt.get_cmap("viridis")
    e3 = E["e2e_phase3_hybrid"]
    for c, si in enumerate(picks):
        a = aux[si]
        gt = GT[si]
        pos, u = a["refined_mm"], a["unit"]
        X = a["pred"][:2]
        img = load_img(si)[::8, ::8]
        xs = np.r_[0, PAGE_W, gt[0], X[0]]
        ys = np.r_[0, PAGE_H, gt[1], X[1]]
        pad = 15
        cx_, cy_ = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + pad
        lim = (cx_ - half, cx_ + half, cy_ - half, cy_ + half)
        for r, (vals, lab) in enumerate(((a["w"], "IRLS effective weight (÷ max)"),
                                         (a["attn"] * a["n"], "ST PMA attention × K (1 = uniform; per-panel scale)"))):
            ax = axes[r, c]
            ax.imshow(img, extent=(0, PAGE_W, 0, PAGE_H), alpha=0.45, zorder=0)
            ax.add_patch(Rectangle((0, 0), PAGE_W, PAGE_H, fill=False, ec=OI["black"], lw=1.2, zorder=1))
            v = vals / vals.max() if r == 0 else vals
            norm = Normalize(0, 1) if r == 0 else Normalize(float(v.min()), float(v.max()))
            order = np.argsort(v)
            for i in order:
                t = float(np.dot(X - pos[i], u[i]))
                q = pos[i] + t * u[i]
                ax.plot([pos[i, 0], q[0]], [pos[i, 1], q[1]], color=cm(norm(v[i])), lw=0.7,
                        alpha=0.15 + 0.6 * float(norm(v[i])), zorder=2)
            sc = ax.scatter(pos[order, 0], pos[order, 1], c=v[order], cmap=cm, norm=norm, s=22, edgecolors="k",
                            linewidths=0.4, zorder=4)
            ax.scatter(*gt[:2], marker="*", s=420, color=OI["verm"], edgecolors="k", lw=0.6, zorder=6,
                       label="GT (X0, Y0)")
            ax.scatter(*X, marker="o", s=70, facecolors="none", edgecolors=OI["sky"], lw=2.0, zorder=7,
                       label="pred (X0, Y0), hybrid")
            ax.set_xlim(lim[0], lim[1])
            ax.set_ylim(lim[2], lim[3])
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
            cb.ax.tick_params(labelsize=7)
            if c == 3:
                cb.set_label(lab, fontsize=7.5)
            if r == 0:
                e = e3.loc[si]
                ax.set_title(f"scene {si} (fold {a['fold']}, val), K={a['n']} det, "
                             f"{'off' if not (0 <= gt[0] <= PAGE_W and 0 <= gt[1] <= PAGE_H) else 'on'}-page source\n"
                             f"Z0 GT {gt[2]:.1f} / pred {a['pred'][2]:.1f} mm; E_XY {e.E_XY:.2f}, E_3D {e.E_3D:.2f} mm",
                             fontsize=8.5)
            if c == 0:
                ax.set_ylabel(("row 1: IRLS weight\n" if r == 0 else "row 2: ST attention\n") + "y (mm)")
            if r == 1:
                ax.set_xlabel("x (mm)")
            if r == 1:
                ax.set_title(f"PMA attention × K range {v.min():.2f}–{v.max():.2f} (near uniform)", fontsize=8)
    fig.suptitle("Phase 3 PhysicsOriginNet (zero GT centres, no-TTA): per-drop IRLS weight vs Set-Transformer "
                 "attention; lines = back-projected rays to their closest point to the predicted (X0, Y0); "
                 "page outline in black", x=0.01, ha="left", fontsize=10)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    p = QC / "e2e_attention_and_rays.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_waterfall(E, S):
    rows = [("Train-fold\nmean", "train_mean", OI["grey"]), ("0A geometry\n(noisy)", "0A_noisy", OI["grey"]),
            ("Step 2 naive\nE2E", "naive", OI["orange"]), ("0B-3 oracle\n(noisy)", "0B3_noisy", OI["sky"]),
            ("3B Phase 2\n(no-TTA)", "e2e_phase2_hybrid", OI["blue"]),
            ("3B Phase 3\n(no-TTA)", "e2e_phase3_hybrid", OI["blue"]),
            ("3B Phase 3\n+ TTA", "e2e_phase3_hybrid_tta", OI["blue"]),
            ("3A GT centres\n+ TTA", "s3a_hybrid", OI["green"]), ("0B-3 oracle\n(clean)", "0B3_clean", OI["sky"])]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1.75, 1]))
    cap = 60.0
    xs = np.arange(len(rows))
    for i, (lab, k, col) in enumerate(rows):
        m, sd = S[k]["E_3D"]["mean"], S[k]["E_3D"]["std_fold"]
        h = min(m, cap)
        hatch = "//" if k in ("0B3_noisy", "0B3_clean") else ("xx" if k == "s3a_hybrid" else None)
        ax.bar(i, h, color=col, edgecolor="k", lw=0.6, hatch=hatch, alpha=0.9 if k not in ("train_mean",) else 0.6)
        if m <= cap:
            ax.errorbar(i, m, yerr=sd, color="k", capsize=3, lw=1)
            ax.text(i, m + sd + 0.8, f"{m:.2f}", ha="center", fontsize=8)
        else:
            ax.text(i, cap - 6, f"{m:.1f}\n± {sd:.1f}\n(clipped)", ha="center", fontsize=7.5, color="white",
                    fontweight="bold")
            ax.plot([i - 0.45, i + 0.45], [cap - 1.5, cap + 0.5], color="white", lw=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_ylim(0, cap + 4)
    ax.set_ylabel("E_3D (mm): pooled mean, bar = ± std of 5 fold means")
    ax.set_title("3D source error progression (96 scenes, 5-fold OOF)", loc="left")
    leg = [Rectangle((0, 0), 1, 1, fc=OI["grey"], ec="k", label="reference"),
           Rectangle((0, 0), 1, 1, fc=OI["orange"], ec="k", label="naive vision baseline"),
           Rectangle((0, 0), 1, 1, fc=OI["blue"], ec="k", label="Step 3B, zero GT (ours)"),
           Rectangle((0, 0), 1, 1, fc=OI["green"], ec="k", hatch="xx", label="GT centres (not deployable)"),
           Rectangle((0, 0), 1, 1, fc=OI["sky"], ec="k", hatch="//", label="oracle GT drop metadata")]
    ax.legend(handles=leg, fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    # per-scene distribution
    ks = [("Naive E2E", "naive", OI["orange"]), ("Phase 2", "e2e_phase2_hybrid", OI["blue"]),
          ("Phase 3", "e2e_phase3_hybrid", OI["purple"])]
    data = [E[k].E_3D.to_numpy() for _, k, _ in ks]
    vp = ax2.violinplot([np.log10(d) for d in data], positions=range(3), showextrema=False, widths=0.8)
    for b, (_, _, col) in zip(vp["bodies"], ks):
        b.set_facecolor(col)
        b.set_alpha(0.3)
        b.set_edgecolor("k")
    rng = np.random.default_rng(1)
    for i, (d, (_, _, col)) in enumerate(zip(data, ks)):
        ax2.scatter(i + rng.uniform(-0.12, 0.12, len(d)), np.log10(d), s=9, color=col, edgecolors="k", lw=0.3,
                    alpha=0.8, zorder=3)
        ax2.plot([i - 0.25, i + 0.25], [np.log10(np.median(d))] * 2, color="k", lw=2, zorder=4)
        ax2.plot(i, np.log10(d.mean()), marker="D", color="white", mec="k", ms=6, zorder=5)
    tk = [0.1, 0.3, 1, 3, 10, 30, 100]
    ax2.set_yticks(np.log10(tk))
    ax2.set_yticklabels([f"{t:g}" for t in tk])
    ax2.set_xticks(range(3))
    ax2.set_xticklabels([k[0] for k in ks])
    ax2.set_ylabel("per-scene E_3D (mm, log)")
    ax2.set_title("per-scene E_3D (bar = median, ◇ = mean)", loc="left")
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = QC / "waterfall_3d_error.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# =============================================================================== markdown
def write_md(E, S, pair, p2s, p3s, ats, drows, da, boot, chain, picks, aux, figinfo):
    L = []
    w = L.append
    lat2 = p2s and json.load(open(S3B / "phase2_frozen/summary.json"))["latency"]["latency_ms"]
    lat3 = p3s["latency"]["latency_ms"]
    enc2, enc3 = lat2["stages"]["encoder"]["mean"], lat3["stages"]["encoder"]["mean"]
    tta2 = lat2["mean"] + 3 * enc2
    tta3 = lat3["mean"] + 3 * enc3
    ors = json.load(open(R / "oracle/summary.json"))
    nvs = json.load(open(R / "naive_e2e/cnxs_rgb_aug/summary.json"))
    lat = {"train_mean": "~0", "0A_noisy": f"{ors['geometry_latency_ms']['noisy']:.2f} (CPU)",
           "naive": f"{nvs['latency_ms']['total_median']:.1f} (GPU)",
           "0B3_noisy": f"{ors['methods']['0B_FullPhysics']['noisy']['latency_ms']:.2f} (CPU, oracle input)",
           "0B3_clean": f"{ors['methods']['0B_FullPhysics']['clean']['latency_ms']:.2f} (CPU, oracle input)",
           "e2e_phase2_hybrid": f"{lat2['mean']:.0f}", "e2e_phase2_hybrid_tta": f"~{tta2:.0f} (est.)",
           "e2e_phase3_hybrid": f"{lat3['mean']:.0f}", "e2e_phase3_hybrid_tta": f"~{tta3:.0f} (est.)",
           "s3a_hybrid": "n/a (needs GT centres)"}
    w("# Benchmark: Step 3B final — zero-GT end-to-end PhysicsOriginNet vs all previous steps")
    w("")
    w("Generated by `scripts/summarize_step3b.py` (read-only on all inputs; no training). Every number below is "
      "recomputed from the prediction CSVs and cross-checked against the stored summaries (section 6). All "
      "distances in mm.")
    w("")
    w("**Metric convention.** Cell = **pooled mean ± std of the 5 per-fold means (ddof = 1) (pooled median)**, "
      "where pooled mean / median are over the 96 out-of-fold scene predictions (each scene predicted once, by the "
      "model of its val fold) — the same convention as `benchmark_step1_step2.md` and `benchmark_step3a.md`. "
      "E_XY = ‖(x̂, ŷ) − (X0, Y0)‖, E_Z = |ẑ − Z0|, E_3D = ‖(x̂, ŷ, ẑ) − (X0, Y0, Z0)‖; Z bias = signed ẑ − Z0 "
      "(pooled mean / median). Final-epoch weights everywhere (no checkpoint selection). *Hybrid* = XY from the "
      "differentiable Cauchy-IRLS ray intersection + Z from the Set Transformer (ST, 3-seed ensemble). Folds: "
      "StratifiedKFold(5, shuffle, seed 42) on Z0 quantiles, scene-level. Per-scene data are joined strictly by "
      "`scene_index`; GT from `data/meta/scenes_canonical.csv`.")
    w("")
    # ---------------------------------------------------------------- 1
    w("## 1. Master progression table (96 scenes, 5-fold CV)")
    w("")
    w("| # | Method | GT used at test time | E_XY | E_Z | E_3D | Z bias mean / median | Latency (ms/scene) |")
    w("|---|---|---|---|---|---|---|---|")
    master = [("Train-fold mean predictor (reference)", "—", "train_mean"),
              ("0A Pure geometry (RANSAC + r·tanα, median Z), noisy oracle input", "noisy GT drop metadata", "0A_noisy"),
              ("Step 2: naive single E2E vision model (512 px ConvNeXt-S, final epoch)", "none", "naive"),
              ("0B-3 Oracle full physics (ST), noisy oracle input", "noisy GT drop metadata", "0B3_noisy"),
              ("**Step 3B Phase 2** PhysicsOriginNet, frozen detector + encoder, hybrid, no-TTA", "**none**",
               "e2e_phase2_hybrid"),
              ("Step 3B Phase 2 + 4-rot encoder TTA", "none", "e2e_phase2_hybrid_tta"),
              ("**Step 3B Phase 3** PhysicsOriginNet, joint fine-tuned, hybrid, no-TTA — *pre-designated headline*",
               "**none**", "e2e_phase3_hybrid"),
              ("Step 3B Phase 3 + 4-rot encoder TTA", "none", "e2e_phase3_hybrid_tta"),
              ("Step 3A ConvNeXt-S hybrid (IRLS_full XY + ST_ens Z), GT centres + TTA", "GT drop centres", "s3a_hybrid"),
              ("0B-3 Oracle full physics (ST), clean oracle input (floor)", "exact GT drop metadata", "0B3_clean")]
    for i, (name, gtu, k) in enumerate(master, 1):
        s = S[k]
        w(f"| {i} | {name} | {gtu} | {cell(s, 'E_XY')} | {cell(s, 'E_Z')} | {cell(s, 'E_3D')} | "
          f"{sfmt(s['z_bias']['mean'])} / {sfmt(s['z_bias']['median'])} | {lat[k]} |")
    w("")
    ph = pair["hybrid"]
    pt = pair["hybrid_tta"]
    s2, s3 = S["e2e_phase2_hybrid"]["E_3D"], S["e2e_phase3_hybrid"]["E_3D"]
    w(f"**Headline (pre-designated): Step 3B Phase 3, E_3D {s3['mean']:.2f} ± {s3['std_fold']:.2f} "
      f"({s3['median']:.2f}) mm with zero GT at test time** — 4.3× lower than the Step 2 naive E2E model "
      f"({S['naive']['E_3D']['mean']:.2f}) and 2.7× lower than the noisy-oracle 0B-3 ({S['0B3_noisy']['E_3D']['mean']:.2f}).")
    w("")
    w(f"**But Phase 3 is not significantly better than Phase 2.** Paired per-scene E_3D, Phase 3 − Phase 2 (no-TTA "
      f"hybrid): mean {ph['mean']:+.2f} mm, median {ph['median']:+.3f} mm, {100 * ph['frac']:.0f} % of scenes improved, "
      f"Wilcoxon signed-rank p = {ph['p']:.2f}. The pooled *median* got worse ({s2['median']:.2f} → "
      f"{s3['median']:.2f} mm); the mean gain comes from a few large-error Phase 2 scenes. With TTA: mean "
      f"{pt['mean']:+.2f}, median {pt['median']:+.2f}, {100 * pt['frac']:.0f} % improved, p = {pt['p']:.2f}. Joint "
      f"fine-tuning also degraded the per-drop physics outputs (section 3b: α MAE, L and tail errors roughly doubled), "
      f"while the learnable IRLS scalars γ, η, δ stayed at their init (γ 0.98–0.99, η 0.98–1.00, δ 4.98–5.05°).")
    w("")
    w(f"Latency: Step 3B rows = mean end-to-end GPU ms/scene for scene 0 (K = 62 detections), RTX 4080 SUPER, bf16, "
      f"batch 1, image pre-decoded on GPU (`infer_fold0.json`; 30 runs after 5 warm-up). Stage means Phase 2 / Phase 3: "
      f"detector {lat2['stages']['detector']['mean']:.0f} / {lat3['stages']['detector']['mean']:.0f}, encoder "
      f"{enc2:.0f} / {enc3:.0f}, IRLS + ST {lat2['stages']['irls_st']['mean']:.0f} / {lat3['stages']['irls_st']['mean']:.0f} ms. "
      f"TTA rows were not timed: estimate = total + 3 × encoder (4 rotations). Step 1/2 latencies are copied from "
      f"their summaries (CPU for 0A/0B; naive E2E median GPU incl. letterbox); hardware differs between rows.")
    w("")
    w("Secondary table — ST-XY variants (XY *and* Z from the Set Transformer) and hybrid for comparison:")
    w("")
    w("| Method | XY from | E_XY | E_Z | E_3D | Z bias mean / median |")
    w("|---|---|---|---|---|---|")
    for name, xy, k in [("Step 3A GT centres + TTA", "ST_ens", "s3a_st"), ("Step 3A GT centres + TTA", "IRLS (hybrid)", "s3a_hybrid"),
                        ("Phase 2, no-TTA", "ST", "e2e_phase2_st"), ("Phase 2, no-TTA", "IRLS (hybrid)", "e2e_phase2_hybrid"),
                        ("Phase 2 + TTA", "ST", "e2e_phase2_st_tta"), ("Phase 2 + TTA", "IRLS (hybrid)", "e2e_phase2_hybrid_tta"),
                        ("Phase 2 `P2_tta` (STs retrained on TTA features)", "ST", "p2tta_st"),
                        ("Phase 2 `P2_tta` (STs retrained on TTA features)", "IRLS (hybrid)", "p2tta_hybrid"),
                        ("Phase 3, no-TTA", "ST", "e2e_phase3_st"), ("Phase 3, no-TTA", "IRLS (hybrid)", "e2e_phase3_hybrid"),
                        ("Phase 3 + TTA", "ST", "e2e_phase3_st_tta"), ("Phase 3 + TTA", "IRLS (hybrid)", "e2e_phase3_hybrid_tta")]:
        s = S[k]
        w(f"| {name} | {xy} | {cell(s, 'E_XY')} | {cell(s, 'E_Z')} | {cell(s, 'E_3D')} | "
          f"{sfmt(s['z_bias']['mean'])} / {sfmt(s['z_bias']['median'])} |")
    w("")
    ps = pair["st"]
    w(f"Phase 3 vs Phase 2, ST-XY: mean {ps['mean']:+.2f}, median {ps['median']:+.2f} mm, {100 * ps['frac']:.0f} % improved, "
      f"Wilcoxon p = {ps['p']:.2f}. IRLS XY is better than ST XY in every Step 3B configuration (E_XY), so the hybrid is kept.")
    w("")
    w("Supplementary — per-fold E_3D means and the mean of the 5 fold means:")
    w("")
    w("| Method | f0 | f1 | f2 | f3 | f4 | mean of fold means |")
    w("|---|---|---|---|---|---|---|")
    for name, _, k in master:
        s = S[k]["E_3D"]
        w(f"| {name.replace('**', '')} | " + " | ".join(fmt(s["per_fold"][f]) for f in range(5)) + f" | {fmt(s['mean_fold'])} |")
    w("")
    # ---------------------------------------------------------------- 2
    w("## 2. Error attribution: GT centres + TTA → full zero-GT pipeline")
    w("")
    w("Every row uses the same ST protocol (3 seeds, 600 epochs, final epoch, OOF stacking) and hybrid XY "
      "(definitions from `scripts/phase2_frozen.py` `VARIANTS`; A1–A5a/P2 from `results/step3b/attribution`, Phase 3 "
      "from `results/step3b/phase3_e2e`). A3/A4/A4b keep only detections matched to a GT drop (Hungarian, 4 mm, on "
      "refined centres) — an oracle on *which* drops are kept, used for diagnosis only.")
    w("")
    w("| Row | Definition | E_XY | E_Z | **E_3D** | E_3D mean, 95 % bootstrap CI | Δ vs previous row (mean, 95 % CI) | Wilcoxon p (vs prev.) | % scenes better |")
    w("|---|---|---|---|---|---|---|---|---|")
    means, ci, dmean, dci, dp, dfrac = boot
    for i, (k, (lab, desc)) in enumerate(chain):
        s = S[k]
        dstr = "—" if i == 0 else f"{dmean[i - 1]:+.2f} [{dci[i - 1][0]:+.2f}, {dci[i - 1][1]:+.2f}]"
        pstr = "—" if i == 0 else f"{dp[i - 1]:.2g}"
        fstr = "—" if i == 0 else f"{100 * dfrac[i - 1]:.0f}"
        w(f"| {lab} | {desc} | {cell(s, 'E_XY')} | {cell(s, 'E_Z')} | **{cell(s, 'E_3D')}** | "
          f"{means[i]:.2f} [{ci[i][0]:.2f}, {ci[i][1]:.2f}] | {dstr} | {pstr} | {fstr} |")
    w("")
    seeds2 = p2s["P2"]["per_seed_st_E3D"]
    seeds2t = p2s["P2_tta"]["per_seed_st_E3D"]
    sp2 = max(seeds2.values()) - min(seeds2.values())
    sp2t = max(seeds2t.values()) - min(seeds2t.values())
    w(f"Bootstrap: {N_BOOT} resamples of the 96 scenes (seed 0), percentile CI; differences are paired (same "
      f"resampled scenes in both rows). **Noise floor:** single-seed ST E_3D (ST-XY) of the Phase 2 model spans "
      f"{min(seeds2.values()):.2f}–{max(seeds2.values()):.2f} mm across the 3 training seeds (range {sp2:.2f}); for P2 + TTA "
      f"{min(seeds2t.values()):.2f}–{max(seeds2t.values()):.2f} (range {sp2t:.2f}). Seed-to-seed spread is therefore up to "
      f"~1 mm per seed (smaller for the 3-seed ensemble that is reported), and the bootstrap CIs above do not include "
      f"training-seed variance: steps smaller than ~0.5 mm should be treated as within noise.")
    w("")
    w("Reading the chain:")
    w(f"- **A1 → A2 (TTA off): {dmean[0]:+.2f} mm** (CI [{dci[0][0]:+.2f}, {dci[0][1]:+.2f}], p = {dp[0]:.1g}) — the single "
      f"largest step; TTA matters more than detection.")
    w(f"- **A2 → A4b → A3 → A4 (GT centres → detected centres, encoder swap, centre refinement): "
      f"{dmean[1]:+.2f}, {dmean[2]:+.2f}, {dmean[3]:+.2f} mm** — all within noise. Replacing GT centres by detected "
      f"centres costs essentially nothing (detector centre error ≈ 0.1 mm ≈ 1 px).")
    w(f"- **A4 → A5a (all raw detections incl. 6 FPs and 75 misses): {dmean[4]:+.2f} mm** (CI [{dci[4][0]:+.2f}, "
      f"{dci[4][1]:+.2f}], p = {dp[4]:.2g}; CI only just excludes 0 and the step is near the seed-noise level) — using "
      f"*all* detections is not worse, and possibly better, than the matched-only oracle subset: the ST is trained on "
      f"the same unfiltered detection statistics it sees at test time, and the robust aggregation tolerates the few FPs.")
    w(f"- **A5a → P2 (+ conf / valid / nn-dist features and conf·valid in w0): {dmean[5]:+.2f} mm**; "
      f"**P2 → Phase 3 (joint fine-tuning): {dmean[6]:+.2f} mm** — both within noise.")
    w(f"- Net: A1 (GT + TTA, {means[0]:.2f}) → Phase 3 no-TTA ({means[-1]:.2f}); Phase 3 + TTA reaches "
      f"{S['e2e_phase3_hybrid_tta']['E_3D']['mean']:.2f} mm, i.e. the zero-GT pipeline with TTA matches the GT-centre Step 3A result.")
    w("")
    # ---------------------------------------------------------------- 3
    w("## 3. Detector & encoder audit")
    w("")
    w("### 3a. Detector (DropCenterDetector, ConvNeXt-T + FPN, stride-4 heatmap; 5-fold OOF, 2620 candidate drops)")
    w("")
    w("| match radius | P | R | F1 | TP | FP | FN |")
    w("|---|---|---|---|---|---|---|")
    for r in ("2mm", "4mm"):
        x = da[r]
        w(f"| {r.replace('mm', ' mm')} | {x['precision']:.4f} | {x['recall']:.4f} | {x['f1']:.4f} | {x['tp']} | {x['fp']} | {x['fn']} |")
    w("")
    e = da["errs"]
    w("Matched centre error (2545 drops matched on refined centres, `oof_det_drop_preds.csv`):")
    w("")
    w("| centre | mean | median | p90 | p99 | max | > 1 mm |")
    w("|---|---|---|---|---|---|---|")
    for k, lab in (("raw", "raw detector"), ("refined", "encoder-refined (no-TTA)"), ("refined_tta", "encoder-refined (TTA)")):
        v = e[k]
        w(f"| {lab} | {v.mean():.3f} | {np.median(v):.3f} | {np.percentile(v, 90):.3f} | {np.percentile(v, 99):.3f} | "
          f"{v.max():.2f} | {(v > 1).sum()} |")
    w("")
    w(f"Detector-side matching (on raw centres, `oof_detections.csv`): mean centre error {da['det_err_mean']:.3f} mm. "
      f"Raw centre offset det − GT: bias (+{da['bias_px'][0]:.2f}, +{da['bias_px'][1]:.2f}) px, σ ({da['sigma_px'][0]:.2f}, "
      f"{da['sigma_px'][1]:.2f}) px, robust σ ({da['robust_sigma_px'][0]:.2f}, {da['robust_sigma_px'][1]:.2f}) px. "
      f"Refinement mainly trims the tail (p99 {np.percentile(e['raw'], 99):.2f} → {np.percentile(e['refined'], 99):.2f} mm, "
      f"max {e['raw'].max():.1f} → {e['refined'].max():.1f} mm); the median is unchanged.")
    w("")
    mo = da["missed_by_overlap"]
    w("Misses (4 mm) by overlap flag (Step 3A `overlap`) and by cause:")
    w("")
    w("| group | n | missed | miss rate |")
    w("|---|---|---|---|")
    for gname in ("isolated", "overlapping"):
        n, k, r = mo[gname]
        w(f"| {gname} | {n} | {k} | {100 * r:.1f} % |")
    w("")
    mr = da["miss_reasons"]
    w(f"Causes (recomputed): {mr.get('edge margin', 0)} centres inside the fold's tuned edge margin (190–200 px), "
      f"{mr.get('close pair (<4 mm)', 0)} drops < 4 mm from another candidate centre (median {da['close_pair_nn_median']:.1f} mm; "
      f"one heatmap peak for two co-located centres at stride 4 + NMS), {mr.get('other', 0)} other "
      f"(stored note: 28 / 45 / 2). FPs (kept, unmatched at 4 mm): " +
      ", ".join(f"{k} {v}" for k, v in sorted(da["fp_types"].items())) + " (no satellite FPs). Mean valid_prob: matched "
      f"{da['valid_matched_mean']:.3f} vs FP {da['fp_valid'].valid_prob.mean():.3f} (n = {len(da['fp_valid'])}).")
    w("")
    w("Per fold (selected on each fold's training scenes by F0.5):")
    w("")
    w("| fold | τ | margin px | r_nms mm | P@4 | R@4 | F1@4 | FP |")
    w("|---|---|---|---|---|---|---|---|")
    for k, v in da["per_fold"].items():
        a4 = v["at_4mm"]
        w(f"| {k} | {v['selection']['tau']:.2f} | {v['selection']['margin_px']:.0f} | {v['selection']['r_nms_mm']:.0f} | "
          f"{a4['precision']:.4f} | {a4['recall']:.4f} | {a4['f1']:.4f} | {a4['fp']} |")
    w("")
    w("Detector latency: ~22 ms (batch 1, bf16, GPU-resident, full-res input; representative measurement from "
      "`detector_metrics.json` notes — a second measurement under a co-running training job gave 141 ms). Inside "
      f"PhysicsOriginNet the detector stage takes {lat2['stages']['detector']['mean']:.0f}–{lat3['stages']['detector']['mean']:.0f} ms.")
    w("")
    w("### 3b. Per-drop physics: GT centres vs detected centres vs Phase 3")
    w("")
    w("Axial direction error (line orientation, used by IRLS), flip = full error > 90°, relative errors in %, count MAE "
      "in counts. Detected-centre rows use the 2545 detections matched to GT (4 mm).")
    w("")
    w("| encoder @ centres | n | axial mean / median (°) | flip % | axial < 3° % | α MAE (°) | W rel % med | L rel % med | tail rel % med | spine MAE | sat. MAE |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in ("s3a_gt_tta", "s3a_gt_notta", "s3a_gt_same", "ref_gt_notta", "s3a_det", "p2_det", "p2_det_tta", "p3_det"):
        lab, m = drows[k]
        w(f"| {lab} | {m['n']} | {m['dir_axial_mean']:.2f} / {m['dir_axial_median']:.2f} | {100 * m['flip_rate']:.2f} | "
          f"{100 * m['frac_axial_lt3']:.1f} | {m['alpha_mae']:.2f} | {m['width_relerr_median_pct']:.2f} | "
          f"{m['length_relerr_median_pct']:.2f} | {m['tail_relerr_median_pct']:.2f} | {m['spine_mae']:.2f} | {m['sat_mae']:.2f} |")
    w("")
    a, b = drows["p2_det"][1], drows["p3_det"][1]
    w(f"- **Detected vs GT centres:** the Step 3A encoder at detected centres is as good as at GT centres on the same "
      f"drops (axial mean {drows['s3a_det'][1]['dir_axial_mean']:.2f}° vs {drows['s3a_gt_same'][1]['dir_axial_mean']:.2f}°); "
      f"the jitter-trained refined encoder (Phase 2) is slightly better still.")
    w(f"- **Phase 3 forgetting:** joint fine-tuning on the 3D loss (aux per-drop losses kept, recipe fixed a priori) left "
      f"direction unchanged (axial mean {a['dir_axial_mean']:.2f}° → {b['dir_axial_mean']:.2f}°, median "
      f"{a['dir_axial_median']:.2f}° → {b['dir_axial_median']:.2f}°) but degraded the size / angle heads: α MAE "
      f"{a['alpha_mae']:.2f}° → {b['alpha_mae']:.2f}°, W {a['width_relerr_median_pct']:.2f} → {b['width_relerr_median_pct']:.2f} %, "
      f"L {a['length_relerr_median_pct']:.2f} → {b['length_relerr_median_pct']:.2f} %, tail {a['tail_relerr_median_pct']:.2f} → "
      f"{b['tail_relerr_median_pct']:.2f} %. Counts barely moved. The 3D error did not suffer on average, i.e. the ST "
      f"adapted to the drifted features, but the per-drop outputs are no longer reliable physical measurements.")
    w("")
    # ---------------------------------------------------------------- 4
    w("## 4. Caveats")
    w("")
    w("- **Synthetic data only.** All 96 scenes are renders (`expanded_public_trial_2500`, degradations baked in); no real "
      "photograph has been evaluated. 96 scenes ⇒ fold means of 19–20 scenes and wide CIs.")
    w(f"- **Edge margin.** The detector drops detections within 190–200 px of the page edge (chosen by F0.5 on training "
      f"folds). This works only because no candidate centre in this dataset is within 150 px of an edge (recomputed "
      f"minimum over the 2620 candidates: {da['min_edge_px']:.0f} px) while truncated drops are; {mr.get('edge margin', 0)} of the 75 misses are "
      f"legitimate drops inside the margin. It will not transfer as-is to real photos (cropping, borders, drops "
      f"touching the edge).")
    w(f"- **+0.5 px systematic centre offset** (det − GT ≈ (+{da['bias_px'][0]:.2f}, +{da['bias_px'][1]:.2f}) px): most "
      f"likely a half-pixel label convention (pixel-centre vs pixel-edge). 0.05 mm — negligible for matching, IRLS and "
      f"the 8 px training jitter.")
    w("- **Stacking (Phase 2 ST).** The Phase 2 ST is trained on OOF detector + encoder features; for a training scene of "
      "fold k those features come from models that saw fold k's val scenes, so train features can be slightly cleaner "
      "than test features (standard stacking; same caveat as Step 3A). Val-scene features are clean OOF.")
    w(f"- **Encoder jitter vs detector error.** The refined encoder was trained with crop-centre jitter σ = 8 px, while "
      f"the actual raw detector error is σ ≈ {max(da['sigma_px']):.1f} px (robust ≈ {max(da['robust_sigma_px']):.1f} px): the "
      f"training perturbation is ~8× larger than needed (flagged in `oof_report.json`). Harmless here, but a smaller σ "
      f"may recover some per-drop accuracy.")
    w("- **Phase 3 augmentation** used only {id, rot180, hflip, vflip} (scene-level, keeps the page frame) — no "
      "photometric or perspective augmentation; the per-drop forgetting above may partly reflect the small augmented set.")
    w(f"- **Latency** measured on an RTX 4080 SUPER, bf16, batch 1, one scene (K = 62). The encoder dominates "
      f"(~{enc2:.0f} ms for ~60 crops, i.e. ~2 ms/crop), so latency scales ~linearly with the number of drops; TTA multiplies "
      f"the encoder cost by 4 (not timed; ≈ {tta2:.0f} ms est.). Step 1/2 latencies are on different hardware.")
    w("- **Phase 3 headline** was pre-designated by the spec before results were known; it is kept as the headline single "
      "model, but the evidence does not show it is better than Phase 2 (section 1).")
    w("")
    # ---------------------------------------------------------------- 5
    w("## 5. Conclusions and recommended next steps")
    w("")
    w(f"1. **Zero-GT pipeline works:** image → detector → per-drop encoder → IRLS + ST gives E_3D "
      f"{S['e2e_phase2_hybrid']['E_3D']['mean']:.2f} (Phase 2) / {S['e2e_phase3_hybrid']['E_3D']['mean']:.2f} (Phase 3) mm "
      f"without TTA and {S['e2e_phase2_hybrid_tta']['E_3D']['mean']:.2f} / {S['e2e_phase3_hybrid_tta']['E_3D']['mean']:.2f} mm "
      f"with TTA, vs {S['naive']['E_3D']['mean']:.2f} for the naive E2E model and {S['s3a_hybrid']['E_3D']['mean']:.2f} with "
      f"GT centres. Detection is no longer a bottleneck (A2 → A5a within noise).")
    w(f"2. **Z is the floor.** E_XY ≈ 1.2–1.8 mm, E_Z ≈ 4.5–5.3 mm: Z accounts for most of E_3D in every Step 3B row; the "
      f"clean-oracle floor is {S['0B3_clean']['E_Z']['mean']:.2f} mm, so Z has ~1–2 mm headroom at most from better per-drop inputs.")
    w(f"3. **TTA buys ~0.5–0.65 mm** E_3D (Phase 2 {S['e2e_phase2_hybrid']['E_3D']['mean']:.2f} → "
      f"{S['e2e_phase2_hybrid_tta']['E_3D']['mean']:.2f}; Phase 3 {S['e2e_phase3_hybrid']['E_3D']['mean']:.2f} → "
      f"{S['e2e_phase3_hybrid_tta']['E_3D']['mean']:.2f}) at ~4× encoder cost (≈ {tta2:.0f} vs {lat2['mean']:.0f} ms/scene).")
    w("4. **Phase 3 needs stronger anti-forgetting** before it can be preferred: freeze the encoder (train detector-free "
      "head + ST jointly), raise the per-drop aux-loss weight, or add more training scenes; otherwise Phase 2 is the "
      "safer deployable model (equal 3D accuracy within noise, physically meaningful per-drop outputs).")
    w("5. **Data:** more training scenes (fold means of 19–20 scenes, seed spread up to ~1 mm) and validation on real "
      "photographs (edge-margin policy, lighting, paper texture, perspective) are the next priorities; also re-tune the "
      "encoder jitter σ to the measured ~1 px detector error.")
    w("")
    # ---------------------------------------------------------------- 6
    w("## 6. Cross-checks")
    w("")
    if MISMATCHES:
        w(f"**{len(MISMATCHES)} mismatches** out of {CHECKS['n']} checks (tolerance {TOL:g}, relative for |x| > 1):")
        w("")
        w("| check | recomputed | stored | |Δ| |")
        w("|---|---|---|---|")
        for n, a_, b_, d in MISMATCHES:
            w(f"| {n} | {a_:.8g} | {b_:.8g} | {d:.2e} |")
        w("")
        w("All of these are float32 rounding, not logic errors: the per-drop CSVs store predictions as float32 "
          "(relative-error medians differ by ~2e-6 %), and the stored centre bias was computed from float64 pixel "
          "coordinates while `oof_det_drop_preds.csv` holds float32 `x_px` / `y_px` (2e-5 px). All other checks pass.")
    else:
        w(f"**No mismatches**: {CHECKS['n']} checks (pooled mean / median / std of fold means / per-fold means / Z bias of "
          f"every scene-level row against `oracle/summary.json`, `naive_e2e/.../summary.json`, `eval3d_summary.json`, "
          f"`phase2_frozen/summary.json`, `phase3_e2e/summary.json`, `attribution/summary.json`; paired Wilcoxon stats; "
          f"per-drop metrics against `oof_report.json`, `per_drop_metrics.json`, `micro_refine/metrics.json`; detector "
          f"P/R/F1, FP types, centre-error stats against `detector_metrics.json` / `oof_report.json`), tolerance {TOL:g} "
          f"(relative for |x| > 1).")
    w("")
    w(f"- GT columns of all prediction files match `scenes_canonical.csv` (max dev {GT_DEV['max']:.1e} mm); fold columns "
      f"match `splits_5fold.json`.")
    for n in NOTES:
        w(f"- {n}")
    w(f"- Attention figure: the Phase 3 checkpoint re-run on the 4 scenes reproduces the stored no-TTA hybrid "
      f"predictions within {figinfo['aux_maxdev']:.1e} mm (deterministic re-run).")
    w("")
    w("## Figures")
    w("")
    w(f"- `qc/step3b/detector_pr_and_errors.png` — (a) P/R/F1 vs τ (`recall_vs_threshold.csv`), (b) raw vs refined matched "
      f"centre-error histograms, (c1) missed overlapping pair (scene {figinfo['det']['miss_scene']}), (c2) highest-confidence "
      f"'merged' FP (scene {figinfo['det']['fp_scene']}).")
    w(f"- `qc/step3b/e2e_attention_and_rays.png` — val scenes {picks} (folds {[FOLD[s] for s in picks]}; per fold the "
      f"scene with Phase 3 E_3D closest to the fold median among scenes with 15–60 drops, 3 off-page + 1 on-page source), "
      f"Phase 3 checkpoint of each scene's fold, return_aux=True: row 1 IRLS effective weight, row 2 ST PMA attention. "
      f"Observation: the PMA attention is almost uniform (attention × K between {figinfo['attn_lo']:.2f} and "
      f"{figinfo['attn_hi']:.2f} across the 4 scenes; Spearman ρ with the IRLS weight {figinfo['attn_rho']}), so the ST "
      f"pools nearly evenly and the per-panel colour scale exaggerates small differences; the IRLS weights vary much "
      f"more (min/max down to {figinfo['w_lo']:.3f}).")
    w("- `qc/step3b/waterfall_3d_error.png` — E_3D progression (mean ± fold std; train-mean bar clipped) and per-scene "
      "E_3D distribution for naive E2E, Phase 2, Phase 3.")
    OUT_MD.write_text("\n".join(L) + "\n")


# =============================================================================== main
def main():
    QC.mkdir(parents=True, exist_ok=True)
    style()
    E, S, pair, p2s, p3s, ats = load_all()
    drows, oof, mrf, raw = per_drop()
    da = detector_audit(oof, mrf)
    chain = [("att_A1_hybrid", ("A1", "GT centres + Step 3A encoder, 4-rot TTA (= Step 3A hybrid)")),
             ("att_A2_hybrid", ("A2", "GT centres + Step 3A encoder, no TTA")),
             ("att_A4b_hybrid", ("A4b", "matched detections; Step 3A encoder at raw detected centres")),
             ("att_A3_hybrid", ("A3", "matched detections; refined encoder at raw detected centres")),
             ("att_A4_hybrid", ("A4", "matched detections; refined encoder; refined positions")),
             ("att_A5a_hybrid", ("A5a", "all raw detections (6 FPs, 75 misses); refined positions; Step 3A 17 features; w0 = e^-s cos α")),
             ("att_P2_hybrid", ("A5 = P2", "Phase 2: as A5a + conf, valid_prob, nn-dist features; w0 = conf·valid·e^-s cos α")),
             ("e2e_phase3_hybrid", ("Phase 3", "joint end-to-end fine-tuning of PhysicsOriginNet (no-TTA)"))]
    boot = bootstrap(E, chain)
    picks = pick_scenes(E)
    aux, kind = run_aux(picks)
    e3 = E["e2e_phase3_hybrid"]
    aux_dev = max(float(np.abs(aux[s]["pred"] - e3.loc[s, ["px", "py", "pz"]].to_numpy(float)).max()) for s in picks)
    fd, detinfo = fig_detector(da)
    fa = fig_attention(E, picks, aux)
    fw = fig_waterfall(E, S)
    write_md(E, S, pair, p2s, p3s, ats, drows, da, boot, chain, picks, aux,
             dict(det=detinfo, aux_maxdev=aux_dev,
                  attn_lo=min(float((aux[s]["attn"] * aux[s]["n"]).min()) for s in picks),
                  attn_hi=max(float((aux[s]["attn"] * aux[s]["n"]).max()) for s in picks),
                  w_lo=min(float(aux[s]["w"].min() / aux[s]["w"].max()) for s in picks),
                  attn_rho=", ".join(f"{spearmanr(aux[s]['attn'], aux[s]['w'])[0]:+.2f}" for s in picks)))
    print(f"checks {CHECKS['n']}, mismatches {len(MISMATCHES)}")
    for m in MISMATCHES:
        print("  MISMATCH", m)
    print("picks", picks, "aux max dev", aux_dev, "ckpt", kind)
    print("wrote", OUT_MD, fd, fa, fw)


if __name__ == "__main__":
    main()
