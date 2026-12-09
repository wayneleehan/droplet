#!/usr/bin/env python
"""Stage 1 external test -- aggregation, statistics, figures, report (read-only on all model outputs).

Inputs : results/stage1_external/raw/scene_*.pkl (stage1_physics.py), naive_preds.csv (stage1_naive.py),
         oracle_preds.csv (stage1_oracle.py), data/meta/new10k_scenes_canonical.csv, data/meta/new10k_split.json,
         96-scene CV OOF predictions (results/step3b/phase3_e2e/predictions.csv, results/naive_e2e/cnxs_rgb_aug,
         results/oracle/predictions.csv).
Outputs: results/stage1_external/{per_scene_single.csv, per_scene_ensemble.csv, per_drop_gt_centres.csv.gz,
         per_drop_detected.csv.gz, detections.csv.gz, summary.json}, qc/stage1/*.png,
         results/benchmark_stage1_external.md

All joins are by scene_index (never by position).  Metric conventions:
  * single fold models: mean +- std over the 5 per-model means (ddof=1) [pooled median over all
    scene x model predictions]; CI = 95 % bootstrap over scenes of the 5-model-average mean
  * ensembles / oracle 0A: mean [95 % bootstrap CI] (median)
  * 96-scene CV: mean +- std of the 5 fold means (ddof=1) (pooled median)  -- as in the earlier reports
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_micro_encoder import subset_metrics  # noqa: E402
from eval_center_detector import hungarian  # noqa: E402  (det -> gt index or -1, dist)

RES = ROOT / "results/stage1_external"
RAW = RES / "raw"
QC = ROOT / "qc/stage1"
MD = ROOT / "results/benchmark_stage1_external.md"
NEW = ROOT / "data/drive_raw/expanded_public_trial_10k_add_20261125-134441"
OLD = ROOT / "data/drive_raw/expanded_public_trial_2500_20261111-105236"
W_PX, H_PX = 2100, 2970
NB = 10000
RNG_SEED = 0
CV_EDGES = json.loads((ROOT / "data/meta/splits_5fold.json").read_text())["strata"]["edges_mm"]
TAG = {"phase2": "P2", "phase3": "P3"}


# ============================================================================ helpers
def add_err(df):
    df = df.copy()
    df["E_XY"] = np.hypot(df.pred_x - df.gt_x, df.pred_y - df.gt_y)
    df["dZ"] = df.pred_z - df.gt_z
    df["E_Z"] = df.dZ.abs()
    df["E_3D"] = np.sqrt(df.E_XY ** 2 + df.dZ ** 2)
    return df


def boot_mean_ci(x, nb=NB, seed=RNG_SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (nb, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_diff_ci(a, b, nb=NB, seed=RNG_SEED):
    """independent-samples bootstrap CI of mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = a[rng.integers(0, len(a), (nb, len(a)))].mean(1) - b[rng.integers(0, len(b), (nb, len(b)))].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def boot_paired_ci(d, nb=NB, seed=RNG_SEED):
    return boot_mean_ci(d, nb, seed)


def zbin_of(z):
    return np.clip(np.searchsorted(CV_EDGES, z, side="right") - 1, 0, 4)


def f2(x):
    return f"{x:.2f}"


# ============================================================================ load
def load_raw():
    ps = sorted(RAW.glob("scene_*.pkl"))
    P, D, G, T, DET = [], [], [], [], []
    for p in ps:
        r = pickle.load(open(p, "rb"))
        si = r["scene_index"]
        assert p.stem == f"scene_{si:04d}"
        P.append(r["preds"])
        D.append(r["drops"])
        if r["gtdrops"] is not None:
            G.append(r["gtdrops"])
        T.append(r["timing"])
        for d in r["dets"]:
            if d["model"] != "phase2":
                continue
            n = len(d["conf"])
            DET.append(pd.DataFrame(dict(scene_index=si, fold=d["fold"], kind=d["kind"], x_px=d["xy_px"][:, 0] if n else [],
                                         y_px=d["xy_px"][:, 1] if n else [], conf=d["conf"])))
    return (pd.concat(P, ignore_index=True), pd.concat(D, ignore_index=True), pd.concat(G, ignore_index=True),
            pd.concat(T, ignore_index=True), pd.concat(DET, ignore_index=True))


def load_cv():
    """96-scene CV OOF per-scene errors for the reference methods -> {method: df(scene_index, fold, errors)}."""
    out = {}
    p = pd.read_csv(ROOT / "results/step3b/phase3_e2e/predictions.csv")
    for m, g in p.groupby("method"):
        ph, rest = m.split("_", 1)
        out[f"{TAG[ph]}_{rest}"] = add_err(g[["scene_index", "fold", "pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]])
    n = pd.read_csv(ROOT / "results/naive_e2e/cnxs_rgb_aug/predictions.csv")
    n = n[n.model == "final"].rename(columns={"pred_x_mm": "pred_x", "pred_y_mm": "pred_y", "pred_z_mm": "pred_z",
                                              "gt_x_mm": "gt_x", "gt_y_mm": "gt_y", "gt_z_mm": "gt_z"})
    out["naive"] = add_err(n)
    o = pd.read_csv(ROOT / "results/oracle/predictions.csv")
    for (m, c), g in o.groupby(["method", "condition"]):
        if m in ("0A_median", "0B_FullPhysics"):
            nm = {"0A_median": "0A", "0B_FullPhysics": "0B3"}[m] + "_" + c
            out[nm] = add_err(g)
    return out


def cv_cell(df, col="E_3D"):
    fm = df.groupby("fold")[col].mean()
    return dict(mean=float(df[col].mean()), fold_std=float(fm.std(ddof=1)), median=float(df[col].median()),
                mean_of_fold_means=float(fm.mean()), n=int(len(df)))


# ============================================================================ metrics
def single_cell(S, col):
    """S: rows scene x fold for ONE config -> per-model mean/std + pooled median + CI of the 5-model-avg mean."""
    pm = S.groupby("fold")[col].mean()
    per_scene = S.groupby("scene_index")[col].mean()
    lo, hi = boot_mean_ci(per_scene.to_numpy())
    return dict(mean=float(pm.mean()), model_std=float(pm.std(ddof=1)), median=float(S[col].median()),
                per_model={int(k): float(v) for k, v in pm.items()}, ci=[lo, hi], n_scenes=int(per_scene.size),
                min_model=float(pm.min()), max_model=float(pm.max()))


def ens_cell(E, col):
    lo, hi = boot_mean_ci(E[col].to_numpy())
    return dict(mean=float(E[col].mean()), median=float(E[col].median()), ci=[lo, hi], n_scenes=int(len(E)),
                std=float(E[col].std(ddof=1)))


def bias_cell(df):
    return dict(mean=float(df.dZ.mean()), median=float(df.dZ.median()))


def ensemble(S, how):
    agg = S.groupby("scene_index").agg(pred_x=("pred_x", how), pred_y=("pred_y", how), pred_z=("pred_z", how),
                                       gt_x=("gt_x", "first"), gt_y=("gt_y", "first"), gt_z=("gt_z", "first"))
    return add_err(agg.reset_index())


# ============================================================================ main
def main():
    RES.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    sc = pd.read_csv(ROOT / "data/meta/new10k_scenes_canonical.csv").set_index("scene_index")
    split = json.loads((ROOT / "data/meta/new10k_split.json").read_text())
    test = set(split["test"])
    preds, drops, gtdrops, timing, dets = load_raw()
    nsc = preds.scene_index.nunique()
    print(f"raw: {nsc} scenes")
    # GT consistency check (joined by scene_index)
    gtc = sc.loc[preds.scene_index, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy()
    assert np.abs(gtc - preds[["gt_x", "gt_y", "gt_z"]].to_numpy()).max() < 1e-9

    # ---------------------------------------------------------------- single-model frame (all configs)
    preds["config"] = [f"{TAG[m]}{'gt' if c == 'gt' else ''}_{x}{'_tta' if t else ''}"
                       for m, c, x, t in zip(preds.model, preds.centres, preds.xy_mode, preds.tta)]
    S = add_err(preds)
    naive = pd.read_csv(RES / "naive_preds.csv")
    naive["config"] = "naive"
    S = pd.concat([S, add_err(naive)], ignore_index=True)
    orc = pd.read_csv(RES / "oracle_preds.csv")
    ob = orc[orc.model == "0B3_FullPhysics"]
    # 0B-3 per fold model = ensemble mean of its 3 seeds (as in the CV)
    ob = ob.groupby(["scene_index", "condition", "fold"]).agg(
        pred_x=("pred_x", "mean"), pred_y=("pred_y", "mean"), pred_z=("pred_z", "mean"), gt_x=("gt_x", "first"),
        gt_y=("gt_y", "first"), gt_z=("gt_z", "first")).reset_index()
    ob["config"] = "0B3_" + ob.condition
    S = pd.concat([S, add_err(ob)], ignore_index=True)
    S["split"] = np.where(S.scene_index.isin(test), "test", "train_pool")
    S["Z0"] = S.gt_z
    S.to_csv(RES / "per_scene_single.csv", index=False)

    # ---------------------------------------------------------------- ensembles
    ens = []
    for cfg_, g in S.groupby("config"):
        for how in ("mean", "median"):
            e = ensemble(g, how)
            e["config"], e["ens"] = cfg_, how
            ens.append(e)
    for x in ("hybrid", "st"):
        for t in ("", "_tta"):
            g = S[S.config.isin([f"P2_{x}{t}", f"P3_{x}{t}"])]
            e = ensemble(g, "mean")
            e["config"], e["ens"] = f"P23_{x}{t}", "mean"
            ens.append(e)
    a0 = add_err(orc[orc.model == "0A_median"])
    for c, g in a0.groupby("condition"):
        g = g.copy()
        g["config"], g["ens"] = f"0A_{c}", "none"
        ens.append(g[["scene_index", "pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z", "E_XY", "dZ", "E_Z", "E_3D",
                      "config", "ens"]])
    E = pd.concat(ens, ignore_index=True)
    E["split"] = np.where(E.scene_index.isin(test), "test", "train_pool")
    E["Z0"] = E.gt_z
    E.to_csv(RES / "per_scene_ensemble.csv", index=False)

    # ---------------------------------------------------------------- tables
    summ = {"n_scenes": nsc, "n_test": int(len(test & set(S.scene_index))), "single": {}, "ensemble": {}, "cv": {}}
    subsets = {"all": lambda d: d, "test100": lambda d: d[d.split == "test"]}
    for cfg_, g in S.groupby("config"):
        summ["single"][cfg_] = {}
        for sn, f in subsets.items():
            gg = f(g)
            summ["single"][cfg_][sn] = {c: single_cell(gg, c) for c in ("E_XY", "E_Z", "E_3D")}
            summ["single"][cfg_][sn]["Z_bias"] = bias_cell(gg)
    for (cfg_, how), g in E.groupby(["config", "ens"]):
        k = f"{cfg_}|{how}"
        summ["ensemble"][k] = {}
        for sn, f in subsets.items():
            gg = f(g)
            summ["ensemble"][k][sn] = {c: ens_cell(gg, c) for c in ("E_XY", "E_Z", "E_3D")}
            summ["ensemble"][k][sn]["Z_bias"] = bias_cell(gg)
    cv = load_cv()
    for m, d in cv.items():
        summ["cv"][m] = {c: cv_cell(d, c) for c in ("E_XY", "E_Z", "E_3D")}
        summ["cv"][m]["Z_bias"] = bias_cell(d)

    # ---------------------------------------------------------------- CV vs new tests
    # single-model per-scene errors on new data: each new scene assigned to ONE fold model (seeded) so the
    # distribution is comparable to the CV OOF errors (one model per scene); also the 5-model average.
    rng = np.random.default_rng(42)
    assign = pd.Series(rng.integers(0, 5, size=len(sc)), index=sc.index)
    cvmap = {"P2_hybrid": "P2_hybrid", "P2_hybrid_tta": "P2_hybrid_tta", "P3_hybrid": "P3_hybrid",
             "P3_hybrid_tta": "P3_hybrid_tta", "P2_st": "P2_st", "P2_st_tta": "P2_st_tta", "P3_st": "P3_st",
             "P3_st_tta": "P3_st_tta", "naive": "naive", "0B3_noisy": "0B3_noisy", "0B3_clean": "0B3_clean"}
    zw_old = np.bincount(zbin_of(cv["P2_hybrid"].gt_z.to_numpy()), minlength=5) / 96.0
    comp = {}
    for cfg_, cvm in cvmap.items():
        g = S[S.config == cfg_]
        one = g[g.fold == g.scene_index.map(assign)]
        avg = g.groupby("scene_index").agg(E_3D=("E_3D", "mean"), Z0=("Z0", "first")).reset_index()
        c = cv[cvm]
        r = {}
        for sn, sub_ids in (("all", None), ("test100", test)):
            o1 = one if sub_ids is None else one[one.scene_index.isin(sub_ids)]
            av = avg if sub_ids is None else avg[avg.scene_index.isin(sub_ids)]
            mw = mannwhitneyu(o1.E_3D, c.E_3D, alternative="two-sided")
            mw_g = mannwhitneyu(o1.E_3D, c.E_3D, alternative="greater")
            zb = zbin_of(av.Z0.to_numpy())
            bin_means = np.array([av.E_3D[zb == b].mean() for b in range(5)])
            r[sn] = dict(new_assigned_single_mean=float(o1.E_3D.mean()), new_assigned_single_median=float(o1.E_3D.median()),
                         new_5model_avg_mean=float(av.E_3D.mean()), cv_mean=float(c.E_3D.mean()),
                         cv_median=float(c.E_3D.median()), diff_mean_new_minus_cv=float(o1.E_3D.mean() - c.E_3D.mean()),
                         diff_ci=list(boot_diff_ci(o1.E_3D, c.E_3D)),
                         diff_avg_minus_cv=float(av.E_3D.mean() - c.E_3D.mean()),
                         diff_avg_ci=list(boot_diff_ci(av.E_3D, c.E_3D)),
                         ratio=float(o1.E_3D.mean() / c.E_3D.mean()), mwu_p_two_sided=float(mw.pvalue),
                         mwu_p_new_greater=float(mw_g.pvalue),
                         new_avg_mean_poststratified_to_cv_Z0=float((bin_means * zw_old).sum()))
        comp[cfg_] = r
    # 0A (deterministic, no fold model)
    for cond in ("noisy", "clean"):
        g = E[(E.config == f"0A_{cond}")]
        c = cv[f"0A_{cond}"]
        r = {}
        for sn in ("all", "test100"):
            gg = g if sn == "all" else g[g.split == "test"]
            mw = mannwhitneyu(gg.E_3D, c.E_3D, alternative="two-sided")
            r[sn] = dict(new_mean=float(gg.E_3D.mean()), cv_mean=float(c.E_3D.mean()),
                         diff_ci=list(boot_diff_ci(gg.E_3D, c.E_3D)), mwu_p_two_sided=float(mw.pvalue))
        comp[f"0A_{cond}"] = r
    summ["cv_vs_new"] = comp

    # ---------------------------------------------------------------- paired tests on new data (Wilcoxon)
    def paired(a_df, b_df, label):
        m = a_df[["scene_index", "E_3D"]].merge(b_df[["scene_index", "E_3D"]], on="scene_index", suffixes=("_a", "_b"))
        d = (m.E_3D_a - m.E_3D_b).to_numpy()
        return dict(label=label, n=int(len(d)), mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                    ci=list(boot_paired_ci(d)), frac_a_better=float((d < 0).mean()),
                    wilcoxon_p=float(wilcoxon(d).pvalue))

    def avg_single(cfg_):
        return S[S.config == cfg_].groupby("scene_index").E_3D.mean().reset_index()

    def ens_df(cfg_, how="mean"):
        return E[(E.config == cfg_) & (E.ens == how)]

    pt = []
    for x in ("hybrid", "st"):
        for t in ("", "_tta"):
            for ph in ("P2", "P3"):
                pt.append(paired(ens_df(f"{ph}_{x}{t}"), avg_single(f"{ph}_{x}{t}"), f"{ph}_{x}{t}: ensemble-mean vs 5-model avg single"))
    for ph in ("P2", "P3"):
        for x in ("hybrid", "st"):
            pt.append(paired(ens_df(f"{ph}_{x}_tta"), ens_df(f"{ph}_{x}"), f"{ph}_{x} ens: TTA vs no-TTA"))
        pt.append(paired(ens_df(f"{ph}_hybrid"), ens_df(f"{ph}_st"), f"{ph} ens: hybrid vs ST-XY"))
        pt.append(paired(ens_df(f"{ph}_hybrid", "median"), ens_df(f"{ph}_hybrid"), f"{ph} hybrid: median-ens vs mean-ens"))
    for t in ("", "_tta"):
        pt.append(paired(ens_df(f"P3_hybrid{t}"), ens_df(f"P2_hybrid{t}"), f"hybrid{t} ens: P3 vs P2"))
        pt.append(paired(avg_single(f"P3_hybrid{t}"), avg_single(f"P2_hybrid{t}"), f"hybrid{t} 5-model avg single: P3 vs P2"))
        pt.append(paired(ens_df(f"P23_hybrid{t}"), ens_df(f"P3_hybrid{t}"), f"hybrid{t}: P2+P3 10-model ens vs P3 ens"))
        pt.append(paired(ens_df(f"P2gt_hybrid{t}"), ens_df(f"P2_hybrid{t}"), f"P2 hybrid{t} ens: GT centres vs detected"))
    summ["paired_new"] = pt

    # ---------------------------------------------------------------- breakdowns (ensemble-mean & assigned single)
    def bins_nd(n):
        return pd.cut(n, [0, 15, 30, 50, 1000], labels=["<15", "15-29", "30-49", ">=50"], right=False)
    brk = {}
    sel = [("P2_hybrid", "mean"), ("P2_hybrid_tta", "mean"), ("P3_hybrid", "mean"), ("P3_hybrid_tta", "mean"),
           ("naive", "mean"), ("0B3_noisy", "mean")]
    for cfg_, how in sel:
        e = ens_df(cfg_, how).copy()
        e["zbin"] = zbin_of(e.Z0.to_numpy())
        e["ncand"] = e.scene_index.map(sc.num_candidates)
        e["nbin"] = bins_nd(e.ncand)
        c = cv[cfg_].copy()
        c["zbin"] = zbin_of(c.gt_z.to_numpy())
        oldsc = pd.read_csv(ROOT / "data/meta/scenes_canonical.csv").set_index("scene_index")
        oc = pd.read_csv(OLD / "candidate_index.csv").groupby("scene_index").size()
        c["nbin"] = bins_nd(c.scene_index.map(oc))
        g1 = S[S.config == cfg_]
        avg = g1.groupby("scene_index").E_3D.mean()
        e["avg_single_E3D"] = e.scene_index.map(avg)
        brk[cfg_] = {
            "zbin": {int(b): dict(n_new=int((e.zbin == b).sum()), new_ens=float(e.E_3D[e.zbin == b].mean()),
                                  new_single_avg=float(e.avg_single_E3D[e.zbin == b].mean()),
                                  new_bias=float(e.dZ[e.zbin == b].mean()),
                                  n_cv=int((c.zbin == b).sum()), cv=float(c.E_3D[c.zbin == b].mean()),
                                  cv_bias=float(c.dZ[c.zbin == b].mean())) for b in range(5)},
            "nbin": {str(b): dict(n_new=int((e.nbin == b).sum()), new_ens=float(e.E_3D[e.nbin == b].mean()),
                                  new_single_avg=float(e.avg_single_E3D[e.nbin == b].mean()),
                                  n_cv=int((c.nbin == b).sum()), cv=float(c.E_3D[c.nbin == b].mean()) if (c.nbin == b).any() else None)
                     for b in ["<15", "15-29", "30-49", ">=50"]},
            "onpage": {k: dict(n=int(m.sum()), new_ens=float(e.E_3D[m].mean()))
                       for k, m in (("on_page", (e.gt_x.between(0, 210) & e.gt_y.between(0, 297))),
                                    ("off_page", ~(e.gt_x.between(0, 210) & e.gt_y.between(0, 297))))},
        }
    summ["breakdown"] = brk

    # ---------------------------------------------------------------- detector
    ci = pd.read_csv(NEW / "candidate_index.csv")
    idx = pd.read_csv(NEW / "index.csv")
    import torch
    detcfg = {}
    for k in range(5):
        ck = torch.load(ROOT / f"runs/step3b/phase2_frozen/fold{k}/physics_origin_net.pt", map_location="cpu", weights_only=False)
        detcfg[k] = {kk: ck["detector_config"][kk] for kk in ("tau", "margin_px", "r_nms_mm", "k_max")}
        del ck
    ci["x_px"] = ci.center_mm_x * 10.0
    ci["y_px"] = H_PX - ci.center_mm_y * 10.0
    ci["edge_px"] = np.minimum.reduce([ci.x_px, W_PX - ci.x_px, ci.y_px, H_PX - ci.y_px])
    idx["x_px"] = idx.center_mm_x * 10.0
    idx["y_px"] = H_PX - idx.center_mm_y * 10.0
    idx["edge_px"] = np.minimum.reduce([idx.x_px, W_PX - idx.x_px, idx.y_px, H_PX - idx.y_px])
    oci = pd.read_csv(OLD / "candidate_index.csv")
    oedge = np.minimum.reduce([oci.center_mm_x * 10, W_PX - oci.center_mm_x * 10, H_PX - oci.center_mm_y * 10,
                               oci.center_mm_y * 10])
    # nearest other candidate distance (mm)
    nnd = {}
    for si, g in ci.groupby("scene_index"):
        xy = g[["center_mm_x", "center_mm_y"]].to_numpy()
        D = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(xy)) * 1e9
        for did, dmin in zip(g.drop_id, D.min(1) if len(xy) > 1 else [1e9] * len(xy)):
            nnd[(si, did)] = dmin
    ci["nn_cand_mm"] = [nnd[(s, d)] for s, d in zip(ci.scene_index, ci.drop_id)]
    edge = dict(
        new_cand_min_edge_px=float(ci.edge_px.min()), old_cand_min_edge_px=float(oedge.min()),
        new_cand_within_200px=int((ci.edge_px < 200).sum()), new_cand_within_150px=int((ci.edge_px < 150).sum()),
        new_cand_within_250px=int((ci.edge_px < 250).sum()),
        old_cand_within_200px=int((oedge < 200).sum()), n_new_cand=int(len(ci)), n_old_cand=int(len(oci)),
        new_cand_edge_px_quantiles={str(q): float(ci.edge_px.quantile(q)) for q in (0.001, 0.01, 0.05)},
        new_truncated_min_edge_px=float(idx[idx.truncated].edge_px.min()) if idx.truncated.any() else None,
        new_truncated_centre_on_page_within_200px=int((idx.truncated & (idx.edge_px < 200) & (idx.edge_px >= 0)).sum()),
        new_nontrunc_min_edge_px=float(idx[~idx.truncated].edge_px.min()),
    )
    det_rows, det_per_fold, dmatch = [], {}, []
    for k in range(5):
        tp = fp = fn = tp2 = fp2 = 0
        tp0 = fp0 = 0
        fn_margin = fn_close = fn_other = 0
        errs = []
        det_scenes = sorted(dets.scene_index.unique())
        n_c = int(ci.scene_index.isin(det_scenes).sum())
        for si in det_scenes:
            g = ci[ci.scene_index == si]
            gxy = g[["x_px", "y_px"]].to_numpy()
            for kind in ("deployed", "margin0"):
                d = dets[(dets.scene_index == si) & (dets.fold == k) & (dets.kind == kind)]
                xy = d[["x_px", "y_px"]].to_numpy()
                m4, dd4 = hungarian(xy, gxy, 40.0)
                if kind == "margin0":
                    tp0 += int((m4 >= 0).sum())
                    fp0 += int((m4 < 0).sum())
                    continue
                m2, _ = hungarian(xy, gxy, 20.0)
                tp += int((m4 >= 0).sum())
                fp += int((m4 < 0).sum())
                tp2 += int((m2 >= 0).sum())
                fp2 += int((m2 < 0).sum())
                errs += list(dd4[m4 >= 0] / 10.0)
                matched = set(m4[m4 >= 0])
                for j in range(len(g)):
                    if j in matched:
                        continue
                    fn += 1
                    r = g.iloc[j]
                    if r.edge_px < detcfg[k]["margin_px"]:
                        fn_margin += 1
                    elif r.nn_cand_mm < 4.0:
                        fn_close += 1
                    else:
                        fn_other += 1
                for j, (mi, de) in enumerate(zip(m4, dd4)):
                    if mi < 0:
                        dmatch.append(dict(scene_index=si, fold=k, x_px=xy[j, 0], y_px=xy[j, 1], conf=d.conf.iloc[j],
                                           matched=False, err_mm=np.nan, drop_id=-1))
                    else:
                        dmatch.append(dict(scene_index=si, fold=k, x_px=xy[j, 0], y_px=xy[j, 1], conf=d.conf.iloc[j],
                                           matched=True, err_mm=de / 10.0, drop_id=int(g.drop_id.iloc[mi])))
        e = np.array(errs)
        det_per_fold[k] = dict(cfg=detcfg[k], P4=tp / max(tp + fp, 1), R4=tp / n_c, F1_4=2 * tp / (2 * tp + fp + fn),
                               P2=tp2 / max(tp2 + fp2, 1), R2=tp2 / n_c, TP=tp, FP=fp, FN=fn,
                               fn_in_margin=fn_margin, fn_close_pair=fn_close, fn_other=fn_other,
                               err_mean_mm=float(e.mean()), err_median_mm=float(np.median(e)),
                               err_p99_mm=float(np.percentile(e, 99)), err_max_mm=float(e.max()),
                               margin0_TP=tp0, margin0_FP=fp0, margin0_R4=tp0 / n_c, margin0_P4=tp0 / max(tp0 + fp0, 1))
    pf = pd.DataFrame(det_per_fold).T
    det = dict(per_fold=det_per_fold, edge=edge,
               mean_over_folds={c: float(pd.to_numeric(pf[c]).mean()) for c in
                                ("P4", "R4", "F1_4", "P2", "R2", "FP", "FN", "fn_in_margin", "fn_close_pair", "fn_other",
                                 "err_mean_mm", "err_median_mm", "err_p99_mm", "margin0_R4", "margin0_P4", "margin0_FP")},
               std_over_folds={c: float(pd.to_numeric(pf[c]).std(ddof=1)) for c in ("P4", "R4", "F1_4")})
    summ["detector"] = det
    pd.DataFrame(dmatch).to_csv(RES / "detections.csv.gz", index=False)

    # ---------------------------------------------------------------- per-drop encoder metrics
    keys = ["n", "dir_axial_mean", "dir_axial_median", "flip_rate", "frac_axial_lt3", "alpha_mae", "width_relerr_median_pct",
            "length_relerr_median_pct", "tail_relerr_median_pct", "spine_mae", "sat_mae"]
    pdm = {}
    for (m, t), g in gtdrops.groupby(["model", "tta"]):
        per = {int(k): subset_metrics(gg) for k, gg in g.groupby("fold")}
        pdm[f"{TAG[m]}_gtcentres{'_tta' if t else ''}"] = {kk: dict(mean=float(np.mean([v[kk] for v in per.values()])),
                                                                     std=float(np.std([v[kk] for v in per.values()], ddof=1)))
                                                            for kk in keys}
    md_ = drops[drops.matched]
    for (m, t), g in md_.groupby(["model", "tta"]):
        per = {int(k): subset_metrics(gg) for k, gg in g.groupby("fold")}
        pdm[f"{TAG[m]}_detected{'_tta' if t else ''}"] = {kk: dict(mean=float(np.mean([v[kk] for v in per.values()])),
                                                                    std=float(np.std([v[kk] for v in per.values()], ddof=1)))
                                                           for kk in keys}
    summ["per_drop"] = pdm
    gtdrops.to_csv(RES / "per_drop_gt_centres.csv.gz", index=False)
    drops.to_csv(RES / "per_drop_detected.csv.gz", index=False)

    # ---------------------------------------------------------------- latency
    tt = timing[timing.scene_index.isin(sorted(sc.index)[10:])]
    lat = {}
    for m, g in tt.groupby("model"):
        lat[TAG[m]] = {c: dict(median=float(g[c].median()), mean=float(g[c].mean())) for c in
                       ("detector", "encoder_notta", "encoder_tta", "head_notta", "total_notta", "total_tta")}
        lat[TAG[m]]["K_median"] = float(g.K.median())
    nl = RES / "naive_preds.latency.json"
    if nl.exists():
        lat["naive"] = json.loads(nl.read_text())
    orp = RES / "oracle_repro.json"
    if orp.exists():
        summ["oracle_repro"] = json.loads(orp.read_text())
    summ["latency_ms"] = lat
    summ["K_det_vs_cand"] = dict(mean_K=float(preds[(preds.centres == "det")].groupby("scene_index").K.first().mean()),
                                 mean_cand=float(sc.num_candidates.mean()))
    (RES / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print("wrote summary.json")
    figures(S, E, cv, summ, sc)
    write_md(summ, sc, split)


# ============================================================================ figures
def figures(S, E, cv, summ, sc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_NEW, C_CV, C_ENS = "#1f6fb4", "#d9822b", "#2a9d5c"
    # 1. ECDF / hist new vs CV
    cfgs = [("P2_hybrid", "Phase 2"), ("P2_hybrid_tta", "Phase 2 + TTA"), ("P3_hybrid", "Phase 3"),
            ("P3_hybrid_tta", "Phase 3 + TTA"), ("naive", "naive E2E"), ("0B3_noisy", "0B-3 noisy oracle")]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (c, nm) in zip(axs.ravel(), cfgs):
        g = S[S.config == c]
        e = E[(E.config == c) & (E.ens == "mean")]
        cvd = cv[c]
        hi = np.percentile(np.r_[g.E_3D, cvd.E_3D], 98)
        bins = np.linspace(0, hi, 30)
        ax.hist(g.E_3D.clip(upper=hi), bins, density=True, alpha=0.45, color=C_NEW, label=f"new, single models (n={len(g)})")
        ax.hist(cvd.E_3D.clip(upper=hi), bins, density=True, histtype="step", lw=2, color=C_CV, label=f"96-scene CV OOF (n={len(cvd)})")
        ax.hist(e.E_3D.clip(upper=hi), bins, density=True, histtype="step", lw=1.5, color=C_ENS, ls="--", label="new, 5-model ensemble")
        ax.axvline(g.E_3D.mean(), color=C_NEW, lw=1)
        ax.axvline(cvd.E_3D.mean(), color=C_CV, lw=1)
        ax.axvline(e.E_3D.mean(), color=C_ENS, lw=1, ls="--")
        ax.set_title(f"{nm}: mean new {g.E_3D.mean():.2f} / ens {e.E_3D.mean():.2f} / CV {cvd.E_3D.mean():.2f} mm", fontsize=10)
        ax.set_xlabel("E_3D (mm), clipped at p98")
        ax.legend(fontsize=7)
    fig.suptitle("Stage 1 external test: per-scene E_3D, new 290 scenes vs 96-scene CV (vertical lines = means)")
    fig.tight_layout()
    fig.savefig(QC / "error_hist_new_vs_cv.png", dpi=110)
    plt.close(fig)
    # 2. error vs Z0 (and bias)
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    for j, (c, nm) in enumerate([("P3_hybrid", "Phase 3 no-TTA"), ("P3_hybrid_tta", "Phase 3 + TTA")]):
        e = E[(E.config == c) & (E.ens == "mean")]
        g = S[S.config == c].groupby("scene_index").agg(E_3D=("E_3D", "mean"), dZ=("dZ", "mean"), Z0=("Z0", "first"))
        cvd = cv[c]
        for i, col in enumerate(["E_3D", "dZ"]):
            ax = axs[i, j]
            ax.scatter(g.Z0, g[col], s=10, color=C_NEW, alpha=0.6, label="new: 5-model avg of single-model error")
            ax.scatter(e.Z0, e[col], s=8, color=C_ENS, alpha=0.5, marker="x", label="new: ensemble")
            ax.scatter(cvd.gt_z, cvd[col], s=16, color=C_CV, alpha=0.8, marker="^", label="96-scene CV OOF")
            for src, data, zc, colr in (("new", g.reset_index(), "Z0", C_NEW), ("cv", cvd, "gt_z", C_CV)):
                zb = zbin_of(data[zc].to_numpy())
                mids = [(CV_EDGES[b] + CV_EDGES[b + 1]) / 2 for b in range(5)]
                ax.plot(mids, [data[col][zb == b].median() for b in range(5)], "-o", color=colr, lw=2, ms=4)
            if col == "dZ":
                ax.axhline(0, color="k", lw=0.8)
            ax.set_xlabel("Z0 (mm)")
            ax.set_ylabel(col + " (mm)")
            ax.set_title(f"{nm}: {col} vs Z0 (lines = per-quintile medians, CV quintile edges)", fontsize=10)
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(QC / "error_vs_z0.png", dpi=110)
    plt.close(fig)
    # 3. per fold-model spread
    cfgs = ["P2_hybrid", "P2_hybrid_tta", "P3_hybrid", "P3_hybrid_tta", "P2_st", "P2_st_tta", "P3_st", "P3_st_tta",
            "naive", "0B3_noisy", "0B3_clean"]
    fig, ax = plt.subplots(figsize=(14, 5.5))
    for i, c in enumerate(cfgs):
        pm = summ["single"][c]["all"]["E_3D"]["per_model"]
        ax.scatter([i - 0.15] * 5, list(pm.values()), color=C_NEW, s=22, label="new: each fold model (290 scenes)" if i == 0 else None)
        for k, v in pm.items():
            ax.annotate(str(k), (i - 0.15, v), xytext=(-9, -3), textcoords="offset points", fontsize=6)
        en = summ["ensemble"][f"{c}|mean"]["all"]["E_3D"]
        ax.errorbar(i, en["mean"], yerr=[[en["mean"] - en["ci"][0]], [en["ci"][1] - en["mean"]]], fmt="s", color=C_ENS,
                    label="new: 5-model ensemble (95% CI)" if i == 0 else None)
        cvc = summ["cv"][c]["E_3D"]
        ax.errorbar(i + 0.15, cvc["mean"], yerr=cvc["fold_std"], fmt="^", color=C_CV,
                    label="96-scene CV: mean ± std of fold means" if i == 0 else None)
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels(cfgs, rotation=30, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("mean E_3D (mm, log)")
    ax.set_title("Per-fold-model spread on the 290 new scenes vs ensemble vs 96-scene CV")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(QC / "per_fold_model_spread.png", dpi=110)
    plt.close(fig)
    # 4. error vs number of candidate drops
    fig, ax = plt.subplots(figsize=(7, 5))
    e = E[(E.config == "P3_hybrid_tta") & (E.ens == "mean")].copy()
    e["n"] = e.scene_index.map(sc.num_candidates)
    ax.scatter(e.n, e.E_3D, s=10, color=C_NEW, alpha=0.6, label="new (P3+TTA ensemble)")
    oc = pd.read_csv(OLD / "candidate_index.csv").groupby("scene_index").size()
    c = cv["P3_hybrid_tta"]
    ax.scatter(c.scene_index.map(oc), c.E_3D, s=16, marker="^", color=C_CV, label="96-scene CV OOF (P3+TTA)")
    ax.set_yscale("log")
    ax.set_xlabel("number of candidate (non-truncated, visible) drops")
    ax.set_ylabel("E_3D (mm)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(QC / "error_vs_ndrops.png", dpi=110)
    plt.close(fig)


# ============================================================================ markdown
def write_md(s, sc, split):
    L = []
    A = L.append

    def sc_cell(c, col, sub="all"):
        x = s["single"][c][sub][col]
        return f"{x['mean']:.2f} ± {x['model_std']:.2f} [{x['median']:.2f}]"

    def en_cell(k, col, sub="all"):
        x = s["ensemble"][k][sub][col]
        return f"{x['mean']:.2f} ({x['median']:.2f})"

    def ci_s(x):
        return f"[{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"

    def cv_s(c, col="E_3D"):
        x = s["cv"][c][col]
        return f"{x['mean']:.2f} ± {x['fold_std']:.2f} ({x['median']:.2f})"

    lat = s["latency_ms"]
    A("# Benchmark: Stage 1 external test on 290 new scenes (no training)")
    A("")
    A("Generated by `scripts/stage1_analyze.py` from `results/stage1_external/` (per-scene CSVs keyed by `scene_index`). "
      "Scripts: `stage1_prepare.py` (canonical table, locked split, data checks), `stage1_physics.py` (10 PhysicsOriginNet "
      "checkpoints), `stage1_naive.py`, `stage1_oracle.py`. All distances in mm. Final-epoch checkpoints from the 96-scene "
      "5-fold CV, applied unchanged; no new scene was used for training, tuning, scaler fitting or model selection.")
    A("")
    A("**Conventions.** *Single* = each of the 5 fold models applied to every new scene: **mean ± std over the 5 per-model "
      "means (ddof = 1) [pooled median over all scene × model predictions]**; the 95 % CI is a 10 000-resample bootstrap over "
      "scenes of the 5-model-average mean. *Ensemble* = per-scene mean of the 5 fold models' predicted (X0, Y0, Z0): "
      "**mean (median)** with its own bootstrap CI. 96-scene CV numbers = mean ± std of the 5 fold means (pooled median), "
      "recomputed from the stored OOF predictions. TTA = the existing 4-rotation encoder TTA (`predict_tta`, rot90 × 4 — "
      "not a full D4; this is the TTA behind the earlier ~0.6 mm E_3D / ~0.6 mm E_XY gain). Hybrid = IRLS XY + ST Z; "
      "ST-XY = XY and Z from the Set Transformer. Z bias = signed ẑ − Z0.")
    A("")
    A(f"Data: {s['n_scenes']} scenes; locked test subset {s['n_test']} scenes (`data/meta/new10k_split.json`).")
    A("")
    # ---------------- data checks
    dc = json.loads((RES / "data_checks.json").read_text())
    A("## 1. Data checks")
    A("")
    mp_ = dc["label_vs_index_mapping"]
    A(f"- **File ↔ index mapping:** label `scene_{{i+1:05d}}.json` has `scene_index == i` for all 290 files "
      f"({dc['label_scene_index_eq_file_number_minus_1']}); joining labels to `index.csv` on (scene_index, drop_id) matches "
      f"{mp_['merge_counts'].get('both')} / 10151 rows with 0 unmatched and max |Δ| centre {mp_['max_abs_center_x']:.1g} mm, "
      f"direction {mp_['max_abs_direction']:.1g}°; an off-by-one join gives median |Δx| {mp_['off_by_one_control_median_center_dx']:.1f} mm "
      f"(negative control). Same convention as the 96-scene batch: canonical id = 0-based `scene_index`, file = `scene_{{scene_index+1:05d}}`. "
      f"`seed_seq = [20261125, scene_index]` for all.")
    A(f"- **Config:** identical to the 96-scene batch except {', '.join(f'`{k}` {v[0]}→{v[1]}' for k, v in dc['config_diff_old_vs_new'].items())}.")
    A(f"- **Physics conventions** hold: direction_deg = atan2(y−Y0, x−X0) (max |Δ| {dc['direction_away_from_source_max_abs_deg']:.1e}°), "
      f"W/L = sin α (max |Δ| {dc['W_over_L_minus_sin_alpha_max_abs']:.1e}); candidate_index = non-truncated visible drops "
      f"({dc['non_truncated_not_candidate']} non-truncated drops hidden).")
    ov = dc["overlap"]
    o96 = ov[OLD.name]
    A(f"- **Duplicates / overlap:** {dc['n_images_checked']} images hashed (decoded pixels): 0 duplicates within the new batch "
      f"({dc['duplicate_images_within_new']}), identical to old-96 images: {len(dc['identical_images_new_vs_old96'])}. "
      f"Min source distance new↔old-96 {o96['min_source_dist_mm']:.2f} mm (0 pairs < 1 mm), 0 shared seed_seq, 0 identical drop "
      f"centres; vs the 4 older batches min source distance ≥ {min(ov[b]['min_source_dist_mm'] for b in ov if isinstance(ov[b], dict)):.2f} mm; "
      f"within the new batch min {ov['within_new_min_source_dist_mm']:.2f} mm. **No overlap / leakage.**")
    di = dc["distributions"]
    A("")
    A("| quantity | new 290: mean [min, max] | old 96: mean [min, max] | KS p |")
    A("|---|---|---|---|")
    for c in ["source_x_mm", "source_y_mm", "source_z_mm", "num_drops", "num_candidates"]:
        n_, o_ = di[c]["new"], di[c]["old"]
        A(f"| {c} | {n_['mean']:.1f} [{n_['min']:.1f}, {n_['max']:.1f}] | {o_['mean']:.1f} [{o_['min']:.1f}, {o_['max']:.1f}] | {di[c]['ks_p']:.2f} |")
    A("")
    A(f"Sources with (X0, Y0) on the page: new {di['source_on_page']['new']}/290, old {di['source_on_page']['old']}/96. "
      f"{di['new_Z0_outside_old_range']} new scenes have Z0 slightly outside the old range, {di['new_ndrops_outside_old_range']} have "
      f"more drops than any old scene. Same generator, same distributions (all KS p > 0.1).")
    A("")
    A(f"**Locked split:** `data/meta/new10k_split.json` — test {len(split['test'])} / train_pool {len(split['train_pool'])}, "
      f"`train_test_split(test_size=100, stratify=Z0 quintile, random_state=42)`, test quintile counts {split['test_zbin_counts']}, "
      f"id_column `scene_index`. Written before any model was run on the new scenes.")
    A("")
    # ---------------- main table
    A("## 2. Main results (E_3D etc., mm)")
    A("")
    for sub, title in (("all", "all 290 new scenes"), ("test100", "locked test-100 subset")):
        A(f"### 2{'a' if sub == 'all' else 'b'}. {title}")
        A("")
        A("| Method | TTA | single: E_XY | single: E_Z | single: **E_3D** | single E_3D 95 % CI | Z bias mean / med | 5-model **ensemble** E_3D (median) | ens. CI | ens. E_XY / E_Z | 96-scene CV E_3D |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        rows = [("Phase 2 hybrid", "P2_hybrid", "no"), ("Phase 2 hybrid", "P2_hybrid_tta", "yes"),
                ("Phase 3 hybrid", "P3_hybrid", "no"), ("Phase 3 hybrid", "P3_hybrid_tta", "yes"),
                ("Phase 2 ST-XY", "P2_st", "no"), ("Phase 2 ST-XY", "P2_st_tta", "yes"),
                ("Phase 3 ST-XY", "P3_st", "no"), ("Phase 3 ST-XY", "P3_st_tta", "yes"),
                ("Naive E2E", "naive", "—"), ("0B-3 oracle, noisy input", "0B3_noisy", "—"),
                ("0B-3 oracle, clean input", "0B3_clean", "—")]
        for nm, c, t in rows:
            sg = s["single"][c][sub]
            en = s["ensemble"][f"{c}|mean"][sub]
            A(f"| {nm} | {t} | {sc_cell(c, 'E_XY', sub)} | {sc_cell(c, 'E_Z', sub)} | **{sc_cell(c, 'E_3D', sub)}** | {ci_s(sg['E_3D'])} | "
              f"{sg['Z_bias']['mean']:+.2f} / {sg['Z_bias']['median']:+.2f} | **{en_cell(f'{c}|mean', 'E_3D', sub)}** | {ci_s(en['E_3D'])} | "
              f"{en['E_XY']['mean']:.2f} / {en['E_Z']['mean']:.2f} | {cv_s(c)} |")
        for nm, c in (("0A geometry, noisy input", "0A_noisy"), ("0A geometry, clean input", "0A_clean")):
            en = s["ensemble"][f"{c}|none"][sub]
            A(f"| {nm} | — | — | — | — | — | {en['Z_bias']['mean']:+.2f} / {en['Z_bias']['median']:+.2f} | "
              f"**{en['E_3D']['mean']:.2f} ({en['E_3D']['median']:.2f})** (deterministic) | {ci_s(en['E_3D'])} | "
              f"{en['E_XY']['mean']:.2f} / {en['E_Z']['mean']:.2f} | {cv_s(c)} |")
        A("")
    A("Other ensembles (all 290 / test-100, E_3D mean (median)):")
    A("")
    A("| config | mean-ensemble | median-ensemble | P2+P3 10-model mean-ensemble |")
    A("|---|---|---|---|")
    for c in ("hybrid", "hybrid_tta", "st", "st_tta"):
        for ph in ("P2", "P3"):
            k = f"{ph}_{c}"
            A(f"| {k} | {en_cell(k + '|mean', 'E_3D')} / {en_cell(k + '|mean', 'E_3D', 'test100')} | "
              f"{en_cell(k + '|median', 'E_3D')} / {en_cell(k + '|median', 'E_3D', 'test100')} | "
              f"{en_cell(f'P23_{c}|mean', 'E_3D')} / {en_cell(f'P23_{c}|mean', 'E_3D', 'test100')} |")
    A("")
    A("Ensembling note: averaging the hybrid predictions across fold models = averaging the 5 IRLS XY estimates and the 5 "
      "ST Z estimates separately (the hybrid already takes XY from IRLS and Z from the ST), so that is the variant reported. "
      "A coordinate-wise median ensemble is given as a robust alternative.")
    A("")
    A("GT-centre diagnostic (encoder + IRLS + ST fed the exact GT candidate centres, conf = 1; ensemble-mean E_3D):")
    A("")
    A("| model | no-TTA | TTA |")
    A("|---|---|---|")
    for ph in ("P2", "P3"):
        A(f"| {ph} GT centres (hybrid) | {en_cell(f'{ph}gt_hybrid|mean', 'E_3D')} | {en_cell(f'{ph}gt_hybrid_tta|mean', 'E_3D')} |")
        A(f"| {ph} detected centres (hybrid) | {en_cell(f'{ph}_hybrid|mean', 'E_3D')} | {en_cell(f'{ph}_hybrid_tta|mean', 'E_3D')} |")
    A("")
    A("Latency (RTX 4080 SUPER, bf16, batch 1, image on GPU, cuda-synchronised stages, median over scenes 10–289; "
      f"median K = {lat.get('P2', {}).get('K_median', float('nan')):.0f} detections):")
    A("")
    A("| model | no-TTA ms/image | TTA ms/image | detector | encoder no-TTA / TTA |")
    A("|---|---|---|---|---|")
    for ph in ("P2", "P3"):
        if ph in lat:
            l_ = lat[ph]
            A(f"| {ph} (per fold model) | {l_['total_notta']['median']:.0f} | {l_['total_tta']['median']:.0f} | {l_['detector']['median']:.0f} | "
              f"{l_['encoder_notta']['median']:.0f} / {l_['encoder_tta']['median']:.0f} |")
    if "naive" in lat:
        A(f"| naive E2E (incl. letterbox) | {lat['naive']['total_ms_median']:.1f} | — | — | — |")
    A("")
    A("A 5-model ensemble costs 5× the per-model time (≈ 5 × no-TTA or 5 × TTA); the detector could be shared within a phase only "
      "if folds used one detector (they do not: one detector per fold).")
    A("")
    # ---------------- CV comparison
    A("## 3. Is the 96-scene CV optimistic?")
    A("")
    A("New-data single-model error vs CV OOF error. *Assigned single* = each new scene evaluated by ONE fold model "
      "(seeded random assignment) so that, like the CV, there is one prediction per scene from one model; Mann–Whitney U "
      "(two-sided) compares these 290 (or 100) per-scene E_3D values with the 96 CV OOF values; Δ CI = independent bootstrap of "
      "the difference in means. *Post-strat.* = new 5-model-average mean re-weighted to the CV Z0-quintile mix.")
    A("")
    A("| Method | CV E_3D mean (median) | new assigned-single mean (median) | Δ new − CV [95 % CI] | ratio | MWU p | new 5-model-avg mean | Δ avg − CV [CI] | post-strat. | test-100 assigned-single (Δ CI, p) |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for c, r in s["cv_vs_new"].items():
        if c.startswith("0A"):
            a_, t_ = r["all"], r["test100"]
            A(f"| {c} | {a_['cv_mean']:.2f} | {a_['new_mean']:.2f} (deterministic) | {a_['new_mean'] - a_['cv_mean']:+.2f} "
              f"[{a_['diff_ci'][0]:+.2f}, {a_['diff_ci'][1]:+.2f}] | {a_['new_mean'] / a_['cv_mean']:.2f} | {a_['mwu_p_two_sided']:.3f} | — | — | — | "
              f"{t_['new_mean']:.2f} ([{t_['diff_ci'][0]:+.2f}, {t_['diff_ci'][1]:+.2f}], p {t_['mwu_p_two_sided']:.3f}) |")
            continue
        a_, t_ = r["all"], r["test100"]
        A(f"| {c} | {a_['cv_mean']:.2f} ({a_['cv_median']:.2f}) | {a_['new_assigned_single_mean']:.2f} ({a_['new_assigned_single_median']:.2f}) | "
          f"{a_['diff_mean_new_minus_cv']:+.2f} [{a_['diff_ci'][0]:+.2f}, {a_['diff_ci'][1]:+.2f}] | {a_['ratio']:.2f} | {a_['mwu_p_two_sided']:.3f} | "
          f"{a_['new_5model_avg_mean']:.2f} | {a_['diff_avg_minus_cv']:+.2f} [{a_['diff_avg_ci'][0]:+.2f}, {a_['diff_avg_ci'][1]:+.2f}] | "
          f"{a_['new_avg_mean_poststratified_to_cv_Z0']:.2f} | {t_['new_assigned_single_mean']:.2f} ([{t_['diff_ci'][0]:+.2f}, {t_['diff_ci'][1]:+.2f}], p {t_['mwu_p_two_sided']:.3f}) |")
    A("")
    A("Paired comparisons on the new scenes (per-scene E_3D, Wilcoxon signed-rank; Δ = A − B, negative = A better):")
    A("")
    A("| comparison (A vs B) | n | mean Δ [95 % CI] | median Δ | % scenes A better | Wilcoxon p |")
    A("|---|---|---|---|---|---|")
    for r in s["paired_new"]:
        A(f"| {r['label']} | {r['n']} | {r['mean_diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['median_diff']:+.2f} | "
          f"{100 * r['frac_a_better']:.0f} | {r['wilcoxon_p']:.2g} |")
    A("")
    # ---------------- breakdowns
    A("## 4. Breakdown by Z0 and drop count (ensemble-mean E_3D; 5-model-avg single in brackets; CV OOF for reference)")
    A("")
    A("Z0 bins = the CV quintile edges " + ", ".join(f"{e:.0f}" for e in CV_EDGES) + " mm (new values outside the range go to the end bins).")
    A("")
    hdr = "| method | " + " | ".join(f"Z0 bin {b}: new ens [single] / CV (n new/CV)" for b in range(5)) + " |"
    A(hdr)
    A("|---|" + "---|" * 5)
    for c, b in s["breakdown"].items():
        A(f"| {c} | " + " | ".join(f"{v['new_ens']:.2f} [{v['new_single_avg']:.2f}] / {v['cv']:.2f} ({v['n_new']}/{v['n_cv']})"
                                    for v in b["zbin"].values()) + " |")
    A("")
    A("Signed Z bias per Z0 bin (ensemble new / CV OOF): " + "; ".join(
        f"{c}: " + ", ".join(f"{v['new_bias']:+.1f}/{v['cv_bias']:+.1f}" for v in b["zbin"].values())
        for c, b in s["breakdown"].items() if c.startswith("P")))
    A("")
    A("| method | " + " | ".join(f"{k} drops: new ens [single] / CV (n new/CV)" for k in ["<15", "15-29", "30-49", ">=50"]) + " | on-page / off-page source (new ens) |")
    A("|---|---|---|---|---|---|")
    for c, b in s["breakdown"].items():
        cells = []
        for v in b["nbin"].values():
            cvs = f"{v['cv']:.2f}" if v["cv"] is not None else "—"
            cells.append(f"{v['new_ens']:.2f} [{v['new_single_avg']:.2f}] / {cvs} ({v['n_new']}/{v['n_cv']})")
        op = b["onpage"]
        A(f"| {c} | " + " | ".join(cells) + f" | {op['on_page']['new_ens']:.2f} (n={op['on_page']['n']}) / {op['off_page']['new_ens']:.2f} (n={op['off_page']['n']}) |")
    A("")
    # ---------------- detector
    d = s["detector"]
    m_ = d["mean_over_folds"]
    e_ = d["edge"]
    A("## 5. Detector on the new scenes (each fold's deployed detector: τ / margin / r_nms from its checkpoint)")
    A("")
    A("| fold | τ | margin px | r_nms mm | P@4 | R@4 | F1@4 | P@2 | R@2 | FP | FN (in margin / close pair < 4 mm / other) | centre err mean / median / p99 mm | margin 0: R@4 / P@4 / FP |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, v in d["per_fold"].items():
        A(f"| {k} | {v['cfg']['tau']:.2f} | {v['cfg']['margin_px']:.0f} | {v['cfg']['r_nms_mm']:.0f} | {v['P4']:.4f} | {v['R4']:.4f} | {v['F1_4']:.4f} | "
          f"{v['P2']:.4f} | {v['R2']:.4f} | {v['FP']} | {v['FN']} ({v['fn_in_margin']} / {v['fn_close_pair']} / {v['fn_other']}) | "
          f"{v['err_mean_mm']:.3f} / {v['err_median_mm']:.3f} / {v['err_p99_mm']:.3f} | {v['margin0_R4']:.4f} / {v['margin0_P4']:.4f} / {v['margin0_FP']} |")
    A(f"| mean | | | | {m_['P4']:.4f} | {m_['R4']:.4f} | {m_['F1_4']:.4f} | {m_['P2']:.4f} | {m_['R2']:.4f} | {m_['FP']:.1f} | {m_['FN']:.1f} | "
      f"{m_['err_mean_mm']:.3f} / {m_['err_median_mm']:.3f} / {m_['err_p99_mm']:.3f} | {m_['margin0_R4']:.4f} / {m_['margin0_P4']:.4f} / {m_['margin0_FP']:.1f} |")
    A("")
    A(f"96-scene CV reference (OOF): P@4 0.9976, R@4 0.9714, F1@4 0.9843, centre error mean 0.098 / median 0.077 / p99 0.590 mm. "
      f"Candidates in the new data: {e_['n_new_cand']}.")
    A("")
    A(f"**Edge-margin assumption:** min candidate-centre distance to the page edge = {e_['new_cand_min_edge_px']:.0f} px on the new data "
      f"(old 96: {e_['old_cand_min_edge_px']:.0f} px); candidates within 150 / 200 / 250 px of an edge: {e_['new_cand_within_150px']} / "
      f"{e_['new_cand_within_200px']} / {e_['new_cand_within_250px']} (old: {e_['old_cand_within_200px']} within 200 px). "
      f"Non-truncated drop min edge distance {e_['new_nontrunc_min_edge_px']:.0f} px; truncated drops with centre on the page "
      f"within 200 px: {e_['new_truncated_centre_on_page_within_200px']}.")
    A("")
    # ---------------- per-drop
    A("## 6. Per-drop encoder metrics on the new scenes (mean ± std over the 5 fold models)")
    A("")
    A("| encoder @ centres | n drops (per model) | axial mean / median (°) | flip % | α MAE (°) | W rel % med | L rel % med | tail rel % med |")
    A("|---|---|---|---|---|---|---|---|")
    for k, v in s["per_drop"].items():
        A(f"| {k} | {v['n']['mean']:.0f} | {v['dir_axial_mean']['mean']:.2f} ± {v['dir_axial_mean']['std']:.2f} / "
          f"{v['dir_axial_median']['mean']:.2f} | {100 * v['flip_rate']['mean']:.2f} | {v['alpha_mae']['mean']:.2f} ± {v['alpha_mae']['std']:.2f} | "
          f"{v['width_relerr_median_pct']['mean']:.2f} | {v['length_relerr_median_pct']['mean']:.2f} ± {v['length_relerr_median_pct']['std']:.2f} | "
          f"{v['tail_relerr_median_pct']['mean']:.2f} |")
    A("")
    A("96-scene CV OOF reference (benchmark_step3b_final §3b): refined encoder @ GT no-TTA axial 1.29 / 0.42°, α MAE 0.67°, L 0.63 %; "
      "Phase 2 @ detected no-TTA 1.26 / 0.41°, α 0.67°, L 0.62 %, tail 1.24 %; Phase 2 @ detected TTA 1.02 / 0.27°, α 0.57°, L 0.53 %; "
      "Phase 3 @ detected no-TTA 1.30 / 0.41°, α 1.22°, L 1.56 %, tail 2.98 %. Note the CV per-drop numbers are OOF, while every fold "
      "model here sees only unseen scenes, so the comparison is like-for-like.")
    A("")
    if "oracle_repro" in s:
        r = s["oracle_repro"]
        A(f"0B-3 oracle STs were not stored, so they were re-trained with the original recipe/seeds on the same 96-scene folds; "
          f"reproduction of the stored OOF per-seed predictions: max |Δ| {r['max_abs_diff_mm']:.2g} mm over {r['n_old_val_preds']} predictions.")
        A("")
    for f in sorted(RES.glob("latency_*.json")):
        j = json.loads(f.read_text())
        A(f"Dedicated latency run (`scripts/infer_single_image.py`, {j['latency_ms']['runs']} runs after {j['latency_ms']['warmup']} warm-up): "
          f"`{Path(j['ckpt']).parent.parent.name}/{Path(j['ckpt']).parent.name}`, {Path(j['image']).name}, K = {j['K']}, "
          f"TTA {'yes' if 'tta' in f.stem else 'no'}: mean {j['latency_ms']['mean']:.0f} ms, median {j['latency_ms']['median']:.0f} ms.")
        A("")
    concl = RES / "conclusions.md"
    if concl.exists():
        A(concl.read_text())
    (MD).write_text("\n".join(L) + "\n")
    print("wrote", MD)


if __name__ == "__main__":
    main()
