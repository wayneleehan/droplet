"""Step 3A summary report: per-drop micro-physics encoder (Task 1) + 3D source evaluation (Task 2).

Reads only existing result files (no training) and writes
  results/benchmark_step3a.md
  qc/step3a/{direction_error_by_alpha,overlap_vs_isolated,uncertainty_calibration,
             z_scatter_step3a,error_3d_comparison}.png

All metrics are recomputed from the prediction CSVs and cross-checked against the stored
metrics.json / eval3d_summary.json; mismatches are listed in the report.

Run:  .venv/bin/python scripts/summarize_step3a.py
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R3 = ROOT / "results" / "step3a"
QC = ROOT / "qc" / "step3a"
OUT_MD = ROOT / "results" / "benchmark_step3a.md"
TOL = 1e-6

BACKBONES = {"convnext_small": "ConvNeXt-S", "dinov3_s_lora": "DINOv3-S LoRA"}
VARIANTS = {  # eval dir -> (backbone, label)
    "cnx_fixed": ("convnext_small", "fixed"),
    "cnx_jitter": ("convnext_small", "jitter"),
    "cnx_jitter_emb": ("convnext_small", "jitter_emb"),
    "dino_fixed": ("dinov3_s_lora", "fixed"),
    "dino_jitter": ("dinov3_s_lora", "jitter"),
}
SIMS = {"sim_oracle": "fixed per scene", "sim_oracle_redraw": "redrawn per sample (0B protocol)",
        "sim_oracle_jitter": "fixed + jitter 3°/5 %"}

# colour-blind-safe categorical slots (validated reference palette, light mode)
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
C_GREY, C_INK, C_INK2 = "#8a8985", "#0b0b0b", "#52514e"
BB_COL = {"convnext_small": C_BLUE, "dinov3_s_lora": C_ORANGE}

ORACLE = {"dir_mean_abs": 3.0 * math.sqrt(2 / math.pi), "dir_median_abs": 3.0 * 0.6745,
          "rel_mean_abs_pct": 5.0 * math.sqrt(2 / math.pi), "rel_median_abs_pct": 5.0 * 0.6745}

mismatches = []
breakdown_bug = []  # (run, label-aligned max dev, positional max dev)


def flag(where, key, a, b, tol=TOL):
    if a is None or b is None:
        return
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return
    if not (abs(a - b) <= tol * max(1.0, abs(b))):
        mismatches.append(f"{where}: `{key}` recomputed {a:.6g} vs stored {b:.6g}")


# ----------------------------------------------------------------------------- per-drop metrics
def wrap_deg(a):
    r = np.mod(np.asarray(a, float) + 180.0, 360.0) - 180.0
    return np.where(r == -180.0, 180.0, r)


def dir_errs(d):
    ef = np.abs(wrap_deg(d.pred_direction_deg.values - d.gt_direction_deg.values))
    return ef, np.minimum(ef, 180.0 - ef)


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def subset_metrics(d):
    ef, ea = dir_errs(d)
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
        m[f"{nm}_pearson"] = pearson(d["pred_" + k], d["gt_" + k])
    m["logvar_vs_logfullerr_pearson"] = pearson(d.pred_log_var, np.log(ef + 1e-3))
    m["logvar_vs_fullerr_spearman"] = spearman(d.pred_log_var, ef)
    m["logvar_vs_axialerr_spearman"] = spearman(d.pred_log_var, ea)
    return m


def subsets(df):
    ov = df.overlap.astype(bool)
    return {"all": df, "alpha_lt60": df[df.gt_impact_angle_deg < 60], "alpha_ge60": df[df.gt_impact_angle_deg >= 60],
            "isolated": df[~ov], "overlap": df[ov]}


def load_drops():
    drops, res = {}, {}
    for bb in BACKBONES:
        stored = json.loads((R3 / bb / "metrics.json").read_text())
        res[bb] = {"stored": stored}
        for tag, fn in [("tta", "oof_drop_preds.csv"), ("notta", "oof_drop_preds_notta.csv")]:
            df = pd.read_csv(R3 / bb / fn)
            drops[(bb, tag)] = df
            res[bb][tag] = {s: subset_metrics(g) for s, g in subsets(df).items()}
            res[bb][tag]["per_fold_axial_mean"] = {int(f): float(dir_errs(g)[1].mean()) for f, g in df.groupby("fold")}
            # cross-check
            for s, m in res[bb][tag].items():
                st = stored[tag][s]
                if s == "per_fold_axial_mean":
                    for f, v in m.items():
                        flag(f"{bb}/metrics.json [{tag}]", f"per_fold_axial_mean[{f}]", v, float(st[str(f)]))
                    continue
                for k, v in m.items():
                    if k in st:
                        flag(f"{bb}/metrics.json [{tag}/{s}]", k, float(v), float(st[k]))
                    else:
                        mismatches.append(f"{bb}/metrics.json [{tag}/{s}]: key `{k}` missing")
    # sanity: both backbones / both TTA modes cover the same drops with the same GT
    key = ["fold", "scene_index", "drop_id"]
    ref = drops[("convnext_small", "tta")].sort_values(key).reset_index(drop=True)
    for k, df in drops.items():
        d = df.sort_values(key).reset_index(drop=True)
        if not (d[key].equals(ref[key]) and np.allclose(d.gt_direction_deg, ref.gt_direction_deg)
                and (d.overlap.values == ref.overlap.values).all()):
            mismatches.append(f"drop set / GT of {k} differs from convnext tta")
    sim = pd.read_csv(R3 / "sim_oracle" / "oof_drop_preds_sim.csv")
    res["oracle_sim"] = {s: subset_metrics(g) for s, g in subsets(sim).items()}
    return drops, res, sim


# ----------------------------------------------------------------------------- 3D metrics
def err_cols(p):
    exy = np.hypot(p.pred_x - p.gt_x, p.pred_y - p.gt_y)
    ez = np.abs(p.pred_z - p.gt_z)
    return pd.DataFrame({"fold": p.fold.values, "scene_index": p.scene_index.values, "E_XY": exy.values,
                         "E_Z": ez.values, "E_3D": np.sqrt(exy.values ** 2 + ez.values ** 2),
                         "bias": (p.pred_z - p.gt_z).values})


def summarize3d(e):
    out = {}
    for k in ["E_XY", "E_Z", "E_3D"]:
        fm = e.groupby("fold")[k].mean()
        out[k] = {"mean": float(e[k].mean()), "std_fold_means": float(fm.std(ddof=1)), "median": float(e[k].median()),
                  "per_fold": {int(f): float(v) for f, v in fm.items()}, "n": int(len(e))}
    out["z_bias"] = {"mean": float(e.bias.mean()), "median": float(e.bias.median())}
    return out


def check3d(where, mine, st):
    for k in ["E_XY", "E_Z", "E_3D"]:
        for q in ["mean", "std_fold_means", "median"]:
            flag(where, f"{k}.{q}", mine[k][q], float(st[k][q]))
        for f, v in mine[k]["per_fold"].items():
            flag(where, f"{k}.per_fold[{f}]", v, float(st[k]["per_fold"][str(f)]))
    for q in ["mean", "median"]:
        flag(where, f"z_bias.{q}", mine["z_bias"][q], float(st["z_bias"][q]))


def load_3d():
    E, S, J = {}, {}, {}
    for d in list(VARIANTS) + list(SIMS):
        st = json.loads((R3 / d / "eval3d_summary.json").read_text())
        J[d] = st
        p = pd.read_csv(R3 / d / "eval3d_predictions.csv")
        for meth, g in p.groupby("method"):
            e = err_cols(g.sort_values(["fold", "scene_index"]))
            E[(d, meth)] = e
            S[(d, meth)] = summarize3d(e)
            if meth in st["methods"]:
                check3d(f"{d}/eval3d_summary.json [{meth}]", S[(d, meth)], st["methods"][meth])
            else:
                mismatches.append(f"{d}: method {meth} in predictions.csv but not in summary.json")
        # hybrid: XY from IRLS_full, Z from ST_ens
        a = p[p.method == "IRLS_full"].set_index(["fold", "scene_index"]).sort_index()
        b = p[p.method == "ST_ens"].set_index(["fold", "scene_index"]).sort_index()
        assert a.index.equals(b.index)
        h = a.copy()
        h["pred_z"] = b["pred_z"]
        e = err_cols(h.reset_index())
        E[(d, "hybrid")] = e
        S[(d, "hybrid")] = summarize3d(e)
        # scene-breakdown CSV consistency. n_drops / overlap_frac are per scene; the error columns are
        # checked both label-aligned (by scene_index) and positionally (file order of predictions.csv).
        sb = pd.read_csv(R3 / d / "eval3d_scene_breakdown.csv")
        lab_dev, pos_dev = 0.0, 0.0
        for meth in ["IRLS_full", "ST_ens"]:
            g = p[p.method == meth]
            pos = err_cols(g)  # file order of predictions.csv
            ee = pos.set_index("scene_index")
            for k in ["E_XY", "E_3D"]:
                lab_dev = max(lab_dev, float(np.abs(sb[f"{meth}_{k}"].values - ee.loc[sb.scene_index, k].values).max()))
                pos_dev = max(pos_dev, float(np.abs(sb[f"{meth}_{k}"].values - pos[k].values).max()))
        if lab_dev > 1e-6:
            breakdown_bug.append((d, lab_dev, pos_dev))
        # corrected scene table (n_drops / overlap_frac from the CSV are correct per scene)
        scd = sb[["scene_index", "n_drops", "overlap_frac"]].set_index("scene_index").sort_index()
        for meth in ["IRLS_full", "ST_ens", "hybrid"]:
            ee = E[(d, meth)].set_index("scene_index")
            scd[f"{meth}_E_XY"] = ee.loc[scd.index, "E_XY"].values
            scd[f"{meth}_E_3D"] = ee.loc[scd.index, "E_3D"].values
        bins = pd.qcut(scd["overlap_frac"].rank(method="first"), 3, labels=["low", "mid", "high"])
        terc = {}
        for labl, gg in scd.groupby(bins, observed=True):
            terc[str(labl)] = {"range": [float(gg.overlap_frac.min()), float(gg.overlap_frac.max())],
                               "n_scenes": int(len(gg)), **{c: float(gg[c].mean()) for c in scd.columns if "_E_" in c}}
            stv = st["breakdowns"]["overlap_terciles"][str(labl)]
            if stv["n_scenes"] != len(gg) or abs(stv["range"][0] - terc[str(labl)]["range"][0]) > 1e-9:
                mismatches.append(f"{d} overlap tercile {labl}: membership differs from stored")
        rho = {c: stats.spearmanr(scd.overlap_frac, scd[c]) for c in scd.columns if "_E_" in c}
        S[(d, "_scenes")] = scd
        S[(d, "_terciles")] = terc
        S[(d, "_rho")] = {c: (float(r.statistic), float(r.pvalue)) for c, r in rho.items()}
    return E, S, J


def load_step2():
    ref = {  # values quoted in results/benchmark_step1_step2.md (2 dp): E_XY, E_Z, E_3D means
        "naive": (18.09, 12.46, 23.12), "0B3_noisy": (10.15, 8.64, 14.54), "0B3_clean": (0.00, 3.47, 3.47),
        "0A_noisy": (11.90, 46.87, 50.01)}
    nv = pd.read_csv(ROOT / "results/naive_e2e/cnxs_rgb_aug/predictions.csv")
    nv = nv[nv.model == "final"].rename(columns={c: c.replace("_mm", "") for c in nv.columns})
    orc = pd.read_csv(ROOT / "results/oracle/predictions.csv")
    sel = {"naive": nv,
           "0B3_noisy": orc[(orc.method == "0B_FullPhysics") & (orc.condition == "noisy")],
           "0B3_clean": orc[(orc.method == "0B_FullPhysics") & (orc.condition == "clean")],
           "0A_noisy": orc[(orc.method == "0A_median") & (orc.condition == "noisy")]}
    E, S = {}, {}
    for k, p in sel.items():
        p = p.sort_values(["fold", "scene_index"])
        E[k] = err_cols(p)
        S[k] = summarize3d(E[k])
        for i, kk in enumerate(["E_XY", "E_Z", "E_3D"]):
            if abs(round(S[k][kk]["mean"], 2) - ref[k][i]) > 0.0051:
                mismatches.append(f"Step 2 {k} {kk}: recomputed {S[k][kk]['mean']:.2f} vs benchmark_step1_step2.md {ref[k][i]:.2f}")
    return sel, E, S


# ----------------------------------------------------------------------------- formatting
def f2(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


def cell3d(s, k):
    m = s[k]
    if abs(m["mean"]) < 0.005:
        return f"{m['mean']:.1e} ± {m['std_fold_means']:.1e} ({m['median']:.1e})"
    return f"{m['mean']:.2f} ± {m['std_fold_means']:.2f} ({m['median']:.2f})"


def row3d(name, inp, s):
    return (f"| {name} | {inp} | {cell3d(s, 'E_XY')} | {cell3d(s, 'E_Z')} | {cell3d(s, 'E_3D')} | "
            f"{s['z_bias']['mean']:+.2f} / {s['z_bias']['median']:+.2f} |")


# ----------------------------------------------------------------------------- plots
def style_ax(ax):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(C_INK2)
    ax.tick_params(colors=C_INK2, labelsize=9)
    ax.grid(True, color="#e6e5e0", lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def setup_mpl():
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11,
                         "axes.labelcolor": C_INK, "text.color": C_INK, "axes.edgecolor": C_INK2,
                         "figure.facecolor": "white", "axes.facecolor": "#fcfcfb", "legend.frameon": False})


EPS_LOG = 0.01  # floor for log-scale plotting of errors


def plot_dir_by_alpha(drops):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    bins = np.arange(0, 95, 5)
    for ax, bb in zip(axes, BACKBONES):
        d = drops[(bb, "tta")]
        _, ea = dir_errs(d)
        a = d.gt_impact_angle_deg.values
        ax.scatter(a, np.maximum(ea, EPS_LOG), s=4, color=BB_COL[bb], alpha=0.18, lw=0, zorder=2, label="drop")
        idx = np.digitize(a, bins) - 1
        cx, med, q1, q3 = [], [], [], []
        for i in range(len(bins) - 1):
            v = ea[idx == i]
            if len(v) >= 10:
                cx.append(bins[i] + 2.5)
                med.append(np.median(v))
                q1.append(np.percentile(v, 25))
                q3.append(np.percentile(v, 75))
        ax.fill_between(cx, np.maximum(q1, EPS_LOG), q3, color=BB_COL[bb], alpha=0.25, lw=0, zorder=3, label="IQR (5° bins)")
        ax.plot(cx, med, color=C_INK, lw=2, marker="o", ms=4, zorder=4, label="median (5° bins)")
        ax.axhline(3.0, color=C_INK2, ls="--", lw=1.2, zorder=3)
        ax.text(1, 3.3, "3° (oracle noise σ)", color=C_INK2, fontsize=8)
        ax.axhline(ORACLE["dir_median_abs"], color=C_INK2, ls=":", lw=1.0, zorder=3)
        ax.text(1, 1.55, "oracle median |err| 2.02°", color=C_INK2, fontsize=8)
        ax.axvline(60, color=C_GREY, lw=0.8, zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(EPS_LOG, 120)
        ax.set_xlim(0, 90)
        ax.set_xlabel("GT impact angle α (deg)")
        ax.set_title(f"{BACKBONES[bb]} (OOF, 4-rot TTA, n={len(d)})")
        style_ax(ax)
    axes[0].set_ylabel("axial direction error (deg, log; floored at 0.01)")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Direction error vs impact angle — errors grow for near-circular stains (α ≥ 60°)", fontsize=11)
    fig.tight_layout()
    fig.savefig(QC / "direction_error_by_alpha.png")
    plt.close(fig)


def plot_overlap(drops):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    groups = [("α<60°", "isolated"), ("α<60°", "overlap"), ("α≥60°", "isolated"), ("α≥60°", "overlap")]
    pos, data, cols, labels = [], [], [], []
    for gi, (ag, ov) in enumerate(groups):
        for bi, bb in enumerate(BACKBONES):
            d = drops[(bb, "tta")]
            sel = (d.gt_impact_angle_deg < 60) if ag == "α<60°" else (d.gt_impact_angle_deg >= 60)
            sel &= d.overlap.astype(bool) if ov == "overlap" else ~d.overlap.astype(bool)
            _, ea = dir_errs(d[sel])
            data.append(np.maximum(ea, EPS_LOG))
            pos.append(gi * 3 + bi)
            cols.append(BB_COL[bb])
        labels.append((gi * 3 + 0.5, f"{ag}\n{ov}\n(n={int(sel.sum())})"))
    bp = ax.boxplot(data, positions=pos, widths=0.75, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color=C_INK, lw=1.8), whiskerprops=dict(color=C_INK2),
                    capprops=dict(color=C_INK2))
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
        patch.set_edgecolor(C_INK2)
    for p_, v in zip(pos, data):
        ax.plot(p_, v.mean(), marker="D", ms=5, color="white", mec=C_INK, zorder=5)
    ax.axhline(3.0, color=C_INK2, ls="--", lw=1.2)
    ax.text(10.6, 3.3, "3°", color=C_INK2, fontsize=8)
    ax.set_xticks([l[0] for l in labels])
    ax.set_xticklabels([l[1] for l in labels], fontsize=9)
    ax.set_yscale("log")
    ax.set_ylabel("axial direction error (deg, log)")
    h = [plt.Rectangle((0, 0), 1, 1, fc=BB_COL[bb], alpha=0.75, ec=C_INK2) for bb in BACKBONES]
    h.append(plt.Line2D([], [], marker="D", ls="", color="white", mec=C_INK))
    ax.legend(h, list(BACKBONES.values()) + ["mean"], loc="upper left", fontsize=8)
    ax.set_title("Direction error, overlap vs isolated drops (box = IQR, whiskers = 5–95 %, OOF TTA)")
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(QC / "overlap_vs_isolated.png")
    plt.close(fig)


def plot_calibration(drops):
    d = drops[("convnext_small", "tta")]
    _, ea = dir_errs(d)
    s = d.pred_log_var.values
    q = np.quantile(s, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(q, s, side="right") - 1, 0, 9)
    cx, med, q1, q3, rms, mean = [], [], [], [], [], []
    for i in range(10):
        v = ea[idx == i]
        cx.append(np.median(s[idx == i]))
        med.append(np.median(v)); q1.append(np.percentile(v, 25)); q3.append(np.percentile(v, 75))
        rms.append(np.sqrt(np.mean(v ** 2))); mean.append(v.mean())
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.scatter(s, np.maximum(ea, EPS_LOG), s=4, color=C_BLUE, alpha=0.15, lw=0, label="drop")
    ax.fill_between(cx, np.maximum(q1, EPS_LOG), q3, color=C_BLUE, alpha=0.25, lw=0, label="IQR (deciles of log-var)")
    ax.plot(cx, med, color=C_INK, lw=2, marker="o", ms=4, label="median")
    ax.plot(cx, rms, color=C_ORANGE, lw=2, marker="s", ms=4, label="RMS")
    xs = np.linspace(s.min(), s.max(), 100)
    ax.plot(xs, np.degrees(np.sqrt(np.exp(xs) / 10)), color=C_INK2, ls="--", lw=1.2,
            label="loss-optimal RMS: √(e^s/10) rad")
    rho = spearman(s, ea)
    ax.set_yscale("log")
    ax.set_ylim(EPS_LOG, 150)
    ax.set_xlabel("predicted direction log-variance s (TTA mean)")
    ax.set_ylabel("axial direction error (deg, log)")
    ax.set_title(f"ConvNeXt-S uncertainty head vs realised error (Spearman ρ = {rho:.2f}, n={len(d)})")
    ax.legend(fontsize=8, loc="upper left")
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(QC / "uncertainty_calibration.png")
    plt.close(fig)
    return list(zip(cx, med, rms, mean, [int((idx == i).sum()) for i in range(10)]))


def plot_z_scatter(E3, S3, s2sel):
    panels = []
    p = pd.read_csv(R3 / "cnx_fixed" / "eval3d_predictions.csv")
    p = p[p.method == "ST_ens"]
    panels.append(("Step 3A: ConvNeXt-S + ST_ens (fixed)", p.gt_z.values, p.pred_z.values, C_BLUE))
    n = s2sel["naive"]
    panels.append(("Step 2: Naive E2E (final epoch)", n.gt_z.values, n.pred_z.values, C_GREY))
    o = s2sel["0B3_noisy"]
    panels.append(("Step 1: 0B-3 FullPhysics, noisy oracle", o.gt_z.values, o.pred_z.values, C_AQUA))
    allz = np.concatenate([np.r_[a, b] for _, a, b, _ in panels])
    lo, hi = allz.min() - 10, allz.max() + 10
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharex=True, sharey=True)
    for ax, (t, g, pr, c) in zip(axes, panels):
        ax.plot([lo, hi], [lo, hi], color=C_INK2, lw=1, ls="--", zorder=1)
        ax.scatter(g, pr, s=16, color=c, alpha=0.8, edgecolor="white", lw=0.4, zorder=3)
        e = np.abs(pr - g)
        ax.text(0.04, 0.93, f"E_Z mean {e.mean():.2f} mm\nmedian {np.median(e):.2f} mm", transform=ax.transAxes,
                fontsize=9, va="top", color=C_INK)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("GT Z0 (mm)")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        style_ax(ax)
    axes[0].set_ylabel("predicted Z0 (mm)")
    fig.suptitle("Source height: GT vs predicted (96 OOF scenes; dashed: y = x)", fontsize=11)
    fig.tight_layout()
    fig.savefig(QC / "z_scatter_step3a.png")
    plt.close(fig)


def plot_bars(rows):
    # rows: (label, summary, colour, group)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, s, c, _) in zip(y, rows):
        m, sd = s["E_3D"]["mean"], s["E_3D"]["std_fold_means"]
        ax.barh(yi, m, height=0.62, color=c, edgecolor="white", lw=2, zorder=3)
        ax.errorbar(m, yi, xerr=sd, color=C_INK, lw=1.2, capsize=3, zorder=4)
        ax.text(m + sd + 0.6, yi, f"{m:.2f} ± {sd:.2f}", va="center", fontsize=8.5, color=C_INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlabel("E_3D (mm): pooled mean ± std of 5 fold means")
    groups = []
    for _, _, c, g in rows:
        if g not in [x[0] for x in groups]:
            groups.append((g, c))
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for _, c in groups], [g for g, _ in groups], loc="lower right", fontsize=8)
    ax.set_xlim(0, max(r[1]["E_3D"]["mean"] + r[1]["E_3D"]["std_fold_means"] for r in rows) * 1.18)
    ax.set_title("3D source error, 5-fold CV over 96 scenes (Step 3A uses GT drop centres)")
    style_ax(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(QC / "error_3d_comparison.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- report
def drop_table_dir(res):
    h = ("| backbone | subset | pred | n | dir full mean / med (°) | dir axial mean / med (°) | flip % | axial < 3° % | "
         "α MAE (°) | ρ_s(log-var, axial err) |\n|---|---|---|---|---|---|---|---|---|---|")
    lines = [h]
    order = [("all", "tta"), ("all", "notta"), ("alpha_lt60", "tta"), ("alpha_lt60", "notta"), ("alpha_ge60", "tta"),
             ("alpha_ge60", "notta"), ("isolated", "tta"), ("overlap", "tta")]
    for bb, nm in BACKBONES.items():
        for s, tag in order:
            m = res[bb][tag][s]
            lines.append(f"| {nm} | {s} | {'TTA' if tag == 'tta' else 'no-TTA'} | {m['n']} | "
                         f"{m['dir_full_mean']:.2f} / {m['dir_full_median']:.2f} | "
                         f"{m['dir_axial_mean']:.2f} / {m['dir_axial_median']:.2f} | {100 * m['flip_rate']:.1f} | "
                         f"{100 * m['frac_axial_lt3']:.1f} | {m['alpha_mae']:.2f} | {m['logvar_vs_axialerr_spearman']:.2f} |")
    for s in ["all", "alpha_lt60", "alpha_ge60"]:
        m = res["oracle_sim"][s]
        lines.append(f"| oracle noise (0B noisy val draw) | {s} | — | {m['n']} | "
                     f"{m['dir_full_mean']:.2f} / {m['dir_full_median']:.2f} | "
                     f"{m['dir_axial_mean']:.2f} / {m['dir_axial_median']:.2f} | {100 * m['flip_rate']:.1f} | "
                     f"{100 * m['frac_axial_lt3']:.1f} | {m['alpha_mae']:.2f} | — |")
    return "\n".join(lines)


def drop_table_shape(res):
    h = ("| backbone | subset | pred | W rel % med / mean | L rel % med / mean | tail rel % med / mean | "
         "spine MAE (r) | satellite MAE (r) |\n|---|---|---|---|---|---|---|---|")
    lines = [h]
    order = [("all", "tta"), ("all", "notta"), ("alpha_lt60", "tta"), ("alpha_ge60", "tta"), ("isolated", "tta"),
             ("overlap", "tta")]
    for bb, nm in BACKBONES.items():
        for s, tag in order:
            m = res[bb][tag][s]
            lines.append(f"| {nm} | {s} | {'TTA' if tag == 'tta' else 'no-TTA'} | "
                         f"{m['width_relerr_median_pct']:.2f} / {m['width_relerr_mean_pct']:.2f} | "
                         f"{m['length_relerr_median_pct']:.2f} / {m['length_relerr_mean_pct']:.2f} | "
                         f"{m['tail_relerr_median_pct']:.2f} / {m['tail_relerr_mean_pct']:.2f} | "
                         f"{m['spine_mae']:.2f} ({m['spine_pearson']:.2f}) | {m['sat_mae']:.2f} ({m['sat_pearson']:.2f}) |")
    for s in ["all", "alpha_ge60"]:
        m = res["oracle_sim"][s]
        lines.append(f"| oracle noise (0B noisy val draw) | {s} | — | "
                     f"{m['width_relerr_median_pct']:.2f} / {m['width_relerr_mean_pct']:.2f} | "
                     f"{m['length_relerr_median_pct']:.2f} / {m['length_relerr_mean_pct']:.2f} | "
                     f"{m['tail_relerr_median_pct']:.2f} / {m['tail_relerr_mean_pct']:.2f} | "
                     f"{m['spine_mae']:.2f} (exact) | {m['sat_mae']:.2f} (exact) |")
    return "\n".join(lines)


def main():
    QC.mkdir(parents=True, exist_ok=True)
    setup_mpl()
    drops, res, sim = load_drops()
    E3, S3, J3 = load_3d()
    s2sel, E2, S2 = load_step2()
    crop = json.loads((R3 / "crop_extent_report.json").read_text())

    # ---------------- crop facts
    n_drops = crop["n"]
    c448 = crop["per_crop"]["448"]
    n_ovl = int(drops[("convnext_small", "tta")].overlap.astype(bool).sum())
    n_clip = int(drops[("convnext_small", "tta")].crop_clipped_satellite.astype(bool).sum())
    if n_clip != c448["sat_or_main_clipped"]:
        mismatches.append(f"crop_clipped_satellite count {n_clip} vs crop report {c448['sat_or_main_clipped']}")

    # ---------------- backbone comparison (fold 0 and 5-fold)
    bbrows = []
    for bb, nm in BACKBONES.items():
        st = res[bb]["stored"]
        lat = st["fold_info"]["0"]["latency"]
        d = drops[(bb, "tta")]
        m0 = subset_metrics(d[d.fold == 0])
        m5 = res[bb]["tta"]["all"]
        pf = np.array(list(res[bb]["tta"]["per_fold_axial_mean"].values()))
        vdir = "cnx_fixed" if bb == "convnext_small" else "dino_fixed"
        st3 = S3[(vdir, "ST_ens")]
        ir = S3[(vdir, "IRLS_full")]
        bbrows.append((nm, m0, m5, pf, st3, ir, lat, st["total_train_min"]))

    # ---------------- paired XY comparison (hybrid question)
    hyb = {}
    for d in ["cnx_fixed", "dino_fixed", "cnx_jitter", "dino_jitter", "cnx_jitter_emb"]:
        a = E3[(d, "IRLS_full")].E_XY.values
        b = E3[(d, "ST_ens")].E_XY.values
        w = stats.wilcoxon(a, b)
        hyb[d] = {"irls_better": int((a < b).sum()), "n": len(a), "p": float(w.pvalue),
                  "med_diff": float(np.median(b - a))}

    # ---------------- plots
    plot_dir_by_alpha(drops)
    plot_overlap(drops)
    calib = plot_calibration(drops)
    plot_z_scatter(E3, S3, s2sel)
    bar_rows = [
        ("Naive E2E (Step 2, final)", S2["naive"], C_GREY, "Step 1/2 reference"),
        ("0A geometry, noisy oracle", S2["0A_noisy"], C_GREY, "Step 1/2 reference"),
        ("0B-3 FullPhysics, noisy oracle", S2["0B3_noisy"], C_GREY, "Step 1/2 reference"),
        ("0B-3 FullPhysics, clean oracle", S2["0B3_clean"], C_GREY, "Step 1/2 reference"),
        ("ConvNeXt-S: IRLS_full only (r·tanα Z)", S3[("cnx_fixed", "IRLS_full")], C_BLUE, "Step 3A ConvNeXt-S"),
        ("ConvNeXt-S: ST_ens fixed", S3[("cnx_fixed", "ST_ens")], C_BLUE, "Step 3A ConvNeXt-S"),
        ("ConvNeXt-S: hybrid (IRLS XY + ST Z)", S3[("cnx_fixed", "hybrid")], C_BLUE, "Step 3A ConvNeXt-S"),
        ("ConvNeXt-S: ST_ens jitter", S3[("cnx_jitter", "ST_ens")], C_BLUE, "Step 3A ConvNeXt-S"),
        ("ConvNeXt-S: ST_ens jitter_emb", S3[("cnx_jitter_emb", "ST_ens")], C_BLUE, "Step 3A ConvNeXt-S"),
        ("DINOv3-S: ST_ens fixed", S3[("dino_fixed", "ST_ens")], C_ORANGE, "Step 3A DINOv3-S LoRA"),
        ("DINOv3-S: hybrid (IRLS XY + ST Z)", S3[("dino_fixed", "hybrid")], C_ORANGE, "Step 3A DINOv3-S LoRA"),
        ("DINOv3-S: ST_ens jitter", S3[("dino_jitter", "ST_ens")], C_ORANGE, "Step 3A DINOv3-S LoRA"),
    ]
    plot_bars(bar_rows)

    # ---------------- report
    rc, rd = res["convnext_small"], res["dinov3_s_lora"]
    cA, dA = rc["tta"]["all"], rd["tta"]["all"]
    o = res["oracle_sim"]
    sc, sd_ = S3[("cnx_fixed", "ST_ens")], S3[("dino_fixed", "ST_ens")]
    hc, hd = S3[("cnx_fixed", "hybrid")], S3[("dino_fixed", "hybrid")]
    L = []
    w = L.append
    w("# Benchmark: Step 3A — per-drop vision encoder + 3D source estimation")
    w("")
    w("Generated by `scripts/summarize_step3a.py` from the Task 1 per-drop OOF prediction CSVs "
      "(`results/step3a/{convnext_small,dinov3_s_lora}/oof_drop_preds*.csv`) and the Task 2 3D prediction CSVs "
      "(`results/step3a/<variant>/eval3d_predictions.csv`). All metrics are recomputed from the CSVs and cross-checked "
      "against the stored `metrics.json` / `eval3d_summary.json` (section 8). Distances in mm, angles in degrees.")
    w("")
    w("**What Step 3A measured.** A per-drop micro-physics encoder (ConvNeXt-S or DINOv3-S + LoRA) reads a native "
      "448 px crop around each stain and predicts direction (+ log-variance), impact angle α, width W, length L, tail "
      "length and spine / satellite counts. These per-drop predictions are fed to (a) a differentiable Cauchy-IRLS ray "
      "intersection for the source XY and (b) the 0B-style Set Transformer (ST_ens, 3 seeds averaged, final epoch) "
      "for XY and Z. Rows are directly comparable with the Step 1/2 benchmark (same 96 scenes, same 5 folds).")
    w("")
    w("**Caveats.**")
    w("- *GT drop centres.* Crops are centred on ground-truth stain centres and IRLS uses GT centres; there is no "
      "detector yet. Centre-localisation error is not in any Step 3A number.")
    w("- *Stacking.* Task 2 inputs are OOF predictions. For a training scene of fold k the features come from the "
      "encoder trained on the other folds, which include fold k's val scenes; val-scene features are clean OOF (from "
      "an encoder that never saw them). This is standard stacking; it can make train features slightly "
      "less noisy than test features would be under nested CV.")
    w("- *Synthetic data.* All 96 scenes are rendered (`expanded_public_trial_2500`); render degradations are "
      "baked in (Task 0), but real photographs have not been evaluated.")
    w(f"- Per-drop numbers use final-epoch weights and 4-rotation TTA unless marked no-TTA; {n_drops} drops "
      f"(non-truncated, visible), {n_ovl} of them overlap another stain.")
    w("")
    w("## 1. Task 0 audit (summary)")
    w("")
    w("- D0 is constant (3.0 mm for all 3265 drops), so spread = W/3 up to a ±5 % render jitter (median |rel err| 2.5 %); no spread head is trained. W/L = sin α exactly.")
    w("- The 0B-3 noisy condition perturbs direction, W, L, α, spread and tail only; spine/satellite counts are passed exactly to the oracle (vision counts are therefore compared to an exact-count oracle).")
    w("- Scenes carry baked-in degradations: blur σ 0–1.2 px, JPEG q 75–95, sensor noise std 1–4, lighting 0.03, paper texture 1.5 (JPEG blocking visible in the PNGs).")
    w(f"- Crop: native 448 px; {100 * c448['frac_full']:.2f} % of drops have main stain + satellites fully inside, "
      f"{c448['sat_or_main_clipped']} drops have clipped satellites (main stain never clipped), "
      f"{c448['clipped_under_some_rotation']} are clipped under some rotation of the crop window (rotation augmentation).")
    w("- Source: `results/step3a/task0_audit.md`, `results/step3a/crop_extent_report.json`.")
    w("")
    w("## 2. Per-drop accuracy (Task 1, all OOF drops)")
    w("")
    w("Direction errors: *full* = circular error in (−180°, 180°]; *axial* = min(full, 180° − full) (line orientation, "
      "what IRLS uses); flip = full error > 90°. α MAE in degrees. ρ_s = Spearman correlation of predicted "
      "log-variance with axial error. *Oracle noise* rows are computed on the actual 0B noisy validation draw "
      "(`results/step3a/sim_oracle/oof_drop_preds_sim.csv`: direction + N(0, 3°), W/L/tail × (1 + N(0, 5 %)), "
      f"α = asin(W/L), exact counts). Analytic oracle reference: 3° direction noise → mean |err| "
      f"{ORACLE['dir_mean_abs']:.2f}°, median {ORACLE['dir_median_abs']:.2f}°; 5 % → median {ORACLE['rel_median_abs_pct']:.2f} %, "
      f"mean {ORACLE['rel_mean_abs_pct']:.2f} %.")
    w("")
    w("### 2a. Direction, impact angle, uncertainty")
    w("")
    w(drop_table_dir(res))
    w("")
    w("### 2b. Size, tail, counts")
    w("")
    w(drop_table_shape(res))
    w("")
    w("Uncertainty calibration (ConvNeXt-S, TTA; deciles of predicted log-variance s):")
    w("")
    w("| decile | median s | n | axial err median (°) | mean (°) | RMS (°) | loss-optimal RMS √(e^s/10) (°) |")
    w("|---|---|---|---|---|---|---|")
    for i, (cx, med, rms, mean, n) in enumerate(calib):
        w(f"| {i + 1} | {cx:.2f} | {n} | {med:.2f} | {mean:.2f} | {rms:.2f} | {math.degrees(math.sqrt(math.exp(cx) / 10)):.2f} |")
    w("")
    w("(The direction loss is e^(−s)·[(1 − cos δ) + ½(1 − cos² δ)] + 0.1 s, whose per-sample optimum is "
      "e^s ≈ 10·δ² for small δ; the last column is that implied RMS.)")
    w("")
    w("## 3. Backbone comparison")
    w("")
    w("| backbone | fold-0 axial mean / med (°) | fold-0 α MAE | fold-0 W / L / tail rel % (med) | 5-fold axial mean ± fold std (°) | "
      "5-fold α MAE | 5-fold tail rel % mean | ST_ens fixed E_3D f0 / 5-fold (mm) | IRLS_full E_XY 5-fold (mm) | "
      "latency ms/crop bs1 / bs64 | train (5 folds) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for nm, m0, m5, pf, st3, ir, lat, tmin in bbrows:
        w(f"| {nm} | {m0['dir_axial_mean']:.2f} / {m0['dir_axial_median']:.2f} | {m0['alpha_mae']:.2f} | "
          f"{m0['width_relerr_median_pct']:.2f} / {m0['length_relerr_median_pct']:.2f} / {m0['tail_relerr_median_pct']:.2f} | "
          f"{pf.mean():.2f} ± {pf.std(ddof=1):.2f} | {m5['alpha_mae']:.2f} | {m5['tail_relerr_mean_pct']:.2f} | "
          f"{st3['E_3D']['per_fold'][0]:.2f} / {st3['E_3D']['mean']:.2f} | {ir['E_XY']['mean']:.2f} | "
          f"{lat['ms_per_crop_bs1']:.1f} / {lat['ms_per_crop_bs64']:.2f} | {tmin:.0f} min |")
    w("")
    win_dir = cA["dir_axial_mean"] < dA["dir_axial_mean"]
    w(f"**Winner: {'ConvNeXt-S' if win_dir else 'DINOv3-S LoRA'}.** ConvNeXt-S is better on every per-drop metric "
      f"(5-fold axial mean {cA['dir_axial_mean']:.2f}° vs {dA['dir_axial_mean']:.2f}°, α MAE {cA['alpha_mae']:.2f}° vs "
      f"{dA['alpha_mae']:.2f}°, tail mean rel {cA['tail_relerr_mean_pct']:.2f} % vs {dA['tail_relerr_mean_pct']:.2f} %) "
      f"and in 3D (ST_ens E_3D {sc['E_3D']['mean']:.2f} vs {sd_['E_3D']['mean']:.2f} mm). DINOv3-S has higher "
      "throughput at batch 64 (1.68 vs 2.27 ms/crop) but is slower at batch 1 (6.1 vs 4.0 ms/crop); both are small "
      "next to the per-scene budget (a 75-drop scene is < 0.2 s at bs 64). Latencies are fold-0 GPU measurements.")
    w("")
    w("## 4. 3D source error (96 scenes, 5-fold CV)")
    w("")
    w("Cell: **pooled mean ± std of the 5 per-fold means (ddof = 1) (pooled median)**, mm; same convention as "
      "`results/benchmark_step1_step2.md`. Z bias = signed ẑ − Z0, pooled mean / median. Step 1/2 rows are "
      "recomputed from `results/oracle/predictions.csv` and `results/naive_e2e/cnxs_rgb_aug/predictions.csv` (final).")
    w("")
    w("IRLS rows: XY from DifferentiableIRLS2D (Cauchy, T = 3, angular residual δ = 5°) with w0 = full: "
      "exp(−log-var)·cos α̂; cos: cos α̂; uniform: 1. IRLS Z is the biased geometric r·tan α̂ median "
      "(reference only; same drag bias as 0A). Hybrid = XY of IRLS_full + Z of ST_ens (same run). "
      "ST variants: fixed = OOF features as-is; jitter = extra train-time noise (direction 2°, rel 2 %); "
      "jitter_emb = jitter + Linear(128→16) projection of the encoder embedding (flip aug off).")
    w("")
    w("| Method | Input | E_XY | E_Z | E_3D | Z bias mean / median |")
    w("|---|---|---|---|---|---|")
    w(row3d("Step 2: 1 Naive E2E vision (final epoch)", "image", S2["naive"]))
    w(row3d("Step 1: 0A Pure Geometry", "noisy oracle", S2["0A_noisy"]))
    w(row3d("Step 1: 0B-3 Oracle-FullPhysics", "noisy oracle", S2["0B3_noisy"]))
    w(row3d("Step 1: 0B-3 Oracle-FullPhysics", "clean oracle", S2["0B3_clean"]))
    for d, bbn in [("cnx_fixed", "ConvNeXt-S"), ("dino_fixed", "DINOv3-S")]:
        for meth in ["IRLS_full", "IRLS_cos", "IRLS_uniform"]:
            w(row3d(f"3A {bbn}: {meth} only", "image + GT centres", S3[(d, meth)]))
    for d in VARIANTS:
        bb, lab = VARIANTS[d]
        bbn = "ConvNeXt-S" if bb == "convnext_small" else "DINOv3-S"
        w(row3d(f"3A {bbn}: ST_ens {lab}", "image + GT centres", S3[(d, "ST_ens")]))
        if lab == "fixed":
            w(row3d(f"3A {bbn}: **hybrid** IRLS_full XY + ST_ens fixed Z", "image + GT centres", S3[(d, "hybrid")]))
    w("")
    w("Pipeline sanity (same IRLS + ST code fed with the 0B oracle noise model instead of vision; the val inputs are "
      "bit-identical to the 0B-3 noisy row):")
    w("")
    w("| Method | ST train noise | E_XY | E_Z | E_3D | Z bias mean / median |")
    w("|---|---|---|---|---|---|")
    for d, lab in SIMS.items():
        w(row3d(f"sim oracle: ST_ens ({d})", lab, S3[(d, "ST_ens")]))
    w(row3d("sim oracle: IRLS_full only", "—", S3[("sim_oracle", "IRLS_full")]))
    w("")
    w("Per-fold E_3D (ST_ens fixed / hybrid):")
    w("")
    w("| run | f0 | f1 | f2 | f3 | f4 |")
    w("|---|---|---|---|---|---|")
    for d in ["cnx_fixed", "dino_fixed"]:
        for meth in ["ST_ens", "hybrid"]:
            pf = S3[(d, meth)]["E_3D"]["per_fold"]
            w(f"| {d} {meth} | " + " | ".join(f"{pf[f]:.2f}" for f in range(5)) + " |")
    w("")
    w("**Hybrid (IRLS XY + ST Z).** Paired per-scene comparison of E_XY, IRLS_full vs ST_ens (Wilcoxon signed-rank):")
    w("")
    w("| run | IRLS_full E_XY | ST_ens E_XY | scenes where IRLS XY better | median(ST − IRLS) mm | Wilcoxon p | hybrid E_3D vs ST_ens E_3D |")
    w("|---|---|---|---|---|---|---|")
    for d, h in hyb.items():
        w(f"| {d} | {S3[(d, 'IRLS_full')]['E_XY']['mean']:.2f} | {S3[(d, 'ST_ens')]['E_XY']['mean']:.2f} | "
          f"{h['irls_better']}/{h['n']} | {h['med_diff']:+.3f} | {h['p']:.3g} | "
          f"{S3[(d, 'hybrid')]['E_3D']['mean']:.2f} vs {S3[(d, 'ST_ens')]['E_3D']['mean']:.2f} |")
    w("")
    w("## 5. Overlap vs isolated")
    w("")
    w("Per-drop axial direction error (TTA):")
    w("")
    w("| backbone | subset | n | axial mean / median (°) | axial < 3° % | α MAE (°) | tail rel % med / mean |")
    w("|---|---|---|---|---|---|---|")
    for bb, nm in BACKBONES.items():
        d = drops[(bb, "tta")]
        for ag, asel in [("all α", np.ones(len(d), bool)), ("α<60", d.gt_impact_angle_deg.values < 60),
                         ("α≥60", d.gt_impact_angle_deg.values >= 60)]:
            for ov in ["isolated", "overlap"]:
                sel = asel & (d.overlap.astype(bool).values if ov == "overlap" else ~d.overlap.astype(bool).values)
                m = subset_metrics(d[sel])
                w(f"| {nm} | {ag}, {ov} | {m['n']} | {m['dir_axial_mean']:.2f} / {m['dir_axial_median']:.2f} | "
                  f"{100 * m['frac_axial_lt3']:.1f} | {m['alpha_mae']:.2f} | "
                  f"{m['tail_relerr_median_pct']:.2f} / {m['tail_relerr_mean_pct']:.2f} |")
    w("")
    w("Per-drop IRLS_full residuals (from eval3d_summary.json, full scenes):")
    w("")
    w("| run | drops | n | resid mm mean / median | angular resid ° median | flipped | ray sign < 0 |")
    w("|---|---|---|---|---|---|---|")
    for d in ["cnx_fixed", "dino_fixed"]:
        for k, v in J3[d]["breakdowns"]["per_drop"].items():
            w(f"| {d} | {k} | {v['n']} | {v['irls_resid_mm_mean']:.2f} / {v['irls_resid_mm_median']:.2f} | "
              f"{v['irls_ang_resid_deg_median']:.2f} | {v['flipped_frac']:.3f} | {v['ray_sign_neg_frac']:.3f} |")
    w("")
    w("Per-scene 3D error by overlap-fraction tercile (overlap frac = fraction of a scene's drops that overlap another "
      "stain; terciles by rank as in eval_step3a_3d.py; mean over scenes, mm). **Corrected**: errors are joined to "
      "scenes by `scene_index` from `eval3d_predictions.csv`; the tercile tables stored in `eval3d_summary.json` / "
      "`eval3d_summary.md` are mis-paired (section 8) and are shown only in the last column for reference.")
    w("")
    w("| run | tercile (overlap frac) | n | IRLS_full E_XY | ST_ens E_XY | ST_ens E_3D | hybrid E_3D | stored (mis-paired) ST_ens E_3D |")
    w("|---|---|---|---|---|---|---|---|")
    for d in VARIANTS:
        for t, v in S3[(d, "_terciles")].items():
            stv = J3[d]["breakdowns"]["overlap_terciles"][t]
            w(f"| {d} | {t} ({v['range'][0]:.2f}–{v['range'][1]:.2f}) | {v['n_scenes']} | {v['IRLS_full_E_XY']:.2f} | "
              f"{v['ST_ens_E_XY']:.2f} | {v['ST_ens_E_3D']:.2f} | {v['hybrid_E_3D']:.2f} | {stv['ST_ens_E_3D']:.2f} |")
    w("")
    w("Spearman ρ (p) of per-scene error vs overlap fraction (corrected, 96 scenes):")
    w("")
    w("| run | IRLS_full E_XY | ST_ens E_XY | ST_ens E_3D |")
    w("|---|---|---|---|")
    for d in VARIANTS:
        r = S3[(d, "_rho")]
        w(f"| {d} | " + " | ".join(f"{r[c][0]:+.2f} ({r[c][1]:.2g})" for c in ["IRLS_full_E_XY", "ST_ens_E_XY", "ST_ens_E_3D"]) + " |")
    w("")
    scd = S3[("cnx_fixed", "_scenes")]
    r_on = stats.spearmanr(scd.overlap_frac, scd.n_drops)
    r_nd = stats.spearmanr(scd.n_drops, scd.ST_ens_E_3D)
    # partial Spearman of ST E_3D on overlap frac given n_drops (rank-residual correlation)
    rk = scd[["overlap_frac", "n_drops", "ST_ens_E_3D"]].rank()
    def resid(y, x):
        b = np.polyfit(x, y, 1)
        return y - np.polyval(b, x)
    pr = stats.pearsonr(resid(rk.overlap_frac.values, rk.n_drops.values), resid(rk.ST_ens_E_3D.values, rk.n_drops.values))
    confound = (float(r_on.statistic), float(r_nd.statistic), float(pr.statistic), float(pr.pvalue))
    w(f"Confound: overlap fraction rises with drop count (ρ_s(overlap frac, n_drops) = {confound[0]:+.2f}), and scenes with "
      f"more drops are easier (cnx_fixed ρ_s(ST_ens E_3D, n_drops) = {confound[1]:+.2f}). Partial Spearman of cnx_fixed "
      f"ST_ens E_3D on overlap fraction given n_drops: {confound[2]:+.2f} (p {confound[3]:.2g}). The scene-level "
      "trend therefore does not show that overlap helps; it shows that the per-drop overlap penalty is absorbed by "
      "the robust aggregation at the scene level.")
    w("")

    # ---------------- findings
    cg, cl = rc["tta"]["alpha_ge60"], rc["tta"]["alpha_lt60"]
    ci, co = rc["tta"]["isolated"], rc["tta"]["overlap"]
    jit = S3[("cnx_jitter", "ST_ens")]["E_3D"]["mean"]
    jemb = S3[("cnx_jitter_emb", "ST_ens")]["E_3D"]["mean"]
    djit = S3[("dino_jitter", "ST_ens")]["E_3D"]["mean"]
    irf, irc, iru = (S3[("cnx_fixed", m)]["E_XY"]["mean"] for m in ["IRLS_full", "IRLS_cos", "IRLS_uniform"])
    dirf, dirc, diru = (S3[("dino_fixed", m)]["E_XY"]["mean"] for m in ["IRLS_full", "IRLS_cos", "IRLS_uniform"])
    sim_fix, sim_rd = S3[("sim_oracle", "ST_ens")]["E_3D"]["mean"], S3[("sim_oracle_redraw", "ST_ens")]["E_3D"]["mean"]
    w("## 6. Findings")
    w("")
    w(f"1. **ConvNeXt-S is the better encoder.** It beats DINOv3-S LoRA on direction (axial mean {cA['dir_axial_mean']:.2f}° "
      f"vs {dA['dir_axial_mean']:.2f}°), α, W/L, tail and counts, and gives a lower 3D error (ST_ens fixed E_3D "
      f"{sc['E_3D']['mean']:.2f} vs {sd_['E_3D']['mean']:.2f} mm). TTA helps both modestly (ConvNeXt-S axial mean "
      f"{rc['notta']['all']['dir_axial_mean']:.2f}° → {cA['dir_axial_mean']:.2f}°).")
    w(f"2. **Per-drop vision is more accurate than the 3°/5 % oracle noise model on these synthetic scenes.** ConvNeXt-S: "
      f"axial median {cA['dir_axial_median']:.2f}° (oracle {o['all']['dir_axial_median']:.2f}°), mean "
      f"{cA['dir_axial_mean']:.2f}° (oracle {o['all']['dir_axial_mean']:.2f}°), {100 * cA['frac_axial_lt3']:.1f} % of drops "
      f"under 3° (oracle {100 * o['all']['frac_axial_lt3']:.1f} %); W/L median rel error {cA['width_relerr_median_pct']:.2f} / "
      f"{cA['length_relerr_median_pct']:.2f} % (oracle ≈ {o['all']['width_relerr_median_pct']:.1f} %), α MAE "
      f"{cA['alpha_mae']:.2f}° (oracle {o['all']['alpha_mae']:.2f}°). The direction-error distribution is heavy-tailed "
      f"(mean ≫ median), unlike the Gaussian oracle; counts are not exact (spine MAE {cA['spine_mae']:.2f}, satellite "
      f"MAE {cA['sat_mae']:.2f}) whereas the oracle passes exact counts.")
    w(f"3. **Consequently Step 3A beats the noisy oracle in 3D.** ConvNeXt-S ST_ens fixed E_3D {sc['E_3D']['mean']:.2f} mm "
      f"(median {sc['E_3D']['median']:.2f}) vs 0B-3 noisy {S2['0B3_noisy']['E_3D']['mean']:.2f} and Naive E2E "
      f"{S2['naive']['E_3D']['mean']:.2f}; it is {sc['E_3D']['mean'] - S2['0B3_clean']['E_3D']['mean']:.2f} mm above "
      f"0B-3 clean ({S2['0B3_clean']['E_3D']['mean']:.2f}). E_Z ({sc['E_Z']['mean']:.2f}) dominates E_XY "
      f"({sc['E_XY']['mean']:.2f}). The same pipeline fed with the oracle noise model gives {sim_rd:.2f} mm "
      f"(redrawn train noise, the 0B protocol; 0B-3 noisy: {S2['0B3_noisy']['E_3D']['mean']:.2f}) / {sim_fix:.2f} mm (fixed train noise), so the "
      "gain comes from the better per-drop inputs, not from a different 3D model. This holds with GT centres only.")
    w(f"4. **Train-time jitter hurts when the real errors are smaller than the jitter.** Adding 2°/2 % jitter raises "
      f"ConvNeXt-S ST_ens E_3D from {sc['E_3D']['mean']:.2f} to {jit:.2f} mm and DINOv3-S from {sd_['E_3D']['mean']:.2f} "
      f"to {djit:.2f} mm. ConvNeXt-S's measured axial median is {cA['dir_axial_median']:.2f}° and W/L ≈ "
      f"{cA['width_relerr_median_pct']:.1f} %, so 2°/2 % jitter makes training inputs noisier than the test inputs. "
      f"(In the oracle-noise simulation, where test noise really is 3°/5 %, jitter or redraw helps: {sim_fix:.2f} → "
      f"{S3[('sim_oracle_jitter', 'ST_ens')]['E_3D']['mean']:.2f} / {sim_rd:.2f} mm.)")
    w(f"5. **The embedding projection overfits.** jitter_emb E_3D {jemb:.2f} mm vs {jit:.2f} (jitter alone) and "
      f"{sc['E_3D']['mean']:.2f} (fixed); E_XY grows to {S3[('cnx_jitter_emb', 'ST_ens')]['E_XY']['mean']:.2f} mm. "
      "With ~77 training scenes per fold, the ~3.1k extra parameters on a 128-d embedding (113.6k vs 110.5k ST params, flip augmentation off) do not generalise; "
      "part of the gap may come from losing the flip augmentation, which this ablation does not separate.")
    w(f"6. **The uncertainty head improves IRLS weighting.** IRLS E_XY full / cos / uniform weights: ConvNeXt-S "
      f"{irf:.2f} / {irc:.2f} / {iru:.2f} mm, DINOv3-S {dirf:.2f} / {dirc:.2f} / {diru:.2f} mm. The log-variance ranks "
      f"errors (ρ_s = {cA['logvar_vs_axialerr_spearman']:.2f} overall, {cg['logvar_vs_axialerr_spearman']:.2f} on α ≥ 60°) "
      f"but is weak inside α < 60° (ρ_s = {cl['logvar_vs_axialerr_spearman']:.2f}). The calibration table shows the "
      "head is monotone (median error rises from 0.18° to 2.2° across log-variance deciles) but not calibrated in "
      "absolute terms: the loss-implied RMS is ~3× too high in deciles 1–8 and ~3× too low in the top decile, "
      "where flips and heavy tails live. For IRLS only the relative weights matter.")
    w(f"7. **Hybrid.** IRLS_full XY ({irf:.2f} mm) and ST_ens XY ({sc['E_XY']['mean']:.2f}) are close for ConvNeXt-S "
      f"(IRLS better in {hyb['cnx_fixed']['irls_better']}/96 scenes, Wilcoxon p = {hyb['cnx_fixed']['p']:.2g}); the hybrid "
      f"row changes E_3D from {sc['E_3D']['mean']:.2f} to {hc['E_3D']['mean']:.2f} mm (DINOv3-S: {sd_['E_3D']['mean']:.2f} → "
      f"{hd['E_3D']['mean']:.2f}); neither XY difference is significant. E_3D is set by Z, so the XY choice matters "
      f"little for the fixed runs. For the jitter runs ST XY degrades and the hybrid helps (cnx_jitter "
      f"{S3[('cnx_jitter', 'ST_ens')]['E_3D']['mean']:.2f} → {S3[('cnx_jitter', 'hybrid')]['E_3D']['mean']:.2f}, jitter_emb "
      f"{jemb:.2f} → {S3[('cnx_jitter_emb', 'hybrid')]['E_3D']['mean']:.2f} mm), i.e. IRLS XY is the safer default.")
    w(f"8. **Remaining weak spots.** Near-circular stains (α ≥ 60°): ConvNeXt-S axial mean {cg['dir_axial_mean']:.2f}° vs "
      f"{cl['dir_axial_mean']:.2f}° for α < 60°, {100 * cg['frac_axial_lt3']:.1f} % under 3°, flip rate "
      f"{100 * cg['flip_rate']:.1f} %; tail error on α ≥ 60° median / mean {cg['tail_relerr_median_pct']:.1f} / "
      f"{cg['tail_relerr_mean_pct']:.1f} % (vs {cl['tail_relerr_median_pct']:.1f} / {cl['tail_relerr_mean_pct']:.1f} %). "
      f"Overlapping drops: axial mean {co['dir_axial_mean']:.2f}° vs {ci['dir_axial_mean']:.2f}° isolated. At the scene "
      f"level, error falls with overlap fraction (cnx_fixed ST_ens E_3D by tercile low/mid/high "
      f"{S3[('cnx_fixed', '_terciles')]['low']['ST_ens_E_3D']:.2f} / {S3[('cnx_fixed', '_terciles')]['mid']['ST_ens_E_3D']:.2f} / "
      f"{S3[('cnx_fixed', '_terciles')]['high']['ST_ens_E_3D']:.2f} mm) because overlap fraction tracks drop count "
      f"(partial ρ_s given n_drops {confound[2]:+.2f}, p {confound[3]:.2g}); the stored tercile tables "
      "(no clear trend) are mis-paired (section 8).")
    w("")
    w("## 7. Implications for Step 3B")
    w("")
    w("- With GT centres, per-drop vision noise is no longer the limiting factor (it is below the oracle noise model). "
      "The detector's centre and instance-separation error is now the dominant unknown; Step 3B should measure it "
      "(centre error in mm, missed / merged drops, especially for overlapping stains) before tuning the 3D head further.")
    w("- Keep IRLS with uncertainty weights (w0 = exp(−s)·cos α̂) as the XY backbone and as the input stage of the ST; "
      "re-check the weighting once centres come from the detector (the log-variance does not know about centre error).")
    w("- Train the ST on fixed OOF-like features without jitter, or with jitter matched to the *measured* error "
      "of the full detector + encoder chain; do not use the 3°/5 % or 2°/2 % defaults.")
    w("- Drop the embedding input, or add it only with strong regularisation / more scenes; 77 training scenes per fold "
      "is too few.")
    w("- Improve or down-weight near-circular (α ≥ 60°) drops and their tails; Z (not XY) dominates E_3D, so effort "
      "on the Z path (α, tail, size) is where 3D gains remain.")
    w("")
    w("## 8. Cross-checks")
    w("")
    if breakdown_bug:
        runs = ", ".join(f"`{d}` ({a:.0f} mm)" for d, a, _ in breakdown_bug)
        w(f"**Mismatch (upstream bug, {len(breakdown_bug)} runs): per-scene breakdowns of `eval_step3a_3d.py`.** "
          "In `eval3d_scene_breakdown.csv` the per-scene error columns (IRLS_full / ST_ens E_XY, E_3D) do not match "
          "`eval3d_predictions.csv` by `scene_index` (max deviation per run: " + runs + "), but they match it "
          f"*positionally* to ≤ {max(b for _, _, b in breakdown_bug):.1e} mm: the errors, in the fold-sorted order of "
          "the predictions, were assigned to the scene_index-sorted rows (`scd[f\"{meth}_E_XY\"], ... = errs(g)` assigns "
          "numpy arrays positionally). `n_drops` and `overlap_frac` in that CSV are correct. Consequently the "
          "overlap / n_drops tercile tables and the Spearman ρ lines in every `eval3d_summary.{json,md}` and the "
          "breakdown panels of `qc/step3a/eval3d_<run>.png` pair errors with the wrong scenes. Pooled metrics, "
          "per-fold metrics, Z bias and the per-drop residual table are unaffected. Section 5 uses corrected values; "
          "existing files were not modified.")
        w("")
    if mismatches:
        w(f"**Other mismatches ({len(mismatches)}):**")
        w("")
        for mm in mismatches:
            w(f"- {mm}")
    else:
        w("All other checks (recomputed vs stored, tolerance 1e-6 relative/absolute): **no mismatches**.")
    w("")
    w("- Per-drop: every key of `metrics.json` (tta/notta × all/α<60/α≥60/isolated/overlap, plus per-fold axial means) "
      "for both backbones; both backbones and both TTA modes cover the same 2620 drops with identical GT; "
      f"`crop_clipped_satellite` count ({n_clip}) matches the crop report.")
    w("- 3D: mean / std of fold means / median / per-fold means and Z bias for every method in every "
      "`eval3d_predictions.csv` (5 vision variants + 3 simulation runs) vs `eval3d_summary.json`; "
      "per-scene `eval3d_scene_breakdown.csv` vs predictions (see above); tercile membership vs summary (identical).")
    w("- Step 1/2 rows recomputed from the prediction CSVs agree with `results/benchmark_step1_step2.md` to 2 dp.")
    w("")
    w("## Figures")
    w("")
    for fn, txt in [("direction_error_by_alpha.png", "axial direction error vs GT impact angle, both backbones"),
                    ("overlap_vs_isolated.png", "axial error, overlap vs isolated × α<60 / α≥60, both backbones"),
                    ("uncertainty_calibration.png", "ConvNeXt-S predicted log-variance vs realised axial error"),
                    ("z_scatter_step3a.png", "GT vs predicted Z0: ConvNeXt-S ST_ens fixed, Naive E2E, 0B-3 noisy"),
                    ("error_3d_comparison.png", "E_3D mean ± fold std for the main rows")]:
        w(f"- `qc/step3a/{fn}`: {txt}")
    w("")
    OUT_MD.write_text("\n".join(L) + "\n")
    print(f"wrote {OUT_MD}")
    print(f"{len(mismatches)} mismatches; breakdown bug in {len(breakdown_bug)} runs")
    for mm in mismatches[:40]:
        print("  ", mm)


if __name__ == "__main__":
    main()
