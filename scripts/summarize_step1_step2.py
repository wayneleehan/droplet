#!/usr/bin/env python
"""Task 5 -- consolidate Step 1 / Step 2 benchmark results (read-only on all inputs).

Recomputes every metric from the prediction CSVs of Task 3 (oracle baselines) and
Task 4 (naive end-to-end vision model), cross-checks against their summary.json
files, and writes

  results/benchmark_step1_step2.md
  qc/step1_step2/coord_convention_sanity.png
  qc/step1_step2/drag_bias_scatter.png
  qc/step1_step2/ray_convergence.png

Nothing is retrained. Noisy-condition rays for the ray-convergence plot are
regenerated with the functions of scripts/run_oracle_baselines.py (imported, not
re-implemented) and verified against the stored 0A noisy predictions.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True  # do not touch scripts/__pycache__
sys.path.insert(0, str(ROOT / "scripts"))
import run_oracle_baselines as orb  # noqa: E402  (main() is guarded; import has no side effects)

DS = ROOT / "data/drive_raw/expanded_public_trial_2500_20261111-105236"
SCENES_CSV = ROOT / "data/meta/scenes_canonical.csv"
SPLITS_JSON = ROOT / "data/meta/splits_5fold.json"
ORACLE = ROOT / "results/oracle"
NAIVE = ROOT / "results/naive_e2e"
OUT_MD = ROOT / "results/benchmark_step1_step2.md"
QC = ROOT / "qc/step1_step2"
PAGE_W, PAGE_H = 210.0, 297.0
TOL = 1e-6  # absolute tolerance (mm) for cross-checks against summary.json

# validated default categorical palette (slots 1-4: blue, orange, aqua, yellow) + distinct markers
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
C_INK, C_MUTED = "#222222", "#777777"

mismatches = []


# ----------------------------------------------------------------------------- loading
def load_scenes():
    sc = pd.read_csv(SCENES_CSV).set_index("scene_index")
    sp = json.load(open(SPLITS_JSON))
    folds = {int(k): (list(map(int, v["train"])), list(map(int, v["val"]))) for k, v in sp["folds"].items()}
    return sc, sp, folds


def std_frame(df, cols):
    """rename prediction columns to fold, scene_index, pred_x..gt_z"""
    out = df.rename(columns=dict(zip(cols, ["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"])))
    return out[["fold", "scene_index", "pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].copy()


def train_mean_predictor(sc, folds):
    rows = []
    for f, (tr, va) in folds.items():
        m = sc.loc[tr, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy().mean(0)
        for s in va:
            g = sc.loc[s, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy()
            rows.append(dict(fold=f, scene_index=s, pred_x=m[0], pred_y=m[1], pred_z=m[2],
                             gt_x=g[0], gt_y=g[1], gt_z=g[2]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- metrics
def errors(df):
    exy = np.hypot(df.pred_x - df.gt_x, df.pred_y - df.gt_y).to_numpy()
    dz = (df.pred_z - df.gt_z).to_numpy()
    return {"E_XY": exy, "E_Z": np.abs(dz), "E_3D": np.sqrt(exy ** 2 + dz ** 2), "dz": dz}


def metrics(df):
    e = errors(df)
    out = {}
    for k in ("E_XY", "E_Z", "E_3D"):
        fm = np.array([errors(g)[k].mean() for _, g in df.groupby("fold")])
        out[k] = {"pooled_mean": float(e[k].mean()), "pooled_std": float(e[k].std(ddof=1)),
                  "pooled_median": float(np.median(e[k])), "fold_means": fm,
                  "fold_mean_mean": float(fm.mean()),
                  "fold_mean_std": float(fm.std(ddof=1)) if len(fm) > 1 else float("nan")}
    out["bias_mean"] = float(e["dz"].mean())
    out["bias_median"] = float(np.median(e["dz"]))
    out["n"] = len(df)
    out["n_folds"] = df.fold.nunique()
    return out


def check(name, got, ref):
    if ref is None:
        return
    if not np.isfinite(ref) or abs(got - ref) > TOL * max(1.0, abs(ref)):
        mismatches.append(f"{name}: recomputed {got:.6g} vs summary {ref:.6g}")


def check_oracle(meth, cond, df, s):
    ref = s["methods"][meth][cond]
    m = metrics(df)
    for k in ("E_XY", "E_Z", "E_3D"):
        check(f"oracle {meth}/{cond} {k} mean", m[k]["pooled_mean"], ref[k]["mean"])
        check(f"oracle {meth}/{cond} {k} std", m[k]["pooled_std"], ref[k]["std"])
        check(f"oracle {meth}/{cond} {k} median", m[k]["pooled_median"], ref[k]["median"])
        for f, fm in zip(sorted(df.fold.unique()), m[k]["fold_means"]):
            check(f"oracle {meth}/{cond} fold{f} {k} mean", fm, ref["per_fold"][str(f)][k]["mean"])
    check(f"oracle {meth}/{cond} z_bias mean", m["bias_mean"], ref["z_bias"]["mean"])
    check(f"oracle {meth}/{cond} z_bias median", m["bias_median"], ref["z_bias"]["median"])


def check_naive(run, model, df, s):
    m = metrics(df)
    ref = s["pooled"][model]
    for k in ("E_XY", "E_Z", "E_3D"):
        check(f"naive {run}/{model} {k} mean", m[k]["pooled_mean"], ref[k]["mean"])
        check(f"naive {run}/{model} {k} median", m[k]["pooled_median"], ref[k]["median"])
        # std convention of Task 4 summary is not documented: accept ddof=0 or ddof=1
        e = errors(df)[k]
        if min(abs(e.std(ddof=0) - ref[k]["std"]), abs(e.std(ddof=1) - ref[k]["std"])) > TOL * max(1, ref[k]["std"]):
            mismatches.append(f"naive {run}/{model} {k} std: recomputed {e.std(ddof=1):.6g} (ddof=1) / "
                              f"{e.std(ddof=0):.6g} (ddof=0) vs summary {ref[k]['std']:.6g}")
        for f, g in df.groupby("fold"):
            check(f"naive {run}/{model} fold{f} {k} mean", errors(g)[k].mean(),
                  s["per_fold"][str(f)][model][k]["mean"])
    check(f"naive {run}/{model} Z_bias", m["bias_mean"], ref["Z_bias"])


def std_convention(run, s, df):
    e = errors(df[df.model == "final"].pipe(std_frame, NAIVE_COLS))["E_3D"]
    r = s["pooled"]["final"]["E_3D"]["std"]
    return "ddof=0" if abs(e.std(ddof=0) - r) < abs(e.std(ddof=1) - r) else "ddof=1"


NAIVE_COLS = ["pred_x_mm", "pred_y_mm", "pred_z_mm", "gt_x_mm", "gt_y_mm", "gt_z_mm"]
ORACLE_COLS = ["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]


# ----------------------------------------------------------------------------- formatting
def f2(v):
    if v != 0 and abs(v) < 0.005:
        return f"{v:.1e}"
    return f"{v:.2f}"


def cell(m, k):
    d = m[k]
    sd = f"{f2(d['fold_mean_std'])}" if np.isfinite(d["fold_mean_std"]) else "n/a"
    return f"{f2(d['pooled_mean'])} ± {sd} ({f2(d['pooled_median'])})"


# ----------------------------------------------------------------------------- plots
def page_outline(ax, **kw):
    ax.add_patch(Rectangle((0, 0), PAGE_W, PAGE_H, fill=False, ec=kw.get("ec", C_INK), lw=1.2, zorder=3))


def bounds(points, pad_frac=0.08, min_pad=10.0):
    P = np.asarray(points, float)
    lo, hi = P.min(0), P.max(0)
    pad = np.maximum((hi - lo) * pad_frac, min_pad)
    return lo - pad, hi + pad


def plot_coord_sanity(sc, cand, folds):
    fold_of = {s: f for f, (_, va) in folds.items() for s in va}
    X, Y = sc.source_x_mm, sc.source_y_mm
    on = sc[(X.between(0, PAGE_W)) & (Y.between(0, PAGE_H))]
    s_on = int(on.num_non_truncated.idxmax())
    # off-page: distance from the page rectangle
    dx = np.maximum(0, np.maximum(-X, X - PAGE_W))
    dy = np.maximum(0, np.maximum(-Y, Y - PAGE_H))
    dist = np.hypot(dx, dy)
    near = sc[(dist > 0) & (dist < 40)]
    near = near[near.index.map(fold_of) != fold_of[s_on]]
    s_near = int(near.num_non_truncated.idxmax())
    far = sc[(dist > 60) & (dist < 160)]
    far = far[~far.index.map(fold_of).isin([fold_of[s_on], fold_of[s_near]])]
    s_far = int(far.num_non_truncated.idxmax())
    sel = [(s_on, "on-page source"), (s_near, "off-page source (near)"), (s_far, "off-page source (far)")]

    fig, axes = plt.subplots(1, 3, figsize=(16, 7.2), dpi=150)
    for ax, (sid, kind) in zip(axes, sel):
        r = sc.loc[sid]
        img = Image.open(ROOT / r.scene_path).convert("RGB").reduce(5)  # 420 x 594
        ax.imshow(np.asarray(img)[::-1], extent=[0, PAGE_W, 0, PAGE_H], origin="lower", zorder=0)
        page_outline(ax)
        d = cand[cand.scene_index == sid]
        cx, cy = d.center_mm_x.to_numpy(), d.center_mm_y.to_numpy()
        th = np.radians(d.direction_deg.to_numpy())
        ux, uy = np.cos(th), np.sin(th)
        rr = np.hypot(cx - r.source_x_mm, cy - r.source_y_mm)
        for i in range(len(cx)):
            ax.plot([cx[i], cx[i] - 1.05 * rr[i] * ux[i]], [cy[i], cy[i] - 1.05 * rr[i] * uy[i]],
                    color=C_BLUE, lw=0.6, alpha=0.3, zorder=1)
        ax.quiver(cx, cy, 15 * ux, 15 * uy, angles="xy", scale_units="xy", scale=1, color=C_ORANGE,
                  width=0.004, zorder=4)
        ax.plot(cx, cy, "o", ms=3, color=C_INK, zorder=5)
        ax.plot(r.source_x_mm, r.source_y_mm, "*", ms=18, color=C_YELLOW, mec=C_INK, mew=1.0, zorder=6)
        lo, hi = bounds(np.vstack([[0, 0], [PAGE_W, PAGE_H], [r.source_x_mm, r.source_y_mm]]))
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.set_facecolor("#f2f2f2")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(f"scene {sid} — {kind}\nsource ({r.source_x_mm:.0f}, {r.source_y_mm:.0f}, "
                     f"Z0={r.source_z_mm:.0f}) mm, {len(cx)} drops", fontsize=10)
    handles = [Line2D([], [], marker="*", ls="", ms=14, color=C_YELLOW, mec=C_INK, label="GT source (X0, Y0)"),
               Line2D([], [], color=C_ORANGE, lw=2, label="direction_deg (15 mm arrow)"),
               Line2D([], [], color=C_BLUE, lw=1, alpha=0.5, label="back-projection to source"),
               Line2D([], [], marker="o", ls="", ms=4, color=C_INK, label="drop centre (center_mm)"),
               Line2D([], [], color=C_INK, lw=1.2, label="A4 page outline")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Coordinate convention check: mm frame y-up, x_px = 10x, y_px = 2970 − 10y; "
                 "direction_deg points away from the source", fontsize=12)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(QC / "coord_convention_sanity.png")
    plt.close(fig)
    return sel


def plot_drag_bias(series):
    allz = np.concatenate([np.r_[df.gt_z, df.pred_z] for _, df, *_ in series])
    lo, hi = allz.min() - 10, allz.max() + 10
    fig, axes = plt.subplots(2, 2, figsize=(10, 10), dpi=150, sharex=True, sharey=True)
    for ax, (name, df, color, marker) in zip(axes.ravel(), series):
        e = errors(df)
        ax.plot([lo, hi], [lo, hi], color=C_MUTED, lw=1, ls="--", zorder=1, label="y = x")
        ax.scatter(df.gt_z, df.pred_z, s=36, c=color, marker=marker, edgecolors="white", linewidths=0.6,
                   zorder=3, label=f"{name}\nE_Z mean {e['E_Z'].mean():.1f} mm, bias {e['dz'].mean():+.1f} mm")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.grid(color="#e5e5e5", lw=0.6)
        ax.legend(loc="upper left", fontsize=9, frameon=True)
        ax.set_title(name, fontsize=11)
    for ax in axes[1]:
        ax.set_xlabel("GT Z0 (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("predicted Z0 (mm)")
    fig.suptitle("Source height: GT vs predicted Z0 (96 scenes, 5-fold CV)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(QC / "drag_bias_scatter.png")
    plt.close(fig)


def plot_rays(sel, scenes_d, preds):
    """2 x 4 grid: for each scene a full view (page + rays) and a zoom around the GT source."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 11.5), dpi=150)
    styles = {"RANSAC 0A (noisy)": dict(marker="X", color=C_ORANGE),
              "Oracle 0B-3 FullPhysics (noisy)": dict(marker="D", color=C_AQUA),
              "Naive E2E (final epoch)": dict(marker="s", color=C_BLUE)}
    for k_sc, (fold, sid) in enumerate(sel):
        ax_full, ax_zoom = axes.ravel()[2 * k_sc], axes.ravel()[2 * k_sc + 1]
        d, gt = scenes_d[sid]
        dv = orb.val_input(d, "noisy", fold, sid)
        est = {k: preds[k].loc[sid] for k in styles}
        exy = {k: np.hypot(v.pred_x - gt[0], v.pred_y - gt[1]) for k, v in est.items()}
        pts = np.vstack([[0, 0], [PAGE_W, PAGE_H], gt[:2]] + [[v.pred_x, v.pred_y] for v in est.values()])
        lo, hi = bounds(pts)
        hw = max(8.0, 1.25 * max(exy.values()))
        zlo, zhi = gt[:2] - hw, gt[:2] + hw
        L = 3 * np.hypot(*(hi - lo))
        th = np.radians(dv["th"])
        for ax, (a_lo, a_hi), zoom in ((ax_full, (lo, hi), False), (ax_zoom, (zlo, zhi), True)):
            for x, y, t in zip(dv["x"], dv["y"], th):
                ax.plot([x, x - L * np.cos(t)], [y, y - L * np.sin(t)], color=C_MUTED,
                        lw=0.7 if zoom else 0.5, alpha=0.45 if zoom else 0.35, zorder=1)
            page_outline(ax)
            ax.plot(dv["x"], dv["y"], "o", ms=3, color=C_INK, zorder=4)
            for k, st in styles.items():
                v = est[k]
                ax.plot(v.pred_x, v.pred_y, ls="", ms=11 if zoom else 9, mec="white", mew=1.0, zorder=6, **st)
            # GT star drawn hollow and on top so overlapping estimates stay visible
            ax.plot(*gt[:2], "*", ms=24 if zoom else 20, mfc="none", mec=C_INK, mew=1.6, zorder=8)
            ax.set_xlim(a_lo[0], a_hi[0])
            ax.set_ylim(a_lo[1], a_hi[1])
            ax.set_aspect("equal")
            ax.set_xlabel("x (mm)")
            ax.set_ylabel("y (mm)")
        ax_full.add_patch(Rectangle(zlo, 2 * hw, 2 * hw, fill=False, ec=C_INK, lw=0.8, ls=":", zorder=9))
        ax_full.set_title(f"fold {fold}, scene {sid}: {len(dv['x'])} drops, GT Z0 = {gt[2]:.0f} mm", fontsize=10)
        ax_zoom.set_title(f"zoom ±{hw:.0f} mm around GT — E_XY: 0A {exy['RANSAC 0A (noisy)']:.1f}, "
                          f"0B-3 {exy['Oracle 0B-3 FullPhysics (noisy)']:.1f}, "
                          f"E2E {exy['Naive E2E (final epoch)']:.1f} mm", fontsize=9)
    handles = [Line2D([], [], marker="*", ls="", ms=14, mfc="none", mec=C_INK, mew=1.4, label="GT source (X0, Y0)")]
    handles += [Line2D([], [], ls="", ms=9, label=k, **st) for k, st in styles.items()]
    handles += [Line2D([], [], color=C_MUTED, lw=1, alpha=0.6, label="noisy back-projected ray (σθ = 3°)"),
                Line2D([], [], marker="o", ls="", ms=4, color=C_INK, label="drop centre"),
                Line2D([], [], color=C_INK, lw=1.2, label="A4 page outline"),
                Line2D([], [], color=C_INK, lw=0.8, ls=":", label="zoom window")]
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=10)
    fig.suptitle("Ray convergence, noisy condition (rays regenerated exactly as in run_oracle_baselines.py; "
                 "verified against stored 0A noisy predictions)", fontsize=13)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(QC / "ray_convergence.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    QC.mkdir(parents=True, exist_ok=True)
    sc, sp, folds = load_scenes()
    cand = pd.read_csv(DS / "candidate_index.csv")
    n_trunc = int(cand.truncated.astype(bool).sum())

    # --- oracle (Task 3)
    o_sum = json.load(open(ORACLE / "summary.json"))
    o_pred = pd.read_csv(ORACLE / "predictions.csv")
    O = {}
    for (meth, cond), g in o_pred.groupby(["method", "condition"]):
        df = std_frame(g, ORACLE_COLS)
        O[(meth, cond)] = df
        check_oracle(meth, cond, df, o_sum)

    # --- naive (Task 4)
    N, N_sum = {}, {}
    for run in ("cnxs_rgb_aug", "cnxs_rgb_noaug_f0", "cnxs_dye_aug_f0"):
        s = json.load(open(NAIVE / run / "summary.json"))
        p = pd.read_csv(NAIVE / run / "predictions.csv")
        N_sum[run] = s
        for model, g in p.groupby("model"):
            df = std_frame(g, NAIVE_COLS)
            N[(run, model)] = df
            check_naive(run, model, df, s)
    naive_std = std_convention("cnxs_rgb_aug", N_sum["cnxs_rgb_aug"], pd.read_csv(NAIVE / "cnxs_rgb_aug/predictions.csv"))

    # --- train-fold mean predictor (independent recomputation) + cross-check vs Task 4's train_mean
    TM = train_mean_predictor(sc, folds)
    ref = N[("cnxs_rgb_aug", "train_mean")].set_index("scene_index").sort_index()
    tmi = TM.set_index("scene_index").sort_index()
    d_tm = float(np.abs(tmi[["pred_x", "pred_y", "pred_z"]].to_numpy() - ref[["pred_x", "pred_y", "pred_z"]].to_numpy()).max())
    if d_tm > 1e-3:
        mismatches.append(f"train-fold mean predictor differs from Task 4 train_mean by up to {d_tm:.4g} mm")

    # --- GT consistency of every prediction file vs scenes_canonical
    gt_ref = sc[["source_x_mm", "source_y_mm", "source_z_mm"]]
    gt_dev = 0.0
    for df in list(O.values()) + list(N.values()):
        g = gt_ref.loc[df.scene_index].to_numpy()
        gt_dev = max(gt_dev, float(np.abs(df[["gt_x", "gt_y", "gt_z"]].to_numpy() - g).max()))
        # fold assignment
        for f, gg in df.groupby("fold"):
            if not set(gg.scene_index) <= set(folds[f][1]):
                mismatches.append("prediction fold assignment differs from splits_5fold.json")
    if gt_dev > 1e-5:
        mismatches.append(f"GT in prediction files deviates from scenes_canonical by up to {gt_dev:.3g} mm")

    # --- exact regeneration of the noisy val rays: recompute 0A on regenerated noisy inputs
    scenes_d, folds_o = orb.load_data()
    cfg = o_sum["config"]
    a0n = O[("0A_median", "noisy")].set_index("scene_index")
    regen_dev = 0.0
    for f, (_, va) in folds_o.items():
        for sid in va:
            dv = orb.val_input(scenes_d[sid][0], "noisy", f, sid)
            geo = orb.geometry(dv, cfg["ransac_hyp"], cfg["ransac_tau"])
            r = a0n.loc[sid]
            regen_dev = max(regen_dev, abs(geo["xy"][0] - r.pred_x), abs(geo["xy"][1] - r.pred_y),
                            abs(geo["z_med"] - r.pred_z))
    if regen_dev > 1e-6:
        mismatches.append(f"regenerated noisy 0A differs from stored predictions by up to {regen_dev:.3g} mm")

    # ------------------------------------------------------------------ tables
    g_lat = o_sum["geometry_latency_ms"]
    lat_b1 = N_sum["cnxs_rgb_aug"]["latency_ms"]
    rows = [("Train-fold mean predictor (reference)", "—", TM, "~0"),
            ("0A Pure Geometry (RANSAC + r·tanα, median Z)", "clean", O[("0A_median", "clean")], f"{g_lat['clean']:.2f}"),
            ("0A Pure Geometry (RANSAC + r·tanα, median Z)", "noisy", O[("0A_median", "noisy")], f"{g_lat['noisy']:.2f}")]
    for tag, meth in (("0B-1 Oracle-DistOnly", "0B_DistOnly"), ("0B-2 Oracle-Geom", "0B_Geom"),
                      ("0B-3 Oracle-FullPhysics", "0B_FullPhysics")):
        for cond in ("clean", "noisy"):
            rows.append((tag, cond, O[(meth, cond)], f"{o_sum['methods'][meth][cond]['latency_ms']:.2f}"))
    rows.append(("1 Naive Single E2E Vision Model — final epoch (headline)", "image",
                 N[("cnxs_rgb_aug", "final")], f"{lat_b1['total_median']:.1f}"))
    rows.append(("1 Naive Single E2E Vision Model — best-val ckpt (optimistic)", "image",
                 N[("cnxs_rgb_aug", "best")], f"{lat_b1['total_median']:.1f}"))
    M = [(name, cond, metrics(df), lat) for name, cond, df, lat in rows]

    md = ["# Benchmark: Step 1 (oracle / geometry) and Step 2 (naive end-to-end vision)", "",
          "Generated by `scripts/summarize_step1_step2.py` from the prediction CSVs of Task 3 "
          "(`results/oracle/predictions.csv`) and Task 4 (`results/naive_e2e/*/predictions.csv`). "
          "All errors in mm.", "",
          "## Main table — 5-fold CV over 96 scenes", "",
          "Cell format: **pooled mean ± std of the 5 per-fold means (pooled median)**.",
          "",
          "- E_XY = ‖(x̂, ŷ) − (X0, Y0)‖, E_Z = |ẑ − Z0|, E_3D = ‖(x̂, ŷ, ẑ) − (X0, Y0, Z0)‖, per scene.",
          "- pooled mean / median: over all 96 out-of-fold scene predictions (each scene predicted once, "
          "by the model whose val fold contains it).",
          "- std of per-fold means: sample std (ddof = 1) of the 5 fold-level means (fold sizes 20/19/19/19/19). "
          "The mean of the 5 fold means is given in the supplementary table below.",
          "- Z bias = signed ẑ − Z0, pooled mean / pooled median.",
          "- Latency: ms per scene, batch 1 (see Notes for hardware/definition).", "",
          "| Method | Input | E_XY | E_Z | E_3D | Z bias mean / median | Latency (ms/scene) |",
          "|---|---|---|---|---|---|---|"]
    for name, cond, m, lat in M:
        md.append(f"| {name} | {cond} | {cell(m, 'E_XY')} | {cell(m, 'E_Z')} | {cell(m, 'E_3D')} | "
                  f"{m['bias_mean']:+.2f} / {m['bias_median']:+.2f} | {lat} |")

    md += ["", "### Supplementary: mean ± std of the 5 per-fold means, and per-fold E_3D means", "",
           "| Method | Input | E_XY | E_Z | E_3D | E_3D per fold (f0 … f4) |", "|---|---|---|---|---|---|"]
    for name, cond, m, _ in M:
        fc = ", ".join(f2(v) for v in m["E_3D"]["fold_means"])
        md.append(f"| {name} | {cond} | " + " | ".join(
            f"{f2(m[k]['fold_mean_mean'])} ± {f2(m[k]['fold_mean_std'])}" for k in ("E_XY", "E_Z", "E_3D"))
            + f" | {fc} |")

    md += ["", "## Baseline 1 ablation — fold 0 only (20 val scenes)", "",
           "Cell format: mean ± std over the 20 scenes (median). Single fold, so no across-fold std. "
           "`best` selects the checkpoint on this same fold (optimistic).", "",
           "| Run | Checkpoint | E_XY | E_Z | E_3D | Z bias mean |", "|---|---|---|---|---|---|"]
    abl = [("RGB + aug (fold 0 of the 5-fold run)", "cnxs_rgb_aug"), ("RGB, no aug", "cnxs_rgb_noaug_f0"),
           ("RGB + dye channel + aug", "cnxs_dye_aug_f0")]
    for label, run in abl:
        for model in ("final", "best"):
            df = N[(run, model)]
            df = df[df.fold == 0]
            e = errors(df)
            cells = [f"{e[k].mean():.2f} ± {e[k].std(ddof=1):.2f} ({np.median(e[k]):.2f})" for k in ("E_XY", "E_Z", "E_3D")]
            md.append(f"| {label} | {model} | " + " | ".join(cells) + f" | {e['dz'].mean():+.2f} |")

    # cross-check report
    md += ["", "## Cross-check against summary.json", ""]
    n_checked = "pooled mean/std/median, per-fold means and Z bias for every method × condition"
    if mismatches:
        md.append(f"Checked {n_checked}. **Mismatches:**")
        md += [f"- {x}" for x in mismatches]
    else:
        md.append(f"Checked {n_checked} (tolerance {TOL:g} relative/absolute): **no mismatches**.")
    md += [f"- Task 4 summary.json reports scene-level std with {naive_std} (Task 3 uses ddof=1); "
           "means/medians are unaffected.",
           f"- Train-fold mean predictor recomputed from splits + scenes_canonical; max deviation from Task 4's "
           f"`train_mean` rows: {d_tm:.1e} mm.",
           f"- GT columns of all prediction files match scenes_canonical (max dev {gt_dev:.1e} mm); "
           "fold assignments match splits_5fold.json.",
           f"- Noisy val inputs regenerated with `run_oracle_baselines.val_input` reproduce the stored 0A noisy "
           f"predictions for all 96 scenes (max dev {regen_dev:.1e} mm)."]

    p0 = o_sum["methods"]["0B_FullPhysics"]["clean"]["n_params"]
    p1 = o_sum["methods"]["0B_DistOnly"]["clean"]["n_params"]
    dg = o_sum["geometry_diagnostics"]
    t20 = metrics(O[("0A_trim20", "noisy")])
    md += ["", "## Notes", "",
           f"- Data: {len(sc)} scenes (`expanded_public_trial_2500_20261111-105236`), A4 page 210 × 297 mm at 10 px/mm; "
           "mm frame y-up, x_px = 10x, y_px = 2970 − 10y. Most sources are off-page "
           f"({int(((sc.source_x_mm < 0) | (sc.source_x_mm > PAGE_W) | (sc.source_y_mm < 0) | (sc.source_y_mm > PAGE_H)).sum())}/96).",
           f"- Splits: {sp['splitter']}, stratified on {sp['strata']['n_bins']} quantile bins of Z0; "
           "scene-level, so all drops of a scene share a fold.",
           f"- Evaluation drops: `candidate_index.csv` rows (truncated == False and visible): {len(cand)} drops, "
           f"{n_trunc} truncated rows present.",
           f"- Noisy condition: direction σ = {orb.NOISE_DIR_DEG:g}°; W, L × (1 + N(0, {orb.NOISE_REL:g})); "
           f"α recomputed = asin(W/L) (clipped to ≤ {orb.ALPHA_MAX_DEG}° in tan); tail, spread × (1 + N(0, {orb.NOISE_REL:g})). "
           "Val noise is a fixed function of (seed, fold, scene) shared by all methods.",
           "- Clean XY of 0A/0B-2/0B-3 is trivially (near-)exact: GT rays meet within ~1e-5 mm.",
           f"- 0A median Z is biased high (pooled bias {M[1][2]['bias_mean']:+.1f} mm clean): r·tanα overestimates "
           "height because drag/gravity steepen the impact angle. The same bias appears when evaluated at the GT XY "
           f"({dg['clean']['zbias_gtxy_med']['mean']:+.1f} mm clean, {dg['noisy']['zbias_gtxy_med']['mean']:+.1f} mm noisy). "
           f"The 20 % trimmed-mean variant is not in the table (noisy E_3D {t20['E_3D']['pooled_mean']:.1f} mm, "
           "driven by α ≈ 90° outliers from noisy W/L).",
           f"- 0B: Set Transformer (≈110k params: {p1 / 1e3:.1f}k–{p0 / 1e3:.1f}k), {o_sum['config']['epochs']} epochs, "
           "3 seeds averaged (prediction ensemble), final-epoch model (no checkpoint selection); augmentation = "
           "drop subsampling + {id, hflip, vflip, rot180}. Inputs are GT drop metadata (oracle), not images.",
           "- Baseline 1: ConvNeXt-S (in22k→in1k), 512 px letterboxed RGB, 300 epochs. The val fold is also the test "
           "fold, so `best`-val checkpoint numbers are optimistic; `final` epoch is the unbiased headline. "
           "Dye channel D_dye = R − 0.5(G + B) (corrected sign, user-approved).",
           f"- Latency: 0A/0B are mean CPU ms per scene (batch 1; 0B includes RANSAC feature extraction). "
           f"Baseline 1 is median GPU ms incl. letterbox of a pre-loaded full-res image "
           f"({lat_b1['total_median']:.1f} ms; model + H2D only {lat_b1['model_only_median']:.1f} ms). "
           "Hardware differs between rows; treat as order-of-magnitude.",
           "", "Figures: `qc/step1_step2/coord_convention_sanity.png`, `qc/step1_step2/drag_bias_scatter.png`, "
           "`qc/step1_step2/ray_convergence.png`."]
    OUT_MD.write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # ------------------------------------------------------------------ figures
    sel = plot_coord_sanity(sc, cand, folds)
    print("coord sanity scenes:", sel)
    plot_drag_bias([("Baseline 0A, clean (median Z)", O[("0A_median", "clean")], C_ORANGE, "X"),
                    ("Oracle 0B-3 FullPhysics, clean", O[("0B_FullPhysics", "clean")], C_AQUA, "D"),
                    ("Oracle 0B-3 FullPhysics, noisy", O[("0B_FullPhysics", "noisy")], C_YELLOW, "^"),
                    ("Baseline 1 naive E2E, final epoch", N[("cnxs_rgb_aug", "final")], C_BLUE, "s")])
    # ray convergence: folds 0-3, scene with >= 30 drops whose 0B-3 noisy E_3D is closest to the fold median
    fb = O[("0B_FullPhysics", "noisy")]
    ray_sel = []
    for f in range(4):
        g = fb[fb.fold == f].copy()
        g["e3"] = errors(g)["E_3D"]
        med = g.e3.median()
        g = g[g.scene_index.map(sc.num_non_truncated) >= 30]
        ray_sel.append((f, int(g.loc[(g.e3 - med).abs().idxmin(), "scene_index"])))
    print("ray scenes:", ray_sel)
    preds = {"RANSAC 0A (noisy)": O[("0A_median", "noisy")].set_index("scene_index"),
             "Oracle 0B-3 FullPhysics (noisy)": fb.set_index("scene_index"),
             "Naive E2E (final epoch)": N[("cnxs_rgb_aug", "final")].set_index("scene_index")}
    plot_rays(ray_sel, scenes_d, preds)
    print("mismatches:", mismatches or "none")


if __name__ == "__main__":
    main()
