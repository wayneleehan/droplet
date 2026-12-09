#!/usr/bin/env python
"""Stage 2 report: learning curve, retrain vs Stage 1 baselines (test-100, paired), train/val curves,
LR schedules, overfitting / LR verdicts -> results/stage2_retrain/summary.json, qc/stage2/*.png and the
numbers used in results/benchmark_stage2_retrain.md.

Conventions (same as Stage 1): single = model k (detector_k + encoder_k + 3-seed ST average for Phase 2;
one fine-tuned net for Phase 3); reported as mean over the 5 per-model means (± std over models); 95 % CI =
bootstrap over the 100 test scenes of the per-scene 5-model-average error.  ens = per-scene average of the
5 models' predicted (X0, Y0, Z0).  Hybrid XY (IRLS) + ST Z unless stated.  Paired tests on per-scene errors
(single: per-scene mean over the 5 models' errors; ens: per-scene ensemble error).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402

RES, QC = C.RES, C.QC
METRICS = [("E_3D", "E_3D"), ("E_XY", "E_XY"), ("E_Z", "|dZ|")]


# ============================================================================ loading
def stage1_test():
    s = pd.read_csv(ROOT / "results/stage1_external/per_scene_single.csv")
    s = s[(s.split == "test") & (s.centres == "det") & s.model.isin(["phase2", "phase3"])].copy()
    s["id"] = [C.sid("new", i) for i in s.scene_index]
    s = s.rename(columns={"fold": "k"})
    return C.add_errors(s[["id", "model", "k", "tta", "xy_mode", "pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]])


def ens_of(single, keys):
    e = single.groupby(keys + ["id"], as_index=False)[["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].mean()
    return C.add_errors(e)


def block(single, ens):
    """single: per (k, id) rows of one configuration; ens: per id rows. -> dict of metrics."""
    out = {}
    for m, _ in METRICS + [("dZ", "dZ")]:
        per_k = single.groupby("k")[m].mean()
        per_scene = single.groupby("id")[m].mean()
        out[m] = dict(single_mean=float(per_k.mean()), single_std_models=float(per_k.std(ddof=1)) if len(per_k) > 1 else 0.0,
                      single_ci=C.bootstrap_mean_ci(per_scene.values), single_median=float(single[m].median()),
                      ens_mean=float(ens[m].mean()), ens_ci=C.bootstrap_mean_ci(ens[m].values),
                      ens_median=float(ens[m].median()), n_models=int(per_k.size), n_scenes=int(ens.id.nunique()))
    return out


def per_scene_vec(df, m, ids):
    return df.groupby("id")[m].mean().reindex(ids).values


# ============================================================================ learning curve
def learning_curve(p2s, p2seed, s1):
    tst = C.test_ids()
    lc = {}
    for N in C.LC_SIZES:
        for tta in (False, True):
            q = p2s[(p2s.set == "test") & (p2s.N == N) & (p2s.tta == tta) & (p2s.xy_mode == "hybrid")]
            if q.empty:
                continue
            e = ens_of(q, [])
            b = block(q, e)
            qs = p2seed[(p2seed.set == "test") & (p2seed.N == N) & (p2seed.tta == tta) & (p2seed.xy_mode == "hybrid")]
            per_st = qs.groupby(["k", "seed"]).E_3D.mean()
            b["per_ST_seed_E_3D"] = dict(mean=float(per_st.mean()), std=float(per_st.std(ddof=1)),
                                         min=float(per_st.min()), max=float(per_st.max()), n=int(per_st.size))
            # seed ensemble within model k (= the deployed model) vs single ST seed
            lc[f"N{N}_{'tta' if tta else 'notta'}"] = b
    for tta in (False, True):
        q = s1[(s1.model == "phase2") & (s1.tta == tta) & (s1.xy_mode == "hybrid")]
        lc[f"stage1_N77old_{'tta' if tta else 'notta'}"] = block(q, ens_of(q, []))
    # paired: N=286 vs N=77 and vs Stage 1 baseline (ens and single, E_3D)
    pairs = {}
    for tta in (False, True):
        t = "tta" if tta else "notta"
        q = p2s[(p2s.set == "test") & (p2s.tta == tta) & (p2s.xy_mode == "hybrid")]
        for a_, b_ in ((286, 77), (286, 150), (150, 77), (286, 243)):
            qa, qb = q[q.N == a_], q[q.N == b_]
            if qa.empty or qb.empty:
                continue
            pairs[f"N{a_}_vs_N{b_}_{t}_single"] = C.paired(per_scene_vec(qa, "E_3D", tst), per_scene_vec(qb, "E_3D", tst))
            pairs[f"N{a_}_vs_N{b_}_{t}_ens"] = C.paired(per_scene_vec(ens_of(qa, []), "E_3D", tst),
                                                        per_scene_vec(ens_of(qb, []), "E_3D", tst))
        qb = s1[(s1.model == "phase2") & (s1.tta == tta) & (s1.xy_mode == "hybrid")]
        for N in (77, 286):
            qa = q[q.N == N]
            if qa.empty:
                continue
            pairs[f"N{N}_vs_stage1_{t}_single"] = C.paired(per_scene_vec(qa, "E_3D", tst), per_scene_vec(qb, "E_3D", tst))
            pairs[f"N{N}_vs_stage1_{t}_ens"] = C.paired(per_scene_vec(ens_of(qa, []), "E_3D", tst),
                                                        per_scene_vec(ens_of(qb, []), "E_3D", tst))
    return lc, pairs


def plot_learning_curve(lc, path):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    Ns = [N for N in C.LC_SIZES if f"N{N}_notta" in lc]
    styles = [("notta", "single", "#1f77b4", "o", "-"), ("notta", "ens", "#1f77b4", "s", "--"),
              ("tta", "single", "#d62728", "o", "-"), ("tta", "ens", "#d62728", "s", "--")]
    for ax, (m, lab) in zip(axs, METRICS):
        for t, kind, col, mk, ls in styles:
            y = [lc[f"N{N}_{t}"][m][f"{kind}_mean"] for N in Ns]
            ci = np.array([lc[f"N{N}_{t}"][m][f"{kind}_ci"] for N in Ns])
            off = {"single": -2, "ens": 2}[kind] + {"notta": 0, "tta": 1}[t]
            ax.errorbar(np.array(Ns) + off, y, yerr=[np.array(y) - ci[:, 0], ci[:, 1] - np.array(y)], color=col,
                        marker=mk, ls=ls, capsize=3, label=f"{kind} {'TTA' if t == 'tta' else 'no-TTA'}")
            b = lc[f"stage1_N77old_{t}"][m][f"{kind}_mean"]
            ax.scatter([77 + off - 6], [b], marker=mk, facecolors="none", edgecolors=col, s=60, zorder=5,
                       label=f"Stage 1 baseline {kind} {'TTA' if t == 'tta' else 'no-TTA'}" if ax is axs[0] else None)
        ax.set_xlabel("training scenes N (old + new)")
        ax.set_ylabel(f"test-100 mean {lab} (mm)")
        ax.set_xticks(Ns)
        ax.grid(alpha=0.3)
        ax.set_title(f"Phase 2 (frozen encoder) — {lab}")
    axs[0].legend(fontsize=7, ncol=1, loc="upper right")
    fig.suptitle("Learning curve on locked test-100 (95 % bootstrap CI over scenes; hollow = Stage 1 model trained on 77 old scenes)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ============================================================================ curves / LR
def band(ax, df, col, label, color, ls="-"):
    g = df.groupby("epoch")[col]
    m, lo, hi = g.mean(), g.min(), g.max()
    ax.plot(m.index, m.values, color=color, ls=ls, label=label, lw=1.3)
    ax.fill_between(m.index, lo.values, hi.values, color=color, alpha=0.15, lw=0)


def p2_curves(log, N, path):
    d = log[log.N == N]
    held = N != 286
    vlab = "internal val (held out)" if held else "internal val (IN TRAIN SET)"
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.4))
    ax = axs[0]
    band(ax, d[d.epoch > 0], "train_loss", "train (augmented, running)", "#1f77b4")
    band(ax, d, "train_eval_loss", "train (un-augmented, eval)", "#17becf", "--")
    band(ax, d, "val_loss", vlab, "#ff7f0e")
    band(ax, d, "test_loss", "test-100 (MONITOR ONLY)", "#7f7f7f", ":")
    ax.set_yscale("log")
    ax.set_title(f"Phase 2 N={N}: SmoothL1 loss (normalised targets)")
    ax.legend(fontsize=7)
    ax = axs[1]
    for c_, col in (("x", "#2ca02c"), ("y", "#9467bd"), ("z", "#d62728")):
        band(ax, d, f"train_eval_loss_{c_}", f"train-eval {c_}", col, "--")
        band(ax, d, f"val_loss_{c_}", f"val {c_}", col, "-")
    ax.set_yscale("log")
    ax.set_title("loss components (x, y, z residual)")
    ax.legend(fontsize=7, ncol=2)
    ax = axs[2]
    band(ax, d, "train_eval_hyb_E_3D", "train (un-aug) E_3D", "#17becf", "--")
    band(ax, d, "val_hyb_E_3D", f"{vlab} E_3D", "#ff7f0e")
    band(ax, d, "test_hyb_E_3D", "test-100 E_3D (MONITOR)", "#7f7f7f", ":")
    band(ax, d, "val_hyb_absdZ", "val |dZ|", "#d62728", "-.")
    ax.axhline(d.val_hyb_E_XY.mean(), color="#2ca02c", lw=0.8, label="val E_XY (IRLS, fixed)")
    ax.set_ylim(0, max(12, float(d[d.epoch > 20].val_hyb_E_3D.max()) * 1.2))
    ax.set_title("hybrid errors (mm)")
    ax.legend(fontsize=7)
    ax = axs[3]
    band(ax, d, "lr", "LR at epoch end", "#000000")
    ax.set_title("learning rate (per epoch)")
    ax.set_yscale("log")
    for a_ in axs:
        a_.set_xlabel("epoch")
        a_.grid(alpha=0.3)
    fig.suptitle(f"Phase 2 N={N}: 15 runs (5 encoders x 3 seeds), line = mean, band = min..max", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def p2_lr(lrs, meta, path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for N, col in zip(C.LC_SIZES, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]):
        q = lrs[(lrs.N == N) & (lrs.k == 0) & (lrs.seed == 0)]
        if q.empty:
            continue
        for ax in axs:
            ax.plot(q.step, q.lr, color=col, label=f"N={N} ({int(q.step.max()) + 1} steps)")
    axs[1].set_yscale("log")
    axs[0].set_title("Phase 2 ST LR per optimizer step (k0 s0; all runs identical shape)")
    axs[1].set_title("same, log scale")
    for ax in axs:
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("LR")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def p3_curves(log, N, path):
    d = log[log.N == N]
    held = N != 286
    vlab = "internal val (held out)" if held else "internal val (IN TRAIN SET)"
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.4))
    ax = axs[0]
    band(ax, d[d.epoch > 0], "train_L3D", "train L3D (augmented, running)", "#1f77b4")
    band(ax, d, "train_sub_L3D", "train subset L3D (un-aug, eval)", "#17becf", "--")
    band(ax, d, "val_L3D", vlab, "#ff7f0e")
    band(ax, d, "test_L3D", "test-100 (MONITOR ONLY)", "#7f7f7f", ":")
    ax.set_title(f"Phase 3 N={N}: L3D (mm-scale)")
    ax.legend(fontsize=7)
    ax = axs[1]
    for c_, col in (("l_xy", "#2ca02c"), ("l_z", "#d62728"), ("l_xyst", "#9467bd")):
        band(ax, d[d.epoch > 0], f"train_{c_}", f"train {c_}", col, "--")
        band(ax, d, f"val_{c_}", f"val {c_}", col, "-")
    ax2 = ax.twinx()
    band(ax2, d[d.epoch > 0], "train_L_aux", "train L_aux (right)", "#8c564b", ":")
    ax2.set_ylabel("L_aux")
    ax.set_title("loss components")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax = axs[2]
    band(ax, d[d.epoch > 0], "train_E_3D", "train E_3D (aug)", "#1f77b4")
    band(ax, d, "train_sub_hyb_E_3D", "train subset E_3D (un-aug)", "#17becf", "--")
    band(ax, d, "val_hyb_E_3D", f"{vlab} E_3D", "#ff7f0e")
    band(ax, d, "test_hyb_E_3D", "test-100 E_3D (MONITOR)", "#7f7f7f", ":")
    ax.set_title("hybrid E_3D (mm)")
    ax.legend(fontsize=7)
    ax = axs[3]
    for g, col in (("enc_decay", "#1f77b4"), ("irls", "#2ca02c"), ("st_decay", "#d62728")):
        band(ax, d, f"lr_{g}", g, col)
    ax.set_yscale("log")
    ax.set_title("LR at epoch end (per param group)")
    ax.legend(fontsize=7)
    for a_ in axs:
        a_.set_xlabel("epoch")
        a_.grid(alpha=0.3)
    nk = d.k.nunique()
    fig.suptitle(f"Phase 3 N={N}: {nk} model(s), line = mean, band = min..max", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def p3_lr(lrs, path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for (N, k), q in lrs.groupby(["N", "k"]):
        if k != 0:
            continue
        for g, col in (("enc_decay", "#1f77b4"), ("irls", "#2ca02c"), ("st_decay", "#d62728")):
            for ax in axs:
                ax.plot(q.step, q[f"lr_{g}"], color=col, ls="-" if N == 286 else "--", label=f"N={N} {g}")
    axs[1].set_yscale("log")
    axs[0].set_title("Phase 3 LR per optimizer step (k0): warm-up 1 epoch + cosine to 0")
    axs[1].set_title("same, log scale")
    for ax in axs:
        ax.set_xlabel("optimizer step")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def verdict(d, tr_col, val_col, test_col, lr_cols, base_lrs, held):
    """Overfitting / LR verdict numbers from per-epoch logs (mean over runs per epoch)."""
    g = d.groupby("epoch").mean(numeric_only=True)
    E = int(g.index.max())
    last = g.loc[E]
    vmin_ep = int(g[val_col].idxmin())
    late = g[g.index >= int(0.75 * E)]
    slope = float(np.polyfit(late.index, late[val_col], 1)[0]) if len(late) > 2 else float("nan")
    # per-run late rise: final val - min val (per run)
    per_run = []
    for _, q in d.groupby([c for c in ("k", "seed") if c in d]):
        per_run.append(float(q[val_col].iloc[-1] - q[val_col].min()))
    out = dict(epochs=E, train_final=float(last[tr_col]), val_final=float(last[val_col]),
               gap_abs=float(last[val_col] - last[tr_col]), gap_ratio=float(last[val_col] / max(1e-12, last[tr_col])),
               val_min=float(g[val_col].min()), val_min_epoch=vmin_ep,
               val_final_minus_min=float(last[val_col] - g[val_col].min()),
               val_late_slope_per_epoch=slope, per_run_final_minus_min_mean=float(np.mean(per_run)),
               per_run_final_minus_min_max=float(np.max(per_run)), val_held_out=held)
    if test_col in g:
        out["test_monitor_final"] = float(last[test_col])
        out["test_monitor_min"] = float(g[test_col].min())
        out["test_monitor_min_epoch"] = int(g[test_col].idxmin())
    for c, b in zip(lr_cols, base_lrs):
        out[f"{c}_final_over_base"] = float(last[c] / b)
    return out


# ============================================================================ main
def main():
    QC.mkdir(parents=True, exist_ok=True)
    s1 = stage1_test()
    summ = {}
    tst = C.test_ids()
    # ---------------- Phase 2
    p2s = pd.read_csv(RES / "phase2_per_scene_single.csv")
    p2seed = pd.read_csv(RES / "phase2_per_scene_seed.csv.gz")
    p2log = pd.read_csv(RES / "phase2_train_log.csv")
    p2lr = pd.read_csv(RES / "phase2_lr_steps.csv")
    p2meta = pd.read_csv(RES / "phase2_runs_meta.csv")
    lc, lc_pairs = learning_curve(p2s, p2seed, s1)
    summ["learning_curve"] = lc
    summ["learning_curve_paired_E3D"] = lc_pairs
    plot_learning_curve(lc, QC / "learning_curve.png")
    summ["phase2_verdicts"] = {}
    for N in C.LC_SIZES:
        if (p2log.N == N).any():
            p2_curves(p2log, N, QC / f"curves_phase2_N{N}.png")
            v = verdict(p2log[p2log.N == N], "train_eval_loss", "val_loss", "test_loss", ["lr"], [1e-3], N != 286)
            ve = verdict(p2log[p2log.N == N], "train_eval_hyb_E_3D", "val_hyb_E_3D", "test_hyb_E_3D", [], [], N != 286)
            v.update({f"E3D_{kk}": vv for kk, vv in ve.items()})
            m = p2meta[p2meta.N == N]
            v["lr_first_step"] = float(m.lr_first.mean())
            v["lr_last_step_max"] = float(m.lr_last_step.max())
            v["lr_after_final_max"] = float(m.lr_after_final.max())
            v["total_steps"] = int(m.total_steps.iloc[0])
            v["train_aug_final"] = float(p2log[(p2log.N == N)].groupby("epoch").train_loss.mean().iloc[-1])
            summ["phase2_verdicts"][f"N{N}"] = v
    p2_lr(p2lr, p2meta, QC / "lr_phase2.png")
    summ["phase2_runs"] = dict(n_runs=int(len(p2meta)), mean_train_time_s=p2meta.groupby("N").train_time_s.mean().to_dict())
    # ---------------- Phase 3
    have_p3 = (RES / "phase3_per_scene_single.csv").exists()
    comp = {}
    if have_p3:
        p3s = pd.read_csv(RES / "phase3_per_scene_single.csv")
        p3log = pd.read_csv(RES / "phase3_train_log.csv")
        p3lr = pd.read_csv(RES / "phase3_lr_steps.csv")
        summ["phase3_verdicts"] = {}
        for N in sorted(int(n) for n in p3log.N.unique()):
            p3_curves(p3log, N, QC / f"curves_phase3_N{N}.png")
            d = p3log[p3log.N == N]
            v = verdict(d, "train_sub_L3D", "val_L3D", "test_L3D", ["lr_enc_decay", "lr_irls", "lr_st_decay"],
                        [1e-5, 5e-4, 1e-4], N != 286)
            v.update({f"E3D_{kk}": vv for kk, vv in verdict(d, "train_sub_hyb_E_3D", "val_hyb_E_3D", "test_hyb_E_3D",
                                                            [], [], N != 286).items()})
            lq = p3lr[p3lr.N == N]
            v["lr_enc_last_step_max"] = float(lq.groupby("k").lr_enc_decay.last().max())
            v["lr_enc_peak"] = float(lq.lr_enc_decay.max())
            v["n_models"] = int(d.k.nunique())
            v["train_aug_L3D_final"] = float(d.groupby("epoch").train_L3D.mean().iloc[-1])
            summ["phase3_verdicts"][f"N{N}"] = v
        p3_lr(p3lr, QC / "lr_phase3.png")
    # ---------------- retrain vs Stage 1 baseline (test-100, hybrid; also ST-XY)
    rows = {}
    for mode in ("hybrid", "st"):
        for tta in (False, True):
            t = "tta" if tta else "notta"
            b2 = s1[(s1.model == "phase2") & (s1.tta == tta) & (s1.xy_mode == mode)]
            b3 = s1[(s1.model == "phase3") & (s1.tta == tta) & (s1.xy_mode == mode)]
            n2 = p2s[(p2s.set == "test") & (p2s.N == 286) & (p2s.tta == tta) & (p2s.xy_mode == mode)]
            cfgs = {"stage1_phase2": b2, "stage2_phase2_N286": n2, "stage1_phase3": b3}
            if have_p3:
                for N in sorted(p3s.N.unique()):
                    q = p3s[(p3s.set == "test") & (p3s.N == N) & (p3s.tta == tta) & (p3s.xy_mode == mode)]
                    if not q.empty:
                        cfgs[f"stage2_phase3_N{N}"] = q
            for name, q in cfgs.items():
                rows[f"{name}|{mode}|{t}"] = block(q, ens_of(q, []))
            pr = [("stage2_phase2_N286", "stage1_phase2"), ("stage2_phase3_N286", "stage1_phase3"),
                  ("stage2_phase3_N286", "stage2_phase2_N286"), ("stage2_phase3_N286", "stage1_phase2")]
            for a_, b_ in pr:
                if a_ in cfgs and b_ in cfgs:
                    for kind in ("single", "ens"):
                        qa, qb = cfgs[a_], cfgs[b_]
                        if kind == "ens":
                            qa, qb = ens_of(qa, []), ens_of(qb, [])
                        for m in ("E_3D", "E_XY", "E_Z"):
                            comp[f"{a_}_vs_{b_}|{mode}|{t}|{kind}|{m}"] = C.paired(per_scene_vec(qa, m, tst),
                                                                                per_scene_vec(qb, m, tst))
    summ["test100_configs"] = rows
    summ["test100_paired"] = comp
    # breakdown by number of detections / Z0 for the best config vs baseline (ens, TTA, hybrid)
    bk = {}
    t_ = C.scene_table()
    ncand = t_.n_cand
    for name, q in (("stage1_phase3", s1[(s1.model == "phase3") & s1.tta & (s1.xy_mode == "hybrid")]),
                    ("stage2_phase2_N286", p2s[(p2s.set == "test") & (p2s.N == 286) & p2s.tta & (p2s.xy_mode == "hybrid")]),
                    ("stage1_phase2", s1[(s1.model == "phase2") & s1.tta & (s1.xy_mode == "hybrid")])) + (
            (("stage2_phase3_N286", p3s[(p3s.set == "test") & (p3s.N == 286) & p3s.tta & (p3s.xy_mode == "hybrid")]),)
            if have_p3 else ()):
        e = ens_of(q, [])
        e["ncand"] = ncand.reindex(e.id).values
        e["Z0"] = e.gt_z
        e["nbin"] = pd.cut(e.ncand, [0, 15, 30, 60, 1000], labels=["<15", "15-29", "30-59", ">=60"], right=False)
        e["zbin"] = pd.qcut(e.Z0, 3, labels=["low", "mid", "high"])
        bk[name] = dict(by_n={str(k): dict(n=int(len(g)), E_3D=float(g.E_3D.mean()), dZ=float(g.dZ.mean()))
                              for k, g in e.groupby("nbin", observed=True)},
                        by_z={str(k): dict(n=int(len(g)), E_3D=float(g.E_3D.mean()), dZ=float(g.dZ.mean()))
                              for k, g in e.groupby("zbin", observed=True)},
                        zbias_mean=float(e.dZ.mean()))
    summ["breakdown_ens_tta_hybrid"] = bk
    (RES / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print_tables(summ)


def f2(x):
    return f"{x:.2f}"


def print_tables(s):
    lc = s["learning_curve"]
    print("\n## learning curve (Phase 2, hybrid, test-100)")
    print("| N | TTA | single E_3D (±sd models) [CI] | ens E_3D [CI] | single E_XY | ens E_XY | single |dZ| | ens |dZ| | per-ST-seed E_3D mean (min–max) |")
    for key in [k for k in lc]:
        b = lc[key]
        ps = b.get("per_ST_seed_E_3D")
        pss = f"{ps['mean']:.2f} ({ps['min']:.2f}–{ps['max']:.2f})" if ps else "—"
        print(f"| {key} | | {f2(b['E_3D']['single_mean'])} ± {f2(b['E_3D']['single_std_models'])} "
              f"[{f2(b['E_3D']['single_ci'][0])}, {f2(b['E_3D']['single_ci'][1])}] | {f2(b['E_3D']['ens_mean'])} "
              f"[{f2(b['E_3D']['ens_ci'][0])}, {f2(b['E_3D']['ens_ci'][1])}] | {f2(b['E_XY']['single_mean'])} | "
              f"{f2(b['E_XY']['ens_mean'])} | {f2(b['E_Z']['single_mean'])} | {f2(b['E_Z']['ens_mean'])} | {pss} |")
    print("\n## LC paired")
    for k, v in s["learning_curve_paired_E3D"].items():
        print(f"{k}: diff {v['mean_diff']:+.2f} [{v['ci_lo']:+.2f}, {v['ci_hi']:+.2f}] p={v['wilcoxon_p']:.3g} better {v['frac_a_better']:.2f}")
    print("\n## test100 configs")
    for k, b in s["test100_configs"].items():
        print(f"{k}: single {f2(b['E_3D']['single_mean'])}±{f2(b['E_3D']['single_std_models'])} ens {f2(b['E_3D']['ens_mean'])} "
              f"| XY {f2(b['E_XY']['single_mean'])}/{f2(b['E_XY']['ens_mean'])} |dZ| {f2(b['E_Z']['single_mean'])}/"
              f"{f2(b['E_Z']['ens_mean'])} zbias {b['dZ']['single_mean']:+.2f}/{b['dZ']['ens_mean']:+.2f}")
    print("\n## paired")
    for k, v in s["test100_paired"].items():
        if "|E_3D" in k:
            print(f"{k}: diff {v['mean_diff']:+.2f} [{v['ci_lo']:+.2f}, {v['ci_hi']:+.2f}] p={v['wilcoxon_p']:.3g} better {v['frac_a_better']:.2f}")
    print("\n## verdicts")
    for ph in ("phase2_verdicts", "phase3_verdicts"):
        for k, v in s.get(ph, {}).items():
            print(ph, k, json.dumps({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}, default=str))
    print("\n## breakdown")
    print(json.dumps(s["breakdown_ens_tta_hybrid"], indent=0))


if __name__ == "__main__":
    main()
