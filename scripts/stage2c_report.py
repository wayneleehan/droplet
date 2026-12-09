#!/usr/bin/env python
"""Stage 2c report: encoder per-drop metrics (old vs new encoders), Phase 2 / Phase 3 test-100 tables vs Stage 2 and
Stage 1 with paired statistics, train / val / LR curves and verdicts for every training run, and the Stage 2b
learning-curve step-confound control (Task B).

    .venv/bin/python scripts/stage2c_report.py [--part all|lc|enc]

Outputs: results/stage2c_encoder/summary.json, results/stage2c_encoder/tables.txt, results/stage2b_lc_control/
summary.json, qc/stage2c/*.png
"""
from __future__ import annotations

import argparse
import json
import pickle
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
import stage2_report as R  # noqa: E402
import stage2c_common as S  # noqa: E402
from train_micro_encoder import axial_err, full_err  # noqa: E402

RES2 = ROOT / "results/stage2_retrain"
RESB = ROOT / "results/stage2b_lc_control"
QC = S.QC
OUT_LINES = []


def out(s=""):
    print(s)
    OUT_LINES.append(s)


def f2(x):
    return f"{x:.2f}"


def cell(b, m):
    return f"{b[m]['single_mean']:.2f} / {b[m]['ens_mean']:.2f}"


def e3d_cell(b):
    d = b["E_3D"]
    return (f"{d['single_mean']:.2f} ± {d['single_std_models']:.2f} [{d['single_ci'][0]:.2f}, {d['single_ci'][1]:.2f}]",
            f"{d['ens_mean']:.2f} [{d['ens_ci'][0]:.2f}, {d['ens_ci'][1]:.2f}]")


def pfmt(p):
    return f"{p['mean_diff']:+.2f} [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}] p={p['wilcoxon_p']:.2g}"


# ============================================================================ loading of the test-100 configurations
def configs():
    """name -> (single df [k,id,...], ens df [id,...]) per tta, hybrid, test-100."""
    tst = C.test_ids()
    cfg = {}
    s1 = R.stage1_test()
    for m in ("phase2", "phase3"):
        for tta in (False, True):
            q = s1[(s1.model == m) & (s1.tta == tta) & (s1.xy_mode == "hybrid")]
            cfg[(f"S1 {'P2' if m == 'phase2' else 'P3'}", tta)] = q
    for tag, path, nm in (("S2 P2", RES2 / "phase2_per_scene_single.csv", "p2"),
                          ("S2 P3", RES2 / "phase3_per_scene_single.csv", "p3"),
                          ("S2c P2", S.RES / "phase2_per_scene_single.csv", "p2"),
                          ("S2c P3", S.RES / "phase3_per_scene_single.csv", "p3")):
        if not path.exists():
            continue
        d = pd.read_csv(path)
        d = d[(d.set == "test") & (d.N == 286) & (d.xy_mode == "hybrid")]
        for tta in (False, True):
            q = d[d.tta == tta]
            if len(q):
                cfg[(tag, tta)] = C.add_errors(q[["id", "k", "pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]])
    res = {}
    for key, q in cfg.items():
        q = q[q.id.isin(tst)]
        assert q.id.nunique() == 100, (key, q.id.nunique())
        res[key] = (q, R.ens_of(q, []))
    return res


def paired_block(A, B, tst):
    sa, ea = A
    sb, eb = B
    o = {}
    for m in ("E_3D", "E_XY", "E_Z"):
        o[f"single_{m}"] = C.paired(R.per_scene_vec(sa, m, tst), R.per_scene_vec(sb, m, tst))
        o[f"ens_{m}"] = C.paired(ea.set_index("id")[m].reindex(tst).values, eb.set_index("id")[m].reindex(tst).values)
    return o


def test_tables(summ):
    tst = C.test_ids()
    cf = configs()
    out("\n## Test-100 hybrid (single / ens), mm")
    out("| model | TTA | E_XY | |dZ| | E_3D single ± sd [CI] | E_3D ens [CI] | Z bias single / ens |")
    out("|---|---|---|---|---|---|---|")
    T = {}
    for tta in (False, True):
        for name in ("S1 P2", "S2 P2", "S2c P2", "S1 P3", "S2 P3", "S2c P3"):
            if (name, tta) not in cf:
                continue
            s, e = cf[(name, tta)]
            b = R.block(s, e)
            T[f"{name}|tta={tta}"] = b
            c1, c2 = e3d_cell(b)
            out(f"| {name} | {'yes' if tta else 'no'} | {cell(b, 'E_XY')} | {cell(b, 'E_Z')} | {c1} | {c2} | "
                f"{b['dZ']['single_mean']:+.2f} / {b['dZ']['ens_mean']:+.2f} |")
    summ["test_tables"] = T
    comps = [("S2c P2", "S2 P2"), ("S2c P2", "S1 P2"), ("S2c P3", "S2 P3"), ("S2c P3", "S1 P3"), ("S2c P3", "S2c P2"),
             ("S2c P2", "S2 P3")]
    P = {}
    out("\n## Paired differences A − B on test-100 (mean [95% bootstrap CI], Wilcoxon p)")
    for metric in ("E_3D", "E_XY", "E_Z"):
        out(f"\n**{metric}**\n")
        out("| A − B | no-TTA single | no-TTA ens | TTA single | TTA ens |")
        out("|---|---|---|---|---|")
        for A, B in comps:
            if (A, False) not in cf or (B, False) not in cf:
                continue
            row = []
            for tta in (False, True):
                pb = paired_block(cf[(A, tta)], cf[(B, tta)], tst)
                P[f"{A} - {B}|tta={tta}"] = pb
                row += [pfmt(pb[f"single_{metric}"]), pfmt(pb[f"ens_{metric}"])]
            out(f"| {A} − {B} | " + " | ".join(row) + " |")
    summ["paired"] = P


# ============================================================================ encoder metrics
def dmet(d):
    ax = axial_err(d.pred_direction_deg, d.gt_direction_deg)
    return dict(n=int(len(d)), axial_mean=float(ax.mean()), axial_median=float(np.median(ax)),
                flip_pct=float((full_err(d.pred_direction_deg, d.gt_direction_deg) > 90).mean() * 100),
                axial_lt3_pct=float((ax < 3).mean() * 100),
                alpha_mae=float(np.abs(d.pred_impact_angle_deg - d.gt_impact_angle_deg).mean()),
                W_rel_med_pct=float(np.median(np.abs(d.pred_width_mm / d.gt_width_mm - 1)) * 100),
                L_rel_med_pct=float(np.median(np.abs(d.pred_length_mm / d.gt_length_mm - 1)) * 100))


def add_err_cols(d):
    d = d.copy()
    d["ax_err"] = axial_err(d.pred_direction_deg, d.gt_direction_deg)
    d["alpha_err"] = np.abs(d.pred_impact_angle_deg - d.gt_impact_angle_deg)
    d["L_rel"] = np.abs(d.pred_length_mm / d.gt_length_mm - 1) * 100
    return d


def old_test_gtdrops():
    rows = []
    for i in C.test_ids():
        _, si = C.parse(i)
        r = pickle.load(open(C.S1_RAW / f"scene_{si:04d}.pkl", "rb"))
        g = r["gtdrops"]
        g = g[g.model == "phase2"].copy()
        g["id"], g["k"] = i, g.fold
        g["model"] = "old"
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def old_test_detdrops():
    rows = []
    for i in C.test_ids():
        _, si = C.parse(i)
        r = pickle.load(open(C.S1_RAW / f"scene_{si:04d}.pkl", "rb"))
        d = r["drops"]
        d = d[(d.model == "phase2") & d.matched].copy()
        d["id"], d["k"] = i, d.fold
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def encoder_section(summ):
    GH = pd.read_csv(S.RES / "perdrop_gt_heldout.csv.gz")
    GT = pd.read_csv(S.RES / "perdrop_gt_test.csv.gz")
    GTo = old_test_gtdrops()
    cols = ["id", "drop_id", "k", "tta", "model", "pred_direction_deg", "gt_direction_deg", "pred_impact_angle_deg",
            "gt_impact_angle_deg", "pred_width_mm", "gt_width_mm", "pred_length_mm", "gt_length_mm"]
    allg = pd.concat([GH.assign(set="heldout")[cols + ["set"]], GT.assign(set="test")[cols + ["set"]],
                      GTo.assign(set="test")[cols + ["set"]]], ignore_index=True)
    allg["batch"] = allg.id.str.split(":").str[0]
    allg = add_err_cols(allg)
    allg.to_csv(S.RES / "encoder_perdrop_gt_all.csv.gz", index=False)
    E = {}
    out("\n## Encoder per-drop metrics at GT centres (pooled over the 5 encoders; test: each drop x 5 models)")
    out("| set | scenes | TTA | encoder | n | axial mean / median (deg) | flip % | axial<3 % | alpha MAE | W rel med % | L rel med % |")
    out("|---|---|---|---|---|---|---|---|---|---|---|")
    for st in ("heldout", "test"):
        for subset in (("all",) if st == "test" else ("all", "old", "new")):
            for tta in (False, True):
                for mdl in ("old", "new"):
                    q = allg[(allg.set == st) & (allg.tta == tta) & (allg.model == mdl)]
                    if subset != "all":
                        q = q[q.batch == subset]
                    m = dmet(q)
                    E[f"{st}|{subset}|tta={tta}|{mdl}"] = m
                    out(f"| {st} | {subset} | {'yes' if tta else 'no'} | {mdl} | {m['n']} | {m['axial_mean']:.2f} / "
                        f"{m['axial_median']:.2f} | {m['flip_pct']:.2f} | {m['axial_lt3_pct']:.1f} | {m['alpha_mae']:.2f} | "
                        f"{m['W_rel_med_pct']:.2f} | {m['L_rel_med_pct']:.2f} |")
    # paired per-drop tests (per drop: mean over the encoders that predicted it)
    out("\nPaired per-drop new − old (per-drop error averaged over models; bootstrap CI over drops, Wilcoxon):")
    PD = {}
    for st in ("heldout", "test"):
        for tta in (False, True):
            q = allg[(allg.set == st) & (allg.tta == tta)]
            pv = q.groupby(["id", "drop_id", "model"])[["ax_err", "alpha_err", "L_rel"]].mean().unstack("model").dropna()
            for m in ("ax_err", "alpha_err", "L_rel"):
                p = C.paired(pv[(m, "new")].values, pv[(m, "old")].values, n=2000)
                PD[f"{st}|tta={tta}|{m}"] = p
                out(f"- {st} tta={tta} {m}: new {p['mean_a']:.3f} vs old {p['mean_b']:.3f}, diff {pfmt(p)} (n={p['n']})")
    # matched detections on test-100 (deployed path)
    DT = pd.read_csv(S.RES / "perdrop_det_test.csv.gz")
    DT = DT[DT.matched]
    DTo = old_test_detdrops()
    out("\nTest-100 matched detections (deployed path, refined centres):")
    for tta in (False, True):
        for mdl, q in (("old", DTo[DTo.tta == tta]), ("new", DT[DT.tta == tta])):
            m = dmet(q)
            E[f"test_det|tta={tta}|{mdl}"] = m
            out(f"- tta={tta} {mdl}: n {m['n']} axial {m['axial_mean']:.2f}/{m['axial_median']:.2f} flip {m['flip_pct']:.2f}% "
                f"alpha {m['alpha_mae']:.2f} L {m['L_rel_med_pct']:.2f}%")
    # per-fold held-out
    out("\nHeld-out per fold (no-TTA, GT centres): fold: old axial / new axial | old alpha / new alpha")
    for k in range(5):
        q = allg[(allg.set == "heldout") & ~allg.tta & (allg.k == k)]
        a, b = dmet(q[q.model == "old"]), dmet(q[q.model == "new"])
        E[f"heldout_fold{k}|old"], E[f"heldout_fold{k}|new"] = a, b
        out(f"- fold {k}: {a['axial_mean']:.2f} / {b['axial_mean']:.2f} | {a['alpha_mae']:.2f} / {b['alpha_mae']:.2f} (n={b['n']})")
    summ["encoder_metrics"] = E
    summ["encoder_paired"] = PD


# ============================================================================ encoder curves
def enc_curves(summ):
    V = {}
    for stg, E_ in (("A", 60), ("B", 30)):
        fig, axs = plt.subplots(1, 4, figsize=(21, 4.4))
        ys = []
        for f in range(5):
            p = S.RUNS / f"encoder/fold{f}/stage{stg}_history.json"
            if not p.exists():
                continue
            h = pd.DataFrame(json.load(open(p))["history"])
            lr = np.load(S.RUNS / f"encoder/fold{f}/stage{stg}_lr_steps.npy")
            col = plt.cm.tab10(f)
            hh = h[h.epoch > 0]
            ys += h[h.epoch >= 3][["train_loss", "val_loss"]].values.ravel().tolist()
            axs[0].plot(hh.epoch, hh.trainaug_loss, color=col, lw=0.8, ls=":", label=f"f{f} train (aug, running)" if f == 0 else None)
            axs[0].plot(h.epoch, h.train_loss, color=col, lw=1, ls="--", label=f"f{f} train subset (eval)" if f == 0 else None)
            axs[0].plot(h.epoch, h.val_loss, color=col, lw=1.4, label=f"fold {f} held-out (val)")
            axs[1].plot(h.epoch, h.train_axial_mean, color=col, ls="--", lw=1)
            axs[1].plot(h.epoch, h.val_axial_mean, color=col, lw=1.4)
            axs[2].plot(h.epoch, h.train_alpha_mae, color=col, ls="--", lw=1)
            axs[2].plot(h.epoch, h.val_alpha_mae, color=col, lw=1.4)
            axs[3].plot(np.arange(len(lr)), lr, color=col, lw=1)
            last = h.iloc[-1]
            vm = h[h.epoch > 0]
            late = vm[vm.epoch >= int(0.75 * E_)]
            V[f"stage{stg}_fold{f}"] = dict(
                train_final=float(last.train_loss), val_final=float(last.val_loss),
                ratio=float(last.val_loss - last.train_loss), val_min=float(vm.val_loss.min()),
                val_min_epoch=int(vm.loc[vm.val_loss.idxmin(), "epoch"]),
                val_final_minus_min=float(last.val_loss - vm.val_loss.min()),
                val_late_slope=float(np.polyfit(late.epoch, late.val_loss, 1)[0]),
                val_axial_final=float(last.val_axial_mean), val_axial_min=float(vm.val_axial_mean.min()),
                val_axial_min_epoch=int(vm.loc[vm.val_axial_mean.idxmin(), "epoch"]),
                train_axial_final=float(last.train_axial_mean), val_alpha_final=float(last.val_alpha_mae),
                train_alpha_final=float(last.train_alpha_mae),
                lr_peak=float(lr.max()), lr_last_step=float(lr[-1]), lr_last_over_peak=float(lr[-1] / lr.max()),
                n_steps=int(len(lr)))
        if ys:
            axs[0].set_ylim(min(ys) - 0.02, max(ys) + 0.02)
        axs[0].set_title(f"encoder stage {stg}: loss (solid held-out fold, dashed train subset, dotted train aug)")
        axs[1].set_title("axial direction error, mean (deg)")
        axs[2].set_title("impact angle MAE (deg)")
        axs[3].set_title("LR per optimizer step (backbone group)")
        axs[3].set_yscale("log")
        axs[0].legend(fontsize=6)
        for a_ in axs[:3]:
            a_.set_xlabel("epoch")
        axs[3].set_xlabel("step")
        for a_ in axs:
            a_.grid(alpha=0.3)
        fig.suptitle(f"Stage 2c encoder stage {stg} ({'Step 3A base' if stg == 'A' else 'Step 3B jitter/valid refine'}), "
                     "per-epoch monitoring on fixed 500-drop subsets", fontsize=10)
        fig.tight_layout()
        fig.savefig(QC / f"encoder_stage{stg}_curves.png", dpi=110)
        plt.close(fig)
    summ["encoder_curves"] = V
    out("\n## Encoder training curves (per fold; monitoring subsets of 500 drops)")
    out("| run | train loss | val loss | val − train | val min (ep) | final − min | late slope/ep | train / val axial | val axial min (ep) | train / val alpha | LR last/peak |")
    out("|---|---|---|---|---|---|---|---|---|---|---|")
    for k_, v in V.items():
        out(f"| {k_} | {v['train_final']:.4f} | {v['val_final']:.4f} | {v['ratio']:+.4f} | {v['val_min']:.4f} ({v['val_min_epoch']}) | "
            f"{v['val_final_minus_min']:+.4f} | {v['val_late_slope']:+.5f} | {v['train_axial_final']:.2f} / {v['val_axial_final']:.2f} | "
            f"{v['val_axial_min']:.2f} ({v['val_axial_min_epoch']}) | {v['train_alpha_final']:.2f} / {v['val_alpha_final']:.2f} | "
            f"{v['lr_last_over_peak']:.4f} |")


def phase_curves(summ):
    V = {}
    p = S.RES / "phase2_train_log.csv"
    if p.exists():
        lg = pd.read_csv(p)
        lrs = pd.read_csv(S.RES / "phase2_lr_steps.csv")
        meta = pd.read_csv(S.RES / "phase2_runs_meta.csv")
        for N in sorted(lg.N.unique()):
            R.p2_curves(lg, N, QC / f"curves_phase2_N{N}.png")
            V[f"phase2_N{N}"] = R.verdict(lg[lg.N == N], "train_eval_loss", "val_loss", "test_loss", ["lr"], [1e-3], N != 286)
            V[f"phase2_N{N}_E3D"] = R.verdict(lg[lg.N == N], "train_eval_hyb_E_3D", "val_hyb_E_3D", "test_hyb_E_3D", ["lr"], [1e-3], N != 286)
        R.p2_lr(lrs, meta, QC / "lr_phase2.png")
        V["phase2_lr_meta"] = dict(lr_last_step_max=float(meta.lr_last_step.max()), lr_after_final_max=float(meta.lr_after_final.max()),
                                   total_steps=sorted(meta.total_steps.unique().tolist()))
    p = S.RES / "phase3_train_log.csv"
    if p.exists():
        lg = pd.read_csv(p)
        lrs = pd.read_csv(S.RES / "phase3_lr_steps.csv")
        for N in sorted(lg.N.unique()):
            R.p3_curves(lg, N, QC / f"curves_phase3_N{N}.png")
            V[f"phase3_N{N}"] = R.verdict(lg[lg.N == N], "train_sub_L3D", "val_L3D", "test_L3D",
                                          ["lr_enc_decay", "lr_irls", "lr_st_decay"], [1e-5, 5e-4, 1e-4], N != 286)
            V[f"phase3_N{N}_E3D"] = R.verdict(lg[lg.N == N], "train_sub_hyb_E_3D", "val_hyb_E_3D", "test_hyb_E_3D",
                                              ["lr_enc_decay"], [1e-5], N != 286)
        R.p3_lr(lrs, QC / "lr_phase3.png")
        last = lrs.sort_values("step").groupby(["N", "k"]).tail(1)
        V["phase3_lr_last"] = {c: float(last[c].max()) for c in last.columns if c.startswith("lr_")}
        # noise rule
        nr = {}
        for q in sorted((S.RUNS / "phase3").glob("N*/k*/history.json")):
            inf = json.load(open(q))["info"]
            nr[f"N{inf['N']}_k{inf['k']}"] = inf["noise_rule"]
        V["phase3_noise_rule"] = nr
    summ["phase_curves"] = V
    out("\n## Phase 2 / 3 curve verdict numbers")
    for k_, v in V.items():
        out(f"- {k_}: " + json.dumps({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}, default=str))


# ============================================================================ Task B: LC control
def lc_section():
    summ = {}
    tst = C.test_ids()
    orig = pd.read_csv(RES2 / "phase2_per_scene_single.csv")
    orig = orig[(orig.set == "test") & (orig.xy_mode == "hybrid")]
    ctl = pd.read_csv(RESB / "per_scene_single.csv")
    ctl = ctl[ctl.set == "test"]
    om = pd.read_csv(RES2 / "phase2_runs_meta.csv")
    cm = pd.read_csv(RESB / "runs_meta.csv")
    steps_o = om.groupby("N").total_steps.first().to_dict()
    cfgs = {}
    for N in C.LC_SIZES:
        for tta in (False, True):
            q = orig[(orig.N == N) & (orig.tta == tta)]
            cfgs[(f"N{N} 600ep", tta)] = (N, int(steps_o[N]), 600, q)
    for (N, E), g in ctl.groupby(["N", "E"]):
        st = int(cm[(cm.N == N) & (cm.E == E)].total_steps.iloc[0])
        for tta in (False, True):
            cfgs[(f"N{N} {E}ep", tta)] = (N, st, E, g[g.tta == tta])
    out("\n## Task B: Phase 2 learning curve with equalised optimizer steps (test-100, hybrid)")
    out("| config | N | epochs | steps | TTA | |dZ| single / ens | E_3D single ± sd [CI] | E_3D ens [CI] |")
    out("|---|---|---|---|---|---|---|---|")
    B = {}
    order = sorted(cfgs, key=lambda x: (x[1], cfgs[x][1] != 10800, cfgs[x][0], cfgs[x][1]))
    for key in order:
        N, st, E, q = cfgs[key]
        q = q[q.id.isin(tst)]
        b = R.block(q, R.ens_of(q, []))
        B[f"{key[0]}|tta={key[1]}"] = dict(N=N, steps=st, epochs=E, **b)
        c1, c2 = e3d_cell(b)
        out(f"| {key[0]} | {N} | {E} | {st} | {'yes' if key[1] else 'no'} | {cell(b, 'E_Z')} | {c1} | {c2} |")
    summ["table"] = B
    out("\nPaired E_3D differences (A − B):")
    out("| A − B | no-TTA single | no-TTA ens | TTA single | TTA ens |")
    out("|---|---|---|---|---|")
    P = {}
    pairs = [("N286 600ep", "N77 2160ep"), ("N286 600ep", "N150 1080ep"), ("N286 600ep", "N243 675ep"),
             ("N77 2160ep", "N77 600ep"), ("N150 1080ep", "N150 600ep"), ("N243 675ep", "N243 600ep"),
             ("N286 167ep", "N77 600ep"), ("N286 167ep", "N286 600ep")]
    for A, Bn in pairs:
        if (A, False) not in cfgs or (Bn, False) not in cfgs:
            continue
        row = []
        for tta in (False, True):
            qa, qb = cfgs[(A, tta)][3], cfgs[(Bn, tta)][3]
            pb = paired_block((qa, R.ens_of(qa, [])), (qb, R.ens_of(qb, [])), tst)
            P[f"{A} - {Bn}|tta={tta}"] = pb
            row += [pfmt(pb["single_E_3D"]), pfmt(pb["ens_E_3D"])]
        out(f"| {A} − {Bn} | " + " | ".join(row) + " |")
    summ["paired"] = P
    # LC plot
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, tta in zip(axs, (False, True)):
        for lab, sel, col in (("600 epochs (Stage 2: steps grow with N)", lambda k: k.endswith("600ep"), "#1f77b4"),
                              ("equal steps = 10 800 (N=286 budget)", lambda k: k.endswith("ep") and not k.endswith("600ep")
                               and not k.startswith("N286"), "#d62728")):
            pts = []
            for key in cfgs:
                if key[1] != tta or not sel(key[0]):
                    continue
                b = B[f"{key[0]}|tta={tta}"]
                pts.append((cfgs[key][0], b["E_3D"]["single_mean"], b["E_3D"]["single_std_models"], b["E_3D"]["ens_mean"]))
            if lab.startswith("equal"):
                b = B[f"N286 600ep|tta={tta}"]
                pts.append((286, b["E_3D"]["single_mean"], b["E_3D"]["single_std_models"], b["E_3D"]["ens_mean"]))
            pts.sort()
            x = [p[0] for p in pts]
            ax.errorbar(x, [p[1] for p in pts], yerr=[p[2] for p in pts], color=col, marker="o", capsize=3, label=lab + " single")
            ax.plot(x, [p[3] for p in pts], color=col, marker="s", ls="--", label=lab + " ens")
        key = f"N286 167ep|tta={tta}"
        if key in B:
            ax.plot([286], [B[key]["E_3D"]["single_mean"]], "k^", label="N=286, 3006 steps (N=77 budget) single")
        ax.set_xlabel("N training scenes")
        ax.set_ylabel("test-100 E_3D (mm), hybrid")
        ax.set_title(f"Phase 2 learning curve, {'TTA' if tta else 'no TTA'}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(QC / "lc_control.png", dpi=110)
    plt.close(fig)
    # curves of the control runs (held-out val for N < 286)
    lg = pd.read_csv(RESB / "train_log.csv.gz")
    V = {}
    fig, axs = plt.subplots(1, 4, figsize=(21, 4.3))
    for (N, E), d in lg.groupby(["N", "E"]):
        d = d.copy()
        d["frac"] = d.epoch / E
        g = d.groupby("frac").mean(numeric_only=True)
        col = {77: "#1f77b4", 150: "#ff7f0e", 243: "#2ca02c", 286: "#d62728"}[N]
        axs[0].plot(g.index, g.train_eval_loss, color=col, ls="--", lw=1)
        axs[0].plot(g.index, g.val_loss, color=col, lw=1.4, label=f"N={N} E={E} val{' (in train)' if N == 286 else ''}")
        axs[1].plot(g.index, g.train_eval_hyb_E_3D, color=col, ls="--", lw=1)
        axs[1].plot(g.index, g.val_hyb_E_3D, color=col, lw=1.4)
        axs[2].plot(g.index, g.test_hyb_E_3D, color=col, lw=1.2, ls=":", label=f"N={N} E={E}")
        axs[3].plot(g.index, g.lr, color=col, lw=1)
        V[f"N{N}_E{E}"] = R.verdict(d, "train_eval_loss", "val_loss", "test_loss", ["lr"], [1e-3], N != 286)
        V[f"N{N}_E{E}_E3D"] = R.verdict(d, "train_eval_hyb_E_3D", "val_hyb_E_3D", "test_hyb_E_3D", ["lr"], [1e-3], N != 286)
    axs[0].set_yscale("log")
    axs[0].set_title("loss: solid internal val, dashed train (un-aug)")
    axs[1].set_title("hybrid E_3D: solid val, dashed train")
    axs[2].set_title("test-100 E_3D (MONITOR ONLY)")
    axs[3].set_title("LR at epoch end")
    axs[3].set_yscale("log")
    axs[0].legend(fontsize=7)
    axs[2].legend(fontsize=7)
    for a_ in axs:
        a_.set_xlabel("fraction of training")
        a_.grid(alpha=0.3)
    fig.suptitle("Stage 2b equal-step control runs (mean over 15 runs)", fontsize=10)
    fig.tight_layout()
    fig.savefig(QC / "lc_control_curves.png", dpi=110)
    plt.close(fig)
    summ["curves"] = V
    summ["runs_meta"] = dict(lr_last_step_max=float(cm.lr_last_step.max()), lr_after_final_max=float(cm.lr_after_final.max()),
                             steps=cm.groupby(["N", "E"]).total_steps.first().reset_index().values.tolist(),
                             n_runs=int(len(cm)))
    out("\nControl-run curve verdicts:")
    for k_, v in V.items():
        out(f"- {k_}: " + json.dumps({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}, default=str))
    out(f"- runs meta: {summ['runs_meta']}")
    RESB.mkdir(parents=True, exist_ok=True)
    json.dump(summ, open(RESB / "summary.json", "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "lc", "enc"])
    a = ap.parse_args()
    QC.mkdir(parents=True, exist_ok=True)
    if a.part in ("all", "lc"):
        lc_section()
        (RESB / "tables.txt").write_text("\n".join(OUT_LINES))
    if a.part in ("all", "enc"):
        OUT_LINES.clear()
        summ = {}
        encoder_section(summ)
        enc_curves(summ)
        test_tables(summ)
        phase_curves(summ)
        json.dump(summ, open(S.RES / "summary.json", "w"), indent=1, default=float)
        (S.RES / "tables.txt").write_text("\n".join(OUT_LINES))


if __name__ == "__main__":
    main()
