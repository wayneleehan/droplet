#!/usr/bin/env python
"""Stage 3 report: learning curve (N = 286 / 424 / 561) on test-100 and testB-100, train-vs-val curves and overfitting /
LR checks for encoders, Phase 2 and Phase 3, and the paired primary comparisons (Stage 3 vs Stage 2d) with Holm.

Model sets (Phase 3, hybrid, final epoch):
  N=286  Stage 2d (frozen; predictions from results/stage3/stepA/raw): seed-0 5-model set = Stage 2c k0/1/2/4 + 2d s0 k3,
         15-model = seeds 0-2.  Stage 2c 5-model (k3 noise ON) as reference.
  N=424  runs/stage3/phase3_E424/s0/N424/k0-4 (own encoders N424, Phase 2 N424)
  N=561  runs/stage3/phase3_E561/s{0,1,2}/N561/k0-4 (encoders N561, Phase 2 N561)
  diag   runs/stage3/phase3_E561/s0/N477/k{0,3} (internal val held out)
Pre-specified primary comparisons (Holm over 4): Stage 3 15-ens vs Stage 2d 15-ens on test-100 and testB-100, with and
without TTA.  Secondary (Holm over their own family): learning-curve steps for the seed-0 5-model ensembles (TTA).

    .venv/bin/python scripts/stage3_report.py
"""
from __future__ import annotations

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
import stage3_common as S3  # noqa: E402
import stage3_stepA as SA  # noqa: E402

S3.install(patch_s=False)
RES, QC = S3.RES, S3.QC
TB = set(C.sid("dec", i) for i in json.loads(S3.DEC_SPLIT.read_text())["testB"])
T1 = set(C.test_ids(C.scene_table())) - TB
LINES, SUMM = [], {}


def out(s=""):
    print(s)
    LINES.append(s)


def pf(p):
    return f"{p['mean_diff']:+.2f} [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}] p={p['wilcoxon_p']:.2g}"


# ============================================================================ predictions
def frame(df, name, tta):
    q = df[["id", "gt_x", "gt_y", "gt_z"]].copy()
    q["pred_x"], q["pred_y"], q["pred_z"] = df.hyb_x, df.hyb_y, df.hyb_z
    q["model"], q["tta"] = name, tta
    return q


def load_all():
    rows = []
    for name in SA.models():                                    # N = 286 frozen models (Step A raw)
        ev = pickle.load(open(SA.OUT / "raw" / f"{name}.pkl", "rb"))
        for tta, df in ev.items():
            rows.append(frame(df[df.id.isin(T1 | TB)], f"N286_{name}", tta))
    for enc, N, seeds in (("561", 561, (0, 1, 2)), ("424", 424, (0,)), ("561", 477, (0,))):
        for s in seeds:
            for k in range(5):
                p = S3.RUNS / f"phase3_E{enc}/s{s}/N{N}/k{k}/result.pkl"
                if p.exists():
                    ev = pickle.load(open(p, "rb"))["eval"]
                    rows.append(frame(ev["test"], f"N{N}_s{s}_k{k}", False))
                    rows.append(frame(ev["test_tta"], f"N{N}_s{s}_k{k}", True))
    sp = C.add_errors(pd.concat(rows, ignore_index=True))
    sp["set"] = np.where(sp.id.isin(TB), "testB", "test100")
    return sp


SETS = {
    "N286_ens5_s0": [f"N286_s2c_k{k}" for k in (0, 1, 2, 4)] + ["N286_s2d_s0_k3"],
    "N286_ens15": [f"N286_{m}" for m in SA.S2D],
    "N286_s2c_ens5": [f"N286_{m}" for m in SA.S2C],
    "N424_ens5_s0": [f"N424_s0_k{k}" for k in range(5)],
    "N561_ens5_s0": [f"N561_s0_k{k}" for k in range(5)],
    "N561_ens15": [f"N561_s{s}_k{k}" for s in range(3) for k in range(5)],
}


def ens(sp, members, tta):
    q = sp[sp.model.isin(members) & (sp.tta == tta)]
    if q.model.nunique() < len(members):
        return None
    e = q.groupby("id", as_index=False).agg(pred_x=("pred_x", "mean"), pred_y=("pred_y", "mean"), pred_z=("pred_z", "mean"),
                                           gt_x=("gt_x", "first"), gt_y=("gt_y", "first"), gt_z=("gt_z", "first"))
    e = C.add_errors(e)
    e["set"] = np.where(e.id.isin(TB), "testB", "test100")
    return e.set_index("id")


def single_mean(sp, members, tta):
    q = sp[sp.model.isin(members) & (sp.tta == tta)]
    if q.model.nunique() < len(members):
        return None, None
    ps = q.groupby("id")[["E_3D", "E_XY", "E_Z", "dZ"]].mean()
    ps["set"] = np.where(ps.index.isin(TB), "testB", "test100")
    per_model = q.groupby(["model", "set"]).E_3D.mean().unstack()
    return ps, per_model


def m(e, st):
    q = e if st == "both" else e[e.set == st]
    lo, hi = C.bootstrap_mean_ci(q.E_3D)
    return dict(n=len(q), E_3D=float(q.E_3D.mean()), ci=[lo, hi], med=float(q.E_3D.median()), E_XY=float(q.E_XY.mean()),
                absdZ=float(q.E_Z.mean()), zbias=float(q.dZ.mean()))


def fm(d):
    return f"{d['E_3D']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}] (med {d['med']:.2f}; XY {d['E_XY']:.2f} |dZ| {d['absdZ']:.2f} bias {d['zbias']:+.2f})"


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


# ============================================================================ learning curve + paired
def results(sp):
    E, Sg = {}, {}
    out("## Test-set results (Phase 3, hybrid; E_3D mean [10k bootstrap CI]; mm)")
    for tta in (False, True):
        out(f"\n### {'4-rot TTA' if tta else 'no TTA'}")
        for nm, mem in SETS.items():
            e = ens(sp, mem, tta)
            if e is None:
                out(f"{nm}: missing members")
                continue
            E[(nm, tta)] = e
            for st in ("test100", "testB", "both"):
                SUMM[f"{nm}_{'tta' if tta else 'notta'}_{st}"] = m(e, st)
            out(f"{nm:15s} test-100 {fm(m(e, 'test100'))}")
            out(f"{'':15s} testB    {fm(m(e, 'testB'))}")
        for nm in ("N286_ens5_s0", "N286_ens15", "N424_ens5_s0", "N561_ens5_s0", "N561_ens15"):
            ps, pm = single_mean(sp, SETS[nm], tta)
            if ps is None:
                continue
            Sg[(nm, tta)] = ps
            for st in ("test100", "testB"):
                q = ps[ps.set == st]
                lo, hi = C.bootstrap_mean_ci(q.E_3D)
                SUMM[f"{nm}_single_{'tta' if tta else 'notta'}_{st}"] = dict(E_3D=float(q.E_3D.mean()), ci=[lo, hi],
                                                                             sd_models=float(pm[st].std()), range=[float(pm[st].min()), float(pm[st].max())])
            out(f"{nm + ' single':22s} test-100 {ps[ps.set == 'test100'].E_3D.mean():.2f} "
                f"(sd {pm['test100'].std():.2f}) | testB {ps[ps.set == 'testB'].E_3D.mean():.2f} (sd {pm['testB'].std():.2f})")
    # learning curve, seed-0 5-model ensembles and mean single
    out("\n## Learning curve (seed-0 5-model ensemble; mean single model in brackets)")
    out("| N | TTA | test-100 ens | testB-100 ens | both (200) ens | test-100 single | testB single |")
    out("|---|---|---|---|---|---|---|")
    lc = []
    for tta in (False, True):
        for N in (286, 424, 561):
            nm = f"N{N}_ens5_s0"
            if (nm, tta) not in E:
                continue
            e, ps = E[(nm, tta)], Sg.get((nm, tta))
            r = dict(N=N, tta=tta, **{f"ens_{st}": m(e, st)["E_3D"] for st in ("test100", "testB", "both")},
                     **{f"ci_{st}": m(e, st)["ci"] for st in ("test100", "testB")},
                     **({f"single_{st}": float(ps[ps.set == st].E_3D.mean()) for st in ("test100", "testB")} if ps is not None else {}))
            lc.append(r)
            out(f"| {N} | {'yes' if tta else 'no'} | {r['ens_test100']:.2f} [{r['ci_test100'][0]:.2f}, {r['ci_test100'][1]:.2f}] | "
                f"{r['ens_testB']:.2f} [{r['ci_testB'][0]:.2f}, {r['ci_testB'][1]:.2f}] | {r['ens_both']:.2f} | "
                f"{r.get('single_test100', np.nan):.2f} | {r.get('single_testB', np.nan):.2f} |")
    pd.DataFrame(lc).to_csv(RES / "learning_curve.csv", index=False)
    SUMM["learning_curve"] = lc
    # paired LC steps (secondary family, Holm)
    out("\n### Learning-curve steps, paired (A - B), seed-0 5-model ensemble, Wilcoxon; Holm over this family")
    fam = []
    for tta in (True, False):
        for a_, b_ in ((424, 286), (561, 424), (561, 286)):
            ka, kb = (f"N{a_}_ens5_s0", tta), (f"N{b_}_ens5_s0", tta)
            if ka not in E or kb not in E:
                continue
            for st in ("test100", "testB", "both"):
                A = E[ka] if st == "both" else E[ka][E[ka].set == st]
                B = E[kb].loc[A.index]
                fam.append((f"N{a_}-N{b_} {'TTA' if tta else 'noTTA'} {st}", C.paired(A.E_3D.values, B.E_3D.values)))
    adj = holm([p["wilcoxon_p"] for _, p in fam]) if fam else []
    for (lab, p), pa in zip(fam, adj):
        p["holm_p"] = float(pa)
        SUMM[f"lc_paired {lab}"] = p
        out(f"  {lab:28s} {pf(p)} holm={pa:.2g}")
    # primary comparisons
    out("\n## Primary comparisons: Stage 3 (N=561) 15-ens vs Stage 2d (N=286) 15-ens, paired A - B, Holm over 4")
    prim = []
    for tta in (True, False):
        for st in ("test100", "testB"):
            ka, kb = ("N561_ens15", tta), ("N286_ens15", tta)
            if ka not in E:
                continue
            A = E[ka][E[ka].set == st]
            B = E[kb].loc[A.index]
            prim.append((f"{st} {'TTA' if tta else 'noTTA'}", C.paired(A.E_3D.values, B.E_3D.values)))
    adj = holm([p["wilcoxon_p"] for _, p in prim]) if prim else []
    for (lab, p), pa in zip(prim, adj):
        p["holm_p"] = float(pa)
        SUMM[f"primary {lab}"] = p
        out(f"  {lab:14s} {pf(p)} holm={pa:.2g}  (A {p['mean_a']:.2f} vs B {p['mean_b']:.2f}; A better on {100 * p['frac_a_better']:.0f} %)")
    out("\n### Other paired (not in the Holm family)")
    for tta in (True, False):
        for st in ("test100", "testB"):
            for ka, kb, lab in ((("N561_ens5_s0", tta), ("N286_ens5_s0", tta), "S3 5-ens s0 - S2d 5-ens s0"),
                                (("N561_ens15", tta), ("N561_ens5_s0", tta), "S3 15-ens - S3 5-ens s0")):
                if ka in E and kb in E:
                    A = E[ka][E[ka].set == st]
                    p = C.paired(A.E_3D.values, E[kb].loc[A.index].E_3D.values)
                    out(f"  {lab:28s} {st:8s} {'TTA' if tta else 'noTTA':6s} {pf(p)}")
            ka, kb = ("N561_ens15", tta), ("N286_ens15", tta)
            if ka in Sg and kb in Sg:
                A = Sg[ka][Sg[ka].set == st]
                p = C.paired(A.E_3D.values, Sg[kb].loc[A.index].E_3D.values)
                SUMM[f"single paired {st} {'TTA' if tta else 'noTTA'}"] = p
                out(f"  {'S3 - S2d mean single (15)':28s} {st:8s} {'TTA' if tta else 'noTTA':6s} {pf(p)}")
        if ("N561_ens15", tta) in E:
            A, B = E[("N561_ens15", tta)], E[("N561_ens15", not tta)]
            for st in ("test100", "testB"):
                q = A[A.set == st]
                p = C.paired(q.E_3D.values, B.loc[q.index].E_3D.values)
                out(f"  {'S3 15-ens TTA vs no-TTA':28s} {st:8s} {'(A=' + ('TTA' if tta else 'noTTA') + ')':6s} {pf(p)}")
    for (nm, tta), e in E.items():
        e.assign(tta=tta, config=nm).to_csv(RES / f"ens_{nm}_{'tta' if tta else 'notta'}.csv")
    return E, lc


def plot_lc(lc):
    if not lc:
        return
    d = pd.DataFrame(lc)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for j, tta in enumerate((False, True)):
        q = d[d.tta == tta]
        for st, c in (("test100", "C0"), ("testB", "C1")):
            ax[j].errorbar(q.N, q[f"ens_{st}"], yerr=np.array([[r[f"ens_{st}"] - r[f"ci_{st}"][0], r[f"ci_{st}"][1] - r[f"ens_{st}"]]
                                                                for _, r in q.iterrows()]).T, marker="o", color=c, capsize=3,
                           label=f"{st} 5-ens (seed 0)")
            if f"single_{st}" in q:
                ax[j].plot(q.N, q[f"single_{st}"], "--", marker="s", color=c, alpha=0.6, label=f"{st} mean single")
        for st, c in (("test100", "C0"), ("testB", "C1")):
            for N, nm in ((286, "N286_ens15"), (561, "N561_ens15")):
                k = f"{nm}_{'tta' if tta else 'notta'}_{st}"
                if k in SUMM:
                    ax[j].plot([N], [SUMM[k]["E_3D"]], "*", color=c, ms=12)
        ax[j].set_xlabel("training scenes N (full stack retrained)")
        ax[j].set_ylabel("E_3D (mm)")
        ax[j].set_title(f"Phase 3 learning curve, {'4-rot TTA' if tta else 'no TTA'} (stars: 15-ens)")
        ax[j].set_xticks([286, 424, 561])
        ax[j].grid(alpha=0.3)
        ax[j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(QC / "learning_curve.png", dpi=110)
    plt.close(fig)


# ============================================================================ curves / overfitting / LR
def enc_curves():
    out("\n## Encoders (5-fold, held-out fold = honest val): train(eval) vs val loss, val axial")
    out("| set | fold | stage | train loss ep1 -> final | val loss min (ep) -> final | val axial min -> final | LR first / peak / last |")
    out("|---|---|---|---|---|---|---|")
    rows = []
    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    for N, ls in (("561", "-"), ("424", ":")):
        for f in range(5):
            d = S3.RUNS / f"encoder_N{N}/fold{f}"
            for j, st in enumerate(("A", "B")):
                p = d / f"stage{st}_history.json"
                if not p.exists():
                    continue
                h = pd.DataFrame(json.load(open(p))["history"])
                lr = np.load(d / f"stage{st}_lr_steps.npy")
                h1 = h[h.epoch > 0]
                vmin = h1.val_loss.idxmin()
                r = dict(N=N, fold=f, stage=st, train_first=h1.train_loss.iloc[0], train_final=h1.train_loss.iloc[-1],
                         trainaug_final=h1.trainaug_loss.iloc[-1], val_min=h1.val_loss.min(), val_min_ep=int(h.epoch[vmin]),
                         val_final=h1.val_loss.iloc[-1], ax_min=h1.val_axial_mean.min(), ax_final=h1.val_axial_mean.iloc[-1],
                         gap_final=h1.val_loss.iloc[-1] - h1.train_loss.iloc[-1], lr_first=float(lr[0]), lr_peak=float(lr.max()),
                         lr_last=float(lr[-1]), epochs=int(h.epoch.max()))
                r["overfit_loss"] = bool(r["val_final"] - r["val_min"] > 0.01 and r["train_final"] < r["train_first"])
                rows.append(r)
                out(f"| N{N} | {f} | {st} | {r['train_first']:.4f} -> {r['train_final']:.4f} | {r['val_min']:.4f} ({r['val_min_ep']}/{r['epochs']}) -> "
                    f"{r['val_final']:.4f} | {r['ax_min']:.3f} -> {r['ax_final']:.3f} | {r['lr_first']:.1e} / {r['lr_peak']:.1e} / {r['lr_last']:.1e} |")
                ax[j, 0].plot(h1.epoch, h1.train_loss, ls, color=f"C{f}", alpha=0.8)
                ax[j, 0].plot(h1.epoch, h1.val_loss, ls, color=f"C{f}", alpha=0.4, lw=2.5)
                ax[j, 1].plot(h1.epoch, h1.val_axial_mean, ls, color=f"C{f}")
                ax[j, 1].plot(h1.epoch, h1.train_axial_mean, ls, color=f"C{f}", alpha=0.3)
                ax[j, 2].plot(np.linspace(0, 1, len(lr)), lr, ls, color=f"C{f}")
                ax[j, 0].set_title(f"stage {st}: train(eval) thin / held-out val thick (solid N561, dotted N424)", fontsize=8)
                ax[j, 1].set_title(f"stage {st}: val axial (deg) dark, train light", fontsize=8)
                ax[j, 2].set_title(f"stage {st}: LR per step (group 0)", fontsize=8)
                ax[j, 2].set_yscale("log")
    fig.tight_layout()
    fig.savefig(QC / "encoder_curves.png", dpi=100)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(RES / "encoder_curve_summary.csv", index=False)
    SUMM["encoder_curves"] = rows
    if rows:
        d = pd.DataFrame(rows)
        out(f"\nencoder flags: val-loss overfit (final > min + 0.01 while train falls) in {int(d.overfit_loss.sum())}/{len(d)} runs; "
            f"val minimum within last 3 epochs in {int((d.epochs - d.val_min_ep <= 3).sum())}/{len(d)}; "
            f"last LR / peak LR = {np.median(d.lr_last / d.lr_peak):.3f} (recipe floor 0.01)")


def p2_curves():
    out("\n## Phase 2 STs: train(eval) vs val loss (normalised SmoothL1) and val hybrid E_3D per epoch")
    rows = []
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for enc, sizes in (("561", (477, 561)), ("424", (424,))):
        p = RES / f"phase2_E{enc}" / "phase2_train_log.csv"
        if not p.exists():
            continue
        h = pd.read_csv(p)
        meta = pd.read_csv(RES / f"phase2_E{enc}" / "phase2_runs_meta.csv")
        for N in sizes:
            q = h[h.N == N]
            if q.empty:
                continue
            for (k, s), g in q.groupby(["k", "seed"]):
                g = g[g.epoch > 0]
                r = dict(enc=enc, N=N, k=k, seed=s, val_held_out=N == 477, train_first=g.train_eval_loss.iloc[0],
                         train_final=g.train_eval_loss.iloc[-1], val_loss_min=g.val_loss.min(),
                         val_loss_min_ep=int(g.epoch[g.val_loss.idxmin()]), val_loss_final=g.val_loss.iloc[-1],
                         valE_min=g.val_hyb_E_3D.min(), valE_min_ep=int(g.epoch[g.val_hyb_E_3D.idxmin()]),
                         valE_final=g.val_hyb_E_3D.iloc[-1], testE_final=g.test_hyb_E_3D.iloc[-1])
                rows.append(r)
            g = q.groupby("epoch")[["train_eval_loss", "val_loss", "val_hyb_E_3D", "test_hyb_E_3D"]].mean()
            lab = f"E{enc} N{N}{' (val held out)' if N == 477 else ' (val in train)'}"
            ax[0].plot(g.index, g.train_eval_loss, label=f"{lab} train")
            ax[0].plot(g.index, g.val_loss, "--", label=f"{lab} val")
            ax[1].plot(g.index, g.val_hyb_E_3D, label=lab)
            ax[2].plot(g.index, g.test_hyb_E_3D, label=lab)
            mm = meta[meta.N == N]
            out(f"E{enc} N{N}: {len(mm)} runs, LR first {mm.lr_first.median():.1e}, last step {mm.lr_last_step.max():.1e}, "
                f"after final {mm.lr_after_final.max():.1e}")
            lr = pd.read_csv(RES / f"phase2_E{enc}" / "phase2_lr_steps.csv")
            l1 = lr[(lr.N == N) & (lr.k == 0) & (lr.seed == 0)]
            ax[3].plot(l1.frac, l1.lr, label=lab)
    for a_, t in zip(ax, ("loss (mean of 15 STs; solid train(eval), dashed val)", "val hybrid E_3D (per ST, mean)",
                          "test-100+testB monitoring E_3D (per ST)", "LR per step (k0 s0)")):
        a_.set_title(t, fontsize=8)
        a_.legend(fontsize=6)
        a_.grid(alpha=0.3)
    ax[0].set_yscale("log")
    fig.tight_layout()
    fig.savefig(QC / "phase2_curves.png", dpi=100)
    plt.close(fig)
    if rows:
        d = pd.DataFrame(rows)
        d.to_csv(RES / "phase2_curve_summary.csv", index=False)
        for (enc, N), g in d.groupby(["enc", "N"]):
            out(f"  E{enc} N{N}: train(eval) loss {g.train_first.mean():.4f} -> {g.train_final.mean():.4f}; val loss min ep "
                f"{int(g.val_loss_min_ep.median())} (range {g.val_loss_min_ep.min()}-{g.val_loss_min_ep.max()}), final - min "
                f"{(g.val_loss_final - g.val_loss_min).mean():+.4f}; val E_3D min ep {int(g.valE_min_ep.median())}, final - min "
                f"{(g.valE_final - g.valE_min).mean():+.3f} mm (max {(g.valE_final - g.valE_min).max():+.3f}); val/train loss ratio "
                f"{(g.val_loss_final / g.train_final).mean():.1f}")
        SUMM["phase2_curves"] = d.groupby(["enc", "N"]).mean(numeric_only=True).reset_index().to_dict("records")


def p3_curves():
    out("\n## Phase 3: per-epoch train (augmented) / train_sub / val / test-monitor, LR per step")
    out("| run | val | train L3D ep1 -> 12 | train_sub L3D min -> final | val L3D min (ep) -> final | val E_3D min (ep) -> final | test(mon) E_3D final | noise | LR peak step / last |")
    out("|---|---|---|---|---|---|---|---|---|")
    rows = []
    fig, ax = plt.subplots(1, 4, figsize=(19, 4))
    for p in sorted(S3.RUNS.glob("phase3_E*/s*/N*/k*/result.pkl")):
        r = pickle.load(open(p, "rb"))
        h = pd.DataFrame(r["history"])
        info = r["info"]
        name = f"{p.parts[-5][7:]} {p.parts[-4]} {p.parts[-3]} {p.parts[-2]}"
        h1 = h[h.epoch > 0]
        L = np.asarray(r["lr_steps"])
        vi = h.val_L3D.idxmin()
        ei = h.val_hyb_E_3D.idxmin()
        held = info["N"] == 477 or (info["N"] == 424 and False)
        row = dict(run=name, N=info["N"], val_held_out=held, train_first=h1.train_L3D.iloc[0], train_final=h1.train_L3D.iloc[-1],
                   tsub_min=h.train_sub_L3D.min(), tsub_final=h.train_sub_L3D.iloc[-1], val_min=h.val_L3D.min(),
                   val_min_ep=int(h.epoch[vi]), val_final=h.val_L3D.iloc[-1], valE_min=h.val_hyb_E_3D.min(),
                   valE_min_ep=int(h.epoch[ei]), valE_final=h.val_hyb_E_3D.iloc[-1], test_final=h.test_hyb_E_3D.iloc[-1],
                   noise=info["noise_rule"]["triggered"], axial0=info["noise_rule"]["train_axial_mean_deg"],
                   thr=info["noise_rule"]["threshold_deg"], lr_peak_step=int(L[np.argmax(L[:, 1]), 0]), lr_last=float(L[-1, 1:].max()),
                   lr_after=float(max(h1.iloc[-1][c] for c in h1.columns if c.startswith("lr_"))), steps=int(L[-1, 0]) + 1)
        rows.append(row)
        out(f"| {name} | {'held out' if held else 'in train'} | {row['train_first']:.2f} -> {row['train_final']:.2f} | {row['tsub_min']:.2f} -> "
            f"{row['tsub_final']:.2f} | {row['val_min']:.2f} ({row['val_min_ep']}) -> {row['val_final']:.2f} | {row['valE_min']:.2f} "
            f"({row['valE_min_ep']}) -> {row['valE_final']:.2f} | {row['test_final']:.2f} | {'ON' if row['noise'] else 'OFF'} "
            f"({row['axial0']:.2f}/{row['thr']:.2f}) | {row['lr_peak_step']}/{row['steps']}, {row['lr_last']:.0e} |")
        c = {477: "C3", 561: "C0", 424: "C2"}[info["N"]]
        ax[0].plot(h1.epoch, h1.train_L3D, color=c, alpha=0.5)
        ax[0].plot(h.epoch, h.val_L3D, "--", color=c, alpha=0.5)
        ax[1].plot(h.epoch, h.val_hyb_E_3D, color=c, alpha=0.6, lw=2.5 if held else 1)
        ax[2].plot(h.epoch, h.test_hyb_E_3D, color=c, alpha=0.5)
        ax[3].plot(L[:, 0] / max(1, L[-1, 0]), L[:, 1], color=c, alpha=0.5)
    for a_, t in zip(ax, ("L3D: train (aug, solid) / val (dashed); blue N561, green N424, red N477 held-out",
                          "val hybrid E_3D (thick = held out, N477)", "test-100+testB monitoring E_3D", "LR per step (encoder group)")):
        a_.set_title(t, fontsize=8)
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(QC / "phase3_curves.png", dpi=100)
    plt.close(fig)
    if rows:
        d = pd.DataFrame(rows)
        d.to_csv(RES / "phase3_curve_summary.csv", index=False)
        SUMM["phase3_curves"] = rows
        for held in (True, False):
            g = d[d.val_held_out == held]
            if len(g):
                out(f"  {'held-out (N477)' if held else 'val in train'}: {len(g)} runs, val E_3D final - min mean {(g.valE_final - g.valE_min).mean():+.3f} "
                    f"(max {(g.valE_final - g.valE_min).max():+.3f}); val L3D final - min {(g.val_final - g.val_min).mean():+.3f}; "
                    f"train L3D {g.train_first.mean():.2f} -> {g.train_final.mean():.2f}; noise ON in {int(g.noise.sum())}; "
                    f"max last-step LR {g.lr_last.max():.1e}, after final {g.lr_after.max():.1e}")


def main():
    sp = load_all()
    sp.to_csv(RES / "phase3_per_scene_single.csv.gz", index=False)
    E, lc = results(sp)
    plot_lc(lc)
    enc_curves()
    p2_curves()
    p3_curves()
    (RES / "summary.json").write_text(json.dumps(SUMM, indent=1, default=float))
    (RES / "tables.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
