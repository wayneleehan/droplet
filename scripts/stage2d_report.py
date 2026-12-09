#!/usr/bin/env python
"""Stage 2d -- report: Task A (Phase 2 stacking candidates) + Task B (Phase 3 multi-seed) tables, Z-offset check,
paired test-100 comparisons vs Stage 2c, overfitting / LR figures.

Phase 3 model set (N = 286, final epoch, seeds 0..2 per k):
  seed 0 = runs/stage2d/phase3/s0/N286/k{k} if present (re-run under the Stage 2d rule / init), else Stage 2c
           runs/stage2c/phase3/N286/k{k};  seeds 1, 2 = runs/stage2d/phase3/s{1,2}/N286/k{k}.
Z offset: constant = mean signed val dZ of the N = 243 Phase 3 diagnostics trained with the adopted rule / init
(internal val held out), no test data involved.

Outputs: results/stage2d/{phase3_per_scene_single.csv, phase3_per_scene_ensemble.csv, tables.txt, summary.json},
qc/stage2d/*.png.

    .venv/bin/python scripts/stage2d_report.py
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
import stage2_report as R  # noqa: E402

RES = ROOT / "results/stage2d"
QC = ROOT / "qc/stage2d"
P3D = ROOT / "runs/stage2d/phase3"
P3C = ROOT / "runs/stage2c/phase3"
P2D = ROOT / "runs/stage2d/phase2"
CFG = json.loads((RES / "decisions.json").read_text()) if (RES / "decisions.json").exists() else {}
LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


def pf(p):
    return f"{p['mean_diff']:+.2f} [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}] p={p['wilcoxon_p']:.2g}"


# ============================================================================ Phase 3 loading
def p3_paths():
    paths = {}
    for k in range(5):
        p0 = P3D / "s0" / "N286" / f"k{k}" / "result.pkl"
        paths[(k, 0)] = p0 if p0.exists() else P3C / "N286" / f"k{k}" / "result.pkl"
        for s in (1, 2):
            p = P3D / f"s{s}" / "N286" / f"k{k}" / "result.pkl"
            if p.exists():
                paths[(k, s)] = p
    return paths


def frame_of(r, k, seed, src):
    rows = []
    for nm, df in r["eval"].items():
        q = df[["id", "gt_x", "gt_y", "gt_z"]].copy()
        q["pred_x"], q["pred_y"], q["pred_z"] = df.hyb_x, df.hyb_y, df.hyb_z
        q["set"] = "test" if nm.startswith("test") else "val"
        q["tta"], q["k"], q["seed"], q["src"] = nm.endswith("tta"), k, seed, src
        q["noise"] = bool(r["info"]["noise_rule"]["triggered"])
        rows.append(q)
    return pd.concat(rows, ignore_index=True)


def load_p3():
    fr, infos = [], {}
    for (k, s), p in p3_paths().items():
        r = pickle.load(open(p, "rb"))
        src = "stage2c" if "stage2c" in str(p) else "stage2d"
        fr.append(frame_of(r, k, s, src))
        infos[(k, s)] = dict(path=str(p), noise=r["info"]["noise_rule"], init=r["info"]["init"], hist=r["history"],
                             lr=r["lr_steps"], groups=r["lr_groups"])
    # Stage 2c reference = original seed-0 models
    ref = [frame_of(pickle.load(open(P3C / "N286" / f"k{k}" / "result.pkl", "rb")), k, 0, "stage2c") for k in range(5)]
    return C.add_errors(pd.concat(fr, ignore_index=True)), C.add_errors(pd.concat(ref, ignore_index=True)), infos


def ens(df, keys=("id",)):
    g = df.groupby(list(keys), as_index=False)[["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].mean()
    return C.add_errors(g)


def summ_row(name, single, e, model_key):
    pm = single.groupby(model_key)["E_3D"].mean()
    ps = single.groupby("id")["E_3D"].mean()
    return dict(model=name, n_models=int(pm.size), E_XY=f"{single.groupby(model_key).E_XY.mean().mean():.2f} / {e.E_XY.mean():.2f}",
                absdZ=f"{single.groupby(model_key).E_Z.mean().mean():.2f} / {e.E_Z.mean():.2f}",
                single=f"{pm.mean():.2f} ± {pm.std(ddof=1) if pm.size > 1 else 0:.2f} [{C.bootstrap_mean_ci(ps.values)[0]:.2f}, {C.bootstrap_mean_ci(ps.values)[1]:.2f}]",
                single_range=f"{pm.min():.2f}–{pm.max():.2f}",
                ens=f"{e.E_3D.mean():.2f} [{C.bootstrap_mean_ci(e.E_3D.values)[0]:.2f}, {C.bootstrap_mean_ci(e.E_3D.values)[1]:.2f}]",
                zbias_single=f"{single.dZ.mean():+.2f}", zbias_ens=f"{e.dZ.mean():+.2f}")


def md_table(rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    out("| " + " | ".join(cols) + " |")
    out("|" + "---|" * len(cols))
    for r in rows:
        out("| " + " | ".join(str(r[c]) for c in cols) + " |")


# ============================================================================ Task A
def task_a(summary):
    out("## Task A -- Phase 2 stacking candidates (internal val, N = 243, hybrid; single = per-k 3-seed model)")
    v = pd.read_csv(RES / "phase2_val_candidates.csv")
    out(v.round(3).to_string(index=False))
    summary["taskA_val"] = v.to_dict("records")
    win = CFG.get("taskA_winner")
    if not win:
        return
    s = pd.read_csv(RES / "phase2_per_scene_single.csv")
    tst = C.test_ids()
    rows, blocks = [], {}
    for cand in ("base", win):
        for tta in (False, True):
            q = s[(s.cand == cand) & (s.N == 286) & (s.set == "test") & (s.tta == tta) & (s.xy_mode == "hybrid")]
            if q.empty:
                continue
            e = ens(q)
            blocks[(cand, tta)] = (q, e)
            rows.append(dict(**summ_row(f"P2 {cand} {'TTA' if tta else 'no-TTA'}", q, e, "k")))
    out(f"\n### Task A winner ({win}) retrained at N = 286 vs Stage 2c P2 (base) -- test-100")
    md_table(rows)
    for tta in (False, True):
        if (win, tta) in blocks and ("base", tta) in blocks:
            (qa, ea), (qb, eb) = blocks[(win, tta)], blocks[("base", tta)]
            ps = C.paired(R.per_scene_vec(qa, "E_3D", tst), R.per_scene_vec(qb, "E_3D", tst))
            pe = C.paired(ea.set_index("id").E_3D.reindex(tst).values, eb.set_index("id").E_3D.reindex(tst).values)
            out(f"- {win} − base, {'TTA' if tta else 'no-TTA'}: single {pf(ps)}; ens {pf(pe)}")
            summary.setdefault("taskA_test", {})[f"tta={tta}"] = dict(single=ps, ens=pe)


# ============================================================================ Task B
def task_b(summary):
    P, REF, infos = load_p3()
    P.to_csv(RES / "phase3_per_scene_single.csv", index=False)
    tst = C.test_ids()
    out("\n## Task B -- Phase 3 multi-seed (N = 286, test-100, hybrid)")
    out("\nModels: " + ", ".join(f"k{k}s{s}:{'2c' if 'stage2c' in i['path'] else '2d'}{'(noise ON)' if i['noise']['triggered'] else ''}"
                                 for (k, s), i in sorted(infos.items())))
    zoff = CFG.get("z_offset", {})
    ens_rows = []
    rows = []
    for tta in (False, True):
        t = P[(P.set == "test") & (P.tta == tta)]
        r = REF[(REF.set == "test") & (REF.tta == tta)]
        t = t.assign(m=t.k.astype(str) + "_" + t.seed.astype(str))
        tag = "TTA" if tta else "no-TTA"
        e15 = ens(t)
        rows.append(summ_row(f"S2c P3 (5 models, seed 0) {tag}", r, ens(r), "k"))
        rows.append(summ_row(f"S2d P3 (all {t.m.nunique()} models) {tag}", t, e15, "m"))
        for s in sorted(t.seed.unique()):
            q = t[t.seed == s]
            rows.append(summ_row(f"  5-model ens, seed {s} {tag}", q, ens(q), "k"))
        # per-k 3-seed ensembles
        for k in range(5):
            q = t[t.k == k]
            ek = ens(q)
            ens_rows.append(dict(tta=tag, k=k, n_seeds=q.seed.nunique(),
                                 seed_E3D=" / ".join(f"{q[q.seed == s].E_3D.mean():.2f}" for s in sorted(q.seed.unique())),
                                 ens3_E3D=f"{ek.E_3D.mean():.2f}", ens3_absdZ=f"{ek.E_Z.mean():.2f}", ens3_zbias=f"{ek.dZ.mean():+.2f}"))
        # per-k 3-seed ensemble as a "single model" unit
        tk = ens(t, ("k", "id"))
        rows.append(summ_row(f"  per-k 3-seed ens (5 units) {tag}", tk, ens(tk), "k"))
        # Z offset (constant from the N=243 held-out val diagnostics; never test)
        if zoff:
            c = zoff["value"]
            for nm, q, key in (("single", t, "m"), ("ens15", e15, None)):
                qz = C.add_errors(q.assign(pred_z=q.pred_z - c))
                if key:
                    a_, b_ = R.per_scene_vec(qz, "E_3D", tst), R.per_scene_vec(q, "E_3D", tst)
                else:
                    a_, b_ = qz.set_index("id").E_3D.reindex(tst).values, q.set_index("id").E_3D.reindex(tst).values
                p = C.paired(a_, b_)
                summary.setdefault("z_offset_test", {})[f"{nm}_tta={tta}"] = p
                out(f"- Z offset {c:+.2f} mm subtracted, {nm} {tag}: E_3D {p['mean_b']:.2f} -> {p['mean_a']:.2f}, "
                    f"diff {pf(p)}; Z bias {q.dZ.mean():+.2f} -> {qz.dZ.mean():+.2f}")
        # paired vs Stage 2c (like-for-like)
        er = ens(r)
        comp = {
            "single (15-model mean vs 5-model mean)": (R.per_scene_vec(t, "E_3D", tst), R.per_scene_vec(r, "E_3D", tst)),
            "ens (15-model vs S2c 5-model)": (e15.set_index("id").E_3D.reindex(tst).values, er.set_index("id").E_3D.reindex(tst).values),
            "per-k 3-seed ens mean vs S2c single": (R.per_scene_vec(tk, "E_3D", tst), R.per_scene_vec(r, "E_3D", tst)),
        }
        for nm, (a_, b_) in comp.items():
            p = C.paired(a_, b_)
            summary.setdefault("vs_stage2c", {})[f"{nm} | {tag}"] = p
            out(f"- S2d − S2c {nm}, {tag}: {pf(p)}")
        for m in ("E_XY", "E_Z"):
            p = C.paired(e15.set_index("id")[m].reindex(tst).values, er.set_index("id")[m].reindex(tst).values)
            summary.setdefault("vs_stage2c", {})[f"ens {m} | {tag}"] = p
            out(f"- S2d − S2c ens {m}, {tag}: {pf(p)}")
        e15.assign(tta=tta).to_csv(RES / f"phase3_per_scene_ensemble{'_tta' if tta else ''}.csv", index=False)
    out("\n### Single / ensemble summary (E_XY, |dZ| = single / ens; E_3D single = mean ± sd over models [scene CI])")
    md_table(rows)
    out("\n### Per-k 3-seed ensembles")
    md_table(ens_rows)
    summary["taskB_rows"], summary["taskB_perk"] = rows, ens_rows
    return P, infos


# ============================================================================ curves / verdicts
def p3_verdicts(infos, summary):
    QC.mkdir(parents=True, exist_ok=True)
    runs = {f"N286 k{k} s{s}": i for (k, s), i in infos.items() if "stage2d" in i["path"]}
    for p in sorted(P3D.glob("diag_*/N243/k*/result.pkl")) + sorted(P3D.glob("*/N243/k*/result.pkl")):
        nm = f"N243 {p.parts[-4]} {p.parts[-2]}"
        if nm in runs:
            continue
        r = pickle.load(open(p, "rb"))
        runs[nm] = dict(path=str(p), noise=r["info"]["noise_rule"], hist=r["history"], lr=r["lr_steps"], groups=r["lr_groups"])
    rows = []
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    for nm, i in sorted(runs.items()):
        h = pd.DataFrame(i["hist"])
        ax = axs[0, 0] if nm.startswith("N286") else axs[0, 1]
        l, = ax.plot(h.epoch, h.val_hyb_E_3D, label=nm + (" val" if nm.startswith("N243") else " val(in train)"))
        ax.plot(h.epoch, h.train_sub_hyb_E_3D, "--", color=l.get_color(), lw=0.8)
        L = np.asarray(i["lr"])
        if len(L):
            axs[1, 0 if nm.startswith("N286") else 1].plot(L[:, 0] / max(1, L[-1, 0]), L[:, 1] / L[:, 1].max(), color=l.get_color(), lw=0.8)
        v = h.val_hyb_E_3D.to_numpy()
        tr_ = h.train_sub_hyb_E_3D.to_numpy()
        held = nm.startswith("N243")
        lastlr = float(L[-1, 1:].max()) if len(L) else np.nan
        verdict = ("no overfitting" if v[-1] - v[1:].min() <= 0.05 else "late val rise") if held else "no held-out signal (val in train); train_sub curve monotone" if tr_[-1] <= tr_[1:].min() + 0.05 else "train_sub rises late"
        rows.append(dict(run=nm, noise="ON" if i["noise"]["triggered"] else "OFF", ax0=f"{i['noise']['train_axial_mean_deg']:.3f}",
                         thr=f"{i['noise']['threshold_deg']:.3f}", train_sub_E3D_final=f"{tr_[-1]:.2f}", val_E3D_init=f"{v[0]:.2f}",
                         val_E3D_final=f"{v[-1]:.2f}", val_min_ep=int(np.argmin(v[1:]) + 1), final_minus_min=f"{v[-1] - v[1:].min():+.3f}",
                         gap_val_minus_trainsub=f"{v[-1] - tr_[-1]:+.2f}", last_lr=f"{lastlr:.1e}", verdict=verdict))
    for ax, t in zip(axs[0], ("Phase 3 N=286 (val in train): val solid, train_sub dashed", "Phase 3 N=243 (val held out): val solid, train_sub dashed")):
        ax.set_title(t, fontsize=9)
        ax.set_xlabel("epoch")
        ax.set_ylabel("hybrid E_3D (mm)")
        ax.legend(fontsize=6)
    for ax in axs[1]:
        ax.set_title("LR / peak (encoder group) vs step fraction", fontsize=9)
        ax.set_xlabel("step / total")
    fig.tight_layout()
    fig.savefig(QC / "phase3_curves_lr.png", dpi=110)
    plt.close(fig)
    out("\n## Overfitting / LR verdicts -- Phase 3 runs")
    md_table(rows)
    summary["p3_verdicts"] = rows


def p2_curves(summary):
    log = []
    for cand in ("a1_noise", "a1s_noise", "a2_perenc", "b_bag"):
        for N in (243, 286):
            for p in sorted((P2D / cand / f"N{N}").glob("k*_s*.pkl")):
                r = pickle.load(open(p, "rb"))
                h = pd.DataFrame(r["history"]).assign(cand=cand, N=N)
                log.append(h)
                summary.setdefault("p2_lr_last", {})[f"{cand} N{N} {p.stem}"] = float(r["lr_steps"][-1])
    if not log:
        return
    H = pd.concat(log, ignore_index=True)
    H.to_csv(RES / "phase2_train_log.csv", index=False)
    cands = sorted(H.cand.unique())
    fig, axs = plt.subplots(2, len(cands), figsize=(4 * len(cands), 7), squeeze=False)
    rows = []
    for j, c in enumerate(cands):
        for N, ls in ((243, "-"), (286, ":")):
            g = H[(H.cand == c) & (H.N == N)].groupby("epoch").mean(numeric_only=True)
            if g.empty:
                continue
            axs[0, j].plot(g.index, g.train_eval_loss, ls, color="C0", label=f"train N{N}")
            if N == 243:
                axs[0, j].plot(g.index, g.val_loss, ls, color="C1", label="val (held out)")
                axs[1, j].plot(g.index, g.val_hyb_E_3D, ls, color="C1", label="val E_3D (held out)")
                v = g.val_hyb_E_3D.to_numpy()
                rows.append(dict(cand=c, N=N, train_loss=f"{g.train_eval_loss.iloc[-1]:.3f}", val_loss=f"{g.val_loss.iloc[-1]:.3f}",
                                 val_loss_min_ep=int(g.val_loss.iloc[1:].idxmin()), val_E3D_final=f"{v[-1]:.2f}",
                                 val_E3D_min_ep=int(np.argmin(v[1:]) + 1), final_minus_min=f"{v[-1] - v[1:].min():+.3f}",
                                 verdict="ST overfits in loss (x/y residuals unused by hybrid); hybrid val E_3D flat at the end"
                                 if v[-1] - v[1:].min() <= 0.1 else "late val E_3D rise"))
            axs[1, j].plot(g.index, g.train_eval_hyb_E_3D, ls, color="C0", label=f"train E_3D N{N}")
        axs[0, j].set_yscale("log")
        axs[0, j].set_title(f"{c}: loss (mean over 15 STs)", fontsize=9)
        axs[1, j].set_title(f"{c}: hybrid E_3D", fontsize=9)
        for a in axs[:, j]:
            a.legend(fontsize=7)
            a.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(QC / "phase2_candidates_curves.png", dpi=110)
    plt.close(fig)
    out("\n## Overfitting / LR verdicts -- Phase 2 candidates (N = 243 held-out val; per-step cosine LR)")
    md_table(rows)
    lr = summary.get("p2_lr_last", {})
    out(f"Phase 2 last-step LR: max over {len(lr)} runs = {max(lr.values()):.1e}")
    summary["p2_verdicts"] = rows


def main():
    RES.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    summary = {"decisions": CFG}
    task_a(summary)
    P, infos = task_b(summary)
    p3_verdicts(infos, summary)
    p2_curves(summary)
    (RES / "tables.txt").write_text("\n".join(LINES) + "\n")
    (RES / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
