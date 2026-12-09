#!/usr/bin/env python
"""Stage 3 Step A -- fresh-holdout evaluation of the FROZEN Stage 2c / 2d Phase 3 models on all 375 Dec scenes
(none of them seen by any model or used for any choice) + re-evaluation on test-100 (reproduction check).

Models (final-epoch checkpoints, unchanged):
  Stage 2d P3 15-model ensemble: seed 0 = runs/stage2c/phase3/N286/k{0,1,2,4} + runs/stage2d/phase3/s0/N286/k3,
                                 seeds 1, 2 = runs/stage2d/phase3/s{1,2}/N286/k{0..4}
  Stage 2c P3 5-model ensemble : runs/stage2c/phase3/N286/k{0..4} (k3 = original noise-ON model)
Hybrid output (IRLS XY + ST Z), no-TTA and 4-rot TTA.  Ensemble = per-scene mean of the member predictions.

    .venv/bin/python scripts/stage3_stepA.py infer      # resumable, results/stage3/stepA/raw/<model>.pkl
    .venv/bin/python scripts/stage3_stepA.py analyze    # results/stage3/stepA/{per_scene_single.csv,summary.json,tables.txt}
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage3_common as S3  # noqa: E402

OUT = S3.RES / "stepA"
P3C, P3D = ROOT / "runs/stage2c/phase3/N286", ROOT / "runs/stage2d/phase3"


def models():
    m = {}
    for k in range(5):
        m[f"s2c_k{k}"] = P3C / f"k{k}"
    m["s2d_s0_k3"] = P3D / "s0/N286/k3"
    for s in (1, 2):
        for k in range(5):
            m[f"s2d_s{s}_k{k}"] = P3D / f"s{s}/N286/k{k}"
    return m


S2D = [f"s2c_k{k}" for k in (0, 1, 2, 4)] + ["s2d_s0_k3"] + [f"s2d_s{s}_k{k}" for s in (1, 2) for k in range(5)]
S2C = [f"s2c_k{k}" for k in range(5)]


def infer():
    import torch
    import stage2_phase3 as P3
    from models.physics_origin_net import PhysicsOriginNet
    S3.install(patch_s=False)
    t = C.scene_table()
    G = C.gt_of(t)
    ids = S3.ids_role(t, "dec", "dec_train", "testB") + S3.ids_role(t, "test")
    assert len(ids) == 475
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    for name, d in models().items():
        p = OUT / "raw" / f"{name}.pkl"
        if p.exists():
            continue
        t0 = time.time()
        model = PhysicsOriginNet.from_checkpoint(d / "physics_origin_net.pt").cuda()
        model.encoder.to(memory_format=torch.channels_last)
        ev = {tta: P3.evaluate(model, ids, G, tta) for tta in (False, True)}
        pickle.dump(ev, open(str(p) + ".tmp", "wb"))
        Path(str(p) + ".tmp").rename(p)
        e = C.add_errors(ev[False].rename(columns={"hyb_x": "pred_x", "hyb_y": "pred_y", "hyb_z": "pred_z"}))
        print(f"{name}: {time.time() - t0:.0f}s  dec E3D {e[e.id.str.startswith('dec')].E_3D.mean():.2f} "
              f"test E3D {e[e.id.str.startswith('new')].E_3D.mean():.2f}", flush=True)
        del model
        torch.cuda.empty_cache()


def met(e, n=10000):
    lo, hi = C.bootstrap_mean_ci(e.E_3D, n)
    return dict(n=len(e), E_3D=e.E_3D.mean(), E_3D_med=e.E_3D.median(), ci_lo=lo, ci_hi=hi, E_XY=e.E_XY.mean(),
                E_XY_med=e.E_XY.median(), absdZ=e.E_Z.mean(), absdZ_med=e.E_Z.median(), zbias=e.dZ.mean())


def boot_diff_unpaired(a, b, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    d = a[rng.integers(0, len(a), (n, len(a)))].mean(1) - b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    from scipy.stats import mannwhitneyu
    return dict(diff=float(a.mean() - b.mean()), ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5)),
                mwu_p=float(mannwhitneyu(a, b).pvalue))


def load_single():
    rows = []
    for name in models():
        ev = pickle.load(open(OUT / "raw" / f"{name}.pkl", "rb"))
        for tta, df in ev.items():
            q = df[["id", "gt_x", "gt_y", "gt_z", "K"]].copy()
            q["pred_x"], q["pred_y"], q["pred_z"] = df.hyb_x, df.hyb_y, df.hyb_z
            q["model"], q["tta"] = name, tta
            q["set"] = np.where(q.id.str.startswith("dec"), "dec375", "test100")
            rows.append(q)
    return C.add_errors(pd.concat(rows, ignore_index=True))


def ens(sp, members):
    q = sp[sp.model.isin(members)]
    e = q.groupby(["set", "tta", "id"], as_index=False).agg(
        pred_x=("pred_x", "mean"), pred_y=("pred_y", "mean"), pred_z=("pred_z", "mean"), gt_x=("gt_x", "first"),
        gt_y=("gt_y", "first"), gt_z=("gt_z", "first"), n=("model", "nunique"))
    assert (e.n == len(members)).all()
    return C.add_errors(e)


def analyze():
    sp = load_single()
    sp.to_csv(OUT / "per_scene_single.csv", index=False)
    lines, summ = [], {}

    def out(s=""):
        print(s)
        lines.append(s)
    E = {"s2d15": ens(sp, S2D), "s2c5": ens(sp, S2C)}
    for nm, e in E.items():
        e.to_csv(OUT / f"per_scene_ens_{nm}.csv", index=False)
    out("Step A: frozen Stage 2c/2d Phase 3 models, hybrid, mm. dec375 = all 375 Dec scenes (fresh holdout); "
        "test100 = locked test-100 (re-evaluated). CI = 10k scene bootstrap of the mean.")
    out(f"{'config':34s} {'set':8s} {'E_3D':>6s} [CI]            {'med':>5s} {'E_XY':>5s}({'med':>4s}) {'|dZ|':>5s}({'med':>4s}) {'Zbias':>6s}")
    for tta in (False, True):
        for cfg, members in (("Stage 2d P3 15-ens", S2D), ("Stage 2c P3 5-ens", S2C)):
            key = "s2d15" if members is S2D else "s2c5"
            for st in ("dec375", "test100"):
                e = E[key]
                m = met(e[(e.set == st) & (e.tta == tta)])
                summ[f"{key}_{'tta' if tta else 'notta'}_{st}"] = m
                out(f"{cfg + (' +TTA' if tta else ''):34s} {st:8s} {m['E_3D']:6.2f} [{m['ci_lo']:.2f}, {m['ci_hi']:.2f}] "
                    f"{m['E_3D_med']:5.2f} {m['E_XY']:5.2f}({m['E_XY_med']:4.2f}) {m['absdZ']:5.2f}({m['absdZ_med']:4.2f}) {m['zbias']:+6.2f}")
        for cfg, members in (("Stage 2d mean single (15)", S2D), ("Stage 2c mean single (5)", S2C)):
            for st in ("dec375", "test100"):
                q = sp[(sp.set == st) & (sp.tta == tta) & sp.model.isin(members)]
                per_model = q.groupby("model").E_3D.mean()
                ps = q.groupby("id")[["E_3D", "E_XY", "E_Z", "dZ"]].mean()   # per-scene mean over models
                lo, hi = C.bootstrap_mean_ci(ps.E_3D)
                m = dict(E_3D=float(ps.E_3D.mean()), sd_models=float(per_model.std()), ci_lo=lo, ci_hi=hi,
                         E_3D_med=float(q.E_3D.median()), E_XY=float(ps.E_XY.mean()), absdZ=float(ps.E_Z.mean()),
                         zbias=float(ps.dZ.mean()), min_model=float(per_model.min()), max_model=float(per_model.max()))
                summ[f"{'s2d' if members is S2D else 's2c'}_single_{'tta' if tta else 'notta'}_{st}"] = m
                out(f"{cfg + (' +TTA' if tta else ''):34s} {st:8s} {m['E_3D']:6.2f} [{lo:.2f}, {hi:.2f}] "
                    f"{m['E_3D_med']:5.2f} {m['E_XY']:5.2f}       {m['absdZ']:5.2f}       {m['zbias']:+6.2f}  "
                    f"(model sd {m['sd_models']:.2f}, range {m['min_model']:.2f}-{m['max_model']:.2f})")
    out()
    out("dec375 - test100 (unpaired: different scenes), ensemble E_3D: bootstrap CI of the difference of means, Mann-Whitney p")
    for key in ("s2d15", "s2c5"):
        for tta in (False, True):
            e = E[key][E[key].tta == tta]
            d = boot_diff_unpaired(e[e.set == "dec375"].E_3D, e[e.set == "test100"].E_3D)
            summ[f"diff_{key}_{'tta' if tta else 'notta'}"] = d
            out(f"  {key} {'TTA' if tta else 'no-TTA'}: {d['diff']:+.2f} [{d['ci_lo']:+.2f}, {d['ci_hi']:+.2f}] p={d['mwu_p']:.2g}")
    # paired dec375 comparisons
    out()
    out("paired on dec375 (A - B): bootstrap CI, Wilcoxon")
    for a_, b_, lab in ((("s2d15", False), ("s2c5", False), "2d15 - 2c5 no-TTA"), (("s2d15", True), ("s2c5", True), "2d15 - 2c5 TTA"),
                        (("s2d15", True), ("s2d15", False), "2d15 TTA - no-TTA")):
        A = E[a_[0]][(E[a_[0]].set == "dec375") & (E[a_[0]].tta == a_[1])].set_index("id").E_3D
        B = E[b_[0]][(E[b_[0]].set == "dec375") & (E[b_[0]].tta == b_[1])].set_index("id").E_3D.loc[A.index]
        p = C.paired(A.values, B.values)
        summ[f"paired_dec_{lab}"] = p
        out(f"  {lab}: {p['mean_diff']:+.3f} [{p['ci_lo']:+.3f}, {p['ci_hi']:+.3f}] p={p['wilcoxon_p']:.2g}")
    # reproduction check vs Stage 2d per-scene csv
    ref = pd.read_csv(ROOT / "results/stage2d/phase3_per_scene_ensemble.csv") if (ROOT / "results/stage2d/phase3_per_scene_ensemble.csv").exists() else None
    if ref is not None:
        r = ref.groupby("id").E_3D.first()
        mine = E["s2d15"][(E["s2d15"].set == "test100") & (~E["s2d15"].tta)].set_index("id").E_3D
        out(f"\nreproduction: test-100 Stage 2d 15-ens no-TTA here {mine.mean():.3f} vs results/stage2d {r.loc[mine.index].mean():.3f}, "
            f"max |per-scene diff| {np.abs(mine - r.loc[mine.index]).max():.4f}")
    # by Z0 quintile on dec375 (TTA ens)
    e = E["s2d15"][(E["s2d15"].set == "dec375") & E["s2d15"].tta].copy()
    e["zq"] = pd.qcut(e.gt_z, 5, labels=False)
    out("\ndec375 Stage 2d 15-ens TTA by Z0 quintile: " + ", ".join(
        f"q{q} ({g.gt_z.min():.0f}-{g.gt_z.max():.0f}) {g.E_3D.mean():.2f}" for q, g in e.groupby("zq")))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    (OUT / "tables.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
