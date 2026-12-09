#!/usr/bin/env python
"""Stage 2b -- learning-curve step-confound control for the Stage 2 Phase 2 learning curve.

Stage 2 trained every N with 600 epochs, so larger N got more optimizer steps (3000 / 6000 / 9600 / 10 800 for
N = 77 / 150 / 243 / 286).  Here the Phase 2 recipe (scripts/stage2_phase2.py run_job, unchanged: old-encoder
features cache/stage2/p2_features.pkl, same nested subsets / val / test, batch 16, AdamW 1e-3, per-step cosine to 0
over the FULL step budget) is re-run with an equal step budget:
  * N = 77 / 150 / 243 with the N = 286 budget (10 800 steps): 2160 / 1080 / 675 epochs  ("matched-286")
  * N = 286 with the N = 77 budget (3000 steps): 167 epochs (3006 steps)                ("matched-77", optional)
5 models x 3 seeds each.  Final-epoch weights only; val / test curves are monitoring only.

    .venv/bin/python scripts/stage2b_lc_control.py train --workers 14
    .venv/bin/python scripts/stage2b_lc_control.py collect
"""
from __future__ import annotations

import argparse
import logging
import math
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage2_phase2 as P2  # noqa: E402

OUT = ROOT / "runs/stage2b"
RES = ROOT / "results/stage2b_lc_control"
B = P2.CFG["batch"]
log = logging.getLogger("s2b")


def n_nonempty(store, ids):
    return sum(len(C.drops_for(store, i, 0, False)["x"]) > 0 for i in ids)


def plan():
    """(N, epochs, tag) list; epochs chosen so total steps match the target budget."""
    store = C.load_features()
    _, subsets = C.load_splits()
    spe = {N: math.ceil(n_nonempty(store, subsets[N]) / B) for N in C.LC_SIZES}
    tgt286, tgt77 = 600 * spe[286], 600 * spe[77]
    out = [(N, int(round(tgt286 / spe[N])), "m286") for N in (77, 150, 243)]
    out.append((286, int(math.ceil(tgt77 / spe[286])), "m77"))
    return out, spe


def job_path(N, E, k, s):
    return OUT / f"N{N}_E{E}" / f"k{k}_s{s}.pkl"


def _runner(spec):
    N, E, k, s = spec
    store = C.load_features()
    t = C.scene_table()
    val, subsets = C.load_splits()
    job = P2.make_job(store, t, N, k, s, val, subsets)
    job["cfg"] = dict(P2.CFG, epochs=E)          # cosine T_max = E * spe (full budget), E epochs
    r = P2.run_job(job)
    p = job_path(N, E, k, s)
    p.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(r, open(str(p) + ".tmp", "wb"))
    Path(str(p) + ".tmp").rename(p)
    return dict(N=N, E=E, k=k, s=s, t=r["train_time_s"], steps=r["total_steps"], f=r["history"][-1])


def stage_train(a):
    pl, spe = plan()
    log.info("steps/epoch %s; plan %s", spe, pl)
    specs = [(N, E, k, s) for N, E, tag in pl if (tag != "m77" or a.with_m77) for k in range(5) for s in range(3)
             if not job_path(N, E, k, s).exists()]
    specs.sort(key=lambda x: -x[1] * math.ceil(x[0] / B))
    log.info("%d jobs, %d workers", len(specs), a.workers)
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.workers, max(1, len(specs)))) as pool:
        for n, r in enumerate(pool.imap_unordered(_runner, specs)):
            f = r["f"]
            log.info("job %d/%d N=%d E=%d k=%d s=%d steps %d: %.0fs | val E3D %.2f test E3D %.2f tta %.2f | lr_last %.1e | "
                     "elapsed %.0fs", n + 1, len(specs), r["N"], r["E"], r["k"], r["s"], r["steps"], r["t"],
                     f.get("val_hyb_E_3D", np.nan), f.get("test_hyb_E_3D", np.nan), f.get("test_tta_hyb_E_3D", np.nan),
                     f.get("lr_step_last", np.nan), time.time() - t0)


def stage_collect(a):
    t = C.scene_table()
    G = C.gt_of(t)
    pl, spe = plan()
    rows, meta, hist = [], [], []
    for N, E, tag in pl:
        for k in range(5):
            for s in range(3):
                p = job_path(N, E, k, s)
                if not p.exists():
                    continue
                r = pickle.load(open(p, "rb"))
                ls = r["lr_steps"]
                meta.append(dict(N=N, E=E, tag=tag, k=k, seed=s, total_steps=r["total_steps"], spe=r["steps_per_epoch"],
                                 train_time_s=r["train_time_s"], lr_first=float(ls[0]), lr_last_step=float(ls[-1]),
                                 lr_after_final=r["history"][-1]["lr"]))
                stride = max(1, len(r["history"]) // 300)
                for h in r["history"][::stride] + [r["history"][-1]]:
                    hist.append(dict(tag=tag, E=E, **{kk: v for kk, v in h.items() if not isinstance(v, (list, dict))}))
                for nm, tta in (("test", False), ("test_tta", True), ("val", False)):
                    pr = r["preds"].get(nm)
                    if pr is None:
                        continue
                    for i, x in zip(pr["ids"], pr["hybrid"]):
                        g = G[i]
                        rows.append(dict(id=i, set="test" if nm.startswith("test") else "val", N=N, E=E, tag=tag, k=k,
                                         seed=s, tta=tta, pred_x=x[0], pred_y=x[1], pred_z=x[2], gt_x=g[0], gt_y=g[1],
                                         gt_z=g[2]))
    RES.mkdir(parents=True, exist_ok=True)
    sp = C.add_errors(pd.DataFrame(rows))
    keys = ["set", "N", "E", "tag", "tta", "id"]
    cols = ["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]
    pk = C.add_errors(sp.groupby(keys + ["k"], as_index=False)[cols].mean())
    pe = C.add_errors(pk.groupby(keys, as_index=False)[cols].mean())
    pk.to_csv(RES / "per_scene_single.csv", index=False)
    pe.to_csv(RES / "per_scene_ensemble.csv", index=False)
    pd.DataFrame(meta).to_csv(RES / "runs_meta.csv", index=False)
    pd.DataFrame(hist).to_csv(RES / "train_log.csv.gz", index=False)
    log.info("collected %d runs", len(meta))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["plan", "train", "collect"])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--with-m77", type=int, default=1)
    a = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs/stage2b_lc_control.log"), logging.StreamHandler(sys.stdout)])
    for s in a.stages:
        if s == "plan":
            log.info("plan %s", plan())
        else:
            globals()[f"stage_{s}"](a)


if __name__ == "__main__":
    main()
