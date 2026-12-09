#!/usr/bin/env python
"""Stage 1 external test: 0A / 0B-3 oracle baselines on the new 290 scenes (GT drop metadata as input).

Reuses scripts/run_oracle_baselines.py unchanged:
  * 0A (pure geometry, RANSAC + r tan(alpha), median / trim20 Z) -- no training, applied per scene.
  * 0B-3 FullPhysics Set Transformer -- the models were never saved, so they are RE-TRAINED with the
    identical recipe, seeds (0,1,2), folds and training scenes of the 96-scene CV (run_nn_job, CPU,
    final epoch).  Only the evaluation set is extended: the job evaluates the fold's old val scenes
    (reproduction check against results/oracle/predictions_per_seed.csv) AND all 290 new scenes.
    No new scene is ever used for training or scaler fitting.
Noisy condition on new scenes: one noise draw per scene, rng([VAL_NOISE_SEED, 290290, scene_index]),
shared by 0A and all 0B fold models (the old-val draws keep the original (seed, fold, sid) rule).

Output: results/stage1_external/oracle_preds.csv (new scenes; per scene x method x condition x fold
[x seed]); results/stage1_external/oracle_repro.json (old-val reproduction).
"""
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_oracle_baselines as rob  # noqa: E402

NEW = ROOT / "data/drive_raw/expanded_public_trial_10k_add_20261125-134441"
NEW_CANON = ROOT / "data/meta/new10k_scenes_canonical.csv"
OUT = ROOT / "results/stage1_external"
OFFSET = 100000          # new scene ids inside the patched job: OFFSET + scene_index
NEW_NOISE_KEY = 290290

_orig_load, _orig_val_input = rob.load_data, rob.val_input


def load_new():
    df = pd.read_csv(NEW / "candidate_index.csv", usecols=list(rob.ALLOWED_COLS)).rename(columns=rob.ALLOWED_COLS)
    sc = pd.read_csv(NEW_CANON).set_index("scene_index")
    out = {}
    for sid, g in df.groupby("scene"):
        d = {k: g[k].to_numpy(np.float64) for k in rob.DROP_KEYS}
        out[int(sid)] = (d, sc.loc[sid, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy(np.float64))
    return out


NEW_SCENES = load_new()


def patched_load():
    scenes, folds = _orig_load()
    for sid, v in NEW_SCENES.items():
        scenes[OFFSET + sid] = v
    new_ids = [OFFSET + s for s in sorted(NEW_SCENES)]
    folds = {k: (tr, list(va) + new_ids) for k, (tr, va) in folds.items()}
    return scenes, folds


def new_input(d, cond, sid):
    if cond == "clean":
        return d
    return rob.apply_noise(d, np.random.default_rng([rob.VAL_NOISE_SEED, NEW_NOISE_KEY, sid]))


def patched_val_input(d, cond, fold, sid):
    if sid >= OFFSET:
        return new_input(d, cond, sid - OFFSET)
    return _orig_val_input(d, cond, fold, sid)


rob.load_data = patched_load
rob.val_input = patched_val_input


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("s1o")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = dict(epochs=600, batch=16, lr=1e-3, wd=1e-2, d=64, ransac_hyp=256, ransac_tau=15.0, device="cpu")
    rows = []
    # ---------------- 0A on new scenes
    t0 = time.time()
    lat = {}
    for cond in ("clean", "noisy"):
        lat[cond] = []
        for sid in sorted(NEW_SCENES):
            d, gt = NEW_SCENES[sid]
            dv = new_input(d, cond, sid)
            ts = time.perf_counter()
            geo = rob.geometry(dv, cfg["ransac_hyp"], cfg["ransac_tau"])
            lat[cond].append((time.perf_counter() - ts) * 1e3)
            for name, z in (("0A_median", geo["z_med"]), ("0A_trim20", geo["z_trim"])):
                rows.append(dict(scene_index=sid, model=name, condition=cond, fold=-1, seed=-1, pred_x=geo["xy"][0],
                                 pred_y=geo["xy"][1], pred_z=z, gt_x=gt[0], gt_y=gt[1], gt_z=gt[2]))
    log.info("0A done in %.1fs", time.time() - t0)
    # ---------------- 0B-3 FullPhysics re-train (old folds) + eval old val & new
    jobs = [dict(method="FullPhysics", cond=c, fold=f, seed=s, cfg=cfg)
            for c in ("clean", "noisy") for f in range(5) for s in (0, 1, 2)]
    ref = pd.read_csv(ROOT / "results/oracle/predictions_per_seed.csv")
    ref = ref[ref.method == "0B_FullPhysics"]
    repro, jlat = [], []
    with mp.get_context("fork").Pool(min(20, len(jobs))) as pool:
        for k, res in enumerate(pool.imap_unordered(rob.run_nn_job, jobs)):
            jlat.append(res["latency_ms"])
            for sid, pr, gt in res["preds"]:
                if sid >= OFFSET:
                    rows.append(dict(scene_index=sid - OFFSET, model="0B3_FullPhysics", condition=res["cond"],
                                     fold=res["fold"], seed=res["seed"], pred_x=pr[0], pred_y=pr[1], pred_z=pr[2],
                                     gt_x=gt[0], gt_y=gt[1], gt_z=gt[2]))
                else:
                    r = ref[(ref.condition == res["cond"]) & (ref.fold == res["fold"]) & (ref.seed == res["seed"]) &
                            (ref.scene_index == sid)]
                    assert len(r) == 1
                    r = r.iloc[0]
                    repro.append(dict(cond=res["cond"], fold=res["fold"], seed=res["seed"], scene_index=sid,
                                      dmax=float(np.abs(pr - np.array([r.pred_x, r.pred_y, r.pred_z])).max())))
            log.info("job %d/%d %s f%d s%d done (train %.0fs)", k + 1, len(jobs), res["cond"], res["fold"],
                     res["seed"], res["train_time_s"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "oracle_preds.csv", index=False)
    R = pd.DataFrame(repro)
    rep = {"n_old_val_preds": len(R), "max_abs_diff_mm": float(R.dmax.max()), "median_abs_diff_mm": float(R.dmax.median()),
           "per_cond_max": R.groupby("cond").dmax.max().to_dict(),
           "latency_ms_0A": {c: float(np.mean(v)) for c, v in lat.items()},
           "note": "0B-3 models re-trained with the original recipe/seeds/folds; diff vs stored OOF per-seed preds"}
    (OUT / "oracle_repro.json").write_text(json.dumps(rep, indent=1))
    log.info("repro %s", rep)


if __name__ == "__main__":
    main()
