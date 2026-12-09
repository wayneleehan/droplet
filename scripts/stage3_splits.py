#!/usr/bin/env python
"""Stage 3 training splits (written once; all exclude test-100 and testB-100).

  data/meta/stage3_internal_val.json  internal val = the 43 Stage 2 val scenes (old + new) + 15 % of the 275 dec_train
                                      scenes (41, Z0-quintile stratified fractional ranking, seed 2026) = 84 scenes.
                                      Monitoring only, never used for checkpoint selection.
  data/meta/stage3_subsets.json       nested training subsets
                                        286 = Stage 2 pool (old 96 + new 190), i.e. the Stage 2c/2d models' data
                                        424 = 286 + 138 dec_train (taken from the non-val dec ranking)  [LC middle point]
                                        477 = 561 - internal val (held-out diagnostic for Phase 2 / Phase 3 curves)
                                        561 = all (286 + 275)
  data/meta/stage3_folds.json         encoder 5-fold split of the 561: old scenes keep their CV fold (frozen detector_f
                                      stays out-of-fold), new train_pool scenes keep their Stage 2c fold, dec_train:
                                      StratifiedKFold(5, shuffle, seed 42) on Z0 quintiles.

    .venv/bin/python scripts/stage3_splits.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage3_common as S3  # noqa: E402

V2 = json.loads((C.META / "stage2_internal_val.json").read_text())["val"]
F2 = json.loads((C.META / "stage2c_folds.json").read_text())["fold_of"]


def write_once(path, obj, key):
    if path.exists():
        old = json.loads(path.read_text())
        if old[key] != obj[key]:
            raise SystemExit(f"{path} exists with a different content; refusing to overwrite")
        print(path, "exists and matches")
        return
    path.write_text(json.dumps(obj, indent=1))
    print("wrote", path)


def main():
    from sklearn.model_selection import StratifiedKFold
    S3.install(patch_s=False)
    t = C.scene_table()
    pool = t.loc[C.pool_ids(t)].copy()
    assert len(pool) == 561 and not set(pool.index) & set(C.test_ids(t))
    dec = pool[pool.batch == "dec"].sort_values("scene_index").copy()
    dec["zq"] = pd.qcut(dec.gt_z, 5, labels=False)
    rng = np.random.default_rng(C.SPLIT_SEED)
    rank = pd.Series(np.nan, index=dec.index)
    for _, g in dec.groupby("zq"):
        perm = rng.permutation(g.index.to_numpy())
        rank[perm] = (np.arange(len(perm)) + rng.uniform(0, 1)) / len(perm)
    order = rank.sort_values(kind="stable").index.tolist()
    n_val = int(round(0.15 * len(dec)))
    val_dec, rest = order[:n_val], order[n_val:]
    val = sorted(V2 + val_dec, key=S3.key)
    s286 = sorted([i for i in pool.index if not i.startswith("dec")], key=S3.key)
    assert s286 == sorted(json.loads((C.META / "stage2_subsets.json").read_text())["subsets"]["286"], key=S3.key)
    subsets = {"286": s286, "424": sorted(s286 + rest[:138], key=S3.key),
               "477": sorted(set(pool.index) - set(val), key=S3.key), "561": sorted(pool.index, key=S3.key)}
    assert [len(v) for v in subsets.values()] == [286, 424, 477, 561]
    assert set(subsets["286"]) <= set(subsets["424"]) <= set(subsets["561"])
    pz = pool.assign(zq=pd.qcut(pool.gt_z, 5, labels=False))
    desc = {n: dict(n=len(ids), n_by_batch=pz.loc[ids].batch.value_counts().to_dict(), z0_mean=float(pz.loc[ids].gt_z.mean()),
                    n_val_inside=len(set(ids) & set(val))) for n, ids in [("val", val)] + list(subsets.items())}
    print(json.dumps(desc, indent=1))
    write_once(S3.VAL3, dict(description="Stage 3 internal val: Stage 2 internal val (43 old+new) + 15 % of dec_train (41, "
                                         "Z0-quintile stratified fractional ranking, seed 2026). Monitoring only; test-100 and "
                                         "testB-100 disjoint.", seed=C.SPLIT_SEED, val=val, summary=desc["val"]), "val")
    write_once(S3.SUB3, dict(description="Stage 3 nested subsets: 286 = Stage 2 pool; 424 = 286 + 138 non-val dec_train; "
                                         "477 = 561 minus internal val (held-out diagnostic); 561 = all.",
                             seed=C.SPLIT_SEED, subsets=subsets, summary=desc), "subsets")
    fold_of = {i: int(F2[i]) for i in s286}
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(dec)), dec.zq.to_numpy())):
        for i in dec.index[va]:
            fold_of[i] = k
    assert set(fold_of) == set(pool.index)
    folds = {str(k): sorted([i for i, f in fold_of.items() if f == k], key=S3.key) for k in range(5)}
    summ = {k: dict(n=len(v), n_by_batch=pz.loc[v].batch.value_counts().to_dict(), z0_mean=float(pz.loc[v].gt_z.mean()))
            for k, v in folds.items()}
    print(json.dumps(summ, indent=1))
    write_once(S3.FOLDS3, dict(description="Stage 3 encoder 5-fold split of the 561 training scenes: old keep CV fold, new keep "
                                           "Stage 2c fold, dec_train StratifiedKFold(5, shuffle, 42) on Z0 quintiles. fold k = "
                                           "held-out scenes of encoder k.", seed=42, folds=folds, fold_of=fold_of, summary=summ),
               "folds")


if __name__ == "__main__":
    main()
