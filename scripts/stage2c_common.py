#!/usr/bin/env python
"""Stage 2c -- micro-encoder retrain on the 286 Stage 2 training scenes: shared paths, 5-fold split, drop
meta and the page / negative-anchor cache for the new train-pool scenes.

Folds (data/meta/stage2c_folds.json, scene level, 5 folds, seed 42, stratified by batch x Z0 quintile):
  * old scenes (96) keep their original CV fold (data/meta/splits_5fold.json = StratifiedKFold(5, shuffle,
    seed 42) on Z0 quintiles).  This keeps detector_f (old CV, frozen, never retrained) out-of-fold for every
    old scene of fold f, so OOF features = detector_f + new encoder_f are clean for every training scene.
  * new train-pool scenes (190): StratifiedKFold(5, shuffle=True, random_state=42) on Z0 quintiles (new batch).
  Test-100 is never touched.

Scene key sk (int, used inside the encoder datasets): old si -> si, new si -> 1000 + si.

Caches:
  old pages : cache/step3b/pages_pad448.npy (existing; row = old scene_index)
  new pages : cache/stage2c/pages_new_pad448.npy (uint8, one row per new train-pool scene, same padding recipe
              as train_micro_jitter_refine.prep: synthesized paper texture, seed 5000 + si)
  meta      : cache/stage2c/meta_all.csv (one row per candidate drop of the 286 training scenes)
  anchors   : cache/stage2c/neg_anchors_all.csv; flat paper colours in cache/stage2c/prep.json

    .venv/bin/python scripts/stage2c_common.py folds
    .venv/bin/python scripts/stage2c_common.py prep
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402

FOLDS_JSON = C.META / "stage2c_folds.json"
CACHE = ROOT / "cache/stage2c"
RUNS = ROOT / "runs/stage2c"
RES = ROOT / "results/stage2c_encoder"
QC = ROOT / "qc/stage2c"
OLD_PAGES = ROOT / "cache/step3b/pages_pad448.npy"
NEW_PAGES = CACHE / "pages_new_pad448.npy"
META_ALL = CACHE / "meta_all.csv"
ANCH_ALL = CACHE / "neg_anchors_all.csv"
PREP_JSON = CACHE / "prep.json"
FEAT_PKL = CACHE / "p2c_features.pkl"
DET_RUNS = ROOT / "runs/step3b/detector"
OLD_ENC_RUNS = ROOT / "runs/step3b/micro_refine"
SEED = 42


def sk_of(i):
    b, si = C.parse(i)
    return si if b == "old" else 1000 + si


def id_of_sk(sk):
    return C.sid("old", sk) if sk < 1000 else C.sid("new", sk - 1000)


# ============================================================================ folds
def make_folds():
    from sklearn.model_selection import StratifiedKFold
    t = C.scene_table()
    pool = t.loc[C.pool_ids(t)]
    sp = json.loads((C.META / "splits_5fold.json").read_text())
    fold_of = {}
    for k in range(5):
        for si in sp["folds"][str(k)]["val"]:
            fold_of[C.sid("old", si)] = k
    new = pool[pool.batch == "new"].sort_values("scene_index")
    zq = pd.qcut(new.gt_z, 5, labels=False).to_numpy()
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(new)), zq)):
        for i in new.index[va]:
            fold_of[i] = k
    assert set(fold_of) == set(pool.index) and len(fold_of) == 286
    assert not set(fold_of) & set(C.test_ids(t))
    pool = pool.assign(fold=[fold_of[i] for i in pool.index], zq=pd.qcut(pool.gt_z, 5, labels=False))
    folds = {str(k): sorted(pool.index[pool.fold == k], key=lambda s: (C.parse(s)[0], C.parse(s)[1])) for k in range(5)}
    summ = {k: dict(n=len(v), n_old=sum(s.startswith("old") for s in v), n_new=sum(s.startswith("new") for s in v),
                    z0_mean=float(pool.loc[v].gt_z.mean()),
                    z0_quintile_counts=pool.loc[v].zq.value_counts().sort_index().tolist()) for k, v in folds.items()}
    obj = dict(description="Stage 2c encoder 5-fold scene-level split of the 286 Stage 2 training scenes, stratified by "
                           "batch x Z0 quintile, seed 42. Old scenes keep their original CV fold (splits_5fold.json, "
                           "StratifiedKFold seed 42 on Z0 quintiles) so the frozen old detector_f stays out-of-fold; new "
                           "train-pool scenes: StratifiedKFold(5, shuffle, 42) on Z0 quintiles. fold k = held-out scenes "
                           "of encoder k. Test-100 is disjoint.",
               seed=SEED, folds=folds, fold_of=fold_of, summary=summ)
    if FOLDS_JSON.exists() and json.loads(FOLDS_JSON.read_text())["folds"] != folds:
        raise SystemExit(f"{FOLDS_JSON} exists with a different split")
    FOLDS_JSON.write_text(json.dumps(obj, indent=1))
    print(json.dumps(summ, indent=1))


def load_folds():
    o = json.loads(FOLDS_JSON.read_text())
    return {int(k): v for k, v in o["folds"].items()}, o["fold_of"]


# ============================================================================ prep (new train-pool pages)
class _RowWriter:
    def __init__(self, mm, row_of):
        self.mm, self.row_of = mm, row_of

    def __setitem__(self, si, v):
        self.mm[self.row_of[si]] = v


def prep(threads=12):
    import cv2
    cv2.setNumThreads(2)
    import scene_augment as sa
    import train_micro_encoder as tme
    import train_micro_jitter_refine as trj
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tab = C.scene_table()
    new_si = sorted(int(C.parse(i)[1]) for i in C.pool_ids(tab) if i.startswith("new"))
    assert len(new_si) == 190
    newroot = C.DS["new"]
    tme.load_scene = lambda si: sa.load_scene(si, root=newroot)      # module globals used by the helpers
    trj.load_scene = lambda si: sa.load_scene(si, root=newroot)
    with ThreadPoolExecutor(threads) as ex:
        rows = [r for rr in ex.map(tme._scene_drops, new_si) for r in rr]
    mnew = pd.DataFrame(rows).sort_values(["scene_index", "drop_id"]).reset_index(drop=True)
    ci = pd.read_csv(newroot / "candidate_index.csv")
    ci = ci[ci.scene_index.isin(new_si)].sort_values(["scene_index", "drop_id"])
    assert len(mnew) == len(ci) and (mnew[["scene_index", "drop_id"]].values == ci[["scene_index", "drop_id"]].values).all()
    Cc = 448
    mnew["crop_clipped_satellite"] = mnew.union_cheb > Cc / 2.0
    mnew["crop_clipped_main"] = mnew.main_cheb > Cc / 2.0
    mnew["batch"] = "new"
    mold = pd.read_csv(ROOT / "cache/step3a/meta.csv")
    mold["batch"] = "old"
    cols = [c for c in mnew.columns if c in mold.columns]
    meta = pd.concat([mold[cols], mnew[cols]], ignore_index=True)
    meta["id"] = [C.sid(b, s) for b, s in zip(meta.batch, meta.scene_index)]
    meta["sk"] = [sk_of(i) for i in meta.id]
    # pages
    row_of = {si: r for r, si in enumerate(new_si)}
    P = trj.P_PAD
    pages = np.lib.format.open_memmap(NEW_PAGES, mode="w+", dtype=np.uint8,
                                      shape=(len(new_si), trj.IMG_H + 2 * P, trj.IMG_W + 2 * P, 3))
    cand_uv = {si: g[["cu_page", "cv_page"]].values for si, g in mnew.groupby("scene_index")}
    for si in new_si:
        cand_uv.setdefault(si, np.zeros((0, 2)))
    W = _RowWriter(pages, row_of)
    flats, anc = {}, []
    with ThreadPoolExecutor(threads) as ex:
        for si, flat, rr, _ in ex.map(lambda s: trj._prep_scene(s, W, cand_uv), new_si):
            flats[si] = flat
            anc += [(t, 1000 + s, u, v) for (t, s, u, v) in rr]
    pages.flush()
    old_info = json.loads((ROOT / "cache/step3b/prep.json").read_text())
    aold = pd.read_csv(ROOT / "cache/step3b/neg_anchors.csv")
    aold = aold.rename(columns={"scene_index": "sk"})
    aall = pd.concat([aold[["type", "sk", "u", "v"]], pd.DataFrame(anc, columns=["type", "sk", "u", "v"])],
                     ignore_index=True)
    flat_all = np.zeros((1290, 3))
    flat_all[:96] = np.asarray(old_info["flat_rgb"])
    for si, f in flats.items():
        flat_all[1000 + si] = f
    meta.to_csv(META_ALL, index=False)
    aall.to_csv(ANCH_ALL, index=False)
    info = dict(P=P, win=trj.WIN, crop=trj.CROP, new_scene_rows={str(k): v for k, v in row_of.items()},
                flat_rgb=flat_all.tolist(), n_drops=dict(old=int((meta.batch == "old").sum()), new=int((meta.batch == "new").sum())),
                n_anchors=aall.type.value_counts().to_dict(), prep_s=time.time() - t0)
    PREP_JSON.write_text(json.dumps(info))
    print(f"prep done {time.time() - t0:.0f}s: drops {info['n_drops']}, anchors {info['n_anchors']}, "
          f"pages {NEW_PAGES} {NEW_PAGES.stat().st_size / 2**30:.2f} GB")


def load_prep():
    info = json.loads(PREP_JSON.read_text())
    return info, pd.read_csv(META_ALL), pd.read_csv(ANCH_ALL)


class PageAccess:
    """sk -> padded page (lazily opened memmaps; safe to pickle into DataLoader workers before first use)."""

    def __init__(self, new_rows):
        self.new_rows = {int(k): int(v) for k, v in new_rows.items()}
        self._o = self._n = None

    def __getitem__(self, sk):
        sk = int(sk)
        if self._o is None:
            self._o = np.load(OLD_PAGES, mmap_mode="r")
            self._n = np.load(NEW_PAGES, mmap_mode="r")
        return self._o[sk] if sk < 1000 else self._n[self.new_rows[sk - 1000]]


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "folds":
        make_folds()
    elif cmd == "prep":
        prep()
