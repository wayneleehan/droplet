#!/usr/bin/env python
"""Stage 3 shared helpers: third batch "dec" (375 scenes, seed 20261202)
added to the Stage 2 / 2c machinery by monkeypatching stage2_common (C) and stage2c_common (S).

Scene ids: "old:i" (96), "new:i" (290), "dec:i" (375); i = 0-based scene_index, file scene_{i+1:05d}.
Roles:  old | train_pool (new, 190) | test (new, locked test-100) | dec_train (275) | testB (dec, locked testB-100)
        (before data/meta/dec375_split.json exists every dec scene has role "dec": Step A only).
Training pool (Stage 3) = old + train_pool + dec_train = 561.  C.test_ids() -> test-100 + testB-100 (200, monitoring
and final eval; never used for any choice).  Encoder scene key sk: old si, new 1000 + si, dec 2000 + si.

    install()      patch C / S paths and helpers (call before using any Stage 2 / 2c function)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402

META = ROOT / "data/meta"
DEC = ROOT / "data/drive_raw/expanded_public_trial_10k_dec_20261202"
DEC_CANON = META / "dec375_scenes_canonical.csv"
DEC_SPLIT = META / "dec375_split.json"
VAL3 = META / "stage3_internal_val.json"
SUB3 = META / "stage3_subsets.json"
FOLDS3 = META / "stage3_folds.json"
CACHE = ROOT / "cache/stage3"
RUNS = ROOT / "runs/stage3"
RES = ROOT / "results/stage3"
QC = ROOT / "qc/stage3"
LOGS = ROOT / "logs/stage3"
ORDER = {"old": 0, "new": 1, "dec": 2}
SK_OFF = {"old": 0, "new": 1000, "dec": 2000}


def key(s):
    b, i = C.parse(s)
    return ORDER[b], i


def scene_table3():
    rows = []
    sp = json.loads(C.SPLIT_NEW.read_text())
    test = set(map(int, sp["test"]))
    testB = set(json.loads(DEC_SPLIT.read_text())["testB"]) if DEC_SPLIT.exists() else None
    canon = dict(C.CANON)
    canon["dec"] = DEC_CANON
    ds = dict(C.DS)
    ds["dec"] = DEC
    for b in ("old", "new", "dec"):
        if not canon[b].exists():
            continue
        c = pd.read_csv(canon[b])
        nc = pd.read_csv(ds[b] / "candidate_index.csv").groupby("scene_index").size()
        for r in c.itertuples():
            if b == "old":
                role = "old"
            elif b == "new":
                role = "test" if r.scene_index in test else "train_pool"
            else:
                role = "dec" if testB is None else ("testB" if r.scene_index in testB else "dec_train")
            rows.append(dict(id=C.sid(b, r.scene_index), batch=b, scene_index=int(r.scene_index), gt_x=r.source_x_mm,
                             gt_y=r.source_y_mm, gt_z=r.source_z_mm, n_cand=int(nc.get(r.scene_index, 0)), role=role))
    t = pd.DataFrame(rows).set_index("id")
    assert t.index.is_unique
    assert (t.role == "test").sum() == 100 and (t.role == "train_pool").sum() == 190 and (t.role == "old").sum() == 96
    if testB is not None:
        assert (t.role == "testB").sum() == 100 and (t.role == "dec_train").sum() == 275
    return t


def ids_role(t, *roles):
    return sorted(t.index[t.role.isin(roles)], key=key)


def test_ids3(t=None):
    t = scene_table3() if t is None else t
    return ids_role(t, "test", "testB")


def pool_ids3(t=None):
    t = scene_table3() if t is None else t
    return ids_role(t, "old", "train_pool", "dec_train")


def sk_of(i):
    b, si = C.parse(i)
    return SK_OFF[b] + si


def id_of_sk(sk):
    b = "dec" if sk >= 2000 else ("new" if sk >= 1000 else "old")
    return C.sid(b, sk - SK_OFF[b])


def install(patch_s=True):
    """Route the Stage 2 / 2c helpers to the Stage 3 data (3 batches, 561-scene pool, 200 test scenes)."""
    C.DS["dec"] = DEC
    C.CANON["dec"] = DEC_CANON
    C.scene_table = scene_table3
    C.test_ids = test_ids3
    C.pool_ids = pool_ids3
    C.VAL_JSON = VAL3
    C.SUBSETS_JSON = SUB3
    C.RES = RES
    if "stage2_phase3" in sys.modules:
        sys.modules["stage2_phase3"].BCODE["dec"] = 2
    if patch_s:
        import stage2c_common as S
        S.FOLDS_JSON = FOLDS3
        S.CACHE = CACHE
        S.RUNS = RUNS
        S.RES = RES
        S.NEW_PAGES = CACHE / "pages_newdec_pad448.npy"
        S.META_ALL = CACHE / "meta_all.csv"
        S.ANCH_ALL = CACHE / "neg_anchors_all.csv"
        S.PREP_JSON = CACHE / "prep.json"
        S.FEAT_PKL = CACHE / "p3_features.pkl"
        S.sk_of = sk_of
        S.id_of_sk = id_of_sk

        class PageAccess3(S.PageAccess):
            """sk -> padded page; sk < 1000 old cache, else one row of the new+dec cache (rows keyed by sk)."""

            def __getitem__(self, sk):
                sk = int(sk)
                if self._o is None:
                    self._o = np.load(S.OLD_PAGES, mmap_mode="r")
                    self._n = np.load(S.NEW_PAGES, mmap_mode="r")
                return self._o[sk] if sk < 1000 else self._n[self.new_rows[sk]]
        S.PageAccess = PageAccess3
    for d in (CACHE, RUNS, RES, QC, LOGS):
        d.mkdir(parents=True, exist_ok=True)


def ci_all():
    return {b: pd.read_csv(C.DS[b] / "candidate_index.csv") for b in ("old", "new", "dec")}
