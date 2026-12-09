#!/usr/bin/env python
"""Stage 2 shared helpers: unique scene ids across batches, internal-val / learning-curve splits,
Phase 2 feature store (frozen detector_k + encoder_k outputs), metrics and paired statistics.

Scene ids are strings "old:<scene_index>" (96-scene batch expanded_public_trial_2500) and
"new:<scene_index>" (290-scene batch expanded_public_trial_10k_add); every join is by this id.

    .venv/bin/python scripts/stage2_common.py splits     # write data/meta/stage2_internal_val.json + stage2_subsets.json
    .venv/bin/python scripts/stage2_common.py features   # cache/stage2/p2_features.pkl
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

META = ROOT / "data/meta"
DS = {"old": ROOT / "data/drive_raw/expanded_public_trial_2500_20261111-105236",
      "new": ROOT / "data/drive_raw/expanded_public_trial_10k_add_20261125-134441",
      "dec": ROOT / "data/drive_raw/expanded_public_trial_10k_dec_20261202"}   # Stage 3 batch (not in scene_table)
CANON = {"old": META / "scenes_canonical.csv", "new": META / "new10k_scenes_canonical.csv",
         "dec": META / "dec375_scenes_canonical.csv"}
SPLIT_NEW = META / "new10k_split.json"
VAL_JSON = META / "stage2_internal_val.json"
SUBSETS_JSON = META / "stage2_subsets.json"
OLD_OOF = ROOT / "results/step3b/phase2_frozen/oof_det_drop_preds.csv"
S1_RAW = ROOT / "results/stage1_external/raw"
CACHE = ROOT / "cache/stage2"
FEAT_PKL = CACHE / "p2_features.pkl"
RES = ROOT / "results/stage2_retrain"
QC = ROOT / "qc/stage2"
RUNS = ROOT / "runs/stage2"
SPLIT_SEED = 2026
VAL_FRAC = 0.15
LC_SIZES = [77, 150, 243, 286]           # 243 = 286 - internal val (diagnostic point, val held out)
DROP_KEYS = ["x", "y", "th", "th_gt", "lv", "a", "W", "L", "tail", "spine", "sat", "conf", "valid", "drop_id"]


def sid(batch, i):
    return f"{batch}:{int(i)}"


def parse(s):
    b, i = s.split(":")
    return b, int(i)


def scene_table():
    """All 386 scenes: id, batch, scene_index, gt xyz, Z0, n_candidates, role (old / train_pool / test)."""
    rows = []
    sp = json.loads(SPLIT_NEW.read_text())
    test = set(map(int, sp["test"]))
    for b in ("old", "new"):
        c = pd.read_csv(CANON[b])
        ci = pd.read_csv(DS[b] / "candidate_index.csv")
        nc = ci.groupby("scene_index").size()
        for r in c.itertuples():
            role = "old" if b == "old" else ("test" if r.scene_index in test else "train_pool")
            rows.append(dict(id=sid(b, r.scene_index), batch=b, scene_index=int(r.scene_index),
                             gt_x=r.source_x_mm, gt_y=r.source_y_mm, gt_z=r.source_z_mm,
                             n_cand=int(nc.get(r.scene_index, 0)), role=role))
    t = pd.DataFrame(rows).set_index("id")
    assert t.index.is_unique
    assert (t.role == "test").sum() == 100 and (t.role == "train_pool").sum() == 190 and (t.role == "old").sum() == 96
    return t


def gt_of(t):
    return {i: np.array([r.gt_x, r.gt_y, r.gt_z], np.float64) for i, r in t.iterrows()}


def test_ids(t=None):
    t = scene_table() if t is None else t
    return sorted(t.index[t.role == "test"], key=lambda s: parse(s)[1])


def pool_ids(t=None):
    t = scene_table() if t is None else t
    return sorted(t.index[t.role != "test"], key=lambda s: (parse(s)[0] != "old", parse(s)[1]))


# ============================================================================ splits
def make_splits():
    """Internal val (15 % of the 286 training scenes, stratified by batch x Z0 quintile, seed 2026) and nested
    learning-curve subsets 77 < 150 < 243 (= all non-val) < 286 (= all), stratified by batch x Z0 quintile."""
    t = scene_table()
    pool = t.loc[pool_ids(t)].copy()
    pool["zq"] = pd.qcut(pool.gt_z, 5, labels=False)
    pool["strat"] = pool.batch + "_" + pool.zq.astype(str)
    rng = np.random.default_rng(SPLIT_SEED)
    n_val = int(round(VAL_FRAC * len(pool)))
    # stratified fractional ranking: within each stratum a random permutation, rank = (i + u) / n_stratum;
    # sorting by rank and taking the first n gives (nearly) proportional, nested subsets.
    rank = pd.Series(np.nan, index=pool.index)
    for _, g in pool.groupby("strat"):
        perm = rng.permutation(g.index.to_numpy())
        u = rng.uniform(0, 1)
        rank[perm] = (np.arange(len(perm)) + u) / len(perm)
    order = rank.sort_values(kind="stable").index.tolist()
    val = sorted(order[:n_val], key=lambda s: (parse(s)[0], parse(s)[1]))
    rest = order[n_val:]                     # ranks re-used for the nested subsets (val excluded)
    subsets = {}
    for n in LC_SIZES:
        ids = list(pool.index) if n == len(pool) else rest[:n]
        assert len(ids) == n, (n, len(ids))
        subsets[str(n)] = sorted(ids, key=lambda s: (parse(s)[0], parse(s)[1]))
    assert len(rest) == 243 and set(subsets["243"]) == set(rest)
    for a, b in zip(LC_SIZES[:-1], LC_SIZES[1:]):
        assert set(subsets[str(a)]) <= set(subsets[str(b)])
    assert not set(val) & set(subsets["243"])
    testset = set(test_ids(t))
    assert not testset & set(subsets["286"]) and not testset & set(val)
    desc = {}
    for n, ids in [("val", val)] + list(subsets.items()):
        q = pool.loc[ids]
        desc[n] = dict(n=len(ids), n_old=int((q.batch == "old").sum()), n_new=int((q.batch == "new").sum()),
                       z0_mean=float(q.gt_z.mean()), z0_quintile_counts=q.zq.value_counts().sort_index().tolist())
    vj = dict(description="Stage 2 internal validation set: 15 % of the 286 training scenes (96 old + 190 new "
                          "train_pool), stratified by batch x Z0 quintile, seed 2026. Diagnosis only (train/val curves); "
                          "never used for checkpoint selection. Test-100 is disjoint.",
              seed=SPLIT_SEED, val=val, summary=desc["val"])
    sj = dict(description="Nested learning-curve training subsets (stratified fractional ranking by batch x Z0 quintile, "
                          "seed 2026). 77/150/243 exclude the internal val set; 286 = all training scenes (val included).",
              seed=SPLIT_SEED, subsets=subsets, summary=desc)
    for path, obj in ((VAL_JSON, vj), (SUBSETS_JSON, sj)):
        if path.exists():
            old = json.loads(path.read_text())
            key = "val" if path == VAL_JSON else "subsets"
            if old[key] != obj[key]:
                raise SystemExit(f"{path} exists with a different split; refusing to overwrite")
        path.write_text(json.dumps(obj, indent=1))
    print(json.dumps(desc, indent=1))
    return vj, sj


def load_splits():
    return json.loads(VAL_JSON.read_text())["val"], {int(k): v for k, v in json.loads(SUBSETS_JSON.read_text())["subsets"].items()}


# ============================================================================ Phase 2 feature store
def _drops_from_frame(g, pref, tta):
    """Detection frame -> ST drop dict (refined positions; P2 feature set)."""
    g = g.sort_values("det_id")
    if tta and pref == "tta_":
        x, y = g.tta_x_mm_ref.to_numpy(float), g.tta_y_mm_ref.to_numpy(float)
    else:
        x, y = g.x_mm_ref.to_numpy(float), g.y_mm_ref.to_numpy(float)
    th_gt = g.gt_direction_deg.to_numpy(float) if "gt_direction_deg" in g else np.full(len(g), np.nan)
    return dict(x=x, y=y, th=g[pref + "pred_direction_deg"].to_numpy(float), th_gt=th_gt,
                lv=g[pref + "pred_log_var"].to_numpy(float), a=g[pref + "pred_impact_angle_deg"].to_numpy(float),
                W=g[pref + "pred_width_mm"].to_numpy(float), L=g[pref + "pred_length_mm"].to_numpy(float),
                tail=g[pref + "pred_tail_length_mm"].to_numpy(float),
                spine=g[pref + "pred_spine_count"].to_numpy(float), sat=g[pref + "pred_satellite_count"].to_numpy(float),
                conf=g.conf.to_numpy(float), valid=g[pref + "valid_prob"].to_numpy(float),
                drop_id=g.det_id.to_numpy(float))


def empty_drops():
    return {k: np.zeros(0) for k in DROP_KEYS}


def build_features():
    """old scenes: Phase 2 OOF features (detector_j + encoder_j of the scene's own CV fold j, never trained on it),
    identical for every k.  new scenes: Stage 1 outputs of detector_k + encoder_k (phase2 checkpoint k) for k = 0..4
    (no new scene was seen by any of them).  Both no-TTA and 4-rot TTA."""
    t = scene_table()
    store = {"old": {}, "new": {k: {} for k in range(5)}}
    df = pd.read_csv(OLD_OOF)
    for si, g in df.groupby("scene_index"):
        store["old"][sid("old", si)] = {"notta": _drops_from_frame(g, "", False),
                                        "tta": _drops_from_frame(g, "tta_", True), "oof_fold": int(g.fold.iloc[0])}
    for i in t.index[t.batch == "old"]:
        if i not in store["old"]:
            store["old"][i] = {"notta": empty_drops(), "tta": empty_drops(), "oof_fold": -1}
    for i in t.index[t.batch == "new"]:
        _, si = parse(i)
        r = pickle.load(open(S1_RAW / f"scene_{si:04d}.pkl", "rb"))
        d = r["drops"]
        d = d[d.model == "phase2"]
        for k in range(5):
            for tta in (False, True):
                g = d[(d.fold == k) & (d.tta == tta)]
                store["new"][k].setdefault(i, {})["tta" if tta else "notta"] = \
                    _drops_from_frame(g, "", False) if len(g) else empty_drops()
    CACHE.mkdir(parents=True, exist_ok=True)
    pickle.dump(store, open(FEAT_PKL, "wb"))
    n0 = sum(len(v["notta"]["x"]) == 0 for v in store["old"].values())
    print(f"wrote {FEAT_PKL}: old {len(store['old'])} (empty {n0}), new {len(store['new'][0])} x 5 encoders")
    return store


def load_features():
    return pickle.load(open(FEAT_PKL, "rb"))


def drops_for(store, i, k, tta=False):
    """Phase 2 input drops of scene i as seen by model k (old: OOF features; new: encoder_k features)."""
    b, _ = parse(i)
    key = "tta" if tta else "notta"
    return store["old"][i][key] if b == "old" else store["new"][k][i][key]


# ============================================================================ metrics / statistics
def add_errors(df):
    df = df.copy()
    df["E_XY"] = np.hypot(df.pred_x - df.gt_x, df.pred_y - df.gt_y)
    df["dZ"] = df.pred_z - df.gt_z
    df["E_Z"] = df.dZ.abs()
    df["E_3D"] = np.sqrt(df.E_XY ** 2 + df.dZ ** 2)
    return df


def bootstrap_mean_ci(v, n=10000, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n, len(v)))
    m = v[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a, b, n=10000, seed=0):
    """Paired per-scene comparison a - b (arrays aligned by scene id): mean diff + bootstrap CI, Wilcoxon p."""
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    lo, hi = bootstrap_mean_ci(d, n, seed)
    try:
        p = float(wilcoxon(a, b).pvalue)
    except ValueError:
        p = float("nan")
    return dict(n=int(len(d)), mean_a=float(a.mean()), mean_b=float(b.mean()), mean_diff=float(d.mean()),
                ci_lo=lo, ci_hi=hi, median_diff=float(np.median(d)), frac_a_better=float((d < 0).mean()), wilcoxon_p=p)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "splits"
    if cmd == "splits":
        make_splits()
    elif cmd == "features":
        build_features()
