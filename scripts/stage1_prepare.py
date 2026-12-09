#!/usr/bin/env python
"""Stage 1, Tasks 1-2: canonical scene table + permanent test split for the new 290-scene batch
(expanded_public_trial_10k_add_20261125-134441), plus data sanity / duplicate checks vs the
96-scene batch (and the older batches).

    .venv/bin/python scripts/stage1_prepare.py            # needs all 290 labels; image checks on what exists
    .venv/bin/python scripts/stage1_prepare.py --no-split # do not (re)write the split file

Writes
  data/meta/new10k_scenes_canonical.csv  same columns / conventions as scenes_canonical.csv
                                          (scene_index 0-based == file scene_{i+1:05d}; fold = -1, i.e. not
                                          part of the 96-scene CV) + split, img_sha1, img_px_md5
  data/meta/new10k_split.json            LOCKED test-100 / train_pool-190 split (written once; refuses to
                                          overwrite a different split)
  results/stage1_external/data_checks.json
  logs/stage1_prepare.log
"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/drive_raw"
NEW = RAW / "expanded_public_trial_10k_add_20261125-134441"
OLD = RAW / "expanded_public_trial_2500_20261111-105236"
OTHER = ["acceptance_20261111-011330", "first_batch_20261111-015318", "second_batch_baseline_20261111-020116",
         "second_batch_public_reference_trial_20261111-020929"]
META = ROOT / "data/meta"
OUT_CSV = META / "new10k_scenes_canonical.csv"
OUT_SPLIT = META / "new10k_split.json"
RES = ROOT / "results/stage1_external"
LOG = ROOT / "logs/stage1_prepare.log"
N_SCENES = 290
N_TEST = 100
SEED = 42
N_ZBINS = 5
W_PX, H_PX, PX = 2100, 2970, 10.0


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def file_hashes(p):
    b = p.read_bytes()
    a = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
    return hashlib.sha1(b).hexdigest(), hashlib.md5(a.tobytes()).hexdigest(), a


def load_labels(ds, n=None):
    ps = sorted((ds / "labels").glob("scene_*.json"))
    return {p.stem: json.loads(p.read_text()) for p in ps}


def describe(s):
    s = pd.Series(s, dtype=float)
    return {k: float(v) for k, v in s.describe(percentiles=[.05, .25, .5, .75, .95]).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--allow-partial", action="store_true", help="test mode: fewer than 290 labels allowed "
                    "(writes outputs to the scratch dir given by --out-dir)")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    out_csv, out_split, res = OUT_CSV, OUT_SPLIT, RES
    if a.out_dir:
        od = Path(a.out_dir)
        od.mkdir(parents=True, exist_ok=True)
        out_csv, out_split, res = od / OUT_CSV.name, od / OUT_SPLIT.name, od
    res.mkdir(parents=True, exist_ok=True)
    chk = {}

    # ------------------------------------------------------------- config / meta
    cn = yaml.safe_load((NEW / "config_snapshot.yaml").read_text())
    co = yaml.safe_load((OLD / "config_snapshot.yaml").read_text())

    def flat(d, p=""):
        o = {}
        for k, v in d.items():
            kp = f"{p}.{k}" if p else k
            o.update(flat(v, kp) if isinstance(v, dict) else {kp: v})
        return o
    fn, fo = flat(cn), flat(co)
    cdiff = {k: [fo.get(k), fn.get(k)] for k in sorted(set(fn) | set(fo)) if fo.get(k) != fn.get(k)}
    chk["config_diff_old_vs_new"] = cdiff
    print("config differences (old 96 -> new 290):", cdiff)
    chk["meta_json"] = json.loads((NEW / "meta.json").read_text())

    # ------------------------------------------------------------- labels <-> file names <-> index.csv
    labs = load_labels(NEW)
    stems = sorted(labs)
    n = len(stems)
    print(f"labels present: {n}")
    if n != N_SCENES and not a.allow_partial:
        sys.exit(f"only {n}/{N_SCENES} labels downloaded; rerun when complete (or --allow-partial)")
    exp_stems = [f"scene_{i + 1:05d}" for i in range(N_SCENES)]
    assert set(stems) <= set(exp_stems), "unexpected label file names"
    si_ok = {s: labs[s]["scene_index"] == int(s.split("_")[1]) - 1 for s in stems}
    chk["label_scene_index_eq_file_number_minus_1"] = bool(all(si_ok.values()))
    print("label JSON scene_index == file number - 1 for all:", all(si_ok.values()))
    assert all(si_ok.values()), [s for s, v in si_ok.items() if not v][:10]
    seeds = [tuple(labs[s]["seed_seq"]) for s in stems]
    chk["seed_seq_is_[20261125, scene_index]"] = bool(all(
        sq == (20261125, labs[s]["scene_index"]) for sq, s in zip(seeds, stems)))
    print("seed_seq == [20261125, scene_index]:", chk["seed_seq_is_[20261125, scene_index]"])

    idx = pd.read_csv(NEW / "index.csv")
    cand = pd.read_csv(NEW / "candidate_index.csv")
    print(f"index.csv {len(idx)} rows, scene_index {idx.scene_index.min()}-{idx.scene_index.max()} "
          f"({idx.scene_index.nunique()} unique); candidate_index.csv {len(cand)} rows")
    rows = []
    for s in stems:
        L = labs[s]
        for d in L["drops"]:
            rows.append(dict(scene_index=L["scene_index"], file_stem=s, drop_id=d["drop_id"], x=d["center_mm"][0],
                             y=d["center_mm"][1], dir=d["direction_deg"], a=d["impact_angle_deg"],
                             W=d["width_mm"], L=d["length_mm"], trunc=bool(d["truncated"]),
                             X0=L["source_mm"][0], Y0=L["source_mm"][1], Z0=L["source_mm"][2]))
    J = pd.DataFrame(rows)
    sub = idx[idx.scene_index.isin(J.scene_index.unique())]
    m = J.merge(sub, on=["scene_index", "drop_id"], how="outer", indicator=True)
    both = m[m._merge == "both"]
    mapc = {
        "merge_counts": {k: int(v) for k, v in m._merge.value_counts().items()},
        "max_abs_center_x": float((both.x - both.center_mm_x).abs().max()),
        "max_abs_center_y": float((both.y - both.center_mm_y).abs().max()),
        "max_abs_direction": float(np.abs(wrap180(both.dir - both.direction_deg)).max()),
        "max_abs_alpha": float((both.a - both.impact_angle_deg).abs().max()),
        "truncated_mismatch": int((both.trunc != both.truncated).sum()),
        "n_drops_labels_vs_index_per_scene_equal": bool(
            (J.groupby("scene_index").size() == sub.groupby("scene_index").size()).all()),
    }
    # negative control: off-by-one mapping (file scene_{i+1} vs index scene_index i+1) must NOT match
    J2 = J.assign(scene_index=J.scene_index + 1)
    m2 = J2.merge(idx, on=["scene_index", "drop_id"], how="inner")
    mapc["off_by_one_control_median_center_dx"] = float((m2.x - m2.center_mm_x).abs().median()) if len(m2) else None
    chk["label_vs_index_mapping"] = mapc
    print("labels (file scene_{i+1:05d}) vs index.csv scene_index i:", mapc)
    # direction convention + single source
    phi = np.degrees(np.arctan2(J.y - J.Y0, J.x - J.X0))
    chk["direction_away_from_source_max_abs_deg"] = float(np.abs(wrap180(J.dir - phi)).max())
    chk["W_over_L_minus_sin_alpha_max_abs"] = float(np.abs(J.W / J.L - np.sin(np.radians(J.a))).max())
    print("direction_deg vs atan2(y-Y0, x-X0) max |diff| deg:", chk["direction_away_from_source_max_abs_deg"],
          "| max |W/L - sin a|:", chk["W_over_L_minus_sin_alpha_max_abs"])
    # candidate rule (masks optional)
    key = ["scene_index", "drop_id"]
    mc = idx.merge(cand[key].assign(in_cand=True), on=key, how="left")
    mc["in_cand"] = mc.in_cand.notna()
    chk["candidate_subset_of_index"] = bool(len(cand.merge(idx[key], on=key)) == len(cand))
    chk["candidate_all_non_truncated"] = bool((~mc[mc.in_cand].truncated).all())
    chk["non_truncated_not_candidate"] = int(((~mc.truncated) & (~mc.in_cand)).sum())
    print("candidate subset of index:", chk["candidate_subset_of_index"], "| all non-truncated:",
          chk["candidate_all_non_truncated"], "| non-truncated but not candidate (hidden):",
          chk["non_truncated_not_candidate"])

    # ------------------------------------------------------------- canonical table
    rel = lambda p: str(Path(p).relative_to(ROOT))  # noqa: E731
    sc = []
    for s in stems:
        L = labs[s]
        X0, Y0, Z0 = L["source_mm"]
        i = L["scene_index"]
        sc.append(dict(scene_index=i, scene_path=rel(NEW / f"scenes/{s}.png"), mask_path=rel(NEW / f"masks/{s}.png"),
                       label_path=rel(NEW / f"labels/{s}.json"), source_x_mm=X0, source_y_mm=Y0, source_z_mm=Z0,
                       img_w=W_PX, img_h=H_PX, px_per_mm=PX, num_drops=len(L["drops"]),
                       num_non_truncated=int(sum(not d["truncated"] for d in L["drops"])),
                       num_candidates=int((cand.scene_index == i).sum()), fold=-1))
    SC = pd.DataFrame(sc).sort_values("scene_index").reset_index(drop=True)
    old = pd.read_csv(META / "scenes_canonical.csv")
    old["num_candidates"] = old.scene_index.map(pd.read_csv(OLD / "candidate_index.csv").groupby("scene_index").size())

    # image checks (only files that exist)
    sha, pmd5, sizes = {}, {}, {}
    for i, s in zip(SC.scene_index, stems):
        p = NEW / f"scenes/{s}.png"
        if p.exists():
            try:
                h1, h2, arr = file_hashes(p)
                sha[i], pmd5[i], sizes[i] = h1, h2, arr.shape
            except Exception as e:  # truncated download
                print("image read failed", p, e)
    SC["img_sha1"] = SC.scene_index.map(sha)
    SC["img_px_md5"] = SC.scene_index.map(pmd5)
    chk["n_images_checked"] = len(sha)
    chk["image_shapes"] = sorted({str(v) for v in sizes.values()})
    chk["duplicate_images_within_new"] = int(len(sha) - len(set(pmd5.values())))
    old_px = {}
    for r in old.itertuples():
        _, h2, _ = file_hashes(ROOT / r.scene_path)
        old_px[r.scene_index] = h2
    chk["identical_images_new_vs_old96"] = sorted(
        [(int(i), int(j)) for i, h in pmd5.items() for j, ho in old_px.items() if h == ho])
    print(f"images checked {len(sha)}; shapes {chk['image_shapes']}; duplicate pixel hashes within new: "
          f"{chk['duplicate_images_within_new']}; identical to old-96 images: {chk['identical_images_new_vs_old96']}")

    # ------------------------------------------------------------- source / drop overlap vs older batches
    src_new = SC[["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy()
    cent_new = {L["scene_index"]: np.array([d["center_mm"] for d in L["drops"]]) for L in labs.values()}
    ov = {}
    for b in [OLD.name] + OTHER:
        lb = load_labels(RAW / b)
        S = np.array([L["source_mm"] for L in lb.values()], float)
        D = np.linalg.norm(src_new[:, None] - S[None], axis=2)
        n_identical_drop = 0
        for L in lb.values():
            cb = np.array([d["center_mm"] for d in L["drops"]])
            for i, cn_ in cent_new.items():
                if len(cb) and len(cn_) and np.min(np.linalg.norm(cb[:, None] - cn_[None], axis=2)) < 1e-4:
                    n_identical_drop += 1
        sq = {tuple(L["seed_seq"]) for L in lb.values()}
        ov[b] = dict(n_scenes=len(lb), min_source_dist_mm=float(D.min()), n_pairs_source_within_1mm=int((D < 1).sum()),
                     n_scene_pairs_sharing_an_identical_drop_centre=n_identical_drop,
                     shared_seed_seq=len(sq & set(seeds)), seeds=sorted({s_[0] for s_ in sq}))
        print(f"overlap vs {b}: {ov[b]}")
    Dn = np.linalg.norm(src_new[:, None] - src_new[None], axis=2) + np.eye(len(src_new)) * 1e9
    ov["within_new_min_source_dist_mm"] = float(Dn.min())
    chk["overlap"] = ov

    # ------------------------------------------------------------- distributions vs old 96
    dist = {}
    for c in ["source_x_mm", "source_y_mm", "source_z_mm", "num_drops", "num_non_truncated", "num_candidates"]:
        from scipy.stats import ks_2samp, mannwhitneyu
        dist[c] = dict(new=describe(SC[c]), old=describe(old[c]),
                       ks_p=float(ks_2samp(SC[c], old[c]).pvalue), mwu_p=float(mannwhitneyu(SC[c], old[c]).pvalue))
        print(f"{c:18s} new mean {SC[c].mean():8.2f} [{SC[c].min():8.2f}, {SC[c].max():8.2f}] | old mean "
              f"{old[c].mean():8.2f} [{old[c].min():8.2f}, {old[c].max():8.2f}] | KS p {dist[c]['ks_p']:.3f}")
    on_new = ((SC.source_x_mm.between(0, 210)) & (SC.source_y_mm.between(0, 297))).sum()
    on_old = ((old.source_x_mm.between(0, 210)) & (old.source_y_mm.between(0, 297))).sum()
    dist["source_on_page"] = dict(new=int(on_new), old=int(on_old))
    zr = (old.source_z_mm.min(), old.source_z_mm.max())
    dist["new_Z0_outside_old_range"] = int(((SC.source_z_mm < zr[0]) | (SC.source_z_mm > zr[1])).sum())
    dist["new_ndrops_outside_old_range"] = int(((SC.num_drops < old.num_drops.min()) |
                                                (SC.num_drops > old.num_drops.max())).sum())
    print("sources on page new/old:", on_new, on_old, "| new Z0 outside old range:", dist["new_Z0_outside_old_range"],
          "| new num_drops outside old range:", dist["new_ndrops_outside_old_range"])
    chk["distributions"] = dist

    # ------------------------------------------------------------- locked split
    z = SC.source_z_mm.to_numpy()
    edges = np.quantile(z, np.linspace(0, 1, N_ZBINS + 1))
    zbin = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, N_ZBINS - 1)
    from sklearn.model_selection import train_test_split
    ids = SC.scene_index.to_numpy()
    tr, te = train_test_split(ids, test_size=N_TEST, stratify=zbin, random_state=SEED, shuffle=True)
    split = {"test": sorted(int(i) for i in te), "train_pool": sorted(int(i) for i in tr), "seed": SEED,
             "stratify": "Z0 quintiles", "id_column": "scene_index",
             "id_convention": "scene_index = 0-based index from label JSON / index.csv; file = scene_{scene_index+1:05d}.png",
             "dataset": str(NEW.relative_to(ROOT)), "canonical_csv": str(OUT_CSV.relative_to(ROOT)),
             "method": "sklearn.model_selection.train_test_split(ids, test_size=100, stratify=zbin, random_state=42)",
             "zbin_edges_mm": edges.tolist(), "zbin_counts": np.bincount(zbin).tolist(),
             "test_zbin_counts": np.bincount(zbin[np.isin(ids, te)], minlength=N_ZBINS).tolist(),
             "created": "2026-11-26, before any model was run on the new scenes", "locked": True}
    assert len(split["test"]) == N_TEST and len(split["train_pool"]) == n - N_TEST
    assert not set(split["test"]) & set(split["train_pool"])
    SC["split"] = np.where(SC.scene_index.isin(split["test"]), "test", "train_pool")
    SC["zbin"] = zbin
    print("split test zbins", split["test_zbin_counts"], "| test Z0 mean %.1f vs pool %.1f" % (
        SC[SC.split == "test"].source_z_mm.mean(), SC[SC.split != "test"].source_z_mm.mean()))
    if not a.no_split and not a.allow_partial:
        if out_split.exists():
            prev = json.loads(out_split.read_text())
            assert prev["test"] == split["test"] and prev["train_pool"] == split["train_pool"], \
                "LOCKED split differs from the recomputed one -- refusing to overwrite"
            print("split file exists and matches (locked); not rewritten")
        else:
            out_split.write_text(json.dumps(split, indent=1))
            print("wrote", out_split)
    elif a.allow_partial:
        out_split.write_text(json.dumps(split, indent=1))
    SC.to_csv(out_csv, index=False)
    (res / "data_checks.json").write_text(json.dumps(chk, indent=1, default=str))
    print("wrote", out_csv, res / "data_checks.json")


if __name__ == "__main__":
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)
    sys.stdout = Tee()
    try:
        main()
    finally:
        sys.stdout = sys.__stdout__
        LOG.parent.mkdir(parents=True, exist_ok=True)
        LOG.write_text(buf.getvalue())
