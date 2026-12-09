#!/usr/bin/env python
"""Stage 3 data preparation for the 375-scene Dec batch (expanded_public_trial_10k_dec_20261202, seed 20261202).

  check   completeness / PNG+JSON validity, label <-> index.csv mapping, config diff vs the 290 batch,
          duplicate / leakage checks vs ALL previous batches (source_mm distance, identical drop centres, seed_seq,
          file sha1 and pixel md5 of the scene images), distribution comparison
          -> data/meta/dec375_scenes_canonical.csv, results/stage3/data_checks.json
  split   LOCKED testB-100 / dec_train-275 (Z0 quintile stratified, seed 42, same method as new10k_split.json)
          -> data/meta/dec375_split.json (refuses to overwrite a different split)

    .venv/bin/python scripts/stage3_prepare.py check split
"""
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
sys.path.insert(0, str(ROOT / "scripts"))
import stage3_common as S3  # noqa: E402

RAW = ROOT / "data/drive_raw"
DEC = S3.DEC
REF = RAW / "expanded_public_trial_10k_add_20261125-134441"
PREV = ["expanded_public_trial_10k_add_20261125-134441", "expanded_public_trial_2500_20261111-105236",
        "acceptance_20261111-011330", "first_batch_20261111-015318", "second_batch_baseline_20261111-020116",
        "second_batch_public_reference_trial_20261111-020929"]
N, SEED, N_TEST, NZ = 375, 42, 100, 5
OUT_CHK = S3.RES / "data_checks.json"


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def hashes(p):
    b = p.read_bytes()
    im = Image.open(io.BytesIO(b))
    im.load()
    a = np.asarray(im.convert("RGB"))
    return hashlib.sha1(b).hexdigest(), hashlib.md5(a.tobytes()).hexdigest(), a.shape


def labels(ds):
    return {p.stem: json.loads(p.read_text()) for p in sorted((ds / "labels").glob("scene_*.json"))}


def flat(d, p=""):
    o = {}
    for k, v in d.items():
        kp = f"{p}.{k}" if p else k
        o.update(flat(v, kp) if isinstance(v, dict) else {kp: v})
    return o


def check():
    S3.RES.mkdir(parents=True, exist_ok=True)
    chk = {}
    stems = [f"scene_{i + 1:05d}" for i in range(N)]
    # ---------------- completeness / validity
    bad, missing = [], []
    for sub in ("scenes", "masks", "satellite_masks"):
        for s in stems:
            p = DEC / sub / f"{s}.png"
            if not p.exists():
                missing.append(str(p.relative_to(DEC)))
                continue
            try:
                im = Image.open(p)
                im.load()
                if im.size != (2100, 2970):
                    bad.append((str(p.relative_to(DEC)), "size", im.size))
            except Exception as e:  # noqa: BLE001
                bad.append((str(p.relative_to(DEC)), repr(e)))
    labs = {}
    for s in stems:
        p = DEC / "labels" / f"{s}.json"
        if not p.exists():
            missing.append(f"labels/{s}.json")
            continue
        try:
            labs[s] = json.loads(p.read_text())
        except Exception as e:  # noqa: BLE001
            bad.append((f"labels/{s}.json", repr(e)))
    for f in ("index.csv", "candidate_index.csv", "meta.json", "config_snapshot.yaml"):
        if not (DEC / f).exists():
            missing.append(f)
    chk["missing"], chk["invalid"] = missing, bad
    print(f"missing {len(missing)}, invalid {len(bad)}", missing[:5], bad[:5])
    assert not missing and not bad, "incomplete / invalid download; rerun scripts/stage3_download.sh"
    # ---------------- config / meta
    fn, fo = flat(yaml.safe_load((DEC / "config_snapshot.yaml").read_text())), flat(
        yaml.safe_load((REF / "config_snapshot.yaml").read_text()))
    chk["config_diff_290batch_vs_dec"] = {k: [fo.get(k), fn.get(k)] for k in sorted(set(fn) | set(fo)) if fo.get(k) != fn.get(k)}
    chk["meta_json"] = json.loads((DEC / "meta.json").read_text())
    print("config diff vs 290 batch:", chk["config_diff_290batch_vs_dec"])
    # ---------------- labels <-> index.csv
    assert all(labs[s]["scene_index"] == int(s.split("_")[1]) - 1 for s in stems)
    seeds = {tuple(labs[s]["seed_seq"]) for s in stems}
    chk["seed_seq_first"] = sorted({q[0] for q in seeds})
    chk["seed_seq_is_[20261202, scene_index]"] = all(tuple(labs[s]["seed_seq"]) == (20261202, labs[s]["scene_index"]) for s in stems)
    idx, cand = pd.read_csv(DEC / "index.csv"), pd.read_csv(DEC / "candidate_index.csv")
    rows = [dict(scene_index=L["scene_index"], drop_id=d["drop_id"], x=d["center_mm"][0], y=d["center_mm"][1],
                 dir=d["direction_deg"], a=d["impact_angle_deg"], W=d["width_mm"], L=d["length_mm"], trunc=bool(d["truncated"]),
                 X0=L["source_mm"][0], Y0=L["source_mm"][1]) for L in labs.values() for d in L["drops"]]
    J = pd.DataFrame(rows)
    m = J.merge(idx, on=["scene_index", "drop_id"], how="outer", indicator=True)
    b = m[m._merge == "both"]
    chk["label_vs_index"] = dict(merge={k: int(v) for k, v in m._merge.value_counts().items()},
                                 max_center_dx=float(max((b.x - b.center_mm_x).abs().max(), (b.y - b.center_mm_y).abs().max())),
                                 max_dir=float(np.abs(wrap180(b.dir - b.direction_deg)).max()),
                                 trunc_mismatch=int((b.trunc != b.truncated).sum()))
    chk["direction_away_from_source_max_abs_deg"] = float(np.abs(wrap180(J.dir - np.degrees(np.arctan2(J.y - J.Y0, J.x - J.X0)))).max())
    chk["W_over_L_minus_sin_alpha_max_abs"] = float(np.abs(J.W / J.L - np.sin(np.radians(J.a))).max())
    k2 = ["scene_index", "drop_id"]
    mc = idx.merge(cand[k2].assign(c=1), on=k2, how="left")
    chk["candidate_subset_of_index"] = bool(len(cand.merge(idx[k2], on=k2)) == len(cand))
    chk["candidate_all_non_truncated"] = bool((~mc[mc.c.notna()].truncated).all())
    print({k: chk[k] for k in ("seed_seq_first", "seed_seq_is_[20261202, scene_index]", "label_vs_index",
                               "direction_away_from_source_max_abs_deg", "candidate_subset_of_index")})
    # ---------------- canonical table + hashes
    rel = lambda p: str(Path(p).relative_to(ROOT))  # noqa: E731
    sc = []
    for s in stems:
        L = labs[s]
        i = L["scene_index"]
        h1, h2, shp = hashes(DEC / f"scenes/{s}.png")
        sc.append(dict(scene_index=i, scene_path=rel(DEC / f"scenes/{s}.png"), mask_path=rel(DEC / f"masks/{s}.png"),
                       label_path=rel(DEC / f"labels/{s}.json"), source_x_mm=L["source_mm"][0], source_y_mm=L["source_mm"][1],
                       source_z_mm=L["source_mm"][2], img_w=2100, img_h=2970, px_per_mm=10.0, num_drops=len(L["drops"]),
                       num_non_truncated=int(sum(not d["truncated"] for d in L["drops"])),
                       num_candidates=int((cand.scene_index == i).sum()), fold=-1, img_sha1=h1, img_px_md5=h2))
    SC = pd.DataFrame(sc)
    chk["duplicate_images_within_dec"] = int(len(SC) - SC.img_px_md5.nunique())
    src = SC[["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy()
    Dn = np.linalg.norm(src[:, None] - src[None], axis=2) + np.eye(N) * 1e9
    chk["within_dec_min_source_dist_mm"] = float(Dn.min())
    cent = {L["scene_index"]: np.array([d["center_mm"] for d in L["drops"]]) for L in labs.values()}
    ov = {}
    for bn in PREV:
        lb = labels(RAW / bn)
        S = np.array([L["source_mm"] for L in lb.values()], float)
        D = np.linalg.norm(src[:, None] - S[None], axis=2)
        n_id = 0
        for L in lb.values():
            cb = np.array([d["center_mm"] for d in L["drops"]])
            for cn in cent.values():
                if len(cb) and len(cn) and np.min(np.linalg.norm(cb[:, None] - cn[None], axis=2)) < 1e-4:
                    n_id += 1
        sha_prev, px_prev = set(), set()
        for p in sorted((RAW / bn / "scenes").glob("scene_*.png")):
            h1, h2, _ = hashes(p)
            sha_prev.add(h1)
            px_prev.add(h2)
        sq = {tuple(L["seed_seq"]) for L in lb.values()}
        ov[bn] = dict(n_scenes=len(lb), min_source_dist_mm=float(D.min()), n_pairs_source_within_1mm=int((D < 1).sum()),
                      n_scene_pairs_sharing_identical_drop_centre=n_id, shared_seed_seq=len(sq & seeds),
                      identical_file_sha1=int(SC.img_sha1.isin(sha_prev).sum()),
                      identical_pixels=int(SC.img_px_md5.isin(px_prev).sum()), n_prev_images=len(px_prev))
        print("overlap vs", bn, ov[bn])
    chk["overlap"] = ov
    chk["no_duplicates_or_leakage"] = bool(chk["duplicate_images_within_dec"] == 0 and all(
        v["n_pairs_source_within_1mm"] == 0 and v["identical_pixels"] == 0 and v["identical_file_sha1"] == 0
        and v["shared_seed_seq"] == 0 and v["n_scene_pairs_sharing_identical_drop_centre"] == 0 for v in ov.values()))
    # ---------------- distributions vs the 290 batch
    from scipy.stats import ks_2samp
    ref = pd.read_csv(META / "new10k_scenes_canonical.csv")
    chk["distributions_vs_290"] = {c: dict(dec_mean=float(SC[c].mean()), ref_mean=float(ref[c].mean()),
                                           dec_min=float(SC[c].min()), dec_max=float(SC[c].max()),
                                           ks_p=float(ks_2samp(SC[c], ref[c]).pvalue))
                                   for c in ("source_x_mm", "source_y_mm", "source_z_mm", "num_drops", "num_candidates")}
    for c, v in chk["distributions_vs_290"].items():
        print(f"{c:14s} dec {v['dec_mean']:8.2f} ref {v['ref_mean']:8.2f} KS p {v['ks_p']:.3f}")
    print("NO DUPLICATES / LEAKAGE:", chk["no_duplicates_or_leakage"])
    SC.to_csv(S3.DEC_CANON, index=False)
    OUT_CHK.write_text(json.dumps(chk, indent=1, default=str))
    print("wrote", S3.DEC_CANON, OUT_CHK)


META = ROOT / "data/meta"


def split():
    from sklearn.model_selection import train_test_split
    SC = pd.read_csv(S3.DEC_CANON).sort_values("scene_index")
    z = SC.source_z_mm.to_numpy()
    edges = np.quantile(z, np.linspace(0, 1, NZ + 1))
    zbin = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, NZ - 1)
    ids = SC.scene_index.to_numpy()
    tr, te = train_test_split(ids, test_size=N_TEST, stratify=zbin, random_state=SEED, shuffle=True)
    sp = {"testB": sorted(int(i) for i in te), "train_pool": sorted(int(i) for i in tr), "seed": SEED,
          "stratify": "Z0 quintiles", "id_column": "scene_index", "id_prefix": "dec",
          "id_convention": "scene_index = 0-based (label JSON / index.csv); file = scene_{scene_index+1:05d}.png",
          "dataset": str(DEC.relative_to(ROOT)), "canonical_csv": str(S3.DEC_CANON.relative_to(ROOT)),
          "method": "sklearn train_test_split(ids, test_size=100, stratify=zbin, random_state=42)",
          "zbin_edges_mm": edges.tolist(), "test_zbin_counts": np.bincount(zbin[np.isin(ids, te)], minlength=NZ).tolist(),
          "created": "2026-12-04, after the Step A frozen-model evaluation and before any training on dec scenes",
          "locked": True}
    if S3.DEC_SPLIT.exists():
        prev = json.loads(S3.DEC_SPLIT.read_text())
        assert prev["testB"] == sp["testB"], "LOCKED split differs -- refusing to overwrite"
        print("split exists and matches (locked)")
        return
    S3.DEC_SPLIT.write_text(json.dumps(sp, indent=1))
    print("wrote", S3.DEC_SPLIT, "testB zbins", sp["test_zbin_counts"], "testB Z0 mean %.1f vs pool %.1f" % (
        z[np.isin(ids, te)].mean(), z[~np.isin(ids, te)].mean()))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
