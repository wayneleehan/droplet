#!/usr/bin/env python
"""Task 1 of the droplet-source benchmark: inspect the expanded_public_trial_2500
dataset, verify the coordinate convention, and write canonical scene table + 5-fold splits.

Run from the repository root:
    .venv/bin/python scripts/inspect_and_prepare.py

Reads (read-only):  data/drive_raw/expanded_public_trial_2500_20261111-105236/
Writes:             data/meta/coord_convention.json
                    data/meta/scenes_canonical.csv
                    data/meta/splits_5fold.json
                    logs/inspect_and_prepare.log
"""
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/drive_raw"
DS_NAME = "expanded_public_trial_2500_20261111-105236"
DS = RAW / DS_NAME
OTHER_BATCHES = [
    "acceptance_20261111-011330",
    "first_batch_20261111-015318",
    "second_batch_baseline_20261111-020116",
    "second_batch_public_reference_trial_20261111-020929",
]
META_OUT = ROOT / "data/meta"
LOG_OUT = ROOT / "logs/inspect_and_prepare.log"
SEED = 42
N_FOLDS = 5
N_ZBINS = 5


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def hdr(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def stats(x):
    x = np.abs(np.asarray(x, float))
    return dict(n=int(x.size), mean=float(x.mean()), median=float(np.median(x)),
                p95=float(np.percentile(x, 95)), max=float(x.max()))


def fmt(s):
    return f"n={s['n']} mean={s['mean']:.3g} median={s['median']:.3g} p95={s['p95']:.3g} max={s['max']:.3g}"


def load_png(p):
    return np.array(Image.open(p))


def main():
    META_OUT.mkdir(parents=True, exist_ok=True)
    LOG_OUT.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ files
    hdr("0. Files")
    print("dataset:", DS)
    for d in ["scenes", "masks", "satellite_masks", "labels", "crops"]:
        p = DS / d
        n = len(list(p.iterdir())) if p.exists() else None
        print(f"  {d:16s} exists={p.exists()} n_files={n}")
    for f in ["index.csv", "candidate_index.csv", "meta.json", "config_snapshot.yaml",
              "quality_summary.json"]:
        print(f"  {f:22s} exists={(DS / f).exists()}")
    for f in ["expanded2500_progress.json", "expanded2500_generation_plan.json"]:
        print(f"  ../{f:34s} exists={(RAW / f).exists()}")
    meta = json.load(open(DS / "meta.json"))
    qs = json.load(open(DS / "quality_summary.json"))
    print("meta.json keys:", list(meta.keys()), "| n_scenes =", meta.get("n_scenes"))
    print("quality_summary:", {k: qs[k] for k in qs if k in (
        "seed", "scenes", "raw_records", "candidate_records", "fully_hidden", "truncated",
        "duplicate_scenes_against_prior_batches", "candidate_rule", "calibration_status")})
    cfg_txt = (DS / "config_snapshot.yaml").read_text()
    try:
        import yaml
        cfg = yaml.safe_load(cfg_txt)
        print("config top-level keys:", list(cfg.keys()))
        print("config scene.spray:", cfg.get("scene", {}).get("spray"))
    except Exception as e:  # pragma: no cover
        cfg = None
        print("yaml parse failed:", e)
    # search for image-size / px_per_mm / paper-size keys
    size_words = ("px_per_mm", "mm_per_px", "dpi", "image_w", "image_h", "img_w", "img_h",
                  "width_px", "height_px", "paper_w", "paper_h", "paper_size", "page", "a4",
                  "resolution")

    def find_keys(obj, path=""):
        out = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                kp = f"{path}.{k}" if path else str(k)
                if any(w in str(k).lower() for w in size_words):
                    out.append((kp, v))
                out += find_keys(v, kp)
        elif isinstance(obj, list):
            for i, v in enumerate(obj[:3]):
                out += find_keys(v, f"{path}[{i}]")
        return out

    lab0 = json.load(open(DS / "labels/scene_00001.json"))
    for name, obj in [("label", lab0), ("meta.json", meta), ("config", cfg), ("quality_summary", qs),
                      ("generation_plan", json.load(open(RAW / "expanded2500_generation_plan.json")))]:
        print(f"  size/scale keys in {name}: {find_keys(obj) or 'NONE'}")

    # ------------------------------------------------------------------ schema
    hdr("1. Schema")
    print("label top-level keys:", sorted(lab0.keys()))
    for k, v in lab0.items():
        if k not in ("drops",):
            print(f"  {k}: {v}")
    print("drop keys:", sorted(lab0["drops"][0].keys()))
    print("example drop:", lab0["drops"][0])

    idx = pd.read_csv(DS / "index.csv")
    cand = pd.read_csv(DS / "candidate_index.csv")
    print(f"index.csv: {len(idx)} rows x {idx.shape[1]} cols; candidate_index.csv: {len(cand)} rows x {cand.shape[1]} cols")
    print("same columns:", list(idx.columns) == list(cand.columns))
    print("index columns:", list(idx.columns))
    print("scene_index range in index.csv:", idx.scene_index.min(), "-", idx.scene_index.max(),
          "| n unique:", idx.scene_index.nunique())
    print("crop_file example:", idx.crop_file.iloc[0], "| crops dir exists:", (DS / "crops").exists())

    scene_files = sorted((DS / "scenes").glob("scene_*.png"))
    n_scenes = len(scene_files)
    labels = {}
    for i in range(n_scenes):
        labels[i] = json.load(open(DS / f"labels/scene_{i + 1:05d}.json"))
    si_ok = all(labels[i]["scene_index"] == i for i in range(n_scenes))
    print(f"label scene_{{i+1:05d}}.json has scene_index == i (0-based) for all: {si_ok}")
    stems = [p.stem for p in scene_files]
    print("scene file stems contiguous 00001..%05d:" % n_scenes,
          stems == [f"scene_{i + 1:05d}" for i in range(n_scenes)])

    # labels vs index.csv
    rows = []
    for i, L in labels.items():
        X0, Y0, Z0 = L["source_mm"]
        for d in L["drops"]:
            rows.append(dict(scene_index=i, drop_id=d["drop_id"], instance_id=d["instance_id"],
                             x=d["center_mm"][0], y=d["center_mm"][1], dir=d["direction_deg"],
                             vx=d["impact_velocity_m_s"][0], vy=d["impact_velocity_m_s"][1],
                             b0=d["bbox_px"][0], b1=d["bbox_px"][1], b2=d["bbox_px"][2], b3=d["bbox_px"][3],
                             truncated=bool(d["truncated"]), X0=X0, Y0=Y0, Z0=Z0))
    J = pd.DataFrame(rows)
    print(f"label drops total: {len(J)} (index.csv rows {len(idx)})")
    m = J.merge(idx, on=["scene_index", "drop_id"], how="outer", indicator=True)
    print("label<->index merge on (scene_index, drop_id):", m["_merge"].value_counts().to_dict())
    both = m[m["_merge"] == "both"]
    diffs = {
        "instance_id": int((both.instance_id_x != both.instance_id_y).sum()),
        "center_x": float(np.abs(both.x - both.center_mm_x).max()),
        "center_y": float(np.abs(both.y - both.center_mm_y).max()),
        "direction": float(np.abs(wrap180(both.dir - both.direction_deg)).max()),
        "bbox": int(((both.b0 != both.bbox_px_x0) | (both.b1 != both.bbox_px_y0) |
                     (both.b2 != both.bbox_px_x1) | (both.b3 != both.bbox_px_y1)).sum()),
        "truncated": int((both.truncated_x != both.truncated_y).sum()),
    }
    print("label vs index mismatches (count or max abs diff):", diffs)
    print("instance_id == drop_id + 1 for all:", bool((idx.instance_id == idx.drop_id + 1).all()))
    disc = pd.DataFrame([labels[i]["discarded"] for i in labels]).sum().to_dict()
    print("label 'discarded' totals over scenes:", disc)
    seeds = [tuple(labels[i]["seed_seq"]) for i in labels]
    print("seed_seq examples:", seeds[:3], "... unique:", len(set(seeds)))
    print("modes:", set(labels[i]["mode"] for i in labels), "rulesets:", set(labels[i]["ruleset"] for i in labels))

    # masks
    hdr("1b. Masks / satellite masks / images")
    sizes, mask_info = set(), []
    dtypes, sdtypes = set(), set()
    mask_area = {}
    mask_bbox = {}
    sat_info = []
    for i in range(n_scenes):
        img = Image.open(scene_files[i])
        sizes.add((img.size, img.mode))
        M = load_png(DS / f"masks/scene_{i + 1:05d}.png")
        S = load_png(DS / f"satellite_masks/scene_{i + 1:05d}.png")
        dtypes.add((str(M.dtype), M.shape))
        sdtypes.add((str(S.dtype), S.shape))
        ids_csv = set(idx.loc[idx.scene_index == i, "instance_id"])
        ids_m = set(np.unique(M)) - {0}
        ids_s = set(np.unique(S)) - {0}
        cnt = np.bincount(M.ravel())
        objs = ndimage.find_objects(M.astype(np.int32))
        for iid in ids_m:
            mask_area[(i, iid)] = int(cnt[iid])
            sl = objs[iid - 1]
            mask_bbox[(i, iid)] = (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
        sat_cnt = idx.loc[idx.scene_index == i].set_index("instance_id").satellite_count
        has_sat = set(sat_cnt[sat_cnt > 0].index)
        sat_overlap_main = int(((S > 0) & (M > 0)).sum())
        sat_same = int(((S > 0) & (M == S)).sum())
        mask_info.append(dict(scene=i, max_id=int(M.max()), n_ids_mask=len(ids_m), n_csv=len(ids_csv),
                              missing=sorted(ids_csv - ids_m), extra=sorted(ids_m - ids_csv)))
        sat_info.append(dict(scene=i, n_sat_parents=len(ids_s), sat_not_in_csv=len(ids_s - ids_csv),
                             parents_with_satcount=len(ids_s & has_sat),
                             satcount_but_absent=len(has_sat - ids_s), sat_without_count=len(ids_s - has_sat),
                             sat_px=int((S > 0).sum()), sat_px_on_main=sat_overlap_main,
                             sat_px_on_same_main=sat_same))
    print("scene PNG (size WxH, mode):", sizes)
    print("mask dtype/shape(HxW):", dtypes, "| satellite dtype/shape:", sdtypes)
    MI = pd.DataFrame(mask_info)
    print("mask: 2-D single-channel => each pixel holds exactly one instance id (0 = background)")
    print("mask max id == n CSV rows in scene for all scenes:", bool((MI.max_id <= MI.n_csv).all()),
          "| ids in mask but not CSV (total):", int(MI.extra.map(len).sum()))
    missing = [(r.scene, iid) for r in MI.itertuples() for iid in r.missing]
    print(f"instances in CSV absent from mask (fully occluded): {len(missing)} -> {missing}")
    if missing:
        miss_df = idx.set_index(["scene_index", "instance_id"]).loc[missing]
        print("  their truncated flags:", miss_df.truncated.tolist())
    SI = pd.DataFrame(sat_info)
    print("satellite mask: value = parent instance id; totals:",
          SI.drop(columns="scene").sum().to_dict())
    print("  -> satellite pixels drawn on top of main-mask pixels:",
          f"{SI.sat_px_on_main.sum()} of {SI.sat_px.sum()} px "
          f"({SI.sat_px_on_same_main.sum()} where main id == parent id)")

    # visible area & mask-derived bbox vs bbox_px
    idx["mask_area_px"] = [mask_area.get((s, iid), 0) for s, iid in zip(idx.scene_index, idx.instance_id)]
    vis = idx[idx.mask_area_px > 0]
    print("visible mask area px: min/median/max =",
          int(vis.mask_area_px.min()), int(vis.mask_area_px.median()), int(vis.mask_area_px.max()))
    mb = np.array([mask_bbox[(s, iid)] for s, iid in zip(vis.scene_index, vis.instance_id)])
    bb = vis[["bbox_px_x0", "bbox_px_y0", "bbox_px_x1", "bbox_px_y1"]].to_numpy()
    d = mb - bb
    print("mask-derived bbox [x0,y0,x1(excl),y1(excl)] minus bbox_px: per-coord median",
          np.median(d, 0).tolist(), "| exact-match fraction:", float((np.abs(d).max(1) == 0).mean()),
          "| within 2px:", float((np.abs(d).max(1) <= 2).mean()))
    nt_vis = vis[~vis.truncated]
    dnt = d[~vis.truncated.to_numpy()]
    print("  (non-truncated only) within 2px:", float((np.abs(dnt).max(1) <= 2).mean()),
          "| mask bbox inside bbox_px (occlusion shrinks):",
          float(((dnt[:, 0] >= 0) & (dnt[:, 1] >= 0) & (dnt[:, 2] <= 0) & (dnt[:, 3] <= 0)).mean()))

    # candidate vs index
    hdr("1c. candidate_index.csv vs index.csv")
    key = ["scene_index", "drop_id"]
    mc = idx.merge(cand[key].assign(in_cand=True), on=key, how="left")
    mc["in_cand"] = mc["in_cand"].notna()
    print("candidate rows all present in index:", len(cand.merge(idx[key], on=key)) == len(cand))
    cand_full = cand.merge(idx.drop(columns=["mask_area_px"]), on=key, suffixes=("", "_idx"))
    same_vals = all((cand_full[c].astype(str) == cand_full[c + "_idx"].astype(str)).all()
                    for c in cand.columns if c not in key)
    print("candidate rows identical in all columns to index rows:", same_vals)
    rule = (~mc.truncated) & (mc.mask_area_px > 0)
    print("candidate == (truncated==False AND visible in mask):", bool((rule == mc.in_cand).all()),
          f"| rule count {int(rule.sum())} vs candidate {len(cand)}")
    print("non-candidate breakdown: truncated:", int(mc.truncated.sum()),
          "| non-truncated but fully hidden:", int(((~mc.truncated) & (mc.mask_area_px == 0)).sum()),
          "| truncated and hidden:", int((mc.truncated & (mc.mask_area_px == 0)).sum()))
    per = idx.groupby("scene_index").agg(n=("drop_id", "size"), trunc=("truncated", "sum"))
    per["non_trunc"] = per.n - per.trunc
    print("per-scene drops: min/median/max", per.n.min(), per.n.median(), per.n.max(),
          "| truncated per scene min/median/max", per.trunc.min(), per.trunc.median(), per.trunc.max(),
          "| non-truncated min/median/max", per.non_trunc.min(), per.non_trunc.median(), per.non_trunc.max())
    print("totals: drops", int(per.n.sum()), "truncated", int(per.trunc.sum()),
          "non-truncated", int(per.non_trunc.sum()))
    print("per-scene table (scene_index: n/trunc):",
          " ".join(f"{s}:{r.n}/{r.trunc}" for s, r in per.iterrows()))

    # ---------------------------------------------------------- coordinates
    hdr("2. Coordinate convention")
    W_px, H_px = next(iter(sizes))[0]
    PX = 10.0
    W_mm, H_mm = W_px / PX, H_px / PX
    print(f"image size from PNGs: W={W_px} H={H_px} px; assumed {1 / PX} mm/px -> page {W_mm} x {H_mm} mm (A4)")
    print("center_mm ranges: x [%.2f, %.2f], y [%.2f, %.2f]" % (J.x.min(), J.x.max(), J.y.min(), J.y.max()))
    phi = np.degrees(np.arctan2(J.y - J.Y0, J.x - J.X0))
    hyps = {
        "away_yup": phi,
        "toward_yup": phi + 180.0,
        "away_ydown": -phi,
        "toward_ydown": -phi + 180.0,
    }
    nt = ~J.truncated.to_numpy()
    angle_stats = {}
    for name, h in hyps.items():
        e = wrap180(J.dir.to_numpy() - h)
        angle_stats[name] = dict(all=stats(e), non_truncated=stats(e[nt]))
        print(f"  {name:13s} all: {fmt(angle_stats[name]['all'])}")
        print(f"  {'':13s} non-trunc: {fmt(angle_stats[name]['non_truncated'])}")
    best = min(angle_stats, key=lambda k: angle_stats[k]["all"]["mean"])
    print("VERDICT:", best)
    ev = wrap180(J.dir - np.degrees(np.arctan2(J.vy, J.vx)))
    vel_stats = stats(ev)
    print("direction_deg vs atan2(impact_vy, impact_vx):", fmt(vel_stats))
    # perpendicular distance of source from each drop ray (mm)
    th = np.radians(J.dir)
    perp = np.abs((J.X0 - J.x) * np.sin(th) - (J.Y0 - J.y) * np.cos(th))
    perp_stats = stats(perp)
    print("perpendicular distance of (X0,Y0) to drop ray lines (mm):", fmt(perp_stats))

    # bbox mapping
    zero = (J.b0 == 0) & (J.b1 == 0) & (J.b2 == 0) & (J.b3 == 0)
    print(f"bbox_px == [0,0,0,0] (fully hidden instances): {int(zero.sum())}; these are excluded below")
    print("NOTE: bbox_px equals the bbox of the VISIBLE instance-mask pixels (x1,y1 exclusive), i.e. it is "
          "clipped by occlusion and page edges; it is not the geometric stain extent.")
    J = J[~zero].reset_index(drop=True)
    phi_v = np.degrees(np.arctan2(J.y - J.Y0, J.x - J.X0))
    th = np.radians(J.dir)
    nt = ~J.truncated.to_numpy()
    bcx = (J.b0 + J.b2) / 2.0
    bcy = (J.b1 + J.b3) / 2.0
    rx = bcx - PX * J.x
    ry = bcy - (H_px - PX * J.y)
    ry_noflip = bcy - PX * J.y
    print("bbox ordering: x0<x1 all:", bool((J.b0 < J.b2).all()), "| y0<y1 all:", bool((J.b1 < J.b3).all()),
          "| within image all:", bool(((J.b0 >= 0) & (J.b1 >= 0) & (J.b2 <= W_px) & (J.b3 <= H_px)).all()))
    inside = (PX * J.x >= J.b0) & (PX * J.x <= J.b2) & (H_px - PX * J.y >= J.b1) & (H_px - PX * J.y <= J.b3)
    print("bbox center - (10x, 2970-10y) px residual:")
    print("  x all:", fmt(stats(rx)), "| non-trunc:", fmt(stats(rx[nt])))
    print("  y all:", fmt(stats(ry)), "| non-trunc:", fmt(stats(ry[nt])))
    print("  (y without flip, 10y: median |res| = %.1f px -> flip confirmed)" % np.median(np.abs(ry_noflip)))
    print("  center_mm-mapped point inside bbox: all %.4f, non-trunc %.4f" % (inside.mean(), inside[nt].mean()))
    big = np.hypot(rx, ry)
    print("  |residual| > 30 px: %d (all), %d (non-trunc); > 50 px: %d -- occlusion-clipped bboxes"
          % ((big > 30).sum(), (big[nt] > 30).sum(), (big > 50).sum()))
    # signed offset along flight direction (bbox includes the tail, which trails behind? check sign)
    along = rx * np.cos(th) + (-ry) * np.sin(th)  # y-up components
    print("  signed residual along flight direction (px, y-up): non-trunc median %.2f, mean %.2f"
          % (np.median(along[nt]), np.mean(along[nt])))
    bbox_stats = dict(n_zero_bbox_excluded=int(zero.sum()),
                      note="bbox_px = bbox of visible mask pixels (occlusion/page clipped), x1/y1 exclusive",
                      x_all=stats(rx), y_all=stats(ry), x_non_truncated=stats(rx[nt]),
                      y_non_truncated=stats(ry[nt]), center_inside_bbox_frac=float(inside.mean()),
                      along_flight_median_px_non_truncated=float(np.median(along[nt])))

    # D4 numeric verification with actual mask arrays on scene 0 (instance centroids)
    M0 = load_png(DS / "masks/scene_00001.png").astype(np.int32)
    ids0 = [iid for iid in np.unique(M0) if iid > 0]
    def centroids_mm(M):
        Hh = M.shape[0]
        cs = ndimage.center_of_mass(np.ones_like(M), M, ids0)
        return np.array([[(c + 0.5) / PX, (Hh - (r + 0.5)) / PX] for r, c in cs])
    c0 = centroids_mm(M0)
    x, y = c0[:, 0], c0[:, 1]
    tests = {
        "hflip (np.fliplr)": (np.fliplr(M0), np.c_[W_mm - x, y]),
        "vflip (np.flipud)": (np.flipud(M0), np.c_[x, H_mm - y]),
        "rot90_ccw (np.rot90 k=1)": (np.rot90(M0, 1), np.c_[H_mm - y, x]),
        "rot90_cw (np.rot90 k=-1)": (np.rot90(M0, -1), np.c_[y, W_mm - x]),
        "rot180 (np.rot90 k=2)": (np.rot90(M0, 2), np.c_[W_mm - x, H_mm - y]),
        "transpose (M.T)": (M0.T, np.c_[H_mm - y, W_mm - x]),
        "anti_transpose (rot90(M,2).T)": (np.rot90(M0, 2).T, np.c_[y, x]),
    }
    d4_check = {}
    for name, (Mt, pred) in tests.items():
        err = float(np.abs(centroids_mm(Mt) - pred).max())
        d4_check[name] = {"max_abs_err_mm": err, "shape_HxW": list(Mt.shape)}
        print(f"  D4 check {name:30s} new HxW={Mt.shape} max centroid err {err:.2e} mm")

    conv = {
        "dataset": str(DS.relative_to(ROOT)),
        "px_per_mm": PX,
        "mm_per_px": 1.0 / PX,
        "img_w": int(W_px), "img_h": int(H_px),
        "page_w_mm": W_mm, "page_h_mm": H_mm, "page": "A4 portrait",
        "source": "image size verified from all PNGs; px_per_mm not stored in any label/meta/config key "
                  "(inferred from page size and verified by bbox residuals)",
        "x_px": "x_px = px_per_mm * x_mm",
        "y_px": "y_px = img_h - px_per_mm * y_mm",
        "x_mm_from_px": "x_mm = x_px / px_per_mm",
        "y_mm_from_px": "y_mm = (img_h - y_px) / px_per_mm",
        "y_flip": True,
        "mm_frame": "origin at bottom-left page corner, x right, y up",
        "bbox_px_order": "[x0, y0, x1, y1] pixel coords (y down), x1/y1 exclusive; = bbox of visible mask pixels of the instance (clipped by occlusion and page edge); [0,0,0,0] for fully hidden instances",
        "source_mm": "[X0, Y0, Z0] mm; X0,Y0 in the page mm frame (may lie off-page), Z0 = height above paper",
        "direction_deg": {
            "semantics": "flight direction, pointing AWAY from the source",
            "definition": "atan2(vy, vx) of impact velocity in the mm y-up frame, degrees, range (-180,180]",
            "relation": "direction_deg == atan2(y_i - Y0, x_i - X0) (degrees, mm frame)",
            "best_hypothesis": best,
        },
        "angle_discrepancy_deg": angle_stats,
        "direction_vs_impact_velocity_deg": vel_stats,
        "source_perp_distance_to_rays_mm": perp_stats,
        "bbox_center_residual_px": bbox_stats,
        "augmentation_rules_mm_frame": {
            "_note": "W=page_w_mm, H=page_h_mm of the ORIGINAL page. theta=direction_deg; apply the same "
                     "point rule to drop centers and to source (X0,Y0); Z0 unchanged. Rotations by 90 deg "
                     "swap the page to 2970x2100 px (W' = H = 297 mm, H' = W = 210 mm); only rot180, hflip, "
                     "vflip keep the 2100x2970 size. Rules verified numerically on mask centroids.",
            "identity": {"x": "x", "y": "y", "theta": "theta", "new_wh_mm": "(W, H)", "numpy": "M"},
            "hflip": {"x": "W - x", "y": "y", "theta": "180 - theta", "new_wh_mm": "(W, H)",
                      "numpy": "np.fliplr(M)"},
            "vflip": {"x": "x", "y": "H - y", "theta": "-theta", "new_wh_mm": "(W, H)",
                      "numpy": "np.flipud(M)"},
            "rot180": {"x": "W - x", "y": "H - y", "theta": "theta + 180", "new_wh_mm": "(W, H)",
                       "numpy": "np.rot90(M, 2)"},
            "rot90_ccw": {"x": "H - y", "y": "x", "theta": "theta + 90", "new_wh_mm": "(H, W)",
                          "numpy": "np.rot90(M, 1)"},
            "rot90_cw": {"x": "y", "y": "W - x", "theta": "theta - 90", "new_wh_mm": "(H, W)",
                         "numpy": "np.rot90(M, -1)"},
            "transpose": {"x": "H - y", "y": "W - x", "theta": "-90 - theta", "new_wh_mm": "(H, W)",
                          "numpy": "M.T (pixel transpose; main-diagonal of the pixel grid = anti-diagonal in mm y-up)"},
            "anti_transpose": {"x": "y", "y": "x", "theta": "90 - theta", "new_wh_mm": "(H, W)",
                               "numpy": "np.rot90(M, 2).T"},
            "arbitrary_rotation_ccw_by_a_about_(cx,cy)": {
                "x": "cx + (x-cx)cos a - (y-cy) sin a", "y": "cy + (x-cx) sin a + (y-cy) cos a",
                "theta": "theta + a", "note": "a CCW in mm y-up frame == CCW as displayed"},
            "numeric_check": d4_check,
        },
        "scene_index": "0-based in CSV/JSON; file scene_{scene_index+1:05d}.png",
        "instance_id": "instance_id = drop_id + 1; mask value = instance_id; 0 = background",
    }
    with open(META_OUT / "coord_convention.json", "w") as f:
        json.dump(conv, f, indent=2)

    # ----------------------------------------------------- canonical scenes
    hdr("3. scenes_canonical.csv")
    rel = lambda p: str(Path(p).relative_to(ROOT))
    sc = []
    for i in range(n_scenes):
        L = labels[i]
        X0, Y0, Z0 = L["source_mm"]
        sc.append(dict(scene_index=i,
                       scene_path=rel(DS / f"scenes/scene_{i + 1:05d}.png"),
                       mask_path=rel(DS / f"masks/scene_{i + 1:05d}.png"),
                       label_path=rel(DS / f"labels/scene_{i + 1:05d}.json"),
                       source_x_mm=X0, source_y_mm=Y0, source_z_mm=Z0,
                       img_w=int(W_px), img_h=int(H_px), px_per_mm=PX,
                       num_drops=len(L["drops"]),
                       num_non_truncated=int(sum(not d["truncated"] for d in L["drops"]))))
    SC = pd.DataFrame(sc)
    print("source_z_mm: min %.1f max %.1f mean %.1f" % (SC.source_z_mm.min(), SC.source_z_mm.max(),
                                                       SC.source_z_mm.mean()))
    print("source_x_mm: min %.1f max %.1f | source_y_mm: min %.1f max %.1f" % (
        SC.source_x_mm.min(), SC.source_x_mm.max(), SC.source_y_mm.min(), SC.source_y_mm.max()))
    onpage = ((SC.source_x_mm >= 0) & (SC.source_x_mm <= W_mm) & (SC.source_y_mm >= 0) & (SC.source_y_mm <= H_mm))
    print(f"sources with (X0,Y0) on the page: {int(onpage.sum())}/{n_scenes}")

    # ----------------------------------------------------- folds
    hdr("4. 5-fold split (scene = unit, stratified on source_z quantile bins)")
    z = SC.source_z_mm.to_numpy()
    edges = np.quantile(z, np.linspace(0, 1, N_ZBINS + 1))
    zbin = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, N_ZBINS - 1)
    print("z bin edges (mm):", np.round(edges, 2).tolist(), "| bin counts:", np.bincount(zbin).tolist())
    try:
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        splitter = "sklearn.model_selection.StratifiedKFold(n_splits=5, shuffle=True, random_state=42)"
        folds = np.full(n_scenes, -1)
        for k, (_, va) in enumerate(skf.split(np.zeros(n_scenes), zbin)):
            folds[va] = k
    except ImportError:
        splitter = "manual numpy stratified k-fold (seed 42): per-bin shuffle, round-robin"
        rng = np.random.default_rng(SEED)
        folds = np.full(n_scenes, -1)
        off = 0
        for b in range(N_ZBINS):
            ids = rng.permutation(np.where(zbin == b)[0])
            folds[ids] = (np.arange(len(ids)) + off) % N_FOLDS
            off += len(ids)
    print("splitter:", splitter)
    SC["fold"] = folds
    SC.to_csv(META_OUT / "scenes_canonical.csv", index=False)
    splits = {
        "dataset": str(DS.relative_to(ROOT)),
        "n_scenes": n_scenes, "n_folds": N_FOLDS, "seed": SEED, "splitter": splitter,
        "unit": "scene (all drops of a scene share one fold; no leakage by construction)",
        "strata": {"variable": "source_z_mm", "n_bins": N_ZBINS, "method": "quantile bins",
                   "edges_mm": edges.tolist(), "bin_counts": np.bincount(zbin).tolist()},
        "folds": {},
    }
    for k in range(N_FOLDS):
        va = SC.scene_index[SC.fold == k].tolist()
        tr = SC.scene_index[SC.fold != k].tolist()
        assert not set(va) & set(tr)
        splits["folds"][str(k)] = {"train": tr, "val": va}
        f = SC[SC.fold == k]
        print(f"fold {k}: n_val={len(va):2d} n_train={len(tr):2d} drops={f.num_drops.sum():4d} "
              f"non_trunc={f.num_non_truncated.sum():4d} | z mean {f.source_z_mm.mean():6.1f} "
              f"std {f.source_z_mm.std():5.1f} min {f.source_z_mm.min():6.1f} max {f.source_z_mm.max():6.1f} "
              f"| x [{f.source_x_mm.min():7.1f},{f.source_x_mm.max():7.1f}] std {f.source_x_mm.std():5.1f} "
              f"| y [{f.source_y_mm.min():7.1f},{f.source_y_mm.max():7.1f}] std {f.source_y_mm.std():5.1f} "
              f"| zbins {np.bincount(zbin[SC.fold == k], minlength=N_ZBINS).tolist()}")
    allval = sorted(sum((splits["folds"][str(k)]["val"] for k in range(N_FOLDS)), []))
    print("val sets partition all scenes:", allval == list(range(n_scenes)))
    with open(META_OUT / "splits_5fold.json", "w") as f:
        json.dump(splits, f, indent=2)

    # ----------------------------------------------------- cross-batch overlap
    hdr("5. Cross-batch overlap check")
    tgt_src = SC[["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy()
    tgt_seed = [tuple(labels[i]["seed_seq"]) for i in range(n_scenes)]
    tgt_centers = {i: np.array([d["center_mm"] for d in labels[i]["drops"]]) for i in range(n_scenes)}
    overlaps = []
    for b in OTHER_BATCHES:
        lp = sorted((RAW / b / "labels").glob("*.json"))
        srcs, sds = [], []
        for p in lp:
            Lb = json.load(open(p))
            srcs.append(Lb.get("source_mm"))
            sds.append(tuple(Lb.get("seed_seq", [])))
            if Lb.get("source_mm") is not None:
                dd = np.linalg.norm(tgt_src - np.array(Lb["source_mm"]), axis=1)
                j = int(dd.argmin())
                if dd[j] < 1e-3:
                    overlaps.append((b, p.name, j))
            # drop-center overlap
            cb = np.array([d["center_mm"] for d in Lb.get("drops", [])])
            for i in range(n_scenes):
                if len(cb) and len(tgt_centers[i]):
                    dmin = np.min(np.linalg.norm(cb[:, None] - tgt_centers[i][None], axis=2))
                    if dmin < 1e-4:
                        overlaps.append((b, p.name, i, "drop_center"))
        S_b = np.array([s for s in srcs if s is not None], float)
        mind = np.min(np.linalg.norm(tgt_src[:, None] - S_b[None], axis=2)) if len(S_b) else np.nan
        seed_ov = set(sds) & set(tgt_seed)
        print(f"  {b}: {len(lp)} labels, seeds {sorted(set(s[0] for s in sds if s))}, "
              f"min source distance to target {mind:.3f} mm, shared seed_seq: {len(seed_ov)}")
    print("overlaps (source within 1e-3 mm or identical drop center):", overlaps or "NONE")

    # ----------------------------------------------------- summary
    hdr("COORDINATE CONVENTION REPORT")
    a = angle_stats[best]["all"]
    print(f"Page: A4 portrait {W_px}x{H_px} px (WxH), {PX} px/mm -> {W_mm}x{H_mm} mm")
    print(f"x_px = {PX}*x_mm ; y_px = {H_px} - {PX}*y_mm   (mm frame y-up, origin bottom-left)")
    print(f"direction_deg = atan2(y_i - Y0, x_i - X0) [away from source, mm y-up]: "
          f"mean {a['mean']:.2e} median {a['median']:.2e} p95 {a['p95']:.2e} max {a['max']:.2e} deg")
    for k in hyps:
        if k != best:
            print(f"  rejected {k}: mean {angle_stats[k]['all']['mean']:.1f} deg")
    print(f"direction_deg vs atan2(impact v): max {vel_stats['max']:.2e} deg; "
          f"source-to-ray perp distance max {perp_stats['max']:.2e} mm")
    print(f"bbox center residual (non-trunc): |dx| median {bbox_stats['x_non_truncated']['median']:.1f} px, "
          f"|dy| median {bbox_stats['y_non_truncated']['median']:.1f} px; "
          f"mapped center inside bbox {bbox_stats['center_inside_bbox_frac']:.3f}")
    print("Rotations by 90 deg turn the page into 2970x2100 px (297x210 mm); see coord_convention.json")
    print("\nWrote:", META_OUT / "coord_convention.json", META_OUT / "scenes_canonical.csv",
          META_OUT / "splits_5fold.json", LOG_OUT, sep="\n  ")


if __name__ == "__main__":
    buf = io.StringIO()
    real = sys.stdout
    sys.stdout = Tee(real, buf)
    try:
        main()
    finally:
        sys.stdout = real
        LOG_OUT.parent.mkdir(parents=True, exist_ok=True)
        LOG_OUT.write_text(buf.getvalue())
