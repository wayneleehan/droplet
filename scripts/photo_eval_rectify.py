#!/usr/bin/env python
"""Rectification accuracy on the synthetic photos (cache/photo_sim, scripts/photo_sim.py): corner error vs GT,
orientation correctness, warnings, and page-level pixel error of the rectified page vs the clean render.

    python scripts/photo_eval_rectify.py [--subset photos|orient|all] [--rotate-from-gt]
    -> results/photo_pipeline/rectify_<subset>[_gtrot].csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import photo_rectify as PR  # noqa: E402

SIM = ROOT / "cache/photo_sim"
DEC = ROOT / "data/drive_raw/expanded_public_trial_10k_dec_20261202"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="all")
    ap.add_argument("--rotate-from-gt", action="store_true", help="pass the correct --rotate (user override test)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    gt = json.loads((SIM / "gt_corners.json").read_text())
    keys = [k for k in gt if a.subset == "all" or k.startswith(a.subset + "/")]
    if a.limit:
        keys = keys[: a.limit]
    rows = []
    for k in keys:
        g = gt[k]
        t0 = time.time()
        rgb = PR.load_photo(SIM / k)
        rot = g["page_top_rotate"] if a.rotate_from_gt else 0
        r = dict(file=k, rotate_given=rot, true_rotate=g["page_top_rotate"])
        try:
            out = PR.rectify(rgb, rotate=rot)
        except Exception as ex:                                  # noqa: BLE001
            r.update(error=str(ex))
            rows.append(r)
            print(k, "FAILED", ex)
            continue
        c, cg = np.asarray(out["corners"]), np.asarray(g["corners"])
        e = np.linalg.norm(c - cg, axis=1)
        e_any = min(np.linalg.norm(np.roll(c, s, 0) - cg, axis=1).max() for s in range(4))
        stem = Path(k).stem.split("_rot")[0].split("_exif")[0]
        clean = cv2.cvtColor(cv2.imread(str(DEC / "scenes" / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        # page-frame geometric error: map GT corners through the estimated homography
        pg = cv2.perspectiveTransform(cg[None].astype(np.float64), out["H"])[0]
        ref = np.array([[0, 0], [2100, 0], [2100, 2970], [0, 2970]], float) - 0.5
        # max over a grid of the page of the displacement (page px = 0.1 mm)
        Hg = cv2.getPerspectiveTransform(ref.astype(np.float32), cg.astype(np.float32))
        gx, gy = np.meshgrid(np.linspace(0, 2099, 15), np.linspace(0, 2969, 21))
        grid = np.stack([gx.ravel(), gy.ravel()], 1)[None]
        back = cv2.perspectiveTransform(cv2.perspectiveTransform(grid, Hg), out["H"])[0]
        disp = np.linalg.norm(back - grid[0], axis=1)
        diff = np.abs(out["page"].astype(np.float32) - clean.astype(np.float32)).mean()
        r.update(corner_err_mean_px=float(e.mean()), corner_err_max_px=float(e.max()), orient_ok=bool(e_any + 1 < e.max() or e.max() < 50),
                 corner_err_any_orient_max_px=float(e_any), page_disp_mean_mm=float(disp.mean() / 10),
                 page_disp_max_mm=float(disp.max() / 10), px_per_mm=out["px_per_mm"], method=out["info"].get("method"),
                 edge_rms_px=out["info"].get("edge_rms_px"), n_warn=len(out["warnings"]),
                 warnings=" | ".join(out["warnings"]), mean_abs_rgb_diff=float(diff), sec=time.time() - t0)
        rows.append(r)
        print(f"{k}: corner err mean {e.mean():.2f} max {e.max():.2f} px (any-orient {e_any:.2f}); page disp max "
              f"{disp.max() / 10:.3f} mm; {out['px_per_mm']:.1f} px/mm; {len(out['warnings'])} warn; {time.time() - t0:.1f}s",
              flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results/photo_pipeline" / f"rectify_{a.subset}{'_gtrot' if a.rotate_from_gt else ''}.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    ok = df[df.get("error").isna()] if "error" in df else df
    print(f"wrote {out}: n={len(df)} failures={len(df) - len(ok)}; corner err mean {ok.corner_err_mean_px.mean():.2f} px, "
          f"median of max {ok.corner_err_max_px.median():.2f}, worst {ok.corner_err_max_px.max():.2f}; orient ok {ok.orient_ok.mean():.2f}")


if __name__ == "__main__":
    main()
