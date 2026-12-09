#!/usr/bin/env python
"""Summarise the photo-pipeline tests -> results/photo_pipeline/summary.{md,json}.

Inputs (all on synthetic testB-100, never trained on):
  results/photo_pipeline/testA_clean*.csv      predict_photos.py --already-rectified on the original PNGs (4 variants)
  results/photo_pipeline/testB_photos*.csv     predict_photos.py on cache/photo_sim/photos (full photo path)
  results/photo_pipeline/rectify_*.csv         photo_eval_rectify.py (corner errors / orientation)
  results/stage3/ens_N561_ens15_{notta,tta}.csv  Stage 3 reference
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402

R = ROOT / "results/photo_pipeline"
VARS = ["synthetic_notta", "synthetic_tta", "real_notta", "real_tta"]


def load(stem):
    out = {}
    for p in sorted(R.glob(f"{stem}*.csv")):
        if p.stem != stem and not p.stem.startswith(stem + "__"):
            continue
        d = pd.read_csv(p)
        v = f"{d.edge_mode.iloc[0]}_{'tta' if bool(d.tta.iloc[0]) else 'notta'}"
        d["id"] = d.file.str.replace(r"\.(png|jpg)$", "", regex=True)
        out[v] = d.set_index("id")
    return {v: out[v] for v in VARS if v in out}


def met(e):
    lo, hi = C.bootstrap_mean_ci(e)
    return dict(mean=float(np.mean(e)), median=float(np.median(e)), ci_lo=lo, ci_hi=hi, n=int(len(e)))


def main():
    L, J = [], {}
    A = L.append
    A("# Photo pipeline tests (synthetic testB-100; no retraining; Stage 3 Phase 3 15-model ensemble)\n")
    # ---- test (a)
    ta = load("testA_clean")
    ref = {t: pd.read_csv(ROOT / f"results/stage3/ens_N561_ens15_{t}.csv") for t in ("notta", "tta")}
    A("## (a) --already-rectified on the original scene PNGs\n")
    A("| variant | E_3D mean [CI] | median | E_XY | abs dZ | Z bias | mean K | max abs diff vs Stage 3 per-scene pred (mm) |")
    A("|---|---|---|---|---|---|---|---|")
    for v, d in ta.items():
        m = met(d.E_3D)
        diff = ""
        if v.startswith("synthetic"):
            r = ref["tta" if v.endswith("_tta") else "notta"]
            r = r[r.set == "testB"].copy()
            r["id"] = r.id.str.replace("dec:", "").astype(int).map(lambda i: f"scene_{i + 1:05d}")
            r = r.set_index("id").loc[d.index]
            mx = float(np.abs(d[["X0_mm", "Y0_mm", "Z0_mm"]].values - r[["pred_x", "pred_y", "pred_z"]].values).max())
            diff = f"{mx:.2e} (Stage 3 E_3D {r.E_3D.mean():.3f})"
            m["max_abs_diff_vs_stage3"] = mx
        J[f"testA_{v}"] = m
        A(f"| {v} | {m['mean']:.3f} [{m['ci_lo']:.2f}, {m['ci_hi']:.2f}] | {m['median']:.2f} | {d.E_XY.mean():.2f} | "
          f"{d.absdZ.mean():.2f} | {d.dZ.mean():+.2f} | {d.n_detections.mean():.1f} | {diff} |")
    # ---- edge rule cost
    A("\n## Edge-margin rule cost (clean pages, paired over the 100 scenes, real - synthetic)\n")
    A("| TTA | synthetic E_3D | real E_3D | diff [CI] | Wilcoxon p | E_XY syn/real | abs dZ syn/real | K syn/real |")
    A("|---|---|---|---|---|---|---|---|")
    for t in ("notta", "tta"):
        s, r = ta.get(f"synthetic_{t}"), ta.get(f"real_{t}")
        if s is None or r is None:
            continue
        r = r.loc[s.index]
        p = C.paired(r.E_3D.values, s.E_3D.values)
        J[f"edge_cost_{t}"] = p
        A(f"| {t} | {s.E_3D.mean():.3f} | {r.E_3D.mean():.3f} | {p['mean_diff']:+.3f} [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}] | "
          f"{p['wilcoxon_p']:.2g} | {s.E_XY.mean():.2f} / {r.E_XY.mean():.2f} | {s.absdZ.mean():.2f} / {r.absdZ.mean():.2f} | "
          f"{s.n_detections.mean():.1f} / {r.n_detections.mean():.1f} |")
    # ---- test (b)
    tb = load("testB_photos")
    if tb:
        A("\n## (b) Full photo path on synthetic photos (cache/photo_sim/photos)\n")
        A("| variant | photo E_3D [CI] | median | clean E_3D | photo - clean [CI] | Wilcoxon p | failed | with warnings |")
        A("|---|---|---|---|---|---|---|---|")
        for v, d in tb.items():
            c = ta.get(v)
            ok = d[d.E_3D.notna()]
            m = met(ok.E_3D)
            row = f"| {v} | {m['mean']:.3f} [{m['ci_lo']:.2f}, {m['ci_hi']:.2f}] | {m['median']:.2f} | "
            if c is not None:
                cc = c.loc[ok.index]
                p = C.paired(ok.E_3D.values, cc.E_3D.values)
                m["vs_clean"] = p
                dp = np.abs(ok[["X0_mm", "Y0_mm", "Z0_mm"]].values - cc[["X0_mm", "Y0_mm", "Z0_mm"]].values)
                m["pred_shift_vs_clean_median_mm"] = float(np.median(np.linalg.norm(dp, axis=1)))
                row += (f"{cc.E_3D.mean():.3f} | {p['mean_diff']:+.3f} [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}] | "
                        f"{p['wilcoxon_p']:.2g} | ")
            else:
                row += " | | | "
            m["failed"] = int(d.E_3D.isna().sum())
            m["n_warn"] = int(d.warnings.fillna("").ne("").sum())
            row += f"{m['failed']} | {m['n_warn']} |"
            J[f"testB_{v}"] = m
            A(row)
        d0 = next(iter(tb.values()))
        w = d0.warnings.fillna("")
        A(f"\nWarnings ({int(w.ne('').sum())} photos): low resolution {int(w.str.contains('low resolution').sum())}, "
          f"low confidence {int(w.str.contains('low confidence').sum())}, orientation {int(w.str.contains('orientation').sum())}, "
          f"strong perspective {int(w.str.contains('perspective').sum())}.")
    # ---- rectification
    for sub, lab in (("photos", "upright synthetic photos"), ("orient", "rotated / EXIF photos, default rule (rotate 0)"),
                     ("orient_gtrot", "rotated photos with the correct --rotate")):
        p = R / f"rectify_{sub}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        ok = d[d.corner_err_max_px.notna()] if "corner_err_max_px" in d else d.iloc[:0]
        A(f"\n## Rectification: {lab} (n={len(d)})\n")
        A(f"- failures: {len(d) - len(ok)}; corner error mean {ok.corner_err_mean_px.mean():.3f} px, max-corner median "
          f"{ok.corner_err_max_px.median():.3f}, worst {ok.corner_err_max_px.max():.2f} px (orientation-agnostic worst "
          f"{ok.corner_err_any_orient_max_px.max():.2f} px); page displacement max {ok.page_disp_max_mm.max():.3f} mm; "
          f"mean |RGB| diff to the clean render {ok.mean_abs_rgb_diff.mean():.2f}; {ok.sec.mean():.1f} s/photo")
        cor = ok.corner_err_max_px < 5
        J[f"rectify_{sub}"] = dict(n=int(len(d)), failures=int(len(d) - len(ok)), corner_err_mean=float(ok.corner_err_mean_px.mean()),
                                   corner_err_max_worst=float(ok.corner_err_max_px.max()), orientation_correct=int(cor.sum()))
        if sub != "photos":
            ok = ok.copy()
            ok["kind"] = ok.file.str.extract(r"_(rot90cw|rot90ccw|rot180|exif\d)\.jpg")[0]
            for k, g in ok.groupby("kind"):
                A(f"  - {k}: page top correct in {int((g.corner_err_max_px < 5).sum())}/{len(g)}"
                  f"{' (rotate given %d)' % g.rotate_given.iloc[0] if 'gtrot' in sub else ''}; orientation warnings "
                  f"{int(g.warnings.fillna('').str.contains('orientation').sum())}/{len(g)}")
    (R / "summary.md").write_text("\n".join(L) + "\n")
    (R / "summary.json").write_text(json.dumps(J, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
