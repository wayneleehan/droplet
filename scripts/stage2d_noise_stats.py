#!/usr/bin/env python
"""Stage 2d -- encoder error statistics on matched detections (no-TTA): held-out fold k (OOF, Stage 2c features)
vs in-sample (encoder_k on the other folds, scripts/stage2d_features.py).  Gives
  * per-k OOF axial error (matched detections, same measure as the Phase 3 noise-rule check), and
  * Gaussian gap noise sd per feature: sd_gap = sqrt(max(0, sd_oof^2 - sd_in^2)), robust sd = 1.4826 * MAD of
    the signed error (direction: axial-wrapped to [-90, 90] deg; alpha deg; log W; log L).
-> results/stage2d/noise_stats.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_micro_encoder import subset_metrics  # noqa: E402
RES = ROOT / "results/stage2d"


def signed(d):
    e = (d.pred_direction_deg - d.gt_direction_deg + 90.0) % 180.0 - 90.0
    return dict(th=e.to_numpy(), a=(d.pred_impact_angle_deg - d.gt_impact_angle_deg).to_numpy(),
                logW=np.log(d.pred_width_mm / d.gt_width_mm).to_numpy(), logL=np.log(d.pred_length_mm / d.gt_length_mm).to_numpy())


def rsd(v):
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def main():
    H = pd.read_csv(ROOT / "results/stage2c_encoder/perdrop_det_heldout.csv.gz")
    H = H[(H.model == "new") & (~H.tta) & H.matched]
    I = pd.read_csv(RES / "perdrop_det_insample.csv.gz")
    I = I[I.matched]
    out = {"per_k": {}, "pooled": {}}
    for k in range(5):
        h, i = H[H.k == k], I[I.k == k]
        sh, si = signed(h), signed(i)
        out["per_k"][k] = dict(oof_axial_mean=subset_metrics(h)["dir_axial_mean"], insample_axial_mean=subset_metrics(i)["dir_axial_mean"],
                               n_oof=len(h), n_in=len(i), sd_oof={f: rsd(sh[f]) for f in sh}, sd_in={f: rsd(si[f]) for f in si})
        out["per_k"][k]["sd_gap"] = {f: float(np.sqrt(max(0.0, out["per_k"][k]["sd_oof"][f] ** 2 - out["per_k"][k]["sd_in"][f] ** 2))) for f in sh}
    sh, si = signed(H), signed(I)
    out["pooled"] = dict(oof_axial_mean=subset_metrics(H)["dir_axial_mean"], insample_axial_mean=subset_metrics(I)["dir_axial_mean"],
                         sd_oof={f: rsd(sh[f]) for f in sh}, sd_in={f: rsd(si[f]) for f in si})
    out["pooled"]["sd_gap"] = {f: float(np.sqrt(max(0.0, out["pooled"]["sd_oof"][f] ** 2 - out["pooled"]["sd_in"][f] ** 2))) for f in sh}
    (RES / "noise_stats.json").write_text(json.dumps(out, indent=1))
    for k, v in out["per_k"].items():
        print(k, "oof_ax %.3f in_ax %.3f" % (v["oof_axial_mean"], v["insample_axial_mean"]), {f: round(x, 4) for f, x in v["sd_gap"].items()})
    print("pooled", json.dumps(out["pooled"]))


if __name__ == "__main__":
    main()
