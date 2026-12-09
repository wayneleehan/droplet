"""Step 3A Task 0: sanity audit (D0 / spread_factor observability, oracle noise on counts,
render-time image degradation).

Prints a 5-line note and writes results/step3a/task0_audit.md (+ task0_audit.json).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from scene_augment import DEFAULT_ROOT, load_scene, empty_map  # noqa: E402

OUT = REPO / "results/step3a"


def r2(y, X):
    X = np.c_[np.ones(len(y)), X]
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    return float(1 - res.var() / y.var()), b, float(res.std())


def degradation_probe(scene_ids):
    """Empirical evidence of noise / blur / JPEG on empty paper and dye edges."""
    rows = []
    for si in scene_ids:
        s = load_scene(si)
        img = s["image"].astype(np.float32)
        emp = empty_map(s["mask"], s["sat_mask"], 15)
        g = img.mean(2)
        # high-pass residual on empty paper (removes smooth lighting / mean field)
        hp = g - cv2.GaussianBlur(g, (0, 0), 3)
        bg_hp_std = float(hp[emp].std())
        # JPEG blockiness: mean |horizontal diff| at 8-px block boundaries vs inside blocks
        dx = np.abs(np.diff(g, axis=1))
        em = emp[:, 1:] & emp[:, :-1]
        col = np.arange(dx.shape[1])
        bnd = (col % 8) == 7
        blk = float(dx[:, bnd][em[:, bnd]].mean() / dx[:, ~bnd][em[:, ~bnd]].mean())
        n_colors = int(len(np.unique(s["image"][emp][:20000].reshape(-1, 3), axis=0)))
        rows.append({"scene": si, "bg_highpass_std": bg_hp_std, "blockiness_ratio": blk,
                     "bg_mean_rgb": img[emp].mean(0).round(1).tolist(),
                     "bg_unique_colours_20k": n_colors})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(DEFAULT_ROOT)
    allx = pd.read_csv(root / "index.csv")
    c = pd.read_csv(root / "candidate_index.csv")
    res = {}

    # 1. D0 and spread_factor
    d0 = allx["diameter_mm"].unique().tolist()
    res["diameter_unique"] = d0
    ratio = c.width_mm / (c.spread_factor * c.diameter_mm)
    res["W_over_spreadD0"] = {"mean": ratio.mean(), "std": ratio.std(), "min": ratio.min(), "max": ratio.max()}
    res["corr_spread_W"] = float(np.corrcoef(c.spread_factor, c.width_mm)[0, 1])
    res["corr_spread_L"] = float(np.corrcoef(c.spread_factor, c.length_mm)[0, 1])
    ls = np.log(c.spread_factor.values)
    res["R2_logspread_logW"] = r2(ls, np.log(c.width_mm.values))[0]
    res["R2_logspread_logW_logL_alpha"] = r2(ls, np.c_[np.log(c.width_mm), np.log(c.length_mm),
                                                       c.impact_angle_deg])[0]
    rr, b, sd = r2(ls, np.log(c.weber.values))
    res["fit_logspread_logWe"] = {"R2": rr, "coef": b.tolist(), "resid_std": sd}
    res["WL_over_sin_alpha"] = (c.width_mm / c.length_mm / np.sin(np.radians(c.impact_angle_deg))).agg(
        ["mean", "std", "min", "max"]).to_dict()
    # spread predicted as W/D0: relative error (the irreducible part if spread is regressed from the image)
    rel = (c.width_mm / 3.0 - c.spread_factor) / c.spread_factor
    res["spread_as_W_over_D0_relerr"] = {"mean_abs": float(rel.abs().mean()), "median_abs": float(rel.abs().median()),
                                         "max_abs": float(rel.abs().max())}

    # 2. oracle noise model on counts
    src = (REPO / "scripts/run_oracle_baselines.py").read_text()
    m = re.search(r"def apply_noise\(d, rng\):(.*?)\n    return s", src, re.S)
    body = m.group(1)
    noised = sorted(set(re.findall(r's\["(\w+)"\]\s*=', body)))
    res["oracle_apply_noise_keys"] = noised
    res["counts_noised"] = any(k in noised for k in ("spine", "sat"))

    # 3. config degradation + empirical probe
    cfg = yaml.safe_load((root / "config_snapshot.yaml").read_text())
    res["config_augment"] = cfg.get("augment", {})
    res["config_render"] = cfg.get("render", {})
    res["config_impact_jitter_frac"] = cfg.get("impact", {}).get("jitter_frac")
    res["config_bleed_mm"] = cfg.get("impact", {}).get("bleed_mm")
    res["probe"] = degradation_probe([0, 20, 40, 60, 80])

    aug = res["config_augment"]
    pb = res["probe"]
    lines = [
        f"1. D0 constant: diameter_mm unique = {d0} over {len(allx)} drops. width/(spread*D0) in "
        f"[{ratio.min():.3f},{ratio.max():.3f}] (mean {ratio.mean():.4f}, sd {ratio.std():.4f}; ~U(0.95,1.05) = "
        f"impact.jitter_frac={res['config_impact_jitter_frac']}); corr(spread,W)={res['corr_spread_W']:.3f}, "
        f"R2(log spread~log W)={res['R2_logspread_logW']:.3f} (+logL,alpha: {res['R2_logspread_logW_logL_alpha']:.3f}).",
        f"   => spread_factor = W/D0 up to an unobservable +-5% render jitter (spread itself = "
        f"{np.exp(b[0]):.3f}*We_n^{b[1]:.3f}, resid {sd*100:.2f}%); predicting spread as W/3 has median |rel err| "
        f"{res['spread_as_W_over_D0_relerr']['median_abs']*100:.1f}%. No separate spread head (redundant with width). "
        f"Also W/L == sin(alpha) exactly (ratio sd {res['WL_over_sin_alpha']['std']:.1e}).",
        f"2. Oracle 0B-3 noisy condition (apply_noise) perturbs {noised}; spine/satellite counts are NOT noised "
        f"(counts_noised={res['counts_noised']}).",
        f"3. config_snapshot augment: blur sigma {aug['blur']['sigma_px']} px, JPEG q {aug['jpeg']['quality']}, "
        f"noise std {aug['noise']['std']}, lighting {aug['lighting']['strength']}, paper_texture strength "
        f"{aug['paper_texture']['strength']} (all enabled={all(v.get('enabled') for v in aug.values())}); "
        f"dye opacity {res['config_render']['dye_opacity']}, bleed {res['config_bleed_mm']} (paper=coated).",
        f"   Empirical (5 scenes): paper high-pass std {np.mean([p['bg_highpass_std'] for p in pb]):.2f} grey levels, "
        f"8px-block boundary/inner gradient ratio {np.mean([p['blockiness_ratio'] for p in pb]):.3f} "
        f"(>1 suggests JPEG blocking) -> degradations are baked into the PNGs.",
    ]
    note = "\n".join(lines)
    print(note)
    (OUT / "task0_audit.md").write_text("# Step 3A Task 0 audit\n\n" + note.replace("\n", "\n\n") + "\n")
    (OUT / "task0_audit.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
