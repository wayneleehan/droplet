"""QC for pseudo masks.

  - 40 random pairs (fixed seed) -> triptych per threshold: stained / overlay / Delta E heatmap
    written to qc/masks/thr<T>/
  - per-mask stats over all pairs: stain area fraction, stroke-like component share,
    text-band enrichment (mask share inside the ink band / image share of the band;
    >> 1 means masks hug text strokes, a sign of text edges being labelled as stain)
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool

import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_masks_v1 import H_from_rec, warp_clean  # noqa: E402

cv2.setNumThreads(1)
THRESHOLDS = (20, 25, 30, 40)
STROKE_MAX_W = 6     # px, max component thickness (2 * max distance transform)
STROKE_MIN_LEN = 15  # px, min bbox long side


def load_aligned_clean(raw, r):
    clean = cv2.imread(f"{raw}/{r['split']}/target/{r['id']}.jpg")
    return warp_clean(clean, H_from_rec(r), clean.shape)


def ink_band(clean_bgr):
    ink = (cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8)
    return cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0


def mask_stats(args):
    raw, der, r = args
    band = ink_band(load_aligned_clean(raw, r))
    out = dict(split=r["split"], id=r["id"])
    band_frac = band.mean()
    out["band_frac"] = float(band_frac)
    for t in THRESHOLDS:
        m = cv2.imread(f"{der}/masks/thr{t}/{r['split']}/{r['id']}.png", 0) > 0
        area = m.sum()
        out[f"area_thr{t}"] = float(m.mean())
        out[f"band_enrich_thr{t}"] = float((m & band).sum() / area / band_frac) if area and band_frac else float("nan")
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        if n <= 1:
            out[f"ncc_thr{t}"] = 0; out[f"stroke_cc_frac_thr{t}"] = float("nan"); out[f"stroke_area_frac_thr{t}"] = float("nan")
            continue
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        maxdt = np.zeros(n, np.float32)
        np.maximum.at(maxdt, lab.ravel(), dt.ravel())
        long_side = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
        stroke = (2 * maxdt <= STROKE_MAX_W) & (long_side >= STROKE_MIN_LEN)
        stroke[0] = False
        out[f"ncc_thr{t}"] = int(n - 1)
        out[f"stroke_cc_frac_thr{t}"] = float(stroke[1:].mean())
        out[f"stroke_area_frac_thr{t}"] = float(st[stroke, cv2.CC_STAT_AREA].sum() / area)
    return out


def triptych(raw, der, r, t, height=900):
    stained = cv2.imread(f"{raw}/{r['split']}/input/{r['id']}.jpg")
    de = cv2.imread(f"{der}/diff/{r['split']}/{r['id']}.png", 0)
    m = cv2.imread(f"{der}/masks/thr{t}/{r['split']}/{r['id']}.png", 0) > 0
    ov = stained.copy()
    ov[m] = (0.55 * ov[m] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cnts, -1, (0, 0, 255), 3)
    heat = cv2.applyColorMap(np.clip(de.astype(np.float32) * (255 / 60), 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.drawContours(heat, cnts, -1, (255, 255, 255), 2)
    s = height / stained.shape[0]
    tiles = [cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for x in (stained, ov, heat)]
    gap = np.full((tiles[0].shape[0], 8, 3), 255, np.uint8)
    img = np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])
    label = f"{r['split']}/{r['id']}  thr={t}  area={m.mean()*100:.1f}%  align={r['method']}  heat: 0..60 dE"
    cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/WACV2025-StainDoc/StainDoc")
    p.add_argument("--der", default="data/derived")
    p.add_argument("--out", default="qc/masks")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--exclude", default="data/meta/excluded_pairs.csv")
    a = p.parse_args()

    recs = list(csv.DictReader(open(f"{a.der}/align.csv")))
    if os.path.exists(a.exclude):  # mismatched pairs: no QC sampling, no stats
        bad = {(r["split"], r["id"]) for r in csv.DictReader(open(a.exclude))}
        recs = [r for r in recs if (r["split"], r["id"]) not in bad]

    rng = np.random.default_rng(a.seed)
    pick = [recs[i] for i in sorted(rng.choice(len(recs), a.n, replace=False))]
    for t in THRESHOLDS:
        d = f"{a.out}/thr{t}"; os.makedirs(d, exist_ok=True)
        for r in pick:
            cv2.imwrite(f"{d}/{r['split']}_{r['id']}.jpg", triptych(a.raw, a.der, r, t), [cv2.IMWRITE_JPEG_QUALITY, 88])

    with Pool(a.workers) as pool:
        stats = pool.map(mask_stats, [(a.raw, a.der, r) for r in recs], chunksize=8)
    with open(f"{a.out}/mask_stats.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(stats[0].keys())); wr.writeheader(); wr.writerows(stats)

    summary = {}
    for t in THRESHOLDS:
        area = np.array([s[f"area_thr{t}"] for s in stats])
        sc = np.array([s[f"stroke_cc_frac_thr{t}"] for s in stats], float)
        sa = np.array([s[f"stroke_area_frac_thr{t}"] for s in stats], float)
        be = np.array([s[f"band_enrich_thr{t}"] for s in stats], float)
        summary[t] = dict(
            area_pct_p5_25_50_75_95=[round(float(x) * 100, 2) for x in np.percentile(area, [5, 25, 50, 75, 95])],
            area_mean_pct=round(float(area.mean()) * 100, 2),
            empty_lt_0p1pct=round(float((area < 0.001).mean()) * 100, 1),
            gt_50pct=round(float((area > 0.5).mean()) * 100, 1),
            stroke_cc_frac_median=round(float(np.nanmedian(sc)), 3),
            stroke_cc_frac_mean=round(float(np.nanmean(sc)), 3),
            stroke_area_frac_mean=round(float(np.nanmean(sa)), 4),
            band_enrich_median=round(float(np.nanmedian(be)), 2),
            mean_ncc=round(float(np.mean([s[f"ncc_thr{t}"] for s in stats])), 1),
        )
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(0, 100, 51)
    for t in THRESHOLDS:
        area = np.array([s[f"area_thr{t}"] for s in stats]) * 100
        ax[0].hist(area, bins=bins, histtype="step", label=f"thr {t}", linewidth=1.5)
        ax[1].plot(np.sort(area), np.linspace(0, 1, len(area)), label=f"thr {t}")
    ax[0].set_xlabel("stain area (% of image)"); ax[0].set_ylabel("# images"); ax[0].set_yscale("log"); ax[0].legend()
    ax[1].set_xlabel("stain area (% of image)"); ax[1].set_ylabel("CDF"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{a.out}/area_distribution.png", dpi=120)


if __name__ == "__main__":
    main()
