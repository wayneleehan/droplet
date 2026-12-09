"""QC for 4-state pseudo masks (make_masks.py v2; v1 QC is in scripts/legacy/qc_masks_v1.py).

Mask values: 0 background, 1 stain, 2 hard-negative printed ink, 255 ignore.

  - panels (2x3) for --n random pairs (fixed seed) + every pair of --docs (default doc 21, 22:
    faint gray water stains that v1 thr25 labelled as background):
        stained | clean (aligned) | 4-state overlay (green 1, cyan 2, yellow 255)
        D heatmap 0..60 | dL heatmap 0..30 (paper-white region outlined) | v1 thr<T> overlay
    signals are recomputed with make_masks.signals (they are not stored by default)
    -> qc/masks4/panels/<split>_<id>.jpg (docs) and qc/masks4/random/<split>_<id>.jpg
  - per-pair stats over all pairs: class fractions, stain-class stroke-like component share
    and text-band enrichment (>> 1: stain hugs text strokes, i.e. text edges labelled stain),
    fraction of v1 thr<T> stain that v2 calls 0 / 2
    -> qc/masks4/mask_stats.csv, summary.json
"""
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_masks import BG, FG, HN, IGN, P, H_from_rec, add_param_args, params_from_args, signals, warp_clean  # noqa: E402

cv2.setNumThreads(1)
STROKE_MAX_W = 6     # px, max component thickness (2 * max distance transform)
STROKE_MIN_LEN = 15  # px, min bbox long side
COLORS = {FG: (0, 200, 0), HN: (255, 255, 0), IGN: (0, 230, 255)}   # BGR: green, cyan, yellow


def load_pair(raw, r):
    stained = cv2.imread(f"{raw}/{r['split']}/input/{r['id']}.jpg")
    clean = cv2.imread(f"{raw}/{r['split']}/target/{r['id']}.jpg")
    return stained, warp_clean(clean, H_from_rec(r), clean.shape)


def read_mask4(der, r):
    m = cv2.imread(f"{der}/masks4/{r['split']}/{r['id']}.png", cv2.IMREAD_UNCHANGED)
    assert m is not None, r
    bad = ~np.isin(m, (BG, FG, HN, IGN))
    assert not bad.any(), f"{r['split']}/{r['id']}: unexpected values {np.unique(m[bad])}"
    return m


def ink_band(clean_bgr):
    ink = (cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8)
    return cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0


def mask_stats(args):
    raw, der, r, legacy_thr = args
    m = read_mask4(der, r)
    _, clean = load_pair(raw, r)
    band = ink_band(clean)
    fg = m == FG
    out = dict(split=r["split"], id=r["id"], doc=r.get("doc", ""))
    for k, v in (("bg", BG), ("fg", FG), ("hn", HN), ("ign", IGN)):
        out[f"frac_{k}"] = float((m == v).mean())
    area, band_frac = fg.sum(), band.mean()
    out["band_enrich_fg"] = float((fg & band).sum() / area / band_frac) if area and band_frac else float("nan")
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    out["ncc_fg"] = int(n - 1)
    if n > 1:
        dt = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 3)
        maxdt = np.zeros(n, np.float32)
        np.maximum.at(maxdt, lab.ravel(), dt.ravel())
        long_side = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
        stroke = (2 * maxdt <= STROKE_MAX_W) & (long_side >= STROKE_MIN_LEN)
        stroke[0] = False
        small = (st[:, cv2.CC_STAT_WIDTH] < 15) & (st[:, cv2.CC_STAT_HEIGHT] < 15)
        small[0] = False
        out["stroke_cc_frac_fg"] = float(stroke[1:].mean())
        out["stroke_area_frac_fg"] = float(st[stroke, cv2.CC_STAT_AREA].sum() / area)
        out["small_cc_lt15_frac"] = float(small[1:].mean())
    else:
        out["stroke_cc_frac_fg"] = out["stroke_area_frac_fg"] = out["small_cc_lt15_frac"] = float("nan")
    old = cv2.imread(f"{der}/masks/thr{legacy_thr}/{r['split']}/{r['id']}.png", 0)
    if old is not None:
        old = old > 127
        out[f"frac_v1_thr{legacy_thr}"] = float(old.mean())
        if old.any():
            for k, v in (("bg", BG), ("fg", FG), ("hn", HN), ("ign", IGN)):
                out[f"v1_to_{k}"] = float((m[old] == v).mean())
    return out


def overlay4(img, m, alpha=0.5):
    out = img.astype(np.float32)
    for v, c in COLORS.items():
        sel = m == v
        out[sel] = out[sel] * (1 - alpha) + np.array(c, np.float32) * alpha
    return out.astype(np.uint8)


def heat(x, vmax, cmap=cv2.COLORMAP_INFERNO):
    return cv2.applyColorMap(np.clip(x / vmax * 255, 0, 255).astype(np.uint8), cmap)


def label(img, text):
    for col, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
        cv2.putText(img, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, th, cv2.LINE_AA)
    return img


def panel(raw, der, r, prm, legacy_thr, width=620):
    stained, clean = load_pair(raw, r)
    m = read_mask4(der, r)
    sig = signals(stained, clean, prm)
    lc = sig["lab_c"]
    paper = ((lc[..., 0] > prm["paper_L"]) & (np.hypot(lc[..., 1], lc[..., 2]) < prm["paper_chroma"])).astype(np.uint8)
    dl = heat(sig["dL"], 30)
    cnts, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(dl, cnts, -1, (255, 255, 255), 2)
    old = cv2.imread(f"{der}/masks/thr{legacy_thr}/{r['split']}/{r['id']}.png", 0)
    ov_old = stained.copy()
    if old is not None:
        sel = old > 127
        ov_old[sel] = (0.5 * ov_old[sel] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    f = {v: (m == v).mean() * 100 for v in (FG, HN, IGN)}
    tiles = [(stained, f"{r['split']}/{r['id']} doc{r.get('doc', '?')} stained"), (clean, "clean (aligned)"),
             (overlay4(stained, m), f"v2 1:{f[FG]:.1f}% 2:{f[HN]:.1f}% 255:{f[IGN]:.1f}%"),
             (heat(sig["D"], 60), f"D 0..60  thr {prm['thr_low']:g}/{prm['thr_mid']:g}/{prm['thr_high']:g}"),
             (dl, f"dL 0..30 (white: paper-white)"),
             (ov_old, f"v1 thr{legacy_thr} {0 if old is None else (old > 127).mean() * 100:.1f}%")]
    rs = []
    for t, name in tiles:
        h, w = t.shape[:2]
        rs.append(label(cv2.resize(t, (width, round(h * width / w)), interpolation=cv2.INTER_AREA), name))
    return np.vstack([np.hstack(rs[:3]), np.hstack(rs[3:])])


def write_panels(args):
    raw, der, r, prm, legacy_thr, d = args
    cv2.imwrite(f"{d}/{r['split']}_{r['id']}.jpg", panel(raw, der, r, prm, legacy_thr), [cv2.IMWRITE_JPEG_QUALITY, 88])


def summarize(rows):
    def arr(k):
        return np.array([s.get(k, np.nan) for s in rows], float)
    out = dict(n=len(rows))
    for k in ("frac_fg", "frac_hn", "frac_ign", "frac_bg"):
        a = arr(k)
        out[k] = dict(mean_pct=round(float(np.nanmean(a)) * 100, 2),
                      p5_25_50_75_95_pct=[round(float(x) * 100, 2) for x in np.nanpercentile(a, [5, 25, 50, 75, 95])])
    out["fg_empty_lt_0p1pct"] = round(float((arr("frac_fg") < 0.001).mean()) * 100, 1)
    for k in ("band_enrich_fg", "stroke_cc_frac_fg", "stroke_area_frac_fg", "small_cc_lt15_frac"):
        out[k + "_median"] = round(float(np.nanmedian(arr(k))), 3)
    out["mean_ncc_fg"] = round(float(np.nanmean(arr("ncc_fg"))), 1)
    for k in [k for k in rows[0] if k.startswith("frac_v1") or k.startswith("v1_to_")]:
        out[k + "_mean"] = round(float(np.nanmean(arr(k))), 4)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default="data/raw/WACV2025-StainDoc/StainDoc")
    p.add_argument("--der", default="data/derived")
    p.add_argument("--out", default="qc/masks4")
    p.add_argument("--split_csv", default="data/meta/split.csv")
    p.add_argument("--docs", default="21,22", help="doc ids whose every pair gets a panel")
    p.add_argument("--n", type=int, default=40, help="random pairs for panels")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--legacy_thr", type=int, default=25, help="v1 mask shown for comparison")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--no_stats", action="store_true")
    p.add_argument("--exclude", default="data/meta/excluded_pairs.csv")
    add_param_args(p)   # must match the make_masks run (signals are recomputed for the panels)
    a = p.parse_args()
    prm = params_from_args(a)
    pf = f"{a.der}/masks4_params.json"
    if os.path.exists(pf) and json.load(open(pf)) != prm:
        print(f"WARNING: params differ from {pf}; heatmaps will not match the stored masks")

    docs = {(r["split"], r["id"]): r["doc"] for r in csv.DictReader(open(a.split_csv))}
    recs = list(csv.DictReader(open(f"{a.der}/align.csv")))
    for r in recs:
        r["doc"] = docs.get((r["split"], r["id"]), "")
    if os.path.exists(a.exclude):
        bad = {(r["split"], r["id"]) for r in csv.DictReader(open(a.exclude))}
        recs = [r for r in recs if (r["split"], r["id"]) not in bad]
    recs = [r for r in recs if os.path.exists(f"{a.der}/masks4/{r['split']}/{r['id']}.png")]
    print(f"{len(recs)} pairs with masks4")

    want_docs = set(a.docs.split(",")) if a.docs else set()
    doc_recs = [r for r in recs if r["doc"] in want_docs]
    rng = np.random.default_rng(a.seed)
    rand = [recs[i] for i in sorted(rng.choice(len(recs), min(a.n, len(recs)), replace=False))] if a.n else []
    jobs = []
    for sub, rs in (("panels", doc_recs), ("random", rand)):
        d = f"{a.out}/{sub}"; os.makedirs(d, exist_ok=True)
        jobs += [(a.raw, a.der, r, prm, a.legacy_thr, d) for r in rs]
    with Pool(min(a.workers, 12)) as pool:   # panels recompute full-res signals: memory-heavier
        pool.map(write_panels, jobs, chunksize=1)
    print(f"panels: {len(doc_recs)} docs {sorted(want_docs)}, {len(rand)} random -> {a.out}")
    if a.no_stats:
        return

    with Pool(a.workers) as pool:
        stats = pool.map(mask_stats, [(a.raw, a.der, r, a.legacy_thr) for r in recs], chunksize=8)
    keys = list(dict.fromkeys(k for s in stats for k in s))
    with open(f"{a.out}/mask_stats.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(stats)
    summary = dict(all=summarize(stats))
    sel = [s for s in stats if s["doc"] in want_docs]
    if sel:
        summary["docs_" + "_".join(sorted(want_docs))] = summarize(sel)
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
