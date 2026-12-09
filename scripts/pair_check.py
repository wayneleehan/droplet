"""Flag mismatched stained/clean pairs (different page, failed alignment).

After the global homography, the page is cut into 384 px tiles; on every tile with
enough clean ink, phase correlation (Laplacian) measures the residual shift.
A correctly paired, aligned page has residuals ~1 px everywhere; a pair whose input
and target are different pages has large, incoherent residuals.

Also reports ink mismatch: share of clean ink pixels (outside the dilated stain mask)
that are paper in the stained image.
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_masks import H_from_rec, warp_clean  # noqa: E402

cv2.setNumThreads(1)
TILE = 384


def check(args):
    raw, der, r = args
    s = cv2.imread(f"{raw}/{r['split']}/input/{r['id']}.jpg", 0)
    c = warp_clean(cv2.imread(f"{raw}/{r['split']}/target/{r['id']}.jpg", 0), H_from_rec(r), s.shape)
    h, w = s.shape
    win = cv2.createHanningWindow((TILE, TILE), cv2.CV_32F)
    res = []
    for y in range(0, h - TILE + 1, TILE):
        for x in range(0, w - TILE + 1, TILE):
            cs = c[y:y + TILE, x:x + TILE].astype(np.float32)
            if (cs < 100).mean() < 0.01:
                continue
            ss = s[y:y + TILE, x:x + TILE].astype(np.float32)
            (dx, dy), resp = cv2.phaseCorrelate(cv2.Laplacian(ss, cv2.CV_32F), cv2.Laplacian(cs, cv2.CV_32F), win)
            res.append(np.hypot(dx, dy) if resp > 0.1 else 99.0)  # no correlation peak = unmatched
    res = np.array(res) if res else np.array([np.nan])

    m = cv2.imread(f"{der}/masks/thr20/{r['split']}/{r['id']}.png", 0) > 0
    keep = ~(cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    keep[:16] = keep[-16:] = False; keep[:, :16] = keep[:, -16:] = False
    ink_c = (c < 100) & keep
    mm = float((cv2.erode(s, np.ones((3, 3), np.uint8)) > 170)[ink_c].mean()) if ink_c.any() else float("nan")
    return dict(split=r["split"], id=r["id"], n_tiles=int(np.isfinite(res).sum()),
                tile_res_median=float(np.median(res)), tile_res_p90=float(np.percentile(res, 90)),
                tile_unmatched_frac=float((res >= 99).mean()), ink_mismatch=mm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/WACV2025-StainDoc/StainDoc")
    p.add_argument("--der", default="data/derived")
    p.add_argument("--out", default="data/derived/pair_check.csv")
    a = p.parse_args()
    recs = list(csv.DictReader(open(f"{a.der}/align.csv")))
    with Pool(24) as pool:
        res = pool.map(check, [(a.raw, a.der, r) for r in recs], chunksize=8)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(res[0].keys())); wr.writeheader(); wr.writerows(res)
    print("wrote", a.out, len(res))


if __name__ == "__main__":
    main()
