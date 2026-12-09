"""Pseudo stain masks from StainDoc stained/clean pairs.

Per pair:
  1. align clean -> stained frame:
       a. SIFT keypoints (1/2 res) + MAGSAC homography (text gives many keypoints,
          stains few); phase-correlation translation if too few matches
       b. ECC homography refinement at 1/2 res, restricted (inputMask) to the
          neighbourhood of text strokes so large stains cannot pull it
       c. keep whichever of {identity, a, b} gives the lowest text-region residual
  2. Gaussian blur both, CIELAB, Delta E 76, made tolerant to residual non-rigid
     misalignment: min over clean shifts within +-TOL_R px
  3. for each threshold: diff > thr -> morphological open -> close

Outputs (data/derived/, raw/ untouched):
  diff/<split>/<id>.png          tolerant Delta E clipped to [0,255], uint8
  masks/thr<T>/<split>/<id>.png  0/255
  rec/<split>/<id>.json          per-pair record, written last (its presence = pair complete;
                                 reruns skip such pairs unless --force)
  align.csv                      all records merged (h00..h22 maps clean -> stained)
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

cv2.setNumThreads(1)

THRESHOLDS = (20, 25, 30, 40)
BLUR_SIGMA = 1.5
OPEN_K, CLOSE_K = 5, 9
TOL_R = 2           # px, tolerance for residual misalignment in the diff
ALIGN_SCALE = 0.5
MIN_INLIERS = 40
MAX_ECC_DEV = 6.0   # px, max corner disagreement between ECC and SIFT homographies
BORDER = 8          # px ignored at image borders (warp / JPEG edge artifacts)
INK = 128


def warp_clean(img, H, shape, interp=cv2.INTER_LINEAR):
    h, w = shape[:2]
    return cv2.warpPerspective(img, H, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def H_from_rec(r):
    return np.array([[float(r[f"h{i}{j}"]) for j in range(3)] for i in range(3)], np.float64)


def text_residual(gs, gc_al):
    """Mean |stained - clean| on the clean ink region (dilated): lower = better aligned."""
    region = cv2.dilate((gc_al < INK).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if not region.any():
        return float("nan")
    return float(np.abs(gs.astype(np.float32) - gc_al.astype(np.float32))[region].mean())


def corner_dev(H1, H2, w, h):
    c = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float32).reshape(-1, 1, 2)
    return float(np.abs(cv2.perspectiveTransform(c, H1) - cv2.perspectiveTransform(c, H2)).max())


def align(stained, clean):
    gs = cv2.cvtColor(stained, cv2.COLOR_BGR2GRAY)
    gc = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    h, w = gs.shape
    s = ALIGN_SCALE
    S = np.diag([s, s, 1.0])
    gs_s = cv2.resize(gs, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gc_s = cv2.resize(gc, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    rec = dict(n_inliers=0)

    # a. SIFT + MAGSAC homography (clean -> stained)
    H_feat, method = None, None
    sift = cv2.SIFT_create(nfeatures=8000)
    ks, ds = sift.detectAndCompute(gs_s, None)
    kc, dc = sift.detectAndCompute(gc_s, None)
    if ds is not None and dc is not None and len(ks) > 10 and len(kc) > 10:
        knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dc, ds, k=2)
        good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) >= MIN_INLIERS:
            pc = np.float32([kc[m.queryIdx].pt for m in good])
            ps = np.float32([ks[m.trainIdx].pt for m in good])
            Hs, inl = cv2.findHomography(pc, ps, cv2.USAC_MAGSAC, 1.5)
            if Hs is not None and inl.sum() >= MIN_INLIERS:
                H_feat, method = np.linalg.inv(S) @ Hs @ S, "sift"
                rec["n_inliers"] = int(inl.sum())
    if H_feat is None:
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(cv2.Laplacian(gs.astype(np.float32), cv2.CV_32F),
                                         cv2.Laplacian(gc.astype(np.float32), cv2.CV_32F), win)
        # phaseCorrelate gives the shift of clean relative to stained; clean->stained is its negative
        H_feat, method = np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1]], np.float64), "phase"

    cands = {"identity": np.eye(3), method: H_feat}

    # b. ECC refinement on the text neighbourhood. ECC warp maps template(stained) -> input(clean).
    try:
        Hs = S @ H_feat @ np.linalg.inv(S)
        ink_s = (cv2.warpPerspective(gc_s, Hs, gs_s.shape[::-1], borderValue=255) < INK).astype(np.uint8)
        emask = cv2.dilate(ink_s, np.ones((9, 9), np.uint8))
        W0 = np.linalg.inv(Hs).astype(np.float32)
        W0 /= W0[2, 2]
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
        _, We = cv2.findTransformECC(gs_s.astype(np.float32), gc_s.astype(np.float32), W0,
                                     cv2.MOTION_HOMOGRAPHY, crit, emask, 3)
        H_ecc = np.linalg.inv(S) @ np.linalg.inv(We.astype(np.float64)) @ S
        if corner_dev(H_ecc, H_feat, w, h) <= MAX_ECC_DEV:
            cands[method + "+ecc"] = H_ecc
    except cv2.error:
        pass

    # c. pick the candidate with the lowest text residual
    scores = {k: text_residual(gs, warp_clean(gc, H, gs.shape)) for k, H in cands.items()}
    best = min(scores, key=lambda k: scores[k] if np.isfinite(scores[k]) else np.inf)
    H = cands[best] / cands[best][2, 2]
    rec.update(method=best, textdiff_before=scores["identity"], textdiff_after=scores[best],
               max_disp=corner_dev(H, np.eye(3), w, h))
    rec.update({f"h{i}{j}": float(H[i, j]) for i in range(3) for j in range(3)})
    return warp_clean(clean, H, clean.shape), rec


def delta_e(a_bgr, b_bgr, tol_r=TOL_R):
    """Delta E 76 between blurred a and blurred b, min over b shifted within +-tol_r px."""
    k = int(2 * round(3 * BLUR_SIGMA) + 1)
    la = cv2.cvtColor(cv2.GaussianBlur(a_bgr, (k, k), BLUR_SIGMA).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    lb = cv2.cvtColor(cv2.GaussianBlur(b_bgr, (k, k), BLUR_SIGMA).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    h, w = la.shape[:2]
    lbp = cv2.copyMakeBorder(lb, tol_r, tol_r, tol_r, tol_r, cv2.BORDER_REPLICATE)
    best = None
    for dy in range(-tol_r, tol_r + 1):
        for dx in range(-tol_r, tol_r + 1):
            sh = lbp[tol_r + dy:tol_r + dy + h, tol_r + dx:tol_r + dx + w]
            d = ((la - sh) ** 2).sum(-1)
            best = d if best is None else np.minimum(best, d, out=best)
    return np.sqrt(best)


def mask_from_diff(de, thr):
    m = (de > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_K, OPEN_K)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_K, CLOSE_K)))
    if BORDER:
        m[:BORDER] = 0; m[-BORDER:] = 0; m[:, :BORDER] = 0; m[:, -BORDER:] = 0
    return m


def process(job):
    split, sid, sp, cp, out = job
    stained, clean = cv2.imread(sp), cv2.imread(cp)
    assert stained is not None and clean is not None, (sp, cp)
    assert stained.shape == clean.shape, (sp, stained.shape, clean.shape)
    clean_al, rec = align(stained, clean)
    de = delta_e(stained, clean_al)
    os.makedirs(f"{out}/diff/{split}", exist_ok=True)
    cv2.imwrite(f"{out}/diff/{split}/{sid}.png", np.clip(np.round(de), 0, 255).astype(np.uint8))
    for t in THRESHOLDS:
        d = f"{out}/masks/thr{t}/{split}"
        os.makedirs(d, exist_ok=True)
        m = mask_from_diff(de, t)
        cv2.imwrite(f"{d}/{sid}.png", m * 255)
        rec[f"area_thr{t}"] = float(m.mean())
    rec.update(split=split, id=sid, h=stained.shape[0], w=stained.shape[1])
    rp = rec_path(out, split, sid)
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    with open(rp + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(rp + ".tmp", rp)
    return rec


def rec_path(out, split, sid):
    return f"{out}/rec/{split}/{sid}.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/WACV2025-StainDoc/StainDoc")
    p.add_argument("--out", default="data/derived")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--ids", default="", help="comma list split/id to process only these")
    p.add_argument("--force", action="store_true", help="recompute pairs that already have a record")
    a = p.parse_args()
    jobs = []
    for split in ("train", "test"):
        for fn in sorted(os.listdir(f"{a.raw}/{split}/input"), key=lambda s: int(s.split(".")[0])):
            sid = fn.rsplit(".", 1)[0]
            jobs.append((split, sid, f"{a.raw}/{split}/input/{fn}", f"{a.raw}/{split}/target/{fn}", a.out))
    if a.ids:
        want = set(a.ids.split(","))
        jobs = [j for j in jobs if f"{j[0]}/{j[1]}" in want]
    os.makedirs(a.out, exist_ok=True)
    all_jobs = jobs
    if not a.force:
        jobs = [j for j in jobs if not os.path.exists(rec_path(a.out, j[0], j[1]))]
    print(f"{len(all_jobs) - len(jobs)} pairs already done, {len(jobs)} to process", flush=True)
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(process, jobs, chunksize=2)):
            if (i + 1) % 250 == 0:
                print(f"{i+1}/{len(jobs)}", flush=True)
    recs = [json.load(open(rec_path(a.out, j[0], j[1]))) for j in all_jobs]
    recs.sort(key=lambda r: (r["split"], int(r["id"])))
    keys = ["split", "id", "h", "w"] + [k for k in recs[0] if k not in ("split", "id", "h", "w")]
    with open(f"{a.out}/align.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader(); wr.writerows(recs)
    print("DONE", len(recs))


if __name__ == "__main__":
    main()
