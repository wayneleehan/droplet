"""4-state pseudo stain masks from StainDoc stained/clean pairs (v2).

v1 (single Delta E threshold + open/close, masks/thr<T>/ 0/255) is kept in
scripts/legacy/make_masks_v1.py; its outputs on disk are not touched by this script.

Per pair:
  1. align clean -> stained frame (unchanged from v1; reused from rec/<split>/<id>.json
     when present, recomputed with --realign):
       a. SIFT keypoints (1/2 res) + MAGSAC homography; phase correlation if too few matches
       b. ECC homography refinement at 1/2 res, restricted to the text neighbourhood
       c. keep whichever of {identity, a, b} gives the lowest text-region residual
  2. signals (no morphological smoothing anywhere):
       - both images -> CIELAB float32 (L 0..100) -> bilateral filter (d=5, sigmaColor=15,
         sigmaSpace=15): removes paper grain, keeps droplet tips and small satellites
       - dE   = Delta E 76(stained, clean)
       - dL   = illumination-normalised luminance drop:
                Lbar = GaussianBlur(L, sigma=31) for clean and stained,
                Ls_norm = Ls * (Lbar_c + eps) / (Lbar_s + eps),  dL = max(0, Lc - Ls_norm)
       - both are made tolerant to residual non-rigid misalignment (min over clean shifts
         within +-TOL_R px, as in v1); without it text edges give large dL / dE
       - D    = max(dE, 1.8 * dL)
  3. printed-ink mask of the CLEAN aligned image (raw, unfiltered CIELAB L):
       ink = (L < GaussianBlur(L, sigma=ink_sigma 15) - ink_rel 6)  OR  gray < ink_gray 128,
       dilated ink_dilate (1) x 3x3 for the anti-aliasing halo. The local-contrast term catches
       light/thin and coloured text strokes the gray<128 test misses; plain paper (incl. tinted
       paper and smooth illumination gradients) stays out because it is not darker than its
       own neighbourhood. Text pixels whose darkness differs slightly between the photos get
       D ~ 10..25 (dE and dL both fire), so ink is excluded from seeding / hysteresis.
       (No morphological opening: thin droplet tails and small satellites must survive.)
  4. 4-state mask (uint8 PNG):
       1   stain: seeds = non-ink {D >= thr_high} U {faint water cores: connected components of
           dL >= faint_dl on non-ink paper-white clean (Lc > 75, chroma < 10), area >= 9};
           grown by hysteresis into 8-connected NON-INK D >= thr_mid (components touching a seed).
           Ink pixels join only if D >= thr_mid, within ink_reach (4) px of that non-ink stain
           and 8-connected to it (text under a stain is covered, text elsewhere is not); ink
           fully enclosed by stain (4-connected non-stain pieces without any non-ink pixel, e.g.
           letters under a marker stroke whose D stays < thr_mid) is filled to 1.
       255 ignore: not 1 and thr_low <= D < thr_high; 2 px ring around 1 (3x3 dilate x2);
           the BORDER px image border band
       2   hard negative: D < thr_low, not ignore, and printed ink/graphics in the clean image:
           colour (HSV S > hn_sat 50 AND S > paper_sat + hn_sat_excess 30, paper_sat = median S
           over non-ink, non-border pixels, so tinted paper / colour casts do not count), or
           Sobel |grad L| in the page's top 10% with Lc < 65
       0   background: everything else (D < thr_low)

Outputs (data/derived/, raw/ untouched):
  masks4/<split>/<id>.png          values 0/1/2/255
  sig/{D,dL}/<split>/<id>.png      only with --save_sig: round(4 * value) clipped to 255
                                   (0..63.75 in 0.25 steps)
  rec/<split>/<id>.json            alignment record (shared with v1)
  rec4/<split>/<id>.json           per-pair v2 record (class fractions, seed counts, frac_ink,
                                   frac_fg_ink, paper_sat);
                                   its presence = pair complete, reruns skip unless --force
  masks4.csv                       all v2 records merged
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

cv2.setNumThreads(1)

TOL_R = 2           # px, tolerance for residual misalignment in the diff
ALIGN_SCALE = 0.5
MIN_INLIERS = 40
MAX_ECC_DEV = 6.0   # px, max corner disagreement between ECC and SIFT homographies
BORDER = 8          # px ignored at image borders (warp / JPEG edge artifacts)
INK = 128

# v2 parameters (defaults; all overridable on the command line)
P = dict(
    bil_d=5, bil_sigma_color=15.0, bil_sigma_space=15.0,
    illum_sigma=31.0, eps=1.0, dl_weight=1.8,
    thr_high=25.0, thr_mid=12.0, thr_low=6.0,
    faint_dl=9.0, faint_min_area=9, paper_L=75.0, paper_chroma=10.0,
    ring_iter=2,
    hn_sat=50, hn_sat_excess=30, hn_grad_pct=90.0, hn_L=65.0,
    ink_sigma=15.0, ink_rel=6.0, ink_gray=128, ink_dilate=1, ink_reach=4,
)
BG, FG, HN, IGN = 0, 1, 2, 255


# ------------------------------------------------------------------------ alignment (v1)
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


# ------------------------------------------------------------------------------ signals
def to_lab(bgr, p):
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)    # L 0..100, a/b ~ -127..127
    return cv2.bilateralFilter(lab, p["bil_d"], p["bil_sigma_color"], p["bil_sigma_space"])


def signals(stained, clean_al, p=P, tol_r=TOL_R):
    """Returns dict with dE, dL, D (float32, stained frame) and lab_c (filtered clean Lab)."""
    ls, lc = to_lab(stained, p), to_lab(clean_al, p)
    Ls, Lc = ls[..., 0], lc[..., 0]
    Lbar_s = cv2.GaussianBlur(Ls, (0, 0), p["illum_sigma"])
    Lbar_c = cv2.GaussianBlur(Lc, (0, 0), p["illum_sigma"])
    Ls_norm = Ls * (Lbar_c + p["eps"]) / (Lbar_s + p["eps"])

    h, w = Ls.shape
    lcp = cv2.copyMakeBorder(lc, tol_r, tol_r, tol_r, tol_r, cv2.BORDER_REPLICATE)
    de2 = dl = None
    for dy in range(-tol_r, tol_r + 1):
        for dx in range(-tol_r, tol_r + 1):
            sh = lcp[tol_r + dy:tol_r + dy + h, tol_r + dx:tol_r + dx + w]
            d = ((ls - sh) ** 2).sum(-1)
            de2 = d if de2 is None else np.minimum(de2, d, out=de2)
            g = np.maximum(sh[..., 0] - Ls_norm, 0)
            dl = g if dl is None else np.minimum(dl, g, out=dl)
    dE = np.sqrt(de2)
    D = np.maximum(dE, p["dl_weight"] * dl)
    return dict(dE=dE, dL=dl, D=D, lab_c=lc)


def components_touching(region, seeds):
    """8-connected components of `region` that contain at least one `seeds` pixel."""
    n, lab = cv2.connectedComponents(region.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(region, bool)
    hit = np.zeros(n, bool)
    hit[np.unique(lab[seeds & region])] = True
    hit[0] = False
    return hit[lab]


def ink_mask(clean_al, p=P):
    """Printed ink (text strokes, lines) of the aligned clean image: pixels darker than their
    local surroundings (L < GaussianBlur(L, ink_sigma) - ink_rel, raw CIELAB L) or gray < ink_gray,
    dilated by ink_dilate px (3x3) to cover the anti-aliasing halo. Returns (ink, Lraw)."""
    Lraw = cv2.cvtColor(clean_al.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[..., 0]
    gray = cv2.cvtColor(clean_al, cv2.COLOR_BGR2GRAY)
    ink = (Lraw < cv2.GaussianBlur(Lraw, (0, 0), p["ink_sigma"]) - p["ink_rel"]) | (gray < p["ink_gray"])
    if p["ink_dilate"]:
        ink = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=p["ink_dilate"]) > 0
    return ink, Lraw


def four_state(stained, clean_al, sig, p=P):
    """4-state mask + per-class diagnostics."""
    D, dL, lc = sig["D"], sig["dL"], sig["lab_c"]
    Lc = lc[..., 0]
    chroma = np.hypot(lc[..., 1], lc[..., 2])
    h, w = D.shape
    border = np.zeros((h, w), bool)
    if BORDER:
        border[:BORDER] = border[-BORDER:] = True; border[:, :BORDER] = border[:, -BORDER:] = True

    # printed ink of the clean image: no seeds / hysteresis there (text darkness differences
    # between the photos give D ~ 10..25 along text lines)
    ink, Lraw = ink_mask(clean_al, p)
    nonink = ~ink

    # seeds (non-ink only)
    core = (D >= p["thr_high"]) & nonink
    paper = (Lc > p["paper_L"]) & (chroma < p["paper_chroma"])
    faint_px = (dL >= p["faint_dl"]) & paper & nonink
    n, lab, st, _ = cv2.connectedComponentsWithStats(faint_px.astype(np.uint8), connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= p["faint_min_area"]
    keep[0] = False
    faint = keep[lab]
    seeds = core | faint

    # hysteresis: grow seeds into connected non-ink D >= thr_mid
    fg_paper = components_touching(((D >= p["thr_mid"]) & nonink) | seeds, seeds)
    # ink under a stain: D >= thr_mid and within ink_reach px of non-ink stain
    near = cv2.distanceTransform((~fg_paper).astype(np.uint8), cv2.DIST_L2, 5) <= p["ink_reach"]
    fg = components_touching(fg_paper | (ink & (D >= p["thr_mid"]) & near), fg_paper)
    # ink fully enclosed by stain (text under a marker stroke whose D stays < thr_mid): 4-connected
    # components of ~fg without any non-ink pixel, not touching the image edge
    n, lab = cv2.connectedComponents((~fg).astype(np.uint8), connectivity=4)
    if n > 1:
        hole = np.bincount(lab[~fg & nonink], minlength=n) == 0
        hole[0] = False
        hole[np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])] = False   # enclosed only
        fg |= hole[lab]
    fg_ink = fg & ink

    # ignore: ambiguous band + boundary ring + image border
    ring = cv2.dilate(fg.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=p["ring_iter"]).astype(bool) & ~fg
    ign = (~fg & (D >= p["thr_low"]) & (D < p["thr_high"])) | ring

    # hard negatives: confidently clean pixels on printed ink / colour graphics of the clean image.
    # Colour = saturation above hn_sat AND hn_sat_excess above the paper's own saturation
    # (median S over non-ink, non-border pixels), so tinted paper / blue casts do not count.
    sat = cv2.cvtColor(clean_al, cv2.COLOR_BGR2HSV)[..., 1]
    psel = nonink & ~border
    paper_sat = float(np.median(sat[psel])) if psel.any() else 0.0
    grad = np.hypot(cv2.Sobel(Lraw, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lraw, cv2.CV_32F, 0, 1, ksize=3))
    gthr = np.percentile(grad[~border], p["hn_grad_pct"])
    colour = (sat > p["hn_sat"]) & (sat > paper_sat + p["hn_sat_excess"])
    hn_px = colour | ((grad >= gthr) & (Lraw < p["hn_L"]))
    hn = (D < p["thr_low"]) & ~ring & ~fg & hn_px

    m = np.full((h, w), BG, np.uint8)
    m[hn] = HN
    m[ign] = IGN
    m[fg] = FG
    m[border] = IGN
    v = ~border
    nv = v.sum()
    rec = dict(frac_fg=float((m[v] == FG).sum() / nv), frac_hn=float((m[v] == HN).sum() / nv),
               frac_ign=float((m[v] == IGN).sum() / nv), frac_bg=float((m[v] == BG).sum() / nv),
               frac_core=float(core[v].sum() / nv), frac_faint_seed=float(faint[v].sum() / nv),
               frac_fg_from_faint_only=float((components_touching(fg, faint) & ~components_touching(fg, core))[v].sum() / nv),
               frac_ring=float(ring[v].sum() / nv), frac_paper=float(paper[v].sum() / nv),
               frac_ink=float(ink[v].sum() / nv), frac_fg_ink=float(fg_ink[v].sum() / nv), paper_sat=paper_sat,
               grad_p90=float(gthr), dL_p99=float(np.percentile(dL[v], 99)), D_p99=float(np.percentile(D[v], 99)))
    return m, rec


# ------------------------------------------------------------------------------- driver
def rec_path(out, split, sid, kind="rec"):
    return f"{out}/{kind}/{split}/{sid}.json"


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def process(job):
    split, sid, sp, cp, out, realign, save_sig, p = job
    stained, clean = cv2.imread(sp), cv2.imread(cp)
    assert stained is not None and clean is not None, (sp, cp)
    assert stained.shape == clean.shape, (sp, stained.shape, clean.shape)
    rp = rec_path(out, split, sid)
    if os.path.exists(rp) and not realign:
        arec = json.load(open(rp))
        clean_al = warp_clean(clean, H_from_rec(arec), clean.shape)
    else:
        clean_al, arec = align(stained, clean)
        arec.update(split=split, id=sid, h=stained.shape[0], w=stained.shape[1])
        write_json(rp, arec)
    sig = signals(stained, clean_al, p)
    m, rec = four_state(stained, clean_al, sig, p)
    os.makedirs(f"{out}/masks4/{split}", exist_ok=True)
    cv2.imwrite(f"{out}/masks4/{split}/{sid}.png", m)
    if save_sig:
        for k in ("D", "dL"):
            os.makedirs(f"{out}/sig/{k}/{split}", exist_ok=True)
            cv2.imwrite(f"{out}/sig/{k}/{split}/{sid}.png", np.clip(np.round(sig[k] * 4), 0, 255).astype(np.uint8))
    rec.update(split=split, id=sid, align_method=arec.get("method"))
    write_json(rec_path(out, split, sid, "rec4"), rec)
    return rec


def add_param_args(p):
    for k, v in P.items():
        p.add_argument(f"--{k}", type=type(v), default=v)


def params_from_args(a):
    return {k: getattr(a, k) for k in P}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default="data/raw/WACV2025-StainDoc/StainDoc")
    p.add_argument("--out", default="data/derived")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--ids", default="", help="comma list split/id to process only these")
    p.add_argument("--force", action="store_true", help="recompute pairs that already have a rec4 record")
    p.add_argument("--realign", action="store_true", help="recompute the alignment even if rec/ exists")
    p.add_argument("--save_sig", action="store_true", help="also write D and dL maps (~9 GB for all pairs)")
    add_param_args(p)
    a = p.parse_args()
    prm = params_from_args(a)
    jobs = []
    for split in ("train", "test"):
        for fn in sorted(os.listdir(f"{a.raw}/{split}/input"), key=lambda s: int(s.split(".")[0])):
            sid = fn.rsplit(".", 1)[0]
            jobs.append((split, sid, f"{a.raw}/{split}/input/{fn}", f"{a.raw}/{split}/target/{fn}",
                         a.out, a.realign, a.save_sig, prm))
    if a.ids:
        want = set(a.ids.split(","))
        jobs = [j for j in jobs if f"{j[0]}/{j[1]}" in want]
    os.makedirs(a.out, exist_ok=True)
    json.dump(prm, open(f"{a.out}/masks4_params.json", "w"), indent=1)
    all_jobs = jobs
    if not a.force:
        jobs = [j for j in jobs if not os.path.exists(rec_path(a.out, j[0], j[1], "rec4"))]
    print(f"{len(all_jobs) - len(jobs)} pairs already done, {len(jobs)} to process", flush=True)
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(process, jobs, chunksize=2)):
            if (i + 1) % 250 == 0:
                print(f"{i+1}/{len(jobs)}", flush=True)
    recs = [json.load(open(rec_path(a.out, j[0], j[1], "rec4"))) for j in all_jobs]
    recs.sort(key=lambda r: (r["split"], int(r["id"])))
    keys = ["split", "id"] + [k for k in recs[0] if k not in ("split", "id")]
    name = "masks4.csv" if not a.ids else "masks4_subset.csv"
    with open(f"{a.out}/{name}", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader(); wr.writerows(recs)
    print("DONE", len(recs))


if __name__ == "__main__":
    main()
