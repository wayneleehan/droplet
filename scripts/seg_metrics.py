"""Metrics for 4-state stain masks (v2; v1 is scripts/legacy/seg_metrics_v1.py).

Mask values: 0 background, 1 stain, 2 hard-negative printed ink, 255 ignore.
`pred` is a full-resolution bool array. Pixel metrics (IoU, Dice, FPR) use valid = (mask != 255).
Shape metrics (BF, instance matching, ellipse geometry) use shape_pred(): valid pixels plus the
2 px ignore ring around GT, so over-expansion into the ring counts as a boundary error instead of
being trimmed exactly to the GT outline.

Pixel metrics
  IoU / Dice      pixel counts pooled over the val set.
  BF<d>           boundary F-score at tolerance d px (boundary = mask minus 3x3 erosion),
                  averaged over images; both empty -> 1, one empty -> 0.
  FPR_hard_neg    pooled share of hard-negative pixels (2) predicted as stain.
Instance metrics (8-connected components of GT = 1 and of the valid prediction)
  a GT component is recalled when some predicted component has IoU >= 0.3 with it;
  recall_tiny (A < 256 px), recall_small (256 <= A < 1024), recall_large (A >= 1024).
Droplet ellipse geometry (3D impact-angle proxy)
  GT components with 25 <= A <= 25000 and solidity A / convex-hull area > 0.6, matched to
  their best-IoU predicted component (IoU >= 0.3), both external contours >= 5 points.
  cv2.fitEllipse -> W = minor, L = major axis, theta = major-axis orientation in [0, 180),
  r = clip(W / (L + eps), 0, 1), alpha = asin(r) in degrees.
  Errors: |dr|, |d alpha|, d theta = min(|dt|, 180 - |dt|). d theta is also reported for
  elongated droplets only (r_gt < 0.8): for near-circles the orientation is undefined.
Composite model-selection score: iou - 0.5 * (dalpha_mean / 45) + 0.3 * recall_tiny
  (dalpha_mean -> 45 and recall_tiny -> 0 when undefined).
"""
import cv2
import numpy as np

BG, FG, HN, IGN = 0, 1, 2, 255
TINY, SMALL = 256, 1024
MATCH_IOU = 0.3
GEO_MIN_A, GEO_MAX_A, GEO_MIN_SOLIDITY = 25, 25000, 0.6
K3 = np.ones((3, 3), np.uint8)
EPS = 1e-6


def boundary(m):
    return m & ~(cv2.erode(m.astype(np.uint8), K3, borderType=cv2.BORDER_REPLICATE) > 0)


def dist_to(b):
    """Distance of every pixel to the nearest True pixel of b."""
    return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)


def boundary_f(pred, gt, d):
    bp, bg = boundary(pred), boundary(gt)
    if not bp.any() and not bg.any():
        return 1.0
    if not bp.any() or not bg.any():
        return 0.0
    p = float((dist_to(bg)[bp] <= d).mean())
    r = float((dist_to(bp)[bg] <= d).mean())
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def fit_ellipse(contour):
    """-> dict(cx, cy, W, L, theta, r, alpha) or None. theta = major-axis orientation, deg [0, 180)."""
    if contour is None or len(contour) < 5:
        return None
    (cx, cy), (d1, d2), ang = cv2.fitEllipse(contour)
    W, L = min(d1, d2), max(d1, d2)
    theta = (ang + (90.0 if d2 > d1 else 0.0)) % 180.0     # fitEllipse: d1 lies along `ang`
    r = float(np.clip(W / (L + EPS), 0.0, 1.0))
    return dict(cx=cx, cy=cy, W=W, L=L, theta=theta, r=r, alpha=float(np.degrees(np.arcsin(r))),
                box=((cx, cy), (d1, d2), ang))


def component_contour(lab, stats, k):
    x, y, w, h = (int(stats[k, i]) for i in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    sub = np.pad((lab[y:y + h, x:x + w] == k).astype(np.uint8), 1)
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    return c + np.array([[x - 1, y - 1]], np.int32)


def shape_pred(pred, mask, ring_iter=2):
    """Prediction used for shape metrics (BF, instance matching, ellipse geometry): valid pixels
    plus the ignore pixels of the GT boundary ring (3x3 dilation x ring_iter, as make_masks.py).
    Trimming the ring away would cut any over-expanded prediction exactly to the GT outline and
    hide boundary errors; ignore pixels of the ambiguous band away from GT are still dropped."""
    gt = mask == FG
    ring = (cv2.dilate(gt.astype(np.uint8), K3, iterations=ring_iter) > 0) & (mask == IGN)
    return pred & ((mask != IGN) | ring)


def angle_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def match_instances(pred, gt):
    """Connected components + best-IoU match of every GT component.
    -> (gl, gstats, pl, pstats, best_iou[ng+1], best_pred[ng+1])"""
    ng, gl, gs, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    npr, pl, ps, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    best_iou, best_pred = np.zeros(ng), np.zeros(ng, np.int64)
    if ng > 1 and npr > 1:
        both = (gl > 0) & (pl > 0)
        pair = gl[both].astype(np.int64) * npr + pl[both]
        u, inter = np.unique(pair, return_counts=True)
        gi, pi = u // npr, u % npr
        iou = inter / (gs[gi, cv2.CC_STAT_AREA] + ps[pi, cv2.CC_STAT_AREA] - inter)
        order = np.argsort(iou)                          # ascending: the last write per GT is the best
        best_iou[gi[order]] = iou[order]
        best_pred[gi[order]] = pi[order]
    return gl, gs, pl, ps, best_iou, best_pred


def droplet_geometry(gl, gs, pl, ps, best_iou, best_pred, name=""):
    """Per matched well-formed droplet: GT and predicted ellipse parameters and errors."""
    rows = []
    for k in range(1, len(best_iou)):
        A = int(gs[k, cv2.CC_STAT_AREA])
        if not (GEO_MIN_A <= A <= GEO_MAX_A) or best_iou[k] < MATCH_IOU:
            continue
        cg = component_contour(gl, gs, k)
        if cg is None or len(cg) < 5:
            continue
        hull = cv2.contourArea(cv2.convexHull(cg))
        solidity = A / hull if hull > 0 else 1.0
        if solidity <= GEO_MIN_SOLIDITY:
            continue
        cp = component_contour(pl, ps, int(best_pred[k]))
        eg, ep = fit_ellipse(cg), fit_ellipse(cp)
        if eg is None or ep is None:
            continue
        rows.append(dict(name=name, gt_id=k, area=A, solidity=float(min(solidity, 1.0)), iou=float(best_iou[k]),
                         r_gt=eg["r"], r_pred=ep["r"], alpha_gt=eg["alpha"], alpha_pred=ep["alpha"],
                         theta_gt=eg["theta"], theta_pred=ep["theta"],
                         d_r=abs(ep["r"] - eg["r"]), d_alpha=abs(ep["alpha"] - eg["alpha"]),
                         d_theta=angle_diff(ep["theta"], eg["theta"]),
                         _eg=eg, _ep=ep, _cg=cg, _cp=cp))
    return rows


class SegMeter:
    def __init__(self, tolerances=(1, 2, 5)):
        self.tol = tolerances
        self.tp = self.fp = self.fn = 0
        self.hn_fp = self.hn_tot = 0
        self.bf = {d: [] for d in tolerances}
        self.inst = {s: [0, 0] for s in ("tiny", "small", "large")}   # [recalled, total]
        self.per_image, self.droplets = [], []

    def add(self, pred, mask, name=""):
        valid = mask != IGN
        gt = mask == FG
        hn = mask == HN
        shape = shape_pred(pred, mask)
        pred = pred & valid
        tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
        self.tp += tp; self.fp += fp; self.fn += fn
        hfp, htot = int((pred & hn).sum()), int(hn.sum())
        self.hn_fp += hfp; self.hn_tot += htot
        row = dict(name=name, iou=tp / (tp + fp + fn) if tp + fp + fn else 1.0, gt_frac=float(gt[valid].mean()),
                   fpr_hard_neg=hfp / htot if htot else float("nan"))
        for d in self.tol:
            f = boundary_f(shape, gt, d)
            self.bf[d].append(f); row[f"bf{d}"] = f
        gl, gs, pl, ps, biou, bpred = match_instances(shape, gt)
        area = gs[1:, cv2.CC_STAT_AREA]
        hit = biou[1:] >= MATCH_IOU
        for s, sel in (("tiny", area < TINY), ("small", (area >= TINY) & (area < SMALL)), ("large", area >= SMALL)):
            self.inst[s][0] += int(hit[sel].sum()); self.inst[s][1] += int(sel.sum())
            row[f"n_{s}"] = int(sel.sum()); row[f"recall_{s}"] = float(hit[sel].mean()) if sel.any() else float("nan")
        geo = droplet_geometry(gl, gs, pl, ps, biou, bpred, name)
        self.droplets += [{k: v for k, v in g.items() if not k.startswith("_")} for g in geo]
        row["n_geo"] = len(geo)
        row["d_alpha_mean"] = float(np.mean([g["d_alpha"] for g in geo])) if geo else float("nan")
        self.per_image.append(row)
        return row

    def result(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        out = dict(iou=tp / max(tp + fp + fn, 1), dice=2 * tp / max(2 * tp + fp + fn, 1),
                   fpr_hard_neg=self.hn_fp / self.hn_tot if self.hn_tot else float("nan"),
                   n_images=len(self.per_image))
        for d in self.tol:
            out[f"bf{d}"] = float(np.mean(self.bf[d])) if self.bf[d] else float("nan")
        for s, (h, t) in self.inst.items():
            out[f"recall_{s}"] = h / t if t else float("nan")
            out[f"n_{s}"] = t
        g = self.droplets
        out["n_geo"] = len(g)
        for k in ("d_r", "d_alpha", "d_theta"):
            v = np.array([x[k] for x in g], float)
            out[f"{k}_mean"] = float(v.mean()) if v.size else float("nan")
            out[f"{k}_median"] = float(np.median(v)) if v.size else float("nan")
        v = np.array([x["d_theta"] for x in g if x["r_gt"] < 0.8], float)
        out["d_theta_elong_mean"] = float(v.mean()) if v.size else float("nan")
        out["n_geo_elong"] = int(v.size)
        out["score"] = composite_score(out)
        return out


def composite_score(res):
    da = res.get("d_alpha_mean", float("nan"))
    rt = res.get("recall_tiny", float("nan"))
    da = 45.0 if not np.isfinite(da) else da
    rt = 0.0 if not np.isfinite(rt) else rt
    return float(res["iou"] - 0.5 * (da / 45.0) + 0.3 * rt)
