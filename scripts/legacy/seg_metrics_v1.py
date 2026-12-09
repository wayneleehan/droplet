"""Stage 4 metrics for binary stain masks (numpy bool arrays, full resolution).

- IoU / Dice: pixel counts accumulated over the whole val set, then computed once.
- Boundary F-score at tolerance d px: boundary = mask minus its 3x3 erosion.
  precision = share of predicted boundary pixels within d px of a GT boundary pixel,
  recall    = share of GT boundary pixels within d px of a predicted boundary pixel,
  F = harmonic mean; averaged over images. Both boundaries empty -> 1; one empty -> 0.
- Small-component recall: GT 8-connected components with area < 500 px; a component is
  detected when the prediction covers >= 50% of it. Reported as detected / total over
  the whole val set (plus the count).
Pixels outside `valid` (padding, ignored border) are excluded everywhere.
"""
import cv2
import numpy as np

K3 = np.ones((3, 3), np.uint8)


def boundary(m):
    m8 = m.astype(np.uint8)
    return m & ~(cv2.erode(m8, K3, borderType=cv2.BORDER_REPLICATE) > 0)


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


class SegMeter:
    def __init__(self, tolerances=(2, 5), small_area=500, small_cover=0.5):
        self.tol, self.small_area, self.small_cover = tolerances, small_area, small_cover
        self.tp = self.fp = self.fn = 0
        self.bf = {d: [] for d in tolerances}
        self.small_hit = self.small_tot = 0
        self.per_image = []

    def add(self, pred, gt, valid=None, name=""):
        if valid is not None:
            pred, gt = pred & valid, gt & valid
        tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
        self.tp += tp; self.fp += fp; self.fn += fn
        row = dict(name=name, iou=tp / (tp + fp + fn) if tp + fp + fn else 1.0, gt_frac=float(gt.mean()))
        for d in self.tol:
            f = boundary_f(pred, gt, d)
            self.bf[d].append(f); row[f"bf{d}"] = f
        n, lab, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
        small = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] < self.small_area]
        if small:
            cover = np.bincount(lab[pred].ravel(), minlength=n)
            hits = sum(cover[i] >= self.small_cover * stats[i, cv2.CC_STAT_AREA] for i in small)
            self.small_hit += int(hits); self.small_tot += len(small)
        self.per_image.append(row)
        return row

    def result(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        out = dict(iou=tp / max(tp + fp + fn, 1), dice=2 * tp / max(2 * tp + fp + fn, 1),
                   small_recall=self.small_hit / self.small_tot if self.small_tot else float("nan"),
                   small_n=self.small_tot, n_images=len(self.per_image))
        for d in self.tol:
            out[f"bf{d}"] = float(np.mean(self.bf[d])) if self.bf[d] else float("nan")
        return out
