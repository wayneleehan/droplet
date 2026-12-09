"""Overlay predictions of a trained run on val images for visual QC.

Per image, a 2x3 panel (downscaled to --width per tile):
  stained input | clean target | Delta E diff map (red line = thr)
  GT overlay    | error map: TP green / FP red / FN blue | probability heatmap
If the image has GT or predicted pixels, a second panel zooms (x--zoom context) on
their bounding box, because the failing images usually have tiny stains.

Usage
  .venv/bin/python scripts/viz_preds.py --exp lora_thr25 --max_iou 0
  .venv/bin/python scripts/viz_preds.py --exp lora_thr25 --names test/2070 test/2083
Out   qc/preds_<exp>/<split>_<id>.jpg (+ _zoom.jpg), summary.csv
"""
import argparse
import csv
import json
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_lora_v1 import SegModel, border_valid, load_best, read_mask, read_rgb, to_tensor  # noqa: E402


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def overlay(img, mask, color, alpha=0.5):
    out = img.astype(np.float32)
    out[mask] = out[mask] * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.astype(np.uint8)


def heat(x, vmax):
    x = np.clip(x / vmax * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(x, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def panel(tiles, width):
    rs = []
    for t, name in tiles:
        h, w = t.shape[:2]
        rs.append(label(cv2.resize(t, (width, round(h * width / w)), interpolation=cv2.INTER_AREA), name))
    return np.vstack([np.hstack(rs[:3]), np.hstack(rs[3:])])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True)
    p.add_argument("--runs", default="runs")
    p.add_argument("--names", nargs="*", help="split/id; default: per_image.csv rows with iou <= --max_iou")
    p.add_argument("--max_iou", type=float, default=0.0)
    p.add_argument("--width", type=int, default=600)
    p.add_argument("--zoom", type=float, default=3.0, help="context factor around the GT/pred bbox")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    run = f"{a.runs}/{a.exp}"
    cfg = SimpleNamespace(**json.load(open(f"{run}/config.json")))
    out = a.out or f"qc/preds_{a.exp}"
    os.makedirs(out, exist_ok=True)
    per = {r["name"]: r for r in csv.DictReader(open(f"{run}/per_image.csv"))}
    names = a.names or [n for n, r in per.items() if float(r["iou"]) <= a.max_iou]
    print(f"{len(names)} images -> {out}")

    model = SegModel(cfg).cuda()
    load_best(model, run)
    model.eval()

    rows = []
    for name in names:
        split, sid = name.split("/")
        img = read_rgb(f"{cfg.raw}/{split}/input/{sid}.jpg")
        clean = read_rgb(f"{cfg.raw}/{split}/target/{sid}.jpg")
        gt = read_mask(f"{cfg.masks}/thr{cfg.thr}/{split}/{sid}.png")
        de = cv2.imread(f"data/derived/diff/{split}/{sid}.png", cv2.IMREAD_GRAYSCALE)
        h, w = gt.shape
        valid = border_valid(h, w, cfg.ignore_border)
        x = cv2.copyMakeBorder(img, 0, -h % 16, 0, -w % 16, cv2.BORDER_REPLICATE)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            prob = torch.sigmoid(model(to_tensor(x)[None].cuda())[0, 0, :h, :w].float()).cpu().numpy()
        pred = (prob > 0.5) & valid
        g = gt & valid
        tp, fp, fn = (pred & g).sum(), (pred & ~g).sum(), (~pred & g).sum()
        if clean.shape[:2] != (h, w):
            clean = cv2.resize(clean, (w, h))

        err = img.copy()
        err = overlay(err, pred & g, (0, 220, 0), 0.6)
        err = overlay(err, pred & ~g, (255, 0, 0), 0.6)
        err = overlay(err, ~pred & g, (0, 80, 255), 0.6)
        dmap = heat(de.astype(np.float32), 60)
        dmap[np.abs(de.astype(int) - cfg.thr) <= 0] = (255, 0, 0)
        tiles = [(img, f"{name} stained"), (clean, "clean"), (dmap, f"dE (0-60, red={cfg.thr})"),
                 (overlay(img, g, (0, 220, 0)), f"GT thr{cfg.thr} {g.sum()}px"),
                 (err, f"TP{tp} FP{fp} FN{fn}"), (heat(prob, 1.0), f"prob max {prob[valid].max():.2f}")]
        cv2.imwrite(f"{out}/{split}_{sid}.jpg", cv2.cvtColor(panel(tiles, a.width), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

        any_px = g | pred
        if any_px.any():
            ys, xs = np.where(any_px)
            cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
            half = max(ys.max() - ys.min(), xs.max() - xs.min(), 64) * a.zoom / 2
            y0, y1 = int(max(cy - half, 0)), int(min(cy + half, h))
            x0, x1 = int(max(cx - half, 0)), int(min(cx + half, w))
            c = lambda t: t[y0:y1, x0:x1]
            zt = [(c(img), f"zoom y{y0}:{y1} x{x0}:{x1}"), (c(clean), "clean"), (c(dmap), "dE"),
                  (c(overlay(img, g, (0, 220, 0))), "GT"), (c(err), "TP/FP/FN"), (c(heat(prob, 1.0)), "prob")]
            cv2.imwrite(f"{out}/{split}_{sid}_zoom.jpg", cv2.cvtColor(panel(zt, a.width), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])

        r = dict(name=name, iou=per.get(name, {}).get("iou"), gt_px=int(g.sum()), pred_px=int(pred.sum()),
                 tp=int(tp), fp=int(fp), fn=int(fn), prob_max=round(float(prob[valid].max()), 3),
                 de_p99=float(np.percentile(de[valid], 99)), de_max=int(de[valid].max()))
        rows.append(r)
        print(r)

    with open(f"{out}/summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
