"""Visual QC of a trained v2 run (4-state masks) on selected val pages.

Per page, a 2x2 comparison (each tile --width px wide, all drawn at native resolution first):
  1 stained | clean-diff map D (0..60, inferno) side by side, colorbar + page info below
  2 4-state pseudo label: 0 dark (dimmed page), 1 stain green, 2 hard-negative cyan, 255 ignore yellow
  3 prediction (prob > 0.5, ignore dropped) on the stained page: TP green, FP red, FN blue,
    ignore pixels dimmed gray; label = page IoU, FPR on hard negatives
  4 droplet geometry (seg_metrics.droplet_geometry on shape_pred(prob > 0.5, mask), i.e. valid
    pixels plus the GT ignore ring) on the desaturated page: fitted ellipse +
    major-axis line, GT green / prediction red, text = predicted impact angle alpha_pred and
    |d alpha| (deg). Also saved at native resolution as <split>_<id>_geo_full.jpg.

Page selection
  --names split/id ...        explicit pages
  otherwise                   all val pages of docs 21 and 22 (split.csv `doc`)
                              + top --n_arrows val pages by hard-negative pixels on coloured print,
                                (mask == 2) & (HSV S of the aligned clean image > 50)
  --max_iou X                 also pages of runs/<exp>/per_image.csv with iou <= X (if present)

Usage
  .venv/bin/python scripts/viz_preds.py --exp lora_v2
  .venv/bin/python scripts/viz_preds.py --exp lora_v2 --names test/2083 test/2101
Out  qc/preds_<exp>/<split>_<id>.jpg, <split>_<id>_geo_full.jpg, summary.csv (one SegMeter row
     per page; n_geo = number of geometry droplets, d_alpha_mean their mean |d alpha|),
     droplets.csv (all droplet rows, private keys dropped)
"""
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_masks import H_from_rec, P, signals, warp_clean  # noqa: E402
from seg_metrics import FG, HN, IGN, SegMeter, droplet_geometry, match_instances, shape_pred  # noqa: E402

REC_DIR = "data/derived/rec"
ARROW_DOCS = ("21", "22")
HN_SAT = 50
D_MAX = 60.0
GT_C, PR_C = (0, 220, 0), (255, 40, 40)                    # RGB
MASK_LUT = {FG: (0, 220, 0), HN: (0, 230, 230), IGN: (255, 230, 0)}
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 90]
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ----------------------------------------------------------------------------- io
def raw_paths(raw, split, sid):
    return f"{raw}/{split}/input/{sid}.jpg", f"{raw}/{split}/target/{sid}.jpg"


def aligned_clean(raw, split, sid, shape=None):
    """Clean page (BGR) warped into the stained frame with the stored alignment record."""
    sp, cp = raw_paths(raw, split, sid)
    clean = cv2.imread(cp)
    assert clean is not None, cp
    shape = shape or clean.shape
    rp = f"{REC_DIR}/{split}/{sid}.json"
    if os.path.exists(rp):
        return warp_clean(clean, H_from_rec(json.load(open(rp))), shape)
    print(f"  warning: no alignment record {rp}, using the unwarped clean image")
    return clean if clean.shape[:2] == shape[:2] else cv2.resize(clean, (shape[1], shape[0]))


def diff_map(job):
    """(raw, split, sid) -> float32 D map in the stained frame (Pool worker)."""
    raw, split, sid = job
    stained = cv2.imread(raw_paths(raw, split, sid)[0])
    assert stained is not None, (split, sid)
    return signals(stained, aligned_clean(raw, split, sid, stained.shape), P)["D"]


def hn_color_count(job):
    """(raw, masks, split, sid) -> # hard-negative pixels on coloured print, or -1 if no mask yet."""
    raw, masks, split, sid = job
    m = cv2.imread(f"{masks}/{split}/{sid}.png", cv2.IMREAD_UNCHANGED)
    if m is None:
        return -1
    sat = cv2.cvtColor(aligned_clean(raw, split, sid, m.shape), cv2.COLOR_BGR2HSV)[..., 1]
    return int(((m == HN) & (sat > HN_SAT)).sum())


# ------------------------------------------------------------------------ selection
def select_pages(a, cfg, run, records, workers):
    """-> ordered dict {(split, id): reason}."""
    if a.names:
        return {tuple(n.split("/")): "names" for n in a.names}
    sel = {}
    for r in records:
        if r["doc"] in ARROW_DOCS:
            sel[(r["split"], r["id"])] = f"doc{r['doc']}"
    if a.n_arrows > 0:
        jobs = [(cfg.raw, cfg.masks, r["split"], r["id"]) for r in records]
        print(f"ranking {len(jobs)} val pages by coloured hard-negative pixels ...")
        with Pool(workers) as pool:
            counts = pool.map(hn_color_count, jobs, chunksize=4)
        missing = sum(c < 0 for c in counts)
        if missing:
            print(f"  warning: {missing} val pages have no mask yet, skipped in the ranking")
        order = np.argsort(counts)[::-1]
        added = 0
        for i in order:
            if added >= a.n_arrows or counts[i] <= 0:
                break
            key = (records[i]["split"], records[i]["id"])
            if key not in sel:
                sel[key] = f"hn_color={counts[i]}"
                added += 1
            else:
                sel[key] += f"+hn_color={counts[i]}"
    if a.max_iou is not None:
        pp = f"{run}/per_image.csv"
        if os.path.exists(pp):
            for r in csv.DictReader(open(pp)):
                if float(r["iou"]) <= a.max_iou:
                    sel.setdefault(tuple(r["name"].split("/")), f"iou={float(r['iou']):.2f}")
        else:
            print(f"  warning: {pp} not found, --max_iou ignored")
    return sel


# ---------------------------------------------------------------------- drawing
def label(img, lines, scale=0.7, y0=26, dy=26):
    img = img.copy()
    lines = [lines] if isinstance(lines, str) else lines
    hb = min(img.shape[0], y0 + dy * (len(lines) - 1) + 10)
    img[:hb] = (img[:hb].astype(np.float32) * 0.35).astype(np.uint8)   # dark band behind the text
    for i, t in enumerate(lines):
        y = y0 + i * dy
        cv2.putText(img, t, (8, y), FONT, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, t, (8, y), FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def overlay(img, mask, color, alpha=0.6):
    out = img.astype(np.float32)
    out[mask] = out[mask] * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.astype(np.uint8)


def heat(x, vmax):
    x = np.clip(x / vmax * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(x, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def resize_w(img, width):
    h, w = img.shape[:2]
    return cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def gray3(img, lift=0.0):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = g * (1 - lift) + 255 * lift
    return np.repeat(g[..., None], 3, -1).astype(np.uint8)


def tile_ref(img, D, width, info):
    """Panel 1: stained | D heatmap side by side in the upper part, colorbar + info below."""
    h, w = img.shape[:2]
    th = round(h * width / w)
    tile = np.full((th, width, 3), 24, np.uint8)
    half = width // 2
    sh = min(th, round(h * half / w))
    sw = round(w * sh / h)
    for k, src in enumerate((img, heat(D, D_MAX))):
        x0 = k * half + (half - sw) // 2
        tile[:sh, x0:x0 + sw] = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
    y = sh + 12
    if th - y >= 40:                                       # colorbar 0..D_MAX
        bw = width - 80
        bar = heat(np.tile(np.linspace(0, D_MAX, bw, dtype=np.float32), (14, 1)), D_MAX)
        tile[y:y + 14, 40:40 + bw] = bar
        for v in (0, 15, 30, 45, 60):
            x = 40 + round(v / D_MAX * (bw - 1))
            cv2.putText(tile, str(v), (x - 8, y + 34), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        y += 64
    for i, t in enumerate(info):
        if y + i * 26 > th - 6:
            break
        cv2.putText(tile, t, (12, y + i * 26), FONT, 0.65, (235, 235, 235), 1, cv2.LINE_AA)
    return label(tile, ["stained | clean diff D (0-60)"])


def draw_mask4(img, mask):
    out = (img.astype(np.float32) * 0.2).astype(np.uint8)  # 0: dark, page dimly visible
    for v, c in MASK_LUT.items():
        out[mask == v] = c
    return out


def draw_pred(img, pred, mask):
    gt, ign = mask == FG, mask == IGN
    out = img.copy()
    out[ign] = (gray3(img)[ign].astype(np.float32) * 0.45 + 60).astype(np.uint8)
    out = overlay(out, pred & gt, (0, 220, 0))
    out = overlay(out, pred & ~gt, (255, 0, 0))
    out = overlay(out, ~pred & gt, (0, 80, 255))
    return out


def axis_line(img, e, color, t):
    th = np.radians(e["theta"])
    d = np.array([np.cos(th), np.sin(th)]) * e["L"] / 2
    c = np.array([e["cx"], e["cy"]])
    p0, p1 = np.round(c - d).astype(int), np.round(c + d).astype(int)
    cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), color, t, cv2.LINE_AA)


def draw_geometry(img, geo):
    """Panel 4 at native resolution: desaturated page, GT/pred ellipses + major axes, alpha text."""
    h, w = img.shape[:2]
    out = gray3(img, lift=0.35)
    t = 2 if max(h, w) < 2000 else 3
    fs = max(0.6, 0.5 * w / 900)
    ft = max(1, round(fs * 1.6))
    for g in geo:
        for e, c in ((g["_eg"], GT_C), (g["_ep"], PR_C)):
            cv2.ellipse(out, e["box"], c, t, cv2.LINE_AA)
            axis_line(out, e, c, t)
    for g in geo:                                          # text last so lines never cover it
        eg = g["_eg"]
        txt = f"a{g['alpha_pred']:.0f} d{g['d_alpha']:.0f}"
        x = int(eg["cx"] + eg["L"] / 2 + 4)
        y = int(eg["cy"] + 6 * fs)
        (tw, _), _ = cv2.getTextSize(txt, FONT, fs, ft)
        x = min(max(x, 2), w - tw - 2)
        cv2.putText(out, txt, (x, y), FONT, fs, (0, 0, 0), ft + 3, cv2.LINE_AA)
        cv2.putText(out, txt, (x, y), FONT, fs, (255, 255, 0), ft, cv2.LINE_AA)
    return out


def grid(tiles, width):
    rs = [t if t.shape[1] == width else resize_w(t, width) for t in tiles]
    hmin = min(r.shape[0] for r in rs)
    rs = [r[:hmin] for r in rs]
    return np.vstack([np.hstack(rs[:2]), np.hstack(rs[2:])])


def fmt(v, f=".3f"):
    return "nan" if v is None or not np.isfinite(v) else format(v, f)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


# ------------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", required=True)
    p.add_argument("--runs", default="runs")
    p.add_argument("--names", nargs="*", help="split/id ...; default: automatic selection (see above)")
    p.add_argument("--n_arrows", type=int, default=12, help="top val pages by coloured hard-negative px")
    p.add_argument("--max_iou", type=float, default=None, help="add per_image.csv pages with iou <= X")
    p.add_argument("--width", type=int, default=900, help="tile width of the 2x2 comparison")
    p.add_argument("--out", default=None)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()

    run = f"{a.runs}/{a.exp}"
    cfg = SimpleNamespace(**json.load(open(f"{run}/config.json")))
    out = a.out or f"qc/preds_{a.exp}"
    os.makedirs(out, exist_ok=True)

    import torch  # noqa: F401  (after argparse: --help stays fast)
    from train_lora import SegModel, load_best, load_records, predict_page, read_mask4, read_rgb, to_tensor

    records = load_records(cfg, "val")
    docs = {(r["split"], r["id"]): r["doc"] for r in records}
    pool = Pool(min(a.workers, 8))                         # forked before CUDA init
    sel = select_pages(a, cfg, run, records, a.workers)
    pages = list(sel)
    print(f"{len(pages)} pages -> {out}")
    if not pages:
        return

    model = SegModel(cfg).cuda()
    load_best(model, run)
    model.eval()

    meter, rows, drops = SegMeter(), [], []
    Ds = pool.imap(diff_map, [(cfg.raw, s, i) for s, i in pages])
    for (split, sid), D in zip(pages, Ds):
        name = f"{split}/{sid}"
        img = read_rgb(raw_paths(cfg.raw, split, sid)[0])
        mask = read_mask4(f"{cfg.masks}/{split}/{sid}.png")
        assert mask.shape == img.shape[:2], (name, mask.shape, img.shape)
        prob = predict_page(model, to_tensor(img)[None], cfg.crop, cfg.overlap, cfg.val_tile_batch_size)
        prob = prob.cpu().numpy()
        valid = mask != IGN
        pred = (prob > 0.5) & valid
        gt = mask == FG

        row = meter.add(prob > 0.5, mask, name)             # raw bool: SegMeter applies shape_pred itself
        geo = droplet_geometry(*match_instances(shape_pred(prob > 0.5, mask), gt), name)
        drops += [{k: v for k, v in g.items() if not k.startswith("_")} for g in geo]
        tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
        row = dict(name=name, doc=docs.get((split, sid), ""), sel=sel[(split, sid)], **{k: v for k, v in row.items() if k != "name"},
                   gt_px=int(gt.sum()), pred_px=int(pred.sum()), tp=tp, fp=fp, fn=fn,
                   hn_px=int((mask == HN).sum()), hn_fp=int((pred & (mask == HN)).sum()),
                   prob_max=float(prob[valid].max()) if valid.any() else float("nan"))
        rows.append(row)

        geo_full = draw_geometry(img, geo)
        cv2.imwrite(f"{out}/{split}_{sid}_geo_full.jpg", cv2.cvtColor(geo_full, cv2.COLOR_RGB2BGR), JPEG)
        info = [f"{name}  doc {row['doc']}  [{row['sel']}]",
                f"IoU {fmt(row['iou'])}  BF2 {fmt(row['bf2'])}  FPR_hn {fmt(row['fpr_hard_neg'])}",
                f"GT {row['gt_px']}px  pred {row['pred_px']}px  prob max {fmt(row['prob_max'], '.2f')}",
                f"recall tiny/small/large {fmt(row['recall_tiny'], '.2f')}/{fmt(row['recall_small'], '.2f')}"
                f"/{fmt(row['recall_large'], '.2f')}",
                f"droplets {len(geo)}  mean d_alpha {fmt(row['d_alpha_mean'], '.1f')} deg",
                f"D p99 {np.percentile(D[valid], 99) if valid.any() else float('nan'):.1f}"]
        W = a.width
        f = lambda m: 100 * float(m.mean())  # noqa: E731
        tiles = [
            tile_ref(img, D, W, info),
            label(resize_w(draw_mask4(img, mask), W),
                  ["mask4: 0 dark  1 stain green  2 HN cyan  255 ignore yellow",
                   f"stain {f(mask == FG):.2f}%  HN {f(mask == HN):.1f}%  ignore {f(mask == IGN):.1f}%"]),
            label(resize_w(draw_pred(img, pred, mask), W),
                  [f"pred: IoU {fmt(row['iou'])}  FPR_hn {fmt(row['fpr_hard_neg'])}",
                   f"TP green {tp}  FP red {fp}  FN blue {fn}  ignore gray"]),
            label(resize_w(geo_full, W),
                  [f"geometry: GT green / pred red, n={len(geo)}",
                   f"text: alpha_pred | d_alpha (deg), mean d_alpha {fmt(row['d_alpha_mean'], '.1f')}"]),
        ]
        cv2.imwrite(f"{out}/{split}_{sid}.jpg", cv2.cvtColor(grid(tiles, W), cv2.COLOR_RGB2BGR), JPEG)
        print(f"{name:12s} doc {row['doc']:>3s} iou {fmt(row['iou'])} fpr_hn {fmt(row['fpr_hard_neg'])} "
              f"droplets {len(geo)} d_alpha {fmt(row['d_alpha_mean'], '.1f')}  [{row['sel']}]", flush=True)
    pool.close()

    write_csv(f"{out}/summary.csv", rows)
    write_csv(f"{out}/droplets.csv", drops)
    res = meter.result()
    print("overall:", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
    print(f"wrote {len(rows)} pages, {len(drops)} droplets -> {out}")


if __name__ == "__main__":
    main()
