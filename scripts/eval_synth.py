"""Synthetic-data eval: (1) un-banded satellite/tiny recall, (2) impact angle vs label, (3) StainDoc forgetting.
usage: eval_synth.py infer|check1|check2|check3|all   (infer caches probs under runs/<exp>/eval_cache/)"""
import sys, os, json, csv, glob
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import torch
from torch.utils.data import DataLoader
import train_lora as T
from seg_metrics import (match_instances, boundary_f, fit_ellipse, component_contour, angle_diff, TINY, SMALL, MATCH_IOU)

RUNS = "runs"
CKPT = {"before": "lora_v2_masks4", "after": "lora_v2_synth"}
SYN = ["--raw", "data/drive_raw", "--img_tmpl", "{raw}/{split}/scenes/{id}.png", "--masks", "data/derived/synth4",
       "--split_csv", "data/derived/synth4/split.csv", "--exclude", ""]


def args(extra=()):
    return T.parse_args(["--exp", "eval_tmp", *extra])


def build(exp):
    a = args()
    m = T.SegModel(a).cuda()
    T.load_best(m, f"{RUNS}/{exp}")
    m.eval()
    return m, a


def cache_dir(tag):
    d = f"{RUNS}/{CKPT[tag]}/eval_cache"
    os.makedirs(d, exist_ok=True)
    return d


def recs():
    return T.load_records(args(SYN), "val")


def infer():
    rs = recs()
    for tag, exp in CKPT.items():
        d = cache_dir(tag)
        if all(os.path.exists(f"{d}/{r['id']}.npz") for r in rs):
            continue
        m, a = build(exp)
        for r in rs:
            p = f"{d}/{r['id']}.npz"
            if os.path.exists(p):
                continue
            x = T.to_tensor(T.read_rgb(r["img"]))[None]
            prob = T.predict_page(m, x, a.crop, a.overlap, a.val_tile_batch_size).cpu().numpy()
            np.savez_compressed(p, prob=prob.astype(np.float16), pred=prob > 0.5)
            print("infer", tag, r["id"], flush=True)
        del m; torch.cuda.empty_cache()


def load_gt(r):
    raw = os.path.dirname(os.path.dirname(r["img"]))
    main = cv2.imread(f"{raw}/masks/{r['id']}.png", cv2.IMREAD_UNCHANGED)
    sat = cv2.imread(f"{raw}/satellite_masks/{r['id']}.png", cv2.IMREAD_UNCHANGED)
    return main, sat, json.load(open(f"{raw}/labels/{r['id']}.json"))


def binstats(pred, gt, with_iou=True):
    """per-component (area, iou-hit, cover-hit) for GT components."""
    ng, gl, gs, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    _, _, _, _, biou, _ = match_instances(pred, gt)
    cnt = np.bincount(gl[pred & gt], minlength=ng)
    area = gs[1:, cv2.CC_STAT_AREA]
    return area, biou[1:] >= MATCH_IOU, cnt[1:] / area >= 0.5


def check1():
    rs = recs()
    out = {}
    for tag in CKPT:
        d = cache_dir(tag)
        acc = {k: [] for k in ("all", "sat")}
        tp = fp = fn = 0
        bf1, bf2 = [], []
        for r in rs:
            pred = np.load(f"{d}/{r['id']}.npz")["pred"]
            main, sat, _ = load_gt(r)
            gt = (main > 0) | (sat > 0)
            satonly = (sat > 0) & ~(main > 0)
            tp += int((pred & gt).sum()); fp += int((pred & ~gt).sum()); fn += int((~pred & gt).sum())
            bf1.append(boundary_f(pred, gt, 1)); bf2.append(boundary_f(pred, gt, 2))
            acc["all"].append(binstats(pred, gt)); acc["sat"].append(binstats(pred, satonly))
        res = dict(precision=tp / (tp + fp), pixel_recall=tp / (tp + fn), iou=tp / (tp + fp + fn), bf1=float(np.mean(bf1)), bf2=float(np.mean(bf2)))
        for key in acc:
            area = np.concatenate([a[0] for a in acc[key]]); ih = np.concatenate([a[1] for a in acc[key]]); ch = np.concatenate([a[2] for a in acc[key]])
            bins = dict(tiny=area < TINY, small=(area >= TINY) & (area < SMALL), large=area >= SMALL, tiny_le4=area <= 4,
                        tiny_5_16=(area > 4) & (area <= 16), tiny_17_255=(area > 16) & (area < TINY), all=area > 0)
            for b, sel in bins.items():
                res[f"{key}_{b}_n"] = int(sel.sum())
                res[f"{key}_{b}_recall_iou"] = float(ih[sel].mean()) if sel.any() else float("nan")
                res[f"{key}_{b}_hit50"] = float(ch[sel].mean()) if sel.any() else float("nan")
        out[tag] = res
    json.dump(out, open(f"{RUNS}/lora_v2_synth/eval_check1.json", "w"), indent=1)
    for k in out["before"]:
        print(f"{k:28s} {out['before'][k]:.4f} {out['after'][k]:.4f}" if isinstance(out['before'][k], float) else f"{k:28s} {out['before'][k]} {out['after'][k]}")


def ell_of_mask(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    return fit_ellipse(max(cs, key=cv2.contourArea))


def check2():
    rs = recs()
    rows = []
    for r in rs:
        main, sat, lab = load_gt(r)
        preds = {tag: np.load(f"{cache_dir(tag)}/{r['id']}.npz")["pred"] for tag in CKPT}
        H, W = main.shape
        for dr in lab["drops"]:
            k = dr["instance_id"]
            inst = main == k
            if inst.sum() < 5:
                continue
            ys, xs = np.where(inst)
            y0, y1, x0, x1 = max(ys.min() - 10, 0), min(ys.max() + 11, H), max(xs.min() - 10, 0), min(xs.max() + 11, W)
            eg = ell_of_mask(inst[y0:y1, x0:x1])
            row = dict(scene=r["id"], batch=r["split"], instance_id=k, alpha_true=dr["impact_angle_deg"], direction_deg=dr["direction_deg"],
                       truncated=dr["truncated"], area=int(inst.sum()),
                       alpha_gtmask=eg["alpha"] if eg else np.nan, theta_gtmask=eg["theta"] if eg else np.nan)
            for tag, pred in preds.items():
                n, lab_, st, _ = cv2.connectedComponentsWithStats(pred[y0:y1, x0:x1].astype(np.uint8), connectivity=8)
                ov = np.bincount(lab_[inst[y0:y1, x0:x1]], minlength=n)[1:] if n > 1 else []
                al = th = np.nan
                if len(ov) and ov.max() > 0:
                    kk = int(ov.argmax()) + 1
                    e = fit_ellipse(component_contour(lab_, st, kk))
                    if e:
                        al, th = e["alpha"], e["theta"]
                row[f"alpha_{tag}"] = al; row[f"theta_{tag}"] = th
            rows.append(row)
    with open(f"{RUNS}/lora_v2_synth/eval_angles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

    def st(e):
        e = e[np.isfinite(e)]
        return f"n={len(e):4d} mean {e.mean():5.2f} med {np.median(e):5.2f} p90 {np.percentile(e, 90):5.2f}" if len(e) else "n=0"
    at = np.array([x["alpha_true"] for x in rows]); tr = np.array([x["truncated"] for x in rows])
    sel = {"all": np.ones(len(rows), bool), "non-trunc": ~tr, "0-30": (at < 30) & ~tr, "30-60": (at >= 30) & (at < 60) & ~tr, "60-90": (at >= 60) & ~tr}
    print("n drops", len(rows), "missing pred before/after", sum(np.isnan(x["alpha_before"]) for x in rows), sum(np.isnan(x["alpha_after"]) for x in rows))
    summ = {}
    for name, s in sel.items():
        for src in ("gtmask", "before", "after"):
            e = np.abs(np.array([x[f"alpha_{src}"] for x in rows]) - at)[s]
            print(f"{name:10s} {src:7s} {st(e)}")
            e = e[np.isfinite(e)]
            if len(e):
                summ[f"{name}/{src}"] = dict(n=len(e), mean=float(e.mean()), median=float(np.median(e)), p90=float(np.percentile(e, 90)))
    json.dump(summ, open(f"{RUNS}/lora_v2_synth/eval_angles_summary.json", "w"), indent=1)
    # direction convention: axis error mod 180 of gt-mask ellipse theta vs direction_deg under candidate conventions
    dd = np.array([x["direction_deg"] for x in rows]); th = np.array([x["theta_gtmask"] for x in rows])
    el = (at < 50) & ~tr & np.isfinite(th)
    cands = {"theta=dir": dd, "theta=-dir": -dd, "theta=dir+90": dd + 90, "theta=-dir+90": -dd + 90}
    dirsum = {}
    for c, v in cands.items():
        e = np.array([angle_diff(a, b) for a, b in zip(th[el], v[el])])
        print(f"dir conv {c:14s} elongated(alpha<50) n={el.sum()} mean {e.mean():.1f} med {np.median(e):.1f}")
        dirsum[c] = dict(mean=float(e.mean()), median=float(np.median(e)))
    best = min(dirsum, key=lambda c: dirsum[c]["median"])
    v = cands[best]
    for src in ("gtmask", "before", "after"):
        t = np.array([x[f"theta_{src}"] for x in rows])
        m = el & np.isfinite(t)
        e = np.array([angle_diff(a, b) for a, b in zip(t[m], v[m])])
        print(f"axis err ({best}) {src:7s} elong n={m.sum()} mean {e.mean():.1f} med {np.median(e):.1f} p90 {np.percentile(e, 90):.1f}")
        dirsum[f"axis_err_{src}"] = dict(conv=best, n=int(m.sum()), mean=float(e.mean()), median=float(np.median(e)), p90=float(np.percentile(e, 90)))
    json.dump(dirsum, open(f"{RUNS}/lora_v2_synth/eval_direction.json", "w"), indent=1)


def check3():
    m, a = build("lora_v2_synth")
    a = args()
    rs = T.load_records(a, "val")
    print("staindoc val", len(rs), flush=True)
    res, meter = T.evaluate(m, DataLoader(T.ValSet(rs), batch_size=1, num_workers=4, pin_memory=True), a, timing=True)
    json.dump(res, open(f"{RUNS}/lora_v2_synth/staindoc_val_metrics.json", "w"), indent=1)
    T.write_csv(f"{RUNS}/lora_v2_synth/staindoc_val_per_image.csv", meter.per_image)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c in ("infer", "all"): infer()
    if c in ("check1", "all"): check1()
    if c in ("check2", "all"): check2()
    if c == "check3": check3()
    print("DONE", c, flush=True)
