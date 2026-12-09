#!/usr/bin/env python
"""Batch prediction of the 3-D spray source (X0, Y0, Z0, mm) from photos of A4 pages with the Stage 3 Phase 3
15-model ensemble (runs/stage3/phase3_E561/s{0,1,2}/N561/k{0..4}; hybrid output = IRLS XY + Set-Transformer Z;
ensemble = mean of the member predictions, exactly as in results/benchmark_stage3.md).

    python scripts/predict_photos.py --input real_photos/ --out results/real_preds.csv \
        [--tta] [--save-rectified DIR] [--corners corners.json] [--rotate 180] [--already-rectified] \
        [--edge-mode real|synthetic] [--edge-margin-mm 3]

Per image: rectify (scripts/photo_rectify.py; skipped with --already-rectified, which expects 2100 x 2970 portrait
pages in the synthetic frame) -> each ensemble member (loaded one at a time; ~1.5 GB GPU) -> CSV row
(file, X0, Y0, Z0 mm, member spread, n_detections, rectification warnings) and, when a sibling JSON
``<stem>.json`` with {"source_mm": [X0, Y0, Z0]} exists, GT + E_XY, |dZ|, E_3D.  QC overlay per image in
<out stem>_qc/ (detections + flight directions, predicted / GT source point or an arrow toward it when off-page).

Edge rule (--edge-mode):
  synthetic : detector margin from each checkpoint (190-200 px; exploits the synthetic labelling rule
              "truncated == centre <= 191.5 px from the edge") -> reproduces the Stage 3 numbers exactly.
  real      : (default) decode with no centre margin, then drop only detections whose stain footprint
              (ellipse W x L from the encoder, plus the tail along the flight direction) comes closer than
              --edge-margin-mm to the page border, i.e. stains that are touched / cut by the border.
Coordinates: x_px = 10 x_mm, y_px = 2970 - 10 y_mm (origin bottom-left corner of the page, y up, z up).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "models"))
import photo_rectify as PR  # noqa: E402

ENSEMBLE_GLOB = "runs/stage3/phase3_E561/s*/N561/k*/physics_origin_net.pt"
PER_DROP = ["p_raw_px", "p_raw_mm", "p_ref_mm", "p_ref_px", "conf", "valid_prob", "unit_dir", "log_var", "alpha_deg",
            "log_W", "log_L", "log1p_tail", "log1p_spine", "log1p_sat", "center_delta_mm", "valid_logit", "emb"]
# synthetic edge mode uses each detector's own checkpoint margin (190-200 px, chosen per CV fold)


def ensemble_paths():
    p = sorted(ROOT.glob(ENSEMBLE_GLOB))
    assert len(p) == 15, f"expected 15 Stage 3 Phase 3 N561 models, found {len(p)}"
    return p


# ----------------------------------------------------------------------------- edge rule
def footprint_keep(P, margin_mm, page_w_mm=210.0, page_h_mm=297.0):
    """Boolean keep mask (torch) for the 'real' edge rule on a perception dict P (mm frame, y up)."""
    import torch
    c = P["p_ref_mm"]
    if c.shape[0] == 0:
        return torch.zeros(0, dtype=torch.bool, device=c.device)
    u = P["unit_dir"] / P["unit_dir"].norm(dim=1, keepdim=True).clamp_min(1e-6)
    hl, hw = 0.5 * P["log_L"].exp(), 0.5 * P["log_W"].exp()
    tail = torch.expm1(P["log1p_tail"].clamp_min(0.0))
    hx = torch.sqrt((hl * u[:, 0]) ** 2 + (hw * u[:, 1]) ** 2)
    hy = torch.sqrt((hl * u[:, 1]) ** 2 + (hw * u[:, 0]) ** 2)
    tip = c + u * (hl + tail)[:, None]
    m = margin_mm
    ok = (c[:, 0] - hx >= m) & (c[:, 0] + hx <= page_w_mm - m) & (c[:, 1] - hy >= m) & (c[:, 1] + hy <= page_h_mm - m)
    ok &= (tip[:, 0] >= m) & (tip[:, 0] <= page_w_mm - m) & (tip[:, 1] >= m) & (tip[:, 1] <= page_h_mm - m)
    return ok


def subset_P(P, keep):
    K = int(P["conf"].shape[0])
    Q = dict(P)
    for k in PER_DROP:
        if k in P and hasattr(P[k], "shape") and P[k].shape[:1] == (K,):
            Q[k] = P[k][keep]
    return Q


# ----------------------------------------------------------------------------- inference
def load_member(ckpt, dev):
    """Load one ensemble member for inference (eval, channels_last encoder on CUDA)."""
    import torch
    from models.physics_origin_net import PhysicsOriginNet
    model = PhysicsOriginNet.from_checkpoint(ckpt).to(dev).eval()
    if dev.type == "cuda":
        model.encoder.to(memory_format=torch.channels_last)
    model.grad_crops = None
    return model


def run_member(ckpt, pages, variants, dev, edge_margin_mm, keep_aux=False, log=print):
    """One ensemble member over all pages.  -> {variant: list of dict(pred (3,), K)} (+ aux of the 1st variant)."""
    import torch
    model = load_member(ckpt, dev)
    out, aux = infer_member(model, pages, variants, dev, edge_margin_mm, keep_aux=keep_aux)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out, aux


def infer_member(model, pages, variants, dev, edge_margin_mm, keep_aux=False):
    """Run an already-loaded member over all pages (``pages.get(i)`` -> RGB uint8 page or None)."""
    import torch
    from models.physics_origin_net import paper_colour
    det = model.detector
    kmax = model.config["k_max"]
    syn_margin = float(det.config["margin_px"])
    out = {v: [] for v in variants}
    aux = []
    modes = sorted({m for m, _ in variants})
    with torch.no_grad():
        for i in range(len(pages)):
            pg = pages.get(i)
            if pg is None:
                for v in variants:
                    out[v].append(None)
                aux.append(None)
                continue
            x = torch.from_numpy(np.ascontiguousarray(pg)).permute(2, 0, 1)[None].to(dev).float() / 255.0
            with model._autocast(dev):
                o = det(x)
            pad = paper_colour(x[0])
            dets = {}
            for m in modes:
                c, p = det.decode(o, margin_px=syn_margin if m == "synthetic" else 0.0)[0]
                srt = torch.argsort(p, descending=True)[:kmax]
                dets[m] = (c[srt].float(), p[srt].float())
            percache = {}
            for vi, (m, tta) in enumerate(variants):
                if (m, tta) not in percache:
                    P = model.perceive_one(x[0], dets[m][0], dets[m][1], tta=tta, pad_rgb=pad)
                    dropped = None
                    if m == "real":
                        keep = footprint_keep(P, edge_margin_mm)
                        dropped = P["p_raw_px"][~keep].cpu().numpy()
                        P = subset_P(P, keep)
                    percache[(m, tta)] = (P, dropped)
                P, dropped = percache[(m, tta)]
                S = model.scene_features([P])
                ph, H = model.head(S, "hybrid")
                out[(m, tta)].append(dict(pred=ph[0].double().cpu().numpy(), K=int(P["conf"].shape[0]),
                                          fallback=bool(H["fallback"][0])))
                if keep_aux and vi == 0:
                    aux.append(dict(px=P["p_ref_px"].cpu().numpy(), u=P["unit_dir"].cpu().numpy(),
                                    conf=P["conf"].cpu().numpy(), dropped=dropped,
                                    irls_xy=H["irls_xyz"][0, :2].cpu().numpy()))
    return out, aux


class Pages:
    """Rectified pages kept in RAM (uint8) or, for large folders, on disk."""

    def __init__(self, disk_dir=None):
        self.mem, self.paths, self.disk = [], [], disk_dir

    def add(self, page, stem):
        if page is None:
            self.mem.append(None)
            self.paths.append(None)
        elif self.disk is not None:
            p = Path(self.disk) / f"{stem}.png"
            cv2.imwrite(str(p), cv2.cvtColor(page, cv2.COLOR_RGB2BGR))
            self.mem.append(None)
            self.paths.append(p)
        else:
            self.mem.append(page)
            self.paths.append(None)

    def __len__(self):
        return len(self.mem)

    def get(self, i):
        if self.mem[i] is not None:
            return self.mem[i]
        if self.paths[i] is None:
            return None
        return cv2.cvtColor(cv2.imread(str(self.paths[i])), cv2.COLOR_BGR2RGB)


def prepare_page_rectified(path, rotate):
    """--already-rectified: load a page image, apply --rotate, enforce 2100 x 2970 portrait."""
    img = PR.load_photo(path)
    warns = []
    if rotate:
        img = np.ascontiguousarray(np.rot90(img, k=-(rotate // 90)))
    h, w = img.shape[:2]
    if w > h:
        img = np.ascontiguousarray(np.rot90(img, k=-1))
        warns.append("orientation: landscape page image rotated 90 deg clockwise (left side = page top)")
        h, w = img.shape[:2]
    if (h, w) != (PR.PAGE_H, PR.PAGE_W):
        dev_ = (h / w) / PR.A4_ASPECT - 1
        if abs(dev_) > 0.02:
            warns.append(f"already-rectified image {w}x{h} is not A4-shaped ({100 * dev_:+.1f}%); stretched")
        warns.append(f"already-rectified image {w}x{h} resized to 2100x2970")
        interp = cv2.INTER_AREA if h > PR.PAGE_H else cv2.INTER_LINEAR
        img = cv2.resize(img, (PR.PAGE_W, PR.PAGE_H), interpolation=interp)
    return img, warns, dict(px_per_mm=10.0 * h / PR.PAGE_H)


def read_gt(path):
    j = Path(path).with_suffix(".json")
    if not j.exists():
        return None
    try:
        d = json.loads(j.read_text())
        s = d.get("source_mm")
        if s is not None and len(s) == 3:
            return np.asarray(s, float)
    except Exception:                                             # noqa: BLE001
        return None
    return None


# ----------------------------------------------------------------------------- QC overlay
def qc_overlay(page, aux, pred, gt, title, scale=0.35):
    im = cv2.resize(cv2.cvtColor(page, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    H, W = im.shape[:2]

    def to_px(xy_mm):
        return np.array([xy_mm[0] * 10 * scale, (2970 - xy_mm[1] * 10) * scale])
    if aux is not None:
        if aux.get("dropped") is not None:
            for p in aux["dropped"]:
                q = tuple(np.round(p * scale).astype(int))
                cv2.drawMarker(im, q, (128, 128, 128), cv2.MARKER_TILTED_CROSS, 12, 2)
        for p, u in zip(aux["px"], aux["u"]):
            q = np.round(p * scale).astype(int)
            cv2.circle(im, tuple(q), 6, (0, 170, 0), 2)
            e = q + np.round(np.array([u[0], -u[1]]) * 30).astype(int)
            cv2.arrowedLine(im, tuple(q), tuple(e), (0, 120, 0), 2, tipLength=0.35)

    def mark(xy, col, lab):
        p = to_px(xy)
        if 0 <= p[0] < W and 0 <= p[1] < H:
            cv2.drawMarker(im, tuple(np.round(p).astype(int)), col, cv2.MARKER_CROSS, 26, 3)
        else:                                                   # arrow from the page centre toward the point
            c = np.array([W / 2, H / 2])
            d = p - c
            t = min((W / 2 - 12) / max(abs(d[0]), 1e-6), (H / 2 - 12) / max(abs(d[1]), 1e-6))
            e = c + d * t
            s = c + d * t * 0.75
            cv2.arrowedLine(im, tuple(np.round(s).astype(int)), tuple(np.round(e).astype(int)), col, 3, tipLength=0.3)
        cv2.putText(im, lab, (8, H - 12 - (24 if col == (255, 0, 0) else 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    if gt is not None:
        mark(gt, (255, 0, 0), f"GT  ({gt[0]:.1f}, {gt[1]:.1f}, {gt[2]:.1f})")
    if pred is not None and np.all(np.isfinite(pred)):
        mark(pred, (0, 0, 230), f"pred ({pred[0]:.1f}, {pred[1]:.1f}, {pred[2]:.1f})")
    y = 20
    for line in [title[i:i + 70] for i in range(0, len(title), 70)]:
        cv2.putText(im, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
        y += 18
    return im


# ----------------------------------------------------------------------------- main
def parse_variants(s, edge_mode, tta):
    if not s:
        return [(edge_mode, bool(tta))]
    v = []
    for t in s.split(","):
        m, x = t.split(":")
        assert m in ("synthetic", "real"), m
        v.append((m, bool(int(x))))
    return v


def vname(v):
    return f"{v[0]}_{'tta' if v[1] else 'notta'}"


def summarise(df, log):
    g = df[df.E_3D.notna()]
    if len(g) == 0:
        return {}
    s = dict(n=int(len(g)), E_XY_mean=g.E_XY.mean(), E_XY_median=g.E_XY.median(), absdZ_mean=g.absdZ.mean(),
             absdZ_median=g.absdZ.median(), dZ_bias=g.dZ.mean(), E_3D_mean=g.E_3D.mean(), E_3D_median=g.E_3D.median())
    log(f"  GT available for {s['n']} images: E_3D mean {s['E_3D_mean']:.2f} / median {s['E_3D_median']:.2f} mm | "
        f"E_XY {s['E_XY_mean']:.2f} / {s['E_XY_median']:.2f} | |dZ| {s['absdZ_mean']:.2f} / {s['absdZ_median']:.2f} | "
        f"Z bias {s['dZ_bias']:+.2f}")
    return {k: float(v) for k, v in s.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder (or one image) of photos")
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--tta", action="store_true", help="4-rotation encoder TTA (4x encoder cost; ~no gain after ensembling)")
    ap.add_argument("--save-rectified", help="folder for the rectified pages (PNG) + rectification QC")
    ap.add_argument("--corners", help="JSON with manual corners / per-image rotate (see photo_rectify.py)")
    ap.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270),
                    help="rotate photos clockwise by this before 'photo top = page top'")
    ap.add_argument("--already-rectified", action="store_true", help="inputs are 2100x2970 pages in the page frame")
    ap.add_argument("--edge-mode", default="real", choices=("real", "synthetic"))
    ap.add_argument("--edge-margin-mm", type=float, default=3.0, help="real edge rule: footprint margin to the border")
    ap.add_argument("--no-flatten", action="store_true", help="photos: disable illumination flattening")
    ap.add_argument("--border-px", type=int, default=8, help="photos: paint this border band with paper colour")
    ap.add_argument("--qc-dir", help="QC overlays (default <out stem>_qc/)")
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--n-models", type=int, default=15, help="use only the first n members (debug / speed)")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--variants", default=None,
                    help="advanced: comma list mode:tta (e.g. synthetic:0,real:1); first = --out, others = <out>__<v>.csv")
    a = ap.parse_args()
    import torch
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.benchmark = False      # True changes bf16 conv algorithms -> ~0.1 mm per-model drift
    variants = parse_variants(a.variants, a.edge_mode, a.tta)
    out_csv = Path(a.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    qc_dir = None if a.no_qc else Path(a.qc_dir or out_csv.with_name(out_csv.stem + "_qc"))
    if qc_dir:
        qc_dir.mkdir(parents=True, exist_ok=True)
    files = PR.list_images(a.input)
    if not files:
        sys.exit(f"no images in {a.input}")
    cj = PR.load_corners_json(a.corners)
    log = lambda s: print(s, flush=True)                          # noqa: E731
    log(f"{len(files)} images; device {dev}; variants {[vname(v) for v in variants]}; "
        f"{'already rectified' if a.already_rectified else 'rectifying photos'}")
    if dev.type != "cuda":
        log("WARNING: running on CPU -- expect several minutes per image per model")
    # 1. pages
    disk = None
    if len(files) > 300:
        disk = Path(a.save_rectified) if a.save_rectified else out_csv.with_name(out_csv.stem + "_pages")
        disk.mkdir(parents=True, exist_ok=True)
    pages = Pages(disk)
    meta = []
    t0 = time.time()
    for f in files:
        e = cj.get(f.name, {})
        rot = e.get("rotate") if e.get("rotate") is not None else a.rotate
        m = dict(file=f.name, path=str(f), warnings=[], error=None, px_per_mm=np.nan, corners=None)
        try:
            if a.already_rectified:
                page, w, info = prepare_page_rectified(f, rot)
                m["px_per_mm"] = info["px_per_mm"]
            else:
                rgb = PR.load_photo(f)
                r = PR.rectify(rgb, corners=e.get("corners"), rotate=rot, flatten=not a.no_flatten,
                               border_px=a.border_px)
                page, w = r["page"], r["warnings"]
                m.update(px_per_mm=r["px_per_mm"], corners=r["corners"].tolist(), rect_info=r["info"])
                if a.save_rectified:
                    sd = Path(a.save_rectified)
                    (sd / "qc").mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(sd / f"{f.stem}.png"), cv2.cvtColor(page, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(sd / "qc" / f"{f.stem}_quad.jpg"),
                                PR.qc_image(rgb, r["corners"], w, title=f"{f.name}  {r['px_per_mm']:.1f} px/mm"),
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
                elif qc_dir:
                    cv2.imwrite(str(qc_dir / f"{f.stem}_quad.jpg"),
                                PR.qc_image(rgb, r["corners"], w, title=f"{f.name}  {r['px_per_mm']:.1f} px/mm"),
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
                del rgb
            m["warnings"] = list(w)
            pages.add(page, f.stem)
        except Exception as ex:                                   # noqa: BLE001
            m["error"] = f"{type(ex).__name__}: {ex}"
            pages.add(None, f.stem)
            log(f"  {f.name}: rectification FAILED: {m['error']}")
        for w_ in m["warnings"]:
            log(f"  {f.name}: WARNING {w_}")
        meta.append(m)
    log(f"pages ready in {time.time() - t0:.0f}s")
    # 2. ensemble members, one at a time
    members = ensemble_paths()[: a.n_models]
    res = {v: [] for v in variants}
    aux0 = None
    for j, ck in enumerate(members):
        t1 = time.time()
        o, aux = run_member(ck, pages, variants, dev, a.edge_margin_mm, keep_aux=(j == 0))
        if j == 0:
            aux0 = aux
        for v in variants:
            res[v].append(o[v])
        log(f"  member {j + 1}/{len(members)} {ck.relative_to(ROOT).parent} {time.time() - t1:.0f}s")
    # 3. rows
    summary = {}
    for vi, v in enumerate(variants):
        rows = []
        for i, m in enumerate(meta):
            gt = read_gt(m["path"])
            r = dict(file=m["file"])
            mem = [res[v][j][i] for j in range(len(members))]
            if m["error"] or any(x is None for x in mem):
                r.update(X0_mm=np.nan, Y0_mm=np.nan, Z0_mm=np.nan, n_detections=0)
            else:
                P = np.stack([x["pred"] for x in mem])
                p = P.mean(0)
                r.update(X0_mm=p[0], Y0_mm=p[1], Z0_mm=p[2], X0_sd=P[:, 0].std(), Y0_sd=P[:, 1].std(),
                         Z0_sd=P[:, 2].std(), n_detections=int(np.median([x["K"] for x in mem])))
                if any(x["fallback"] for x in mem):
                    m["warnings"] = m["warnings"] + ["no detections for some member(s): fallback source used"]
            r.update(px_per_mm=m["px_per_mm"], edge_mode=v[0], tta=v[1], n_models=len(members),
                     warnings=" | ".join(([m["error"]] if m["error"] else []) + m["warnings"]))
            if gt is not None:
                r.update(gt_X0=gt[0], gt_Y0=gt[1], gt_Z0=gt[2])
                if np.isfinite(r["X0_mm"]):
                    e = np.array([r["X0_mm"], r["Y0_mm"], r["Z0_mm"]]) - gt
                    r.update(E_XY=float(np.hypot(e[0], e[1])), dZ=float(e[2]), absdZ=float(abs(e[2])),
                             E_3D=float(np.linalg.norm(e)))
            rows.append(r)
            if vi == 0 and qc_dir and not m["error"]:
                pred = np.array([r["X0_mm"], r["Y0_mm"], r["Z0_mm"]])
                title = (f"{m['file']}  K={r['n_detections']}  {vname(v)}"
                         + (f"  E3D={r['E_3D']:.2f}mm" if "E_3D" in r else "") + ("  [WARN]" if m["warnings"] else ""))
                cv2.imwrite(str(qc_dir / f"{Path(m['file']).stem}_pred.jpg"),
                            qc_overlay(pages.get(i), aux0[i] if aux0 else None, pred, gt, title),
                            [cv2.IMWRITE_JPEG_QUALITY, 85])
        df = pd.DataFrame(rows)
        for c in ("gt_X0", "gt_Y0", "gt_Z0", "E_XY", "dZ", "absdZ", "E_3D"):
            if c not in df:
                df[c] = np.nan
        path = out_csv if vi == 0 else out_csv.with_name(f"{out_csv.stem}__{vname(v)}.csv")
        df.to_csv(path, index=False, float_format="%.4f")
        log(f"[{vname(v)}] wrote {path} ({len(df)} rows; {int(df.X0_mm.isna().sum())} failed; "
            f"{int((df.warnings != '').sum())} with warnings)")
        summary[vname(v)] = summarise(df, log)
    js = dict(variants=[vname(v) for v in variants], summary=summary, n_images=len(files),
              meta=[{k: m.get(k) for k in ("file", "px_per_mm", "corners", "warnings", "error")} for m in meta])
    out_csv.with_suffix(".json").write_text(json.dumps(js, indent=1, default=float))
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
