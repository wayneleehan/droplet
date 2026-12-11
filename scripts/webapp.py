#!/usr/bin/env python
"""Gradio web frontend for the photo -> spray-source pipeline (scripts/predict_photos.py + scripts/photo_rectify.py).

    .venv/bin/python scripts/webapp.py [--host 127.0.0.1] [--port 7860] [--sequential] [--reserve-gb 3]
    (normally started in the background with scripts/run_webapp.sh; log in logs/webapp.log)

The 15 Stage 3 Phase 3 models are loaded once at startup and kept on the GPU as long as at least
--reserve-gb of GPU memory stays free for activations; members that do not fit are loaded one at a time per request
(as in predict_photos.py).  The inference path is exactly predict_photos.py's (same rectification, same
infer_member(), same ensemble mean / std / median K, cudnn.benchmark off), so the numbers are identical to the CLI.
No public share link is ever created; the server binds to --host (default 127.0.0.1 = local only).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "models"))
import photo_rectify as PR  # noqa: E402
import predict_photos as PP  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}
CSV_COLS = ["file", "X0_mm", "Y0_mm", "Z0_mm", "X0_sd", "Y0_sd", "Z0_sd", "n_detections", "px_per_mm", "edge_mode",
            "tta", "n_models", "warnings", "gt_X0", "gt_Y0", "gt_Z0", "E_XY", "dZ", "absdZ", "E_3D"]


def log(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


# ----------------------------------------------------------------------------- ensemble
class Ensemble:
    """Stage 3 ensemble; members resident on the GPU when memory allows, the rest loaded per request."""

    def __init__(self, device=None, n_models=15, reserve_gb=3.0, sequential=False):
        import torch
        torch.backends.cudnn.benchmark = False   # as predict_photos.py (benchmark=True changes bf16 conv algorithms)
        self.torch = torch
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.paths = PP.ensemble_paths()[:n_models]
        self.models = [None] * len(self.paths)
        self.lock = threading.Lock()
        self.reserve = reserve_gb * 2 ** 30
        t0 = time.time()
        if not sequential:
            for j, ck in enumerate(self.paths):
                m = PP.load_member(ck, self.dev)
                if self.dev.type == "cuda":
                    free, total = torch.cuda.mem_get_info()
                    if free < self.reserve:
                        del m
                        torch.cuda.empty_cache()
                        log(f"GPU memory: only {free / 2**30:.1f} GB free after member {j + 1}; "
                            f"members {j + 1}..{len(self.paths)} will be loaded sequentially per request")
                        break
                self.models[j] = m
        self.mem_note()
        log(f"ensemble ready on {self.dev}: {self.n_resident}/{len(self.paths)} members resident "
            f"({time.time() - t0:.0f}s)")

    @property
    def n_resident(self):
        return sum(m is not None for m in self.models)

    def mem_note(self):
        if self.dev.type == "cuda":
            free, total = self.torch.cuda.mem_get_info()
            log(f"GPU memory: {(total - free) / 2**30:.1f} / {total / 2**30:.1f} GB used")

    def demote(self):
        """After an OOM: drop the upper half of the resident members (they become sequential)."""
        res = [j for j, m in enumerate(self.models) if m is not None]
        for j in res[len(res) // 2:]:
            self.models[j] = None
        self.torch.cuda.empty_cache()
        log(f"OOM -> {self.n_resident} members resident now")

    def run(self, pages, variant, edge_margin_mm, progress=None):
        """-> list over members of per-page results (as predict_photos.main), aux of member 0."""
        torch = self.torch
        with self.lock:
            for attempt in range(3):
                try:
                    res, aux0 = [], None
                    for j, ck in enumerate(self.paths):
                        if progress is not None:
                            progress((j, len(self.paths)), desc=f"模型 {j + 1}/{len(self.paths)}")
                        model = self.models[j]
                        tmp = model is None
                        if tmp:
                            model = PP.load_member(ck, self.dev)
                        try:
                            o, aux = PP.infer_member(model, pages, [variant], self.dev, edge_margin_mm,
                                                     keep_aux=(j == 0))
                        finally:
                            if tmp:
                                del model
                                if self.dev.type == "cuda":
                                    torch.cuda.empty_cache()
                        if j == 0:
                            aux0 = aux
                        res.append(o[variant])
                    return res, aux0
                except torch.cuda.OutOfMemoryError:
                    if attempt == 2 or self.n_resident == 0:
                        raise
                    self.demote()


ENS: Ensemble | None = None
REF_SD = None    # median member spread on the synthetic photo test (reference for the uncertainty hint)


def load_ref_sd():
    p = ROOT / "results/photo_pipeline/testB_photos.csv"
    try:
        d = pd.read_csv(p)
        return dict(xy=float(np.median(np.hypot(d.X0_sd, d.Y0_sd))), z=float(d.Z0_sd.median()))
    except Exception:                                             # noqa: BLE001
        return None


# ----------------------------------------------------------------------------- helpers
def parse_corners(text, names):
    """'' | [[x,y]x4] (all images) | corners.json-style dict keyed by file name -> {name: dict(corners, rotate)}."""
    text = (text or "").strip()
    if not text:
        return {}, []
    d = json.loads(text)
    notes = []
    if isinstance(d, list):
        q = np.asarray(d, float)
        if q.shape != (4, 2):
            raise ValueError("手動角點需為 4 個 [x, y]（順序 TL, TR, BR, BL）")
        if len(names) > 1:
            notes.append("手動角點（單一清單）套用到所有照片")
        return {n: dict(corners=d, rotate=None) for n in names}, notes
    if not isinstance(d, dict):
        raise ValueError("手動角點格式錯誤")
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = dict(corners=v.get("corners"), rotate=v.get("rotate"))
        else:
            out[k] = dict(corners=v, rotate=None)
    unknown = [k for k in out if k not in names]
    if unknown:
        notes.append("手動角點中找不到對應照片：" + ", ".join(unknown))
    return out, notes


def gt_from_json(path):
    try:
        s = json.loads(Path(path).read_text()).get("source_mm")
        if s is not None and len(s) == 3:
            return np.asarray(s, float)
    except Exception:                                             # noqa: BLE001
        return None
    return None


WARN_ZH = [("orientation", "方向"), ("low resolution", "解析度不足"), ("low confidence", "紙張偵測信心低"),
           ("strong perspective", "透視過強"), ("no detections", "未偵測到液滴"), ("already-rectified", "尺寸"),
           ("Error", "錯誤")]


def warn_label(w):
    for k, z in WARN_ZH:
        if k.lower() in w.lower():
            return z
    return "警告"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ----------------------------------------------------------------------------- presentation (display only)
# Overlay colours (BGR for OpenCV) and the same colours as hex for the legend in the page.
C_USED, C_USED_ARROW, C_DROP = (85, 157, 31), (50, 115, 20), (150, 150, 150)
C_PRED, C_GT, C_HALO = (26, 28, 29), (235, 111, 31), (255, 255, 255)
HEX = dict(used="#1f9d55", drop="#969696", pred="#1d1c1a", gt="#1f6feb")


def overlay_image(page, aux, pred, gt, title, scale=0.4):
    """Display version of predict_photos.qc_overlay (same marks, anti-aliased, with a title and legend strip).
    Purely cosmetic: it only draws the numbers computed in predict()."""
    aa = cv2.LINE_AA
    im = cv2.resize(cv2.cvtColor(page, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    H, W = im.shape[:2]

    def to_px(xy_mm):
        return np.array([xy_mm[0] * 10 * scale, (2970 - xy_mm[1] * 10) * scale])
    if aux is not None:
        if aux.get("dropped") is not None:
            for p in aux["dropped"]:
                q = tuple(np.round(p * scale).astype(int))
                cv2.drawMarker(im, q, C_DROP, cv2.MARKER_TILTED_CROSS, 11, 2, aa)
        for p, u in zip(aux["px"], aux["u"]):
            q = np.round(p * scale).astype(int)
            e = q + np.round(np.array([u[0], -u[1]]) * 30).astype(int)
            cv2.arrowedLine(im, tuple(q), tuple(e), C_USED_ARROW, 2, aa, tipLength=0.32)
            cv2.circle(im, tuple(q), 6, C_USED, 2, aa)

    def mark(xy, col):
        p = to_px(xy)
        if 0 <= p[0] < W and 0 <= p[1] < H:
            q = tuple(np.round(p).astype(int))
            cv2.drawMarker(im, q, C_HALO, cv2.MARKER_CROSS, 40, 9, aa)
            cv2.drawMarker(im, q, col, cv2.MARKER_CROSS, 36, 4, aa)
        else:                                                   # arrow from the page centre toward the point
            c = np.array([W / 2, H / 2])
            d = p - c
            t = min((W / 2 - 14) / max(abs(d[0]), 1e-6), (H / 2 - 14) / max(abs(d[1]), 1e-6))
            e = tuple(np.round(c + d * t).astype(int))
            s = tuple(np.round(c + d * t * 0.72).astype(int))
            cv2.arrowedLine(im, s, e, C_HALO, 10, aa, tipLength=0.3)
            cv2.arrowedLine(im, s, e, col, 5, aa, tipLength=0.3)
    if gt is not None:
        mark(gt, C_GT)
    if pred is not None and np.all(np.isfinite(pred)):
        mark(pred, C_PRED)
    # title strip (top) and value strip (bottom), English text (Hershey fonts have no CJK glyphs)
    font, fs = cv2.FONT_HERSHEY_SIMPLEX, 0.55
    lines = [title[i:i + 72] for i in range(0, len(title), 72)]
    th = 14 + 22 * len(lines)
    strip = im[:th].copy()
    strip[:] = (250, 250, 250)
    im[:th] = cv2.addWeighted(im[:th], 0.15, strip, 0.85, 0)
    for n, line in enumerate(lines):
        cv2.putText(im, line, (10, 24 + 22 * n), font, fs, (30, 28, 26), 1, aa)
    rows = []
    if pred is not None and np.all(np.isfinite(pred)):
        rows.append((C_PRED, f"pred  X0 {pred[0]:.1f}  Y0 {pred[1]:.1f}  Z0 {pred[2]:.1f} mm"))
    if gt is not None:
        rows.append((C_GT, f"GT    X0 {gt[0]:.1f}  Y0 {gt[1]:.1f}  Z0 {gt[2]:.1f} mm"))
    if rows:
        bh = 14 + 24 * len(rows)
        strip = im[H - bh:].copy()
        strip[:] = (250, 250, 250)
        im[H - bh:] = cv2.addWeighted(im[H - bh:], 0.15, strip, 0.85, 0)
        for n, (col, txt) in enumerate(rows):
            y = H - bh + 26 + 24 * n
            cv2.circle(im, (16, y - 5), 5, col, -1, aa)
            cv2.putText(im, txt, (30, y), font, fs, (30, 28, 26), 1, aa)
    return im


def jpeg_data_uri(bgr, q=86):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def fnum(v, nd=1):
    """Number for display, with a real minus sign."""
    return f"{v:.{nd}f}".replace("-", "−")


ICON_WARN = ("<svg class='dz-ico' viewBox='0 0 24 24' aria-hidden='true'><path d='M12 3.5 2.5 20h19L12 3.5Z' "
             "fill='none' stroke='currentColor' stroke-width='1.8' stroke-linejoin='round'/>"
             "<path d='M12 10v4.5' stroke='currentColor' stroke-width='1.8' stroke-linecap='round'/>"
             "<circle cx='12' cy='17.2' r='1.1' fill='currentColor'/></svg>")


def alert_html(ws, error=None):
    if not ws and not error:
        return ""
    orient = any("orientation" in w for w in ws)
    crit = orient or bool(error)
    h = [f"<div class='dz-alert{' dz-alert--critical' if crit else ''}' role='alert'>{ICON_WARN}<div>"]
    if error:
        h.append("<p class='dz-alert__title'>無法預測：照片校正失敗</p>"
                 f"<p class='dz-alert__text'><code>{esc(error)}</code></p>"
                 "<p class='dz-alert__text'>請確認整張紙都在畫面內、背景與紙張有對比，或在左側「手動角點」輸入紙張四角後重跑。</p>")
    if ws:
        h.append("<p class='dz-alert__title'>校正警告：請先檢查下方的校正頁面</p><ul>")
        for w in ws:
            h.append(f"<li><b>{warn_label(w)}</b><span>{esc(w)}</span></li>")
        h.append("</ul>")
        if orient:
            h.append("<p class='dz-alert__text'><b>紙張方向可能錯誤。</b>請確認照片上方 = 紙張上緣（y = 297 mm）；"
                     "必要時用「旋轉」選項或手動角點修正後重跑。</p>")
    h.append("</div></div>")
    return "".join(h)


def card_html(r, m, ref, img_uri=None):
    name = esc(r["file"])
    ws = m["warnings"]
    ok = np.isfinite(r.get("X0_mm", np.nan))
    state = "is-error" if not ok else ("has-warn" if (ws or m["error"]) else "")
    tag = ("<span class='dz-tag dz-tag--bad'>失敗</span>" if not ok else
           "<span class='dz-tag dz-tag--warn'>有警告</span>" if ws else "<span class='dz-tag'>完成</span>")
    h = [f"<article class='dz-card {state}'><header class='dz-card__head'><h3>{name}</h3>{tag}</header>",
         alert_html(ws, m["error"])]
    if not ok:
        h.append("</article>")
        return "".join(h)
    x, y, z = r["X0_mm"], r["Y0_mm"], r["Z0_mm"]
    off = not (0 <= x <= 210 and 0 <= y <= 297)
    h.append("<div class='dz-card__body'>")
    if img_uri:
        h.append(f"<figure class='dz-card__img'><img src='{img_uri}' alt='{name} 校正後的頁面與預測標記' "
                 "loading='lazy'></figure>")
    h.append("<div class='dz-card__data'><div class='dz-metrics'>")
    for lab, v, sd in (("X0", x, r["X0_sd"]), ("Y0", y, r["Y0_sd"]), ("Z0 高度", z, r["Z0_sd"])):
        h.append(f"<div class='dz-metric'><div class='dz-metric__label'><span>{lab}</span><span>mm</span></div>"
                 f"<div class='dz-metric__value'>{fnum(v)}</div>"
                 f"<div class='dz-metric__sd'>± {sd:.2f}</div></div>")
    h.append("</div>")
    sd_xy = float(np.hypot(r["X0_sd"], r["Y0_sd"]))
    hi = bool(ref) and (sd_xy > 3 * ref["xy"] or r["Z0_sd"] > 3 * ref["z"])
    h.append("<div class='dz-uncert'><div><p class='dz-uncert__main'>模型間分散 "
             f"<b>XY {sd_xy:.2f} mm</b>、<b>Z {r['Z0_sd']:.2f} mm</b></p>"
             "<p class='dz-muted'>15 個模型預測的標準差"
             + (f"；合成測試中位數 XY {ref['xy']:.2f}、Z {ref['z']:.2f} mm" if ref else "") + "</p></div>"
             + ("<span class='dz-tag dz-tag--warn'>明顯偏高，結果較不可靠</span>" if hi
                else "<span class='dz-tag'>一般範圍</span>" if ref else "") + "</div>")
    h.append("<dl class='dz-facts'>"
             f"<div><dt>使用液滴數</dt><dd>{r['n_detections']}</dd></div>"
             f"<div><dt>紙張解析度</dt><dd>{r['px_per_mm']:.1f} px/mm</dd></div>"
             f"<div><dt>預測源位置</dt><dd>{'紙張外（圖中箭頭）' if off else '紙張範圍內'}</dd></div></dl>")
    if "E_3D" in r and np.isfinite(r.get("E_3D", np.nan)):
        h.append("<div class='dz-gt'><p class='dz-muted'>對照真值 "
                 f"({fnum(r['gt_X0'])}, {fnum(r['gt_Y0'])}, {fnum(r['gt_Z0'])}) mm</p><dl class='dz-facts'>"
                 f"<div><dt>E_XY</dt><dd>{r['E_XY']:.2f} mm</dd></div>"
                 f"<div><dt>|dZ|</dt><dd>{r['absdZ']:.2f} mm</dd></div>"
                 f"<div><dt>E_3D</dt><dd class='dz-strong'>{r['E_3D']:.2f} mm</dd></div></dl></div>")
    h.append("</div></div></article>")
    return "".join(h)


def legend_html(has_gt):
    def sw(cls, col, txt):
        return f"<li><span class='dz-sw {cls}' style='--c:{col}'></span>{txt}</li>"
    items = [sw("dz-sw--ring", HEX["used"], "使用的液滴與飛行方向"), sw("dz-sw--x", HEX["drop"], "靠紙邊被捨棄"),
             sw("dz-sw--plus", "var(--body-text-color)", "預測源 XY（在紙外時為箭頭指向）")]
    if has_gt:
        items.append(sw("dz-sw--plus", HEX["gt"], "真值"))
    return "<ul class='dz-legend' aria-label='圖例'>" + "".join(items) + "</ul>"


EMPTY_HTML = """
<div class="dz-empty">
  <p class="dz-empty__title">結果會顯示在這裡</p>
  <ol>
    <li><b>上傳照片</b><span>白色 A4 紙，由正上方拍攝，可一次多張。</span></li>
    <li><b>確認方向</b><span>照片上方必須是紙張上緣；方向不對時用「旋轉」修正。</span></li>
    <li><b>開始預測</b><span>每張照片會得到 X0、Y0、Z0 與 15 個模型的分散程度。</span></li>
  </ol>
</div>
"""


# ----------------------------------------------------------------------------- request
def predict(files, tta, edge_mode, rotate, already_rectified, corners_text, progress=None):
    import gradio as gr
    files = [Path(f if isinstance(f, (str, Path)) else f.name) for f in (files or [])]
    imgs = sorted([f for f in files if f.suffix.lower() in IMG_EXT], key=lambda p: p.name)
    if not imgs:
        raise gr.Error("請上傳至少一張 jpg / png 照片")
    gts = {f.stem: f for f in files if f.suffix.lower() == ".json"}
    rotate = int(str(rotate).replace("°", "") or 0)
    variant = (edge_mode, bool(tta))
    try:
        cj, notes = parse_corners(corners_text, [f.name for f in imgs])
    except Exception as ex:                                       # noqa: BLE001
        raise gr.Error(f"手動角點 JSON 無法解析：{ex}")
    t0 = time.time()
    log(f"request: {len(imgs)} images, {len(gts)} json, variant {PP.vname(variant)}, rotate {rotate}, "
        f"already_rectified {already_rectified}, corners {len(cj)}")
    # 1. pages (same code path as predict_photos.main)
    pages, meta, quads = PP.Pages(None), [], {}
    for k, f in enumerate(imgs):
        if progress is not None:
            progress((k, len(imgs)), desc=f"校正 {f.name}")
        e = cj.get(f.name, {})
        rot = e.get("rotate") if e.get("rotate") is not None else rotate
        m = dict(file=f.name, path=str(f), warnings=[], error=None, px_per_mm=np.nan, corners=None)
        try:
            if already_rectified:
                page, w, info = PP.prepare_page_rectified(f, rot)
                m["px_per_mm"] = info["px_per_mm"]
            else:
                rgb = PR.load_photo(f)
                r = PR.rectify(rgb, corners=e.get("corners"), rotate=rot, flatten=True, border_px=8)
                page, w = r["page"], r["warnings"]
                m.update(px_per_mm=r["px_per_mm"], corners=r["corners"].tolist())
                quads[k] = cv2.cvtColor(PR.qc_image(rgb, r["corners"], w,
                                                    title=f"{f.name}  {r['px_per_mm']:.1f} px/mm"), cv2.COLOR_BGR2RGB)
                del rgb
            m["warnings"] = list(w)
            pages.add(page, f.stem)
        except Exception as ex:                                   # noqa: BLE001
            m["error"] = f"{type(ex).__name__}: {ex}"
            pages.add(None, f.stem)
            log(f"  {f.name}: rectification FAILED: {m['error']}")
        meta.append(m)
    # 2. ensemble
    if all(p is None for p in pages.mem):
        res, aux0 = [[None] * len(imgs) for _ in ENS.paths], None
    else:
        res, aux0 = ENS.run(pages, variant, 3.0, progress=progress)
    nm = len(ENS.paths)
    # 3. rows (identical arithmetic to predict_photos.main)
    rows, gallery, cards = [], [], []
    for i, m in enumerate(meta):
        gt = gt_from_json(gts[Path(m["file"]).stem]) if Path(m["file"]).stem in gts else None
        r = dict(file=m["file"])
        mem = [res[j][i] for j in range(nm)]
        if m["error"] or any(x is None for x in mem):
            r.update(X0_mm=np.nan, Y0_mm=np.nan, Z0_mm=np.nan, n_detections=0)
        else:
            P = np.stack([x["pred"] for x in mem])
            p = P.mean(0)
            r.update(X0_mm=p[0], Y0_mm=p[1], Z0_mm=p[2], X0_sd=P[:, 0].std(), Y0_sd=P[:, 1].std(),
                     Z0_sd=P[:, 2].std(), n_detections=int(np.median([x["K"] for x in mem])))
            if any(x["fallback"] for x in mem):
                m["warnings"] = m["warnings"] + ["no detections for some member(s): fallback source used"]
        r.update(px_per_mm=m["px_per_mm"], edge_mode=variant[0], tta=variant[1], n_models=nm,
                 warnings=" | ".join(([m["error"]] if m["error"] else []) + m["warnings"]))
        if gt is not None:
            r.update(gt_X0=gt[0], gt_Y0=gt[1], gt_Z0=gt[2])
            if np.isfinite(r["X0_mm"]):
                e = np.array([r["X0_mm"], r["Y0_mm"], r["Z0_mm"]]) - gt
                r.update(E_XY=float(np.hypot(e[0], e[1])), dZ=float(e[2]), absdZ=float(abs(e[2])),
                         E_3D=float(np.linalg.norm(e)))
        rows.append(r)
        uri = None
        if not m["error"]:
            pred = np.array([r["X0_mm"], r["Y0_mm"], r["Z0_mm"]])
            title = (f"{m['file']}   K={r['n_detections']}   {PP.vname(variant)}"
                     + (f"   E3D={r['E_3D']:.2f} mm" if "E_3D" in r else "") + ("   [WARN]" if m["warnings"] else ""))
            ov = overlay_image(pages.get(i), aux0[i] if aux0 else None, pred, gt, title, scale=0.4)
            uri = jpeg_data_uri(ov)
            cap = (f"{m['file']}：X0 {pred[0]:.1f}, Y0 {pred[1]:.1f}, Z0 {pred[2]:.1f} mm"
                   + ("（有警告）" if m["warnings"] else ""))
            gallery.append((cv2.cvtColor(ov, cv2.COLOR_BGR2RGB), cap))
        if i in quads:
            gallery.append((quads[i], f"{m['file']}：照片中偵測到的紙張（紅邊 = 紙張上緣）"))
        cards.append(card_html(r, m, REF_SD, uri))
    df = pd.DataFrame(rows)
    for c in CSV_COLS:
        if c not in df:
            df[c] = np.nan
    df = df[CSV_COLS]
    out_dir = Path(tempfile.mkdtemp(prefix="droplet_webapp_"))
    csv_path = out_dir / f"predictions_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    show = df.rename(columns={"file": "檔案", "n_detections": "n", "warnings": "警告"}).drop(
        columns=["edge_mode", "tta", "n_models", "dZ"]).round(2)
    if show[["gt_X0", "E_3D"]].isna().all().all():
        show = show.drop(columns=["gt_X0", "gt_Y0", "gt_Z0", "E_XY", "absdZ", "E_3D"])
    # summary block
    n_warn = sum(bool(m["warnings"]) or bool(m["error"]) for m in meta)
    n_fail = int(df.X0_mm.isna().sum())
    head = ["<section class='dz-summary'><div class='dz-summary__row'>",
            f"<p class='dz-summary__main'>完成 {len(imgs)} 張照片</p><ul class='dz-chips'>",
            f"<li>用時 {time.time() - t0:.0f} 秒</li>",
            f"<li>邊緣規則 {esc(variant[0])}{'・TTA' if variant[1] else ''}</li>",
            f"<li>{ENS.n_resident}/{nm} 個模型常駐 GPU</li>"]
    if n_warn:
        head.append(f"<li class='dz-chip--warn'>{n_warn} 張有警告</li>")
    if n_fail:
        head.append(f"<li class='dz-chip--bad'>{n_fail} 張失敗</li>")
    head.append("</ul></div>")
    g = df[df.E_3D.notna()]
    if len(g):
        head.append("<dl class='dz-facts dz-facts--gt'>"
                    f"<div><dt>有真值的照片</dt><dd>{len(g)} 張</dd></div>"
                    f"<div><dt>平均 E_3D</dt><dd class='dz-strong'>{g.E_3D.mean():.2f} mm</dd></div>"
                    f"<div><dt>E_3D 中位數</dt><dd>{g.E_3D.median():.2f} mm</dd></div>"
                    f"<div><dt>平均 E_XY</dt><dd>{g.E_XY.mean():.2f} mm</dd></div>"
                    f"<div><dt>平均 |dZ|</dt><dd>{g.absdZ.mean():.2f} mm</dd></div></dl>")
    head.append(legend_html(bool(len(g)) or any(gt_from_json(v) is not None for v in gts.values())))
    head.append("</section>")
    if notes:
        head.append("".join(f"<div class='dz-alert' role='alert'>{ICON_WARN}<div><p class='dz-alert__text'>"
                            f"{esc(n)}</p></div></div>" for n in notes))
    log(f"request done in {time.time() - t0:.1f}s")
    rec = json.loads(df.to_json(orient="records", double_precision=15))
    return "".join(head) + "".join(cards), gallery, show, str(csv_path), rec


# ----------------------------------------------------------------------------- UI
HEADER_HTML = """
<header class="dz-header">
  <p class="dz-eyebrow">Stage 3・15 個模型集成</p>
  <h1>噴濺源位置預測</h1>
  <p class="dz-lead">上傳白色 A4 紙由正上方拍攝的照片，系統會把紙張校正為 2100×2970 頁面，再預測噴濺源的三維位置
  (X0, Y0, Z0)。原點為紙張左下角，x 向右、y 向上、z 垂直紙面向上，單位 mm。</p>
  <ul class="dz-caveats">
    <li class="dz-caveat dz-caveat--critical"><b>紙張上緣必須朝向照片上方。</b>
      上下顛倒無法自動偵測，預測會完全錯誤；橫放會被視為「照片左側 = 紙張上緣」並發出警告。</li>
    <li class="dz-caveat"><b>真實照片的準確度尚未驗證。</b>
      模型只用合成資料訓練，目前僅在合成照片上測試（平均 3D 誤差約 2.6–2.8 mm）。</li>
  </ul>
</header>
"""

UPLOAD_HELP = """
<p class="dz-help">若有真值，可一併上傳同名的 <code>.json</code>（例如 <code>scene_001.jpg</code> 配
<code>scene_001.json</code>），內容為 <code>{"source_mm": [X0, Y0, Z0]}</code>，結果會附上誤差。</p>
"""

CSS = """
:root {
  --dz-warn-bg:#fdf5e1; --dz-warn-line:#e2b44a; --dz-warn-ink:#5b4103;
  --dz-bad-bg:#fcecea; --dz-bad-line:#e08a82; --dz-bad-ink:#7a1a12;
  --dz-tile:#f6f5f1; --dz-ease:cubic-bezier(.2,.8,.2,1);
}
.dark {
  --dz-warn-bg:#2a2210; --dz-warn-line:#9c7420; --dz-warn-ink:#f3d58f;
  --dz-bad-bg:#2e1714; --dz-bad-line:#a8463d; --dz-bad-ink:#f6b8b0;
  --dz-tile:#22221f; --color-accent:#2bbfab;
}
.gradio-container { width:100% !important; max-width:1320px !important; margin:0 auto !important; }
.dz-results, .dz-results > * { min-width:0; max-width:100%; }
.dz-table { max-width:100%; overflow-x:auto; }
.dz-html .html-container { padding:0 !important; }
.dz-header { padding:24px 0 8px; }
.dz-eyebrow { margin:0 0 8px; font-size:13px; font-weight:500; color:var(--body-text-color-subdued); }
.dz-header h1 { margin:0; font-size:clamp(26px, 1.4vw + 18px, 36px); line-height:1.15; font-weight:600;
  letter-spacing:-.02em; color:var(--body-text-color); }
.dz-lead { margin:12px 0 0; max-width:62em; font-size:16px; line-height:1.7; color:var(--body-text-color); }
.dz-caveats { list-style:none; margin:20px 0 0; padding:0; display:grid; gap:12px;
  grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); }
.dz-caveat { margin:0; padding:12px 16px; border-radius:10px; font-size:15px; line-height:1.6;
  border:1px solid var(--border-color-primary); background:var(--block-background-fill); color:var(--body-text-color); }
.dz-caveat b { font-weight:600; }
.dz-caveat--critical { background:var(--dz-warn-bg); border-color:var(--dz-warn-line); color:var(--dz-warn-ink); }
.dz-top { align-items:flex-start !important; }
.dz-theme-btn { margin-top:24px !important; min-height:40px; white-space:nowrap; }
.dz-help { margin:0; font-size:14px; line-height:1.6; color:var(--body-text-color-subdued); }
.dz-help code, .dz-alert code { font-family:var(--font-mono); font-size:13px; padding:1px 4px; border-radius:4px;
  background:var(--dz-tile); color:var(--body-text-color); white-space:nowrap; }
.dz-alert code { white-space:normal; overflow-wrap:anywhere; }
.dz-side-title { margin:0; font-size:13px; font-weight:500; color:var(--body-text-color-subdued); }
#dz-run { min-height:48px; font-size:16px; font-weight:600; }

/* motion: one ease, hover only for fine pointers, press feedback, nothing on scroll */
button { transition:background-color 150ms var(--dz-ease), border-color 150ms var(--dz-ease),
  transform 150ms var(--dz-ease), color 150ms var(--dz-ease); }
@media (hover:hover) and (pointer:fine) {
  button.primary:hover, button.secondary:hover { transform:translateY(-1px); }
}
button.primary:active, button.secondary:active { transform:translateY(1px) scale(.985); transition-duration:90ms; }
:focus-visible { outline:2px solid var(--color-accent) !important; outline-offset:2px; }
@media (prefers-reduced-motion: reduce) { * { transition:none !important; animation-duration:0s !important; } }

/* results */
.dz-empty { border:1px dashed var(--border-color-primary); border-radius:14px; padding:32px;
  background:var(--block-background-fill); }
.dz-empty__title { margin:0 0 16px; font-size:18px; font-weight:600; color:var(--body-text-color); }
.dz-empty ol { margin:0; padding:0; list-style:none; counter-reset:dz; display:grid; gap:16px; }
.dz-empty li { counter-increment:dz; display:grid; grid-template-columns:32px 1fr; column-gap:12px;
  font-size:16px; line-height:1.6; color:var(--body-text-color); }
.dz-empty li::before { content:counter(dz); grid-row:span 2; width:28px; height:28px; border-radius:50%;
  display:grid; place-items:center; font-size:14px; font-weight:600; background:var(--dz-tile);
  color:var(--body-text-color); font-variant-numeric:tabular-nums; }
.dz-empty li b { font-weight:600; }
.dz-empty li span { color:var(--body-text-color-subdued); }

.dz-summary { border:1px solid var(--border-color-primary); border-radius:14px; padding:16px 24px;
  background:var(--block-background-fill); margin:0 0 16px; }
.dz-summary__row { display:flex; flex-wrap:wrap; align-items:center; gap:8px 16px; }
.dz-summary__main { margin:0; font-size:18px; font-weight:600; color:var(--body-text-color); }
.dz-chips { list-style:none; margin:0; padding:0; display:flex; flex-wrap:wrap; gap:8px; }
.dz-chips li { font-size:13px; font-weight:500; padding:4px 10px; border-radius:999px; background:var(--dz-tile);
  color:var(--body-text-color); font-variant-numeric:tabular-nums; }
.dz-chips .dz-chip--warn { background:var(--dz-warn-bg); color:var(--dz-warn-ink); }
.dz-chips .dz-chip--bad { background:var(--dz-bad-bg); color:var(--dz-bad-ink); }
.dz-legend { list-style:none; margin:16px 0 0; padding:12px 0 0; border-top:1px solid var(--border-color-primary);
  display:flex; flex-wrap:wrap; gap:8px 20px; font-size:14px; color:var(--body-text-color-subdued); }
.dz-legend li { display:flex; align-items:center; gap:8px; }
.dz-sw { width:14px; height:14px; position:relative; flex:none; }
.dz-sw--ring { border:2px solid var(--c); border-radius:50%; }
.dz-sw--x::before, .dz-sw--x::after, .dz-sw--plus::before, .dz-sw--plus::after { content:""; position:absolute;
  left:50%; top:50%; width:14px; height:2.5px; background:var(--c); border-radius:2px; }
.dz-sw--x::before { transform:translate(-50%,-50%) rotate(45deg); } .dz-sw--x::after { transform:translate(-50%,-50%) rotate(-45deg); }
.dz-sw--plus::before { transform:translate(-50%,-50%); } .dz-sw--plus::after { transform:translate(-50%,-50%) rotate(90deg); }

.dz-card { border:1px solid var(--border-color-primary); border-radius:14px; padding:20px 24px;
  background:var(--block-background-fill); margin:0 0 16px; }
.dz-card.has-warn { border-color:var(--dz-warn-line); }
.dz-card.is-error { border-color:var(--dz-bad-line); }
.dz-card__head { display:flex; align-items:center; justify-content:space-between; gap:12px; margin:0 0 16px; }
.dz-card__head h3 { margin:0; font-size:16px; font-weight:600; font-family:var(--font-mono);
  color:var(--body-text-color); overflow-wrap:anywhere; }
.dz-tag { flex:none; font-size:13px; font-weight:500; padding:3px 10px; border-radius:999px;
  background:var(--dz-tile); color:var(--body-text-color-subdued); white-space:nowrap; }
.dz-tag--warn { background:var(--dz-warn-bg); color:var(--dz-warn-ink); }
.dz-tag--bad { background:var(--dz-bad-bg); color:var(--dz-bad-ink); }
.dz-card__body { display:grid; grid-template-columns:minmax(0, 5fr) minmax(0, 7fr); gap:24px; align-items:start; }
.dz-card__img { margin:0; }
.dz-card__img img { display:block; width:100%; height:auto; border-radius:8px; border:1px solid var(--border-color-primary); }
.dz-card__data { display:grid; gap:16px; min-width:0; }
.dz-metrics { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:12px; }
.dz-metric { padding:14px 16px; border-radius:10px; background:var(--dz-tile); min-width:0; }
.dz-metric__label { display:flex; justify-content:space-between; gap:8px; font-size:13px; font-weight:500;
  color:var(--body-text-color-subdued); }
.dz-metric__value { margin-top:6px; font-size:clamp(22px, 1.2vw + 14px, 32px); line-height:1.1; font-weight:600;
  letter-spacing:-.02em; font-variant-numeric:tabular-nums; color:var(--body-text-color); white-space:nowrap; }
.dz-metric__sd { margin-top:6px; font-size:14px; color:var(--body-text-color-subdued); font-variant-numeric:tabular-nums; }
.dz-uncert { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; }
.dz-uncert p { margin:0; }
.dz-uncert__main { font-size:16px; line-height:1.6; color:var(--body-text-color); }
.dz-uncert__main b { font-weight:600; font-variant-numeric:tabular-nums; }
.dz-muted { margin:0; font-size:14px; line-height:1.6; color:var(--body-text-color-subdued); }
.dz-facts { margin:0; display:grid; grid-template-columns:repeat(auto-fit, minmax(120px, 1fr)); gap:12px;
  padding-top:16px; border-top:1px solid var(--border-color-primary); }
.dz-facts dt { font-size:13px; font-weight:500; color:var(--body-text-color-subdued); }
.dz-facts dd { margin:4px 0 0; font-size:16px; color:var(--body-text-color); font-variant-numeric:tabular-nums; }
.dz-facts--gt { margin-top:16px; }
.dz-card .dz-facts { grid-template-columns:repeat(3, minmax(0, 1fr)); }
.dz-strong { font-weight:600; }
.dz-gt { display:grid; gap:8px; padding-top:16px; border-top:1px solid var(--border-color-primary); }
.dz-gt .dz-facts { border-top:0; padding-top:0; }

.dz-alert { display:grid; grid-template-columns:22px 1fr; gap:12px; padding:14px 16px; margin:0 0 16px;
  border-radius:10px; border:1px solid var(--dz-warn-line); background:var(--dz-warn-bg); color:var(--dz-warn-ink); }
.dz-alert--critical { border-color:var(--dz-bad-line); background:var(--dz-bad-bg); color:var(--dz-bad-ink); }
.dz-ico { width:22px; height:22px; margin-top:1px; }
.dz-alert__title { margin:0 0 6px; font-size:16px; font-weight:600; }
.dz-alert__text { margin:6px 0 0; font-size:15px; line-height:1.6; }
.dz-alert ul { margin:0; padding:0; list-style:none; display:grid; gap:4px; }
.dz-alert li { font-size:15px; line-height:1.6; }
.dz-alert li b { font-weight:600; margin-right:8px; }
.dz-alert li span { overflow-wrap:anywhere; }

@media (max-width: 900px) {
  .dz-card__body { grid-template-columns:1fr; }
  .dz-card__img img { max-width:520px; margin:0 auto; }
}
@media (max-width: 560px) {
  .dz-card, .dz-summary { padding:16px; }
  .dz-empty { padding:20px; }
  .dz-metrics { gap:8px; }
  .dz-metric { padding:10px 12px; }
  .dz-header { padding-top:12px; }
  .dz-theme-btn { margin-top:12px !important; }
}
"""

# theme toggle (remembered per browser; Gradio itself follows the system setting by default)
THEME_JS = """() => {
  const b = document.body, dark = !b.classList.contains('dark');
  b.classList.toggle('dark', dark);
  try { localStorage.setItem('dz-theme', dark ? 'dark' : 'light'); } catch (e) {}
}"""
LOAD_JS = """() => {
  let t = null;
  try { t = localStorage.getItem('dz-theme'); } catch (e) {}
  if (t === 'dark' || t === 'light') document.body.classList.toggle('dark', t === 'dark');
}"""


def make_theme():
    import gradio as gr
    ink, ink_d = "#1d1c1a", "#ecebe6"
    sub, sub_d = "#5f5c56", "#a6a39c"
    line, line_d = "#e2e0da", "#2f2e2b"
    acc, acc_d = "#0f766e", "#2bbfab"
    font = [gr.themes.GoogleFont("Geist"), gr.themes.GoogleFont("Noto Sans TC"), "PingFang TC",
            "Microsoft JhengHei", "system-ui", "sans-serif"]
    mono = [gr.themes.GoogleFont("Geist Mono"), "ui-monospace", "SFMono-Regular", "Menlo", "monospace"]
    return gr.themes.Base(primary_hue=gr.themes.colors.teal, secondary_hue=gr.themes.colors.stone,
                          neutral_hue=gr.themes.colors.stone, radius_size=gr.themes.sizes.radius_md,
                          font=font, font_mono=mono).set(
        body_background_fill="#f4f3ef", body_background_fill_dark="#111110",
        body_text_color=ink, body_text_color_dark=ink_d,
        body_text_color_subdued=sub, body_text_color_subdued_dark=sub_d,
        body_text_size="16px",
        background_fill_primary="#ffffff", background_fill_primary_dark="#1a1a18",
        background_fill_secondary="#f7f6f2", background_fill_secondary_dark="#1f1f1c",
        border_color_primary=line, border_color_primary_dark=line_d,
        border_color_accent=acc, border_color_accent_dark=acc_d,
        color_accent=acc,
        color_accent_soft="#e2f1ee", color_accent_soft_dark="#12302c",
        link_text_color=acc, link_text_color_dark=acc_d,
        link_text_color_hover="#0b5e58", link_text_color_hover_dark="#5fd6c6",
        link_text_color_visited=acc, link_text_color_visited_dark=acc_d,
        block_background_fill="#ffffff", block_background_fill_dark="#1a1a18",
        block_border_color=line, block_border_color_dark=line_d, block_border_width="1px",
        block_radius="14px", block_shadow="none", block_shadow_dark="none", block_padding="16px",
        block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
        block_label_border_width="0px", block_label_shadow="none",
        block_label_text_color=sub, block_label_text_color_dark=sub_d,
        block_label_text_size="13px", block_label_text_weight="500",
        block_title_text_color=ink, block_title_text_color_dark=ink_d,
        block_title_text_size="14px", block_title_text_weight="500",
        block_info_text_color=sub, block_info_text_color_dark=sub_d, block_info_text_size="13px",
        panel_background_fill="#ffffff", panel_background_fill_dark="#1a1a18",
        panel_border_color=line, panel_border_color_dark=line_d,
        input_background_fill="#ffffff", input_background_fill_dark="#141413",
        input_background_fill_focus="#ffffff", input_background_fill_focus_dark="#141413",
        input_border_color="#d6d3cc", input_border_color_dark="#3a3934",
        input_border_color_hover="#b9b5ad", input_border_color_hover_dark="#4a4843",
        input_border_color_focus=acc, input_border_color_focus_dark=acc_d,
        input_shadow="none", input_shadow_dark="none",
        input_shadow_focus="0 0 0 3px rgba(15,118,110,.16)", input_shadow_focus_dark="0 0 0 3px rgba(43,191,171,.22)",
        input_text_size="16px", input_radius="8px",
        checkbox_background_color_selected=acc, checkbox_background_color_selected_dark=acc_d,
        checkbox_border_color_selected=acc, checkbox_border_color_selected_dark=acc_d,
        checkbox_border_color_focus=acc, checkbox_border_color_focus_dark=acc_d,
        checkbox_label_background_fill="#ffffff", checkbox_label_background_fill_dark="#1a1a18",
        checkbox_label_background_fill_hover="#f4f3ef", checkbox_label_background_fill_hover_dark="#22221f",
        checkbox_label_background_fill_selected="#e2f1ee", checkbox_label_background_fill_selected_dark="#12302c",
        checkbox_label_border_color=line, checkbox_label_border_color_dark=line_d,
        checkbox_label_border_color_selected=acc, checkbox_label_border_color_selected_dark=acc_d,
        checkbox_label_border_width="1px", checkbox_label_shadow="none",
        checkbox_label_text_color=ink, checkbox_label_text_color_dark=ink_d,
        checkbox_label_text_color_selected=ink, checkbox_label_text_color_selected_dark=ink_d,
        checkbox_label_text_size="15px", checkbox_label_padding="8px 12px",
        button_border_width="1px", button_transform_hover="none", button_transform_active="none",
        button_large_text_size="16px", button_large_text_weight="600", button_large_radius="10px",
        button_large_padding="12px 24px", button_medium_radius="10px", button_small_radius="8px",
        button_primary_background_fill=acc, button_primary_background_fill_dark=acc_d,
        button_primary_background_fill_hover="#0c625b", button_primary_background_fill_hover_dark="#4fd0bf",
        button_primary_border_color=acc, button_primary_border_color_dark=acc_d,
        button_primary_border_color_hover="#0c625b", button_primary_border_color_hover_dark="#4fd0bf",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#05211d",
        button_primary_text_color_hover="#ffffff", button_primary_text_color_hover_dark="#05211d",
        button_primary_shadow="none", button_primary_shadow_hover="none", button_primary_shadow_active="none",
        button_secondary_background_fill="#ffffff", button_secondary_background_fill_dark="#1a1a18",
        button_secondary_background_fill_hover="#efede8", button_secondary_background_fill_hover_dark="#262622",
        button_secondary_border_color="#d6d3cc", button_secondary_border_color_dark="#3a3934",
        button_secondary_border_color_hover="#b9b5ad", button_secondary_border_color_hover_dark="#4a4843",
        button_secondary_text_color=ink, button_secondary_text_color_dark=ink_d,
        button_secondary_text_color_hover=ink, button_secondary_text_color_hover_dark=ink_d,
        button_secondary_shadow="none", button_secondary_shadow_hover="none", button_secondary_shadow_active="none",
        shadow_drop="none", shadow_drop_lg="0 8px 24px rgba(20,20,18,.08)", shadow_spread="3px",
        loader_color=acc, loader_color_dark=acc_d, slider_color=acc, slider_color_dark=acc_d,
        table_border_color=line, table_border_color_dark=line_d,
        table_even_background_fill="#ffffff", table_even_background_fill_dark="#1a1a18",
        table_odd_background_fill="#f7f6f2", table_odd_background_fill_dark="#1f1f1c",
        table_row_focus="#e2f1ee", table_row_focus_dark="#12302c",
        accordion_text_color=ink, accordion_text_color_dark=ink_d,
        layout_gap="16px", section_header_text_weight="600",
        error_background_fill="#fcecea", error_background_fill_dark="#2e1714",
        error_border_color="#e08a82", error_border_color_dark="#a8463d",
        error_text_color="#7a1a12", error_text_color_dark="#f6b8b0",
    )


def build_ui():
    import gradio as gr
    with gr.Blocks(title="噴濺源位置預測", delete_cache=(3600, 6 * 3600)) as demo:
        with gr.Row(elem_classes="dz-top", equal_height=False):
            gr.HTML(HEADER_HTML, padding=False, container=False, elem_classes="dz-html", scale=1)
            theme_btn = gr.Button("深色／淺色", variant="secondary", size="md", scale=0, min_width=120,
                                  elem_classes="dz-theme-btn")
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300):
                files = gr.File(label="照片（jpg / png，可多張）與可選的真值 json", file_count="multiple",
                                file_types=[".jpg", ".jpeg", ".png", ".json"], type="filepath", height=180)
                gr.HTML(UPLOAD_HELP, padding=False, container=False, elem_classes="dz-html")
                with gr.Group():
                    rot = gr.Radio(["0", "90", "180", "270"], value="0", label="旋轉（順時針，度）",
                                   info="先把照片順時針旋轉，再套用「照片上方 = 紙張上緣」；上下顛倒請選 180")
                    edge = gr.Radio(["real", "synthetic"], value="real", label="紙邊規則",
                                    info="real：只捨棄碰到紙邊的污漬（真實照片建議）；synthetic：與 Stage 3 合成評估完全一致")
                    tta = gr.Checkbox(label="TTA（4 方向，較慢，集成後幾乎無增益）", value=False)
                    already = gr.Checkbox(label="已校正頁面（2100×2970，跳過校正）", value=False)
                with gr.Accordion("手動角點（自動偵測失敗時）", open=False):
                    corners = gr.Textbox(label="角點 JSON", lines=4, placeholder=(
                        '[[812,403],[2950,380],[3020,3410],[760,3440]]\n或 {"scene_001.jpg": [[...],[...],[...],[...]], '
                        '"scene_002.jpg": {"rotate": 180}}'),
                        info="像素座標（套用 EXIF 後的照片），順序為紙張的 TL、TR、BR、BL（TL = 紙張左上角，y = 297 mm）")
                btn = gr.Button("開始預測", variant="primary", size="lg", elem_id="dz-run")
            with gr.Column(scale=8, min_width=340, elem_classes="dz-results"):
                summary = gr.HTML(EMPTY_HTML, padding=False, container=False, elem_classes="dz-html", min_height=120)
                with gr.Accordion("全部影像（可放大檢視，含照片中偵測到的紙張）", open=False):
                    gallery = gr.Gallery(show_label=False, columns=2, height=560, object_fit="contain")
                table = gr.Dataframe(label="結果表（mm；_sd = 15 個模型間標準差）", wrap=False, max_height=420, visible=False,
                                 elem_classes="dz-table")
                csv = gr.File(label="下載 CSV", visible=False)
                with gr.Accordion("原始結果（JSON）", open=False):
                    raw = gr.JSON(show_label=False)

        def _run(files, tta, edge, rot, already, corners, progress=gr.Progress()):
            return predict(files, tta, edge, rot, already, corners, progress=progress)
        def _reveal(df):
            # display only (kept out of the API so /predict returns plain values)
            cols = list(df.columns) if isinstance(df, pd.DataFrame) else list((df or {}).get("headers", []))
            widths = [{"檔案": "170px", "警告": "360px"}.get(c, "96px") for c in cols] or None
            return gr.Dataframe(visible=True, column_widths=widths), gr.File(visible=True)
        btn.click(_run, [files, tta, edge, rot, already, corners], [summary, gallery, table, csv, raw],
                  api_name="predict").success(_reveal, table, [table, csv], api_visibility="private",
                                              show_progress="hidden")
        theme_btn.click(None, js=THEME_JS)
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-models", type=int, default=15)
    ap.add_argument("--reserve-gb", type=float, default=3.0, help="keep this much GPU memory free for activations")
    ap.add_argument("--sequential", action="store_true", help="never keep members resident (lowest GPU memory)")
    ap.add_argument("--root-path", default=None, help="URL prefix when served behind a proxy (e.g. jupyter-server-proxy)")
    ap.add_argument("--auth-file", default=None, help="file with the login password (user = --auth-user)")
    ap.add_argument("--auth-user", default="droplet")
    ap.add_argument("--ssl-cert", default=None)
    ap.add_argument("--ssl-key", default=None)
    a = ap.parse_args()
    global ENS, REF_SD
    REF_SD = load_ref_sd()
    ENS = Ensemble(a.device, a.n_models, a.reserve_gb, a.sequential)
    demo = build_ui()
    demo.queue(default_concurrency_limit=1, max_size=20)
    auth = None
    if a.auth_file:
        auth = (a.auth_user, Path(a.auth_file).expanduser().read_text().strip())
    scheme = "https" if a.ssl_cert else "http"
    log(f"serving on {scheme}://{a.host}:{a.port}/ (no share link; auth {'on' if auth else 'off'})")
    demo.launch(server_name=a.host, server_port=a.port, share=False, theme=make_theme(), css=CSS, js=LOAD_JS,
                show_error=True, max_file_size="100mb", root_path=a.root_path, footer_links=[] if auth else ["api"],
                auth=auth, auth_message="噴濺源位置預測：請登入", ssl_certfile=a.ssl_cert, ssl_keyfile=a.ssl_key,
                ssl_verify=False)


if __name__ == "__main__":
    main()
