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


def card_html(r, m, ref):
    name = esc(r["file"])
    h = [f"<div class='card'><h3>{name}</h3>"]
    ws = ([m["error"]] if m["error"] else []) + m["warnings"]
    if ws:
        orient = any("orientation" in w for w in ws)
        h.append(f"<div class='warn{' orient' if orient else ''}'><b>⚠ 校正警告（請檢查）</b><ul>")
        for w in ws:
            h.append(f"<li><b>{warn_label(w)}</b>：{esc(w)}</li>")
        h.append("</ul>")
        if orient:
            h.append("<div>紙張方向可能錯誤：請確認照片上方 = 紙張上緣（y = 297 mm），"
                     "必要時用「旋轉」選項或手動角點修正後重跑。</div>")
        h.append("</div>")
    if not np.isfinite(r.get("X0_mm", np.nan)):
        h.append("<p class='bad'>無法預測（校正失敗）。</p></div>")
        return "".join(h)
    x, y, z = r["X0_mm"], r["Y0_mm"], r["Z0_mm"]
    off = not (0 <= x <= 210 and 0 <= y <= 297)
    h.append("<table class='kv'>"
             f"<tr><td>X0</td><td><b>{x:.1f} mm</b></td><td>± {r['X0_sd']:.2f}</td></tr>"
             f"<tr><td>Y0</td><td><b>{y:.1f} mm</b></td><td>± {r['Y0_sd']:.2f}</td></tr>"
             f"<tr><td>Z0（高度）</td><td><b>{z:.1f} mm</b></td><td>± {r['Z0_sd']:.2f}</td></tr></table>")
    sd_xy = float(np.hypot(r["X0_sd"], r["Y0_sd"]))
    hint = (f"模型間分散（15 個模型預測的標準差）：XY {sd_xy:.2f} mm、Z {r['Z0_sd']:.2f} mm")
    if ref:
        hi = sd_xy > 3 * ref["xy"] or r["Z0_sd"] > 3 * ref["z"]
        hint += (f"（合成測試中位數 XY {ref['xy']:.2f} / Z {ref['z']:.2f} mm"
                 + ("；<b class='bad'>明顯偏高，結果較不可靠</b>" if hi else "") + "）")
    h.append(f"<p>{hint}</p>")
    h.append(f"<p>使用液滴數 n = {r['n_detections']}　｜　照片中紙張解析度 {r['px_per_mm']:.1f} px/mm"
             + ("　｜　預測源在紙張外（圖中以紅色箭頭指向）" if off else "") + "</p>")
    if "E_3D" in r and np.isfinite(r.get("E_3D", np.nan)):
        h.append(f"<p class='gt'>真值 ({r['gt_X0']:.1f}, {r['gt_Y0']:.1f}, {r['gt_Z0']:.1f}) mm　→　"
                 f"E_XY = <b>{r['E_XY']:.2f}</b> mm，|dZ| = <b>{r['absdZ']:.2f}</b> mm，"
                 f"E_3D = <b>{r['E_3D']:.2f}</b> mm</p>")
    h.append("</div>")
    return "".join(h)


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
        cards.append(card_html(r, m, REF_SD))
        if not m["error"]:
            pred = np.array([r["X0_mm"], r["Y0_mm"], r["Z0_mm"]])
            title = (f"{m['file']}  K={r['n_detections']}  {PP.vname(variant)}"
                     + (f"  E3D={r['E_3D']:.2f}mm" if "E_3D" in r else "") + ("  [WARN]" if m["warnings"] else ""))
            ov = PP.qc_overlay(pages.get(i), aux0[i] if aux0 else None, pred, gt, title, scale=0.4)
            cap = (f"{m['file']}：X0 {pred[0]:.1f}, Y0 {pred[1]:.1f}, Z0 {pred[2]:.1f} mm"
                   + ("　⚠ 有警告" if m["warnings"] else ""))
            gallery.append((cv2.cvtColor(ov, cv2.COLOR_BGR2RGB), cap))
        if i in quads:
            gallery.append((quads[i], f"{m['file']}：照片中偵測到的紙張（紅邊 = 紙張上緣）"))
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
    head = (f"<p>完成 {len(imgs)} 張，用時 {time.time() - t0:.0f} 秒（{PP.vname(variant)}，"
            f"{ENS.n_resident}/{nm} 個模型常駐 GPU）。</p>")
    g = df[df.E_3D.notna()]
    if len(g):
        head += (f"<p class='gt'>有真值 {len(g)} 張：平均 E_3D {g.E_3D.mean():.2f} mm（中位數 {g.E_3D.median():.2f}），"
                 f"E_XY {g.E_XY.mean():.2f}，|dZ| {g.absdZ.mean():.2f} mm</p>")
    if notes:
        head += "".join(f"<p class='warn'>{esc(n)}</p>" for n in notes)
    log(f"request done in {time.time() - t0:.1f}s")
    rec = json.loads(df.to_json(orient="records", double_precision=15))
    return gallery, head + "".join(cards), show, str(csv_path), rec


# ----------------------------------------------------------------------------- UI
NOTE = """
### 噴濺源位置預測（Stage 3 十五模型集成）
上傳白色 A4 紙由正上方拍攝的照片（可一次多張），系統會自動把紙張校正為 2100×2970 頁面，再預測噴濺源三維位置
(X0, Y0, Z0)，單位 mm：原點為紙張**左下角**，x 向右、y 向上、z 垂直紙面向上。

- **紙張上緣必須朝向照片上方**（上下顛倒無法自動偵測，預測會完全錯誤；橫放會被視為「照片左側 = 紙張上緣」並發出警告）。
- **真實照片的準確度尚未驗證**：模型只用合成資料訓練，目前僅在合成照片上測試（平均 3D 誤差約 2.6–2.8 mm）。
- 可同時上傳同名 `.json`（例如 `scene_001.jpg` + `scene_001.json`，內容 `{"source_mm": [X0, Y0, Z0]}`）以顯示誤差。
"""

CSS = """
.card {border:1px solid #ccc; border-radius:8px; padding:10px 14px; margin:8px 0;}
.warn {background:#fff4e5; border-left:6px solid #f0a000; padding:6px 10px; margin:6px 0; color:#5a3c00;}
.warn.orient {background:#fde8e8; border-left-color:#d00000; color:#6b0000; font-size:1.05em;}
.bad {color:#c00000;}
.gt {color:#1a4fa0;}
table.kv td {padding:2px 12px 2px 0;}
"""


def build_ui():
    import gradio as gr
    with gr.Blocks(title="噴濺源預測", delete_cache=(3600, 6 * 3600)) as demo:
        gr.Markdown(NOTE)
        with gr.Row():
            with gr.Column(scale=1):
                files = gr.File(label="上傳照片（jpg / png，可多張）與可選的真值 json", file_count="multiple",
                                file_types=[".jpg", ".jpeg", ".png", ".json"], type="filepath")
                with gr.Row():
                    tta = gr.Checkbox(label="TTA（4 方向，較慢，集成後幾乎無增益）", value=False)
                    already = gr.Checkbox(label="已校正頁面（2100×2970，跳過校正）", value=False)
                edge = gr.Radio(["real", "synthetic"], value="real", label="紙邊規則",
                                info="real：只捨棄碰到紙邊的污漬（真實照片建議）；synthetic：與 Stage 3 合成評估完全一致")
                rot = gr.Radio(["0", "90", "180", "270"], value="0", label="旋轉（順時針，度）",
                               info="先把照片順時針旋轉再套用「照片上方 = 紙張上緣」；上下顛倒請選 180")
                with gr.Accordion("手動角點（自動偵測失敗時）", open=False):
                    corners = gr.Textbox(label="角點 JSON", lines=4, placeholder=(
                        '[[812,403],[2950,380],[3020,3410],[760,3440]]\n或 {"scene_001.jpg": [[...],[...],[...],[...]], '
                        '"scene_002.jpg": {"rotate": 180}}'),
                        info="像素座標（套用 EXIF 後的照片），順序為紙張的 TL、TR、BR、BL（TL = 紙張左上角，y = 297 mm）")
                btn = gr.Button("開始預測", variant="primary")
            with gr.Column(scale=2):
                summary = gr.HTML()
                gallery = gr.Gallery(label="校正後頁面：綠圈 = 使用的液滴與飛行方向，灰叉 = 靠紙邊被捨棄，"
                                           "紅十字 = 預測源 XY（在紙外時為紅色箭頭），藍 = 真值",
                                     columns=2, height=640, object_fit="contain")
        table = gr.Dataframe(label="所有照片結果（mm；_sd = 15 個模型間標準差）", wrap=True)
        csv = gr.File(label="下載 CSV")
        with gr.Accordion("原始結果（JSON）", open=False):
            raw = gr.JSON()

        def _run(files, tta, edge, rot, already, corners, progress=gr.Progress()):
            return predict(files, tta, edge, rot, already, corners, progress=progress)
        btn.click(_run, [files, tta, edge, rot, already, corners], [gallery, summary, table, csv, raw],
                  api_name="predict")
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
    demo.launch(server_name=a.host, server_port=a.port, share=False, css=CSS, show_error=True,
                max_file_size="100mb", root_path=a.root_path, footer_links=[] if auth else ["api"],
                auth=auth, ssl_certfile=a.ssl_cert, ssl_keyfile=a.ssl_key, ssl_verify=False)


if __name__ == "__main__":
    main()
