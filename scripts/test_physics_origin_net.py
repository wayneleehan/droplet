#!/usr/bin/env python
"""Tests for scripts/models/physics_origin_net.py (run as a script; exits 1 on failure).

(a) coordinate round trips (px <-> mm, centre_delta sign convention, roi_crops centre)
(b) torch features / IRLS / Z_med == the numpy CSV pipeline (phase2_frozen + eval_step3a_3d)
(c) synthetic page: stub detector (GT + jitter) + stub encoder (red-disc centroid -> centre delta,
    exact directions) + zeroed ST -> refined centres == GT, hybrid XY == true source, Z == Z_med
(d) gradients from pred_xyz reach encoder params / gamma / eta / delta / ST (full + crop subset
    + gradient checkpointing), finite
(e) K = 0 / 1 / 2 handling, determinism, save/load round trip
(f) optional (CUDA + fold-0 checkpoints): real detector + encoder on a val scene
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from models.center_detector import DropCenterDetector  # noqa: E402
from models.micro_encoder import MicroPhysicsEncoder, roi_crops  # noqa: E402
from models.physics_origin_net import (FEATS_ALL, PhysicsOriginNet, mm_to_px, paper_colour,  # noqa: E402
                                       px_to_mm)

torch.set_num_threads(8)
FAILS = []
PAPER = torch.tensor([244, 245, 239], dtype=torch.float32) / 255.0


def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}", flush=True)
    if not ok:
        FAILS.append(name)


def tiny_model(tau=0.0, k_max=8, **kw):
    torch.manual_seed(0)
    det = DropCenterDetector(backbone="convnext_atto", pretrained=False, tau=tau, k_max=150)
    enc = MicroPhysicsEncoder(timm_model="convnext_atto", drop_path=0.0)
    return PhysicsOriginNet(det, enc, k_max=k_max, amp=False, enc_chunk=4, **kw)


def blank_page(H=2970, W=2100):
    return PAPER.view(3, 1, 1).expand(3, H, W).clone()


def draw_discs(img, centres_px, r=15.0):
    H, W = img.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    for cx, cy in centres_px.tolist():
        x0, x1 = int(max(cx - r - 2, 0)), int(min(cx + r + 2, W))
        y0, y1 = int(max(cy - r - 2, 0)), int(min(cy + r + 2, H))
        m = (xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2 <= r * r
        for ch, v in enumerate((0.75, 0.1, 0.1)):
            img[ch, y0:y1, x0:x1][m] = v
    return img


# ----------------------------------------------------------------------------- (a)
def test_coords():
    p = torch.tensor([[0.0, 0.0], [105.3, 200.7], [-20.0, 310.0]], dtype=torch.float64)
    q = px_to_mm(mm_to_px(p))
    check("mm->px->mm round trip", torch.allclose(p, q, atol=1e-12))
    check("mm->px mapping", torch.allclose(mm_to_px(p)[1], torch.tensor([1053.0, 2970 - 2007.0], dtype=torch.float64)))
    # roi_crops: a disc drawn at a continuous px centre appears at crop index (C-1)/2 (+ the crop offset)
    for cen0, jit in (([700.5, 1500.5], [6.0, -4.0]), ([700.25, 1500.75], [3.3, 7.6])):
        img = draw_discs(blank_page(), torch.tensor([cen0]))
        jit = torch.tensor([jit])                                    # crop centre = disc + jit (image px)
        c = roi_crops(img, torch.tensor([cen0]) + jit, 448, PAPER)[0]
        w = (c[0] - c[1]).clamp_min(0)
        idx = torch.arange(448, dtype=torch.float32)
        cen = torch.stack([(w.sum(0) * idx).sum(), (w.sum(1) * idx).sum()]) / w.sum() - 447 / 2
        check(f"roi_crops centre convention {cen0}", torch.allclose(cen, -jit[0], atol=0.25),
              f"disc offset {cen.tolist()} vs {(-jit[0]).tolist()} (tol 0.25 px: disc rasterisation)")
    # off-page fill = flat paper colour
    c2 = roi_crops(img, torch.tensor([[5.0, 5.0]]), 448, PAPER)[0]
    check("off-page fill = paper colour", torch.allclose(c2[:, 0, 0], PAPER, atol=1e-6))
    est = paper_colour(img)
    check("paper colour estimate", torch.allclose(est, PAPER, atol=2e-3), str((est * 255).tolist()))


# ----------------------------------------------------------------------------- (b)
def random_perception(rng, n):
    u = rng.normal(size=(n, 2))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    t = lambda v: torch.tensor(v, dtype=torch.float32)  # noqa: E731
    return dict(p_ref_mm=t(np.stack([rng.uniform(0, 210, n), rng.uniform(0, 297, n)], 1)), unit_dir=t(u),
                log_var=t(rng.normal(-3, 2, n)), alpha_deg=t(rng.uniform(5, 89, n)), conf=t(rng.uniform(0.3, 1, n)),
                valid_prob=t(rng.uniform(0, 1, n)), log_W=t(rng.normal(1, 0.5, n)), log_L=t(rng.normal(1.3, 0.5, n)),
                log1p_tail=t(rng.normal(0.5, 0.6, n)), log1p_spine=t(rng.normal(0.8, 0.6, n)),
                log1p_sat=t(rng.normal(0.2, 0.5, n)))


def to_np_drops(P):
    g = {k: v.double().numpy() for k, v in P.items()}
    return dict(x=g["p_ref_mm"][:, 0], y=g["p_ref_mm"][:, 1],
                th=np.degrees(np.arctan2(g["unit_dir"][:, 1], g["unit_dir"][:, 0])), lv=g["log_var"],
                a=g["alpha_deg"], W=np.exp(g["log_W"]), L=np.exp(g["log_L"]), tail=np.expm1(g["log1p_tail"]),
                spine=np.expm1(g["log1p_spine"]), sat=np.expm1(g["log1p_sat"]), conf=g["conf"], valid=g["valid_prob"])


def test_features_vs_numpy():
    import phase2_frozen as p2
    rng = np.random.default_rng(3)
    m = tiny_model()
    m.eval()
    Ps = [random_perception(rng, n) for n in (7, 1, 23, 2)]
    with torch.no_grad():
        S = m.scene_features(Ps)
    ds = [to_np_drops(P) for P in Ps]
    icfg = dict(T=3, delta=5.0, residual="angular", r0=20.0)
    ios = p2.run_irls_w(ds, [p2.w0_conf_np(d) for d in ds], icfg)
    err_f, err_b = 0.0, 0.0
    for b, (d, io) in enumerate(zip(ds, ios)):
        F, base = p2.scene_features_np(d, io, "p2")
        n = len(d["x"])
        err_f = max(err_f, float(np.abs(S["feats"][b, :n].numpy() - F).max()))
        err_b = max(err_b, float(np.abs(S["base"][b].numpy() - base).max()))
    check("torch features == numpy (20 feats)", err_f < 1e-5, f"max |diff| {err_f:.2e}")
    check("torch IRLS XY + Z_med == numpy", err_b < 1e-5, f"max |diff| {err_b:.2e} mm")
    check("feature count", S["feats"].shape[-1] == len(FEATS_ALL) == 20)
    # Step 3A 17-feature model + w0 "full" path (conf = valid = 1 -> identical weights)
    import eval_step3a_3d as e3
    for P in Ps:
        P["conf"] = torch.ones_like(P["conf"])
        P["valid_prob"] = torch.ones_like(P["valid_prob"])
    m17 = tiny_model(feat_names=FEATS_ALL[:17])
    with torch.no_grad():
        S17 = m17.scene_features(Ps)
    ds = [to_np_drops(P) for P in Ps]
    ios = e3.run_irls(ds, "full", icfg)
    e = max(float(np.abs(S17["feats"][b, :len(d["x"])].numpy() - e3.scene_features(d, io)[0]).max())
            for b, (d, io) in enumerate(zip(ds, ios)))
    check("torch 17 feats == eval_step3a_3d.scene_features", e < 1e-5, f"max |diff| {e:.2e}")


# ----------------------------------------------------------------------------- (c)
class StubEncoder(nn.Module):
    """Centre delta from the red-disc centroid of each crop; exact directions served in call order."""

    def __init__(self, unit_dirs, alpha):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(()))
        self.config = {"emb_dim": 4}
        self.u, self.alpha, self.i = unit_dirs, alpha, 0

    def forward(self, x):
        K = x.shape[0]
        C = x.shape[-1]
        idx = torch.arange(C, dtype=torch.float32)
        yy, xx = torch.meshgrid(idx - (C - 1) / 2, idx - (C - 1) / 2, indexing="ij")
        w = (x[:, 0] - x[:, 1]).clamp_min(0) * ((xx ** 2 + yy ** 2) < 40 ** 2)   # central disc only
        cx = (w.sum(1) * idx).sum(1) / w.sum((1, 2)) - (C - 1) / 2
        cy = (w.sum(2) * idx).sum(1) / w.sum((1, 2)) - (C - 1) / 2
        sl = slice(self.i, self.i + K)
        self.i += K
        z = torch.zeros(K) + 0 * self.dummy
        return {"unit_dir": self.u[sl], "log_var": z - 2.0, "alpha_deg": self.alpha[sl], "log_W": z + 1.0,
                "log_L": z + 1.2, "log1p_tail": z, "log1p_spine": z, "log1p_sat": z,
                "center_delta_mm": torch.stack([cx / 10.0, -cy / 10.0], 1), "valid_logit": z + 5.0,
                "emb": torch.zeros(K, 4)}


def test_synthetic_page():
    rng = np.random.default_rng(7)
    n = 12
    src = np.array([60.0, 120.0])
    gx, gy = np.meshgrid(np.linspace(25, 185, 3), np.linspace(25, 270, 4))
    gt_mm = np.stack([gx.ravel(), gy.ravel()], 1) + rng.uniform(-5, 5, (n, 2))   # >= 40 mm apart
    th = np.arctan2(gt_mm[:, 1] - src[1], gt_mm[:, 0] - src[0])
    gt_px = mm_to_px(torch.tensor(gt_mm, dtype=torch.float32))
    img = draw_discs(blank_page(), gt_px)
    jit = torch.tensor(rng.uniform(-10, 10, (n, 2)), dtype=torch.float32)
    conf = torch.linspace(0.95, 0.5, n)
    alpha = torch.tensor(rng.uniform(20, 70, n), dtype=torch.float32)
    m = tiny_model()
    m.encoder = StubEncoder(torch.tensor(np.stack([np.cos(th), np.sin(th)], 1), dtype=torch.float32), alpha)
    m.detect = lambda x: [(gt_px + jit, conf)]
    for st in m.sts:
        nn.init.zeros_(st.head[-1].weight)
        nn.init.zeros_(st.head[-1].bias)
    m.eval()
    with torch.no_grad():
        out = m((img * 255).round().to(torch.uint8), return_aux=True)
    aux = out["aux"][0]
    e_ref = float((aux["refined_px"] - gt_px).abs().max())
    check("synthetic: refined centres == GT", e_ref < 0.1, f"max |px err| {e_ref:.3f} (raw jitter up to 10 px)")
    xy = out["pred_xyz"][0, :2].double().numpy()
    check("synthetic: hybrid XY == true source", np.abs(xy - src).max() < 0.05, f"{xy} vs {src}")
    r = np.hypot(*(aux["refined_mm"].double().numpy() - xy).T)
    zmed = np.median(r * np.tan(np.radians(alpha.double().numpy())))
    check("synthetic: Z == median r tan(alpha)", abs(float(out["pred_xyz"][0, 2]) - zmed) < 0.01,
          f"{float(out['pred_xyz'][0, 2]):.3f} vs {zmed:.3f}")
    check("synthetic: aux contents", all(k in aux for k in ("detected_px", "refined_px", "conf", "valid_prob",
                                                            "per_drop", "irls_weights", "irls_residuals",
                                                            "pma_attn", "st_per_seed"))
          and aux["pma_attn"].shape == (n,) and abs(float(aux["pma_attn"].sum()) - 1) < 1e-4)
    check("synthetic: paper colour", torch.allclose(aux["paper_rgb"], PAPER, atol=3e-3))


# ----------------------------------------------------------------------------- (d)
def grad_report(m, img, label):
    m.zero_grad(set_to_none=True)
    out = m(img)
    out.sum().backward()
    g = {"encoder.bb": next(p.grad for n, p in m.encoder.named_parameters() if n.startswith("bb.stages.3")),
         "encoder.head": m.encoder.head[1].weight.grad, "encoder.ctr": m.encoder.ctr[2].weight.grad,
         "encoder.valid": m.encoder.valid[-1].weight.grad, "gamma": m.log_gamma.grad, "eta": m.log_eta.grad,
         "delta": m.irls.log_delta.grad, "st": m.sts[0].embed[0].weight.grad}
    ok = {k: (v is not None and bool(torch.isfinite(v).all()) and float(v.abs().sum()) > 0) for k, v in g.items()}
    det_grad = any(p.grad is not None for p in m.detector.parameters())
    check(f"grad flow ({label})", all(ok.values()) and not det_grad and bool(torch.isfinite(out).all()),
          f"{ok} detector_grad={det_grad}")


def test_gradients():
    m = tiny_model(tau=0.0, k_max=8)
    m.train()
    img = draw_discs(blank_page(), torch.tensor([[500.0, 700.0], [1200.0, 1900.0], [1600.0, 400.0]]))
    grad_report(m, img, "all crops")
    m.grad_crops = 3
    grad_report(m, img, "random 3/8 crops with grad")
    m.grad_crops = None
    m.set_grad_checkpointing(True)
    grad_report(m, img, "gradient checkpointing")
    m.set_grad_checkpointing(False)


# ----------------------------------------------------------------------------- (e)
def test_small_k_determinism_io():
    img = draw_discs(blank_page(), torch.tensor([[500.0, 700.0]]))
    m = tiny_model(tau=2.0)                      # tau > 1 -> no detections
    m.eval()
    with torch.no_grad():
        o = m(img, return_aux=True)
    check("K=0 -> fallback", torch.allclose(o["pred_xyz"][0], m.fallback_xyz) and o["aux"][0]["fallback"],
          str(o["pred_xyz"].tolist()))
    for k in (1, 2):
        m = tiny_model(tau=0.0, k_max=k)
        m.eval()
        with torch.no_grad():
            o = m(img, return_aux=True)
        check(f"K={k} finite", bool(torch.isfinite(o["pred_xyz"]).all()) and o["aux"][0]["n_det"] == k,
              str(o["pred_xyz"].tolist()))
    m = tiny_model(tau=0.0, k_max=6)
    m.eval()
    with torch.no_grad():
        a, b = m(img), m(img)
        batch = m(torch.stack([img, img.flip(-1)]))
    check("determinism (two forwards)", torch.equal(a, b))
    check("batch of 2 == single", torch.allclose(batch[0], a[0], atol=1e-4), f"{batch[0].tolist()} vs {a[0].tolist()}")
    with tempfile.TemporaryDirectory() as td:
        m.save_checkpoint(Path(td) / "m.pt")
        m2 = PhysicsOriginNet.from_checkpoint(Path(td) / "m.pt").eval()
        with torch.no_grad():
            c = m2(img)
    check("save/load round trip", torch.equal(a, c))
    with torch.no_grad():
        h = m(img, xy_mode="hybrid", return_aux=True)
        s = m(img, xy_mode="st")
    check("xy modes share Z", torch.allclose(h["pred_xyz"][:, 2], s[:, 2]) and
          torch.allclose(h["pred_xyz"][0, :2].double(), h["aux"][0]["irls_xy"]))


# ----------------------------------------------------------------------------- (f)
def test_real_checkpoints():
    det_ck = ROOT / "runs/step3b/detector/fold0/final.pt"
    enc_ck = ROOT / "runs/step3b/micro_refine/fold0/final.pt"
    if not (torch.cuda.is_available() and det_ck.exists() and enc_ck.exists()):
        print("[SKIP] real checkpoints (no CUDA or fold-0 checkpoints)")
        return
    import cv2
    import pandas as pd
    torch.cuda.set_per_process_memory_fraction(3.0 / 16.0)
    m = PhysicsOriginNet.from_components(det_ck, enc_ck).cuda().eval()
    si = 0
    img = cv2.cvtColor(cv2.imread(str(ROOT / f"data/drive_raw/expanded_public_trial_2500_20261111-105236/scenes/"
                                             f"scene_{si + 1:05d}.png")), cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        o = m(torch.from_numpy(img).permute(2, 0, 1).cuda(), return_aux=True)
    aux = o["aux"][0]
    ci = pd.read_csv(ROOT / "data/drive_raw/expanded_public_trial_2500_20261111-105236/candidate_index.csv")
    g = ci[ci.scene_index == si][["center_mm_x", "center_mm_y"]].to_numpy()
    from phase2_frozen import hungarian
    raw = px_to_mm(aux["detected_px"].double().cpu()).numpy()
    ref = aux["refined_mm"].double().cpu().numpy()
    mt, d = hungarian(ref, g, 4.0)
    e_raw = np.hypot(*(raw[mt[:, 0]] - g[mt[:, 1]]).T)
    check("real fold-0 scene 0: detections match GT", len(mt) >= 0.8 * len(g),
          f"K={aux['n_det']} GT={len(g)} matched={len(mt)}")
    check("real: refinement reduces centre error", d.mean() < e_raw.mean(),
          f"raw {e_raw.mean():.3f} mm -> refined {d.mean():.3f} mm; pred {o['pred_xyz'][0].tolist()}")
    del m
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for t in (test_coords, test_features_vs_numpy, test_synthetic_page, test_gradients, test_small_k_determinism_io,
              test_real_checkpoints):
        t()
    print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
