"""Step 3B Task 3: PhysicsOriginNet -- one nn.Module from a raw page to the 3D source (X0, Y0, Z0) mm.

    out = model(img)          # img (B,3,2970,2100) or (3,2970,2100), uint8 or float [0,1], raw RGB page
    out = model(img, return_aux=True)   # dict(pred_xyz=(B,3), aux=[per-image dicts])

Pipeline (per image; no CSV / cv2 anywhere)
-------------------------------------------
1. detector (DropCenterDetector, frozen, bf16, tau / margin / r_nms from its checkpoint)
   -> p_raw_px (K <= k_max, highest confidence first), p_det_conf.
2. paper colour = per-channel median of the 8x average-pooled page over pixels within 0.06 of
   the page median (drops / dark pixels excluded); used as the flat off-page crop fill.
3. roi_crops 448 px around p_raw_px -> MicroPhysicsEncoder (single batched pass, bf16 autocast
   on CUDA; ``tta=True`` -> 4-rot TTA).  Optional gradient through a random subset of crops only
   (``grad_crops``), gradient checkpointing (``set_grad_checkpointing``).
4. refined centres p_hat_mm = p_raw_mm + center_delta_mm (mm frame, y up; px <-> mm:
   x_px = 10 x_mm, y_px = H - 10 y_mm, continuous pixel-edge coordinates).
5. nn_dist_mm = distance to the nearest other refined centre (capped at NN_CAP_MM).
6. IRLS (DifferentiableIRLS2D, angular residual, delta 5 deg learnable, T=3, float64) with
   w0 = p_det^gamma * valid_prob^eta * exp(-s) * cos(alpha)   (gamma, eta = exp(log_.) learnable,
   clamped to [0.05, 5]; the exp(-s) cos(alpha) factor is irls_weights_from_predictions).
7. per-drop features (Step 3A order + 3 detection features; see FEATS_ALL), standardised with the
   training scalers, clipped to +-10 -> SceneSetTransformer(s) (SAB x2 + PMA, the Step 3A /
   run_oracle_baselines architecture with identical parameter names) predicting residual targets
   (X0 - X_irls, Y0 - Y_irls, Z0 - Z_med), Z_med = median_k r_k tan(min(alpha_k, 80 deg));
   an internal ensemble of seed STs is averaged (de-standardised outputs).
8. xy_mode "hybrid" (default): XY = IRLS XY, Z = Z_med + ST z residual;  "st": XY = IRLS + ST residual.
   K == 0 -> ``fallback_xyz`` (training-set mean source), flagged in aux.

The numpy / CSV pipeline (scripts/phase2_frozen.py) re-implements steps 5-8 independently on
top of scripts/eval_step3a_3d.py so the two can be cross-checked (equivalence check).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .center_detector import DropCenterDetector
    from .diff_irls import DifferentiableIRLS2D, irls_weights_from_predictions, normals
    from .micro_encoder import MicroPhysicsEncoder, roi_crops
except ImportError:  # imported as a top-level module (scripts/models on sys.path)
    from center_detector import DropCenterDetector
    from diff_irls import DifferentiableIRLS2D, irls_weights_from_predictions, normals
    from micro_encoder import MicroPhysicsEncoder, roi_crops

PX_PER_MM = 10.0
ALPHA_FEAT_MAX = 80.0
NN_CAP_MM = 50.0
VALID_MIN = 1e-4
FEAT_CLIP = 10.0
GAMMA_RANGE = (0.05, 5.0)
STEP3A_FEATS = ["x", "y", "cos_th", "sin_th", "dx", "dy", "r", "log1p_rtana", "irls_resid", "ray_sign",
                "log_var", "alpha", "log_W", "log_L", "log1p_tail", "log1p_spine", "log1p_sat"]
DET_FEATS = ["p_det_conf", "valid_prob", "nn_dist_mm"]
FEATS_ALL = STEP3A_FEATS + DET_FEATS
ENC_KEYS = ["unit_dir", "log_var", "alpha_deg", "log_W", "log_L", "log1p_tail", "log1p_spine", "log1p_sat",
            "center_delta_mm", "valid_logit"]


# ----------------------------------------------------------------------------- coordinates
def px_to_mm(p_px, img_h=2970):
    """(...,2) continuous page px (X right, Y down) -> mm (x right, y up)."""
    return torch.stack([p_px[..., 0] / PX_PER_MM, (img_h - p_px[..., 1]) / PX_PER_MM], -1)


def mm_to_px(p_mm, img_h=2970):
    return torch.stack([p_mm[..., 0] * PX_PER_MM, img_h - p_mm[..., 1] * PX_PER_MM], -1)


def paper_colour(img, f=8, tol=0.06):
    """img (3,H,W) float [0,1] -> (3,) flat paper colour (median of near-paper low-res pixels)."""
    lr = F.avg_pool2d(img[None].float(), f)[0].flatten(1)
    m0 = lr.median(1).values
    keep = (lr - m0[:, None]).abs().amax(0) < tol
    if int(keep.sum()) < 16:
        return m0
    return lr[:, keep].median(1).values


def compute_w0(log_var, alpha_deg, conf, valid_prob, gamma, eta):
    """w0 = conf^gamma * valid^eta * exp(-clamp(s)) cos(clamp(alpha)) (same formula in both pipelines)."""
    base = irls_weights_from_predictions(log_var, alpha_deg)
    return base * conf.clamp_min(1e-6) ** gamma * valid_prob.clamp_min(VALID_MIN) ** eta


def nn_distance(p, mask=None, cap=NN_CAP_MM):
    """p (B,N,2) mm, mask (B,N) -> (B,N) distance to the nearest other valid point, capped."""
    B, N, _ = p.shape
    diff = p[:, :, None, :] - p[:, None, :, :]
    d = torch.sqrt((diff * diff).sum(-1) + 1e-12)        # safe gradient at d = 0 (diagonal)
    eye = torch.eye(N, dtype=torch.bool, device=p.device)[None]
    inval = eye if mask is None else (eye | ~mask[:, None, :])
    d = d.masked_fill(inval, float("inf"))
    return d.amin(-1).clamp(max=cap) if N > 1 else p.new_full((B, N), cap)


# ----------------------------------------------------------------------------- Set Transformer
class MAB(nn.Module):
    def __init__(self, d, heads, ff, ln_q=True):
        super().__init__()
        self.ln_q = nn.LayerNorm(d) if ln_q else nn.Identity()
        self.ln_kv = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, q, kv, pad, need_weights=False):
        kvn = self.ln_kv(kv)
        a, w = self.attn(self.ln_q(q), kvn, kvn, key_padding_mask=pad, need_weights=need_weights)
        h = q + a
        return h + self.ff(self.ln_ff(h)), w


class SceneSetTransformer(nn.Module):
    """SAB x2 + PMA (1 seed) + MLP head -> 3 standardised residual targets.

    Parameter names are identical to ``run_oracle_baselines.build_model`` so Step 3A / Phase 2
    state dicts load directly.  Scalers (feature mean/std, target mean/std) are buffers."""

    def __init__(self, n_in, d=64, heads=4, ff=128):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d))
        self.sab1, self.sab2 = MAB(d, heads, ff), MAB(d, heads, ff)
        self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pma = MAB(d, heads, ff, ln_q=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        self.register_buffer("fm", torch.zeros(n_in, dtype=torch.float64))
        self.register_buffer("fs", torch.ones(n_in, dtype=torch.float64))
        self.register_buffer("tm", torch.zeros(3))
        self.register_buffer("ts", torch.ones(3))

    def set_scalers(self, fm, fs, tm, ts):
        for name, v in (("fm", fm), ("fs", fs), ("tm", tm), ("ts", ts)):
            b = getattr(self, name)
            b.copy_(torch.as_tensor(v, dtype=b.dtype))

    def forward_std(self, x, pad, need_weights=False):
        """x standardised (B,N,F) float32 -> standardised targets (B,3) [, PMA weights (B,N)]."""
        h = self.embed(x)
        h, _ = self.sab1(h, h, pad)
        h, _ = self.sab2(h, h, pad)
        s, w = self.pma(self.seed.expand(x.shape[0], -1, -1), h, pad, need_weights=need_weights)
        y = self.head(s[:, 0])
        return (y, w[:, 0] if w is not None else None)

    def forward(self, feats, pad, need_weights=False):
        """feats raw (B,N,F) (any float dtype) -> de-standardised residual targets (B,3) mm."""
        x = ((feats.to(self.fm.dtype) - self.fm) / self.fs).clamp(-FEAT_CLIP, FEAT_CLIP).float()
        x = x.masked_fill(pad[..., None], 0.0)
        y, w = self.forward_std(x, pad, need_weights)
        return y * self.ts + self.tm, w

    def load_rob_state_dict(self, sd):
        """Load a run_oracle_baselines.build_model state dict (no scaler buffers)."""
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) <= {"fm", "fs", "tm", "ts"}, (missing, unexpected)


# ----------------------------------------------------------------------------- the model
class PhysicsOriginNet(nn.Module):
    def __init__(self, detector: DropCenterDetector, encoder: MicroPhysicsEncoder, feat_names=None,
                 n_st=3, st_d=64, st_heads=4, st_ff=128, irls_T=3, irls_delta=5.0, irls_residual="angular",
                 irls_r0=20.0, learnable_delta=True, gamma0=1.0, eta0=1.0, xy_mode="hybrid", k_max=80,
                 crop=448, enc_chunk=32, amp=True, fallback_xyz=(105.0, 148.5, 150.0), extra_config=None):
        super().__init__()
        self.detector = detector
        self.encoder = encoder
        self.feat_names = list(feat_names or FEATS_ALL)
        assert all(f in FEATS_ALL for f in self.feat_names), self.feat_names
        self.feat_idx = [FEATS_ALL.index(f) for f in self.feat_names]
        self.config = dict(feat_names=self.feat_names, n_st=int(n_st), st_d=st_d, st_heads=st_heads, st_ff=st_ff,
                           irls_T=irls_T, irls_delta=float(irls_delta), irls_residual=irls_residual,
                           irls_r0=float(irls_r0), learnable_delta=bool(learnable_delta), gamma0=float(gamma0),
                           eta0=float(eta0), xy_mode=xy_mode, k_max=int(k_max), crop=int(crop),
                           enc_chunk=int(enc_chunk), amp=bool(amp), extra_config=extra_config or {})
        self.irls = DifferentiableIRLS2D(T=irls_T, delta=irls_delta, learnable_delta=learnable_delta,
                                         residual=irls_residual, r0=irls_r0)
        self.log_gamma = nn.Parameter(torch.tensor(math.log(gamma0)))
        self.log_eta = nn.Parameter(torch.tensor(math.log(eta0)))
        self.sts = nn.ModuleList([SceneSetTransformer(len(self.feat_names), st_d, st_heads, st_ff)
                                  for _ in range(n_st)])
        self.register_buffer("fallback_xyz", torch.tensor(fallback_xyz, dtype=torch.float32))
        self.xy_mode = xy_mode
        self.grad_crops = None          # None = all crops carry grad; int m = random m crops with grad
        self._timing = None             # dict -> per-stage cuda-synchronised wall times (ms)
        for p in self.detector.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ helpers
    @property
    def gamma(self):
        return self.log_gamma.exp().clamp(*GAMMA_RANGE)

    @property
    def eta(self):
        return self.log_eta.exp().clamp(*GAMMA_RANGE)

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()            # frozen detector (BatchNorm stats fixed)
        return self

    def set_grad_checkpointing(self, flag=True):
        self.encoder.bb.set_grad_checkpointing(flag)

    def _tick(self, name):
        if self._timing is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        if "_t" in self._timing:
            self._timing[name] = self._timing.get(name, 0.0) + 1000.0 * (t - self._timing["_t"])
        self._timing["_t"] = t

    def _autocast(self, dev):
        return torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                              enabled=self.config["amp"] and dev.type == "cuda")

    @staticmethod
    def _as_float_batch(img):
        if img.dim() == 3:
            img = img[None]
        return img.float() / 255.0 if img.dtype == torch.uint8 else img.float()

    # ------------------------------------------------------------------ stage 1: detection
    @torch.no_grad()
    def detect(self, img01):
        """img01 (B,3,H,W) float [0,1] on the model device -> list of (centres_px (K,2), conf (K,))."""
        dev = img01.device
        with self._autocast(dev):
            out = self.detector(img01)
        dets = self.detector.decode(out)
        res = []
        for c, p in dets:
            o = torch.argsort(p, descending=True)[: self.config["k_max"]]
            res.append((c[o].float(), p[o].float()))
        return res

    # ------------------------------------------------------------------ stage 2-4: perception
    def encode(self, crops, tta=False):
        """crops (K,3,C,C) [0,1] -> encoder output dict (float32); chunked, optional grad subset."""
        K = crops.shape[0]
        dev = crops.device
        enc = self.encoder
        cs = self.config["enc_chunk"]

        def run(x, grad):
            outs = []
            for i in range(0, x.shape[0], cs):
                xb = x[i:i + cs].contiguous(memory_format=torch.channels_last)
                with torch.set_grad_enabled(grad), self._autocast(dev):
                    o = enc.predict_tta(xb) if tta else enc(xb)
                outs.append({k: o[k].float() for k in ENC_KEYS + ["emb"]})
            return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}

        if K == 0:
            return {k: crops.new_zeros((0, 2) if k in ("unit_dir", "center_delta_mm") else
                                       (0, enc.config["emb_dim"]) if k == "emb" else (0,)) for k in ENC_KEYS + ["emb"]}
        grad = torch.is_grad_enabled() and not tta
        m = self.grad_crops
        if not grad or m is None or m >= K:
            return run(crops, grad)
        perm = torch.randperm(K, device=dev)
        ig, ing = perm[:m], perm[m:]
        og = run(crops[ig], True) if m > 0 else None
        with torch.no_grad():
            on = run(crops[ing], False)
        out = {}
        for k in on:
            full = on[k].new_zeros((K,) + on[k].shape[1:]).index_copy(0, ing, on[k])
            out[k] = full.index_copy(0, ig, og[k]) if og is not None else full
        return out

    def perceive_one(self, img01, centres_px, conf, tta=False, pad_rgb=None):
        """img01 (3,H,W) float [0,1]; centres_px (K,2); conf (K,) -> per-drop dict (mm, y up)."""
        H = img01.shape[-2]
        if pad_rgb is None:
            pad_rgb = paper_colour(img01)
        crops = roi_crops(img01, centres_px, self.config["crop"], pad_rgb) if len(conf) else \
            img01.new_zeros((0, 3, self.config["crop"], self.config["crop"]))
        self._tick("crops")
        o = self.encode(crops, tta=tta)
        self._tick("encoder")
        p_raw_mm = px_to_mm(centres_px.float(), H)
        p_ref_mm = p_raw_mm + o["center_delta_mm"]
        return dict(p_raw_px=centres_px.float(), p_raw_mm=p_raw_mm, p_ref_mm=p_ref_mm,
                    p_ref_px=mm_to_px(p_ref_mm, H), conf=conf.float(), valid_prob=torch.sigmoid(o["valid_logit"]),
                    paper_rgb=pad_rgb, img_h=H, **o)

    def perceive(self, img, tta=False):
        """Raw page(s) -> list of per-image perception dicts (detector + crops + encoder)."""
        dev = next(self.encoder.parameters()).device
        x = self._as_float_batch(img).to(dev)
        self._tick("_start")
        dets = self.detect(x)
        self._tick("detector")
        res = []
        for b, (c, p) in enumerate(dets):
            pad = paper_colour(x[b])
            self._tick("paper")
            res.append(self.perceive_one(x[b], c, p, tta=tta, pad_rgb=pad))
        return res

    # ------------------------------------------------------------------ stage 5-8: geometry + ST
    def scene_features(self, P):
        """List of perception dicts -> padded tensors + IRLS outputs + features (float64)."""
        B = len(P)
        N = max(1, max(int(p["conf"].shape[0]) for p in P))
        dev = self.fallback_xyz.device
        dd = torch.float64

        def padded(key, shape_tail=()):
            out = torch.zeros((B, N) + shape_tail, dtype=dd, device=dev)
            for b, p in enumerate(P):
                n = p["conf"].shape[0]
                if n:
                    out[b, :n] = p[key].to(dd)
            return out

        mask = torch.zeros(B, N, dtype=torch.bool, device=dev)
        for b, p in enumerate(P):
            mask[b, :p["conf"].shape[0]] = True
        pos = padded("p_ref_mm", (2,))
        u = padded("unit_dir", (2,))
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        lv, a = padded("log_var"), padded("alpha_deg")
        conf, valid = padded("conf"), padded("valid_prob")
        w0 = compute_w0(lv, a, conf.clamp_min(1e-6), valid, self.gamma.to(dd), self.eta.to(dd)) * mask
        io = self.irls(pos, u, w0, mask, return_all=True)
        X = io["X"]                                                      # (B,2) mm
        dxy = pos - X[:, None, :]
        r = torch.sqrt((dxy * dxy).sum(-1) + 1e-18)
        zi = r * torch.tan(torch.deg2rad(a.clamp(0.0, ALPHA_FEAT_MAX)))
        nn_d = nn_distance(pos, mask)
        feats = torch.stack([
            pos[..., 0], pos[..., 1], u[..., 0], u[..., 1], dxy[..., 0], dxy[..., 1], r, torch.log1p(zi),
            io["residuals"], io["ray_sign"], lv, a, padded("log_W").clamp_min(math.log(1e-3)),
            padded("log_L").clamp_min(math.log(1e-3)), padded("log1p_tail").clamp_min(0.0),
            padded("log1p_spine").clamp_min(0.0), padded("log1p_sat").clamp_min(0.0),
            conf, valid, nn_d], -1)[..., self.feat_idx]
        feats = feats * mask[..., None]
        zmed = torch.stack([torch.quantile(zi[b][mask[b]], 0.5) if mask[b].any() else zi.new_tensor(0.0)
                            for b in range(B)])
        base = torch.cat([X, zmed[:, None]], 1)
        return dict(feats=feats, mask=mask, base=base, irls=io, w0=w0, zi=zi, nn_dist_mm=nn_d)

    def head(self, S, xy_mode=None):
        """Scene tensors -> pred_xyz (B,3) + ST internals."""
        xy_mode = xy_mode or self.xy_mode
        pad = ~S["mask"]
        ys, ws = [], []
        for st in self.sts:
            y, w = st(S["feats"], pad, need_weights=True)
            ys.append(y)
            ws.append(w)
        y = torch.stack(ys).mean(0).to(torch.float64)                    # residual targets (mm)
        st_xyz = S["base"] + y
        if xy_mode == "hybrid":
            pred = torch.cat([S["base"][:, :2], st_xyz[:, 2:]], 1)
        elif xy_mode == "st":
            pred = st_xyz
        else:
            raise ValueError(xy_mode)
        empty = ~S["mask"].any(1)
        if empty.any():
            pred = torch.where(empty[:, None], self.fallback_xyz.to(pred.dtype)[None], pred)
        return pred, dict(st_xyz=st_xyz, irls_xyz=S["base"], st_residual=y, pma_attn=torch.stack(ws).mean(0),
                          per_seed=torch.stack(ys).to(torch.float64) + S["base"][None], fallback=empty)

    def forward_from_perception(self, P, xy_mode=None, return_aux=False):
        S = self.scene_features(P)
        pred, H = self.head(S, xy_mode)
        self._tick("irls_st")
        if not return_aux:
            return pred.float()
        aux = []
        for b, p in enumerate(P):
            n = int(p["conf"].shape[0])
            aux.append(dict(
                detected_px=p["p_raw_px"], refined_px=p["p_ref_px"], refined_mm=p["p_ref_mm"], conf=p["conf"],
                valid_prob=p["valid_prob"], paper_rgb=p["paper_rgb"],
                per_drop={k: p[k] for k in ENC_KEYS}, nn_dist_mm=S["nn_dist_mm"][b, :n],
                features=S["feats"][b, :n], w0=S["w0"][b, :n], irls_weights=S["irls"]["weights"][b, :n],
                irls_residuals=S["irls"]["residuals"][b, :n], ray_sign=S["irls"]["ray_sign"][b, :n],
                irls_xy=H["irls_xyz"][b, :2], z_med=H["irls_xyz"][b, 2], st_xyz=H["st_xyz"][b],
                st_per_seed=H["per_seed"][:, b], pma_attn=H["pma_attn"][b, :n], fallback=bool(H["fallback"][b]),
                n_det=n))
        return dict(pred_xyz=pred.float(), aux=aux)

    def forward(self, img, return_aux=False, tta=False, xy_mode=None):
        P = self.perceive(img, tta=tta)
        return self.forward_from_perception(P, xy_mode=xy_mode, return_aux=return_aux)

    # ------------------------------------------------------------------ io
    def save_checkpoint(self, path, **extra):
        ck = dict(format="PhysicsOriginNet/v1", config=self.config, detector_config=dict(self.detector.config),
                  encoder_config=dict(self.encoder.config), fallback_xyz=self.fallback_xyz.tolist(),
                  state_dict={k: v.detach().cpu() for k, v in self.state_dict().items()}, **extra)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(ck, path)

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu", **override):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        det = DropCenterDetector(pretrained=False, **ck["detector_config"])
        enc = MicroPhysicsEncoder(**ck["encoder_config"])
        cfg = dict(ck["config"])
        cfg.update(override)
        m = cls(det, enc, fallback_xyz=tuple(ck["fallback_xyz"]), **cfg)
        m.load_state_dict(ck["state_dict"])
        m.meta = {k: v for k, v in ck.items() if k not in ("state_dict",)}
        return m

    @classmethod
    def from_components(cls, detector_ckpt, encoder_ckpt, **kw):
        """Detector + encoder checkpoints (Step 3B detector, Step 3A/3B encoder); STs left at init."""
        det = DropCenterDetector.from_checkpoint(detector_ckpt)
        enc = MicroPhysicsEncoder.from_checkpoint(encoder_ckpt)
        return cls(det, enc, **kw)
