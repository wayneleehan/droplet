"""Step 3B: importable MicroPhysicsEncoder (per-drop micro-physics + centre refinement + validity).

Refactored from scripts/train_micro_encoder.py (Step 3A).  Parameter names of the shared layers
(``bb.*`` timm ConvNeXt-S, ``neck.*``, ``head.*``) are identical, so a Step 3A fold-k
``final.pt['model']`` loads with ``load_step3a_state_dict`` (the new heads stay at their init).

Input
-----
x : (K, 3, C, C) float RGB in [0, 1] (C = 448 native 10 px/mm), NOT normalised (ImageNet
    normalisation happens inside ``forward``).  Crop pixel (i, j) samples the page at continuous
    pixel coordinate (X - C/2 + j + 0.5, Y - C/2 + i + 0.5) where (X, Y) = (10 x_mm, 2970 - 10 y_mm)
    is the crop-centre point (pixel i of the page covers [i, i+1)).  This is exactly
    ``torchvision.ops.roi_align(img, [[X - C/2, Y - C/2, X + C/2, Y + C/2]], C, 1.0,
    sampling_ratio=1, aligned=True)``; see ``roi_crops`` (off-page = flat paper colour).

Output dict (all float32)
-------------------------
unit_dir      (K, 2)  unit flight direction (cos, sin) in the mm frame (x right, y UP)
log_var       (K,)    heteroscedastic direction log-variance (clamped [-10, 6])
alpha_deg     (K,)    impact angle, sigmoid * 90
log_W, log_L  (K,)    natural log of width / length in mm (de-standardised)
log1p_tail    (K,)    log1p(tail length mm);   log1p_spine, log1p_sat: log1p(counts)
center_delta_mm (K,2) vector (mm frame, y up) from the crop centre to the true centre of the
                      target drop; 3.0 * tanh(raw / 3.0) mm
valid_logit   (K,)    logit of "crop is centred within ~2 mm of a real (candidate) drop"
emb           (K,128) embedding e
(+ raw (K, 9) Step 3A head outputs when return_raw=True)

Centre head: per-cell voting on the stride-32 feature map (14x14 for C=448):
delta = sum_i softmax(h)_i * (p_i + o_i), p_i = cell centre offset from the crop centre (px),
o_i = 48 tanh(.) px per-cell offset -> translation-equivariant (global pooling is not).
Validity head: MLP on [e, LayerNorm(mean of the central 2x2 cells of the feature map),
delta_mm] (the central cells see ~ +-3 mm around the crop centre).
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)
PX_PER_MM = 10.0
IMG_H = 2970
REG_KEYS = ["impact_angle_deg", "log_width", "log_length", "log1p_tail", "log1p_spine", "log1p_sat"]
DELTA_MAX_MM = 3.0
TIMM_MODEL = "convnext_small.fb_in22k_ft_in1k"


class MicroPhysicsEncoder(nn.Module):
    def __init__(self, emb_dim=128, drop_path=0.1, timm_model=TIMM_MODEL, pretrained=False, crop=448,
                 grad_ckpt=False, mu=None, sd=None):
        super().__init__()
        import timm
        self.config = {"emb_dim": emb_dim, "drop_path": drop_path, "timm_model": timm_model, "crop": crop}
        self.bb = timm.create_model(timm_model, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path)
        if grad_ckpt:
            self.bb.set_grad_checkpointing(True)
        C = self.bb.num_features
        self.stride = 32
        # --- Step 3A layers (names must match the Step 3A state dict) ---
        self.neck = nn.Sequential(nn.LayerNorm(2 * C), nn.Linear(2 * C, 512), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(512, emb_dim))
        self.head = nn.Sequential(nn.GELU(), nn.Linear(emb_dim, 9))
        # --- Step 3B heads ---
        self.ctr = nn.Sequential(nn.Conv2d(C, 128, 1), nn.GELU(), nn.Conv2d(128, 3, 1))  # [heat, ox, oy]
        nn.init.zeros_(self.ctr[2].weight)
        nn.init.zeros_(self.ctr[2].bias)
        self.vnorm = nn.LayerNorm(C)
        self.valid = nn.Sequential(nn.Linear(emb_dim + C + 2, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))
        self.register_buffer("img_mean", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(IMNET_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("mu", torch.zeros(6) if mu is None else torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(6) if sd is None else torch.as_tensor(sd, dtype=torch.float32))

    # ------------------------------------------------------------------
    def set_scalers(self, mu, sd):
        self.mu.copy_(torch.as_tensor(mu, dtype=torch.float32))
        self.sd.copy_(torch.as_tensor(sd, dtype=torch.float32))

    def load_step3a_state_dict(self, sd3a):
        """Load Step 3A shared layers; returns the list of keys left at init (the new heads)."""
        missing, unexpected = self.load_state_dict(sd3a, strict=False)
        assert not unexpected, unexpected
        assert all(k.split(".")[0] in ("ctr", "vnorm", "valid", "mu", "sd") for k in missing), missing
        return missing

    def param_groups(self, lr_bb, lr_head, wd):
        groups = {k: [] for k in ("bd", "bn", "hd", "hn")}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            key = ("b" if n.startswith("bb.") else "h") + ("d" if p.ndim >= 2 else "n")
            groups[key].append(p)
        return [{"params": groups["bd"], "lr": lr_bb, "weight_decay": wd},
                {"params": groups["bn"], "lr": lr_bb, "weight_decay": 0.0},
                {"params": groups["hd"], "lr": lr_head, "weight_decay": wd},
                {"params": groups["hn"], "lr": lr_head, "weight_decay": 0.0}]

    # ------------------------------------------------------------------
    def forward_raw(self, x):
        """x in [0,1] -> (emb, raw9, delta_mm (pre-tanh, mm frame), valid_logit)."""
        x = (x - self.img_mean.to(x.dtype)) / self.img_std.to(x.dtype)
        f = self.bb.forward_features(x).float()                      # (K, C, h, w)
        g = torch.cat([f.mean((-2, -1)), f.amax((-2, -1))], 1)
        e = self.neck(g)
        raw = self.head(e)
        K, _, h, w = f.shape
        c = self.ctr(f)                                               # (K, 3, h, w)
        wgt = torch.softmax(c[:, 0].reshape(K, -1), 1)
        s = self.stride
        Cx, Cy = w * s, h * s
        # cell centre (continuous px of the crop) minus crop centre; image axes (x right, y down)
        px = (torch.arange(w, device=x.device, dtype=torch.float32) + 0.5) * s - Cx / 2
        py = (torch.arange(h, device=x.device, dtype=torch.float32) + 0.5) * s - Cy / 2
        gy, gx = torch.meshgrid(py, px, indexing="ij")
        ox = gx.reshape(1, -1) + 48.0 * torch.tanh(c[:, 1].reshape(K, -1))
        oy = gy.reshape(1, -1) + 48.0 * torch.tanh(c[:, 2].reshape(K, -1))
        d_img = torch.stack([(wgt * ox).sum(1), (wgt * oy).sum(1)], 1)
        delta = torch.stack([d_img[:, 0], -d_img[:, 1]], 1) / PX_PER_MM   # mm frame, y up
        i0, j0 = h // 2 - 1, w // 2 - 1
        fc = self.vnorm(f[:, :, i0:i0 + 2, j0:j0 + 2].mean((-2, -1)))
        vlog = self.valid(torch.cat([e, fc, delta.detach() / DELTA_MAX_MM], 1)).squeeze(1)
        return e, raw, delta, vlog

    def decode(self, e, raw, delta, vlog):
        raw = raw.float()
        v = raw[:, :2]
        unit = v / v.norm(dim=1, keepdim=True).clamp_min(1e-6)
        z = raw[:, 4:9] * self.sd[1:] + self.mu[1:]
        return {"unit_dir": unit, "log_var": raw[:, 2].clamp(-10.0, 6.0),
                "alpha_deg": torch.sigmoid(raw[:, 3]) * 90.0,
                "log_W": z[:, 0], "log_L": z[:, 1], "log1p_tail": z[:, 2], "log1p_spine": z[:, 3],
                "log1p_sat": z[:, 4],
                "center_delta_mm": DELTA_MAX_MM * torch.tanh(delta / DELTA_MAX_MM),
                "valid_logit": vlog.float(), "emb": e.float()}

    def forward(self, x, return_raw=False):
        e, raw, delta, vlog = self.forward_raw(x)
        out = self.decode(e, raw, delta, vlog)
        if return_raw:
            out["raw"] = raw.float()
            out["delta_raw_mm"] = delta
        return out

    @torch.no_grad()
    def predict_tta(self, x, ks=(0, 1, 2, 3)):
        """rot90 TTA (torch.rot90 CCW 90k on (H, W)); vectors un-rotated by -90k, scalars averaged."""
        acc = None
        for k in ks:
            o = self(torch.rot90(x, k, dims=(2, 3)) if k else x)
            a = -math.pi / 2 * k
            ca, sa = math.cos(a), math.sin(a)
            for key in ("unit_dir", "center_delta_mm"):
                v = o[key]
                o[key] = torch.stack([v[:, 0] * ca - v[:, 1] * sa, v[:, 0] * sa + v[:, 1] * ca], 1)
            if acc is None:
                acc = {kk: vv.clone() for kk, vv in o.items()}
            else:
                for kk in acc:
                    acc[kk] += o[kk]
        n = len(ks)
        acc = {kk: vv / n for kk, vv in acc.items()}
        acc["unit_dir"] = acc["unit_dir"] / acc["unit_dir"].norm(dim=1, keepdim=True).clamp_min(1e-6)
        return acc

    # ------------------------------------------------------------------
    @classmethod
    def from_checkpoint(cls, path, map_location="cpu", **kw):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        cfg = dict(ck.get("config", {}))
        cfg.update(kw)
        m = cls(**cfg)
        if "config" in ck:      # Step 3B checkpoint
            m.load_state_dict(ck["model"])
        else:                   # Step 3A checkpoint: shared layers + scalers
            m.load_step3a_state_dict(ck["model"])
            m.set_scalers(ck["mu"], ck["sd"])
        return m

    def checkpoint_dict(self, **extra):
        return {"model": self.state_dict(), "config": self.config, "mu": self.mu.cpu().numpy(),
                "sd": self.sd.cpu().numpy(), **extra}


# ----------------------------------------------------------------------
# crop extraction matching the training geometry
# ----------------------------------------------------------------------
def mm_to_page_px(center_mm, img_h=IMG_H):
    """(K,2) mm (y up) -> continuous page pixel coords (X right, Y down)."""
    c = torch.as_tensor(center_mm, dtype=torch.float32)
    return torch.stack([PX_PER_MM * c[:, 0], img_h - PX_PER_MM * c[:, 1]], 1)


def roi_crops(img, centers_px, C=448, pad_rgb=None):
    """img (3, H, W) float [0,1] (any device); centers_px (K,2) continuous px (X, Y);
    pad_rgb (3,) flat paper colour for off-page samples (default: per-channel median of img).
    Returns (K, 3, C, C) crops; crop centre ((C-1)/2 in index coords) == centers_px."""
    from torchvision.ops import roi_align
    if pad_rgb is None:
        pad_rgb = img.flatten(1)[:, ::97].median(1).values
    pad_rgb = torch.as_tensor(pad_rgb, dtype=img.dtype, device=img.device).view(3, 1, 1)
    P = C // 2 + 2
    xp = F.pad(img - pad_rgb, (P, P, P, P), value=0.0)[None]
    c = torch.as_tensor(centers_px, dtype=img.dtype, device=img.device) + P
    boxes = torch.cat([torch.zeros(len(c), 1, dtype=img.dtype, device=img.device),
                       c - C / 2, c + C / 2], 1)
    out = roi_align(xp, boxes, (C, C), 1.0, sampling_ratio=1, aligned=True)
    return (out + pad_rgb[None]).clamp(0, 1)
