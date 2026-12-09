"""High-resolution drop-centre detector (Step 3B, Task 1).

Self-contained (torch + timm only; no cv2 / CSV at inference) so it can be embedded
in a later unified model.

Input:  full-resolution page (B,3,H,W), uint8 or float in [0,1]; portrait
        (2970x2100) and D4-rotated landscape (2100x2970) pages are both handled.
        Alternatively a tensor already produced by :meth:`DropCenterDetector.letterbox`
        (pass ``native_hw`` to forward/decode in that case, default = the A4 page in
        the orientation of the tensor).
Internal letterbox: isotropic resize so the long edge = ``long_edge`` (1024),
        e.g. 2970x2100 -> 1024x724, pad right/bottom to a multiple of 32 (1024x736)
        with the ImageNet mean colour.  Exact per-axis scales sx = nw/W, sy = nh/H are
        kept (continuous pixel-edge coordinates, align_corners=False), so
        x_native = x_letterbox / sx.
Network: timm convnext_tiny (features_only, strides 4..32) + FPN top-down decoder
        to stride 4; heads at stride 4: centre heatmap (1 ch logits, bias -2.19)
        and sub-cell offset (2 ch, (dx, dy) in heatmap cells, target in [0,1)).
Cell convention: heatmap coordinate h = x_letterbox / 4, centre cell j = floor(h),
        offset = h - j; decode x_letterbox = 4 * (j + offset).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DropCenterDetector(nn.Module):
    STRIDE = 4

    def __init__(self, backbone="convnext_tiny", pretrained=True, long_edge=1024,
                 pad_multiple=32, fpn_ch=128, head_ch=64, tau=0.3, margin_px=0.0,
                 r_nms_mm=None, k_max=150, px_per_mm=10.0, native_hw=(2970, 2100),
                 grad_checkpointing=False, **extra):
        super().__init__()
        self.config = dict(backbone=backbone, long_edge=int(long_edge),
                           pad_multiple=int(pad_multiple), fpn_ch=int(fpn_ch),
                           head_ch=int(head_ch), tau=float(tau), margin_px=float(margin_px),
                           r_nms_mm=None if r_nms_mm is None else float(r_nms_mm),
                           k_max=int(k_max), px_per_mm=float(px_per_mm),
                           native_hw=tuple(int(v) for v in native_hw), **extra)
        import timm
        self.backbone = timm.create_model(backbone, pretrained=pretrained,
                                          features_only=True, out_indices=(0, 1, 2, 3))
        if grad_checkpointing:
            self.backbone.set_grad_checkpointing(True)
        chs = self.backbone.feature_info.channels()
        self.lateral = nn.ModuleList([nn.Conv2d(c, fpn_ch, 1) for c in chs])
        self.smooth = nn.ModuleList([_conv_bn_relu(fpn_ch, fpn_ch) for _ in chs[:-1]])
        self.fuse = _conv_bn_relu(fpn_ch, fpn_ch)
        self.heat_head = nn.Sequential(nn.Conv2d(fpn_ch, head_ch, 3, padding=1),
                                       nn.ReLU(inplace=True), nn.Conv2d(head_ch, 1, 1))
        self.off_head = nn.Sequential(nn.Conv2d(fpn_ch, head_ch, 3, padding=1),
                                      nn.ReLU(inplace=True), nn.Conv2d(head_ch, 2, 1))
        nn.init.constant_(self.heat_head[-1].bias, -2.19)
        nn.init.normal_(self.off_head[-1].weight, std=1e-3)
        nn.init.constant_(self.off_head[-1].bias, 0.5)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def letterbox_geometry(H, W, long_edge=1024, pad_multiple=32):
        s = long_edge / max(H, W)
        nh, nw = int(round(H * s)), int(round(W * s))
        ph = int(math.ceil(nh / pad_multiple) * pad_multiple)
        pw = int(math.ceil(nw / pad_multiple) * pad_multiple)
        return dict(native_hw=(H, W), resized_hw=(nh, nw), padded_hw=(ph, pw),
                    sx=nw / W, sy=nh / H)

    @staticmethod
    def letterbox(x, long_edge=1024, pad_multiple=32):
        """(B,3,H,W) uint8 / float[0,1] -> (padded float [0,1] image, geometry dict).

        Works on CPU or GPU; padding = ImageNet mean colour (0 after normalisation).
        """
        if x.dim() == 3:
            x = x[None]
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        else:
            x = x.float()
        H, W = x.shape[-2:]
        g = DropCenterDetector.letterbox_geometry(H, W, long_edge, pad_multiple)
        nh, nw = g["resized_hw"]
        ph, pw = g["padded_hw"]
        r = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
        out = torch.empty((x.shape[0], 3, ph, pw), dtype=r.dtype, device=r.device)
        out[:] = torch.tensor(IMAGENET_MEAN, device=r.device, dtype=r.dtype).view(1, 3, 1, 1)
        out[:, :, :nh, :nw] = r
        return out, g

    def _is_letterboxed(self, x):
        H, W = x.shape[-2:]
        le, pm = self.config["long_edge"], self.config["pad_multiple"]
        return max(H, W) <= int(math.ceil(le / pm) * pm) and H % pm == 0 and W % pm == 0

    def _default_native_hw(self, x):
        h0, w0 = self.config["native_hw"]
        H, W = x.shape[-2:]
        return (max(h0, w0), min(h0, w0)) if H >= W else (min(h0, w0), max(h0, w0))

    # ------------------------------------------------------------------ network
    def forward(self, x, native_hw=None):
        """x: full-res page (uint8 / [0,1]) or a letterboxed [0,1] tensor.

        Returns dict(heatmap=(B,1,h,w) logits, offset=(B,2,h,w), geom=letterbox geometry).
        """
        if self._is_letterboxed(x):
            if x.dtype == torch.uint8:
                x = x.float() / 255.0
            nhw = tuple(native_hw) if native_hw is not None else self._default_native_hw(x)
            g = self.letterbox_geometry(*nhw, self.config["long_edge"], self.config["pad_multiple"])
            assert tuple(g["padded_hw"]) == tuple(x.shape[-2:]), (g, x.shape)
        else:
            x, g = self.letterbox(x, self.config["long_edge"], self.config["pad_multiple"])
        x = (x.float() - self.mean) / self.std
        feats = self.backbone(x)
        p = self.lateral[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            p = self.lateral[i](feats[i]) + F.interpolate(p, size=feats[i].shape[-2:], mode="nearest")
            p = self.smooth[i](p)
        p = self.fuse(p)
        return dict(heatmap=self.heat_head(p), offset=self.off_head(p), geom=g)

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def decode(self, out, tau=None, k_max=None, r_nms_mm=None, margin_px=None, geom=None):
        """Peak decoding -> list over the batch of (centres_px (K,2) native [x, y], conf (K,)).

        Defaults for tau / k_max / r_nms_mm / margin_px come from ``self.config``.
        ``r_nms_mm``: optional greedy distance NMS radius (mm); pass 0 to disable
        explicitly.  ``margin_px``: drop detections closer than this to the page edge.
        """
        cfg = self.config
        tau = cfg["tau"] if tau is None else tau
        k_max = cfg["k_max"] if k_max is None else k_max
        r_nms_mm = cfg["r_nms_mm"] if r_nms_mm is None else r_nms_mm
        margin_px = cfg["margin_px"] if margin_px is None else margin_px
        g = out.get("geom") if geom is None else geom
        heat = torch.sigmoid(out["heatmap"].float())
        off = out["offset"].float()
        B, _, h, w = heat.shape
        hmax = F.max_pool2d(heat, 3, stride=1, padding=1)
        heat = heat * (hmax == heat)
        conf, idx = heat.view(B, -1).topk(min(k_max, h * w), dim=1)
        iy, ix = (idx // w).float(), (idx % w).float()
        ox = off[:, 0].reshape(B, -1).gather(1, idx)
        oy = off[:, 1].reshape(B, -1).gather(1, idx)
        s = self.STRIDE
        H, W = g["native_hw"]
        xs = s * (ix + ox) / g["sx"]
        ys = s * (iy + oy) / g["sy"]
        res = []
        for b in range(B):
            keep = (conf[b] >= tau) & (xs[b] >= margin_px) & (xs[b] <= W - margin_px) \
                & (ys[b] >= margin_px) & (ys[b] <= H - margin_px)
            c = torch.stack([xs[b][keep], ys[b][keep]], 1)
            p = conf[b][keep]
            if r_nms_mm and len(p) > 1:
                c, p = self._dist_nms(c, p, r_nms_mm * cfg["px_per_mm"])
            res.append((c, p))
        return res

    @staticmethod
    def _dist_nms(c, p, r_px):
        order = torch.argsort(p, descending=True)
        c, p = c[order], p[order]
        d = torch.cdist(c, c)
        alive = torch.ones(len(p), dtype=torch.bool, device=p.device)
        for i in range(len(p)):
            if alive[i]:
                sup = d[i] < r_px
                sup[: i + 1] = False
                alive &= ~sup
        return c[alive], p[alive]

    @torch.no_grad()
    def detect(self, full_res, tau=None, **kw):
        """Convenience: eval-mode forward (bf16 autocast on CUDA) + decode."""
        was = self.training
        self.eval()
        dev = next(self.parameters()).device
        x = full_res.to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = self.forward(x)
        r = self.decode(out, tau=tau, **kw)
        self.train(was)
        return r

    # ------------------------------------------------------------------ io
    def checkpoint_dict(self, **extra):
        return dict(config=dict(self.config), state_dict=self.state_dict(), **extra)

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(pretrained=False, **ck["config"])
        m.load_state_dict(ck["state_dict"])
        return m
