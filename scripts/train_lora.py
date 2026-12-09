"""Stain segmentation v2: DINOv3 ViT (LoRA) + dual-path detail-preserving head, 4-state masks.

v1 (binary thr masks, BCE + Dice, concat fusion head) is kept in scripts/legacy/train_lora_v1.py.

Data   data/meta/split.csv (set=train|val), stained images from raw/, 4-state masks from
       data/derived/masks4/ (0 bg, 1 stain, 2 hard-negative printed ink, 255 ignore;
       make_masks.py v2). Pairs in data/meta/excluded_pairs.csv (stained/clean are different
       pages) are dropped.
Train  native-resolution crops (--crop, multiple of 16, no resizing at all), stratified:
         p_small (0.4)  centred (+-jitter px) on a stain component with area < 1024 px
         p_hn    (0.3)  centred on a hard-negative pixel; half of these prefer coloured
                        printed graphics (stained-image HSV S > 50), e.g. blue arrows
         rest           uniform random, or (half of it) centred on a large stain component
       a mode whose target is absent in the page falls back to a uniform crop.
       Aug: h/v flip, rot90, brightness/contrast. No scaling and no elastic deformation:
       droplet aspect ratio W/L is the 3D impact-angle signal.
       Each item: (image, mask uint8, instance id map int32 (8-conn components of mask==1,
       1..K at crop resolution), K).
Model  backbone  DINOv3 ViT (--model), BF16, sdpa, LoRA r16/a32 on q/k/v/o_proj, grad ckpt.
                 hidden states at 4 equally spaced depths, prefix tokens dropped, per-level
                 LayerNorm, concat, 1x1 -> 256 at 1/16.
       deep      1/16 -> 1/8 -> 1/4 -> 1/2: bilinear x2 + depthwise-separable 3x3 (GN, GELU),
                 256 -> 128 -> 96 -> 64 channels.
       shallow   stem1 (1/1): 2x [3x3 conv 16, GN, GELU]; stem2 (1/2): stride-2 3x3 conv 32 +
                 3x3 conv 32 (GN, GELU).
       fusion    at 1/2:  F2 = Proj(V) + sigmoid(Gate(V)) * C2       (V = deep 1/2 features)
                 at 1/1:  F1 = up(F2) + Proj_hp(C1 - avgpool3x3(C1))  (high-pass residual)
                 refine: 2x [3x3 conv 32, GN, GELU] -> 1x1 -> logit at full resolution.
                 ViT features only add or gate (gate bias init +2, ~0.88 open); the
                 high-pass path reaches the output without passing through any ViT gate.
Loss   DropletCompositeLoss = 1.0 focal + 1.0 instance Dice + 0.5 global Dice (see class doc).
Val    Gaussian-weighted sliding window at native resolution (tile = --crop, overlap 0.25,
       --val_tile_batch_size tiles per forward, bf16), metrics in seg_metrics.py (IoU, Dice,
       BF1/2/5, size-stratified instance recall, hard-negative FPR, ellipse geometry).
       Periodic eval on a fixed val subset selects best/ by the composite score
       iou - 0.5 * dalpha/45 + 0.3 * recall_tiny; the end of training evaluates best/ on the
       full val set.
Out    runs/<exp>/ config.json, train.log, last.pt (resume), best/{adapter/, head.pt, info.json},
       metrics.json, per_image.csv, droplets.csv
"""
import argparse
import csv
import json
import logging
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_metrics import BG, FG, HN, IGN, SMALL, TINY, SegMeter  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
log = logging.getLogger("train")


# ----------------------------------------------------------------------------- data
def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    assert img is not None, path
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask4(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert m is not None and m.dtype == np.uint8 and m.ndim == 2, path
    return m


def to_tensor(img):
    return torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


def load_records(a, which):
    bad = set()
    if a.exclude and os.path.exists(a.exclude):
        bad = {(r["split"], r["id"]) for r in csv.DictReader(open(a.exclude))}
    rows = [r for r in csv.DictReader(open(a.split_csv)) if r["set"] == which and (r["split"], r["id"]) not in bad]
    return [dict(split=r["split"], id=r["id"], doc=r["doc"],
                 img=a.img_tmpl.format(raw=a.raw, split=r["split"], id=r["id"]),
                 mask=f"{a.masks}/{r['split']}/{r['id']}.png") for r in rows]


def instance_map(mask):
    n, lab = cv2.connectedComponents((mask == FG).astype(np.uint8), connectivity=8)
    return lab.astype(np.int32), n - 1


class StratifiedCrops(Dataset):
    """Item i is a pure function of (seed, i): deterministic for any worker count and on resume."""

    def __init__(self, recs, crop, seed, p_small=0.4, p_hn=0.3, jitter=64, colored_sat=50):
        assert crop % 16 == 0
        self.recs, self.crop, self.seed = recs, crop, seed
        self.p_small, self.p_hn, self.jitter, self.sat = p_small, p_hn, jitter, colored_sat

    def __len__(self):
        return 1 << 62

    def _center(self, img, m, rng):
        """-> ((cy, cx) or None, mode)."""
        u = rng.random()
        j = lambda: rng.uniform(-self.jitter, self.jitter, 2)
        if u < self.p_small + self.p_hn and u >= self.p_small:
            hn = m == HN
            cand = np.empty(0, np.int64)
            if rng.random() < 0.5:
                sat = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1] > self.sat
                cand = np.flatnonzero(hn & sat)
            if cand.size == 0:
                cand = np.flatnonzero(hn)
            if cand.size == 0:
                return None, "hn->uniform"
            i = cand[rng.integers(cand.size)]
            return np.array(divmod(i, m.shape[1]), float) + j(), "hn"
        if u >= self.p_small and rng.random() < 0.5:
            return None, "uniform"
        n, _, st, cen = cv2.connectedComponentsWithStats((m == FG).astype(np.uint8), connectivity=8)
        area = st[1:, cv2.CC_STAT_AREA]
        if u < self.p_small:
            ids, mode = np.flatnonzero(area < SMALL) + 1, "small"
        else:
            ids, mode = np.flatnonzero(area >= SMALL) + 1, "large"
        if ids.size == 0:
            return None, mode + "->uniform"
        k = ids[rng.integers(ids.size)]
        return cen[k][::-1] + j(), mode

    def sample(self, idx):
        rng = np.random.default_rng([self.seed, int(idx)])
        r = self.recs[rng.integers(len(self.recs))]
        img, m = read_rgb(r["img"]), read_mask4(r["mask"])
        c = self.crop
        ph, pw = max(0, c - m.shape[0]), max(0, c - m.shape[1])
        if ph or pw:
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
            m = np.pad(m, ((0, ph), (0, pw)), constant_values=IGN)
        h, w = m.shape
        center, mode = self._center(img, m, rng)
        if center is None:
            y0, x0 = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
        else:
            y0 = int(np.clip(round(center[0] - c / 2), 0, h - c))
            x0 = int(np.clip(round(center[1] - c / 2), 0, w - c))
        img, m = img[y0:y0 + c, x0:x0 + c], m[y0:y0 + c, x0:x0 + c]
        if rng.random() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        if rng.random() < 0.5:
            img, m = img[::-1], m[::-1]
        k = int(rng.integers(4))
        img, m = np.rot90(img, k), np.ascontiguousarray(np.rot90(m, k))
        con, bri = rng.uniform(0.8, 1.2), rng.uniform(-0.1, 0.1) * 255
        f = img.astype(np.float32)
        f = np.clip((f - f.mean()) * con + f.mean() + bri, 0, 255)
        inst, K = instance_map(m)
        return f, m, inst, K, mode

    def __getitem__(self, idx):
        cv2.setNumThreads(1)
        f, m, inst, K, _ = self.sample(idx)
        return to_tensor(f), torch.from_numpy(m), torch.from_numpy(inst), torch.tensor(K)


class StepSampler(Sampler):
    """Endless consecutive item indices starting at `start` (= optimizer step * items per step)."""

    def __init__(self, start):
        self.start = start

    def __iter__(self):
        i = self.start
        while True:
            yield i
            i += 1


class ValSet(Dataset):
    def __init__(self, recs):
        self.recs = recs

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        return to_tensor(read_rgb(r["img"])), torch.from_numpy(read_mask4(r["mask"])), f"{r['split']}/{r['id']}"


# ---------------------------------------------------------------------------- model
def conv_gn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.GroupNorm(8, cout), nn.GELU())


def dsconv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cin, 3, 1, 1, groups=cin, bias=False), nn.Conv2d(cin, cout, 1, bias=False),
                         nn.GroupNorm(8, cout), nn.GELU())


def up_to(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class SegModel(nn.Module):
    C = 32           # fusion channels

    def __init__(self, a):
        super().__init__()
        from transformers import AutoModel
        bb = AutoModel.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa")
        cfg = bb.config
        self.mode, self.ps = a.mode, cfg.patch_size
        self.n_prefix = 1 + cfg.num_register_tokens
        L, D = cfg.num_hidden_layers, cfg.hidden_size
        self.levels = [L * i // 4 for i in range(1, 5)]
        for p in bb.parameters():
            p.requires_grad_(False)
        if a.mode == "lora":
            from peft import LoraConfig, get_peft_model
            if a.grad_ckpt:
                bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            bb = get_peft_model(bb, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha,
                                               lora_dropout=a.lora_dropout, target_modules=LORA_TARGETS))
        self.backbone = bb
        self.norms = nn.ModuleList(nn.LayerNorm(D) for _ in self.levels)
        self.proj = nn.Conv2d(4 * D, 256, 1)
        # deep semantic stream 1/16 -> 1/2
        self.up8, self.up4, self.up2 = dsconv(256, 128), dsconv(128, 96), dsconv(96, 64)
        # shallow high-res stream
        self.stem1 = nn.Sequential(conv_gn(3, 16), conv_gn(16, 16))
        self.stem2 = nn.Sequential(conv_gn(16, self.C, 2), conv_gn(self.C, self.C))
        # residual gated fusion
        self.vit_proj = nn.Conv2d(64, self.C, 1)
        self.vit_gate = nn.Conv2d(64, self.C, 1)
        nn.init.zeros_(self.vit_gate.weight); nn.init.constant_(self.vit_gate.bias, 2.0)
        self.hp_proj = nn.Conv2d(16, self.C, 1)
        self.refine = nn.Sequential(conv_gn(self.C, self.C), conv_gn(self.C, self.C), nn.Conv2d(self.C, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "frozen":
            self.backbone.eval()
        return self

    def head_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("backbone.")}

    def stem_modules(self):
        return {"stem1": self.stem1, "stem2": self.stem2, "hp_proj": self.hp_proj}

    def vit_features(self, x):
        B, _, H, W = x.shape
        gh, gw = H // self.ps, W // self.ps
        if self.mode == "frozen":
            with torch.no_grad():
                hs = self.backbone(pixel_values=x, output_hidden_states=True).hidden_states
        else:
            hs = self.backbone(pixel_values=x, output_hidden_states=True).hidden_states
        feats = []
        for norm, li in zip(self.norms, self.levels):
            t = norm(hs[li][:, self.n_prefix:].float())
            assert t.shape[1] == gh * gw, (t.shape, gh, gw)
            feats.append(t.transpose(1, 2).reshape(B, -1, gh, gw))
        return self.proj(torch.cat(feats, 1))

    def forward(self, x):
        H, W = x.shape[2:]
        assert H % 16 == 0 and W % 16 == 0, (H, W)
        v = self.vit_features(x)
        v = self.up8(up_to(v, (H // 8, W // 8)))
        v = self.up4(up_to(v, (H // 4, W // 4)))
        v = self.up2(up_to(v, (H // 2, W // 2)))
        c1 = self.stem1(x)
        c2 = self.stem2(c1)
        f2 = self.vit_proj(v) + torch.sigmoid(self.vit_gate(v)) * c2
        hp = c1 - F.avg_pool2d(c1, 3, 1, 1, count_include_pad=False)
        f1 = up_to(f2, (H, W)) + self.hp_proj(hp)
        return self.refine(f1)


def lora_params(model):
    return [(n, p) for n, p in model.backbone.named_parameters() if p.requires_grad and "lora_" in n]


# ----------------------------------------------------------------------------- loss
class DropletCompositeLoss(nn.Module):
    """L = l_focal * focal + l_inst * instance Dice + l_global * global Dice.

    mask: 0 bg, 1 stain, 2 hard negative, 255 ignore. valid = mask != 255.
    focal         binary focal loss with logits (gamma 2, alpha 0.25), pixel weight 0 on ignore,
                  hard_neg_weight on 2, 1 elsewhere; sum / #valid.
    instance Dice for every component k of the instance map: support R_k = Omega_k dilated by
                  `ring` px (max-pool 2r+1), minus other instances, minus ignore. Soft Dice on R_k
                  (2 sum p y + eps) / (sum p^2 + sum y^2 + eps); the background part of R_k
                  penalises over-expansion, so p = 1 everywhere is not an optimum. Weights 6 / 3 / 1
                  for A < 256 / < 1024 / >= 1024 px; weighted mean of (1 - Dice_k) over the batch.
                  Crops with K = 0 instead get mean(p^2) over their valid pixels. The two parts are
                  mixed by their share of crops in the batch: (n_inst_crops * inst + n_empty * fp) / B.
    global Dice   soft Dice (2 sum p y + eps) / (sum p + sum y + eps) over valid pixels of the batch.
    """

    def __init__(self, gamma=2.0, alpha=0.25, hard_neg_weight=6.0, l_focal=1.0, l_inst=1.0, l_global=0.5,
                 ring=6, w_tiny=6.0, w_small=3.0, w_large=1.0, eps=1.0, chunk=64):
        super().__init__()
        self.gamma, self.alpha, self.hnw = gamma, alpha, hard_neg_weight
        self.lf, self.li, self.lg = l_focal, l_inst, l_global
        self.ring, self.w = ring, (w_tiny, w_small, w_large)
        self.eps, self.chunk = eps, chunk

    def focal(self, logits, y, valid, hn):
        ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * y + (1 - p) * (1 - y)
        a_t = self.alpha * y + (1 - self.alpha) * (1 - y)
        fl = a_t * (1 - p_t) ** self.gamma * ce
        w = valid.float()
        w = torch.where(hn, torch.full_like(w, self.hnw), w)
        return (fl * w).sum() / valid.float().sum().clamp(min=1.0)

    @torch.no_grad()
    def ring_support(self, ib, ids, bg_valid):
        """(len(ids), H, W) bool: background-valid pixels within `ring` px of each instance."""
        oh = (ib[None] == ids[:, None, None]).half()[:, None]
        k = 2 * self.ring + 1
        dil = F.max_pool2d(oh, k, 1, self.ring)[:, 0] > 0
        return dil & bg_valid[None]

    def instance_dice(self, p, inst, nk, valid):
        num = den = 0.0
        n_inst_crops, fp_terms = 0, []
        for b in range(p.shape[0]):
            K = int(nk[b])
            pb, vb = p[b], valid[b]
            if K == 0:
                if vb.any():
                    fp_terms.append((pb[vb] ** 2).mean())
                continue
            n_inst_crops += 1
            ib = inst[b].long()
            flat = ib.flatten()
            area = torch.bincount(flat, minlength=K + 1)[1:].float()
            p_in = torch.zeros(K + 1, device=p.device).index_add(0, flat, pb.flatten())[1:]
            p2_in = torch.zeros(K + 1, device=p.device).index_add(0, flat, (pb ** 2).flatten())[1:]
            bg_valid = (ib == 0) & vb
            p2 = pb ** 2
            p2_ring = []
            ids_all = torch.arange(1, K + 1, device=p.device)
            for s in range(0, K, self.chunk):
                sup = self.ring_support(ib, ids_all[s:s + self.chunk], bg_valid)
                p2_ring.append((sup * p2[None]).sum((1, 2)))
            p2_ring = torch.cat(p2_ring)
            dice = (2 * p_in + self.eps) / (p2_in + p2_ring + area + self.eps)
            w = torch.where(area < TINY, self.w[0], torch.where(area < SMALL, self.w[1], self.w[2]))
            num = num + (w * (1 - dice)).sum()
            den = den + w.sum()
        B = p.shape[0]
        inst_term = num / den if n_inst_crops else p.new_zeros(())
        fp_term = torch.stack(fp_terms).mean() if fp_terms else p.new_zeros(())
        return (n_inst_crops * inst_term + len(fp_terms) * fp_term) / max(n_inst_crops + len(fp_terms), 1) \
            if B else p.new_zeros(())

    def global_dice(self, p, y, valid):
        v = valid.float()
        return 1 - (2 * (p * y * v).sum() + self.eps) / ((p * v).sum() + (y * v).sum() + self.eps)

    def forward(self, logits, mask, inst, nk):
        logits = logits[:, 0].float()
        mask = mask.long()
        valid, hn = mask != IGN, mask == HN
        y = (mask == FG).float()
        p = torch.sigmoid(logits)
        lf = self.focal(logits, y, valid, hn)
        li = self.instance_dice(p, inst, nk, valid)
        lg = self.global_dice(p, y, valid)
        total = self.lf * lf + self.li * li + self.lg * lg
        return total, dict(focal=lf.detach(), inst=li.detach(), gdice=lg.detach())


# ---------------------------------------------------------------- sliding window
def gaussian_window(tile, device, sigma_scale=1 / 8, floor=1e-3):
    t = torch.arange(tile, device=device, dtype=torch.float32) - (tile - 1) / 2
    g = torch.exp(-t ** 2 / (2 * (tile * sigma_scale) ** 2))
    w = g[:, None] * g[None, :]
    return (w / w.max()).clamp(min=floor)


def tile_starts(n, tile, stride):
    s = list(range(0, n - tile + 1, stride))
    if s[-1] != n - tile:
        s.append(n - tile)
    return s


@torch.no_grad()
def predict_page(model, x, tile, overlap=0.25, tile_batch=8):
    """x: (1, 3, H, W) normalised image. -> (H, W) float32 stain probability (cuda)."""
    assert tile % 16 == 0
    _, _, H, W = x.shape
    x = x.cuda(non_blocking=True)
    ph, pw = max(0, tile - H), max(0, tile - W)
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    Hp, Wp = x.shape[2:]
    stride = max(16, int(tile * (1 - overlap)))
    coords = [(y, xx) for y in tile_starts(Hp, tile, stride) for xx in tile_starts(Wp, tile, stride)]
    g = gaussian_window(tile, x.device)
    acc = torch.zeros(Hp, Wp, device=x.device)
    wsum = torch.zeros(Hp, Wp, device=x.device)
    for i in range(0, len(coords), tile_batch):
        cs = coords[i:i + tile_batch]
        xb = torch.cat([x[:, :, y:y + tile, xx:xx + tile] for y, xx in cs])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prob = torch.sigmoid(model(xb)[:, 0].float())
        for (y, xx), pr in zip(cs, prob):
            acc[y:y + tile, xx:xx + tile] += pr * g
            wsum[y:y + tile, xx:xx + tile] += g
    return (acc / wsum)[:H, :W]


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, loader, a, limit=None, timing=False):
    model.eval()
    meter, times = SegMeter(), []
    for i, (x, mask, name) in enumerate(loader):
        if limit is not None and i >= limit:
            break
        if timing:
            torch.cuda.synchronize(); t0 = time.time()
        prob = predict_page(model, x, a.crop, a.overlap, a.val_tile_batch_size)
        if timing:
            torch.cuda.synchronize(); times.append(time.time() - t0)
        meter.add((prob > 0.5).cpu().numpy(), mask[0].numpy(), name[0])
    model.train()
    res = meter.result()
    if timing and len(times) > 1:
        res["infer_s_per_image"] = float(np.mean(times[1:]))   # first image excluded (warm-up)
    return res, meter


# ---------------------------------------------------------------------- checkpoints
def save_best(model, out, info):
    d = f"{out}/best"
    os.makedirs(d, exist_ok=True)
    if model.mode == "lora":
        model.backbone.save_pretrained(f"{d}/adapter", save_embedding_layers=False)
    torch.save(model.head_state_dict(), f"{d}/head.pt")
    json.dump(info, open(f"{d}/info.json", "w"), indent=1)


def load_best(model, out):
    d = f"{out}/best"
    missing, unexpected = model.load_state_dict(torch.load(f"{d}/head.pt", map_location="cpu"), strict=False)
    assert not unexpected and not [k for k in missing if not k.startswith("backbone.")], (missing, unexpected)
    if model.mode == "lora":
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model.backbone, load_file(f"{d}/adapter/adapter_model.safetensors"))


def load_init(model, path):
    d = os.path.dirname(path) if path.endswith(".pt") else path
    missing, unexpected = model.load_state_dict(torch.load(f"{d}/head.pt", map_location="cpu"), strict=False)
    assert not unexpected and not [k for k in missing if not k.startswith("backbone.")], (missing, unexpected)
    if model.mode == "lora":
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model.backbone, load_file(f"{d}/adapter/adapter_model.safetensors"))


def save_last(model, opt, sched, step, best, out):
    sd = dict(step=step, best=best, head=model.head_state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
              rng=dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                       cuda=torch.cuda.get_rng_state()))
    if model.mode == "lora":
        from peft import get_peft_model_state_dict
        sd["lora"] = get_peft_model_state_dict(model.backbone)
    torch.save(sd, f"{out}/last.pt.tmp")
    os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")


def load_last(model, opt, sched, out):
    sd = torch.load(f"{out}/last.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(sd["head"], strict=False)
    if model.mode == "lora":
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model.backbone, sd["lora"])
    opt.load_state_dict(sd["opt"]); sched.load_state_dict(sd["sched"])
    random.setstate(sd["rng"]["py"]); np.random.set_state(sd["rng"]["np"])
    torch.set_rng_state(sd["rng"]["torch"]); torch.cuda.set_rng_state(sd["rng"]["cuda"])
    return sd["step"], sd["best"]


# ----------------------------------------------------------------------------- main
def build_optimizer(model, a):
    lp = [p for _, p in lora_params(model)]
    lp_ids = {id(p) for p in lp}
    hp = [p for p in model.parameters() if p.requires_grad and id(p) not in lp_ids]
    groups = [dict(params=hp, lr=a.lr_head, weight_decay=a.wd_head, name="head")]
    if lp:
        groups.append(dict(params=lp, lr=a.lr_lora, weight_decay=0.0, name="lora"))
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), fused=True)
    warm = max(1, int(a.warmup_frac * a.steps))

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, a.steps - warm))))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda), len(hp), len(lp)


def build_loss(a):
    return DropletCompositeLoss(gamma=a.focal_gamma, alpha=a.focal_alpha, hard_neg_weight=a.hard_neg_weight,
                                l_focal=a.l_focal, l_inst=a.l_inst, l_global=a.l_global, ring=a.inst_ring)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", required=True, help="output folder name under --runs")
    p.add_argument("--runs", default="runs")
    p.add_argument("--model", default="facebook/dinov3-vith16plus-pretrain-lvd1689m")
    p.add_argument("--mode", choices=["frozen", "lora"], default="lora")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")
    p.add_argument("--raw", default="data/raw/WACV2025-StainDoc/StainDoc")
    p.add_argument("--masks", default="data/derived/masks4", help="4-state masks (make_masks.py v2)")
    p.add_argument("--split_csv", default="data/meta/split.csv")
    p.add_argument("--exclude", default="data/meta/excluded_pairs.csv", help="mismatched pairs, dropped")
    p.add_argument("--img_tmpl", default="{raw}/{split}/input/{id}.jpg", help="image path template")
    p.add_argument("--init", default=None, help="best/ dir (or its head.pt) to initialise LoRA + head from; "
                   "ignored when resuming (--resume or existing last.pt)")
    p.add_argument("--crop", "--crop-size", dest="crop", type=int, default=768,
                   help="native-resolution train crop = val tile size (multiple of 16)")
    p.add_argument("--p_small", type=float, default=0.4)
    p.add_argument("--p_hn", type=float, default=0.3)
    p.add_argument("--jitter", type=int, default=64)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--steps", type=int, default=4000, help="optimizer steps")
    p.add_argument("--warmup_frac", type=float, default=0.05)
    p.add_argument("--lr_lora", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--wd_head", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--focal_alpha", type=float, default=0.25)
    p.add_argument("--hard_neg_weight", type=float, default=6.0)
    p.add_argument("--l_focal", type=float, default=1.0)
    p.add_argument("--l_inst", type=float, default=1.0)
    p.add_argument("--l_global", type=float, default=0.5)
    p.add_argument("--inst_ring", type=int, default=6)
    p.add_argument("--overlap", type=float, default=0.25, help="sliding-window tile overlap")
    p.add_argument("--val_tile_batch_size", "--val-tile-batch-size", dest="val_tile_batch_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--val_every", type=int, default=500, help="0 = no periodic eval")
    p.add_argument("--val_subset", "--val_limit", dest="val_subset", type=int, default=64, help="fixed val images used for periodic eval "
                   "(--val_limit is an alias)")
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--no_final_eval", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue from runs/<exp>/last.pt")
    a = p.parse_args(argv)
    assert a.crop % 16 == 0, "--crop must be a multiple of 16"
    return a


def setup_logging(out):
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(f"{out}/train.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt); log.addHandler(h)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)


def fmt_res(res):
    return " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in res.items())


def main(argv=None):
    a = parse_args(argv)
    out = f"{a.runs}/{a.exp}"
    os.makedirs(out, exist_ok=True)
    setup_logging(out)
    if os.path.exists(f"{out}/last.pt"):
        a.resume = True                          # crashed / restarted run: last.pt wins over --init
    if a.resume:
        assert os.path.exists(f"{out}/last.pt"), f"nothing to resume in {out}"
        saved = json.load(open(f"{out}/config.json"))
        diff = {k: (saved.get(k), v) for k, v in vars(a).items() if k != "resume" and saved.get(k) != v}
        if diff:
            log.info(f"WARNING config differs from saved run: {diff}")
    json.dump(vars(a), open(f"{out}/config.json", "w"), indent=1)
    log.info("args " + json.dumps(vars(a)))

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = SegModel(a).cuda()
    model.train()
    crit = build_loss(a)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_lora = sum(p.numel() for _, p in lora_params(model))
    log.info(f"model {a.model} mode={a.mode} levels={model.levels} prefix={model.n_prefix} "
             f"trainable={n_train/1e6:.2f}M (lora {n_lora/1e6:.2f}M, head {(n_train-n_lora)/1e6:.2f}M)")
    opt, sched, _, _ = build_optimizer(model, a)

    start, best = 0, dict(score=-1e9, step=0)
    if a.init and not a.resume:
        load_init(model, a.init)
        log.info(f"initialised LoRA + head from {a.init}")
    if a.resume:
        start, best = load_last(model, opt, sched, out)
        log.info(f"resumed at step {start}, best {best}")

    train_recs, val_recs = load_records(a, "train"), load_records(a, "val")
    log.info(f"train {len(train_recs)} / val {len(val_recs)} images, masks {a.masks}")
    assert train_recs and val_recs, "empty train or val set"
    sub = sorted(val_recs, key=lambda r: random.Random(f"{a.seed}{r['split']}{r['id']}").random())[:a.val_subset]
    per_step = a.batch * a.accum
    loader = DataLoader(StratifiedCrops(train_recs, a.crop, a.seed, a.p_small, a.p_hn, a.jitter),
                        batch_size=a.batch, sampler=StepSampler(start * per_step), num_workers=a.workers,
                        pin_memory=True, persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    vkw = dict(batch_size=1, num_workers=min(4, a.workers), pin_memory=True)
    it = iter(loader)

    torch.cuda.reset_peak_memory_stats()
    peak_train = 0.0                                  # training-only peak; eval peaks are excluded
    t_win, data_wait, losses, step_times = time.time(), 0.0, [], []
    for step in range(start, a.steps):
        t_step = time.time()
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            t0 = time.time()
            x, m, inst, nk = next(it)
            data_wait += time.time() - t0
            x, m, inst = x.cuda(non_blocking=True), m.cuda(non_blocking=True), inst.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss, parts = crit(logits, m, inst, nk)
            (loss / a.accum).backward()
            losses.append([loss.item()] + [parts[k].item() for k in ("focal", "inst", "gdice")] + [nk.float().mean().item()])
        gnorm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], a.clip)
        if not torch.isfinite(gnorm):
            log.info(f"step {step+1}: non-finite grad norm {gnorm}, stopping"); sys.exit(2)
        opt.step(); sched.step()
        step_times.append(time.time() - t_step)
        peak_train = max(peak_train, torch.cuda.max_memory_allocated() / 2**30)

        s = step + 1
        if s % a.log_every == 0 or s == a.steps:
            l = np.array(losses).mean(0)
            el = time.time() - t_win
            lrs = " ".join(f"lr_{g['name']}={g['lr']:.2e}" for g in opt.param_groups)
            log.info(f"step {s}/{a.steps} loss {l[0]:.4f} (focal {l[1]:.4f} inst {l[2]:.4f} gdice {l[3]:.4f}) "
                     f"K/crop {l[4]:.1f} gnorm {gnorm:.3f} {lrs} s/iter {el / len(step_times):.3f} "
                     f"data_wait {data_wait / el:.0%} peak_vram_train {peak_train:.2f}G")
            if not np.isfinite(l[0]):
                log.info("non-finite loss, stopping"); sys.exit(2)
            t_win, data_wait, losses, step_times = time.time(), 0.0, [], []
        if a.val_every and (s % a.val_every == 0 or s == a.steps):
            res, _ = evaluate(model, DataLoader(ValSet(sub), **vkw), a)
            log.info(f"val[{len(sub)}] step {s} " + fmt_res(res)
                     + f" peak_vram_eval {torch.cuda.max_memory_allocated() / 2**30:.2f}G")
            torch.cuda.reset_peak_memory_stats()
            if res["score"] > best["score"]:
                best = dict(score=res["score"], step=s)
                save_best(model, out, dict(step=s, val_subset=res))
                log.info(f"new best at step {s} (score {res['score']:.4f})")
        if s % a.save_every == 0 or s == a.steps:
            save_last(model, opt, sched, s, best, out)
        if a.val_every and s % a.val_every == 0 or s % a.save_every == 0:
            t_win, data_wait = time.time(), 0.0      # keep eval / checkpoint time out of s/iter

    if not a.val_every:                          # no periodic eval: final weights are "best"
        save_best(model, out, dict(step=a.steps))
    if a.no_final_eval:
        return
    load_best(model, out)
    torch.cuda.reset_peak_memory_stats()
    res, meter = evaluate(model, DataLoader(ValSet(val_recs), **vkw), a, timing=True)
    res.update(best_step=best["step"], trainable_params=n_train, lora_params=n_lora,
               peak_vram_train_gb=peak_train, peak_vram_infer_gb=torch.cuda.max_memory_allocated() / 2**30,
               train_s_per_iter=train_s_per_iter(out), effective_batch=per_step)
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=1)
    write_csv(f"{out}/per_image.csv", meter.per_image)
    write_csv(f"{out}/droplets.csv", meter.droplets)
    log.info("final full-val " + json.dumps(res))


def train_s_per_iter(out):
    """Median logged s/iter, skipping the first logged window (warm-up, cudnn autotune)."""
    vals = [float(l.split("s/iter ")[1].split()[0]) for l in open(f"{out}/train.log") if "s/iter " in l]
    return float(np.median(vals[1:] if len(vals) > 1 else vals)) if vals else float("nan")


if __name__ == "__main__":
    main()
