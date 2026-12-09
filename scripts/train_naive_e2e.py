"""Task 4: naive end-to-end vision baseline for droplet-source localisation.

Full spray-scene image -> backbone -> global average pool -> MLP -> source (X0, Y0, Z0) mm.

Pipeline
--------
1. Augment at FULL resolution with scripts/scene_augment.py (default_train_augment:
   droplet dropout p=0.5 -> random D4 -> random integer shift <= 200 px).  The module
   updates ``source_mm`` exactly; the page may become 2970x2100 after a 90 deg turn.
   ``--no-aug`` disables all augmentation (identity orientation only).
2. Letterbox to a square ``--img-size`` canvas (default 512): isotropic INTER_AREA resize so
   that the long page side (always 297 mm = 2970 px) fills the canvas, centred, constant
   grey (127) padding.  Every page has the same physical scale (0.1 mm/px), so the canvas
   scale is a constant ``img_size / 297`` canvas-px per mm for every scene and orientation.
   ``--use-dye-channel`` appends D_dye = clip((R - 0.5(G+B))/255, 0, 1) (computed on the
   resized RGB; NOTE the sign: red dye -> positive; the spec's 0.5(G+B) - R is ~0 for red
   dye, the corrected sign was approved) and the timm stem is built with in_chans=4.
3. Regression target (page-centred frame)::

       t = ((X0 - W_mm/2) / S, (Y0 - H_mm/2) / S, Z0),   S = 297 mm (long page side)

   with W_mm, H_mm the CURRENT (post-augmentation, possibly rotated) page size.  Why:
   * The letterbox centres the page on the canvas, so the page centre is the canvas centre
     and ``t_xy`` is simply the source position in canvas units (canvas spans [-0.5, 0.5]
     along both axes; +y is up).  The image->target map is therefore the same function
     for portrait and landscape pages, i.e. the target transforms exactly like the image
     content under D4 (rotation/flip about the canvas centre) and under shifts (content and
     source move together, page centre stays put).  A bottom-left-origin target would
     instead jump by W or H whenever D4 moves the origin corner, which a translation-
     equivariant CNN + GAP cannot see in the pixels.
   * S is a constant (not per-image), so 1 unit is the same physical length for all images.
   Then the three components are standardised with TRAIN-fold statistics: X and Y share
   one mean/std pair (isotropic; with D4 augmentation the D4-orbit mean is exactly 0 and
   the shared std is sqrt(mean(u^2+v^2)/2), so the normalisation commutes with D4); Z gets
   its own mean/std.  At evaluation (identity orientation, no shift, W=210, H=297) the
   prediction is de-standardised and decoded with the exact inverse:
   X0 = S*t_x + W/2, Y0 = S*t_y + H/2, Z0 = t_z.
4. Backbones: ``convnext_small`` (timm, ImageNet-22k->1k pretrained) or ``dinov3_lora``
   (HF DINOv3 ViT, bf16, sdpa, peft LoRA r16/a32 on q/k/v/o_proj, mean-pooled patch tokens).
   Head: GAP -> LayerNorm -> Dropout(0.2) -> Linear -> GELU -> Linear -> 3.
5. Training: bf16 autocast, AdamW (backbone 1e-4, head 1e-3, wd 0.05 on weight matrices),
   linear warmup + cosine, grad clip 1.0, SmoothL1 on standardised targets.  Validation
   every ``--eval-every`` epochs; both the best-val-E3D checkpoint and the final-epoch model
   are kept and reported.  NOTE: the val fold is also the test fold of the 5-fold CV, so
   "best" numbers are optimistically biased (checkpoint selected on the test data);
   "final" numbers are the unbiased ones.

Outputs: runs/naive_e2e/<run>/ (config.json, fold<k>_{best,final}.pt, history_fold<k>.json),
results/naive_e2e/<run>/ (predictions.csv, summary.json, summary.md),
logs/train_naive_e2e_<run>.log.

Usage:
  python scripts/train_naive_e2e.py --selftest
  python scripts/train_naive_e2e.py --run-name smoke --folds 0 --epochs 2
  python scripts/train_naive_e2e.py --run-name cnxs_rgb_aug --folds all
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from scene_augment import (D4, Compose, RandomShiftPad, default_train_augment,  # noqa: E402
                           load_scene, mm_to_px, page_size_mm)

S_MM = 297.0                     # long page side; canvas spans S_MM in both directions
PAD_VALUE = 127
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)
DYE_MEAN, DYE_STD = 0.05, 0.15   # fixed affine normalisation of the optional dye channel
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
log = logging.getLogger("naive_e2e")


# ----------------------------------------------------------------------------
# geometry: letterbox + target encoding
# ----------------------------------------------------------------------------
def letterbox(img, size, dye=False):
    """(H,W,3) uint8 page -> (size,size,C) uint8 canvas (C=3, or 4 with the dye channel)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), PAD_VALUE, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    if dye:
        f = out.astype(np.float32)
        d = np.clip((f[..., 0] - 0.5 * (f[..., 1] + f[..., 2])) / 255.0, 0, 1)
        out = np.concatenate([out, np.rint(d * 255).astype(np.uint8)[..., None]], -1)
    return out


def encode_target(src_mm, w_mm, h_mm):
    return np.array([(src_mm[0] - w_mm / 2) / S_MM, (src_mm[1] - h_mm / 2) / S_MM, src_mm[2]],
                    np.float64)


def decode_target(t, w_mm, h_mm):
    t = np.asarray(t, np.float64)
    return np.stack([t[..., 0] * S_MM + w_mm / 2, t[..., 1] * S_MM + h_mm / 2, t[..., 2]], -1)


class TargetNorm:
    """Standardisation of encoded targets; XY share one mean/std, Z separate."""

    def __init__(self, mu, sd):
        self.mu, self.sd = np.asarray(mu, np.float64), np.asarray(sd, np.float64)

    @classmethod
    def fit(cls, t, d4_symmetric):
        t = np.asarray(t, np.float64)
        uv = t[:, :2]
        if d4_symmetric:      # D4 orbit of centred coords: mean 0, isotropic second moment
            mxy = np.zeros(2)
        else:
            mxy = uv.mean(0)
        sxy = math.sqrt(((uv - mxy) ** 2).sum(1).mean() / 2)
        return cls([mxy[0], mxy[1], t[:, 2].mean()], [sxy, sxy, t[:, 2].std()])

    def fwd(self, t):
        return (t - self.mu) / self.sd

    def inv(self, z):
        return z * self.sd + self.mu

    def to_dict(self):
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist()}


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_all_scenes(indices, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return dict(zip(indices, ex.map(load_scene, indices)))


class TrainDS(Dataset):
    def __init__(self, scenes, idx, aug, size, dye):
        self.scenes, self.idx, self.aug, self.size, self.dye = scenes, list(idx), aug, size, dye
        self.rng = None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self.rng is None:   # one generator per worker process (seeded by torch per worker)
            self.rng = np.random.default_rng(torch.initial_seed() % (2 ** 63))
        s = self.scenes[self.idx[i]]
        if self.aug is not None:
            s = self.aug(s, self.rng)
        w_mm, h_mm = page_size_mm(s)
        img = letterbox(s["image"], self.size, self.dye)
        t = encode_target(s["source_mm"], w_mm, h_mm)
        return torch.from_numpy(img).permute(2, 0, 1).contiguous(), torch.from_numpy(t).float()


def worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def to_input(x_u8, dye):
    """uint8 (B,C,H,W) on GPU -> normalised float."""
    x = x_u8.float() / 255.0
    mean = list(IMNET_MEAN) + ([DYE_MEAN] if dye else [])
    std = list(IMNET_STD) + ([DYE_STD] if dye else [])
    m = torch.tensor(mean, device=x.device).view(1, -1, 1, 1)
    sd = torch.tensor(std, device=x.device).view(1, -1, 1, 1)
    return (x - m) / sd


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class NaiveNet(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.kind = a.backbone
        in_ch = 4 if a.use_dye_channel else 3
        if a.backbone == "convnext_small":
            import timm
            self.bb = timm.create_model(a.timm_model, pretrained=True, num_classes=0, in_chans=in_ch,
                                        drop_path_rate=a.drop_path)
            C = self.bb.num_features
        elif a.backbone == "dinov3_lora":
            if in_ch != 3:
                raise ValueError("dye channel only supported for timm backbones")
            from transformers import AutoModel
            from peft import LoraConfig, get_peft_model
            bb = AutoModel.from_pretrained(a.dinov3_model, dtype=torch.bfloat16, attn_implementation="sdpa")
            cfg = bb.config
            self.n_prefix = 1 + cfg.num_register_tokens
            C = cfg.hidden_size
            for p in bb.parameters():
                p.requires_grad_(False)
            bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            bb = get_peft_model(bb, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                               target_modules=LORA_TARGETS))
            for n, p in bb.named_parameters():   # train LoRA weights in fp32
                if p.requires_grad:
                    p.data = p.data.float()
            self.bb = bb
        else:
            raise ValueError(a.backbone)
        self.head = nn.Sequential(nn.LayerNorm(C), nn.Dropout(0.2), nn.Linear(C, a.hidden),
                                  nn.GELU(), nn.Linear(a.hidden, 3))

    def features(self, x):
        if self.kind == "convnext_small":
            return self.bb.forward_features(x).mean((-2, -1))
        h = self.bb(pixel_values=x.to(torch.bfloat16)).last_hidden_state
        return h[:, self.n_prefix:].mean(1)

    def forward(self, x):
        return self.head(self.features(x).float())

    def param_groups(self, a):
        bb_dec, bb_nodec, hd_dec, hd_nodec = [], [], [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            dec = p.ndim >= 2
            if n.startswith("head."):
                (hd_dec if dec else hd_nodec).append(p)
            else:
                (bb_dec if dec else bb_nodec).append(p)
        return [{"params": bb_dec, "lr": a.lr_backbone, "weight_decay": a.wd},
                {"params": bb_nodec, "lr": a.lr_backbone, "weight_decay": 0.0},
                {"params": hd_dec, "lr": a.lr_head, "weight_decay": a.wd},
                {"params": hd_nodec, "lr": a.lr_head, "weight_decay": 0.0}]

    def trainable_state_dict(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        if self.kind == "convnext_small":
            return self.state_dict()
        return {k: v for k, v in self.state_dict().items() if k in names or k.startswith("head.")}


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def err_stats(pred, gt):
    pred, gt = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    exy = np.linalg.norm(pred[:, :2] - gt[:, :2], axis=1)
    ez = np.abs(pred[:, 2] - gt[:, 2])
    e3 = np.linalg.norm(pred - gt, axis=1)
    out = {"n": int(len(gt))}
    for k, e in (("E_XY", exy), ("E_Z", ez), ("E_3D", e3)):
        out[k] = {"mean": float(e.mean()), "std": float(e.std()), "median": float(np.median(e))}
    out["Z_bias"] = float((pred[:, 2] - gt[:, 2]).mean())
    return out


@torch.no_grad()
def predict(model, x_val_u8, tnorm, dye, bs=8):
    model.eval()
    outs = []
    for i in range(0, len(x_val_u8), bs):
        x = to_input(x_val_u8[i:i + bs].cuda(non_blocking=True), dye)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(x)
        outs.append(z.float().cpu().numpy())
    z = np.concatenate(outs)
    return decode_target(tnorm.inv(z), 210.0, 297.0)


@torch.no_grad()
def measure_latency(model, images, size, dye, n_warm=10, n_iter=50):
    """batch-1 latency incl. letterbox of a pre-loaded full-res image, H2D, normalise, forward."""
    model.eval()
    tot, gpu = [], []
    for i in range(n_warm + n_iter):
        img = images[i % len(images)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lb = letterbox(img, size, dye)
        t1 = time.perf_counter()
        x = to_input(torch.from_numpy(lb).permute(2, 0, 1)[None].cuda(), dye)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(x)
        z = z.float().cpu()
        t2 = time.perf_counter()
        if i >= n_warm:
            tot.append((t2 - t0) * 1e3)
            gpu.append((t2 - t1) * 1e3)
    return {"total_ms_mean": float(np.mean(tot)), "total_ms_median": float(np.median(tot)),
            "model_ms_mean": float(np.mean(gpu)), "model_ms_median": float(np.median(gpu)),
            "n_iter": n_iter}


# ----------------------------------------------------------------------------
# self test: target encode/decode vs. image content under D4 + shift
# ----------------------------------------------------------------------------
def selftest(size=512, n_trials=40):
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(n_trials):
        s = load_scene(int(rng.integers(96)))
        d = s["drops"]
        j = int(np.flatnonzero(d["candidate"])[rng.integers(d["candidate"].sum())])
        P = d["center_mm"][j]
        uv = mm_to_px(P, s["image"].shape[0])
        c, r = int(uv[0]), int(uv[1])
        img = np.zeros_like(s["image"])          # synthetic image: a single 9x9 blob at P
        img[max(r - 4, 0):r + 5, max(c - 4, 0):c + 5] = 255
        s = dict(s, image=img)
        s["source_mm"] = np.array([c + 0.5, s["image"].shape[0] - (r + 0.5), 0.0]) / 10.0
        s["source_mm"][2] = 150.0
        k = int(rng.integers(8))
        sh = (int(rng.integers(-200, 201)), int(rng.integers(-200, 201)))
        o = Compose([D4(k), RandomShiftPad(shift=sh)])(s, rng)
        w_mm, h_mm = page_size_mm(o)
        t = encode_target(o["source_mm"], w_mm, h_mm)
        # 1) decode(encode) identity
        assert np.allclose(decode_target(t, w_mm, h_mm), o["source_mm"], atol=1e-9)
        # 2) norm fwd/inv identity
        tn = TargetNorm([0.1, -0.2, 180.0], [0.3, 0.3, 50.0])
        assert np.allclose(tn.inv(tn.fwd(t)), t, atol=1e-9)
        # 3) target <-> canvas location of the blob
        lb = letterbox(o["image"], size)[..., 0].astype(np.float64)
        lb -= letterbox(np.zeros_like(o["image"]), size)[..., 0]   # remove the grey padding
        ys, xs = np.nonzero(lb > 0)
        if len(ys) == 0:
            continue
        wgt = lb[ys, xs]
        cx, cy = (xs * wgt).sum() / wgt.sum() + 0.5, (ys * wgt).sum() / wgt.sum() + 0.5
        ex, ey = size / 2 + t[0] * size, size / 2 - t[1] * size
        err = math.hypot(cx - ex, cy - ey)
        worst = max(worst, err)
        assert err < 1.0, (trial, k, sh, (cx, cy), (ex, ey))
    print(f"selftest OK: {n_trials} D4+shift trials, encode/decode identity exact, "
          f"blob-vs-target canvas error max {worst:.3f} canvas px (= {worst * S_MM / size:.2f} mm)")


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def run_fold(a, fold, splits, scenes, gt_all, run_dir):
    tr_idx = splits["folds"][str(fold)]["train"]
    va_idx = splits["folds"][str(fold)]["val"]
    torch.manual_seed(a.seed * 100 + fold)
    np.random.seed(a.seed * 100 + fold)
    aug = None if a.no_aug else default_train_augment()
    t_train = np.stack([encode_target(gt_all[i], 210.0, 297.0) for i in tr_idx])
    tnorm = TargetNorm.fit(t_train, d4_symmetric=not a.no_aug)
    log.info(f"[fold {fold}] train {len(tr_idx)} val {len(va_idx)} target norm {tnorm.to_dict()}")

    ds = TrainDS(scenes, tr_idx, aug, a.img_size, a.use_dye_channel)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers,
                    persistent_workers=a.workers > 0, pin_memory=True, worker_init_fn=worker_init,
                    prefetch_factor=4 if a.workers > 0 else None)
    x_val = torch.stack([torch.from_numpy(letterbox(scenes[i]["image"], a.img_size, a.use_dye_channel))
                         .permute(2, 0, 1) for i in va_idx])
    gt_val = np.stack([gt_all[i] for i in va_idx])

    model = NaiveNet(a).cuda()
    opt = torch.optim.AdamW(model.param_groups(a), betas=(0.9, 0.999))
    steps_ep = len(dl)
    total = steps_ep * a.epochs
    warm = max(1, int(round(a.warmup_frac * total)))

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    mu = torch.tensor(tnorm.mu, dtype=torch.float32, device="cuda")
    sd = torch.tensor(tnorm.sd, dtype=torch.float32, device="cuda")
    hist, best, best_ep = [], float("inf"), -1
    best_path, final_path = run_dir / f"fold{fold}_best.pt", run_dir / f"fold{fold}_final.pt"
    t_fold = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        tl, n, t_wait = 0.0, 0, 0.0
        tw = time.time()
        for x, t in dl:
            t_wait += time.time() - tw
            x = to_input(x.cuda(non_blocking=True), a.use_dye_channel)
            z = (t.cuda(non_blocking=True) - mu) / sd
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            loss = F.smooth_l1_loss(out.float(), z, beta=a.smoothl1_beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            sched.step()
            tl += loss.item() * len(x)
            n += len(x)
            tw = time.time()
        rec = {"epoch": ep, "train_loss": tl / n, "epoch_s": time.time() - t0, "data_wait_s": t_wait,
               "lr_backbone": opt.param_groups[0]["lr"]}
        if ep % a.eval_every == 0 or ep == a.epochs or ep == 1:
            pred = predict(model, x_val, tnorm, a.use_dye_channel)
            m = err_stats(pred, gt_val)
            rec.update({"val_E_XY": m["E_XY"]["mean"], "val_E_Z": m["E_Z"]["mean"],
                        "val_E_3D": m["E_3D"]["mean"], "val_Z_bias": m["Z_bias"]})
            if m["E_3D"]["mean"] < best:
                best, best_ep = m["E_3D"]["mean"], ep
                torch.save({"model": model.trainable_state_dict(), "epoch": ep, "tnorm": tnorm.to_dict(),
                            "args": vars(a), "fold": fold}, best_path)
            log.info(f"[fold {fold}] ep {ep:3d} loss {rec['train_loss']:.4f} | val E_XY {m['E_XY']['mean']:.1f} "
                     f"E_Z {m['E_Z']['mean']:.1f} E_3D {m['E_3D']['mean']:.1f} bias_z {m['Z_bias']:+.1f} | "
                     f"{rec['epoch_s']:.1f}s (wait {t_wait:.1f}s) best {best:.1f}@{best_ep}")
        hist.append(rec)
    train_time = time.time() - t_fold
    torch.save({"model": model.trainable_state_dict(), "epoch": a.epochs, "tnorm": tnorm.to_dict(),
                "args": vars(a), "fold": fold}, final_path)
    pred_final = predict(model, x_val, tnorm, a.use_dye_channel)
    lat = measure_latency(model, [scenes[i]["image"] for i in va_idx], a.img_size, a.use_dye_channel)
    ck = torch.load(best_path, map_location="cuda", weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    pred_best = predict(model, x_val, tnorm, a.use_dye_channel)
    pred_mean = np.repeat(np.mean([gt_all[i] for i in tr_idx], 0)[None], len(va_idx), 0)
    (run_dir / f"history_fold{fold}.json").write_text(json.dumps(hist, indent=1))
    res = {"fold": fold, "val_idx": va_idx, "gt": gt_val, "best": pred_best, "final": pred_final,
           "train_mean": pred_mean, "best_epoch": best_ep, "train_time_s": train_time, "latency": lat,
           "s_per_epoch": float(np.mean([h["epoch_s"] for h in hist]))}
    log.info(f"[fold {fold}] done in {train_time / 60:.1f} min; best ep {best_ep}; "
             f"final {err_stats(pred_final, gt_val)['E_3D']['mean']:.1f} best {err_stats(pred_best, gt_val)['E_3D']['mean']:.1f} "
             f"mean-pred {err_stats(pred_mean, gt_val)['E_3D']['mean']:.1f} mm E_3D; latency {lat}")
    del model, opt, dl
    torch.cuda.empty_cache()
    return res


def write_outputs(a, results, res_dir, wall_s):
    rows = []
    for r in results:
        for kind in ("best", "final", "train_mean"):
            for si, p, g in zip(r["val_idx"], r[kind], r["gt"]):
                rows.append({"fold": r["fold"], "scene_index": si, "model": kind,
                             "pred_x_mm": p[0], "pred_y_mm": p[1], "pred_z_mm": p[2],
                             "gt_x_mm": g[0], "gt_y_mm": g[1], "gt_z_mm": g[2]})
    with open(res_dir / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = {"run_name": a.run_name, "config": vars(a), "wall_time_s": wall_s, "per_fold": {}, "pooled": {},
            "note": "val fold == test fold: 'best' (checkpoint selected on val E_3D) is optimistically "
                    "biased; 'final' (last epoch) is the unbiased estimate. 'train_mean' predicts the "
                    "train-fold mean source for every scene."}
    for kind in ("best", "final", "train_mean"):
        summ["pooled"][kind] = err_stats(np.concatenate([r[kind] for r in results]),
                                         np.concatenate([r["gt"] for r in results]))
    for r in results:
        summ["per_fold"][str(r["fold"])] = {k: err_stats(r[k], r["gt"]) for k in ("best", "final", "train_mean")}
        summ["per_fold"][str(r["fold"])].update(best_epoch=r["best_epoch"], train_time_s=r["train_time_s"],
                                                s_per_epoch=r["s_per_epoch"], latency=r["latency"])
    lat_tot = [r["latency"]["total_ms_mean"] for r in results]
    summ["latency_ms"] = {"total_mean": float(np.mean(lat_tot)),
                          "total_median": float(np.median([r["latency"]["total_ms_median"] for r in results])),
                          "model_only_mean": float(np.mean([r["latency"]["model_ms_mean"] for r in results])),
                          "model_only_median": float(np.median([r["latency"]["model_ms_median"] for r in results]))}
    (res_dir / "summary.json").write_text(json.dumps(summ, indent=1))

    def line(name, m):
        return (f"| {name} | {m['n']} | {m['E_XY']['mean']:.1f} ± {m['E_XY']['std']:.1f} ({m['E_XY']['median']:.1f}) | "
                f"{m['E_Z']['mean']:.1f} ± {m['E_Z']['std']:.1f} ({m['E_Z']['median']:.1f}) | "
                f"{m['E_3D']['mean']:.1f} ± {m['E_3D']['std']:.1f} ({m['E_3D']['median']:.1f}) | {m['Z_bias']:+.1f} |")
    hdr = ("| model | n | E_XY mean ± std (median) | E_Z | E_3D | Z bias |\n"
           "|---|---|---|---|---|---|")
    md = [f"# Naive end-to-end baseline: {a.run_name}", "",
          f"backbone `{a.backbone}` ({a.timm_model if a.backbone == 'convnext_small' else a.dinov3_model}), "
          f"img {a.img_size}, aug {'off' if a.no_aug else 'default_train_augment'}, dye {a.use_dye_channel}, "
          f"epochs {a.epochs}, bs {a.batch_size}, seed {a.seed}. Wall time {wall_s / 60:.1f} min.", "",
          "All errors in mm. 'best' = best-val-E_3D checkpoint (val fold is the test fold -> optimistically "
          "biased); 'final' = last epoch (unbiased); 'train_mean' = predict train-fold mean source.", "",
          "## Pooled over all val scenes", "", hdr]
    for kind in ("best", "final", "train_mean"):
        md.append(line(kind, summ["pooled"][kind]))
    md += ["", "## Per fold", "", "| fold | model | n | E_XY | E_Z | E_3D | Z bias |", "|---|---|---|---|---|---|---|"]
    for r in results:
        for kind in ("best", "final", "train_mean"):
            md.append(f"| {r['fold']} " + line(kind, summ["per_fold"][str(r['fold'])][kind]))
    md += ["", "Best epochs: " + ", ".join(f"fold {r['fold']}: {r['best_epoch']}" for r in results),
           "", f"Latency (batch 1, GPU, incl. letterbox of a pre-loaded full-res image): "
           f"mean {summ['latency_ms']['total_mean']:.1f} ms, median {summ['latency_ms']['total_median']:.1f} ms "
           f"(model+H2D only: mean {summ['latency_ms']['model_only_mean']:.1f}, median "
           f"{summ['latency_ms']['model_only_median']:.1f} ms).",
           f"Mean s/epoch: {np.mean([r['s_per_epoch'] for r in results]):.1f}."]
    (res_dir / "summary.md").write_text("\n".join(md) + "\n")
    return summ


def default_dinov3():
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    pref = "facebook/dinov3-vits16-pretrain-lvd1689m"
    if (hub / ("models--" + pref.replace("/", "--"))).exists():
        return pref
    for name in ("vits16plus", "vitb16", "vitl16", "vith16plus"):
        cand = f"facebook/dinov3-{name}-pretrain-lvd1689m"
        if (hub / ("models--" + cand.replace("/", "--"))).exists():
            return cand
    return pref


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", default="cnxs_rgb_aug")
    p.add_argument("--backbone", default="convnext_small", choices=["convnext_small", "dinov3_lora"])
    p.add_argument("--timm-model", default="convnext_small.fb_in22k_ft_in1k")
    p.add_argument("--dinov3-model", default=None)
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--use-dye-channel", action="store_true")
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--folds", default="all")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--min-lr-ratio", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--smoothl1-beta", type=float, default=1.0)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--eval-every", type=int, default=3)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--check-step", action="store_true",
                   help="build the model, run one forward/backward on one train batch, report, exit")
    a = p.parse_args()
    cv2.setNumThreads(1)   # a cv2 thread pool in the parent deadlocks forked DataLoader workers
    if a.dinov3_model is None:
        a.dinov3_model = default_dinov3()
    if a.selftest:
        selftest(a.img_size)
        return

    run_dir = REPO / "runs/naive_e2e" / a.run_name
    res_dir = REPO / "results/naive_e2e" / a.run_name
    for d in (run_dir, res_dir, REPO / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(REPO / f"logs/train_naive_e2e_{a.run_name}.log"),
                                  logging.StreamHandler(sys.stdout)])
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)
    splits = json.loads((REPO / "data/meta/splits_5fold.json").read_text())
    folds = list(range(splits["n_folds"])) if a.folds == "all" else [int(f) for f in a.folds.split(",")]
    with open(REPO / "data/meta/scenes_canonical.csv") as f:
        gt_all = {int(r["scene_index"]): np.array([float(r["source_x_mm"]), float(r["source_y_mm"]),
                                                   float(r["source_z_mm"])]) for r in csv.DictReader(f)}

    if a.check_step:
        tr = splits["folds"][str(folds[0])]["train"][:a.batch_size]
        scenes = load_all_scenes(tr)
        ds = TrainDS(scenes, tr, None if a.no_aug else default_train_augment(), a.img_size, a.use_dye_channel)
        xb = torch.stack([ds[i][0] for i in range(len(tr))])
        tb = torch.stack([ds[i][1] for i in range(len(tr))])
        model = NaiveNet(a).cuda()
        ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tn = TargetNorm.fit(tb.numpy(), True)
        z = torch.tensor(tn.fwd(tb.numpy()), dtype=torch.float32).cuda()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(to_input(xb.cuda(), a.use_dye_channel))
        loss = F.smooth_l1_loss(out.float(), z)
        loss.backward()
        torch.cuda.synchronize()
        gn = sum(float(p.grad.float().norm() ** 2) for p in model.parameters() if p.grad is not None) ** 0.5
        nlora = sum(1 for n, p in model.named_parameters() if p.grad is not None and "lora_" in n)
        log.info(f"check-step {a.backbone} ({a.dinov3_model if a.backbone == 'dinov3_lora' else a.timm_model}): "
                 f"out {tuple(out.shape)} loss {loss.item():.4f} grad-norm {gn:.3f} trainable {ntr / 1e6:.2f}M "
                 f"lora-tensors-with-grad {nlora} peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB "
                 f"time {time.time() - t0:.2f}s")
        return

    (run_dir / "config.json").write_text(json.dumps(vars(a), indent=1))
    log.info(f"config {vars(a)}")
    need = sorted({i for f in folds for k in ("train", "val") for i in splits["folds"][str(f)][k]})
    t0 = time.time()
    scenes = load_all_scenes(need)
    log.info(f"loaded {len(scenes)} scenes in {time.time() - t0:.1f}s")
    wall0 = time.time()
    results = [run_fold(a, f, splits, scenes, gt_all, run_dir) for f in folds]
    summ = write_outputs(a, results, res_dir, time.time() - wall0)
    for kind in ("best", "final", "train_mean"):
        m = summ["pooled"][kind]
        log.info(f"POOLED {kind:10s} E_XY {m['E_XY']['mean']:.1f} E_Z {m['E_Z']['mean']:.1f} "
                 f"E_3D {m['E_3D']['mean']:.1f} (median {m['E_3D']['median']:.1f}) Z_bias {m['Z_bias']:+.1f}")
    log.info(f"latency {summ['latency_ms']}; outputs in {res_dir}")


if __name__ == "__main__":
    main()
