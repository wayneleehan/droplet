"""Stain segmentation: DINOv3 ViT (frozen or LoRA) + shallow CNN edge branch.

Architecture
  backbone  DINOv3 ViT (--model), BF16, sdpa. Hidden states at 4 equally spaced depths
            (L*1/4 .. L*4/4; hidden_states[0] is the embedding), prefix (1 + register) tokens
            dropped, per-level LayerNorm, reshaped to (B, D, H/16, W/16), concat, 1x1 -> 256.
  cnn       image -> 1/2 (32ch) -> 1/4 (64ch), GroupNorm.
  fusion    ViT up to 1/4 ++ cnn1/4 -> convs -> up to 1/2 ++ cnn1/2 -> convs -> 1x1 -> up to full.
  --no_cnn  ViT 256-d features -> 1x1 -> bilinear to full (ablation).
  --mode frozen: backbone under torch.no_grad, only the head trains.
  --mode lora:   LoRA r16/a32/drop0.05 on q/k/v/o_proj, grad checkpointing (use_reentrant=False).

Data  data/meta/split.csv (set=train|val), stained images from raw/, pseudo masks from
      data/derived/masks/thr<T>/. Train aug: isotropic scale 0.75-1.25, random square crop
      (--crop, multiple of 16), h/v flip, rot90, brightness/contrast. Never anisotropic.
      Val: full image, padded to a multiple of 16, no resizing, prediction cropped back.
      --ignore_border px at the image edge are excluded from loss and metrics (make_masks
      zeroes that band, so its labels are not real).

Train BCE + Dice, AdamW (LoRA lr 1e-4 wd 0; head lr 1e-3 wd 1e-4), linear warmup + cosine,
      clip 1.0, gradient accumulation (--batch x --accum = effective batch). Budget in
      optimizer steps (--steps). Periodic eval on a fixed val subset picks the best
      checkpoint; at the end the best checkpoint is evaluated on the full val set.

Out   runs/<exp>/ config.json, train.log, last.pt (resume), best/{adapter/, head.pt},
      metrics.json, per_image.csv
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
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_metrics_v1 import SegMeter  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
log = logging.getLogger("train")


# ----------------------------------------------------------------------------- data
def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    assert img is not None, path
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert m is not None, path
    return m > 127


def border_valid(h, w, b):
    v = np.ones((h, w), bool)
    if b:
        v[:b] = v[-b:] = False; v[:, :b] = v[:, -b:] = False
    return v


def to_tensor(img):
    return torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


def load_records(a, which):
    rows = [r for r in csv.DictReader(open(a.split_csv)) if r["set"] == which]
    return [dict(split=r["split"], id=r["id"],
                 img=f"{a.raw}/{r['split']}/input/{r['id']}.jpg",
                 mask=f"{a.masks}/thr{a.thr}/{r['split']}/{r['id']}.png") for r in rows]


class TrainStream(IterableDataset):
    """Endless stream of augmented crops. RNG = (seed, start_step, worker id), so a resumed
    run continues with a fresh but deterministic stream."""

    def __init__(self, recs, crop, ignore_border, seed, start_step):
        self.recs, self.crop, self.ib, self.seed, self.start = recs, crop, ignore_border, seed, start_step

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi else 0
        cv2.setNumThreads(1)
        rng = np.random.default_rng([self.seed, self.start, wid])
        while True:
            yield self.sample(self.recs[rng.integers(len(self.recs))], rng)

    def sample(self, r, rng):
        img, mask = read_rgb(r["img"]), read_mask(r["mask"])
        h, w = mask.shape
        valid = border_valid(h, w, self.ib)
        c = self.crop
        s = rng.uniform(0.75, 1.25)                 # isotropic: one factor for both axes
        src = int(round(c / s))
        ph, pw = max(0, src - h), max(0, src - w)
        if ph or pw:                                # image smaller than the source window
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
            mask = np.pad(mask, ((0, ph), (0, pw))); valid = np.pad(valid, ((0, ph), (0, pw)))
            h, w = mask.shape
        y0, x0 = rng.integers(0, h - src + 1), rng.integers(0, w - src + 1)
        sl = (slice(y0, y0 + src), slice(x0, x0 + src))
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        img = cv2.resize(img[sl], (c, c), interpolation=interp)
        mask = cv2.resize(mask[sl].astype(np.uint8), (c, c), interpolation=cv2.INTER_NEAREST)
        valid = cv2.resize(valid[sl].astype(np.uint8), (c, c), interpolation=cv2.INTER_NEAREST)
        if rng.random() < 0.5:
            img, mask, valid = img[:, ::-1], mask[:, ::-1], valid[:, ::-1]
        if rng.random() < 0.5:
            img, mask, valid = img[::-1], mask[::-1], valid[::-1]
        k = int(rng.integers(4))
        img, mask, valid = np.rot90(img, k), np.rot90(mask, k), np.rot90(valid, k)
        con, bri = rng.uniform(0.8, 1.2), rng.uniform(-0.1, 0.1) * 255
        f = img.astype(np.float32)
        f = np.clip((f - f.mean()) * con + f.mean() + bri, 0, 255)
        return to_tensor(f), torch.from_numpy(mask.astype(np.float32).copy()), \
            torch.from_numpy(valid.astype(np.float32).copy())


class ValSet(Dataset):
    def __init__(self, recs, ps, ignore_border):
        self.recs, self.ps, self.ib = recs, ps, ignore_border

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        img, mask = read_rgb(r["img"]), read_mask(r["mask"])
        h, w = mask.shape
        img = cv2.copyMakeBorder(img, 0, -h % self.ps, 0, -w % self.ps, cv2.BORDER_REPLICATE)
        return to_tensor(img), mask, border_valid(h, w, self.ib), f"{r['split']}/{r['id']}"


# ---------------------------------------------------------------------------- model
def conv_gn(cin, cout, stride=1, groups=8):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.GroupNorm(groups, cout),
                         nn.ReLU(inplace=True))


class SegModel(nn.Module):
    def __init__(self, a):
        super().__init__()
        from transformers import AutoModel
        bb = AutoModel.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa")
        cfg = bb.config
        self.mode, self.no_cnn, self.ps = a.mode, a.no_cnn, cfg.patch_size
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
        if a.no_cnn:
            self.out = nn.Conv2d(256, 1, 1)
        else:
            self.cnn2 = nn.Sequential(conv_gn(3, 32, 2), conv_gn(32, 32))
            self.cnn4 = nn.Sequential(conv_gn(32, 64, 2), conv_gn(64, 64))
            self.fuse4 = nn.Sequential(conv_gn(256 + 64, 128), conv_gn(128, 128))
            self.fuse2 = nn.Sequential(conv_gn(128 + 32, 64), conv_gn(64, 64))
            self.out = nn.Conv2d(64, 1, 1)

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "frozen":
            self.backbone.eval()
        return self

    def head_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("backbone.")}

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
        f = self.vit_features(x)
        if self.no_cnn:
            return F.interpolate(self.out(f), size=(H, W), mode="bilinear", align_corners=False)
        c2 = self.cnn2(x)
        c4 = self.cnn4(c2)
        f = F.interpolate(f, size=c4.shape[2:], mode="bilinear", align_corners=False)
        f = self.fuse4(torch.cat([f, c4], 1))
        f = F.interpolate(f, size=c2.shape[2:], mode="bilinear", align_corners=False)
        f = self.fuse2(torch.cat([f, c2], 1))
        return F.interpolate(self.out(f), size=(H, W), mode="bilinear", align_corners=False)


def lora_params(model):
    return [(n, p) for n, p in model.backbone.named_parameters() if p.requires_grad and "lora_" in n]


# ----------------------------------------------------------------------------- loss
def seg_loss(logits, target, valid, eps=1.0):
    logits = logits[:, 0].float()
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    t = target * valid
    dice = 1 - (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)
    return bce + dice, bce.detach(), dice.detach()


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, loader, limit=None, timing=False):
    model.eval()
    meter, times = SegMeter(), []
    for i, (x, mask, valid, name) in enumerate(loader):
        if limit is not None and i >= limit:
            break
        x = x.cuda(non_blocking=True)
        if timing:
            torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        if timing:
            torch.cuda.synchronize(); times.append(time.time() - t0)
        h, w = mask.shape[1:]
        pred = (logits[0, 0, :h, :w] > 0).cpu().numpy()
        meter.add(pred, mask[0].numpy(), valid[0].numpy(), name[0])
    model.train()
    res = meter.result()
    if timing and len(times) > 1:
        res["infer_s_per_image"] = float(np.mean(times[1:]))   # first image excluded (warm-up)
    return res, meter.per_image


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
    model.load_state_dict(torch.load(f"{d}/head.pt", map_location="cpu"), strict=False)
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


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", required=True, help="output folder name under --runs")
    p.add_argument("--runs", default="runs")
    p.add_argument("--model", default="facebook/dinov3-vith16plus-pretrain-lvd1689m")
    p.add_argument("--mode", choices=["frozen", "lora"], default="lora")
    p.add_argument("--no_cnn", action="store_true")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")
    p.add_argument("--raw", default="data/raw/WACV2025-StainDoc/StainDoc")
    p.add_argument("--masks", default="data/derived/masks")
    p.add_argument("--split_csv", default="data/meta/split.csv")
    p.add_argument("--thr", type=int, required=True, help="pseudo-mask Delta E threshold (20/25/30/40)")
    p.add_argument("--crop", type=int, default=1024)
    p.add_argument("--ignore_border", type=int, default=8)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--steps", type=int, default=4000, help="optimizer steps (same budget for every experiment)")
    p.add_argument("--warmup_frac", type=float, default=0.05)
    p.add_argument("--lr_lora", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--wd_head", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--val_every", type=int, default=500, help="0 = no periodic eval")
    p.add_argument("--val_subset", type=int, default=64, help="fixed val images used for periodic eval")
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--no_final_eval", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue from runs/<exp>/last.pt")
    a = p.parse_args(argv)
    assert a.crop % 16 == 0, "--crop must be a multiple of 16"
    return a


def setup_logging(out):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(f"{out}/train.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt); log.addHandler(h)


def main(argv=None):
    a = parse_args(argv)
    out = f"{a.runs}/{a.exp}"
    os.makedirs(out, exist_ok=True)
    setup_logging(out)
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
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_lora = sum(p.numel() for _, p in lora_params(model))
    log.info(f"model {a.model} mode={a.mode} no_cnn={a.no_cnn} levels={model.levels} prefix={model.n_prefix} "
             f"trainable={n_train/1e6:.2f}M (lora {n_lora/1e6:.2f}M, head {(n_train-n_lora)/1e6:.2f}M)")
    opt, sched, _, _ = build_optimizer(model, a)

    start, best = 0, dict(iou=-1.0, step=0)
    if a.resume:
        start, best = load_last(model, opt, sched, out)
        log.info(f"resumed at step {start}, best {best}")

    train_recs, val_recs = load_records(a, "train"), load_records(a, "val")
    log.info(f"train {len(train_recs)} / val {len(val_recs)} images, thr={a.thr}")
    sub = sorted(val_recs, key=lambda r: random.Random(f"{a.seed}{r['split']}{r['id']}").random())[:a.val_subset]
    loader = DataLoader(TrainStream(train_recs, a.crop, a.ignore_border, a.seed, start), batch_size=a.batch,
                        num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0,
                        prefetch_factor=4 if a.workers else None)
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
            x, y, v = next(it)
            data_wait += time.time() - t0
            x, y, v = x.cuda(non_blocking=True), y.cuda(non_blocking=True), v.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss, bce, dice = seg_loss(logits, y, v)
            (loss / a.accum).backward()
            losses.append((loss.item(), bce.item(), dice.item()))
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
            log.info(f"step {s}/{a.steps} loss {l[0]:.4f} (bce {l[1]:.4f} dice {l[2]:.4f}) gnorm {gnorm:.3f} {lrs} "
                     f"s/iter {el / len(step_times):.3f} data_wait {data_wait / el:.0%} "
                     f"peak_vram_train {peak_train:.2f}G")
            if not np.isfinite(l[0]):
                log.info("non-finite loss, stopping"); sys.exit(2)
            t_win, data_wait, losses, step_times = time.time(), 0.0, [], []
        if a.val_every and (s % a.val_every == 0 or s == a.steps):
            res, _ = evaluate(model, DataLoader(ValSet(sub, model.ps, a.ignore_border), **vkw))
            log.info(f"val[{len(sub)}] step {s} " + " ".join(f"{k}={v:.4f}" for k, v in res.items() if isinstance(v, float))
                     + f" peak_vram_eval {torch.cuda.max_memory_allocated() / 2**30:.2f}G")
            torch.cuda.reset_peak_memory_stats()
            if res["iou"] > best["iou"]:
                best = dict(iou=res["iou"], step=s)
                save_best(model, out, dict(step=s, val_subset=res))
                log.info(f"new best at step {s}")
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
    res, per_image = evaluate(model, DataLoader(ValSet(val_recs, model.ps, a.ignore_border), **vkw), timing=True)
    res.update(best_step=best["step"], trainable_params=n_train, lora_params=n_lora,
               peak_vram_train_gb=peak_train, peak_vram_infer_gb=torch.cuda.max_memory_allocated() / 2**30,
               train_s_per_iter=train_s_per_iter(out), effective_batch=a.batch * a.accum)
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=1)
    with open(f"{out}/per_image.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(per_image[0].keys())); wr.writeheader(); wr.writerows(per_image)
    log.info("final full-val " + json.dumps(res))


def train_s_per_iter(out):
    """Median logged s/iter, skipping the first logged window (warm-up, cudnn autotune)."""
    vals = [float(l.split("s/iter ")[1].split()[0]) for l in open(f"{out}/train.log") if "s/iter " in l]
    return float(np.median(vals[1:] if len(vals) > 1 else vals)) if vals else float("nan")


if __name__ == "__main__":
    main()
