"""Step 3B Task 1: train the drop-centre detector (one fold per call).

  python scripts/train_center_detector.py --fold 0 --epochs 2 --out runs/step3b/detector_smoke/fold0
  python scripts/train_center_detector.py --unit-check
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
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts/models"))
import scene_augment as sa  # noqa: E402
from center_detector import DropCenterDetector  # noqa: E402

SPLITS = REPO / "data/meta/splits_5fold.json"
PORTRAIT_K = (0, 2, 4, 5)
LANDSCAPE_K = (1, 3, 6, 7)
KMAX = 128
LONG_EDGE, PAD_MULT, STRIDE = 1024, 32, 4
SIGMA_SCALE, SIGMA_CLAMP = 0.2, (1.5, 3.0)


def log(msg, fh=None):
    s = time.strftime("%H:%M:%S ") + msg
    print(s, flush=True)
    if fh is not None:
        fh.write(s + "\n")
        fh.flush()


def fold_scenes(fold):
    f = json.loads(SPLITS.read_text())["folds"][str(fold)]
    return list(f["train"]), list(f["val"])


# ----------------------------------------------------------------------------
# targets
# ----------------------------------------------------------------------------
def encode_targets(centres_px, minwl_mm, geom, kmax=KMAX, px_per_mm=10.0):
    """Gaussian heatmap (h,w), indices, sub-cell offsets and mask for candidate centres."""
    ph, pw = geom["padded_hw"]
    h, w = ph // STRIDE, pw // STRIDE
    heat = np.zeros((h, w), np.float32)
    ind = np.zeros(kmax, np.int64)
    off = np.zeros((kmax, 2), np.float32)
    msk = np.zeros(kmax, np.float32)
    cell_mm = STRIDE / geom["sx"] / px_per_mm
    yy, xx = np.arange(h)[:, None], np.arange(w)[None, :]
    for k, ((u, v), m) in enumerate(zip(centres_px, minwl_mm)):
        if k >= kmax:
            break
        hx, hy = u * geom["sx"] / STRIDE, v * geom["sy"] / STRIDE
        jx, jy = int(np.clip(np.floor(hx), 0, w - 1)), int(np.clip(np.floor(hy), 0, h - 1))
        sig = float(np.clip(SIGMA_SCALE * m / cell_mm, *SIGMA_CLAMP))
        r = int(math.ceil(3 * sig))
        y0, y1, x0, x1 = max(jy - r, 0), min(jy + r + 1, h), max(jx - r, 0), min(jx + r + 1, w)
        g = np.exp(-((yy[y0:y1] - jy) ** 2 + (xx[:, x0:x1] - jx) ** 2) / (2 * sig * sig))
        np.maximum(heat[y0:y1, x0:x1], g, out=heat[y0:y1, x0:x1])
        ind[k] = jy * w + jx
        off[k] = (hx - jx, hy - jy)
        msk[k] = 1.0
    return heat, ind, off, msk


def candidate_centres_px(sample):
    d = sample["drops"]
    H = sample["image"].shape[0]
    c = d["candidate"]
    xy = sa.mm_to_px(d["center_mm"][c], H, sample["px_per_mm"]).reshape(-1, 2)
    minwl = np.minimum(d["width_mm"][c], d["length_mm"][c])
    return xy, minwl


class SceneDataset(torch.utils.data.Dataset):
    """Items are (scene_index, d4_k, seed) tuples supplied by the batch sampler."""

    def __init__(self, train=True, dropout_p=0.5, shift_max_px=200):
        self.train = train
        self.dropout = sa.RandomApply(sa.DropletDropout(p_range=(0.15, 0.30)), dropout_p)
        self.shift = sa.RandomShiftPad(shift_max_px)

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, item):
        si, k, seed = item
        rng = np.random.default_rng(seed)
        s = sa.load_scene(si)
        if self.train:
            s = self.dropout(s, rng)
            s = sa.D4(k)(s, rng)
            s = self.shift(s, rng)
        elif k:
            s = sa.D4(k)(s, rng)
        xy, minwl = candidate_centres_px(s)
        img = torch.from_numpy(np.ascontiguousarray(s["image"])).permute(2, 0, 1)
        lb, g = DropCenterDetector.letterbox(img, LONG_EDGE, PAD_MULT)
        heat, ind, off, msk = encode_targets(xy, minwl, g)
        gt = np.zeros((KMAX, 2), np.float32)
        gt[: min(len(xy), KMAX)] = xy[:KMAX]
        return dict(image=lb[0].half(), heat=torch.from_numpy(heat)[None], ind=torch.from_numpy(ind),
                    off=torch.from_numpy(off), msk=torch.from_numpy(msk), gt=torch.from_numpy(gt),
                    n=int(len(xy)), scene_index=si, k=k,
                    resized_hw=torch.tensor(g["resized_hw"]), native_hw=torch.tensor(g["native_hw"]))


class OrientedBatchSampler(torch.utils.data.Sampler):
    """Each batch shares one page orientation (D4 k from the portrait or landscape half)."""

    def __init__(self, scenes, batch_size, seed=0, epochs=1):
        self.scenes, self.bs, self.seed, self.epochs = list(scenes), batch_size, seed, epochs

    def __len__(self):
        return self.epochs * (len(self.scenes) // self.bs)

    def __iter__(self):
        for ep in range(self.epochs):
            rng = np.random.default_rng(self.seed * 100003 + ep)
            perm = rng.permutation(self.scenes)
            for b in range(len(perm) // self.bs):
                ks = LANDSCAPE_K if rng.random() < 0.5 else PORTRAIT_K
                yield [(int(si), int(rng.choice(ks)), int(rng.integers(2 ** 62)))
                       for si in perm[b * self.bs:(b + 1) * self.bs]]


def worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


# ----------------------------------------------------------------------------
# losses / jitter
# ----------------------------------------------------------------------------
def focal_loss(logits, gt, alpha=2.0, beta=4.0):
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1.0 - pos
    pl = -torch.log(p) * (1 - p) ** alpha * pos
    nl = -torch.log(1 - p) * p ** alpha * (1 - gt) ** beta * neg
    npos = pos.sum().clamp(min=1.0)
    return (pl.sum() + nl.sum()) / npos


def offset_loss(off_pred, ind, off_t, msk):
    B, C, h, w = off_pred.shape
    pr = off_pred.float().view(B, C, h * w).gather(2, ind[:, None, :].expand(B, C, ind.shape[1]))
    pr = pr.permute(0, 2, 1)
    l = F.smooth_l1_loss(pr, off_t, reduction="none", beta=1.0 / 9.0).sum(2)
    return (l * msk).sum() / msk.sum().clamp(min=1.0)


def photometric_jitter(x, resized_hw, gen=None, strength=0.12):
    """Mild per-sample brightness/contrast/saturation/gamma jitter on [0,1] images."""
    B = x.shape[0]
    dev = x.device
    u = lambda: (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * strength  # noqa: E731
    x = x.clamp(0, 1) ** torch.exp(u())
    gray = x.mean(1, keepdim=True)
    x = gray + (x - gray) * (1 + u())
    m = x.mean((1, 2, 3), keepdim=True)
    x = m + (x - m) * (1 + u())
    x = x * (1 + u())
    x = x.clamp(0, 1)
    mean = torch.tensor((0.485, 0.456, 0.406), device=dev).view(1, 3, 1, 1)
    for b in range(B):  # restore the letterbox padding colour
        nh, nw = int(resized_hw[b, 0]), int(resized_hw[b, 1])
        x[b, :, nh:, :] = mean[0]
        x[b, :, :, nw:] = mean[0]
    return x


# ----------------------------------------------------------------------------
# quick val (monitoring only, no selection)
# ----------------------------------------------------------------------------
def quick_val(model, loader_items, ds, dev, tau=0.3, radius_px=40.0):
    from scipy.optimize import linear_sum_assignment
    model.eval()
    tp = fp = fn = 0
    errs = []
    with torch.no_grad():
        for item in loader_items:
            b = ds[item]
            x = b["image"][None].to(dev).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, native_hw=tuple(b["native_hw"].tolist()))
            c, p = model.decode(out, tau=tau, r_nms_mm=0, margin_px=0)[0]
            c = c.cpu().numpy()
            g = b["gt"][: b["n"]].numpy()
            if len(c) and len(g):
                D = np.linalg.norm(c[:, None] - g[None], axis=2)
                r, cc = linear_sum_assignment(np.where(D < radius_px, D, 1e6))
                ok = D[r, cc] < radius_px
                m = int(ok.sum())
                errs += list(D[r, cc][ok])
            else:
                m = 0
            tp += m
            fp += len(c) - m
            fn += len(g) - m
    model.train()
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    return dict(P=P, R=R, F1=2 * P * R / max(P + R, 1e-9),
                err_px=float(np.median(errs)) if errs else float("nan"))


# ----------------------------------------------------------------------------
# unit check
# ----------------------------------------------------------------------------
def unit_check():
    """Targets encode -> decode recover the GT candidate centres within 1 px under D4/shift."""
    model = DropCenterDetector(pretrained=False)
    ds = SceneDataset(train=True)
    rng = np.random.default_rng(1)
    worst = 0.0
    for t in range(16):
        si = int(rng.integers(96))
        k = t % 8
        b = ds[(si, k, int(rng.integers(2 ** 31)))]
        heat = b["heat"][None].float()
        h, w = heat.shape[-2:]
        logits = torch.logit(heat.clamp(1e-6, 1 - 1e-6))
        offm = torch.zeros(1, 2, h * w)
        n = b["n"]
        offm[0, :, b["ind"][:n]] = b["off"][:n].T
        g = DropCenterDetector.letterbox_geometry(*b["native_hw"].tolist(), LONG_EDGE, PAD_MULT)
        out = dict(heatmap=logits, offset=offm.view(1, 2, h, w), geom=g)
        c, p = model.decode(out, tau=0.99, k_max=200, r_nms_mm=0, margin_px=0)[0]
        gt = b["gt"][:n].numpy()
        c = c.numpy()
        D = np.linalg.norm(gt[:, None] - c[None], axis=2)
        err_g = D.min(1).max() if len(c) else np.inf
        err_c = D.min(0).max() if len(gt) else 0.0
        worst = max(worst, err_g, err_c)
        print(f"scene {si:2d} k={k} hw={tuple(b['native_hw'].tolist())} n_gt={n} n_dec={len(c)} "
              f"max|gt->dec|={err_g:.4f}px max|dec->gt|={err_c:.4f}px")
        assert len(c) == n, "decoded count != GT count"
    # also check the letterbox mapping of a single bright pixel (geometry sanity)
    print(f"UNIT CHECK worst error {worst:.4f} px -> {'PASS' if worst < 1.0 else 'FAIL'}")
    assert worst < 1.0


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=str(REPO / "logs/train_center_detector.log"))
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--unit-check", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    if a.unit_check:
        unit_check()
        return
    out = Path(a.out or REPO / f"runs/step3b/detector/fold{a.fold}")
    out.mkdir(parents=True, exist_ok=True)
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    fh = open(a.log, "a")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(7.0 / 16.0)
    torch.manual_seed(a.seed + a.fold)
    torch.backends.cudnn.benchmark = True
    tr, va = fold_scenes(a.fold)
    log(f"=== fold {a.fold}: {len(tr)} train / {len(va)} val scenes; args {vars(a)}", fh)
    model = DropCenterDetector(pretrained=True, grad_checkpointing=a.grad_ckpt,
                               sigma_scale=SIGMA_SCALE, sigma_clamp=list(SIGMA_CLAMP)).to(dev)
    model = model.to(memory_format=torch.channels_last)
    ds = SceneDataset(train=True)
    sampler = OrientedBatchSampler(tr, a.bs, seed=a.seed * 10 + a.fold, epochs=a.epochs)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=a.workers,
                                     worker_init_fn=worker_init, pin_memory=True,
                                     prefetch_factor=4, persistent_workers=False)
    steps_per_epoch = len(tr) // a.bs
    total = steps_per_epoch * a.epochs
    decay, no_decay = [], []
    for n_, p_ in model.named_parameters():
        (no_decay if p_.ndim <= 1 else decay).append(p_)
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd),
                             dict(params=no_decay, weight_decay=0.0)], lr=a.lr, betas=(0.9, 0.999))
    warm = min(a.warmup, max(total // 10, 1))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: (it + 1) / warm if it < warm else
        0.5 * (1 + math.cos(math.pi * (it - warm) / max(total - warm, 1))) * 0.99 + 0.01)
    val_ds = SceneDataset(train=False)
    val_items = [(si, 0, 0) for si in va]
    t0 = time.time()
    it = 0
    run = dict(loss=0.0, hm=0.0, off=0.0, n=0)
    t_data = 0.0
    te = time.time()
    tl = time.time()
    model.train()
    for batch in dl:
        t_data += time.time() - tl
        x = batch["image"].to(dev, non_blocking=True).float()
        x = photometric_jitter(x, batch["resized_hw"]).contiguous(memory_format=torch.channels_last)
        heat = batch["heat"].to(dev, non_blocking=True).float()
        ind = batch["ind"].to(dev)
        off = batch["off"].to(dev)
        msk = batch["msk"].to(dev)
        nhw = tuple(batch["native_hw"][0].tolist())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x, native_hw=nhw)
        lh = focal_loss(o["heatmap"], heat)
        lo = offset_loss(o["offset"], ind, off, msk)
        loss = lh + lo
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        it += 1
        run["loss"] += loss.item(); run["hm"] += lh.item(); run["off"] += lo.item(); run["n"] += 1
        if it % steps_per_epoch == 0:
            ep = it // steps_per_epoch
            n = run["n"]
            msg = (f"fold {a.fold} ep {ep}/{a.epochs} it {it} loss {run['loss']/n:.4f} hm {run['hm']/n:.4f} "
                   f"off {run['off']/n:.4f} lr {sched.get_last_lr()[0]:.2e} ep_time {time.time()-te:.1f}s "
                   f"data_wait {t_data:.1f}s mem {torch.cuda.max_memory_allocated()/2**30:.2f}GB "
                   f"elapsed {(time.time()-t0)/60:.1f}min")
            if ep % 5 == 0 or ep <= 2 or ep == a.epochs:
                log(msg, fh)
            if (a.val_every and ep % a.val_every == 0) or ep == a.epochs:
                v = quick_val(model, val_items, val_ds, dev)
                log(f"fold {a.fold} ep {ep} quick-val(tau .3, 4mm) P {v['P']:.3f} R {v['R']:.3f} "
                    f"F1 {v['F1']:.3f} med_err {v['err_px']:.2f}px", fh)
            run = dict(loss=0.0, hm=0.0, off=0.0, n=0)
            t_data = 0.0
            te = time.time()
        tl = time.time()
    torch.save(model.checkpoint_dict(fold=a.fold, epochs=a.epochs, train_scenes=tr, val_scenes=va,
                                     args=vars(a), train_minutes=(time.time() - t0) / 60),
               out / "final.pt")
    log(f"fold {a.fold} done in {(time.time()-t0)/60:.1f} min -> {out/'final.pt'}", fh)


if __name__ == "__main__":
    main()
