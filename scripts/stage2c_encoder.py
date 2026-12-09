#!/usr/bin/env python
"""Stage 2c -- 5-fold micro-encoder retrain on the 286 Stage 2 training scenes (fold split
data/meta/stage2c_folds.json; encoder k never sees the scenes of fold k).

Two stages per fold, replicating the recipe of the encoders inside the current PhysicsOriginNet checkpoints:
  A  Step 3A base encoder  = scripts/train_micro_encoder.py `train --backbone convnext_small --epochs 60
     --batch-size 32` (ImageNet-22k ConvNeXt-S, GT-centred 448 px crops, random rotation + h-flip, brightness /
     contrast jitter, AdamW lr 1e-4 / 1e-3 wd 0.05, 5 % linear warm-up + cosine to 1 %, clip 1.0, bf16, final epoch)
  B  Step 3B jitter / validity refine = scripts/train_micro_jitter_refine.py `train --epochs 30 --batch-size 32
     --accum 1` (init = stage A of the same fold; crop-centre jitter sigma 8 px clip 20, 20 % negatives, centre and
     validity heads, AdamW 3e-5 / 3e-4, same schedule shape, final epoch)
Differences from the original runs (documented): (i) crops for both stages are cut from padded pages
(cache/step3b/pages_pad448.npy for old scenes, cache/stage2c/pages_new_pad448.npy for new ones) instead of the
Step 3A per-drop windows -- identical geometry, only the synthetic-paper fill outside the page differs (seed 5000+si
instead of 1000+si); (ii) the training forward pass is torch.compile'd (speed only); (iii) per-epoch monitoring:
un-augmented loss / metrics on a fixed subset of held-out-fold drops (honest val) and of training drops, and the
LR of every optimizer step are logged (monitoring only, never used for any choice).

    .venv/bin/python scripts/stage2c_encoder.py --folds 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2c_common as S  # noqa: E402
import train_micro_encoder as tme  # noqa: E402
import train_micro_jitter_refine as trj  # noqa: E402

import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from models.micro_encoder import MicroPhysicsEncoder as RefEncoder  # noqa: E402

log = logging.getLogger("s2c_enc")
CROP = 448
N_MON = 500          # monitoring subset size (drops) per set and epoch


# ============================================================================ datasets
class PageCropDS(Dataset):
    """Stage A (Step 3A CropDS on page crops): random rotation + h-flip, GT-centred."""

    def __init__(self, pages, meta, rows, hflip_p=0.5):
        self.pages, self.rows, self.hflip_p = pages, np.asarray(rows), hflip_p
        self.g = meta[["cu_page", "cv_page"]].values
        self.sk = meta.sk.values
        self.theta = meta.direction_deg.values
        self.reg = tme.targets_raw(meta)
        self.rng = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed() % (2 ** 63))
        r = self.rows[i]
        phi = float(self.rng.uniform(0.0, 360.0))
        fl = bool(self.rng.random() < self.hflip_p)
        crop, _ = trj.page_crop(self.pages[self.sk[r]], self.g[r], np.zeros(2), CROP, phi, fl, None)
        th = math.radians(float(tme.rotate_theta(self.theta[r], phi, fl)))
        tgt = np.concatenate([[math.cos(th), math.sin(th)], self.reg[r]]).astype(np.float32)
        return torch.from_numpy(crop).permute(2, 0, 1).contiguous(), torch.from_numpy(tgt)


class JitterDS2(trj.JitterDS):
    """Stage B: trj.JitterDS with scene key sk (old si / 1000 + new si) and the two page caches."""

    def __init__(self, info, meta, pos_rows, anchors, scenes_sk, a, pages):
        m = meta.copy()
        m["scene_index"] = m.sk
        an = anchors.rename(columns={"sk": "scene_index"})
        super().__init__(info, m, pos_rows, an, scenes_sk, a)
        self.pages = pages

    def __getitem__(self, i):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed() % (2 ** 63))
        return super().__getitem__(i)


def mon_crops_A(pages, meta, rows):
    g, sk = meta[["cu_page", "cv_page"]].values, meta.sk.values
    x = np.stack([trj.page_crop(pages[sk[r]], g[r], np.zeros(2), CROP)[0] for r in rows])
    th = np.radians(meta.direction_deg.values[rows])
    t = np.concatenate([np.stack([np.cos(th), np.sin(th)], 1), tme.targets_raw(meta)[rows]], 1).astype(np.float32)
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(t)


def mon_crops_B(pages, meta, rows, anchors, scenes_sk, seed):
    """fixed positives (jitter N(0, 8) clip 20, seeded) + 25 % fixed negatives (anchors of these scenes, j = 0);
    target layout of trj.JitterDS."""
    rng = np.random.default_rng(seed)
    g, sk = meta[["cu_page", "cv_page"]].values, meta.sk.values
    reg = tme.targets_raw(meta)
    xs, ts = [], []
    for r in rows:
        j = np.clip(rng.normal(0, 8.0, 2), -20, 20)
        c, d = trj.page_crop(pages[sk[r]], g[r], j, CROP)
        t = np.zeros(13, np.float32)
        th = math.radians(float(meta.direction_deg.values[r]))
        t[0], t[1], t[2:8], t[8:10], t[10], t[11], t[12] = math.cos(th), math.sin(th), reg[r], d, 1.0, -1, sk[r]
        xs.append(c)
        ts.append(t)
    an = anchors[anchors.sk.isin(scenes_sk) & (anchors.type != "empty")]
    an = pd.concat([an, anchors[anchors.sk.isin(scenes_sk) & (anchors.type == "empty")].sample(
        min(len(rows), (anchors.sk.isin(scenes_sk) & (anchors.type == "empty")).sum()), random_state=seed)])
    pick = an.sample(len(rows) // 4, random_state=seed)
    for row in pick.itertuples():
        c, _ = trj.page_crop(pages[row.sk], np.array([row.u, row.v]), np.zeros(2), CROP)
        t = np.zeros(13, np.float32)
        t[2:8] = reg[rows[0]]
        t[11] = trj.NEG_TYPES.index(row.type)
        t[12] = row.sk
        xs.append(c)
        ts.append(t)
    return torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(np.stack(ts))


def drop_mets(pred_dir, gt_dir, pred_alpha, gt_alpha, pred_L=None, gt_L=None):
    ax = tme.axial_err(pred_dir, gt_dir)
    d = dict(axial_mean=float(ax.mean()), axial_median=float(np.median(ax)),
             flip=float((tme.full_err(pred_dir, gt_dir) > 90).mean()), alpha_mae=float(np.abs(pred_alpha - gt_alpha).mean()))
    if pred_L is not None:
        d["L_rel_med_pct"] = float(np.median(np.abs(pred_L / gt_L - 1)) * 100)
    return d


@torch.no_grad()
def eval_A(model, x, t, mu, sd, bs=64):
    model.eval()
    outs, ls, n = [], 0.0, 0
    for i in range(0, len(x), bs):
        xb = tme.to_input(x[i:i + bs].cuda()).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, o = model(xb)
        tb = t[i:i + bs].cuda()
        l, _ = tme.compute_loss(o.float(), tb, mu, sd)
        ls += l.item() * len(xb)
        n += len(xb)
        outs.append(o.float().cpu())
    o = torch.cat(outs).numpy()
    dec = tme.decode(o, mu.cpu().numpy(), sd.cpu().numpy())
    tt = t.numpy()
    gdir = np.degrees(np.arctan2(tt[:, 1], tt[:, 0]))
    m = drop_mets(dec["pred_direction_deg"], gdir, dec["pred_impact_angle_deg"], tt[:, 2], dec["pred_length_mm"],
                  np.exp(tt[:, 4]))
    model.train()
    return dict(loss=ls / n, **m)


@torch.no_grad()
def eval_B(model, x, t, mu, sd, a, bs=64):
    model.eval()
    agg, n = {}, 0
    outs = []
    for i in range(0, len(x), bs):
        xb = trj.to_input01(x[i:i + bs].cuda())
        tb = t[i:i + bs].cuda()
        l, parts = trj.loss_fn(model, xb, tb, mu, sd, a)
        npos = int((tb[:, 10] > 0.5).sum())
        agg["loss"] = agg.get("loss", 0) + l.item() * len(xb)
        for k_ in ("dir_unc", "dir", "reg", "ctr", "ctr_err_mm"):
            if k_ in parts:
                agg[k_] = agg.get(k_, 0) + parts[k_] * npos
        agg["bce"] = agg.get("bce", 0) + parts["bce"] * len(xb)
        agg["npos"] = agg.get("npos", 0) + npos
        n += len(xb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(xb)
        outs.append({k_: v.float().cpu() for k_, v in o.items()})
    o = {k_: torch.cat([q[k_] for q in outs]).numpy() for k_ in outs[0]}
    tt = t.numpy()
    pos = tt[:, 10] > 0.5
    u = o["unit_dir"][pos]
    m = drop_mets(np.degrees(np.arctan2(u[:, 1], u[:, 0])), np.degrees(np.arctan2(tt[pos, 1], tt[pos, 0])),
                  o["alpha_deg"][pos], tt[pos, 2], np.exp(o["log_L"][pos]), np.exp(tt[pos, 4]))
    vp = 1 / (1 + np.exp(-o["valid_logit"]))
    m["valid_acc"] = float(((vp > 0.5) == pos).mean())
    rec = dict(loss=agg["loss"] / n, bce=agg["bce"] / n,
               **{k_: agg[k_] / agg["npos"] for k_ in ("dir_unc", "dir", "reg", "ctr", "ctr_err_mm") if k_ in agg}, **m)
    model.train()
    return rec


class _FwdRaw:
    def __init__(self, f):
        self.forward_raw = f


def lr_lambda_factory(steps, warm):
    def f(st):
        if st < warm:
            return (st + 1) / warm
        p = (st - warm) / max(1, steps - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))
    return f


# ============================================================================ stage A
def run_A(a, fold, info, meta, pages, tr, va, fdir):
    torch.manual_seed(a.seed * 100 + fold)
    np.random.seed(a.seed * 100 + fold)
    reg = tme.targets_raw(meta)
    mu_np, sd_np = reg[tr].mean(0), reg[tr].std(0)
    mu, sd = torch.tensor(mu_np, device="cuda"), torch.tensor(sd_np, device="cuda")
    ds = PageCropDS(pages, meta, tr)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True, num_workers=a.workers, persistent_workers=True,
                    pin_memory=True, worker_init_fn=tme.worker_init, prefetch_factor=4)
    model = tme.MicroPhysicsEncoder("convnext_small", drop_path=0.1).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.param_groups(1e-4, 1e-3, 0.05), betas=(0.9, 0.999))
    steps = len(dl) * a.epochs_A
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(steps, warm))
    cmodel = torch.compile(model) if a.compile else model
    rng = np.random.default_rng(fold)
    mon = {"val": mon_crops_A(pages, meta, np.sort(rng.choice(va, min(N_MON, len(va)), replace=False))),
           "train": mon_crops_A(pages, meta, np.sort(rng.choice(tr, N_MON, replace=False)))}
    hist, lrs = [], []
    rec0 = {"epoch": 0}
    for nm, (x, t) in mon.items():
        rec0.update({f"{nm}_{k}": v for k, v in eval_A(model, x, t, mu, sd).items()})
    hist.append(rec0)
    log.info(f"[f{fold} A] {len(tr)} train drops, {len(va)} held-out drops, {len(dl)} steps/epoch x {a.epochs_A}")
    t0 = time.time()
    for ep in range(1, a.epochs_A + 1):
        model.train()
        te, agg, n = time.time(), {}, 0
        for x, t in dl:
            x = tme.to_input(x.cuda(non_blocking=True), jitter=True).contiguous(memory_format=torch.channels_last)
            t = t.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, out = cmodel(x)
            loss, parts = tme.compute_loss(out, t, mu, sd)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
            agg["loss"] = agg.get("loss", 0.0) + loss.item()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
        rec = {"epoch": ep, **{f"trainaug_{k}": v / n for k, v in agg.items()}, "s": time.time() - te,
               "lr_end": opt.param_groups[0]["lr"]}
        for nm, (x, t) in mon.items():
            rec.update({f"{nm}_{k}": v for k, v in eval_A(model, x, t, mu, sd).items()})
        hist.append(rec)
        if ep == 1 or ep % 5 == 0 or ep == a.epochs_A:
            log.info(f"[f{fold} A] ep {ep} trainaug {rec['trainaug_loss']:.4f} | train(eval) {rec['train_loss']:.4f} "
                     f"ax {rec['train_axial_mean']:.2f} | val {rec['val_loss']:.4f} ax {rec['val_axial_mean']:.2f} "
                     f"alpha {rec['val_alpha_mae']:.2f} | {rec['s']:.0f}s lr {rec['lr_end']:.2e}")
    train_s = time.time() - t0
    ck = {"model": model.trainable_state_dict(), "mu": mu_np, "sd": sd_np, "args": vars(a), "fold": fold, "crop": CROP,
          "epochs": a.epochs_A, "stage": "stage2c_A"}
    torch.save(ck, fdir / "stageA_final.pt")
    json.dump(dict(history=hist, train_s=train_s, steps=steps, warmup=warm), open(fdir / "stageA_history.json", "w"),
              default=float)
    np.save(fdir / "stageA_lr_steps.npy", np.asarray(lrs, np.float32))
    del dl, cmodel, model, opt
    torch.cuda.empty_cache()
    return train_s


# ============================================================================ stage B
def run_B(a, fold, info, meta, anchors, pages, tr, va, tr_sk, va_sk, fdir):
    torch.manual_seed(a.seed * 100 + fold)
    np.random.seed(a.seed * 100 + fold)
    ckA = torch.load(fdir / "stageA_final.pt", map_location="cpu", weights_only=False)
    reg = tme.targets_raw(meta)
    assert np.allclose(ckA["mu"], reg[tr].mean(0), atol=1e-4)
    mu, sd = torch.tensor(ckA["mu"], device="cuda"), torch.tensor(ckA["sd"], device="cuda")
    model = RefEncoder.from_checkpoint(fdir / "stageA_final.pt").cuda().to(memory_format=torch.channels_last)
    ra = argparse.Namespace(sigma=8.0, clip=20.0, zero_frac=0.1, neg_frac=0.2, flat_p=0.5, hflip_p=0.5, w_ctr=1.0,
                            w_val=0.5)
    ds = JitterDS2(info, meta, tr, anchors, set(tr_sk), ra, pages)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True, num_workers=a.workers, persistent_workers=True,
                    pin_memory=True, worker_init_fn=tme.worker_init, prefetch_factor=4)
    opt = torch.optim.AdamW(model.param_groups(3e-5, 3e-4, 0.05))
    steps = len(dl) * a.epochs_B
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(steps, warm))
    fwd = _FwdRaw(torch.compile(model.forward_raw) if a.compile else model.forward_raw)
    rng = np.random.default_rng(100 + fold)
    an = anchors.copy()
    mon = {"val": mon_crops_B(pages, meta, np.sort(rng.choice(va, min(N_MON, len(va)), replace=False)), an, set(va_sk),
                              1000 + fold),
           "train": mon_crops_B(pages, meta, np.sort(rng.choice(tr, N_MON, replace=False)), an, set(tr_sk), 2000 + fold)}
    hist, lrs = [], []
    rec0 = {"epoch": 0}
    for nm, (x, t) in mon.items():
        rec0.update({f"{nm}_{k}": v for k, v in eval_B(model, x, t, mu, sd, ra).items()})
    hist.append(rec0)
    log.info(f"[f{fold} B] pos {len(tr)} + neg {ds.n_neg}/epoch, types {ds.types}, {len(dl)} steps/epoch x {a.epochs_B}")
    t0 = time.time()
    for ep in range(1, a.epochs_B + 1):
        model.train()
        te, agg, cnt = time.time(), {}, {}
        for x, t in dl:
            x = trj.to_input01(x.cuda(non_blocking=True), jitter=True)
            t = t.cuda(non_blocking=True)
            loss, parts = trj.loss_fn(fwd, x, t, mu, sd, ra)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
            parts["loss"] = loss.item()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
                cnt[k] = cnt.get(k, 0) + 1
        rec = {"epoch": ep, **{f"trainaug_{k}": agg[k] / cnt[k] for k in agg}, "s": time.time() - te,
               "lr_end": opt.param_groups[0]["lr"]}
        for nm, (x, t) in mon.items():
            rec.update({f"{nm}_{k}": v for k, v in eval_B(model, x, t, mu, sd, ra).items()})
        hist.append(rec)
        if ep == 1 or ep % 5 == 0 or ep == a.epochs_B:
            log.info(f"[f{fold} B] ep {ep} trainaug {rec['trainaug_loss']:.4f} | train(eval) {rec['train_loss']:.4f} "
                     f"ax {rec['train_axial_mean']:.2f} | val {rec['val_loss']:.4f} ax {rec['val_axial_mean']:.2f} "
                     f"alpha {rec['val_alpha_mae']:.2f} ctr {rec.get('val_ctr_err_mm', np.nan):.3f} | {rec['s']:.0f}s "
                     f"lr {rec['lr_end']:.2e}")
    train_s = time.time() - t0
    torch.save(model.checkpoint_dict(fold=fold, epochs=a.epochs_B, args=vars(a), init=str(fdir / "stageA_final.pt"),
                                     stage="stage2c_B"), fdir / "final.pt")
    json.dump(dict(history=hist, train_s=train_s, steps=steps, warmup=warm), open(fdir / "stageB_history.json", "w"),
              default=float)
    np.save(fdir / "stageB_lr_steps.npy", np.asarray(lrs, np.float32))
    del dl, fwd, model, opt
    torch.cuda.empty_cache()
    return train_s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs-A", type=int, default=60)
    ap.add_argument("--epochs-B", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(S.RUNS / "encoder"))
    ap.add_argument("--max-train", type=int, default=0, help="smoke test: cap training drops")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "train.log"), logging.StreamHandler(sys.stdout)])
    log.info(f"args {vars(a)}")
    info, meta, anchors = S.load_prep()
    folds, fold_of = S.load_folds()
    pages = S.PageAccess(info["new_scene_rows"])
    meta_fold = meta.id.map(fold_of).to_numpy()
    assert not np.isnan(meta_fold.astype(float)).any()
    for f in [int(x) for x in a.folds.split(",")]:
        fdir = out / f"fold{f}"
        fdir.mkdir(parents=True, exist_ok=True)
        if (fdir / "final.pt").exists():
            log.info(f"fold {f} done, skipping")
            continue
        tr = np.nonzero(meta_fold != f)[0]
        va = np.nonzero(meta_fold == f)[0]
        if a.max_train:
            tr = np.sort(np.random.default_rng(0).choice(tr, a.max_train, replace=False))
        tr_sk = sorted(set(meta.sk.values[tr]))
        va_sk = sorted(set(meta.sk.values[va]))
        assert not set(tr_sk) & set(va_sk)
        tA = run_A(a, f, info, meta, pages, tr, va, fdir) if not (fdir / "stageA_final.pt").exists() else np.nan
        tB = run_B(a, f, info, meta, anchors, pages, tr, va, tr_sk, va_sk, fdir)
        (fdir / "info.json").write_text(json.dumps(dict(fold=f, n_train_drops=int(len(tr)), n_heldout_drops=int(len(va)),
                                                        n_train_scenes=len(tr_sk), n_heldout_scenes=len(va_sk),
                                                        train_s_A=tA, train_s_B=tB), indent=1))
        log.info(f"fold {f} done: A {tA / 60:.1f} min, B {tB / 60:.1f} min")


if __name__ == "__main__":
    main()
