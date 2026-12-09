#!/usr/bin/env python
"""Stage 2 -- Phase 3 (joint end-to-end fine-tuning of PhysicsOriginNet) on more data, with per-epoch
train / val / test-monitor curves and per-step LR logging.

Recipe = scripts/train_step3b_e2e.py unchanged (detector frozen; encoder lr 1e-5, IRLS scalars 5e-4, STs 1e-4;
AdamW wd 0.01; LambdaLR linear warm-up over the first epoch's optimizer steps then cosine to 0; 12 epochs;
batch 1 scene, grad accumulation 4; grad_crops 16; bf16; clip 1.0; portrait-D4 + DropletDropout + ShiftPad
augmentation; loss L3D (hybrid XY + Z + 0.5 ST-XY, SmoothL1 beta 2 mm) + 1.0 * micro aux loss; same in-sample
noise rule).  Only the data change: the training scenes are a Stage 2 subset (old + new, ids "old:i"/"new:i")
and the init is the Stage 2 Phase 2 model k (runs/stage2/phase2/N{N}/k{k}/physics_origin_net.pt), i.e. "as
before" = Phase 3 initialised from the matching Phase 2 model.  Final-epoch weights only.

Per-epoch evaluation (epoch 0 = init, then after every epoch; un-augmented, no-TTA, eval mode, no grad):
  train_sub : a fixed 43-scene subset of the training scenes (un-augmented train loss/error)
  val       : internal val (data/meta/stage2_internal_val.json) -- held out for N = 243, in the training set for 286
  test      : test-100, MONITORING ONLY (never used for any choice)
L3D (mm-scale, same formula as training) and E_XY / |dZ| / E_3D (hybrid and ST-XY).

    .venv/bin/python scripts/stage2_phase3.py train --N 286 --models 0,1,2
    .venv/bin/python scripts/stage2_phase3.py collect
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import train_step3b_e2e as t3  # noqa: E402
from scene_augment import load_scene  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from models.physics_origin_net import PhysicsOriginNet  # noqa: E402

OUT = C.RUNS / "phase3"
P2_OUT = C.RUNS / "phase2"
log = logging.getLogger("s2p3")
BCODE = {"old": 0, "new": 1, "dec": 2}


class SceneDS2(Dataset):
    """t3.SceneDS for mixed-batch string ids."""

    def __init__(self, ids, seed, k):
        self.ids, self.seed, self.k, self.epoch = list(ids), seed, k, 0
        self.aug = t3.train_augment()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        b, si = C.parse(self.ids[i])
        s = load_scene(si, root=C.DS[b])
        rng = np.random.default_rng([self.seed, self.k, self.epoch, BCODE[b], si])
        s = self.aug(s, rng)
        d = s["drops"]
        c = d["candidate"].astype(bool)
        assert s["image"].shape[:2] == (2970, 2100)
        gt = {"center_mm": d["center_mm"][c].astype(np.float64)}
        for kk in t3.GT_KEYS:
            gt[kk] = d[kk][c].astype(np.float64)
        return dict(id=self.ids[i], image=torch.from_numpy(np.ascontiguousarray(s["image"])),
                    source=s["source_mm"].astype(np.float64), gt=gt)


class ImgDS(Dataset):
    def __init__(self, ids):
        self.ids = list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        b, si = C.parse(self.ids[i])
        img = cv2.imread(str(C.DS[b] / "scenes" / f"scene_{si + 1:05d}.png"), cv2.IMREAD_COLOR)
        return self.ids[i], torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).contiguous()


def img_loader(ids, workers=4):
    return DataLoader(ImgDS(ids), batch_size=None, shuffle=False, num_workers=workers, worker_init_fn=t3.worker_init,
                      collate_fn=t3.identity, prefetch_factor=2)


def sl1(a, b, beta=2.0):
    return F.smooth_l1_loss(torch.as_tensor(a), torch.as_tensor(b), beta=beta, reduction="sum").item()


@torch.no_grad()
def evaluate(model, ids, G, tta=False, ci=None):
    """-> DataFrame per scene (hybrid + st preds, L3D components); optionally per-drop match frames."""
    gc = model.grad_crops
    model.grad_crops = None
    model.eval()
    rows, drops = [], []
    for i, img in img_loader(ids):
        P = model.perceive(img.cuda(non_blocking=True), tta=tta)
        S = model.scene_features(P)
        ph, H = model.head(S, "hybrid")
        ph = ph[0].double().cpu().numpy()
        st = H["st_xyz"][0].double().cpu().numpy()
        if bool(H["fallback"][0]):
            st = ph.copy()
        g = G[i]
        l_xy, l_z, l_xyst = sl1(ph[:2], g[:2]), sl1(st[2:], g[2:]), sl1(st[:2], g[:2])
        rows.append(dict(id=i, hyb_x=ph[0], hyb_y=ph[1], hyb_z=ph[2], st_x=st[0], st_y=st[1], st_z=st[2],
                         gt_x=g[0], gt_y=g[1], gt_z=g[2], l_xy=l_xy, l_z=l_z, l_xyst=l_xyst,
                         L3D=l_xy + l_z + 0.5 * l_xyst, K=int(P[0]["conf"].shape[0])))
        if ci is not None:
            b, si = C.parse(i)
            d = t3.match_frame(P[0], si, ci[b])
            d["id"] = i
            drops.append(d)
    model.grad_crops = gc
    df = pd.DataFrame(rows)
    return (df, pd.concat(drops, ignore_index=True)) if ci is not None else df


def summarise_eval(df, pref):
    exy = np.hypot(df.hyb_x - df.gt_x, df.hyb_y - df.gt_y)
    dz = df.hyb_z - df.gt_z
    sxy = np.hypot(df.st_x - df.gt_x, df.st_y - df.gt_y)
    out = {f"{pref}_L3D": df.L3D.mean(), f"{pref}_l_xy": df.l_xy.mean(), f"{pref}_l_z": df.l_z.mean(),
           f"{pref}_l_xyst": df.l_xyst.mean(), f"{pref}_hyb_E_XY": exy.mean(), f"{pref}_hyb_absdZ": dz.abs().mean(),
           f"{pref}_hyb_E_3D": np.sqrt(exy ** 2 + dz ** 2).mean(), f"{pref}_zbias": dz.mean(),
           f"{pref}_st_E_XY": sxy.mean(), f"{pref}_st_E_3D": np.sqrt(sxy ** 2 + dz ** 2).mean()}
    return {k: float(v) for k, v in out.items()}


def train_axial(model, ids, ci):
    """Noise-rule check (t3.train_scene_axial for mixed ids): matched-detection axial error, un-augmented, no-TTA."""
    from train_micro_encoder import subset_metrics
    G = {i: np.zeros(3) for i in ids}
    _, dr = evaluate(model, ids, G, False, ci)
    md = dr[dr.matched]
    return subset_metrics(md), int(len(md))


def run_model(a, N, k):
    dev = torch.device("cuda")
    t = C.scene_table()
    G = C.gt_of(t)
    val, subsets = C.load_splits()
    tr = subsets[N]
    tst = C.test_ids(t)
    rng0 = np.random.default_rng([C.SPLIT_SEED, N, 7])
    train_sub = sorted(rng0.choice(tr, 43, replace=False).tolist())
    seed = a.seed
    torch.manual_seed(seed * 100 + k)
    np.random.seed(seed * 100 + k)
    init = P2_OUT / f"N{N}" / f"k{k}" / "physics_origin_net.pt"
    model = PhysicsOriginNet.from_checkpoint(init).to(dev)
    model.encoder.to(memory_format=torch.channels_last)
    assert sorted(model.meta["train_scenes"]) == sorted(tr), "phase 2 init trained on a different subset"
    if a.smoke:                       # pipeline check only: tiny subsets, 1 epoch, separate output dir
        tr, train_sub, val, tst = tr[:8], train_sub[:4], val[:4], tst[:4]
    model.set_grad_checkpointing(True)
    model.grad_crops = a.grad_crops
    ci = {b: pd.read_csv(C.DS[b] / "candidate_index.csv") for b in C.DS}
    s0 = t3.model_scalars(model)
    out_dir = OUT / f"N{N}" / f"k{k}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m0, n0 = train_axial(model, tr, ci)
    ax0 = m0["dir_axial_mean"]
    noise = bool(ax0 < 0.5 * t3.P2_OOF_AXIAL)
    log.info(f"[N{N} k{k}] epoch-0 train axial {ax0:.3f} deg (n={n0}) -> noise {'ON' if noise else 'OFF'} "
             f"({time.time() - t0:.0f}s); init {s0}")
    ds = SceneDS2(tr, seed, k)
    opt = torch.optim.AdamW(t3.param_groups(model, a))
    spe = math.ceil(len(tr) / a.accum)
    total = spe * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, t3.lr_lambda_factory(total, spe))
    trainable = [p for g in opt.param_groups for p in g["params"]]
    gnames = [g["name"] for g in opt.param_groups]
    hist, lr_steps = [], []
    eval_sets = {"train_sub": train_sub, "val": val, "test": tst}

    def do_eval(ep, rec):
        te = time.time()
        for nm, ids in eval_sets.items():
            rec.update(summarise_eval(evaluate(model, ids, G), nm))
        rec["s_eval"] = time.time() - te
        return rec

    hist.append(do_eval(0, {"epoch": 0, **{f"lr_{n}": g["lr"] for n, g in zip(gnames, opt.param_groups)}}))
    log.info(f"[N{N} k{k}] epoch 0 eval: val E3D {hist[0]['val_hyb_E_3D']:.2f} test E3D {hist[0]['test_hyb_E_3D']:.2f} "
             f"train_sub E3D {hist[0]['train_sub_hyb_E_3D']:.2f} ({hist[0]['s_eval']:.0f}s)")
    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    gstep = 0
    for ep in range(a.epochs):
        ds.epoch = ep
        dl = DataLoader(ds, batch_size=None, shuffle=True, num_workers=a.workers, worker_init_fn=t3.worker_init,
                        collate_fn=t3.identity, multiprocessing_context="spawn", persistent_workers=False,
                        prefetch_factor=2, generator=torch.Generator().manual_seed(seed * 1000 + 17 * k + ep))
        model.eval()
        te = time.time()
        agg, n_acc = {}, 0
        opt.zero_grad(set_to_none=True)
        for it, b in enumerate(dl):
            P = t3.perceive_train(model, b["image"].to(dev, non_blocking=True), a.grad_crops)
            if P is None:
                log.warning(f"[N{N} k{k}] {b['id']}: 0 detections, skipped")
                continue
            l_aux, pa = t3.aux_loss(model, P, b["gt"])
            Pn = t3.add_noise(P) if noise else P
            S = model.scene_features([Pn])
            pred_h, Hd = model.head(S, "hybrid")
            l3, p3 = t3.loss_3d(pred_h, Hd, b["source"], a.lam_z, a.lam_xyst)
            loss = l3 + a.lam_aux * l_aux
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss N{N} k{k} ep {ep} {b['id']}: {p3} {pa}")
            loss.backward()
            n_acc += 1
            last = (it + 1) == len(ds)
            if n_acc == a.accum or last:
                for p in trainable:
                    if p.grad is not None:
                        p.grad.div_(n_acc)
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                lr_steps.append([gstep] + [g["lr"] for g in opt.param_groups])   # LR used for this step
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                n_acc = 0
                agg.setdefault("grad_norm", []).append(gnorm)
            for kk, v in {**p3, **pa, "L3D": l3.item(), "L_aux": l_aux.item(), "loss": loss.item()}.items():
                agg.setdefault(kk, []).append(v)
        rec = {"epoch": ep + 1, **{f"train_{kk}": float(np.mean(v)) for kk, v in agg.items()},
               "s_epoch": time.time() - te, **{f"lr_{n}": g["lr"] for n, g in zip(gnames, opt.param_groups)},
               **t3.model_scalars(model), "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
        rec = do_eval(ep + 1, rec)
        hist.append(rec)
        log.info(f"[N{N} k{k}] ep {ep + 1:2d}/{a.epochs} train loss {rec['train_loss']:.3f} L3D {rec['train_L3D']:.3f} "
                 f"aux {rec['train_L_aux']:.4f} train E3D {rec['train_E_3D']:.2f} | train_sub L3D {rec['train_sub_L3D']:.3f} "
                 f"E3D {rec['train_sub_hyb_E_3D']:.2f} | val L3D {rec['val_L3D']:.3f} E3D {rec['val_hyb_E_3D']:.2f} | "
                 f"test(mon) E3D {rec['test_hyb_E_3D']:.2f} | lr_enc {rec['lr_enc_decay']:.2e} lr_st {rec['lr_st_decay']:.2e} "
                 f"| {rec['s_epoch']:.0f}s + eval {rec['s_eval']:.0f}s peak {rec['peak_mem_gb']:.2f} GB")
        (out_dir / "history.json").write_text(json.dumps(dict(history=hist), indent=1, default=float))
    train_s = time.time() - t_train
    model.grad_crops = None
    model.set_grad_checkpointing(False)
    info = dict(N=N, k=k, init=str(init), train_scenes=tr, val_scenes=val, train_sub=train_sub, epochs=a.epochs,
                opt_steps=gstep, steps_per_epoch=spe, warmup_steps=spe,
                noise_rule=dict(train_axial_mean_deg=ax0, n_matched=n0, threshold_deg=0.5 * t3.P2_OOF_AXIAL,
                                triggered=noise),
                init_scalars=s0, final_scalars=t3.model_scalars(model), train_s=train_s,
                peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                recipe={kk: getattr(a, kk) for kk in ("epochs", "accum", "grad_crops", "lr_enc", "lr_irls", "lr_st", "wd",
                                                      "lam_z", "lam_xyst", "lam_aux", "seed")})
    model.save_checkpoint(out_dir / "physics_origin_net.pt", fold=k, train_scenes=tr, val_scenes=val,
                          variant=f"stage2_phase3_N{N}", init_ckpt=str(init), phase3_info=info, history=hist,
                          created=time.strftime("%Y-%m-%d %H:%M"))
    # final evaluation: test no-TTA / TTA, val no-TTA
    te = time.time()
    ev = {}
    for nm, ids, tta in (("test", tst, False), ("test_tta", tst, True), ("val", val, False)):
        ev[nm] = evaluate(model, ids, G, tta)
    log.info(f"[N{N} k{k}] final eval {time.time() - te:.0f}s: test E3D {summarise_eval(ev['test'], 't')['t_hyb_E_3D']:.2f} "
             f"tta {summarise_eval(ev['test_tta'], 't')['t_hyb_E_3D']:.2f}")
    pickle.dump(dict(info=info, history=hist, lr_steps=np.asarray(lr_steps), lr_groups=gnames, eval=ev),
                open(out_dir / "result.pkl", "wb"))
    (out_dir / "history.json").write_text(json.dumps(dict(info=info, history=hist), indent=1, default=float))
    log.info(f"[N{N} k{k}] done: {train_s / 60:.1f} min train, peak {info['peak_mem_gb']:.2f} GB, final {info['final_scalars']}")
    del model, opt
    torch.cuda.empty_cache()


def stage_train(a):
    for k in a.models:
        if (OUT / f"N{a.N}" / f"k{k}" / "result.pkl").exists():
            log.info(f"N{a.N} k{k} done, skipping")
            continue
        run_model(a, a.N, k)


def stage_collect(a):
    rows, hist, lrs = [], [], []
    for p in sorted(OUT.glob("N*/k*/result.pkl")):
        r = pickle.load(open(p, "rb"))
        N, k = r["info"]["N"], r["info"]["k"]
        for h in r["history"]:
            hist.append(dict(N=N, k=k, **h))
        L = r["lr_steps"]
        for row in L:
            lrs.append(dict(N=N, k=k, step=int(row[0]), frac=row[0] / max(1, L[-1][0]),
                            **{f"lr_{g}": v for g, v in zip(r["lr_groups"], row[1:])}))
        for nm, df in r["eval"].items():
            for mode, pref in (("hybrid", "hyb_"), ("st", "st_")):
                q = df[["id", "gt_x", "gt_y", "gt_z", "K"]].copy()
                q["pred_x"], q["pred_y"], q["pred_z"] = df[pref + "x"], df[pref + "y"], df[pref + "z"]
                q["set"] = "test" if nm.startswith("test") else "val"
                q["tta"], q["xy_mode"], q["N"], q["k"] = nm.endswith("tta"), mode, N, k
                rows.append(q)
    sp = C.add_errors(pd.concat(rows, ignore_index=True))
    sp.to_csv(C.RES / "phase3_per_scene_single.csv", index=False)
    keys = ["set", "N", "tta", "xy_mode", "id"]
    pe = C.add_errors(sp.groupby(keys, as_index=False).agg(
        pred_x=("pred_x", "mean"), pred_y=("pred_y", "mean"), pred_z=("pred_z", "mean"), gt_x=("gt_x", "first"),
        gt_y=("gt_y", "first"), gt_z=("gt_z", "first"), n_models=("k", "nunique")))
    pe.to_csv(C.RES / "phase3_per_scene_ensemble.csv", index=False)
    pd.DataFrame(hist).to_csv(C.RES / "phase3_train_log.csv", index=False)
    pd.DataFrame(lrs).to_csv(C.RES / "phase3_lr_steps.csv", index=False)
    log.info("collected %d models", sp.groupby(["N", "k"]).ngroups)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["train", "collect"])
    ap.add_argument("--N", type=int, default=286)
    ap.add_argument("--models", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--grad-crops", type=int, default=16)
    ap.add_argument("--lr-enc", type=float, default=1e-5)
    ap.add_argument("--lr-irls", type=float, default=5e-4)
    ap.add_argument("--lr-st", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--lam-z", type=float, default=1.0)
    ap.add_argument("--lam-xyst", type=float, default=0.5)
    ap.add_argument("--lam-aux", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-name", default="stage2_phase3")
    ap.add_argument("--smoke", action="store_true", help="8 train scenes, 4 eval scenes, 1 epoch -> runs/stage2/phase3_smoke")
    a = ap.parse_args()
    a.models = [int(x) for x in a.models.split(",")]
    if a.smoke:
        global OUT
        OUT = C.RUNS / "phase3_smoke"
        a.epochs = 1
    cv2.setNumThreads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / f"logs/{a.log_name}.log"), logging.StreamHandler(sys.stdout)])
    log.info(f"args {vars(a)}")
    for s in a.stages:
        globals()[f"stage_{s}"](a)


if __name__ == "__main__":
    main()
