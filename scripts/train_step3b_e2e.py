#!/usr/bin/env python
"""Step 3B Phase 3 -- joint end-to-end fine-tuning of PhysicsOriginNet (recipe fixed a priori).

Stages
------
  smoke  fold 0, 1 epoch on 10 training scenes (finite losses, peak memory, s/step, gradient reach:
         encoder backbone / heads, gamma, eta, IRLS log-delta, STs) -> runs/step3b/phase3_e2e_smoke/.
  train  for every fold k: init from runs/step3b/phase2_frozen/fold{k}/physics_origin_net.pt,
         fine-tune on fold k's 77 training scenes, final-epoch weights ->
         runs/step3b/phase3_e2e/fold{k}/physics_origin_net.pt (+ history.json).
  eval   Phase 3 AND Phase 2 checkpoints through the identical path (cv2 image -> PhysicsOriginNet.perceive
         -> forward_from_perception, the Phase 2 equivalence path), no-TTA and 4-rot TTA, xy_mode hybrid
         and st, on each fold's val scenes; per-drop metrics on matched detections (Hungarian 4 mm on
         refined centres, as Phase 2) -> results/step3b/phase3_e2e/eval_raw.pkl.
  report results/step3b/phase3_e2e/{predictions.csv, summary.json, summary.md, per_drop_metrics.json,
         train_history.json}.

Recipe (fixed before any run; not tuned on val folds)
-----------------------------------------------------
* detector frozen (eval); encoder trainable lr 1e-5; IRLS log_gamma, log_eta, log_delta lr 5e-4; STs lr 1e-4;
  AdamW wd 0.01 (on >= 2-D weights; 0 on biases / norms / scalars); LambdaLR: linear warm-up over the
  first epoch's optimizer steps, then cosine to 0; 12 epochs x 77 training scenes; batch = 1 scene,
  gradient accumulation 4 (a trailing partial group at an epoch end is stepped with its own count);
  bf16 autocast for detector / encoder (the model's own); grad-norm clip 1.0.
* The whole model runs in eval mode during training (gradients on): the ConvNeXt has only LayerNorm (no
  running stats), so eval mode only switches off stochastic depth (drop_path 0.1) and the Dropout(0.1)
  layers of the neck / validity head; the STs have no dropout.
* Memory: grad_crops = 16 random crops per scene carry gradient (rest no_grad), encoder gradient
  checkpointing on.
* Augmentation: scene_augment default_train_augment components (DropletDropout p 0.5, range 0.15-0.30;
  random D4; RandomShiftPad 200 px) re-drawn every epoch, EXCEPT that D4 is restricted to the
  page-shape-preserving subgroup {identity, rot180, hflip, vflip}: the Phase 2 STs use absolute page
  coordinates as features and were trained with exactly this group, and test pages are always portrait,
  so 90-degree rotations (landscape 297 x 210 mm pages) would only feed the ST out-of-domain inputs.
* Loss (mm-scale 3D terms): SmoothL1(beta 2 mm, summed over x, y) on hybrid XY (= IRLS XY) +
  1.0 * SmoothL1(beta 2 mm) on Z (Z_med + ST z residual) + 0.5 * SmoothL1(beta 2 mm, summed over x, y)
  on the ST-mode XY + 1.0 * L_micro_aux, where L_micro_aux is exactly the Phase 2 (micro_refine) loss:
  Step 3A compute_loss (heteroscedastic direction cos + 0.5 axial, alpha, log W, log L, log1p tail /
  spine / sat with the encoder's Step 3A scalers) + 1.0 * SmoothL1(beta 0.05 mm) centre delta (positives)
  + 0.5 * BCE(valid_logit) with unmatched detections as negatives, computed on the gradient-carrying
  crops; positives = detections Hungarian-matched (4 mm, raw detected centres) to the augmented scene's
  candidate drops (GT centres / directions transformed by the augmentation, from the label json via
  scene_augment.load_scene -- the same drops as candidate_index.csv).
* In-sample robustness rule: before training each fold, the training-scene (un-augmented, no-TTA)
  matched-detection axial direction error of the Phase 2 encoder is measured; if it is < 0.5 x 1.26 deg
  (the Phase 2 OOF axial error) the training forward adds Gaussian noise to the encoder outputs before
  IRLS / ST: direction rotated by N(0, 1 deg), log W and log L + N(0, 0.01).  Logged per fold.
"""
from __future__ import annotations

import argparse
import faulthandler
import signal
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
import eval_step3a_3d as e3  # noqa: E402
from phase2_frozen import hungarian, load_image  # noqa: E402
from scene_augment import D4, Compose, DropletDropout, RandomApply, RandomShiftPad, load_scene  # noqa: E402
from train_micro_encoder import compute_loss, subset_metrics, wrap_deg  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from models.micro_encoder import roi_crops  # noqa: E402
from models.physics_origin_net import ENC_KEYS, PhysicsOriginNet, mm_to_px, paper_colour, px_to_mm  # noqa: E402

P2_RUNS = ROOT / "runs/step3b/phase2_frozen"
P2_RES = ROOT / "results/step3b/phase2_frozen"
RUNS = ROOT / "runs/step3b/phase3_e2e"
RES = ROOT / "results/step3b/phase3_e2e"
DS = ROOT / "data/drive_raw/expanded_public_trial_2500_20261111-105236"
SCENES_CSV = ROOT / "data/meta/scenes_canonical.csv"
MATCH_MM = 4.0
P2_OOF_AXIAL = 1.26
GT_KEYS = ["direction_deg", "impact_angle_deg", "width_mm", "length_mm", "tail_length_mm", "spine_count",
           "satellite_count"]
log = logging.getLogger("p3")


# ============================================================================ data
class PortraitD4(D4):
    """D4 restricted to {identity, rot180, hflip, vflip} (page shape preserved)."""

    def __call__(self, sample, rng):
        self.k = int(rng.choice([0, 2, 4, 5]))
        return super().__call__(sample, rng)


def portrait_d4():
    return PortraitD4()


def train_augment():
    return Compose([RandomApply(DropletDropout(p_range=(0.15, 0.30)), 0.5), portrait_d4(), RandomShiftPad(200)])


class SceneDS(Dataset):
    def __init__(self, scene_ids, seed, fold, augment=True):
        self.ids = list(scene_ids)
        self.seed, self.fold, self.augment = seed, fold, augment
        self.epoch = 0
        self.aug = train_augment()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        si = self.ids[i]
        s = load_scene(si)
        if self.augment:
            rng = np.random.default_rng([self.seed, self.fold, self.epoch, si])
            s = self.aug(s, rng)
        d = s["drops"]
        c = d["candidate"].astype(bool)
        assert s["image"].shape[:2] == (2970, 2100), s["image"].shape
        gt = {"center_mm": d["center_mm"][c].astype(np.float64)}
        for k in GT_KEYS:
            gt[k] = d[k][c].astype(np.float64)
        return dict(scene_index=si, image=torch.from_numpy(np.ascontiguousarray(s["image"])),
                    source=s["source_mm"].astype(np.float64), gt=gt,
                    history=[h.get("name", h.get("op")) for h in s["history"]])


def identity(x):
    return x


def worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def splits():
    return e3.splits()


# ============================================================================ model helpers
def encode_train(model, crops, m):
    """Like PhysicsOriginNet.encode but also returns Step 3A raw head outputs; m random crops carry grad.
    Returns (out dict incl. 'raw', bool grad mask (K,))."""
    K, dev = crops.shape[0], crops.device
    enc, cs = model.encoder, model.config["enc_chunk"]
    keys = ENC_KEYS + ["emb", "raw"]

    def run(x, grad):
        outs = []
        for i in range(0, x.shape[0], cs):
            xb = x[i:i + cs].contiguous(memory_format=torch.channels_last)
            with torch.set_grad_enabled(grad), model._autocast(dev):
                o = enc(xb, return_raw=True)
            outs.append({k: o[k].float() for k in keys})
        return {k: torch.cat([o[k] for o in outs]) for k in keys}

    gmask = torch.zeros(K, dtype=torch.bool, device=dev)
    if m >= K:
        gmask[:] = True
        return run(crops, True), gmask
    perm = torch.randperm(K, device=dev)
    ig, ing = perm[:m], perm[m:]
    og = run(crops[ig], True)
    with torch.no_grad():
        on = run(crops[ing], False)
    out = {}
    for k in on:
        full = on[k].new_zeros((K,) + on[k].shape[1:]).index_copy(0, ing, on[k])
        out[k] = full.index_copy(0, ig, og[k])
    gmask[ig] = True
    return out, gmask


def perceive_train(model, img_u8, m):
    """img (H,W,3) uint8 cuda -> perception dict (as perceive_one) + raw + grad mask."""
    x = img_u8.permute(2, 0, 1).float()[None] / 255.0
    (c, p), = model.detect(x)
    H = x.shape[-2]
    pad = paper_colour(x[0])
    K = len(p)
    if K == 0:
        return None
    crops = roi_crops(x[0], c, model.config["crop"], pad)
    o, gmask = encode_train(model, crops, m)
    p_raw_mm = px_to_mm(c.float(), H)
    p_ref_mm = p_raw_mm + o["center_delta_mm"]
    return dict(p_raw_px=c.float(), p_raw_mm=p_raw_mm, p_ref_mm=p_ref_mm, p_ref_px=mm_to_px(p_ref_mm, H),
                conf=p.float(), valid_prob=torch.sigmoid(o["valid_logit"]), paper_rgb=pad, img_h=H,
                gmask=gmask, **o)


def add_noise(P, dir_sd_deg=1.0, logwl_sd=0.01):
    P = dict(P)
    u = P["unit_dir"]
    a = torch.randn(u.shape[0], device=u.device) * math.radians(dir_sd_deg)
    ca, sa = torch.cos(a), torch.sin(a)
    P["unit_dir"] = torch.stack([u[:, 0] * ca - u[:, 1] * sa, u[:, 0] * sa + u[:, 1] * ca], 1)
    P["log_W"] = P["log_W"] + torch.randn_like(P["log_W"]) * logwl_sd
    P["log_L"] = P["log_L"] + torch.randn_like(P["log_L"]) * logwl_sd
    return P


def aux_loss(model, P, gt, w_ctr=1.0, w_val=0.5):
    """Phase 2 micro_refine loss on gradient-carrying crops; Hungarian 4 mm on raw detected centres."""
    dev = P["conf"].device
    raw_mm = P["p_raw_mm"].detach().cpu().numpy().astype(np.float64)
    m, _ = hungarian(raw_mm, gt["center_mm"], MATCH_MM)
    K = raw_mm.shape[0]
    lab = torch.zeros(K, device=dev)
    gi = torch.full((K,), -1, dtype=torch.long)
    if len(m):
        lab[m[:, 0]] = 1.0
        gi[m[:, 0]] = torch.as_tensor(m[:, 1])
    g = P["gmask"]
    parts = {"n_match": int(len(m)), "n_det": K}
    l_val = F.binary_cross_entropy_with_logits(P["valid_logit"][g], lab[g])
    loss = w_val * l_val
    parts["bce"] = l_val.item()
    pos = (g & (lab > 0.5)).cpu()
    if pos.any():
        idx = torch.nonzero(pos)[:, 0]
        j = gi[idx].numpy()
        th = np.radians(gt["direction_deg"][j])
        t = np.stack([np.cos(th), np.sin(th), gt["impact_angle_deg"][j], np.log(gt["width_mm"][j]),
                      np.log(gt["length_mm"][j]), np.log1p(gt["tail_length_mm"][j]), np.log1p(gt["spine_count"][j]),
                      np.log1p(gt["satellite_count"][j])], 1)
        t = torch.tensor(t, dtype=torch.float32, device=dev)
        idx = idx.to(dev)
        l3a, p3a = compute_loss(P["raw"][idx], t, model.encoder.mu, model.encoder.sd)
        tgt_d = torch.tensor(gt["center_mm"][j], dtype=torch.float32, device=dev) - P["p_raw_mm"][idx]
        l_ctr = F.smooth_l1_loss(P["center_delta_mm"][idx], tgt_d, beta=0.05)
        loss = loss + l3a + w_ctr * l_ctr
        parts.update(p3a)
        parts["ctr"] = l_ctr.item()
    return loss, parts


def loss_3d(pred_h, Hd, gt_xyz, lam_z=1.0, lam_xyst=0.5, beta=2.0):
    g = torch.as_tensor(gt_xyz, dtype=torch.float64, device=pred_h.device)[None]
    l_xy = F.smooth_l1_loss(Hd["irls_xyz"][:, :2], g[:, :2], beta=beta, reduction="sum")
    l_z = F.smooth_l1_loss(Hd["st_xyz"][:, 2], g[:, 2], beta=beta, reduction="sum")
    l_xyst = F.smooth_l1_loss(Hd["st_xyz"][:, :2], g[:, :2], beta=beta, reduction="sum")
    loss = l_xy + lam_z * l_z + lam_xyst * l_xyst
    e = (pred_h.detach()[0] - g[0]).cpu().numpy()
    return loss.float(), {"l_xy": l_xy.item(), "l_z": l_z.item(), "l_xyst": l_xyst.item(),
                          "E_3D": float(np.linalg.norm(e)), "E_XY": float(np.hypot(*e[:2])), "dZ": float(e[2])}


def param_groups(model, a):
    groups = {k: [] for k in ("ed", "en", "irls", "sd", "sn")}
    names = {}
    for n, p in model.named_parameters():
        if not p.requires_grad or n.startswith("detector."):
            continue
        if n.startswith("encoder."):
            k = "ed" if p.ndim >= 2 else "en"
        elif n in ("log_gamma", "log_eta", "irls.log_delta"):
            k = "irls"
        elif n.startswith("sts."):
            k = "sd" if p.ndim >= 2 else "sn"
        else:
            raise ValueError(n)
        groups[k].append(p)
        names.setdefault(k, []).append(n)
    assert len(groups["irls"]) == 3, names.get("irls")
    pg = [dict(params=groups["ed"], lr=a.lr_enc, weight_decay=a.wd, name="enc_decay"),
          dict(params=groups["en"], lr=a.lr_enc, weight_decay=0.0, name="enc_nodecay"),
          dict(params=groups["irls"], lr=a.lr_irls, weight_decay=0.0, name="irls"),
          dict(params=groups["sd"], lr=a.lr_st, weight_decay=a.wd, name="st_decay"),
          dict(params=groups["sn"], lr=a.lr_st, weight_decay=0.0, name="st_nodecay")]
    return pg


def grad_report(model):
    def gn(ps):
        g = [p.grad.detach().float().norm() ** 2 for p in ps if p.grad is not None]
        return float(torch.stack(g).sum().sqrt()) if g else 0.0
    enc_bb = [p for n, p in model.encoder.named_parameters() if n.startswith("bb.")]
    enc_bb_first = [p for n, p in model.encoder.named_parameters() if n.startswith("bb.stem")]
    enc_head = [p for n, p in model.encoder.named_parameters() if not n.startswith("bb.")]
    return {"enc_backbone": gn(enc_bb), "enc_stem": gn(enc_bb_first), "enc_heads": gn(enc_head),
            "log_gamma": gn([model.log_gamma]), "log_eta": gn([model.log_eta]), "irls_log_delta": gn([model.irls.log_delta]),
            "sts": gn(list(model.sts.parameters())), "detector": gn(list(model.detector.parameters()))}


def model_scalars(model):
    return {"gamma": float(model.gamma.detach()), "eta": float(model.eta.detach()), "delta_deg": float(model.irls.log_delta.detach().exp())}


# ============================================================================ per-drop measurement
def match_frame(P, si, ci):
    """perception dict (no grad) + GT -> per-detection DataFrame (Hungarian 4 mm on refined centres)."""
    K = int(P["conf"].shape[0])
    g = ci[ci.scene_index == si].sort_values("drop_id")
    gxy = g[["center_mm_x", "center_mm_y"]].to_numpy(float)
    ref = P["p_ref_mm"].detach().cpu().numpy().astype(np.float64)
    raw = P["p_raw_mm"].detach().cpu().numpy().astype(np.float64)
    G = lambda k: P[k].detach().float().cpu().numpy().astype(np.float64)  # noqa: E731
    u = G("unit_dir") if K else np.zeros((0, 2))
    df = pd.DataFrame(dict(scene_index=si, det_id=np.arange(K), conf=G("conf") if K else [],
                           valid_prob=G("valid_prob") if K else [],
                           x_mm_raw=raw[:, 0], y_mm_raw=raw[:, 1], x_mm_ref=ref[:, 0], y_mm_ref=ref[:, 1]))
    if K:
        df["pred_direction_deg"] = wrap_deg(np.degrees(np.arctan2(u[:, 1], u[:, 0])))
        df["pred_log_var"] = G("log_var")
        df["pred_impact_angle_deg"] = G("alpha_deg")
        df["pred_width_mm"], df["pred_length_mm"] = np.exp(G("log_W")), np.exp(G("log_L"))
        df["pred_tail_length_mm"] = np.expm1(G("log1p_tail"))
        df["pred_spine_count"], df["pred_satellite_count"] = np.expm1(G("log1p_spine")), np.expm1(G("log1p_sat"))
    m, _ = hungarian(ref, gxy, MATCH_MM)
    df["matched"] = False
    df.loc[m[:, 0], "matched"] = True
    for c in GT_KEYS + ["center_mm_x", "center_mm_y"]:
        df["gt_" + c] = np.nan
        df.loc[m[:, 0], "gt_" + c] = g[c].to_numpy()[m[:, 1]]
    df["overlap"] = False
    df["n_gt"] = len(g)
    return df


@torch.no_grad()
def train_scene_axial(model, scene_ids, ci, dev):
    model.eval()
    rows = []
    for si in scene_ids:
        img = torch.from_numpy(load_image(si)).permute(2, 0, 1).to(dev)
        P = model.perceive(img)[0]
        rows.append(match_frame(P, si, ci))
    df = pd.concat(rows, ignore_index=True)
    md = df[df.matched]
    return subset_metrics(md), int(len(md))


def drop_report(df):
    from sklearn.metrics import roc_auc_score
    m = df[df.matched]
    keys = ["n", "dir_axial_mean", "dir_axial_median", "flip_rate", "frac_axial_lt3", "alpha_mae",
            "width_relerr_median_pct", "length_relerr_median_pct", "tail_relerr_median_pct", "spine_mae", "sat_mae",
            "logvar_vs_axialerr_spearman"]
    sm = subset_metrics(m)
    out = {k: sm.get(k) for k in keys}
    for nm, (cx, cy) in {"raw": ("x_mm_raw", "y_mm_raw"), "refined": ("x_mm_ref", "y_mm_ref")}.items():
        e = np.hypot(m[cx] - m.gt_center_mm_x, m[cy] - m.gt_center_mm_y)
        out[f"centre_err_{nm}_mean_mm"] = float(e.mean())
        out[f"centre_err_{nm}_p99_mm"] = float(np.quantile(e, 0.99))
    out["n_det"], out["n_matched"] = int(len(df)), int(len(m))
    out["valid_prob_matched_mean"] = float(m.valid_prob.mean())
    out["valid_prob_unmatched_mean"] = float(df[~df.matched].valid_prob.mean()) if (~df.matched).any() else None
    out["valid_auc"] = float(roc_auc_score(df.matched, df.valid_prob)) if (~df.matched).any() else None
    return out


# ============================================================================ training
def lr_lambda_factory(total, warm):
    def f(st):
        if st < warm:
            return (st + 1) / warm
        p = (st - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return f


def run_fold(a, fold, out_dir, max_scenes=0, epochs=None):
    dev = torch.device("cuda")
    epochs = epochs or a.epochs
    tr, va = splits()[fold]
    assert not set(tr) & set(va)
    if max_scenes:
        tr = tr[:max_scenes]
    torch.manual_seed(a.seed * 100 + fold)
    np.random.seed(a.seed * 100 + fold)
    init = P2_RUNS / f"fold{fold}/physics_origin_net.pt"
    model = PhysicsOriginNet.from_checkpoint(init).to(dev)
    model.encoder.to(memory_format=torch.channels_last)
    assert sorted(model.meta["train_scenes"]) == sorted(splits()[fold][0]), "phase 2 fold mismatch"
    model.set_grad_checkpointing(True)
    model.grad_crops = a.grad_crops
    ci = pd.read_csv(DS / "candidate_index.csv")
    s0 = model_scalars(model)
    # ---- in-sample check -> noise rule (fixed: noise iff train axial < 0.5 * Phase 2 OOF axial)
    t0 = time.time()
    m0, n0 = train_scene_axial(model, tr, ci, dev)
    ax0 = m0["dir_axial_mean"]
    noise = bool(ax0 < 0.5 * P2_OOF_AXIAL)
    log.info(f"[fold {fold}] epoch-0 training-scene axial error (Phase 2 encoder, matched detections n={n0}, no-TTA): "
             f"mean {ax0:.3f} deg (median {m0['dir_axial_median']:.3f}); Phase 2 OOF {P2_OOF_AXIAL:.2f} deg -> threshold "
             f"{0.5 * P2_OOF_AXIAL:.3f} deg -> noise {'ON' if noise else 'OFF'} ({time.time() - t0:.0f}s); init {s0}")
    ds = SceneDS(tr, a.seed, fold, augment=True)
    opt = torch.optim.AdamW(param_groups(model, a))
    spe = math.ceil(len(tr) / a.accum)
    total = spe * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total, spe))
    trainable = [p for g in opt.param_groups for p in g["params"]]
    hist = []
    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    gstep = 0
    first_grads = None
    for ep in range(epochs):
        ds.epoch = ep
        dl = DataLoader(ds, batch_size=None, shuffle=True, num_workers=a.workers, worker_init_fn=worker_init, collate_fn=identity,
                        multiprocessing_context="spawn", persistent_workers=False,
                        prefetch_factor=2, generator=torch.Generator().manual_seed(a.seed * 1000 + 17 * fold + ep))
        model.eval()                      # eval mode + grads: no drop_path / dropout; LN has no stats
        te = time.time()
        agg, n_acc, step_times = {}, 0, []
        opt.zero_grad(set_to_none=True)
        for it, b in enumerate(dl):
            ts = time.time()
            P = perceive_train(model, b["image"].to(dev, non_blocking=True), a.grad_crops)
            if P is None:
                log.warning(f"[fold {fold}] scene {b['scene_index']}: 0 detections, skipped")
                continue
            l_aux, pa = aux_loss(model, P, b["gt"])
            Pn = add_noise(P) if noise else P
            S = model.scene_features([Pn])
            pred_h, Hd = model.head(S, "hybrid")
            l3, p3 = loss_3d(pred_h, Hd, b["source"], a.lam_z, a.lam_xyst)
            loss = l3 + a.lam_aux * l_aux
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss fold {fold} ep {ep} scene {b['scene_index']}: {p3} {pa}")
            loss.backward()
            n_acc += 1
            if first_grads is None:
                first_grads = grad_report(model)
                log.info(f"[fold {fold}] first-scene loss magnitudes: L3D {l3.item():.3f} ({p3}) | aux "
                         f"{l_aux.item():.4f} ({pa}) | total {loss.item():.3f}")
                log.info(f"[fold {fold}] first-scene grad norms: {first_grads}")
            last = (it + 1) == len(ds)
            if n_acc == a.accum or last:
                for p in trainable:
                    if p.grad is not None:
                        p.grad.div_(n_acc)
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                n_acc = 0
                agg.setdefault("grad_norm", []).append(gnorm)
            for k, v in {**p3, **pa, "L3D": l3.item(), "L_aux": l_aux.item(), "loss": loss.item()}.items():
                agg.setdefault(k, []).append(v)
            torch.cuda.synchronize()
            step_times.append(time.time() - ts)
        rec = {"epoch": ep + 1, **{k: float(np.mean(v)) for k, v in agg.items()},
               "E_3D_median": float(np.median(agg["E_3D"])), "s_epoch": time.time() - te,
               "s_per_scene_gpu": float(np.mean(step_times)), "lr_enc": opt.param_groups[0]["lr"],
               "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30, **model_scalars(model)}
        hist.append(rec)
        log.info(f"[fold {fold}] ep {ep + 1:2d}/{epochs} loss {rec['loss']:.3f} L3D {rec['L3D']:.3f} (xy {rec['l_xy']:.3f} "
                 f"z {rec['l_z']:.3f} xyst {rec['l_xyst']:.3f}) aux {rec['L_aux']:.4f} (bce {rec['bce']:.4f} dir_unc "
                 f"{rec.get('dir_unc', float('nan')):.4f} reg {rec.get('reg', float('nan')):.4f} ctr {rec.get('ctr', float('nan')):.4f}) "
                 f"train E_3D {rec['E_3D']:.2f} (med {rec['E_3D_median']:.2f}) E_XY {rec['E_XY']:.2f} | gn "
                 f"{rec.get('grad_norm', float('nan')):.2f} | gamma {rec['gamma']:.3f} eta {rec['eta']:.3f} delta "
                 f"{rec['delta_deg']:.3f} | {rec['s_epoch']:.0f}s ({rec['s_per_scene_gpu']:.2f} s/scene) peak "
                 f"{rec['peak_mem_gb']:.2f} GB")
    train_s = time.time() - t_train
    info = dict(fold=fold, init=str(init), train_scenes=tr, val_scenes=va, epochs=epochs, opt_steps=gstep,
                noise_rule=dict(train_axial_mean_deg=ax0, train_axial_median_deg=m0["dir_axial_median"], n_matched=n0,
                                p2_oof_axial_deg=P2_OOF_AXIAL, threshold_deg=0.5 * P2_OOF_AXIAL, triggered=noise),
                init_scalars=s0, final_scalars=model_scalars(model), first_grad_norms=first_grads,
                train_s=train_s, peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                recipe={k: getattr(a, k) for k in ("epochs", "accum", "grad_crops", "lr_enc", "lr_irls", "lr_st", "wd",
                                                   "lam_z", "lam_xyst", "lam_aux", "seed")})
    model.grad_crops = None
    model.set_grad_checkpointing(False)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(out_dir / "physics_origin_net.pt", fold=fold, train_scenes=splits()[fold][0], val_scenes=va,
                          variant="phase3_e2e", init_ckpt=str(init), phase3_info=info, history=hist,
                          created=time.strftime("%Y-%m-%d %H:%M"))
    (out_dir / "history.json").write_text(json.dumps(dict(info=info, history=hist), indent=1, default=float))
    log.info(f"[fold {fold}] done: {train_s / 60:.1f} min, peak {info['peak_mem_gb']:.2f} GB, final {info['final_scalars']}")
    del model, opt
    torch.cuda.empty_cache()
    return info, hist


def stage_smoke(a):
    info, hist = run_fold(a, 0, ROOT / "runs/step3b/phase3_e2e_smoke/fold0", max_scenes=10, epochs=1)
    log.info(f"SMOKE: {json.dumps({'first_grad_norms': info['first_grad_norms'], 'peak_mem_gb': info['peak_mem_gb'], 's_per_scene': hist[-1]['s_per_scene_gpu'], 'loss': hist[-1]['loss'], 'final_scalars': info['final_scalars']}, default=float)}")


def stage_train(a):
    for k in a.folds:
        if a.skip_done and (RUNS / f"fold{k}/physics_origin_net.pt").exists():
            log.info(f"fold {k} done, skipping")
            continue
        run_fold(a, k, RUNS / f"fold{k}")


# ============================================================================ evaluation
def stage_eval(a):
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    ci = pd.read_csv(DS / "candidate_index.csv")
    sc = pd.read_csv(SCENES_CSV).set_index("scene_index")
    preds, drops = [], []
    for f in a.folds:
        va = splits()[f][1]
        for tag, ck in (("phase2", P2_RUNS / f"fold{f}/physics_origin_net.pt"),
                        ("phase3", RUNS / f"fold{f}/physics_origin_net.pt")):
            model = PhysicsOriginNet.from_checkpoint(ck).to(dev).eval()
            model.encoder.to(memory_format=torch.channels_last)
            for si in va:
                img = torch.from_numpy(load_image(si)).permute(2, 0, 1).to(dev)
                gt = sc.loc[si, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy(np.float64)
                with torch.no_grad():
                    for tta in (False, True):
                        P = model.perceive(img, tta=tta)
                        for mode in ("hybrid", "st"):
                            p = model.forward_from_perception(P, xy_mode=mode)[0].double().cpu().numpy()
                            preds.append(dict(fold=f, scene_index=si, model=tag, tta=tta, xy_mode=mode,
                                              method=f"{tag}_{mode}{'_tta' if tta else ''}", pred_x=p[0], pred_y=p[1],
                                              pred_z=p[2], gt_x=gt[0], gt_y=gt[1], gt_z=gt[2], K=int(P[0]["conf"].shape[0])))
                        if not tta:
                            d = match_frame(P[0], si, ci)
                            d["fold"], d["model"] = f, tag
                            drops.append(d)
            log.info(f"eval fold {f} {tag}: {len(va)} val scenes done")
            del model
            torch.cuda.empty_cache()
    RES.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(preds=pd.DataFrame(preds), drops=pd.concat(drops, ignore_index=True)), open(RES / "eval_raw.pkl", "wb"))
    log.info("wrote eval_raw.pkl")


# ============================================================================ report
def stage_report(a):
    from scipy.stats import wilcoxon
    raw = pickle.load(open(RES / "eval_raw.pkl", "rb"))
    pr, dr = raw["preds"], raw["drops"]
    cols = ["fold", "scene_index", "method", "model", "tta", "xy_mode", "pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]
    pr[cols].sort_values(["method", "fold", "scene_index"]).to_csv(RES / "predictions.csv", index=False)
    methods = [f"{m}_{x}{t}" for m in ("phase3", "phase2") for t in ("", "_tta") for x in ("hybrid", "st")]
    summ = {"methods": {}}
    for meth in methods:
        g = pr[pr.method == meth].sort_values("scene_index")
        summ["methods"][meth] = e3.metrics(g)
    # ---- reproduction of results/step3b/phase2_frozen/predictions.csv (P2, no-TTA)
    ref = pd.read_csv(P2_RES / "predictions.csv")
    ref = ref[ref.variant == "P2"]
    rep = {}
    for mode in ("hybrid", "st"):
        a_ = pr[pr.method == f"phase2_{mode}"].set_index("scene_index").sort_index()
        b_ = ref[ref.method == mode].set_index("scene_index").reindex(a_.index)
        d = np.abs(a_[["pred_x", "pred_y", "pred_z"]].to_numpy() - b_[["pred_x", "pred_y", "pred_z"]].to_numpy())
        rep[mode] = {"max_abs_diff_mm": float(d.max()), "mean_abs_diff_mm": float(d.mean()), "n": int(len(a_))}
    summ["phase2_reproduction"] = rep
    # ---- paired per-scene comparisons
    def e3d(meth):
        g = pr[pr.method == meth].set_index("scene_index").sort_index()
        return np.sqrt((g.pred_x - g.gt_x) ** 2 + (g.pred_y - g.gt_y) ** 2 + (g.pred_z - g.gt_z) ** 2)
    pairs = {}
    for x in ("hybrid", "st", "hybrid_tta", "st_tta"):
        p3, p2 = e3d(f"phase3_{x}"), e3d(f"phase2_{x}")
        d = (p3 - p2).to_numpy()
        w = wilcoxon(p3.to_numpy(), p2.to_numpy())
        pairs[x] = {"n": int(len(d)), "mean_diff_mm": float(d.mean()), "median_diff_mm": float(np.median(d)),
                    "frac_improved": float((d < 0).mean()), "wilcoxon_stat": float(w.statistic),
                    "wilcoxon_p": float(w.pvalue)}
    summ["paired_phase3_vs_phase2_E3D"] = pairs
    # ---- per-drop
    pdm = {}
    for tag in ("phase2", "phase3"):
        q = dr[dr.model == tag]
        pdm[tag] = {"pooled": drop_report(q), "per_fold": {int(f): drop_report(g) for f, g in q.groupby("fold")}}
    (RES / "per_drop_metrics.json").write_text(json.dumps(pdm, indent=1, default=float))
    # ---- training history + scalars
    th, info = {}, {}
    for f in a.folds:
        h = json.loads((RUNS / f"fold{f}/history.json").read_text())
        th[f], info[f] = h["history"], h["info"]
    (RES / "train_history.json").write_text(json.dumps({"history": th, "info": info}, indent=1, default=float))
    summ["learned_scalars"] = {f: {"init": info[f]["init_scalars"], "final": info[f]["final_scalars"]} for f in info}
    summ["noise_rule"] = {f: info[f]["noise_rule"] for f in info}
    summ["train_time_min"] = {f: info[f]["train_s"] / 60 for f in info}
    summ["peak_mem_gb"] = {f: info[f]["peak_mem_gb"] for f in info}
    lat = RES / "infer_fold0.json"
    if lat.exists():
        summ["latency"] = json.loads(lat.read_text())
    summ["notes"] = __doc__
    (RES / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    # ---- markdown
    fmt = e3.fmt
    M = summ["methods"]
    md = ["# Step 3B Phase 3 -- joint end-to-end fine-tuning of PhysicsOriginNet", "",
          "Cell: mean ± std of the 5 fold means (pooled median), mm, 96 val scenes. All rows evaluated through the "
          "identical path (cv2 image -> PhysicsOriginNet.perceive -> forward_from_perception). Phase 2 TTA rows = Phase 2 "
          "checkpoint (no-TTA-trained STs) on 4-rot TTA encoder outputs (not the separately trained P2_tta STs).", "",
          "| model | xy | TTA | E_XY | E_Z | **E_3D** | Z bias mean / median |", "|---|---|---|---|---|---|---|"]
    for meth in methods:
        m = M[meth]
        tag, rest = meth.split("_", 1)
        md.append(f"| {tag} | {rest.replace('_tta', '')} | {'yes' if 'tta' in rest else 'no'} | {fmt(m['E_XY'])} | "
                  f"{fmt(m['E_Z'])} | **{fmt(m['E_3D'])}** | {m['z_bias']['mean']:+.2f} / {m['z_bias']['median']:+.2f} |")
    md += ["", "Per fold (no-TTA; fold means, mm): E_XY / E_Z / E_3D / signed Z bias", "",
           "| fold | P3 hybrid | P2 hybrid | P3 ST-XY | P2 ST-XY |", "|---|---|---|---|---|"]
    per_fold = {}
    for f in sorted(pr.fold.unique()):
        cells = []
        for meth in ("phase3_hybrid", "phase2_hybrid", "phase3_st", "phase2_st"):
            g = pr[(pr.method == meth) & (pr.fold == f)]
            exy, dz, e3_ = e3.errs(g)
            per_fold.setdefault(meth, {})[int(f)] = dict(E_XY=float(exy.mean()), E_Z=float(np.abs(dz).mean()),
                                                         E_3D=float(e3_.mean()), z_bias=float(dz.mean()))
            cells.append(f"{exy.mean():.2f} / {np.abs(dz).mean():.2f} / {e3_.mean():.2f} / {dz.mean():+.2f}")
        md.append(f"| {f} | " + " | ".join(cells) + " |")
    summ["per_fold"] = per_fold
    (RES / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    md += ["",
        "## Paired per-scene E_3D, Phase 3 - Phase 2 (Wilcoxon signed-rank, two-sided)", "",
        "| xy / TTA | mean diff mm | median diff mm | frac improved | p |", "|---|---|---|---|---|"]
    for x, p in pairs.items():
        md.append(f"| {x} | {p['mean_diff_mm']:+.3f} | {p['median_diff_mm']:+.3f} | {p['frac_improved']:.2f} | "
                  f"{p['wilcoxon_p']:.3g} |")
    md += ["", f"Phase 2 reproduction vs results/step3b/phase2_frozen/predictions.csv (P2): "
           + ", ".join(f"{k} max |diff| {v['max_abs_diff_mm']:.2e} mm" for k, v in rep.items()), "",
           "## Learned IRLS scalars and noise rule", "",
           "| fold | gamma init→final | eta init→final | delta° init→final | train axial° (epoch 0) | noise | train min | peak GB |",
           "|---|---|---|---|---|---|---|---|"]
    for f in sorted(info):
        i0, i1, nr = info[f]["init_scalars"], info[f]["final_scalars"], info[f]["noise_rule"]
        md.append(f"| {f} | {i0['gamma']:.3f}→{i1['gamma']:.3f} | {i0['eta']:.3f}→{i1['eta']:.3f} | "
                  f"{i0['delta_deg']:.2f}→{i1['delta_deg']:.2f} | {nr['train_axial_mean_deg']:.3f} | "
                  f"{'ON' if nr['triggered'] else 'off'} | {info[f]['train_s'] / 60:.1f} | {info[f]['peak_mem_gb']:.2f} |")
    md += ["", "## Per-drop metrics on matched val detections (no-TTA; forgetting check)", "",
           "| model | n matched | axial mean/med ° | flip % | α MAE ° | W rel med % | L rel med % | tail rel med % | ctr err ref mm | valid AUC |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for tag in ("phase2", "phase3"):
        q = pdm[tag]["pooled"]
        md.append(f"| {tag} | {q['n_matched']} | {q['dir_axial_mean']:.3f}/{q['dir_axial_median']:.3f} | "
                  f"{100 * q['flip_rate']:.2f} | {q['alpha_mae']:.3f} | {q['width_relerr_median_pct']:.2f} | "
                  f"{q['length_relerr_median_pct']:.2f} | {q['tail_relerr_median_pct']:.2f} | "
                  f"{q['centre_err_refined_mean_mm']:.3f} | {q['valid_auc'] if q['valid_auc'] is None else round(q['valid_auc'], 4)} |")
    md += ["", "## Training curves (train-scene, augmented, mean per epoch: L3D / train hybrid E_3D mm)", ""]
    for f in sorted(th):
        md.append(f"- fold {f}: " + ", ".join(f"{r['L3D']:.2f}/{r['E_3D']:.2f}" for r in th[f]))
    if "latency" in summ:
        L = summ["latency"]
        t = L["latency_ms"]
        md += ["", f"## Latency (scripts/infer_single_image.py, Phase 3 fold 0, val scene {L.get('scene_index')}, K = {L['K']})",
               "", f"Batch-1 on {t['gpu']} (bf16): mean {t['mean']:.1f} ms, median {t['median']:.1f} ms; stages (synced, mean): "
               + ", ".join(f"{k} {v['mean']:.1f}" for k, v in t["stages"].items()) + f" ms; peak {t['peak_mem_gb']:.2f} GB."]
    md += ["", "Recipe: see summary.json['notes'] / scripts/train_step3b_e2e.py docstring. Checkpoints: "
           "runs/step3b/phase3_e2e/fold{k}/physics_origin_net.pt (final epoch)."]
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    log.info("\n" + (RES / "summary.md").read_text())


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["smoke", "train", "eval", "report"])
    ap.add_argument("--folds", default="0,1,2,3,4")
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
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args()
    a.folds = [int(x) for x in a.folds.split(",")]
    cv2.setNumThreads(1)
    faulthandler.register(signal.SIGUSR1)
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs/train_step3b_e2e.log"), logging.StreamHandler(sys.stdout)])
    log.info(f"args {vars(a)}")
    for s in a.stages:
        t0 = time.time()
        log.info(f"==== stage {s}")
        globals()[f"stage_{s}"](a)
        log.info(f"==== stage {s} done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
