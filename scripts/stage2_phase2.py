#!/usr/bin/env python
"""Stage 2 -- Phase 2 retrain (frozen detector_k + encoder_k, Set Transformer + IRLS) on more data,
learning curve and per-epoch train / val / LR logging.

Model k (k = 0..4) = detector_k + micro_refine encoder_k of the old 5-fold CV (frozen, unchanged) + an ST
ensemble of 3 seeds trained on N training scenes.  Same protocol as scripts/phase2_frozen.py variant P2
(SmoothL1 on normalised residual targets, AdamW lr 1e-3 wd 1e-2, batch 16, 600 epochs, per-step
CosineAnnealingLR to 0 (no warm-up), drop subsampling U(0.6, 1) + {id, hflip, vflip, rot180} with IRLS
recomputed, final-epoch weights, w0 = conf * valid * exp(-s) cos a, 20 features).

OOF stacking (ST input features of training scenes never come from an encoder that trained on that scene):
  * old scene of CV fold j: Phase 2 OOF features of detector_j + encoder_j (results/step3b/phase2_frozen/
    oof_det_drop_preds.csv) -- for every k (for k == j these are model k's own features).
  * new scene: features of detector_k + encoder_k (Stage 1 raw outputs; no new scene was seen by any old encoder).
  * test scene: detector_k + encoder_k features, no-TTA and 4-rot TTA (STs trained on no-TTA features, as the
    Phase 2 + TTA baseline).

Learning curve sizes N in {77, 150, 243, 286} (nested; data/meta/stage2_subsets.json).  77/150/243 exclude the
internal val set (data/meta/stage2_internal_val.json, 43 scenes) -> real held-out val curves; at N = 286 the val
scenes are part of the training set (curve labelled 'val (in train)').  Test-100 metrics are logged per epoch as
a monitoring curve only (never used for any choice).

Stages:
  verify   old Phase 2 ST weights (results/step3b/phase2_frozen/st_runs.pkl, P2) through this pipeline on the
           Stage 1 test features must reproduce results/stage1_external/per_scene_single.csv (phase2, det).
  time     one job, 3 epochs (timing estimate).
  train    all (N, k, seed) jobs -> runs/stage2/phase2/N{N}/k{k}_s{seed}.pkl (resumable).
  assemble N=286 (and 243) -> runs/stage2/phase2/N{N}/k{k}/physics_origin_net.pt (init for Phase 3).
  equiv    assembled checkpoint forward vs this pipeline on a few test scenes.
  collect  results/stage2_retrain/phase2_{per_scene_single,per_scene_ensemble,train_log}.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import eval_step3a_3d as e3  # noqa: E402
import run_oracle_baselines as rob  # noqa: E402
import phase2_frozen as p2f  # noqa: E402

OUT = C.RUNS / "phase2"
ICFG = dict(T=3, delta=5.0, residual="angular", r0=20.0)
CFG = dict(epochs=600, batch=16, lr=1e-3, wd=1e-2, d=64, irls=ICFG, w0="conf", feats="p2")
log = logging.getLogger("s2p2")


# ============================================================================ core
def prep_eval(ds, cfg):
    """Fixed (un-augmented) eval set -> features/base computed once."""
    keep = [i for i, d in enumerate(ds) if len(d["x"]) > 0]
    if not keep:
        return None
    feats, base = p2f.make_batch([ds[i] for i in keep], cfg)
    return dict(keep=keep, feats=feats, base=base, n=len(ds))


def eval_set(model, E, fm, fs, tm_t, ts_t, gts, fallback):
    """-> per-scene preds (n,3) for st and hybrid, normalised-loss components (mean over scenes) if gts given."""
    import torch
    n = E["n"]
    st = np.tile(fallback, (n, 1)).astype(np.float64)
    hy = st.copy()
    with torch.no_grad():
        X, pad = rob.collate(E["feats"], fm, fs, "cpu")
        out_n = model(X, pad)
        out = (out_n * ts_t + tm_t).numpy().astype(np.float64) + E["base"]
    st[E["keep"]] = out
    hy[E["keep"]] = np.concatenate([E["base"][:, :2], out[:, 2:3]], 1)
    comp = None
    if gts is not None:
        G = np.stack([gts[i] for i in E["keep"]])
        Y = (torch.tensor(G - E["base"], dtype=torch.float32) - tm_t) / ts_t
        l = torch.nn.functional.smooth_l1_loss(out_n, Y, reduction="none").mean(0).numpy()
        comp = dict(loss=float(l.mean()), loss_x=float(l[0]), loss_y=float(l[1]), loss_z=float(l[2]))
    return st, hy, comp


def err_summary(pred, gts):
    G = np.stack(gts)
    exy = np.hypot(pred[:, 0] - G[:, 0], pred[:, 1] - G[:, 1])
    dz = pred[:, 2] - G[:, 2]
    return dict(E_XY=float(exy.mean()), absdZ=float(np.abs(dz).mean()), E_3D=float(np.sqrt(exy ** 2 + dz ** 2).mean()),
                zbias=float(dz.mean()))


def run_job(job):
    import torch
    torch.set_num_threads(1)
    cfg, k, seed, N = job["cfg"], job["k"], job["seed"], job["N"]
    D, G = job["D"], job["G"]
    train_ids = [s for s in job["train"] if len(D[s]["x"]) > 0]
    torch.manual_seed(1000 * seed + 17 * k + 5)
    rng = np.random.default_rng([seed, k, 31, N])
    gs = range(4)
    tr = [e3.transform_scene(D[s], G[s], g) for s in train_ids for g in gs]
    F, base = p2f.make_batch([t[0] for t in tr], cfg)
    T = np.stack([t[1] for t in tr]) - base
    Fc = np.concatenate(F)
    fm, fs = Fc.mean(0), np.maximum(Fc.std(0), 1e-6)
    tm, ts = T.mean(0), np.maximum(T.std(0), rob.TARGET_STD_FLOOR)
    tm_t, ts_t = torch.tensor(tm, dtype=torch.float32), torch.tensor(ts, dtype=torch.float32)
    fallback = np.mean([G[s] for s in job["train"]], 0)
    # fixed eval sets
    sets = {"train_eval": job["train_eval"], "val": job["val"], "test": job["test"]}
    E, GT = {}, {}
    for nm, ids in sets.items():
        if ids:
            E[nm] = prep_eval([D[s] for s in ids], cfg)
            GT[nm] = [G[s] for s in ids]
    if job["test"]:
        E["test_tta"] = prep_eval([job["Dtta"][s] for s in job["test"]], cfg)
        GT["test_tta"] = GT["test"]
    model = rob.build_model(Fc.shape[1], d=cfg["d"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    B = cfg["batch"]
    spe = math.ceil(len(train_ids) / B)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * spe)
    epochs = job.get("epochs_override") or cfg["epochs"]
    hist, lr_steps = [], []
    t0 = time.time()

    def log_epoch(ep, tr_stats):
        model.eval()
        rec = dict(N=N, k=k, seed=seed, epoch=ep, lr=opt.param_groups[0]["lr"], **tr_stats)
        for nm in E:
            if E[nm] is None:
                continue
            st, hy, comp = eval_set(model, E[nm], fm, fs, tm_t, ts_t,
                                    [GT[nm][i] for i in range(E[nm]["n"])], fallback)
            # loss on scenes with detections; errors over all scenes (fallback for empty ones)
            for kk, v in comp.items():
                rec[f"{nm}_{kk}"] = v
            for kk, v in err_summary(hy, GT[nm]).items():
                rec[f"{nm}_hyb_{kk}"] = v
            rec[f"{nm}_st_E_XY"] = err_summary(st, GT[nm])["E_XY"]
            rec[f"{nm}_st_E_3D"] = err_summary(st, GT[nm])["E_3D"]
        model.train()
        hist.append(rec)

    log_epoch(0, {})
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(len(train_ids))
        agg = np.zeros(4)
        lr_ep = []
        for st_ in range(spe):
            ids = [train_ids[q] for q in perm[st_ * B:(st_ + 1) * B]]
            ds, gts = [], []
            for s in ids:
                d, gt = e3.transform_scene(D[s], G[s], int(rng.choice(list(gs))))
                ds.append(p2f.subsample(d, rng))
                gts.append(gt)
            feats, bb = p2f.make_batch(ds, cfg)
            X, pad = rob.collate(feats, fm, fs, "cpu")
            Y = (torch.tensor(np.stack(gts) - bb, dtype=torch.float32) - tm_t) / ts_t
            lfull = torch.nn.functional.smooth_l1_loss(model(X, pad), Y, reduction="none")
            loss = lfull.mean()
            lr_ep.append(opt.param_groups[0]["lr"])        # LR used for this step
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            comp = lfull.detach().mean(0).numpy()
            agg += np.array([loss.item(), *comp]) * len(ids)
        lr_steps.extend(lr_ep)
        a_ = agg / len(train_ids)
        log_epoch(ep + 1, dict(train_loss=a_[0], train_loss_x=a_[1], train_loss_y=a_[2], train_loss_z=a_[3],
                               lr_step_first=lr_ep[0], lr_step_last=lr_ep[-1]))
    train_time = time.time() - t0
    model.eval()
    preds = {}
    for nm in ("val", "test", "test_tta"):
        if nm in E and E[nm] is not None:
            st, hy, _ = eval_set(model, E[nm], fm, fs, tm_t, ts_t, None, fallback)
            ids = job["test"] if nm.startswith("test") else job["val"]
            preds[nm] = dict(ids=ids, st=st, hybrid=hy, irls_xy=None)
    sd = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
    return dict(N=N, k=k, seed=seed, history=hist, lr_steps=np.asarray(lr_steps, np.float32), preds=preds,
                state_dict=sd, scalers=(fm, fs, tm, ts), fallback=fallback, train_time_s=train_time,
                n_train=len(train_ids), steps_per_epoch=spe, total_steps=epochs * spe, epochs=epochs,
                n_in=int(Fc.shape[1]), n_params=rob.n_params(model), base_lr=cfg["lr"])


def make_job(store, t, N, k, seed, val_ids, subsets, epochs_override=None):
    G = C.gt_of(t)
    train = subsets[N]
    tst = C.test_ids(t)
    val = val_ids
    # train-eval: un-augmented loss on the training scenes (all of them; cheap)
    ids = set(train) | set(val) | set(tst)
    D = {i: C.drops_for(store, i, k, False) for i in ids}
    Dtta = {i: C.drops_for(store, i, k, True) for i in tst}
    return dict(N=N, k=k, seed=seed, cfg=CFG, D=D, Dtta=Dtta, G={i: G[i] for i in ids}, train=train,
                train_eval=train, val=val, test=tst, epochs_override=epochs_override)


def job_path(N, k, seed):
    return OUT / f"N{N}" / f"k{k}_s{seed}.pkl"


# ============================================================================ stages
def stage_verify(a):
    """Old P2 STs (trained on 77 old scenes) on Stage 1 test features -> must match Stage 1 phase2 preds."""
    import torch
    t = C.scene_table()
    store = C.load_features()
    runs = [r for r in pickle.load(open(ROOT / "results/step3b/phase2_frozen/st_runs.pkl", "rb")) if r["variant"] == "P2"]
    s1 = pd.read_csv(ROOT / "results/stage1_external/per_scene_single.csv")
    s1 = s1[(s1.model == "phase2") & (s1.centres == "det")]
    tst = C.test_ids(t)
    rows = []
    for k in range(5):
        rs = sorted([r for r in runs if r["fold"] == k], key=lambda r: r["seed"])
        for tta in (False, True):
            E = prep_eval([C.drops_for(store, i, k, tta) for i in tst], CFG)
            sts, hys = [], []
            for r in rs:
                m = rob.build_model(r["n_in"], d=64)
                m.load_state_dict(r["state_dict"])
                m.eval()
                fm, fs, tm, ts = r["scalers"]
                st, hy, _ = eval_set(m, E, fm, fs, torch.tensor(tm, dtype=torch.float32),
                                     torch.tensor(ts, dtype=torch.float32), None, r["fallback"])
                sts.append(st)
                hys.append(hy)
            st, hy = np.mean(sts, 0), np.mean(hys, 0)
            for mode, p in (("hybrid", hy), ("st", st)):
                ref = s1[(s1.fold == k) & (s1.tta == tta) & (s1.xy_mode == mode)].set_index("scene_index")
                ref = ref.loc[[C.parse(i)[1] for i in tst]]
                d = np.abs(p - ref[["pred_x", "pred_y", "pred_z"]].to_numpy())
                rows.append(dict(k=k, tta=tta, mode=mode, max_abs=float(d.max()), mean_abs=float(d.mean()),
                                 E3D_here=float(np.linalg.norm(p - ref[["gt_x", "gt_y", "gt_z"]].to_numpy(), axis=1).mean()),
                                 E3D_stage1=float(ref.E_3D.mean())))
    v = pd.DataFrame(rows)
    log.info("verify (old P2 STs via CSV pipeline vs Stage 1 checkpoint forward, test-100):\n%s", v.to_string())
    C.RES.mkdir(parents=True, exist_ok=True)
    v.to_csv(C.RES / "phase2_verify_vs_stage1.csv", index=False)


def run_pool(jobs_fn, todo, workers):
    res = []
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
        for n, r in enumerate(pool.imap_unordered(jobs_fn, todo)):
            res.append(r)
            yield r, n, time.time() - t0


def _job_runner(spec):
    """worker: build the job inside the worker (avoids pickling the full store per task in the parent)."""
    N, k, seed, eo = spec
    store = C.load_features()
    t = C.scene_table()
    val, subsets = C.load_splits()
    job = make_job(store, t, N, k, seed, val, subsets, eo)
    r = run_job(job)
    if eo is None:
        p = job_path(N, k, seed)
        p.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(r, open(str(p) + ".tmp", "wb"))
        Path(str(p) + ".tmp").rename(p)
    return dict(N=N, k=k, seed=seed, train_time_s=r["train_time_s"], final=r["history"][-1],
                epochs=r["epochs"], spe=r["steps_per_epoch"])


def stage_time(a):
    specs = [(N, 0, 0, 3) for N in (77, 286)]
    for r, n, el in run_pool(_job_runner, specs, 2):
        log.info("timing N=%d: %d epochs in %.1fs -> %.1fs/epoch (spe %d) -> 600 ep est %.0f s; final rec %s",
                 r["N"], r["epochs"], r["train_time_s"], r["train_time_s"] / r["epochs"], r["spe"],
                 600 * r["train_time_s"] / r["epochs"], {kk: round(v, 4) for kk, v in r["final"].items()
                                                         if isinstance(v, float) and "E_3D" in kk})


def stage_train(a):
    specs = [(N, k, s, None) for N in a.sizes for k in a.models for s in a.seeds
             if not job_path(N, k, s).exists()]
    specs.sort(key=lambda x: -x[0])      # largest first (better packing)
    log.info("train: %d jobs to do, %d workers", len(specs), a.workers)
    if not specs:
        return
    for r, n, el in run_pool(_job_runner, specs, a.workers):
        f = r["final"]
        log.info("job %d/%d N=%d k=%d s=%d: %.0fs | train %.4f train_eval %.4f val %.4f | val E3D %.2f test E3D %.2f "
                 "(tta %.2f) lr_last %.2e | elapsed %.0fs", n + 1, len(specs), r["N"], r["k"], r["seed"],
                 r["train_time_s"], f.get("train_loss", np.nan), f.get("train_eval_loss", np.nan),
                 f.get("val_loss", np.nan), f.get("val_hyb_E_3D", np.nan), f.get("test_hyb_E_3D", np.nan),
                 f.get("test_tta_hyb_E_3D", np.nan), f.get("lr_step_last", np.nan), el)


def stage_assemble(a):
    import torch
    from models.physics_origin_net import FEATS_ALL, PhysicsOriginNet
    val, subsets = C.load_splits()
    for N in a.assemble_sizes:
        for k in a.models:
            rs = [pickle.load(open(job_path(N, k, s), "rb")) for s in (0, 1, 2)]
            fb = rs[0]["fallback"]
            model = PhysicsOriginNet.from_components(p2f.DET_RUNS / f"fold{k}/final.pt", p2f.ENC_RUNS / f"fold{k}/final.pt",
                                                     feat_names=FEATS_ALL, n_st=3, fallback_xyz=tuple(map(float, fb)),
                                                     extra_config=dict(variant=f"stage2_P2_N{N}", fold=k, seeds=[0, 1, 2]))
            for st, r in zip(model.sts, rs):
                st.load_rob_state_dict(r["state_dict"])
                st.set_scalers(*r["scalers"])
            out = OUT / f"N{N}" / f"k{k}" / "physics_origin_net.pt"
            model.save_checkpoint(out, fold=k, train_scenes=subsets[N], val_scenes=val, variant=f"stage2_P2_N{N}",
                                  detector_ckpt=str(p2f.DET_RUNS / f"fold{k}/final.pt"),
                                  encoder_ckpt=str(p2f.ENC_RUNS / f"fold{k}/final.pt"),
                                  created=time.strftime("%Y-%m-%d %H:%M"))
            log.info("wrote %s", out)
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None


def stage_equiv(a):
    import torch
    from models.physics_origin_net import PhysicsOriginNet
    t = C.scene_table()
    tst = C.test_ids(t)[:8]
    rows = []
    for N in a.assemble_sizes:
        for k in a.models:
            rs = [pickle.load(open(job_path(N, k, s), "rb")) for s in (0, 1, 2)]
            model = PhysicsOriginNet.from_checkpoint(OUT / f"N{N}" / f"k{k}" / "physics_origin_net.pt").cuda().eval()
            model.encoder.to(memory_format=torch.channels_last)
            ids = rs[0]["preds"]["test"]["ids"]
            hy = np.mean([r["preds"]["test"]["hybrid"] for r in rs], 0)
            for i in tst:
                _, si = C.parse(i)
                img = __import__("cv2").imread(str(C.DS["new"] / "scenes" / f"scene_{si + 1:05d}.png"))
                img = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).cuda()
                with torch.no_grad():
                    p = model.forward_from_perception(model.perceive(img), xy_mode="hybrid")[0].double().cpu().numpy()
                q = hy[ids.index(i)]
                rows.append(dict(N=N, k=k, id=i, max_abs=float(np.abs(p - q).max())))
            del model
            torch.cuda.empty_cache()
    e = pd.DataFrame(rows)
    log.info("equivalence (checkpoint forward vs pipeline, hybrid no-TTA): max %.4g mm, mean %.4g mm", e.max_abs.max(),
             e.max_abs.mean())
    e.to_csv(C.RES / "phase2_equivalence.csv", index=False)


def stage_collect(a):
    t = C.scene_table()
    G = C.gt_of(t)
    val, subsets = C.load_splits()
    single, hist_rows, lr_rows, meta = [], [], [], []
    for N in C.LC_SIZES:
        for k in range(5):
            for s in (0, 1, 2):
                p = job_path(N, k, s)
                if not p.exists():
                    continue
                r = pickle.load(open(p, "rb"))
                meta.append(dict(N=N, k=k, seed=s, train_time_s=r["train_time_s"], n_train=r["n_train"],
                                 steps_per_epoch=r["steps_per_epoch"], total_steps=r["total_steps"],
                                 lr_first=float(r["lr_steps"][0]), lr_last_step=float(r["lr_steps"][-1]),
                                 lr_after_final=r["history"][-1]["lr"], base_lr=r["base_lr"]))
                hist_rows += r["history"]
                ls = r["lr_steps"]
                stride = max(1, len(ls) // 600)
                for st_ in list(range(0, len(ls), stride)) + [len(ls) - 1]:
                    lr_rows.append(dict(N=N, k=k, seed=s, step=st_, frac=st_ / (len(ls) - 1), lr=float(ls[st_])))
                for nm, tta in (("test", False), ("test_tta", True), ("val", False)):
                    pr = r["preds"].get(nm)
                    if pr is None:
                        continue
                    for mode in ("hybrid", "st"):
                        P = pr[mode]
                        for i, x in zip(pr["ids"], P):
                            g = G[i]
                            single.append(dict(id=i, set="test" if nm.startswith("test") else "val", N=N, k=k, seed=s,
                                               tta=tta, xy_mode=mode, pred_x=x[0], pred_y=x[1], pred_z=x[2],
                                               gt_x=g[0], gt_y=g[1], gt_z=g[2]))
    sp = C.add_errors(pd.DataFrame(single))
    C.RES.mkdir(parents=True, exist_ok=True)
    sp.to_csv(C.RES / "phase2_per_scene_seed.csv.gz", index=False)
    # model k = 3-seed ST average (as the deployed PhysicsOriginNet); ensemble = average over k (15 STs)
    keys = ["set", "N", "tta", "xy_mode", "id"]
    pk = sp.groupby(keys + ["k"], as_index=False)[["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].mean()
    pk = C.add_errors(pk)
    pk.to_csv(C.RES / "phase2_per_scene_single.csv", index=False)
    pe = C.add_errors(pk.groupby(keys, as_index=False)[["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].mean())
    pe.to_csv(C.RES / "phase2_per_scene_ensemble.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(C.RES / "phase2_train_log.csv", index=False)
    pd.DataFrame(lr_rows).to_csv(C.RES / "phase2_lr_steps.csv", index=False)
    pd.DataFrame(meta).to_csv(C.RES / "phase2_runs_meta.csv", index=False)
    log.info("collected %d runs", len(meta))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["verify", "time", "train", "assemble", "equiv", "collect"])
    ap.add_argument("--sizes", default="77,150,243,286")
    ap.add_argument("--models", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--assemble-sizes", default="286,243")
    ap.add_argument("--workers", type=int, default=26)
    a = ap.parse_args()
    a.sizes = [int(x) for x in a.sizes.split(",")]
    a.models = [int(x) for x in a.models.split(",")]
    a.seeds = [int(x) for x in a.seeds.split(",")]
    a.assemble_sizes = [int(x) for x in a.assemble_sizes.split(",")]
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs/stage2_phase2.log"), logging.StreamHandler(sys.stdout)])
    log.info("args %s", vars(a))
    for s in a.stages:
        t0 = time.time()
        log.info("==== stage %s", s)
        globals()[f"stage_{s}"](a)
        log.info("==== stage %s done (%.0fs)", s, time.time() - t0)


if __name__ == "__main__":
    main()
