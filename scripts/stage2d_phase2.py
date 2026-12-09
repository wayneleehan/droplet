#!/usr/bin/env python
"""Stage 2d -- Task A: Phase 2 stacking fixes (frozen detector_k + Stage 2c encoder_k, ST + IRLS).

Recipe = scripts/stage2_phase2.py run_job unchanged (600 epochs, batch 16, AdamW 1e-3 wd 1e-2, per-step cosine to 0,
drop subsampling + D4-subset augmentation with IRLS recomputed, final epoch, 3 seeds per model k).  Candidates only
change the ST training inputs:

  base       Stage 2c Phase 2 (runs/stage2c/phase2, not retrained): all training scenes use clean OOF features
             (detector_f + encoder_f of the scene's fold f) -> identical inputs for all 15 STs.
  a1_noise   base features + train-time Gaussian feature noise on every training drop, sd = pooled OOF-vs-in-sample
             encoder error gap (results/stage2d/noise_stats.json; direction, alpha, log W, log L), fresh each step.
  a1s_noise  same as a1 but with the (larger) Phase 3 noise-rule magnitudes (direction 1 deg, log W / log L 0.01,
             alpha 0), because the measured gap noise turned out to be tiny (encoders are barely overfit).
  a2_perenc  per-encoder stacking: ST_k sees fold-k scenes through their OOF features (= encoder_k) and the other
             training scenes through perception k in-sample (cache/stage2d/insample_features.pkl) + per-k gap noise
             (only on the in-sample scenes), so ST_k is trained on encoder_k features of OOF-like quality.
  b_bag      base features, each (k, seed) ST trains on a bootstrap resample (with replacement, same size) of the
             training scenes (same steps per epoch).

Test-100: ST_k always gets detector_k + encoder_k features (no-TTA / 4-rot TTA), as Stage 2c.
Selection: N = 243 (internal val held out from every ST; val features are OOF of the val scene's fold encoder,
never seen by that encoder).  Winner retrained at N = 286, assembled -> runs/stage2d/phase2/<cand>/N286/k{k}/.

    .venv/bin/python scripts/stage2d_phase2.py train --cands a1_noise,a2_perenc,b_bag --sizes 243 --workers 14
    .venv/bin/python scripts/stage2d_phase2.py collect
    .venv/bin/python scripts/stage2d_phase2.py train assemble --cands <winner> --sizes 286
"""
from __future__ import annotations

import argparse
import json
import logging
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
import stage2_phase2 as P2  # noqa: E402
import stage2c_common as S  # noqa: E402
import phase2_frozen as p2f  # noqa: E402

OUT = ROOT / "runs/stage2d/phase2"
RES = ROOT / "results/stage2d"
INS_PKL = ROOT / "cache/stage2d/insample_features.pkl"
NOISE_JSON = RES / "noise_stats.json"
CANDS = ["a1_noise", "a1s_noise", "a2_perenc", "b_bag"]
P3_RULE_SD = dict(th=1.0, a=0.0, logW=0.01, logL=0.01)
log = logging.getLogger("s2d_p2")


def job_path(cand, N, k, s):
    if cand == "base":
        return S.RUNS / "phase2" / f"N{N}" / f"k{k}_s{s}.pkl"
    return OUT / cand / f"N{N}" / f"k{k}_s{s}.pkl"


def _with_nz(d, v):
    d = dict(d)
    d["nz"] = np.full(len(d["x"]), float(v))
    return d


def make_job(cand, store, ins, t, N, k, seed, val, subsets):
    G = C.gt_of(t)
    train = list(subsets[N])
    tst = C.test_ids(t)
    folds, fold_of = S.load_folds()
    ids = set(train) | set(val) | set(tst)
    D = {}
    for i in ids:
        if i in store["train"]:
            if cand == "a2_perenc" and i in train and fold_of[i] != k:
                D[i] = _with_nz(ins[k][i], 1.0)          # encoder_k in-sample (+ gap noise at train time)
            else:
                D[i] = _with_nz(store["train"][i]["notta"], 1.0 if cand in ("a1_noise", "a1s_noise") else 0.0)
        else:
            D[i] = store["test"][k][i]["notta"]
    Dtta = {i: store["test"][k][i]["tta"] for i in tst}
    tr = train
    if cand == "b_bag":
        r = np.random.default_rng([seed, k, N, 77])
        tr = [train[q] for q in r.integers(0, len(train), len(train))]
    return dict(N=N, k=k, seed=seed, cfg=P2.CFG, D=D, Dtta=Dtta, G={i: G[i] for i in ids}, train=tr,
                train_eval=sorted(set(train)), val=val, test=tst, epochs_override=None)


def install_noise(sd, seed, k, N):
    """Wrap phase2_frozen.subsample (called only in the run_job training loop) to add gap noise to drops with nz=1."""
    orig = p2f.subsample
    nrng = np.random.default_rng([seed, k, N, 99])

    def noisy(d, rng, *a, **kw):
        d = orig(d, rng, *a, **kw)
        nz = d.get("nz")
        if nz is None or not np.any(nz > 0):
            return d
        n = len(d["x"])
        s = dict(d)
        s["th"] = d["th"] + nz * nrng.normal(0.0, sd["th"], n)
        s["a"] = np.clip(d["a"] + nz * nrng.normal(0.0, sd["a"], n), 0.0, 90.0)
        s["W"] = d["W"] * np.exp(nz * nrng.normal(0.0, sd["logW"], n))
        s["L"] = d["L"] * np.exp(nz * nrng.normal(0.0, sd["logL"], n))
        return s
    p2f.subsample = noisy


def _runner(spec):
    cand, N, k, s = spec
    store = pickle.load(open(S.FEAT_PKL, "rb"))
    ins = pickle.load(open(INS_PKL, "rb")) if cand == "a2_perenc" else None
    t = C.scene_table()
    val, subsets = C.load_splits()
    if cand in ("a1_noise", "a1s_noise", "a2_perenc"):
        ns = json.loads(NOISE_JSON.read_text())
        sd = {"a1_noise": ns["pooled"]["sd_gap"], "a1s_noise": P3_RULE_SD}.get(cand) or ns["per_k"][str(k)]["sd_gap"]
        install_noise(sd, s, k, N)
    r = P2.run_job(make_job(cand, store, ins, t, N, k, s, val, subsets))
    p = job_path(cand, N, k, s)
    p.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(r, open(str(p) + ".tmp", "wb"))
    Path(str(p) + ".tmp").rename(p)
    return dict(cand=cand, N=N, k=k, s=s, t=r["train_time_s"], f=r["history"][-1])


def stage_train(a):
    specs = [(c, N, k, s) for c in a.cands for N in a.sizes for k in range(5) for s in range(3)
             if not job_path(c, N, k, s).exists()]
    log.info("%d jobs, %d workers", len(specs), a.workers)
    if not specs:
        return
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.workers, len(specs))) as pool:
        for n, r in enumerate(pool.imap_unordered(_runner, specs)):
            f = r["f"]
            log.info("job %d/%d %s N=%d k=%d s=%d %.0fs | train_eval %.4f val %.4f | val E3D %.2f | elapsed %.0fs",
                     n + 1, len(specs), r["cand"], r["N"], r["k"], r["s"], r["t"], f.get("train_eval_loss", np.nan),
                     f.get("val_loss", np.nan), f.get("val_hyb_E_3D", np.nan), time.time() - t0)


def stage_assemble(a):
    from models.physics_origin_net import FEATS_ALL, PhysicsOriginNet
    val, subsets = C.load_splits()
    for cand in a.cands:
        for N in a.sizes:
            for k in range(5):
                rs = [pickle.load(open(job_path(cand, N, k, s), "rb")) for s in (0, 1, 2)]
                det, enc = S.DET_RUNS / f"fold{k}/final.pt", S.RUNS / "encoder" / f"fold{k}/final.pt"
                model = PhysicsOriginNet.from_components(det, enc, feat_names=FEATS_ALL, n_st=3,
                                                         fallback_xyz=tuple(map(float, rs[0]["fallback"])),
                                                         extra_config=dict(variant=f"stage2d_P2_{cand}_N{N}", fold=k, seeds=[0, 1, 2]))
                for st, r in zip(model.sts, rs):
                    st.load_rob_state_dict(r["state_dict"])
                    st.set_scalers(*r["scalers"])
                root = OUT / cand if cand != "base" else OUT / "base_assembled"
                out = root / f"N{N}" / f"k{k}" / "physics_origin_net.pt"
                model.save_checkpoint(out, fold=k, train_scenes=subsets[N], val_scenes=val, variant=f"stage2d_P2_{cand}_N{N}",
                                      detector_ckpt=str(det), encoder_ckpt=str(enc), created=time.strftime("%Y-%m-%d %H:%M"))
                log.info("wrote %s", out)


def _err(df):
    exy = np.hypot(df.pred_x - df.gt_x, df.pred_y - df.gt_y)
    dz = df.pred_z - df.gt_z
    return df.assign(E_XY=exy, dZ=dz, E_Z=np.abs(dz), E_3D=np.sqrt(exy ** 2 + dz ** 2))


def per_seed_frame(cand, N):
    t = C.scene_table()
    G = C.gt_of(t)
    rows = []
    for k in range(5):
        for s in range(3):
            p = job_path(cand, N, k, s)
            if not p.exists():
                continue
            r = pickle.load(open(p, "rb"))
            for nm, pr in r["preds"].items():
                for mode in ("hybrid", "st"):
                    P = pr[mode]
                    g = np.stack([G[i] for i in pr["ids"]])
                    rows.append(pd.DataFrame(dict(cand=cand, N=N, set="val" if nm == "val" else "test", tta=nm == "test_tta",
                                                  xy_mode=mode, k=k, seed=s, id=pr["ids"], pred_x=P[:, 0], pred_y=P[:, 1],
                                                  pred_z=P[:, 2], gt_x=g[:, 0], gt_y=g[:, 1], gt_z=g[:, 2])))
    return pd.concat(rows, ignore_index=True) if rows else None


def summarise(df):
    _, fold_of = S.load_folds()
    keys = ["cand", "N", "set", "tta", "xy_mode"]
    single = _err(df.groupby(keys + ["k", "id"], as_index=False)[["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].mean())
    ens = _err(df.groupby(keys + ["id"], as_index=False)[["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].mean())
    fm = single[(single.set == "val") & (single.k == single.id.map(fold_of))]       # fold-matched: ST_{fold(s)} on s
    return single, ens, fm


def stage_collect(a):
    RES.mkdir(parents=True, exist_ok=True)
    frames = [per_seed_frame(c, N) for c in ["base"] + CANDS for N in (243, 286)]
    df = pd.concat([f for f in frames if f is not None], ignore_index=True)
    single, ens, fm = summarise(df)
    single.to_csv(RES / "phase2_per_scene_single.csv", index=False)
    ens.to_csv(RES / "phase2_per_scene_ensemble.csv", index=False)
    rows = []
    for (c, N), g in single[(single.set == "val") & (single.xy_mode == "hybrid") & (single.N == 243)].groupby(["cand", "N"]):
        pm = g.groupby("k")[["E_3D", "E_Z", "dZ"]].mean()
        e = ens[(ens.cand == c) & (ens.N == N) & (ens.set == "val") & (ens.xy_mode == "hybrid")]
        f = fm[(fm.cand == c) & (fm.N == N) & (fm.xy_mode == "hybrid")]
        rows.append(dict(cand=c, N=N, n_val=e.id.nunique(), single_E3D_mean=pm.E_3D.mean(), single_E3D_sd=pm.E_3D.std(),
                         single_absdZ=pm.E_Z.mean(), ens_E3D=e.E_3D.mean(), ens_absdZ=e.E_Z.mean(), ens_zbias=e.dZ.mean(),
                         ens_E_XY=e.E_XY.mean(), foldmatched_E3D=f.E_3D.mean(), foldmatched_absdZ=f.E_Z.mean()))
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "phase2_val_candidates.csv", index=False)
    log.info("\n%s", tab.round(3).to_string())
    # paired per-scene val (ens E_3D) vs base
    b = ens[(ens.cand == "base") & (ens.N == 243) & (ens.set == "val") & (ens.xy_mode == "hybrid")].set_index("id").E_3D
    for c in CANDS:
        e = ens[(ens.cand == c) & (ens.N == 243) & (ens.set == "val") & (ens.xy_mode == "hybrid")].set_index("id").E_3D
        if len(e):
            d = (e - b.loc[e.index]).to_numpy()
            from scipy.stats import wilcoxon
            log.info("val ens %s - base: %.3f [%.3f, %.3f] p=%.3g", c, d.mean(), *C.bootstrap_mean_ci(d), wilcoxon(d).pvalue)


def _pv_runner(spec):
    """Re-evaluate one trained ST on val with test-like encoder pairing: ST_k gets encoder_k features for every val
    scene (OOF for fold-k scenes, encoder_k in-sample for the others; ST never saw any val scene at N = 243)."""
    import torch
    import run_oracle_baselines as rob
    torch.set_num_threads(1)
    cand, k, s = spec
    store = pickle.load(open(S.FEAT_PKL, "rb"))
    ins = pickle.load(open(INS_PKL, "rb"))
    _, fold_of = S.load_folds()
    val, _ = C.load_splits()
    G = C.gt_of(C.scene_table())
    r = pickle.load(open(job_path(cand, 243, k, s), "rb"))
    model = rob.build_model(r["n_in"], d=P2.CFG["d"])
    model.load_state_dict(r["state_dict"])
    model.eval()
    fm, fs, tm, ts = r["scalers"]
    tm_t, ts_t = torch.tensor(tm, dtype=torch.float32), torch.tensor(ts, dtype=torch.float32)
    out = {}
    for mode in ("oof", "paired"):
        D = [store["train"][i]["notta"] if (mode == "oof" or fold_of[i] == k) else ins[k][i] for i in val]
        E = P2.prep_eval(D, P2.CFG)
        st, hy, _ = P2.eval_set(model, E, fm, fs, tm_t, ts_t, None, r["fallback"])
        out[mode] = hy
    dev = float(np.abs(out["oof"] - r["preds"]["val"]["hybrid"]).max())
    g = np.stack([G[i] for i in val])
    return [dict(cand=cand, k=k, seed=s, mode=m, id=i, pred_x=P[j, 0], pred_y=P[j, 1], pred_z=P[j, 2], gt_x=g[j, 0],
                 gt_y=g[j, 1], gt_z=g[j, 2], repro_dev=dev) for m, P in out.items() for j, i in enumerate(val)]


def stage_pairval(a):
    specs = [(c, k, s) for c in ["base"] + CANDS for k in range(5) for s in range(3)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = sum(pool.map(_pv_runner, specs), [])
    df = pd.DataFrame(rows)
    log.info("reproduction max |dev| (oof re-eval vs saved val preds): %.2e", df.repro_dev.max())
    df.to_csv(RES / "phase2_val_pairing_per_seed.csv.gz", index=False)
    rows = []
    for (c, m), g in df.groupby(["cand", "mode"]):
        single = _err(g.groupby(["k", "id"], as_index=False)[["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].mean())
        e = _err(g.groupby("id", as_index=False)[["pred_x", "pred_y", "pred_z", "gt_x", "gt_y", "gt_z"]].mean())
        pm = single.groupby("k").E_3D.mean()
        rows.append(dict(cand=c, val_features=m, single_E3D=pm.mean(), single_sd=pm.std(), ens_E3D=e.E_3D.mean(),
                         ens_absdZ=e.E_Z.mean(), ens_zbias=e.dZ.mean()))
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "phase2_val_pairing.csv", index=False)
    log.info("\n%s", tab.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["train", "assemble", "collect", "pairval"])
    ap.add_argument("--cands", default=",".join(CANDS))
    ap.add_argument("--sizes", default="243")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    a.cands, a.sizes = a.cands.split(","), [int(x) for x in a.sizes.split(",")]
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs/stage2d_phase2.log"), logging.StreamHandler(sys.stdout)])
    for s in a.stages:
        t0 = time.time()
        log.info("==== stage %s %s %s", s, a.cands, a.sizes)
        globals()[f"stage_{s}"](a)
        log.info("==== stage %s done (%.0fs)", s, time.time() - t0)


if __name__ == "__main__":
    main()
