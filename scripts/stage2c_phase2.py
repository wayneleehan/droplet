#!/usr/bin/env python
"""Stage 2c -- Phase 2 (frozen detector_k + NEW encoder_k, Set Transformer + IRLS) on clean OOF features of the
retrained encoders (cache/stage2c/p2c_features.pkl, from scripts/stage2c_features.py).

Recipe = scripts/stage2_phase2.py run_job unchanged (600 epochs, batch 16, AdamW 1e-3 wd 1e-2, per-step cosine to 0,
drop subsampling + D4-subset augmentation with IRLS recomputed, final epoch, 3 seeds per model k).  Only the input
features change:
  * training scene s (old or new) of encoder fold f: OOF features of detector_f + new encoder_f (identical for all k)
  * test-100: detector_k + new encoder_k, no-TTA and 4-rot TTA (STs trained on no-TTA features)
N = 286 (all training scenes; internal val in train) and N = 243 (internal val held out -> honest held-out ST curve;
encoder features of the val scenes are OOF either way).

    .venv/bin/python scripts/stage2c_phase2.py train assemble equiv collect --workers 14
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage2_phase2 as P2  # noqa: E402
import stage2c_common as S  # noqa: E402

OUT = S.RUNS / "phase2"
ENC = S.RUNS / "encoder"
log = logging.getLogger("s2c_p2")


def drops_for(store, i, k, tta=False):
    key = "tta" if tta else "notta"
    return store["train"][i][key] if i in store["train"] else store["test"][k][i][key]


def make_job(store, t, N, k, seed, val, subsets):
    G = C.gt_of(t)
    train = subsets[N]
    tst = C.test_ids(t)
    ids = set(train) | set(val) | set(tst)
    D = {i: drops_for(store, i, k, False) for i in ids}
    Dtta = {i: drops_for(store, i, k, True) for i in tst}
    return dict(N=N, k=k, seed=seed, cfg=P2.CFG, D=D, Dtta=Dtta, G={i: G[i] for i in ids}, train=train,
                train_eval=train, val=val, test=tst, epochs_override=None)


def job_path(N, k, s):
    return OUT / f"N{N}" / f"k{k}_s{s}.pkl"


def _runner(spec):
    N, k, s = spec
    store = pickle.load(open(S.FEAT_PKL, "rb"))
    t = C.scene_table()
    val, subsets = C.load_splits()
    r = P2.run_job(make_job(store, t, N, k, s, val, subsets))
    p = job_path(N, k, s)
    p.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(r, open(str(p) + ".tmp", "wb"))
    Path(str(p) + ".tmp").rename(p)
    return dict(N=N, k=k, s=s, t=r["train_time_s"], f=r["history"][-1])


def stage_train(a):
    specs = [(N, k, s) for N in a.sizes for k in range(5) for s in range(3) if not job_path(N, k, s).exists()]
    specs.sort(key=lambda x: -x[0])
    log.info("%d jobs, %d workers", len(specs), a.workers)
    if not specs:
        return
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.workers, len(specs))) as pool:
        for n, r in enumerate(pool.imap_unordered(_runner, specs)):
            f = r["f"]
            log.info("job %d/%d N=%d k=%d s=%d %.0fs | train_eval %.4f val %.4f | val E3D %.2f test E3D %.2f tta %.2f "
                     "| elapsed %.0fs", n + 1, len(specs), r["N"], r["k"], r["s"], r["t"], f.get("train_eval_loss", np.nan),
                     f.get("val_loss", np.nan), f.get("val_hyb_E_3D", np.nan), f.get("test_hyb_E_3D", np.nan),
                     f.get("test_tta_hyb_E_3D", np.nan), time.time() - t0)


def stage_assemble(a):
    from models.physics_origin_net import FEATS_ALL, PhysicsOriginNet
    val, subsets = C.load_splits()
    for N in a.assemble_sizes:
        for k in a.models:
            rs = [pickle.load(open(job_path(N, k, s), "rb")) for s in (0, 1, 2)]
            det, enc = S.DET_RUNS / f"fold{k}/final.pt", ENC / f"fold{k}/final.pt"
            model = PhysicsOriginNet.from_components(det, enc, feat_names=FEATS_ALL, n_st=3,
                                                     fallback_xyz=tuple(map(float, rs[0]["fallback"])),
                                                     extra_config=dict(variant=f"stage2c_P2_N{N}", fold=k, seeds=[0, 1, 2]))
            for st, r in zip(model.sts, rs):
                st.load_rob_state_dict(r["state_dict"])
                st.set_scalers(*r["scalers"])
            out = OUT / f"N{N}" / f"k{k}" / "physics_origin_net.pt"
            model.save_checkpoint(out, fold=k, train_scenes=subsets[N], val_scenes=val, variant=f"stage2c_P2_N{N}",
                                  detector_ckpt=str(det), encoder_ckpt=str(enc), created=time.strftime("%Y-%m-%d %H:%M"))
            log.info("wrote %s", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["train", "assemble", "equiv", "collect"])
    ap.add_argument("--sizes", default="286,243")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--models", default="0,1,2,3,4")
    ap.add_argument("--assemble-sizes", default="286")
    a = ap.parse_args()
    a.sizes = [int(x) for x in a.sizes.split(",")]
    ap_models = [int(x) for x in a.models.split(",")]
    a.models, a.assemble_sizes = ap_models, [int(x) for x in a.assemble_sizes.split(",")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs/stage2c_phase2.log"), logging.StreamHandler(sys.stdout)])
    # reuse stage2_phase2 equiv / collect with Stage 2c paths
    P2.OUT = OUT
    C.RES = S.RES
    S.RES.mkdir(parents=True, exist_ok=True)
    for s in a.stages:
        t0 = time.time()
        log.info("==== stage %s", s)
        if s in ("train", "assemble"):
            globals()[f"stage_{s}"](a)
        else:
            getattr(P2, f"stage_{s}")(a)
        log.info("==== stage %s done (%.0fs)", s, time.time() - t0)


if __name__ == "__main__":
    main()
