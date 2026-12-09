#!/usr/bin/env python
"""Stage 3 -- Phase 2 (frozen detector_k + Stage 3 encoder_k, 3-seed Set Transformer + IRLS) on the clean OOF features
of the Stage 3 encoders.  Recipe = scripts/stage2c_phase2.py / stage2_phase2.run_job unchanged (600 epochs, batch 16,
AdamW 1e-3 wd 1e-2, per-step cosine to 0, final epoch, 3 seeds per k); only the data change:
  training scenes = Stage 3 subset N (data/meta/stage3_subsets.json), internal val = stage3_internal_val.json (84),
  test = test-100 + testB-100 (monitoring / final eval only).

Environment (read at import so that spawned workers see the same configuration):
  S3_ENC   encoder dir (default runs/stage3/encoder_N561)   S3_FEAT  feature store (default cache/stage3/p3_features_N561.pkl)
  S3_P2OUT output dir (default runs/stage3/phase2_E561)

    S3_ENC=... S3_FEAT=... S3_P2OUT=... .venv/bin/python scripts/stage3_phase2.py train assemble collect --sizes 561,477 \
        --assemble-sizes 561 --workers 15
"""
from __future__ import annotations

import logging
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage3_common as S3  # noqa: E402

S3.install()
import stage2c_common as S  # noqa: E402
import stage2_phase2 as P2  # noqa: E402
import stage2c_phase2 as P2c  # noqa: E402

S.FEAT_PKL = ROOT / os.environ.get("S3_FEAT", "cache/stage3/p3_features_N561.pkl")
P2c.ENC = ROOT / os.environ.get("S3_ENC", "runs/stage3/encoder_N561")
P2c.OUT = ROOT / os.environ.get("S3_P2OUT", "runs/stage3/phase2_E561")
P2.OUT = P2c.OUT
C.LC_SIZES = [286, 424, 477, 561]
C.RES = Path(str(P2c.OUT).replace("runs/stage3", "results/stage3"))
C.RES.mkdir(parents=True, exist_ok=True)
if os.environ.get("S3_P2_EPOCHS"):          # smoke test only
    P2.CFG = dict(P2.CFG, epochs=int(os.environ["S3_P2_EPOCHS"]))


def _runner(spec):
    N, k, s = spec
    store = pickle.load(open(S.FEAT_PKL, "rb"))
    t = C.scene_table()
    val, subsets = C.load_splits()
    # N = 424: the 41 dec val scenes are outside the 424 subset and have no features in this store (no encoder
    # fold covers them) -> Phase 2 val monitoring uses the 43 Stage 2 val scenes only (monitoring, never selection)
    val = [i for i in val if i in store["train"] or i in store["test"][k]]
    r = P2.run_job(P2c.make_job(store, t, N, k, s, val, subsets))
    p = P2c.job_path(N, k, s)
    p.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(r, open(str(p) + ".tmp", "wb"))
    Path(str(p) + ".tmp").rename(p)
    return dict(N=N, k=k, s=s, t=r["train_time_s"], f=r["history"][-1])


P2c._runner = _runner

if __name__ == "__main__":
    log_name = "phase2_" + P2c.OUT.name
    sys.argv = [a for a in sys.argv]
    orig_basic = logging.basicConfig

    def basic(**kw):
        kw["handlers"] = [logging.FileHandler(S3.LOGS / f"{log_name}.log"), logging.StreamHandler(sys.stdout)]
        orig_basic(**kw)
    logging.basicConfig = basic
    t0 = time.time()
    # stage2c_phase2.main() resets P2.OUT / C.RES to Stage 2c paths -> re-implement its loop with Stage 3 paths
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+", choices=["train", "assemble", "equiv", "collect"])
    ap.add_argument("--sizes", default="561,477")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--models", default="0,1,2,3,4")
    ap.add_argument("--assemble-sizes", default="561")
    a = ap.parse_args()
    a.sizes = [int(x) for x in a.sizes.split(",")]
    a.models = [int(x) for x in a.models.split(",")]
    a.assemble_sizes = [int(x) for x in a.assemble_sizes.split(",")]
    basic(level=logging.INFO, format="%(asctime)s %(message)s")
    log = P2c.log
    log.info("Stage 3 Phase 2: feat %s enc %s out %s res %s", S.FEAT_PKL, P2c.ENC, P2c.OUT, C.RES)
    for s in a.stages:
        ts = time.time()
        log.info("==== stage %s", s)
        if s in ("train", "assemble"):
            getattr(P2c, f"stage_{s}")(a)
        else:
            getattr(P2, f"stage_{s}")(a)
        log.info("==== stage %s done (%.0fs)", s, time.time() - ts)
