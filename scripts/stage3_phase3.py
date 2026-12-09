#!/usr/bin/env python
"""Stage 3 -- Phase 3 joint end-to-end fine-tune (Stage 2c/2d recipe unchanged: scripts/stage2_phase3.py, 12 epochs,
encoder lr 1e-5, IRLS 5e-4, STs 1e-4, 1-epoch warm-up + cosine to 0, final epoch), initialised from the Stage 3 Phase 2
model k.  Noise rule 'oof' as in Stage 2d: noise iff epoch-0 in-sample axial < 0.5 x pooled OOF axial error of the
encoders in use (computed from results/stage3/features_N{E}/perdrop_det_heldout.csv.gz, matched, no-TTA).
Per-epoch monitoring sets: train_sub (43 training scenes), internal val (84; held out only for N = 477),
test = test-100 + testB-100 (monitoring only).

    .venv/bin/python scripts/stage3_phase3.py train --N 561 --models 0 --seed 0 --enc 561 --tag s0
    -> runs/stage3/phase3_E{enc}/<tag>/N{N}/k{k}/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage3_common as S3  # noqa: E402
import stage2_phase3 as P3  # noqa: E402
import train_step3b_e2e as t3  # noqa: E402

S3.install(patch_s=False)


def pop(flag, default):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


def oof_axial(enc):
    from train_micro_encoder import subset_metrics
    d = pd.read_csv(S3.RES / f"features_N{enc}" / "perdrop_det_heldout.csv.gz")
    d = d[(d.model == "new") & (~d.tta) & d.matched]
    return float(subset_metrics(d)["dir_axial_mean"])


if __name__ == "__main__":
    enc = pop("--enc", "561")
    tag = pop("--tag", None)
    rule = pop("--rule", "oof")
    assert tag
    ax = oof_axial(enc)
    t3.P2_OOF_AXIAL = {"oof": ax, "on": 1e9, "off": 0.0}[rule]
    P3.OUT = S3.RUNS / f"phase3_E{enc}" / tag
    P3.P2_OUT = S3.RUNS / f"phase2_E{enc}"
    C.RES = S3.RES / f"phase3_E{enc}_{tag}"
    C.RES.mkdir(parents=True, exist_ok=True)
    if "--smoke" in sys.argv:          # P3 --smoke writes to C.RUNS / "phase3_smoke"
        C.RUNS = S3.RUNS / "smoke"
    sys.argv += ["--log-name", f"stage3/phase3_E{enc}_{tag}"]
    print(f"pooled OOF axial of encoders N{enc}: {ax:.3f} deg -> rule {rule} threshold {0.5 * t3.P2_OOF_AXIAL:.3f}", flush=True)
    P3.main()
