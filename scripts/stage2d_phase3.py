#!/usr/bin/env python
"""Stage 2d -- Task B: Phase 3 multi-seed (joint end-to-end fine-tune), Stage 2c recipe unchanged
(scripts/stage2_phase3.py: 12 epochs, encoder lr 1e-5, IRLS 5e-4, STs 1e-4, 1-epoch warm-up + cosine to 0,
same augmentation and loss, final epoch).  Only changes: --seed, the init directory, the output directory and the
noise-rule threshold.

Noise rule (train_step3b_e2e.py): noise iff epoch-0 in-sample matched-detection axial error < 0.5 x OOF axial error.
The original constant OOF axial = 1.26 deg is the OLD encoders' Phase 2 OOF error; with the Stage 2c encoders it is
stale.  --rule:
  orig  threshold 0.5 x 1.26 = 0.63 deg (Stage 2c behaviour; k3 ON)
  oof   threshold 0.5 x pooled held-out-fold axial error of the Stage 2c encoders on matched detections, no-TTA
        (results/stage2d/noise_stats.json pooled.oof_axial_mean = 0.689 -> 0.344 deg), applied uniformly to all k
  on / off   forced (N = 243 diagnostics)
The decision actually taken is logged per model (result.pkl info.noise_rule).

    .venv/bin/python scripts/stage2d_phase3.py train --N 286 --models 0,1,2,3,4 --seed 1 --rule oof \
        --init runs/stage2c/phase2 --tag s1
Outputs runs/stage2d/phase3/<tag>/N{N}/k{k}/ (physics_origin_net.pt, result.pkl, history.json).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage2_phase3 as P3  # noqa: E402
import train_step3b_e2e as t3  # noqa: E402


def pop(flag, default):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


if __name__ == "__main__":
    rule = pop("--rule", "oof")
    init = pop("--init", "runs/stage2c/phase2")
    tag = pop("--tag", None)
    assert tag, "--tag required"
    oof = json.loads((ROOT / "results/stage2d/noise_stats.json").read_text())["pooled"]["oof_axial_mean"]
    t3.P2_OOF_AXIAL = {"orig": 1.26, "oof": oof, "on": 1e9, "off": 0.0}[rule]
    P3.OUT = ROOT / "runs/stage2d/phase3" / tag
    P3.P2_OUT = ROOT / init
    C.RES = ROOT / "results/stage2d" / f"phase3_{tag}"
    C.RES.mkdir(parents=True, exist_ok=True)
    sys.argv += ["--log-name", f"stage2d_phase3_{tag}"]
    P3.main()
