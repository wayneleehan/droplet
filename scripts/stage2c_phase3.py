#!/usr/bin/env python
"""Stage 2c -- Phase 3 (joint end-to-end fine-tune) initialised from the Stage 2c Phase 2 models
(runs/stage2c/phase2/N286/k{k}/physics_origin_net.pt = detector_k + NEW encoder_k + STs on OOF features).

Recipe = scripts/stage2_phase3.py unchanged (12 epochs, encoder lr 1e-5, IRLS 5e-4, STs 1e-4, warm-up 1 epoch +
cosine to 0, same augmentation, loss and in-sample noise rule, final epoch); only the init and the output paths
change (runs/stage2c/phase3, results/stage2c_encoder/phase3_*.csv).

    .venv/bin/python scripts/stage2c_phase3.py train collect --N 286 --models 0,1,2,3,4
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage2_phase3 as P3  # noqa: E402
import stage2c_common as S  # noqa: E402

if __name__ == "__main__":
    P3.OUT = S.RUNS / "phase3"
    P3.P2_OUT = S.RUNS / "phase2"
    C.RES = S.RES
    if "--log-name" not in sys.argv:
        sys.argv += ["--log-name", "stage2c_phase3"]
    P3.main()
