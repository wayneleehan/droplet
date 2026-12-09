#!/usr/bin/env python
"""Stage 3 -- OOF Phase 2 features + per-drop diagnostics with the Stage 3 encoders (scripts/stage2c_features.py
unchanged: perception k = old-CV detector_k (frozen) + Stage 3 encoder_k; training scene of fold f -> features from
perception f (out-of-fold); test-100 + testB-100 -> perception k for every k, no-TTA and 4-rot TTA).

    .venv/bin/python scripts/stage3_features.py --N 561     # -> cache/stage3/p3_features_N561.pkl, results/stage3/features_N561/
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage3_common as S3  # noqa: E402
from stage3_encoder import pop, restrict  # noqa: E402  (installs Stage 3 patches)
import stage2c_features as F  # noqa: E402

if __name__ == "__main__":
    N = int(pop("--N", "561"))
    restrict(N)
    sys.argv += ["--enc-dir", str(S3.RUNS / f"encoder_N{N}"), "--out", str(S3.CACHE / f"p3_features_N{N}.pkl"),
                 "--res", str(S3.RES / f"features_N{N}")]
    F.main()
