#!/usr/bin/env python
"""Stage 3 -- 5-fold micro-encoder retrain (Stage 2c recipe unchanged: scripts/stage2c_encoder.py, stage A 60 epochs +
stage B 30 epochs, final epoch) on a Stage 3 training subset N (561 = all; 424 = LC middle point).  Fold split
data/meta/stage3_folds.json restricted to the subset; encoder k never sees the scenes of fold k.

    .venv/bin/python scripts/stage3_encoder.py --N 561 --folds 0,1,2,3,4     # -> runs/stage3/encoder_N561/fold{k}
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage3_common as S3  # noqa: E402

S3.install()
import stage2c_common as S  # noqa: E402
import stage2c_encoder as E  # noqa: E402


def pop(flag, default):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


def restrict(N):
    ids = set(json.loads(S3.SUB3.read_text())["subsets"][str(N)])
    lf, lp = S.load_folds, S.load_prep

    def load_folds():
        folds, fold_of = lf()
        return {k: [i for i in v if i in ids] for k, v in folds.items()}, {i: f for i, f in fold_of.items() if i in ids}

    def load_prep():
        info, meta, anch = lp()
        return info, meta[meta.id.isin(ids)].reset_index(drop=True), anch
    S.load_folds, S.load_prep = load_folds, load_prep
    return ids


if __name__ == "__main__":
    N = int(pop("--N", "561"))
    ids = restrict(N)
    assert len(ids) == N
    if "--out" not in sys.argv:
        sys.argv += ["--out", str(S3.RUNS / f"encoder_N{N}")]
    E.main()
