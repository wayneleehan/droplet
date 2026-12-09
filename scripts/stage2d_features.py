#!/usr/bin/env python
"""Stage 2d -- in-sample perception-k features for per-encoder stacking (Task A candidate a2) and the
OOF-vs-in-sample encoder error gap (noise magnitudes for candidates a1 / a2).

For k = 0..4: perception k = detector_k (old CV, frozen) + Stage 2c encoder_k, run no-TTA on the training scenes of
the OTHER folds (encoder_k trained on them = in-sample), same inference path as scripts/stage2c_features.py
(detector decode, top k_max, perceive_one, Hungarian 4 mm match_frame).  Held-out fold k features are the existing
OOF features (cache/stage2c/p2c_features.pkl).

Outputs: cache/stage2d/insample_features.pkl  {k: {id: drops}}  and results/stage2d/perdrop_det_insample.csv.gz

    .venv/bin/python scripts/stage2d_features.py
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage2c_common as S  # noqa: E402
from stage2c_features import load_models  # noqa: E402
from stage2_phase3 import img_loader  # noqa: E402
from train_step3b_e2e import match_frame  # noqa: E402
from models.physics_origin_net import paper_colour  # noqa: E402

CACHE = ROOT / "cache/stage2d"
RES = ROOT / "results/stage2d"
OUT_PKL = CACHE / "insample_features.pkl"


@torch.no_grad()
def run(ids, m, k, ci, dev):
    out = []
    for i, img in img_loader(ids, 4):
        b, si = C.parse(i)
        x = img.to(dev)[None].float() / 255.0
        pad = paper_colour(x[0])
        with m._autocast(dev):
            o = m.detector(x)
        c, p = m.detector.decode(o)[0]
        order = torch.argsort(p, descending=True)[: m.config["k_max"]]
        c, p = c[order].float(), p[order].float()
        P = m.perceive_one(x[0], c, p, tta=False, pad_rgb=pad)
        d = match_frame(P, si, ci[b])
        d["id"], d["k"], d["tta"], d["model"] = i, k, False, "new_insample"
        out.append(d)
    return out


def main():
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    folds, fold_of = S.load_folds()
    ci = {b: pd.read_csv(C.DS[b] / "candidate_index.csv") for b in ("old", "new")}
    CACHE.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    frames, t0 = [], time.time()
    for k in range(5):
        _, m = load_models(k, S.RUNS / "encoder", dev)
        ids = sorted(i for i, f in fold_of.items() if f != k)
        frames += run(ids, m, k, ci, dev)
        print(f"k={k} {len(ids)} scenes done {time.time() - t0:.0f}s", flush=True)
        del m
        torch.cuda.empty_cache()
    D = pd.concat(frames, ignore_index=True)
    D.to_csv(RES / "perdrop_det_insample.csv.gz", index=False)
    store = {k: {} for k in range(5)}
    for (k, i), g in D.groupby(["k", "id"]):
        store[k][i] = C._drops_from_frame(g, "", False)
    for k in range(5):
        for i, f in fold_of.items():
            if f != k:
                store[k].setdefault(i, C.empty_drops())
    pickle.dump(store, open(OUT_PKL, "wb"))
    print(f"wrote {OUT_PKL} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
