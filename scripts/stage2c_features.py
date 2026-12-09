#!/usr/bin/env python
"""Stage 2c -- OOF features and per-drop encoder metrics with the retrained encoders.

PhysicsOriginNet perception k = detector_k (old CV, frozen; runs/step3b/phase2_frozen/fold{k}) + new encoder_k
(runs/stage2c/encoder/fold{k}/final.pt).  Same inference path as scripts/stage1_physics.py (detector decode with
the checkpoint's tau / margin / r_nms, top k_max, perceive_one no-TTA and 4-rot TTA, Hungarian 4 mm matching).

  * training scene s of fold f (old or new): OOF features from perception f (encoder f never saw s; for old scenes
    detector f is also out-of-fold because old scenes keep their original CV fold) -> identical for every model k.
  * test-100: perception k for k = 0..4, no-TTA and TTA.
  * per-drop encoder diagnostics at GT candidate centres (conf 1): new encoder f vs old encoder f on the held-out
    scenes of fold f (both never trained on them), and new encoder k on test-100 (old encoder k on test-100 comes
    from the Stage 1 raw outputs, same drops).

Outputs: cache/stage2c/p2c_features.pkl (Phase 2 store), results/stage2c_encoder/perdrop_{gt,det}_{heldout,test}.csv.gz
(keyed by id + drop_id / det_id).

    .venv/bin/python scripts/stage2c_features.py
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage2c_common as S  # noqa: E402
from stage1_physics import gt_frame  # noqa: E402
from stage2_phase3 import img_loader  # noqa: E402
from train_step3b_e2e import match_frame  # noqa: E402
from models.physics_origin_net import PhysicsOriginNet, paper_colour  # noqa: E402

P2CK = ROOT / "runs/step3b/phase2_frozen/fold{k}/physics_origin_net.pt"
H_PX = 2970


def load_models(k, enc_dir, dev):
    old = PhysicsOriginNet.from_checkpoint(str(P2CK).format(k=k)).to(dev).eval()
    new = PhysicsOriginNet.from_checkpoint(str(P2CK).format(k=k)).to(dev).eval()
    ck = torch.load(Path(enc_dir) / f"fold{k}/final.pt", map_location="cpu", weights_only=False)
    new.encoder.load_state_dict(ck["model"])
    for m in (old, new):
        m.encoder.to(memory_format=torch.channels_last)
    return old, new


@torch.no_grad()
def run_scenes(ids, m_new, m_old, k, ci, dev, do_det=True, do_gt_old=True, workers=4):
    dets, gts = [], []
    for i, img in img_loader(ids, workers):
        b, si = C.parse(i)
        x = img.to(dev)[None].float() / 255.0
        pad = paper_colour(x[0])
        g = ci[b][ci[b].scene_index == si].sort_values("drop_id")
        if do_det:
            with m_new._autocast(dev):
                o = m_new.detector(x)
            c, p = m_new.detector.decode(o)[0]
            order = torch.argsort(p, descending=True)[: m_new.config["k_max"]]
            c, p = c[order].float(), p[order].float()
            for tta in (False, True):
                P = m_new.perceive_one(x[0], c, p, tta=tta, pad_rgb=pad)
                d = match_frame(P, si, ci[b])
                d["id"], d["k"], d["tta"], d["model"] = i, k, tta, "new"
                dets.append(d)
        if len(g):
            gt_px = torch.tensor(np.stack([g.center_mm_x.to_numpy() * 10.0, H_PX - g.center_mm_y.to_numpy() * 10.0], 1),
                                 dtype=torch.float32, device=dev)
            for tag, m in (("new", m_new), ("old", m_old)) if do_gt_old else (("new", m_new),):
                for tta in (False, True):
                    Pg = m.perceive_one(x[0], gt_px, torch.ones(len(g), device=dev), tta=tta, pad_rgb=pad)
                    dg = gt_frame(Pg, g)
                    dg["id"], dg["k"], dg["tta"], dg["model"] = i, k, tta, tag
                    gts.append(dg)
    return dets, gts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc-dir", default=str(S.RUNS / "encoder"))
    ap.add_argument("--out", default=str(S.FEAT_PKL))
    ap.add_argument("--ks", default="0,1,2,3,4")
    ap.add_argument("--max-scenes", type=int, default=0, help="smoke test only")
    ap.add_argument("--res", default=str(S.RES))
    a = ap.parse_args()
    S.RES = Path(a.res)
    ks = [int(x) for x in a.ks.split(",")]
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    t = C.scene_table()
    folds, fold_of = S.load_folds()
    tst = C.test_ids(t)
    ci = {b: pd.read_csv(C.DS[b] / "candidate_index.csv") for b in C.DS}
    det_h, gt_h, det_t, gt_t = [], [], [], []
    t0 = time.time()
    if a.max_scenes:
        folds = {k: v[:a.max_scenes] for k, v in folds.items()}
        tst = tst[:a.max_scenes]
    for k in ks:
        m_old, m_new = load_models(k, a.enc_dir, dev)
        d, g = run_scenes(folds[k], m_new, m_old, k, ci, dev)
        det_h += d
        gt_h += g
        d, g = run_scenes(tst, m_new, m_old, k, ci, dev, do_gt_old=False)
        det_t += d
        gt_t += g
        print(f"k={k} done {time.time() - t0:.0f}s", flush=True)
        del m_old, m_new
        torch.cuda.empty_cache()
    S.RES.mkdir(parents=True, exist_ok=True)
    DH, GH, DT, GT = (pd.concat(x, ignore_index=True) for x in (det_h, gt_h, det_t, gt_t))
    DH.to_csv(S.RES / "perdrop_det_heldout.csv.gz", index=False)
    GH.to_csv(S.RES / "perdrop_gt_heldout.csv.gz", index=False)
    DT.to_csv(S.RES / "perdrop_det_test.csv.gz", index=False)
    GT.to_csv(S.RES / "perdrop_gt_test.csv.gz", index=False)
    store = {"train": {}, "test": {k: {} for k in range(5)}}
    for i, gdf in DH.groupby("id"):
        store["train"][i] = {"notta": C._drops_from_frame(gdf[~gdf.tta], "", False),
                             "tta": C._drops_from_frame(gdf[gdf.tta], "", False), "fold": int(gdf.k.iloc[0])}
    for i in (fold_of if not a.max_scenes else []):
        store["train"].setdefault(i, {"notta": C.empty_drops(), "tta": C.empty_drops(), "fold": fold_of[i]})
    for (k, i), gdf in DT.groupby(["k", "id"]):
        store["test"][k][i] = {"notta": C._drops_from_frame(gdf[~gdf.tta], "", False),
                               "tta": C._drops_from_frame(gdf[gdf.tta], "", False)}
    for k in ks:
        for i in tst:
            store["test"][k].setdefault(i, {"notta": C.empty_drops(), "tta": C.empty_drops()})
    assert all(store["train"][i]["fold"] == fold_of[i] for i in store["train"])
    pickle.dump(store, open(a.out, "wb"))
    n0 = sum(len(v["notta"]["x"]) == 0 for v in store["train"].values())
    print(f"wrote {a.out}: train {len(store['train'])} (empty {n0}), test {len(tst)} x 5; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
