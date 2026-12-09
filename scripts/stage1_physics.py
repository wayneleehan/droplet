#!/usr/bin/env python
"""Stage 1 external test (NO training): run the 10 frozen PhysicsOriginNet checkpoints
(Phase 2 frozen + Phase 3 e2e, folds 0-4) on scenes of a batch and store per-scene raw outputs.

Per scene, every model is run on the SAME decoded image (image read once):
  * detector forward once -> decode with the checkpoint's tau / margin / r_nms (= model.detect) and,
    diagnostic only, decode with margin 0 (edge-margin check)
  * perception no-TTA and 4-rot encoder TTA (model.perceive_one, i.e. exactly model.perceive)
    -> forward_from_perception xy_mode hybrid and st
  * per-drop matching of detections to candidate GT drops (train_step3b_e2e.match_frame, Hungarian 4 mm
    on refined centres) for both TTA settings
  * GT-centre diagnostic: perceive_one at the GT candidate centres (conf = 1) -> per-drop encoder metrics on
    GT crops and a GT-centre 3D prediction (hybrid / st), no-TTA and TTA
  * cuda-synchronised stage timings (detector, paper colour, encoder no-TTA / TTA, IRLS+ST)

    .venv/bin/python scripts/stage1_physics.py                     # new 290 scenes -> results/stage1_external/raw
    .venv/bin/python scripts/stage1_physics.py --batch old --scenes 0,4,7 --out <dir>   # reproduction check

Results are written per scene (resumable): <out>/scene_<scene_index:04d>.pkl, keyed by scene_index.
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_step3b_e2e import match_frame  # noqa: E402
from models.physics_origin_net import PhysicsOriginNet, paper_colour  # noqa: E402

NEW = ROOT / "data/drive_raw/expanded_public_trial_10k_add_20261125-134441"
OLD = ROOT / "data/drive_raw/expanded_public_trial_2500_20261111-105236"
CANON = {"new": ROOT / "data/meta/new10k_scenes_canonical.csv", "old": ROOT / "data/meta/scenes_canonical.csv"}
DSDIR = {"new": NEW, "old": OLD}
CKPTS = {"phase2": ROOT / "runs/step3b/phase2_frozen/fold{k}/physics_origin_net.pt",
         "phase3": ROOT / "runs/step3b/phase3_e2e/fold{k}/physics_origin_net.pt"}
GT_KEYS = ["direction_deg", "impact_angle_deg", "width_mm", "length_mm", "tail_length_mm", "spine_count",
           "satellite_count"]
H_PX = 2970


class Scenes(torch.utils.data.Dataset):
    def __init__(self, ds, ids):
        self.ds, self.ids = ds, list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        si = self.ids[i]
        img = cv2.imread(str(self.ds / "scenes" / f"scene_{si + 1:05d}.png"), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(si)
        return si, torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).contiguous()


def worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def gt_frame(P, g):
    """Per-drop frame for perception run at the GT candidate centres (row k <-> candidate k)."""
    G = lambda k: P[k].detach().float().cpu().numpy().astype(np.float64)  # noqa: E731
    u = G("unit_dir")
    df = pd.DataFrame(dict(scene_index=g.scene_index.to_numpy(), drop_id=g.drop_id.to_numpy(),
                           valid_prob=G("valid_prob"),
                           ctr_delta_x_mm=G("center_delta_mm")[:, 0], ctr_delta_y_mm=G("center_delta_mm")[:, 1]))
    df["pred_direction_deg"] = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
    df["pred_log_var"] = G("log_var")
    df["pred_impact_angle_deg"] = G("alpha_deg")
    df["pred_width_mm"], df["pred_length_mm"] = np.exp(G("log_W")), np.exp(G("log_L"))
    df["pred_tail_length_mm"] = np.expm1(G("log1p_tail"))
    df["pred_spine_count"], df["pred_satellite_count"] = np.expm1(G("log1p_spine")), np.expm1(G("log1p_sat"))
    for c in GT_KEYS + ["center_mm_x", "center_mm_y"]:
        df["gt_" + c] = g[c].to_numpy()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="new", choices=["new", "old"])
    ap.add_argument("--scenes", default="all", help="comma list of scene_index or 'all'")
    ap.add_argument("--models", default="phase2,phase3")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", default=str(ROOT / "results/stage1_external/raw"))
    ap.add_argument("--no-gt-centres", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc = pd.read_csv(CANON[a.batch]).set_index("scene_index")
    ds = DSDIR[a.batch]
    ci = pd.read_csv(ds / "candidate_index.csv")
    ids = sc.index.tolist() if a.scenes == "all" else [int(s) for s in a.scenes.split(",")]
    todo = [si for si in ids if not (out / f"scene_{si:04d}.pkl").exists()]
    print(f"{len(ids)} scenes requested, {len(todo)} to do -> {out}", flush=True)
    if not todo:
        return
    models = {}
    for tag in a.models.split(","):
        for k in [int(f) for f in a.folds.split(",")]:
            m = PhysicsOriginNet.from_checkpoint(str(CKPTS[tag]).format(k=k)).to(dev).eval()
            m.encoder.to(memory_format=torch.channels_last)
            models[(tag, k)] = m
    # Phase 3 keeps the Phase 2 detector frozen: verify (then the margin-0 decode is shared)
    for k in [int(f) for f in a.folds.split(",")]:
        if ("phase2", k) in models and ("phase3", k) in models:
            s2 = models[("phase2", k)].detector.state_dict()
            s3 = models[("phase3", k)].detector.state_dict()
            same = all(torch.equal(s2[n], s3[n]) for n in s2)
            print(f"fold {k}: phase3 detector identical to phase2 detector: {same}; config "
                  f"{ {kk: models[('phase2', k)].detector.config[kk] for kk in ('tau', 'margin_px', 'r_nms_mm', 'k_max')} }",
                  flush=True)
    dl = torch.utils.data.DataLoader(Scenes(ds, todo), batch_size=None, shuffle=False, num_workers=a.workers,
                                     worker_init_fn=worker_init, prefetch_factor=2 if a.workers else None)
    t_all = time.time()
    for n_done, (si, img) in enumerate(dl):
        si = int(si)
        gt = sc.loc[si, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy(np.float64)
        g = ci[ci.scene_index == si].sort_values("drop_id")
        gt_px = torch.tensor(np.stack([g.center_mm_x.to_numpy() * 10.0, H_PX - g.center_mm_y.to_numpy() * 10.0], 1),
                             dtype=torch.float32, device=dev)
        x = img.to(dev)[None].float() / 255.0
        preds, drops, gtdrops, dets, timing = [], [], [], [], []
        with torch.no_grad():
            for (tag, k), m in models.items():
                tm = {}
                t0 = sync()
                with m._autocast(dev):
                    o = m.detector(x)
                t1 = sync()
                c, p = m.detector.decode(o)[0]
                order = torch.argsort(p, descending=True)[: m.config["k_max"]]
                c, p = c[order].float(), p[order].float()
                t2 = sync()
                tm["detector"] = (t2 - t0) * 1e3
                c0, p0 = m.detector.decode(o, margin_px=0)[0]
                dets.append(dict(model=tag, fold=k, kind="deployed", xy_px=c.cpu().numpy(), conf=p.cpu().numpy()))
                dets.append(dict(model=tag, fold=k, kind="margin0", xy_px=c0.float().cpu().numpy(),
                                 conf=p0.float().cpu().numpy()))
                t3 = sync()
                pad = paper_colour(x[0])
                tm["paper"] = (sync() - t3) * 1e3
                for tta in (False, True):
                    t4 = sync()
                    P = m.perceive_one(x[0], c, p, tta=tta, pad_rgb=pad)
                    t5 = sync()
                    for mode in ("hybrid", "st"):
                        t6 = sync()
                        pr = m.forward_from_perception([P], xy_mode=mode)[0].double().cpu().numpy()
                        t7 = sync()
                        if mode == "hybrid":
                            tm[f"head_{'tta' if tta else 'notta'}"] = (t7 - t6) * 1e3
                        preds.append(dict(scene_index=si, model=tag, fold=k, tta=tta, xy_mode=mode, centres="det",
                                          pred_x=pr[0], pred_y=pr[1], pred_z=pr[2], gt_x=gt[0], gt_y=gt[1],
                                          gt_z=gt[2], K=int(P["conf"].shape[0])))
                    tm[f"encoder_{'tta' if tta else 'notta'}"] = (t5 - t4) * 1e3
                    d = match_frame(P, si, ci)
                    d["model"], d["fold"], d["tta"] = tag, k, tta
                    drops.append(d)
                    if not a.no_gt_centres and len(g):
                        Pg = m.perceive_one(x[0], gt_px, torch.ones(len(g), device=dev), tta=tta, pad_rgb=pad)
                        dg = gt_frame(Pg, g)
                        dg["model"], dg["fold"], dg["tta"] = tag, k, tta
                        gtdrops.append(dg)
                        for mode in ("hybrid", "st"):
                            pr = m.forward_from_perception([Pg], xy_mode=mode)[0].double().cpu().numpy()
                            preds.append(dict(scene_index=si, model=tag, fold=k, tta=tta, xy_mode=mode,
                                              centres="gt", pred_x=pr[0], pred_y=pr[1], pred_z=pr[2], gt_x=gt[0],
                                              gt_y=gt[1], gt_z=gt[2], K=len(g)))
                tm["total_notta"] = tm["detector"] + tm["paper"] + tm["encoder_notta"] + tm["head_notta"]
                tm["total_tta"] = tm["detector"] + tm["paper"] + tm["encoder_tta"] + tm["head_tta"]
                timing.append(dict(scene_index=si, model=tag, fold=k, K=int(len(p)), **tm))
        rec = dict(scene_index=si, preds=pd.DataFrame(preds), drops=pd.concat(drops, ignore_index=True),
                   gtdrops=pd.concat(gtdrops, ignore_index=True) if gtdrops else None, dets=dets,
                   timing=pd.DataFrame(timing), n_cand=len(g))
        tmp = out / f"scene_{si:04d}.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(rec, f)
        tmp.rename(out / f"scene_{si:04d}.pkl")
        el = time.time() - t_all
        print(f"[{n_done + 1}/{len(todo)}] scene {si} K_cand {len(g)} done; {el / (n_done + 1):.1f} s/scene, "
              f"eta {el / (n_done + 1) * (len(todo) - n_done - 1) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
