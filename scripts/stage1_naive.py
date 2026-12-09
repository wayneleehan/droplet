#!/usr/bin/env python
"""Stage 1 external test (NO training): the 5 final-epoch naive E2E models (runs/naive_e2e/cnxs_rgb_aug,
fold{k}_final.pt, ConvNeXt-S, 512 px letterbox) on every scene of a batch.  Reuses train_naive_e2e
(letterbox, NaiveNet, TargetNorm, predict, measure_latency) unchanged.

    .venv/bin/python scripts/stage1_naive.py                         # new 290 -> results/stage1_external/naive_preds.csv
    .venv/bin/python scripts/stage1_naive.py --batch old --out <csv>  # reproduction check vs stored OOF preds
Output rows keyed by scene_index (one row per scene x fold model).
"""
import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import timm  # noqa: E402
import train_naive_e2e as tn  # noqa: E402

RUN = ROOT / "runs/naive_e2e/cnxs_rgb_aug"
DSDIR = {"new": ROOT / "data/drive_raw/expanded_public_trial_10k_add_20261125-134441",
         "old": ROOT / "data/drive_raw/expanded_public_trial_2500_20261111-105236"}
CANON = {"new": ROOT / "data/meta/new10k_scenes_canonical.csv", "old": ROOT / "data/meta/scenes_canonical.csv"}


class LB(torch.utils.data.Dataset):
    def __init__(self, ds, ids, size):
        self.ds, self.ids, self.size = ds, ids, size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        si = self.ids[i]
        img = cv2.cvtColor(cv2.imread(str(self.ds / "scenes" / f"scene_{si + 1:05d}.png")), cv2.COLOR_BGR2RGB)
        return si, torch.from_numpy(tn.letterbox(img, self.size, False)).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="new", choices=["new", "old"])
    ap.add_argument("--out", default=str(ROOT / "results/stage1_external/naive_preds.csv"))
    a = ap.parse_args()
    cfg = json.loads((RUN / "config.json").read_text())
    args = Namespace(**cfg)
    sc = pd.read_csv(CANON[a.batch]).set_index("scene_index")
    ids = sc.index.tolist()
    dl = torch.utils.data.DataLoader(LB(DSDIR[a.batch], ids, args.img_size), batch_size=None, num_workers=8,
                                     worker_init_fn=tn.worker_init)
    got = dict(dl)
    order = [int(s) for s in ids]
    x = torch.stack([got[s] for s in order])
    gt = sc.loc[order, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy(np.float64)
    orig = timm.create_model
    timm.create_model = lambda *aa, **kw: orig(*aa, **{**kw, "pretrained": False})  # weights come from the ckpt
    rows, lat = [], {}
    for k in range(5):
        ck = torch.load(RUN / f"fold{k}_final.pt", map_location="cpu", weights_only=False)
        model = tn.NaiveNet(args)
        model.load_state_dict(ck["model"])
        model = model.cuda().eval()
        tnorm = tn.TargetNorm(ck["tnorm"]["mu"], ck["tnorm"]["sd"])
        pr = tn.predict(model, x, tnorm, args.use_dye_channel)
        for s, p, g in zip(order, pr, gt):
            rows.append(dict(scene_index=s, model="naive", fold=k, tta=False, xy_mode="direct", centres="none",
                             pred_x=p[0], pred_y=p[1], pred_z=p[2], gt_x=g[0], gt_y=g[1], gt_z=g[2]))
        if a.batch == "new" and k == 0:
            imgs = [cv2.cvtColor(cv2.imread(str(DSDIR["new"] / "scenes" / f"scene_{s + 1:05d}.png")), cv2.COLOR_BGR2RGB)
                    for s in order[:10]]
            lat = tn.measure_latency(model, imgs, args.img_size, False)
        del model
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    if lat:
        Path(a.out).with_suffix(".latency.json").write_text(json.dumps(lat, indent=1))
    print("wrote", a.out, len(df), "rows; latency", lat)


if __name__ == "__main__":
    main()
