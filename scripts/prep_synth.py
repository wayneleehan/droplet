"""Convert synthetic drop batches (data/drive_raw/<batch>/{scenes,masks,satellite_masks,labels}) to 4-state masks
(0 bg, 1 drop+satellites, 255 1-px boundary band), split.csv and drops_gt.csv under data/derived/synth4."""
import csv
import json
import os
import random
import sys
from multiprocessing import Pool

import cv2
import numpy as np

RAW, OUT = "data/drive_raw", "data/derived/synth4"
K3 = np.ones((3, 3), np.uint8)


def work(args):
    b, sc = args
    main = cv2.imread(f"{RAW}/{b}/masks/{sc}.png", cv2.IMREAD_UNCHANGED)
    sat = cv2.imread(f"{RAW}/{b}/satellite_masks/{sc}.png", cv2.IMREAD_UNCHANGED)
    assert main is not None and sat is not None and main.shape == sat.shape, (b, sc)
    fg = ((main > 0) | (sat > 0)).astype(np.uint8)
    m = fg.copy()
    m[cv2.dilate(fg, K3) != cv2.erode(fg, K3)] = 255
    os.makedirs(f"{OUT}/{b}", exist_ok=True)
    cv2.imwrite(f"{OUT}/{b}/{sc}.png", m)
    lab = json.load(open(f"{RAW}/{b}/labels/{sc}.json"))
    area = {int(i): int(c) for i, c in zip(*np.unique(main[main > 0], return_counts=True))}
    rows = []
    for d in lab["drops"]:
        x0, y0, x1, y1 = d["bbox_px"]
        rows.append(dict(batch=b, scene=sc, instance_id=d["instance_id"], impact_angle_deg=d["impact_angle_deg"],
                         width_mm=d["width_mm"], length_mm=d["length_mm"], direction_deg=d["direction_deg"],
                         truncated=d["truncated"], x0=x0, y0=y0, x1=x1, y1=y1,
                         area_px=area.get(int(d["instance_id"]), 0)))
    return b, sc, int(fg.sum()), int((m == 255).sum()), m.size, rows


def main():
    jobs = []
    for b in sorted(os.listdir(RAW)):
        if not os.path.isdir(f"{RAW}/{b}/scenes"):
            continue
        for f in sorted(os.listdir(f"{RAW}/{b}/scenes")):
            if not f.endswith(".png"):
                continue
            sc = f[:-4]
            if all(os.path.exists(f"{RAW}/{b}/{d}/{sc}.{e}") for d, e in
                   (("masks", "png"), ("satellite_masks", "png"), ("labels", "json"))):
                jobs.append((b, sc))
            else:
                print("incomplete, skipped:", b, sc)
    with Pool(16) as p:
        res = p.map(work, jobs, chunksize=2)
    split, drops, fg, ign, tot = [], [], 0, 0, 0
    for b in sorted({r[0] for r in res}):
        scs = [r[1] for r in res if r[0] == b]
        val = set(random.Random(f"0{b}").sample(scs, max(1, round(0.15 * len(scs)))))
        split += [dict(set="val" if s in val else "train", split=b, id=s, doc=b) for s in scs]
    for b, sc, f, i, n, rows in res:
        fg += f; ign += i; tot += n; drops += rows
    os.makedirs(OUT, exist_ok=True)
    for name, rows in (("split.csv", split), ("drops_gt.csv", drops)):
        with open(f"{OUT}/{name}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    nt = sum(r["set"] == "train" for r in split)
    print(f"scenes train {nt} / val {len(split) - nt}; drops {len(drops)}; fg fraction {fg / tot:.4f}; "
          f"ignore fraction {ign / tot:.4f}")


if __name__ == "__main__":
    main()
