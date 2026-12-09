#!/usr/bin/env python
"""Single-image inference with a bundled PhysicsOriginNet checkpoint + batch-1 GPU latency.

  python scripts/infer_single_image.py --ckpt runs/step3b/phase2_frozen/fold0/physics_origin_net.pt \
      --image data/drive_raw/expanded_public_trial_2500_20261111-105236/scenes/scene_00001.png

Prints (X0, Y0, Z0) mm (hybrid = IRLS XY + ST Z, and the ST-XY variant), the number of detections,
the GT source when the image is one of the dataset scenes (data/meta/scenes_canonical.csv), and the
end-to-end latency (bf16 autocast for detector + encoder; image already decoded and on the GPU;
mean / median over --runs after --warmup) with a per-stage breakdown (detector, paper colour, crops,
encoder, IRLS + Set Transformer; stage timing uses cuda synchronisation between stages).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.io import ImageReadMode, read_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from models.physics_origin_net import PhysicsOriginNet  # noqa: E402

STAGES = ["detector", "paper", "crops", "encoder", "irls_st"]


def gt_for(image_path):
    import csv
    name = Path(image_path).name
    with open(ROOT / "data/meta/scenes_canonical.csv") as f:
        for r in csv.DictReader(f):
            if Path(r["scene_path"]).name == name:
                return int(r["scene_index"]), np.array([float(r["source_x_mm"]), float(r["source_y_mm"]),
                                                        float(r["source_z_mm"])])
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--fp32", action="store_true", help="disable bf16 autocast")
    ap.add_argument("--tta", action="store_true", help="4-rot encoder TTA")
    ap.add_argument("--json", help="optional output json")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    model = PhysicsOriginNet.from_checkpoint(a.ckpt, amp=not a.fp32).to(dev).eval()
    model.encoder.to(memory_format=torch.channels_last)
    img = read_image(a.image, mode=ImageReadMode.RGB)            # uint8 (3, H, W)
    x = img.to(dev)
    with torch.no_grad():
        P = model.perceive(x, tta=a.tta)
        oh = model.forward_from_perception(P, xy_mode="hybrid", return_aux=True)
        ost = model.forward_from_perception(P, xy_mode="st")
    pred = oh["pred_xyz"][0].cpu().numpy()
    pst = ost[0].cpu().numpy()
    aux = oh["aux"][0]
    meta = getattr(model, "meta", {})
    print(f"checkpoint: {a.ckpt} (fold {meta.get('fold')}, variant {meta.get('variant')}); image {a.image} {tuple(img.shape)}")
    print(f"detections K = {aux['n_det']} (tau {model.detector.config['tau']:.2f}); fallback = {aux['fallback']}")
    print(f"(X0, Y0, Z0) hybrid = ({pred[0]:.2f}, {pred[1]:.2f}, {pred[2]:.2f}) mm")
    print(f"(X0, Y0, Z0) ST-XY  = ({pst[0]:.2f}, {pst[1]:.2f}, {pst[2]:.2f}) mm")
    si, gt = gt_for(a.image)
    res = dict(ckpt=a.ckpt, image=a.image, K=aux["n_det"], pred_hybrid=pred.tolist(), pred_st=pst.tolist())
    if gt is not None:
        val = meta.get("val_scenes")
        tag = "" if val is None else (" (val scene of this fold)" if si in val else " (WARNING: training scene of this fold)")
        e = pred - gt
        print(f"GT scene {si}{tag}: ({gt[0]:.2f}, {gt[1]:.2f}, {gt[2]:.2f}) mm -> hybrid E_XY {np.hypot(*e[:2]):.2f}, "
              f"|dZ| {abs(e[2]):.2f}, E_3D {np.linalg.norm(e):.2f} mm; ST-XY E_3D {np.linalg.norm(pst - gt):.2f} mm")
        res.update(scene_index=si, gt=gt.tolist(), E_3D_hybrid=float(np.linalg.norm(e)),
                   E_3D_st=float(np.linalg.norm(pst - gt)))
    if dev.type != "cuda":
        print("no CUDA: latency not measured")
        return

    def run_once(timed):
        model._timing = {} if timed else None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x, tta=a.tta)
        torch.cuda.synchronize()
        t = 1000 * (time.perf_counter() - t0)
        st = {k: v for k, v in (model._timing or {}).items() if not k.startswith("_")}
        model._timing = None
        return t, st

    for _ in range(a.warmup):
        run_once(False)
    tot = np.array([run_once(False)[0] for _ in range(a.runs)])
    br = [run_once(True) for _ in range(a.runs)]
    tt = np.array([b[0] for b in br])
    stage = {s: np.array([b[1].get(s, 0.0) for b in br]) for s in STAGES}
    print(f"\nbatch-1 GPU latency ({'fp32' if a.fp32 else 'bf16'}{', TTA' if a.tta else ''}; {a.runs} runs after "
          f"{a.warmup} warm-up; {torch.cuda.get_device_name()}):")
    print(f"  end-to-end   mean {tot.mean():7.1f} ms   median {np.median(tot):7.1f} ms   (no stage syncs)")
    print(f"  with syncs   mean {tt.mean():7.1f} ms   median {np.median(tt):7.1f} ms   breakdown (mean / median):")
    for s in STAGES:
        print(f"    {s:9s} {stage[s].mean():7.2f} / {np.median(stage[s]):7.2f} ms")
    print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
    res["latency_ms"] = dict(mean=float(tot.mean()), median=float(np.median(tot)), mean_synced=float(tt.mean()),
                             stages={s: dict(mean=float(stage[s].mean()), median=float(np.median(stage[s])))
                                     for s in STAGES}, runs=a.runs, warmup=a.warmup, bf16=not a.fp32,
                             gpu=torch.cuda.get_device_name(), peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
