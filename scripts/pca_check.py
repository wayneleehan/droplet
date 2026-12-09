"""Stage 2: frozen DINOv3 feature PCA check (no labels needed).

N stained val images (fixed seed) -> long side resized to --long, padded (bottom/right,
edge replicate) to a multiple of the patch size -> frozen backbone (BF16, sdpa) ->
last-layer patch tokens (CLS + register tokens dropped, count read from config) ->
one PCA fitted jointly over all images' non-padding patches -> first 3 PCs as RGB.

--detrend: before PCA, regress features on a degree-2 polynomial of normalized patch
coordinates and keep the residual (removes the smooth position-driven component that
otherwise dominates the top PCs on document pages).
--per_image: fit one PCA per image instead of one joint PCA.

Output: qc/pca/<model>[_detrend][_perimg]/<split>_<id>.png = stained | clean (reference) | PCA RGB
        qc/pca/<model>/pca_info.json     explained variance, token grid sizes
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModel

MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet stats, as used by DINOv3 LVD models
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_resized(path, long_side):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def pad_to(img, m):
    h, w = img.shape[:2]
    return cv2.copyMakeBorder(img, 0, -h % m, 0, -w % m, cv2.BORDER_REPLICATE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/dinov3-vith16plus-pretrain-lvd1689m")
    p.add_argument("--raw", default="data/raw/WACV2025-StainDoc/StainDoc")
    p.add_argument("--split_csv", default="data/meta/split.csv")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--long", type=int, default=1024)
    p.add_argument("--out", default="qc/pca")
    p.add_argument("--detrend", action="store_true")
    p.add_argument("--per_image", action="store_true")
    a = p.parse_args()

    cfg = AutoConfig.from_pretrained(a.model)
    ps, n_prefix = cfg.patch_size, 1 + cfg.num_register_tokens
    model = AutoModel.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()

    sp = pd.read_csv(a.split_csv)
    pick = sp[sp.set == "val"].sample(a.n, random_state=a.seed).sort_values(["split", "id"])

    feats, metas = [], []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for r in pick.itertuples():
        img = load_resized(f"{a.raw}/{r.split}/input/{r.id}.jpg", a.long)
        h, w = img.shape[:2]
        x = (pad_to(img, ps).astype(np.float32) / 255 - MEAN) / STD
        x = torch.from_numpy(x).permute(2, 0, 1)[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            tok = model(pixel_values=x).last_hidden_state[0, n_prefix:].float()
        gh, gw = x.shape[2] // ps, x.shape[3] // ps
        assert tok.shape[0] == gh * gw, (tok.shape, gh, gw)
        valid = np.zeros((gh, gw), bool)
        valid[: -(-h // ps), : -(-w // ps)] = True  # patches touching real image content
        feats.append(tok.cpu().numpy().reshape(gh, gw, -1))
        metas.append(dict(split=r.split, id=int(r.id), h=h, w=w, gh=gh, gw=gw, valid=valid, img=img))
    dt = time.time() - t0

    def coords(m):
        yy, xx = np.mgrid[0:m["gh"], 0:m["gw"]].astype(np.float32)
        yy, xx = yy / m["gh"] * 2 - 1, xx / m["gw"] * 2 - 1
        return np.stack([np.ones_like(xx), xx, yy, xx * xx, yy * yy, xx * yy], -1)

    if a.detrend:
        C = np.concatenate([coords(m)[m["valid"]] for m in metas])
        X = np.concatenate([f[m["valid"]] for f, m in zip(feats, metas)])
        B, *_ = np.linalg.lstsq(C, X, rcond=None)
        r2 = 1 - ((X - C @ B) ** 2).sum() / ((X - X.mean(0)) ** 2).sum()
        print(f"position polynomial explains {r2:.3f} of feature variance")
        feats = [f - coords(m) @ B for f, m in zip(feats, metas)]

    def fit(fs, ms):
        X = np.concatenate([f[m["valid"]] for f, m in zip(fs, ms)])
        mu = X.mean(0)
        _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
        P = (X - mu) @ Vt[:3].T
        return mu, Vt[:3], np.percentile(P, 1, 0), np.percentile(P, 99, 0), (S ** 2) / (S ** 2).sum()

    joint = fit(feats, metas)
    ev = joint[4]
    od = f"{a.out}/{a.model.split('/')[-1]}" + ("_detrend" if a.detrend else "") + ("_perimg" if a.per_image else "")
    os.makedirs(od, exist_ok=True)
    for f, m in zip(feats, metas):
        mu, V3, lo, hi, _ = fit([f], [m]) if a.per_image else joint
        pc = np.clip(((f - mu) @ V3.T - lo) / (hi - lo), 0, 1)
        rgb = cv2.resize((pc * 255).astype(np.uint8), (m["gw"] * ps, m["gh"] * ps), interpolation=cv2.INTER_NEAREST)
        rgb = rgb[: m["h"], : m["w"]]
        clean = load_resized(f"{a.raw}/{m['split']}/target/{m['id']}.jpg", a.long)
        clean = cv2.resize(clean, (m["w"], m["h"]))
        sep = np.full((m["h"], 8, 3), 255, np.uint8)
        panel = np.concatenate([m["img"], sep, clean, sep, rgb], 1)
        cv2.imwrite(f"{od}/{m['split']}_{m['id']}.png", cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    info = dict(model=a.model, detrend=a.detrend, per_image=a.per_image, n_prefix_tokens=n_prefix, patch=ps, long_side=a.long,
                images=[f"{m['split']}/{m['id']}" for m in metas],
                grids=[[m["gh"], m["gw"]] for m in metas],
                explained_var_top3=ev[:3].round(4).tolist(), explained_var_top10_sum=float(ev[:10].sum()),
                fwd_s_per_image=dt / len(metas), peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30)
    json.dump(info, open(f"{od}/pca_info.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
