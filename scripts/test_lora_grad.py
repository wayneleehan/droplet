"""Tests for the v2 model and loss (v1 test: scripts/legacy/test_lora_grad_v1.py).

A. DropletCompositeLoss on hand-made logits (CPU/GPU, no backbone):
   - ignore pixels (255) receive exactly zero gradient
   - a hard-negative pixel (2) gets hard_neg_weight x the gradient of a background pixel
   - the ring-bounded instance Dice is not minimised by p = 1 everywhere
B. Dual-path model under gradient checkpointing on a synthetic page with a 5x5 droplet (1),
   a hard-negative patch (2) and an ignore ring (255):
   step 1: backward -> every lora_B grad finite and non-zero (lora_A is zero by construction,
           lora_B = 0 at init), every shallow-stem / head parameter finite and non-zero;
           optimizer step
   step 2: backward -> EVERY LoRA tensor (A and B, all layers, q/k/v/o) finite and non-zero
   plus: checkpointing active, no base backbone weight requires grad.

  python scripts/test_lora_grad.py [--model facebook/dinov3-vitl16-pretrain-lvd1689m] [--crop 256]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_lora as T  # noqa: E402
from seg_metrics import FG, HN, IGN  # noqa: E402


def synthetic(crop):
    """Paper-like image + 4-state mask: 5x5 droplet with a 2 px ignore ring, blue hard-negative patch."""
    img = np.full((crop, crop, 3), 235, np.uint8)
    mask = np.zeros((crop, crop), np.uint8)
    cy, cx = crop // 3, crop // 3
    ring = np.zeros_like(mask); ring[cy - 4:cy + 5, cx - 4:cx + 5] = 1
    mask[ring > 0] = IGN
    mask[cy - 2:cy + 3, cx - 2:cx + 3] = FG
    img[cy - 2:cy + 3, cx - 2:cx + 3] = (150, 140, 110)
    y0, x0 = 2 * crop // 3, crop // 2
    mask[y0:y0 + 40, x0:x0 + 60] = HN
    img[y0:y0 + 40, x0:x0 + 60] = (40, 70, 200)
    inst, K = T.instance_map(mask)
    assert K == 1 and (inst == 1).sum() == 25
    return img, mask, inst, K


def test_loss():
    crit = T.DropletCompositeLoss()
    H = W = 64
    mask = torch.zeros(1, H, W, dtype=torch.uint8)
    mask[0, 10:15, 10:15] = FG
    mask[0, 8:17, 8:10] = IGN
    mask[0, 40:50, 40:50] = HN
    inst = torch.from_numpy(T.instance_map(mask[0].numpy())[0])[None]
    nk = torch.tensor([1])
    logits = torch.zeros(1, 1, H, W, requires_grad=True)
    loss, _ = crit.focal(logits[:, 0], (mask == FG).float(), mask != IGN, mask == HN), None
    loss.backward()
    g = logits.grad[0, 0]
    assert g[8:17, 8:10].abs().max() == 0, "ignore pixels must get zero gradient"
    ratio = (g[45, 45] / g[30, 30]).item()
    assert abs(ratio - crit.hnw) < 1e-4, f"hard-negative / background grad ratio {ratio}, want {crit.hnw}"
    # degenerate optimum check for the ring-bounded instance Dice
    p_one = torch.ones(1, H, W)
    p_ok = (mask == FG).float()
    d_one = crit.instance_dice(p_one, inst, nk, mask != IGN).item()
    d_ok = crit.instance_dice(p_ok, inst, nk, mask != IGN).item()
    assert d_ok < 1e-6 and d_one > 0.3, (d_ok, d_one)
    # empty crop -> false-positive penalty
    d_empty = crit.instance_dice(torch.full((1, H, W), 0.5), torch.zeros_like(inst), torch.tensor([0]),
                                 torch.ones(1, H, W, dtype=torch.bool)).item()
    assert abs(d_empty - 0.25) < 1e-6, d_empty
    print(f"PASS loss: ignore grad 0, hard-neg grad x{ratio:.1f}, inst-Dice loss p=GT {d_ok:.2e} vs p=1 {d_one:.3f}, "
          f"empty-crop penalty {d_empty:.2f}")


def bad_grads(named):
    return [n for n, p in named if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0]


def test_model(model_name, crop):
    a = T.parse_args(["--exp", "_test", "--model", model_name, "--crop", str(crop), "--mode", "lora",
                      "--batch", "1", "--accum", "1", "--steps", "10"])
    torch.manual_seed(0)
    model = T.SegModel(a).cuda().train()
    hf = model.backbone.get_base_model()
    assert hf.is_gradient_checkpointing, "gradient checkpointing not enabled"
    assert not any(p.requires_grad for n, p in model.backbone.named_parameters() if "lora_" not in n), \
        "base backbone weights must be frozen"
    lora = T.lora_params(model)
    targets = {n.split(".")[-4] for n, _ in lora}
    assert targets == set(T.LORA_TARGETS), targets
    stem = [(f"{k}.{n}", p) for k, mod in model.stem_modules().items() for n, p in mod.named_parameters()]
    head = [(n, p) for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    print(f"{len(lora)} LoRA tensors on {sorted(targets)}, {len(stem)} shallow-stem tensors, checkpointing on")

    img, mask, inst, K = synthetic(crop)
    x = T.to_tensor(img.astype(np.float32))[None].cuda()
    m = torch.from_numpy(mask)[None].cuda()
    ib = torch.from_numpy(inst)[None].cuda()
    nk = torch.tensor([K])
    crit = T.build_loss(a)
    opt, _, _, _ = T.build_optimizer(model, a)

    def one_step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss, parts = crit(logits, m, ib, nk)
        assert torch.isfinite(loss), parts
        loss.backward()
        return loss.item()

    l1 = one_step()
    zero_B = bad_grads([(n, p) for n, p in lora if "lora_B" in n])
    assert not zero_B, f"step 1: {len(zero_B)} lora_B tensors without finite non-zero grad, e.g. {zero_B[:3]}"
    bad_stem = bad_grads(stem)
    assert not bad_stem, f"shallow stem tensors without finite non-zero grad: {bad_stem}"
    bad_head = bad_grads(head)
    assert not bad_head, f"head tensors without finite non-zero grad: {bad_head}"
    opt.step()

    l2 = one_step()
    zero = bad_grads(lora)
    assert not zero, f"step 2: {len(zero)}/{len(lora)} LoRA tensors without finite non-zero grad, e.g. {zero[:3]}"
    assert not bad_grads(stem), "shallow stem lost its gradient at step 2"
    print(f"PASS model: all {len(lora)} LoRA tensors (q/k/v/o, A and B) and all {len(stem)} shallow-stem tensors "
          f"have finite non-zero grads (loss {l1:.4f} -> {l2:.4f}), "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    p.add_argument("--crop", type=int, default=256)
    t = p.parse_args()
    test_loss()
    test_model(t.model, t.crop)


if __name__ == "__main__":
    main()
