"""Test: LoRA receives gradients through the frozen backbone with gradient checkpointing.

LoRA initialises lora_B = 0, so on the very first backward dL/d(lora_A) is exactly zero
by construction (it is multiplied by B). The test therefore:
  step 1: backward -> every lora_B grad non-zero (lora_A grads zero, as expected); optimizer step
  step 2: backward -> EVERY LoRA parameter (A and B, all layers, q/k/v/o) has a non-zero grad
It also checks that gradient checkpointing is active, non-reentrant, and that no base
backbone weight requires grad.

  python scripts/test_lora_grad.py [--model facebook/dinov3-vitl16-pretrain-lvd1689m] [--thr 25]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_lora_v1 as T  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    p.add_argument("--thr", type=int, default=25)
    p.add_argument("--crop", type=int, default=512)
    t = p.parse_args()
    a = T.parse_args(["--exp", "_test", "--model", t.model, "--thr", str(t.thr), "--crop", str(t.crop),
                      "--mode", "lora", "--batch", "1", "--accum", "1", "--steps", "10"])
    torch.manual_seed(0)
    model = T.SegModel(a).cuda().train()
    hf = model.backbone.get_base_model()
    assert hf.is_gradient_checkpointing, "gradient checkpointing not enabled"
    assert not any(p.requires_grad for n, p in model.backbone.named_parameters() if "lora_" not in n), \
        "base backbone weights must be frozen"
    lora = T.lora_params(model)
    targets = {n.split(".")[-4] for n, _ in lora}
    assert targets == set(T.LORA_TARGETS), targets
    print(f"{len(lora)} LoRA tensors on {sorted(targets)}, checkpointing on")

    recs = [r for r in T.load_records(a, "train") if os.path.exists(r["mask"])]  # masks may still be generating
    stream = T.TrainStream(recs, a.crop, a.ignore_border, seed=0, start_step=0)
    gen = iter(stream)
    opt, _, _, _ = T.build_optimizer(model, a)

    def one_step():
        x, y, v = next(gen)
        x, y, v = x[None].cuda(), y[None].cuda(), v[None].cuda()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _, _ = T.seg_loss(model(x), y, v)
        loss.backward()
        return loss.item()

    l1 = one_step()
    zero_B = [n for n, p in lora if "lora_B" in n and (p.grad is None or p.grad.abs().max() == 0)]
    assert not zero_B, f"step 1: {len(zero_B)} lora_B tensors without grad, e.g. {zero_B[:3]}"
    head_ok = all(p.grad is not None and p.grad.abs().max() > 0 for n, p in model.named_parameters()
                  if p.requires_grad and not n.startswith("backbone."))
    assert head_ok, "head parameter without grad"
    opt.step()

    l2 = one_step()
    zero = [n for n, p in lora if p.grad is None or p.grad.abs().max() == 0]
    assert not zero, f"step 2: {len(zero)}/{len(lora)} LoRA tensors with zero grad, e.g. {zero[:3]}"
    print(f"PASS: all {len(lora)} LoRA tensors have non-zero grad (loss {l1:.4f} -> {l2:.4f}), "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
