#!/usr/bin/env python
"""Tests for scripts/models/diff_irls.py (run as a script: prints a report, exits 1 on failure).

(a) exact recovery (on/off-page sources)       (b) robustness to 20 % outlier rays
(c) torch.autograd.gradcheck (float64)          (d) finite non-zero grads with padding
(e) real GT data: clean E_XY ~ 0 for all 96 scenes; 0B-noisy (3 deg) E_XY vs 0A RANSAC 11.9 mm
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from models.diff_irls import DifferentiableIRLS2D, irls_weights_from_predictions, ray_sign  # noqa: E402

torch.set_num_threads(4)
FAILS = []


def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}")
    if not ok:
        FAILS.append(name)


def rays_through(src, n, rng, dir_sigma_deg=0.0, page=(210.0, 297.0)):
    p = np.stack([rng.uniform(0, page[0], n), rng.uniform(0, page[1], n)], 1)
    th = np.arctan2(p[:, 1] - src[1], p[:, 0] - src[0]) + np.radians(rng.normal(0, dir_sigma_deg, n))
    return p, np.stack([np.cos(th), np.sin(th)], 1)


def test_exact():
    rng = np.random.default_rng(0)
    srcs = [(100.0, 150.0), (-120.0, 140.0), (60.0, 420.0), (300.0, -90.0), (-250.0, 500.0)]
    layer = DifferentiableIRLS2D(T=3, delta=5.0).double()
    worst = 0.0
    for src in srcs:
        for n in (3, 10, 60):
            p, u = rays_through(src, n, rng)
            w0 = rng.uniform(0.2, 1.0, n)
            u[rng.random(n) < 0.5] *= -1  # flipped directions must not matter for the intersection
            X = layer(torch.tensor(p)[None], torch.tensor(u)[None], torch.tensor(w0)[None],
                      torch.ones(1, n, dtype=torch.bool))
            worst = max(worst, float(np.linalg.norm(X[0].numpy() - np.array(src))))
    check("(a) exact recovery (5 sources incl. off-page, N=3/10/60, random flips)", worst < 1e-6,
          f"max err {worst:.2e} mm")
    # float32 too (practical use)
    p, u = rays_through((-150.0, 200.0), 30, rng)
    X = DifferentiableIRLS2D()(torch.tensor(p, dtype=torch.float32)[None],
                               torch.tensor(u, dtype=torch.float32)[None], torch.ones(1, 30))
    e32 = float(np.linalg.norm(X[0].double().numpy() - np.array([-150.0, 200.0])))
    print(f"      float32 off-page exact recovery error: {e32:.2e} mm")
    # degenerate: all parallel, single line, all weights zero, all masked -> finite
    p = torch.tensor([[[0.0, 0.0], [10.0, 5.0], [20.0, 0.0]]], dtype=torch.float64)
    u = torch.tensor([[[1.0, 0.0]] * 3], dtype=torch.float64)
    outs = [layer(p, u, torch.ones(1, 3, dtype=torch.float64)),
            layer(p[:, :1], u[:, :1], torch.ones(1, 1, dtype=torch.float64)),
            layer(p, u, torch.zeros(1, 3, dtype=torch.float64)),
            layer(p, u, torch.ones(1, 3, dtype=torch.float64), torch.zeros(1, 3, dtype=torch.bool))]
    check("(a') degenerate sets (parallel / 1 ray / w0=0 / all masked) finite",
          all(torch.isfinite(o).all() for o in outs), " ".join(str(o.numpy().round(3).tolist()) for o in outs))


def test_outliers(trials=300):
    rng = np.random.default_rng(1)
    B, N = trials, 30
    P, U, S = [], [], []
    for _ in range(B):
        src = np.array([rng.uniform(-200, 400), rng.uniform(-150, 450)])
        p, u = rays_through(src, N, rng, dir_sigma_deg=1.0)
        out = rng.random(N) < 0.2
        th = rng.uniform(0, 2 * np.pi, out.sum())
        u[out] = np.stack([np.cos(th), np.sin(th)], 1)
        P.append(p); U.append(u); S.append(src)
    P, U, S = (torch.tensor(np.array(a)) for a in (P, U, S))
    w0, m = torch.ones(B, N, dtype=torch.float64), torch.ones(B, N, dtype=torch.bool)
    res = {}
    for name, layer in [("WLS (T=0)", DifferentiableIRLS2D(T=0)),
                        ("Cauchy T=3 d=5", DifferentiableIRLS2D(T=3, delta=5.0)),
                        ("Cauchy T=10 d=5", DifferentiableIRLS2D(T=10, delta=5.0)),
                        ("Cauchy T=3 d=10", DifferentiableIRLS2D(T=3, delta=10.0))]:
        e = (layer.double()(P, U, w0, m) - S).norm(dim=-1).numpy()
        res[name] = e
        print(f"      {name:16s} E_XY mean {e.mean():7.2f}  median {np.median(e):6.2f}  mm  ({trials} scenes, 20% outliers)")
    ok = (np.median(res["Cauchy T=3 d=5"]) < np.median(res["WLS (T=0)"])) and \
         (res["Cauchy T=3 d=5"].mean() < res["WLS (T=0)"].mean())
    check("(b) Cauchy IRLS beats plain WLS under 20% outliers", ok)


def test_gradcheck():
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    p, u = rays_through((-60.0, 180.0), 6, rng, dir_sigma_deg=2.0)
    p = torch.tensor(p)[None].requires_grad_(True)
    u = torch.tensor(u)[None].requires_grad_(True)
    w0 = torch.rand(1, 6, dtype=torch.float64).add(0.3).requires_grad_(True)
    m = torch.tensor([[True] * 5 + [False]])
    layer = DifferentiableIRLS2D(T=3, delta=5.0, learnable_delta=True).double()
    ok1 = torch.autograd.gradcheck(lambda p_, u_, w_: layer(p_, u_, w_, m), (p, u, w0), eps=1e-6, atol=1e-5)
    ok2 = torch.autograd.gradcheck(
        lambda ld: torch.func.functional_call(layer, {"log_delta": ld}, (p.detach(), u.detach(), w0.detach(), m)),
        (torch.tensor(np.log(5.0), dtype=torch.float64, requires_grad=True),), eps=1e-6, atol=1e-5)
    lang = DifferentiableIRLS2D(T=3, delta=5.0, residual="angular").double()
    ok3 = torch.autograd.gradcheck(lambda p_, u_, w_: lang(p_, u_, w_, m), (p, u, w0), eps=1e-6, atol=1e-5)
    check("(c) gradcheck float64 w.r.t. p, u, w0 (masked) and log_delta; angular mode w.r.t. p, u, w0",
          bool(ok1 and ok2 and ok3))


def test_grads_padding():
    rng = np.random.default_rng(3)
    B, N = 4, 40
    P, U, M, S = [], [], [], []
    for b in range(B):
        n = [5, 12, 25, 40][b]
        src = np.array([rng.uniform(-200, 400), rng.uniform(-150, 450)])
        p, u = rays_through(src, n, rng, dir_sigma_deg=3.0)
        pp, uu = np.zeros((N, 2)), np.zeros((N, 2))
        pp[:n], uu[:n] = p, u
        pp[n:] = 1e6  # garbage in padding must not leak
        uu[n:] = np.nan if b == 1 else 0.0
        mm = np.zeros(N, bool); mm[:n] = True
        P.append(pp); U.append(uu); M.append(mm); S.append(src)
    P = torch.tensor(np.array(P), dtype=torch.float32)
    U = torch.tensor(np.nan_to_num(np.array(U)), dtype=torch.float32).requires_grad_(True)
    M = torch.tensor(np.array(M))
    S = torch.tensor(np.array(S), dtype=torch.float32)
    logvar = torch.zeros(B, N, requires_grad=True)
    alpha = torch.full((B, N), 40.0)
    w0 = irls_weights_from_predictions(logvar, alpha)
    layer = DifferentiableIRLS2D(T=3, delta=5.0, learnable_delta=True)
    out = layer(P, U, w0, M, return_all=True)
    loss = (out["X"] - S).norm(dim=-1).sum()
    loss.backward()
    gu, gl, gd = U.grad, logvar.grad, layer.log_delta.grad
    valid = M.unsqueeze(-1).expand_as(gu)
    ok = (torch.isfinite(gu).all() and torch.isfinite(gl).all() and torch.isfinite(gd)
          and gu[valid].abs().sum() > 0 and gl[M].abs().sum() > 0 and gu[~valid].abs().sum() == 0
          and gl[~M].abs().sum() == 0 and torch.isfinite(out["X"]).all())
    check("(d) finite non-zero grads into u, w0 (via log_var) and log_delta; zero on padding", bool(ok),
          f"|g_u|={gu[valid].abs().mean():.3e} |g_logvar|={gl[M].abs().mean():.3e} g_logdelta={float(gd):.3e}")
    rs = ray_sign(P, U.detach(), out["X"].detach())
    print(f"      ray-sign>0 fraction on valid drops (should be ~1): {(rs[M] > 0).float().mean():.3f}")


def test_real():
    import pandas as pd
    from run_oracle_baselines import load_data, val_input, geometry
    scenes, folds = load_data()
    fold_of = {s: f for f, (_, v) in folds.items() for s in v}
    sids = sorted(scenes)
    N = max(len(scenes[s][0]["x"]) for s in sids)

    def batch(cond, delta=5.0, T=3, weights="cos", residual="distance"):
        B = len(sids)
        P, U, W, M = (np.zeros((B, N, 2)), np.zeros((B, N, 2)), np.zeros((B, N)), np.zeros((B, N), bool))
        G = np.zeros((B, 2))
        for i, s in enumerate(sids):
            d, gt = scenes[s]
            d = val_input(d, cond, fold_of[s], s)
            n = len(d["x"])
            P[i, :n, 0], P[i, :n, 1] = d["x"], d["y"]
            th = np.radians(d["th"])
            U[i, :n, 0], U[i, :n, 1] = np.cos(th), np.sin(th)
            W[i, :n] = np.maximum(np.cos(np.radians(d["a"])), 1e-3) if weights == "cos" else 1.0
            M[i, :n] = True
            G[i] = gt[:2]
        layer = DifferentiableIRLS2D(T=T, delta=delta, residual=residual).double()
        X = layer(*(torch.tensor(a) for a in (P, U, W)), torch.tensor(M)).numpy()
        return np.linalg.norm(X - G, axis=1)

    e = batch("clean")
    check("(e) clean GT directions -> E_XY ~ 0 on all 96 scenes", e.max() < 1e-3,
          f"max {e.max():.2e} mean {e.mean():.2e} mm")
    print("      noisy (0B val noise: 3 deg dir, 5% W/L, alpha = asin(W/L)), pooled E_XY over 96 scenes:")
    for T, delta, wt, res in [(0, 5.0, "cos", "distance"), (3, 5.0, "cos", "distance"),
                              (3, 20.0, "cos", "distance"), (3, 10.0, "uniform", "distance"),
                              (3, 5.0, "cos", "angular"), (3, 5.0, "uniform", "angular")]:
        e = batch("noisy", delta, T, wt, res)
        unit = "deg" if res == "angular" else "mm "
        print(f"        IRLS {res:8s} T={T:2d} delta={delta:4.1f}{unit} w0={wt:7s}: mean {e.mean():6.2f}  "
              f"median {np.median(e):5.2f} mm")
    er = np.array([np.linalg.norm(geometry(val_input(scenes[s][0], "noisy", fold_of[s], s))["xy"] - scenes[s][1][:2])
                   for s in sids])
    print(f"        0A RANSAC (recomputed)                           : mean {er.mean():6.2f}  median {np.median(er):5.2f} mm "
          f"(benchmark: 11.90 / 7.94)")


if __name__ == "__main__":
    for t in (test_exact, test_outliers, test_gradcheck, test_grads_padding, test_real):
        t()
    print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
