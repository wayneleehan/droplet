"""Differentiable unrolled Cauchy-IRLS intersection of 2D lines (droplet back-projection rays).

Each drop k contributes a line through its centre p_k (mm) with unit direction u_k; the
normal is n_k = (-u_y, u_x).  The layer solves

    X_0     = argmin_X  sum_k w0_k (n_k^T (X - p_k))^2            (+ eps prox term)
    X_{t+1} = argmin_X  sum_k w_k^(t) (n_k^T (X - p_k))^2,
              w_k^(t) = w0_k / (1 + (d_k^(t) / delta)^2),  d_k^(t) = |n_k^T (X_t - p_k)|

for T unrolled iterations, each via a closed-form 2x2 inverse, so the whole map
(p, u, w0) -> X_T is differentiable (no implicit-function tricks).

Conditioning / degeneracy handling
* Internally p is centred on the masked mean of the drop centres and divided by
  ``scale`` (default 100 mm); weights are normalised to sum to 1 per scene, so A is O(1).
* A = sum w n n^T + eps*I and b = sum w (n^T p) n + eps*X_prev (proximal Tikhonov term).
  Every weighted-LS stage (initial + each of the T reweights) is solved with ``prox_steps``
  proximal-point iterations X <- (A+eps I)^-1 (b + eps X), starting from the centroid for
  the initial stage and from the previous iterate afterwards.  For a well-posed bundle the
  eps-bias contracts by eps/(lambda_min+eps) per step, so these converge to the
  unregularised WLS solution (exact data recovered to <1e-6 mm even for 3 nearly parallel
  rays); for a degenerate (parallel / single line / all-zero weights) bundle the unresolved
  component stays at the centroid -> finite outputs, no NaNs.
  ``prox=False`` gives the plain ridge (always pulled toward the centroid, prox_steps=1).
* Lines are 180-degree invariant (u and -u give the same n n^T), so flipped directions do
  not affect X; ``ray_sign`` exposes the sign information that the line fit discards.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DifferentiableIRLS2D", "irls_weights_from_predictions", "ray_sign", "normals"]


def normals(u, normalize=True, eps=1e-12):
    """n = (-u_y, u_x), optionally renormalised (u may be an unnormalised (cos, sin) head)."""
    n = torch.stack([-u[..., 1], u[..., 0]], -1)
    if normalize:
        n = n / torch.sqrt((n * n).sum(-1, keepdim=True) + eps)
    return n


def ray_sign(p, u, X):
    """(p - X) . u  per drop, [B,N].  > 0: drop lies downstream of X along its direction
    (consistent with X being the source); < 0: the ray points back toward X."""
    return ((p - X.unsqueeze(-2)) * u).sum(-1)


def irls_weights_from_predictions(log_var, alpha_deg, s_min=-6.0, s_max=6.0,
                                  alpha_max_deg=89.5, w_min=1e-3, w_max=1e3):
    """w0 = exp(-clamp(s)) * cos(clamp(alpha)), clamped to [w_min, w_max].

    s = predicted log-variance of the direction (heteroscedastic head); alpha = predicted
    impact angle (deg; near-vertical impacts -> nearly round stains -> unreliable direction).
    """
    s = torch.clamp(log_var, s_min, s_max)
    a = torch.deg2rad(torch.clamp(alpha_deg, 0.0, alpha_max_deg))
    return torch.clamp(torch.exp(-s) * torch.cos(a), w_min, w_max)


def _solve2x2(a11, a12, a22, b1, b2):
    det = a11 * a22 - a12 * a12
    x1 = (a22 * b1 - a12 * b2) / det
    x2 = (a11 * b2 - a12 * b1) / det
    return torch.stack([x1, x2], -1)


class DifferentiableIRLS2D(nn.Module):
    """Unrolled Cauchy-IRLS line intersection.

    Args:
        T: number of reweighting iterations after the initial w0-weighted solve.
        delta: Cauchy scale in mm (in degrees for residual="angular").
        learnable_delta: if True, delta = exp(log_delta) is an nn.Parameter.
        eps: Tikhonov / proximal regulariser (in the normalised frame: weights sum to 1,
            coordinates in units of ``scale``).
        scale: internal length unit in mm.
        prox: proximal (eps*X_prev) vs plain ridge (eps*centroid) regularisation.
        prox_steps: proximal-point iterations per weighted-LS stage (cheap 2x2 solves).
        residual: "distance" (spec default): d_k = |n^T(X-p)| in mm, Cauchy scale delta in mm.
            "angular": d_k / rho_k with rho_k = sqrt(|X-p_k|^2 + r0^2) (~ sin of the angular
            residual; delta then in DEGREES) and an extra 1/rho_k^2 factor in the weights, i.e.
            IRLS on the angular error (the ML weighting for i.i.d. direction noise, where the
            perpendicular miss distance grows linearly with range).  The initial solve uses w0.
        normalize_u: renormalise u inside (safe for unnormalised direction heads).

    forward(p [B,N,2], u [B,N,2], w0 [B,N] >= 0, mask [B,N] bool (True = valid drop),
            return_all=False)
        -> X [B,2] in mm, or a dict with
           X [B,2], X_iters [B,T+1,2] (initial solve + each iteration),
           weights [B,N] (weights of the last solve incl. Cauchy factor, unnormalised, 0 on padding),
           residuals [B,N] (|n^T(X_T - p)| in mm, 0 on padding),
           signed_residuals [B,N], ray_sign [B,N] ((p - X_T) . u_hat, mm).
    """

    def __init__(self, T=3, delta=5.0, learnable_delta=False, eps=1e-4, scale=100.0,
                 prox=True, prox_steps=3, normalize_u=True, residual="distance", r0=20.0):
        super().__init__()
        assert residual in ("distance", "angular"), residual
        self.residual = residual
        self.r0 = float(r0)
        self.prox_steps = max(1, int(prox_steps)) if prox else 1
        self.T = int(T)
        self.eps = float(eps)
        self.scale = float(scale)
        self.prox = bool(prox)
        self.normalize_u = bool(normalize_u)
        ld = torch.tensor(math.log(float(delta)))
        if learnable_delta:
            self.log_delta = nn.Parameter(ld)
        else:
            self.register_buffer("log_delta", ld)

    @property
    def delta(self):
        return self.log_delta.exp()

    def extra_repr(self):
        return (f"T={self.T}, delta={float(self.delta):.3g} mm, learnable_delta="
                f"{isinstance(self.log_delta, nn.Parameter)}, eps={self.eps:g}, scale={self.scale:g}, "
                f"prox={self.prox}, prox_steps={self.prox_steps}, residual={self.residual}"
                + (f", r0={self.r0:g} mm" if self.residual == "angular" else ""))

    def _solve(self, q, n, w, prior):
        for _ in range(self.prox_steps):
            prior = self._solve1(q, n, w, prior if self.prox else torch.zeros_like(prior))
        return prior

    def _solve1(self, q, n, w, prior):
        # q: [B,N,2] centred/scaled centres; n: [B,N,2]; w: [B,N] (masked); prior: [B,2]
        wn = w / (w.sum(-1, keepdim=True) + 1e-30)
        nx, ny = n[..., 0], n[..., 1]
        c = (n * q).sum(-1)                                       # n^T p
        a11 = (wn * nx * nx).sum(-1) + self.eps
        a12 = (wn * nx * ny).sum(-1)
        a22 = (wn * ny * ny).sum(-1) + self.eps
        b1 = (wn * c * nx).sum(-1) + self.eps * prior[..., 0]
        b2 = (wn * c * ny).sum(-1) + self.eps * prior[..., 1]
        return _solve2x2(a11, a12, a22, b1, b2)

    def forward(self, p, u, w0, mask=None, return_all=False):
        if mask is None:
            mask = torch.ones(p.shape[:-1], dtype=torch.bool, device=p.device)
        m = mask.to(p.dtype)
        cnt = m.sum(-1, keepdim=True).clamp_min(1.0)
        centre = (p * m.unsqueeze(-1)).sum(-2) / cnt                # [B,2] masked mean (mm)
        q = (p - centre.unsqueeze(-2)) / self.scale
        q = q * m.unsqueeze(-1)                                    # zero padding (avoid inf*0)
        n = normals(u, self.normalize_u)
        n = n * m.unsqueeze(-1)
        w0m = torch.clamp(w0, min=0.0) * m
        if self.residual == "distance":
            delta_s = self.delta / self.scale
        else:
            delta_s = torch.deg2rad(self.delta)
        r0s = self.r0 / self.scale

        zero = torch.zeros_like(centre)
        X = self._solve(q, n, w0m, zero)
        iters = [X]
        w = w0m
        for _ in range(self.T):
            r = ((X.unsqueeze(-2) - q) * n).sum(-1)                # signed residual (scaled)
            if self.residual == "distance":
                w = w0m / (1.0 + (r / delta_s) ** 2)
            else:
                rho2 = ((X.unsqueeze(-2) - q) ** 2).sum(-1) + r0s ** 2
                w = w0m / rho2 / (1.0 + r * r / (rho2 * delta_s ** 2))
            X = self._solve(q, n, w, X)
            iters.append(X)
        X_mm = centre + self.scale * X
        if not return_all:
            return X_mm
        r = ((X.unsqueeze(-2) - q) * n).sum(-1) * self.scale * m
        un = u / torch.sqrt((u * u).sum(-1, keepdim=True) + 1e-12) if self.normalize_u else u
        return {
            "X": X_mm,
            "X_iters": centre.unsqueeze(-2) + self.scale * torch.stack(iters, -2),
            "weights": w,
            "residuals": r.abs(),
            "signed_residuals": r,
            "ray_sign": ray_sign(p, un, X_mm) * m,
        }
