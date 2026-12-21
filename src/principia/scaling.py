"""
Pure-Python neural scaling laws and IsoFLOP optimization primitives following
Kaplan et al. (2020) and Hoffmann et al. (NeurIPS 2022, Chinchilla, arXiv:2203.15556).
Zero external dependencies.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple


def chinchilla_loss(
    n_params: float,
    n_tokens: float,
    e_irred: float = 1.69,
    a_coeff: float = 406.4,
    b_coeff: float = 410.7,
    alpha: float = 0.34,
    beta: float = 0.28,
) -> float:
    """
    Parametric Chinchilla loss model (Hoffmann et al., 2022, Eq. 2 / Approach 3):
        L(N, D) = E + A / N^alpha + B / D^beta
    """
    if n_params <= 0.0 or n_tokens <= 0.0:
        raise ValueError("n_params and n_tokens must be strictly positive.")
    return e_irred + a_coeff * (n_params ** (-alpha)) + b_coeff * (n_tokens ** (-beta))


def chinchilla_optimal_allocation(
    compute_flops: float,
    e_irred: float = 1.69,
    a_coeff: float = 406.4,
    b_coeff: float = 410.7,
    alpha: float = 0.34,
    beta: float = 0.28,
    flops_per_param_token: float = 6.0,
) -> Dict[str, float]:
    """
    Exact Lagrange-multiplier compute-optimal allocation minimizing L(N, D)
    subject to C = flops_per_param_token * N * D (Hoffmann et al., 2022, Eqs. 3-4):
        a = beta / (alpha + beta),  b = alpha / (alpha + beta)
        G = (alpha * A / (beta * B))^(1 / (alpha + beta))
        N_opt = G * (C / 6)^a,      D_opt = G^(-1) * (C / 6)^b
    """
    if compute_flops <= 0.0:
        raise ValueError("compute_flops must be strictly positive.")
    a_exp = beta / (alpha + beta)
    b_exp = alpha / (alpha + beta)
    g_const = ((alpha * a_coeff) / (beta * b_coeff)) ** (1.0 / (alpha + beta))
    c_eff = compute_flops / flops_per_param_token
    n_opt = g_const * (c_eff ** a_exp)
    d_opt = (1.0 / g_const) * (c_eff ** b_exp)
    l_opt = chinchilla_loss(n_opt, d_opt, e_irred, a_coeff, b_coeff, alpha, beta)
    return {
        "n_opt": n_opt,
        "d_opt": d_opt,
        "tokens_per_param": d_opt / n_opt,
        "loss_opt": l_opt,
        "exponent_a": a_exp,
        "exponent_b": b_exp,
        "g_const": g_const,
    }


def _solve_3x3(A: Sequence[Sequence[float]], b: Sequence[float]) -> Tuple[float, float, float]:
    """Exact Gaussian elimination with partial pivoting for a 3x3 linear system."""
    M = [[float(A[i][j]) for j in range(3)] + [float(b[i])] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-18:
            raise ValueError("Singular 3x3 normal matrix in quadratic fit.")
        for j in range(col, 4):
            M[col][j] /= diag
        for r in range(3):
            if r != col:
                fac = M[r][col]
                for j in range(col, 4):
                    M[r][j] -= fac * M[col][j]
    return M[0][3], M[1][3], M[2][3]


def fit_isoflop_parabola(log10_n: Sequence[float], losses: Sequence[float]) -> Dict[str, float]:
    """
    Fit a quadratic parabola L(x) = c2 * x^2 + c1 * x + c0 in x = log10(N)
    via exact least squares, returning the vertex x_opt = -c1 / (2 * c2).
    """
    if len(log10_n) < 3 or len(log10_n) != len(losses):
        raise ValueError("Need at least 3 paired (log10_n, loss) observations.")
    s0 = float(len(log10_n))
    s1 = sum(x for x in log10_n)
    s2 = sum(x * x for x in log10_n)
    s3 = sum(x ** 3 for x in log10_n)
    s4 = sum(x ** 4 for x in log10_n)
    y0 = sum(y for y in losses)
    y1 = sum(x * y for x, y in zip(log10_n, losses))
    y2 = sum((x * x) * y for x, y in zip(log10_n, losses))

    # Solve for [c2, c1, c0]
    c2, c1, c0 = _solve_3x3(
        [[s4, s3, s2], [s3, s2, s1], [s2, s1, s0]],
        [y2, y1, y0],
    )
    if c2 <= 0.0:
        # Fallback to empirical argmin if data is non-convex
        best_i = min(range(len(losses)), key=lambda i: losses[i])
        x_opt = log10_n[best_i]
        l_opt = losses[best_i]
    else:
        x_opt = -c1 / (2.0 * c2)
        # Clamp mildly to observed range to avoid wild extrapolation
        x_lo, x_hi = min(log10_n), max(log10_n)
        x_opt = max(x_lo, min(x_hi, x_opt))
        l_opt = c2 * x_opt * x_opt + c1 * x_opt + c0
    return {
        "c2": c2,
        "c1": c1,
        "c0": c0,
        "log10_n_opt": x_opt,
        "n_opt": 10.0 ** x_opt,
        "loss_opt": l_opt,
    }


def fit_power_law_log10(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    """Fit log10(y) = slope * log10(x) + intercept via ordinary least squares."""
    if len(xs) < 2 or len(xs) != len(ys):
        raise ValueError("Need at least 2 paired positive observations.")
    lx = [math.log10(x) for x in xs]
    ly = [math.log10(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    slope = num / max(den, 1e-18)
    intercept = my - slope * mx
    return {"slope": slope, "intercept": intercept, "prefactor": 10.0 ** intercept}


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.05,
) -> float:
    """
    Warmup-Stable-Decay (WSD) learning-rate multiplier (Hu et al. / MiniCPM, 2024, Sec. 2.1):
      - Warmup  [0, warmup_steps):                   linear 0 -> 1.0
      - Stable  [warmup_steps, total - decay_steps): constant 1.0 (horizon-free plateau)
      - Decay   [total - decay_steps, total_steps]:  1-sqrt / cosine annealing 1.0 -> min_lr_ratio
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")
    if warmup_steps > 0 and step < warmup_steps:
        return max(min_lr_ratio, float(step + 1) / float(warmup_steps))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if decay_steps <= 0 or step < decay_start:
        return 1.0
    progress = min(1.0, max(0.0, float(step - decay_start) / float(max(decay_steps, 1))))
    # 1 - sqrt(progress) annealing (MiniCPM / DeepSeek-V3 style steep terminal drop)
    return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - math.sqrt(progress))
