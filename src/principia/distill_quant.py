"""
Zero-dependency distillation, exposure-bias, and uniform quantization primitives:
  - Exposure bias compounding bounds O(eps * H) vs O(eps * H^2) (Ross et al., 2011)
  - 1D Gaussian bimodal Forward KL (mode-covering) vs Reverse KL (mode-seeking) quadrature
  - Exact symmetric b-bit per-tensor & groupwise quantization + SQNR / MSE audit
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence


def exposure_bias_bounds(step_error: float, horizon: int) -> Dict[str, float]:
    """Compare offline BC/SFT O(eps * H^2) compounding vs on-policy O(eps * H) error."""
    if not (0.0 <= step_error <= 1.0) or horizon <= 0:
        raise ValueError("step_error must be in [0, 1] and horizon > 0.")
    exact_any_error = 1.0 - (1.0 - step_error) ** horizon
    on_policy_expected_errors = step_error * horizon
    # Under an absorbing-failure Markov chain with per-step off-policy slip `eps`,
    # expected total off-track steps = sum_{t=1}^H (1 - (1 - eps)^t) ~ 0.5 * eps * H^2 for small eps.
    absorbing_expected_errors = sum(1.0 - (1.0 - step_error) ** t for t in range(1, horizon + 1))
    quadratic_upper = min(float(horizon), step_error * horizon * horizon)
    return {
        "horizon": float(horizon),
        "exact_any_error_prob": exact_any_error,
        "on_policy_expected_errors": on_policy_expected_errors,
        "offline_absorbing_expected_errors": absorbing_expected_errors,
        "quadratic_upper_bound": quadratic_upper,
    }


def _gaussian_pdf(x: float, mu: float, sigma: float) -> float:
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def bimodal_gaussian_kl_audit(
    mu_s: float,
    sigma_s: float,
    mode_sep: float = 3.0,
    mode_sigma: float = 0.6,
    n_grid: int = 801,
) -> Dict[str, float]:
    """Compute exact numerical quadrature Forward KL(P||Q), Reverse KL(Q||P), and valley mass
    for a symmetric bimodal teacher P = 0.5 N(-mode_sep, s^2) + 0.5 N(+mode_sep, s^2)
    approximated by a unimodal Gaussian student Q = N(mu_s, sigma_s^2).
    """
    if sigma_s <= 0.0 or mode_sigma <= 0.0:
        raise ValueError("sigma_s and mode_sigma must be positive.")
    lo, hi = -10.0, 10.0
    dx = (hi - lo) / (n_grid - 1)
    fkl = 0.0
    rkl = 0.0
    valley_mass_q = 0.0  # probability Q puts in the forbidden valley |x| < mode_sep / 2
    valley_half = 0.5 * mode_sep

    for i in range(n_grid):
        x = lo + i * dx
        w = 0.5 if (i == 0 or i == n_grid - 1) else 1.0
        p = 0.5 * _gaussian_pdf(x, -mode_sep, mode_sigma) + 0.5 * _gaussian_pdf(x, mode_sep, mode_sigma)
        q = _gaussian_pdf(x, mu_s, sigma_s)
        p_c = max(p, 1e-300)
        q_c = max(q, 1e-300)
        fkl += w * p * math.log(p_c / q_c) * dx
        rkl += w * q * math.log(q_c / p_c) * dx
        if abs(x) <= valley_half:
            valley_mass_q += w * q * dx

    return {
        "forward_kl": max(0.0, fkl),
        "reverse_kl": max(0.0, rkl),
        "student_valley_mass": valley_mass_q,
    }


def symmetric_int_quantize_list(
    weights: Sequence[float],
    bits: int = 4,
    group_size: Optional[int] = None,
) -> Dict[str, object]:
    """Exact symmetric b-bit uniform quantization ([-q_max, +q_max], q_max = 2^(b-1) - 1)
    with optional groupwise scaling, returning MSE, SQNR (dB), and level utilization.
    """
    if bits < 2 or bits > 16:
        raise ValueError(f"bits must be in [2, 16], got {bits}")
    n = len(weights)
    if n == 0:
        raise ValueError("weights must be non-empty.")
    q_max = (1 << (bits - 1)) - 1
    g = n if (group_size is None or group_size <= 0) else group_size

    q_weights: List[float] = []
    int_codes: List[int] = []
    scales: List[float] = []

    for start in range(0, n, g):
        chunk = weights[start : start + g]
        max_abs = max(abs(x) for x in chunk)
        scale = max_abs / q_max if max_abs > 1e-12 else 1.0
        scales.append(scale)
        for x in chunk:
            q_int = int(round(x / scale))
            q_int = max(-q_max, min(q_max, q_int))
            int_codes.append(q_int)
            q_weights.append(q_int * scale)

    sig_power = sum(x * x for x in weights) / n
    err_power = sum((x - q) ** 2 for x, q in zip(weights, q_weights)) / n
    sqnr_db = 10.0 * math.log10(max(sig_power, 1e-30) / max(err_power, 1e-30))
    # Fraction of weights collapsed into {-1, 0, +1} (underflow / outlier swamping diagnostic)
    crushed_frac = sum(1 for c in int_codes if abs(c) <= 1) / n
    unique_levels = len(set(int_codes))

    return {
        "bits": bits,
        "q_max": q_max,
        "group_size": g,
        "quantized": q_weights,
        "int_codes": int_codes,
        "scales": scales,
        "mse": err_power,
        "sqnr_db": sqnr_db,
        "crushed_to_pm1_frac": crushed_frac,
        "unique_levels_used": unique_levels,
        "total_levels": 2 * q_max + 1,
    }
