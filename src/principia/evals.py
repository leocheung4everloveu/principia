"""Statistical evaluation primitives: Wilson CI, Cohen's kappa, pass@k, and McNemar."""
from __future__ import annotations

import math
from typing import Dict, Tuple


def wald_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Normal-approximation (Wald) binomial confidence interval."""
    if n <= 0:
        raise ValueError("n must be positive.")
    p = k / n
    half = z * math.sqrt(p * (1.0 - p) / n)
    return p - half, p + half


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson (1927) score interval for binomial proportions."""
    if n <= 0:
        raise ValueError("n must be positive.")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def cohen_kappa_2x2(tp: int, fp: int, fn: int, tn: int) -> Tuple[float, float, float]:
    """Return (P_o, P_e, kappa) for a 2x2 inter-rater contingency table."""
    n = tp + fp + fn + tn
    if n <= 0:
        raise ValueError("Contingency table total count must be positive.")
    po = (tp + tn) / n
    pa_pos, pb_pos = (tp + fn) / n, (tp + fp) / n
    pa_neg, pb_neg = (fp + tn) / n, (fn + tn) / n
    pe = pa_pos * pb_pos + pa_neg * pb_neg
    if abs(1.0 - pe) < 1e-15:
        return po, pe, 1.0
    return po, pe, (po - pe) / (1.0 - pe)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator from Chen et al. (2021), arXiv:2107.03374."""
    if k <= 0 or n <= 0 or k > n or c < 0 or c > n:
        raise ValueError(f"Invalid parameters: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(k):
        prod *= (n - c - i) / (n - i)
    return 1.0 - prod


def mcnemar_z_test(n_a_only: int, n_b_only: int) -> Dict[str, float]:
    """
    Two-sided McNemar normal approximation z-test for paired binary outcomes.

    Args:
        n_a_only: Count of items where Model A passed and Model B failed (n10).
        n_b_only: Count of items where Model A failed and Model B passed (n01).
    """
    disc = n_a_only + n_b_only
    if disc == 0:
        return {"z_stat": 0.0, "p_value": 1.0, "discordant_pairs": 0.0}
    z_stat = (n_b_only - n_a_only) / math.sqrt(disc)
    p_value = math.erfc(abs(z_stat) / math.sqrt(2.0))
    return {"z_stat": z_stat, "p_value": p_value, "discordant_pairs": float(disc)}
