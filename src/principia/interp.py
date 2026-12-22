"""
Zero-dependency mechanistic interpretability & Toy Models of Superposition primitives:
  - Exact 2-feature-in-1D phase diagram losses & critical boundaries (Elhage et al., 2022)
  - Per-feature dimensionality D_i = ||W_i||^2 / sum_j (W_i . W_j)^2 & Gram interference
  - 2D polygon / 3D Thomson polytope regularity metrics
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence


def tms_2in1_critical_sparsity(importance: float) -> float:
    """Exact critical sparsity S*(I) = (2 + I) / (2 + 5 * I) for 2 features in 1D ReLU bottleneck."""
    if importance <= 0.0:
        raise ValueError(f"importance must be positive, got {importance}")
    return (2.0 + importance) / (2.0 + 5.0 * importance)


def tms_2in1_critical_importance(sparsity: float) -> float:
    """Exact critical importance I*(S) = 2*(1 - S) / (5*S - 1) for S in (0.2, 1.0)."""
    if not (0.2 < sparsity < 1.0):
        raise ValueError(f"Antipodal superposition requires sparsity in (0.2, 1.0), got {sparsity}")
    return 2.0 * (1.0 - sparsity) / (5.0 * sparsity - 1.0)


def tms_2in1_exact_losses(sparsity: float, importance: float) -> Dict[str, object]:
    """Exact expected weighted MSE for 2 features (I_1=1, I_2=I) in m=1 dimension:
      - Dedicated ReLU (W=[1, 0], optimal b_2=(1-S)/2): L_ded = I * (1-S)*(1+3S)/12
      - Antipodal ReLU (W=[1, -1], b=[0, 0]):           L_anti = (1+I) * (1-S)^2 / 6
      - Antipodal Linear (no ReLU, W=[1, -1], b=0):     L_lin_anti = (1+I) * (1-S)/3
        (strictly worse than dedicated for all S in [0, 1) and I in (0, 1]!)
    """
    if not (0.0 <= sparsity < 1.0) or importance <= 0.0:
        raise ValueError("sparsity must be in [0, 1) and importance > 0.")
    p = 1.0 - sparsity
    loss_ded = importance * p * (1.0 + 3.0 * sparsity) / 12.0
    loss_anti_relu = (1.0 + importance) * (p * p) / 6.0
    # Without ReLU, W=[1, -1] gives x_hat_1 = x_1 - x_2, x_hat_2 = x_2 - x_1:
    # (x_1 - x_hat_1)^2 = x_2^2 and (x_2 - x_hat_2)^2 = x_1^2 => E[loss] = (1 + I) * E[x^2] = (1 + I) * p / 3.
    loss_anti_linear = (1.0 + importance) * p / 3.0
    optimal_phase = "antipodal" if loss_anti_relu < loss_ded else "dedicated"
    return {
        "sparsity": sparsity,
        "importance": importance,
        "loss_dedicated_relu": loss_ded,
        "loss_antipodal_relu": loss_anti_relu,
        "loss_antipodal_linear": loss_anti_linear,
        "optimal_phase": optimal_phase,
        "relu_advantage": loss_ded - loss_anti_relu,
    }


def feature_dimensionalities(w_cols: Sequence[Sequence[float]], eps: float = 1e-12) -> Dict[str, object]:
    """Compute Elhage et al. (2022) feature norms, dimensionalities D_i, and total interference.

    Args:
        w_cols: List of `n` feature embedding vectors in R^m (`len(w_cols) == n`, each of len `m`).
    Returns:
        Dictionary with `norms`, `dimensionalities`, `total_dimensionality`, `frobenius_sq`,
        and `mean_abs_offdiag_cos` over active features (norm > 0.1).
    """
    n = len(w_cols)
    if n == 0:
        raise ValueError("w_cols must be non-empty.")
    m = len(w_cols[0])
    norms_sq: List[float] = []
    for col in w_cols:
        if len(col) != m:
            raise ValueError("All feature vectors must have identical dimension m.")
        norms_sq.append(sum(v * v for v in col))

    dims: List[float] = []
    offdiag_abs_cos: List[float] = []
    for i in range(n):
        ni2 = norms_sq[i]
        if ni2 < eps:
            dims.append(0.0)
            continue
        denom = 0.0
        for j in range(n):
            dot = sum(a * b for a, b in zip(w_cols[i], w_cols[j]))
            denom += dot * dot
            if j > i and norms_sq[j] > 0.01 and ni2 > 0.01:
                offdiag_abs_cos.append(abs(dot) / math.sqrt(ni2 * norms_sq[j]))
        dims.append(ni2 / max(denom, eps))

    return {
        "n_features": n,
        "hidden_dim": m,
        "norms": [math.sqrt(v) for v in norms_sq],
        "dimensionalities": dims,
        "total_dimensionality": sum(dims),
        "frobenius_sq": sum(norms_sq),
        "mean_abs_offdiag_cos": sum(offdiag_abs_cos) / max(len(offdiag_abs_cos), 1),
    }


def polytope_regularity_metrics(w_cols: Sequence[Sequence[float]], norm_thresh: float = 0.25) -> Dict[str, float]:
    """Evaluate geometric regularity of active feature columns (2D polygon angle spacing & pairwise cosines)."""
    active = [list(c) for c in w_cols if math.sqrt(sum(v * v for v in c)) >= norm_thresh]
    k = len(active)
    if k < 2:
        return {"n_active": float(k), "norm_cv": 0.0, "angle_max_err_deg": 0.0, "mean_pairwise_cos": 0.0}

    norms = [math.sqrt(sum(v * v for v in c)) for c in active]
    mean_n = sum(norms) / k
    std_n = math.sqrt(sum((v - mean_n) ** 2 for v in norms) / k)
    norm_cv = std_n / max(mean_n, 1e-12)

    # Pairwise cosines
    cos_vals: List[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            dot = sum(a * b for a, b in zip(active[i], active[j]))
            cos_vals.append(dot / max(norms[i] * norms[j], 1e-12))

    # For 2D vectors, measure exact angular spacing uniformity vs ideal 360 / k degrees
    angle_max_err = 0.0
    if len(active[0]) == 2:
        angles = sorted(math.degrees(math.atan2(c[1], c[0])) % 360.0 for c in active)
        gaps = [(angles[(i + 1) % k] - angles[i]) % 360.0 for i in range(k)]
        ideal = 360.0 / k
        angle_max_err = max(abs(g - ideal) for g in gaps)

    return {
        "n_active": float(k),
        "norm_cv": norm_cv,
        "angle_max_err_deg": angle_max_err,
        "mean_pairwise_cos": sum(cos_vals) / len(cos_vals),
        "min_pairwise_cos": min(cos_vals),
        "max_pairwise_cos": max(cos_vals),
    }
