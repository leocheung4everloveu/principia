"""
Zero-dependency preference modeling and DPO analytical primitives:
  - Bradley-Terry pairwise probabilities & Fisher Information under label flip noise
    (Bradley & Terry, 1952; Christiano et al., 2017)
  - Asymptotic naive-MLE margin shrinkage & Cramér-Rao sample-size multiplier
  - Scalar DPO, cDPO (Mitchell, 2023; Chowdhury et al., 2024), and DPOP (Pal et al., 2024)
"""
from __future__ import annotations

import math
from typing import Dict


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid 1 / (1 + exp(-x))."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def log_sigmoid(x: float) -> float:
    """Numerically stable log(sigmoid(x)) = -softplus(-x)."""
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def logit(p: float) -> float:
    """Inverse sigmoid log(p / (1 - p)) for p in (0, 1)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"logit requires p in (0, 1), got {p}")
    return math.log(p / (1.0 - p))


def bt_prob(delta: float, noise_eps: float = 0.0) -> float:
    """Observed pairwise win probability under symmetric label flip rate `noise_eps` in [0, 0.5):
    q_eps(delta) = (1 - eps) * sigmoid(delta) + eps * (1 - sigmoid(delta))
                 = eps + (1 - 2 * eps) * sigmoid(delta).
    """
    if not (0.0 <= noise_eps < 0.5):
        raise ValueError(f"noise_eps must be in [0, 0.5), got {noise_eps}")
    s = sigmoid(delta)
    return noise_eps + (1.0 - 2.0 * noise_eps) * s


def bt_fisher_info(delta: float, noise_eps: float = 0.0) -> float:
    """Exact Fisher Information I_eps(delta) per noisy Bradley-Terry comparison:
    I_eps(delta) = (dq_eps / d_delta)^2 / (q_eps * (1 - q_eps)).
    At delta = 0, simplifies exactly to (1 - 2 * eps)^2 / 4.
    """
    if not (0.0 <= noise_eps < 0.5):
        raise ValueError(f"noise_eps must be in [0, 0.5), got {noise_eps}")
    s = sigmoid(delta)
    ds = s * (1.0 - s)
    q = noise_eps + (1.0 - 2.0 * noise_eps) * s
    dq = (1.0 - 2.0 * noise_eps) * ds
    denom = max(q * (1.0 - q), 1e-300)
    return (dq * dq) / denom


def bt_sample_multiplier(delta: float, noise_eps: float) -> float:
    """Cramér-Rao sample-size inflation factor I_0(delta) / I_eps(delta) caused by flip noise."""
    i0 = bt_fisher_info(delta, noise_eps=0.0)
    ie = bt_fisher_info(delta, noise_eps=noise_eps)
    return i0 / max(ie, 1e-300)


def bt_naive_mle_shrinkage(true_delta: float, noise_eps: float) -> float:
    """Asymptotic limit of misspecified (standard) BT MLE trained on eps-flipped labels:
    sigma(delta_hat) = q_eps(true_delta) => delta_hat = logit(q_eps(true_delta)).
    """
    q = bt_prob(true_delta, noise_eps=noise_eps)
    return logit(q)


def dpo_scalar_loss(
    pi_logp_w: float,
    pi_logp_l: float,
    ref_logp_w: float,
    ref_logp_l: float,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    dpop_lambda: float = 0.0,
) -> Dict[str, float]:
    """Exact scalar DPO, Conservative DPO (cDPO), and DPO-Positive (DPOP) loss & diagnostics.

    - Standard DPO (Rafailov et al., 2023): label_smoothing = 0, dpop_lambda = 0
    - cDPO (Mitchell, 2023; Chowdhury et al., 2024): label_smoothing = eps in (0, 0.5)
    - DPOP (Pal et al., 2024): penalizes negative chosen log-prob drift max(0, ref_w - pi_w)
    """
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")
    if not (0.0 <= label_smoothing < 0.5):
        raise ValueError(f"label_smoothing must be in [0, 0.5), got {label_smoothing}")
    if dpop_lambda < 0.0:
        raise ValueError(f"dpop_lambda must be >= 0, got {dpop_lambda}")

    u_w = pi_logp_w - ref_logp_w
    u_l = pi_logp_l - ref_logp_l
    r_w = beta * u_w
    r_l = beta * u_l
    raw_margin = r_w - r_l
    displacement_penalty = dpop_lambda * max(0.0, -u_w)
    effective_margin = raw_margin - displacement_penalty

    eps = label_smoothing
    loss = -(1.0 - eps) * log_sigmoid(effective_margin) - eps * log_sigmoid(-effective_margin)
    return {
        "loss": loss,
        "chosen_logp_delta": u_w,
        "rejected_logp_delta": u_l,
        "chosen_reward": r_w,
        "rejected_reward": r_l,
        "margin": raw_margin,
        "effective_margin": effective_margin,
        "displacement_penalty": displacement_penalty,
    }
