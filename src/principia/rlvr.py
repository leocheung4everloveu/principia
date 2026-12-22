"""
Zero-dependency RLVR (Reinforcement Learning with Verifiable Rewards) primitives:
  - GRPO group-normalized advantages (Shao et al., 2024; DeepSeek-R1, 2025)
  - Dr.GRPO unbiased advantages & constant length normalization (Liu et al., 2025)
  - DAPO asymmetric Clip-Higher surrogate bounds (Yu et al., 2025)
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence


def grpo_group_advantages(rewards: Sequence[float], eps: float = 1e-8) -> List[float]:
    """Vanilla GRPO group-relative advantages: A_i = (R_i - mean(R)) / (std(R) + eps).
    Returns all zeros when group variance is zero (silent group).
    """
    n = len(rewards)
    if n == 0:
        return []
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    if std_r < 1e-12:
        return [0.0] * n
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def drgrpo_group_advantages(rewards: Sequence[float]) -> List[float]:
    """Dr.GRPO unbiased leave-group-mean advantages: A_i = R_i - mean(R) (Liu et al., 2025).
    Eliminates GRPO's 1/std(R) question-level difficulty distortion.
    """
    n = len(rewards)
    if n == 0:
        return []
    mean_r = sum(rewards) / n
    return [r - mean_r for r in rewards]


def binary_difficulty_amplification(pass_rate: float) -> float:
    """Exact GRPO 1/std(R) gradient weight relative to a maximally informative p=0.50 prompt:
    std(Bernoulli(p)) = sqrt(p*(1-p)) => factor = 0.5 / sqrt(p*(1-p)).
    """
    if not (0.0 < pass_rate < 1.0):
        raise ValueError(f"pass_rate must lie strictly in (0, 1), got {pass_rate}")
    return 0.5 / math.sqrt(pass_rate * (1.0 - pass_rate))


def grpo_vs_drgrpo_token_weights(
    rewards: Sequence[float],
    lengths: Sequence[int],
    max_len: int,
    eps: float = 1e-8,
) -> Dict[str, List[float]]:
    """Compare per-token effective advantage weights under GRPO (A_i / L_i) vs Dr.GRPO (A_i / L_max)."""
    if len(rewards) != len(lengths) or max_len <= 0:
        raise ValueError("rewards and lengths must match and max_len must be positive.")
    a_grpo = grpo_group_advantages(rewards, eps=eps)
    a_dr = drgrpo_group_advantages(rewards)
    w_grpo = [a / max(int(l), 1) for a, l in zip(a_grpo, lengths)]
    w_dr = [a / float(max_len) for a in a_dr]
    return {
        "grpo_advantages": a_grpo,
        "drgrpo_advantages": a_dr,
        "grpo_per_token_weight": w_grpo,
        "drgrpo_per_token_weight": w_dr,
    }


def clipped_surrogate_scalar(
    ratio: float,
    advantage: float,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
) -> Dict[str, float]:
    """Asymmetric PPO/GRPO/DAPO clipped surrogate objective min(r*A, clip(r, 1-e_low, 1+e_high)*A)."""
    lo = 1.0 - eps_low
    hi = 1.0 + eps_high
    clipped_r = max(lo, min(hi, ratio))
    unclipped = ratio * advantage
    clipped = clipped_r * advantage
    surrogate = min(unclipped, clipped)
    is_clipped = 1.0 if (clipped < unclipped - 1e-15) else 0.0
    return {
        "surrogate": surrogate,
        "clipped_ratio": clipped_r,
        "is_clipped": is_clipped,
    }
