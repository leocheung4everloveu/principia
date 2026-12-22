"""
From-scratch PyTorch RLVR / GRPO / Dr.GRPO / DAPO policy optimization primitives:
  - Batched group-relative advantage estimation (GRPO vs Dr.GRPO)
  - Token-level clipped surrogate with asymmetric DAPO Clip-Higher (eps_low, eps_high)
  - Non-negative Schulman k3 KL penalty & exact length-normalization modes
"""
from __future__ import annotations

from typing import Dict, Optional

import torch


def compute_group_advantages(
    rewards: torch.Tensor,
    mode: str = "grpo",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute group-relative advantages over rewards `[B, G]`.

    Modes:
      - `grpo`:   (R - mean) / (std + eps), zeroed when group std < 1e-6 (silent group)
      - `drgrpo`: R - mean (Liu et al., 2025 unbiased advantage without std distortion)
    """
    mean_r = rewards.mean(dim=-1, keepdim=True)
    centered = rewards - mean_r
    if mode == "drgrpo":
        return centered
    if mode == "grpo":
        std_r = rewards.std(dim=-1, unbiased=False, keepdim=True)
        # Zero out silent groups cleanly instead of dividing tiny float noise by eps
        return torch.where(std_r > 1e-6, centered / (std_r + eps), torch.zeros_like(centered))
    raise ValueError(f"Unknown advantage mode '{mode}'; expected 'grpo' or 'drgrpo'.")


def grpo_policy_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    mode: str = "grpo",
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    kl_beta: float = 0.02,
    max_len: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Compute GRPO or Dr.GRPO policy loss over token log-probs `[N, T]`.

    Args:
        logp_new: Current policy token log-probs `[N, T]`.
        logp_old: Behavior policy token log-probs `[N, T]` (detached).
        logp_ref: Frozen reference policy token log-probs `[N, T]` (detached).
        response_mask: Binary float mask `[N, T]` indicating active response tokens.
        advantages: Per-trajectory scalar advantages `[N]`.
        mode: `'grpo'` divides each trajectory by its own length `|o_i|`;
              `'drgrpo'` divides by fixed `max_len` (eliminates wrong-answer length bias).
        eps_low / eps_high: Asymmetric PPO/DAPO clip bounds `[1 - eps_low, 1 + eps_high]`.
        kl_beta: Weight on Schulman k3 KL penalty `exp(logp_ref - logp_new) - (logp_ref - logp_new) - 1`.
    """
    log_ratio = (logp_new - logp_old).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.unsqueeze(-1)  # [N, 1]

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv
    pg_obj = torch.minimum(surr1, surr2)

    # Non-negative Schulman k3 KL estimator (exact DeepSeekMath / GRPO formulation)
    log_r_ref = (logp_ref - logp_new).clamp(min=-20.0, max=20.0)
    kl_k3 = torch.exp(log_r_ref) - log_r_ref - 1.0

    per_token_loss = (-pg_obj + kl_beta * kl_k3) * response_mask

    lengths = response_mask.sum(dim=-1).clamp(min=1.0)  # [N]
    if mode == "grpo":
        # Vanilla GRPO: per-trajectory length average (causes wrong-answer length bias!)
        traj_loss = per_token_loss.sum(dim=-1) / lengths
        loss = traj_loss.mean()
    elif mode == "drgrpo":
        # Dr.GRPO: constant max-length normalizer (Liu et al., 2025)
        norm_len = float(max_len if max_len is not None else response_mask.shape[1])
        loss = per_token_loss.sum(dim=-1).mean() / max(norm_len, 1.0)
    else:
        raise ValueError(f"Unknown loss mode '{mode}'; expected 'grpo' or 'drgrpo'.")

    active_tokens = response_mask.sum().clamp(min=1.0)
    mean_kl = (kl_k3 * response_mask).sum() / active_tokens
    clip_frac = (((ratio < (1.0 - eps_low)) | (ratio > (1.0 + eps_high))).float() * response_mask).sum() / active_tokens

    return {
        "loss": loss,
        "mean_kl_k3": mean_kl,
        "clip_frac": clip_frac,
        "mean_ratio": (ratio * response_mask).sum() / active_tokens,
    }
