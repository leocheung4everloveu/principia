"""
From-scratch PyTorch preference-alignment primitives:
  - Bradley-Terry Reward Modeling losses (standard, label-smoothed, exact noise-channel MLE)
  - Conditional sequence log-probabilities for causal LMs
  - Direct Preference Optimization (DPO), Conservative DPO (cDPO), and DPO-Positive (DPOP)
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def bradley_terry_rm_loss(
    r_w: torch.Tensor,
    r_l: torch.Tensor,
    noise_eps: float = 0.0,
    mode: str = "standard",
) -> torch.Tensor:
    """Pairwise Bradley-Terry loss over chosen/rejected reward tensors.

    Modes:
      - `standard`:          -log(sigmoid(r_w - r_l))
      - `cdpo_smooth`:       -(1-eps)*log(sigmoid(d)) - eps*log(sigmoid(-d))
      - `noise_channel_mle`: -log((1-eps)*sigmoid(d) + eps*(1-sigmoid(d)))
                             (exact unbiased MLE under symmetric flip channel `noise_eps`)
    """
    delta = r_w - r_l
    if mode == "standard":
        return -F.logsigmoid(delta).mean()
    if mode == "cdpo_smooth":
        return (-(1.0 - noise_eps) * F.logsigmoid(delta) - noise_eps * F.logsigmoid(-delta)).mean()
    if mode == "noise_channel_mle":
        prob = (1.0 - noise_eps) * torch.sigmoid(delta) + noise_eps * torch.sigmoid(-delta)
        return -torch.log(prob.clamp(min=1e-12)).mean()
    raise ValueError(f"Unknown Bradley-Terry loss mode '{mode}'.")


def sequence_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    prompt_len: int,
    average: bool = False,
) -> torch.Tensor:
    """Compute conditional log pi(y | x) summed (or averaged) over response tokens y = seq[prompt_len:].

    Args:
        model: Causal LM mapping `input_ids[:, :-1]` -> logits `[B, T-1, V]`.
        input_ids: Full prompt+response token tensor `[B, T]`.
        prompt_len: Number of prompt tokens `x` (response targets start at index `prompt_len`).
        average: If True, return mean log-prob per response token; else exact sequence sum.
    """
    logits = model(input_ids[:, :-1])
    log_probs = F.log_softmax(logits, dim=-1)
    targets = input_ids[:, 1:]
    token_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    # Response tokens are targets at positions [prompt_len - 1 : T - 1]
    start = max(prompt_len - 1, 0)
    resp_lp = token_lp[:, start:]
    return resp_lp.mean(dim=-1) if average else resp_lp.sum(dim=-1)


def dpo_batch_loss(
    pi_logp_w: torch.Tensor,
    pi_logp_l: torch.Tensor,
    ref_logp_w: torch.Tensor,
    ref_logp_l: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    dpop_lambda: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Compute DPO / cDPO / DPOP batch loss and rich reward/displacement diagnostics."""
    u_w = pi_logp_w - ref_logp_w
    u_l = pi_logp_l - ref_logp_l
    r_w = beta * u_w
    r_l = beta * u_l
    raw_margin = r_w - r_l

    # Pal et al. (2024) DPO-Positive: penalize chosen log-prob falling below reference.
    disp_penalty = dpop_lambda * F.relu(-u_w)
    eff_margin = raw_margin - disp_penalty

    eps = float(label_smoothing)
    if eps == 0.0:
        per_ex_loss = -F.logsigmoid(eff_margin)
    else:
        per_ex_loss = -(1.0 - eps) * F.logsigmoid(eff_margin) - eps * F.logsigmoid(-eff_margin)

    return {
        "loss": per_ex_loss.mean(),
        "chosen_reward": r_w.mean(),
        "rejected_reward": r_l.mean(),
        "margin": raw_margin.mean(),
        "accuracy": (raw_margin > 0.0).float().mean(),
        "chosen_logp_delta": u_w.mean(),
        "rejected_logp_delta": u_l.mean(),
        "displacement_penalty": disp_penalty.mean(),
    }
