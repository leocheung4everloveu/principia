"""
From-scratch Sparse Mixture-of-Experts (MoE) primitives:
  - Top-K Sparsely-Gated MoE with optional Shared Experts (Shazeer et al., 2017; DeepSeekMoE)
  - Switch Transformer Differentiable Load-Balancing Auxiliary Loss (Fedus et al., 2022, Eqs. 4-6)
  - ST-MoE Router Z-Loss for logit stability (Zoph et al., 2022, Eq. 5)
  - DeepSeek-V3 Auxiliary-Loss-Free Dynamic Bias Balancing (Wang et al., 2024; DeepSeek-AI, 2024)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MoeConfig:
    d_model: int = 64
    d_hidden: int = 64
    n_routed_experts: int = 8
    top_k: int = 2
    n_shared_experts: int = 1
    scoring_fn: str = "softmax"        # "softmax" | "sigmoid"
    balance_mode: str = "none"         # "none" | "aux_loss" | "aux_free"
    aux_loss_alpha: float = 0.01
    z_loss_beta: float = 0.0
    bias_update_rate: float = 0.01     # gamma in DeepSeek-V3 dynamic bias update
    normalize_topk_weights: bool = True


class SwiGLUExpert(nn.Module):
    """Parameter-efficient SwiGLU feed-forward expert (no bias)."""

    def __init__(self, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_hidden, bias=False)
        self.w_up = nn.Linear(d_model, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def compute_capacity_drop_rate(expert_counts: torch.Tensor, capacity_factor: float = 1.25) -> float:
    """
    Compute fraction of token-expert assignments dropped under a fixed per-expert
    buffer capacity C = ceil(capacity_factor * mean_count) (Fedus et al., 2022).
    """
    total = float(expert_counts.sum().item())
    if total <= 0.0:
        return 0.0
    mean_c = total / float(expert_counts.numel())
    cap = math.ceil(capacity_factor * mean_c)
    dropped = float(torch.clamp(expert_counts - cap, min=0.0).sum().item())
    return dropped / total


class SparseMoELayer(nn.Module):
    """
    From-scratch Sparse MoE layer supporting:
      1. Unbalanced routing (`balance_mode="none"`)
      2. Switch Transformer Auxiliary Loss (`balance_mode="aux_loss"`)
      3. DeepSeek-V3 Auxiliary-Loss-Free Dynamic Bias (`balance_mode="aux_free"`)
      4. ST-MoE Router Z-Loss (`z_loss_beta > 0`)
      5. Optional always-active Shared Experts (DeepSeekMoE / DeepSeek-V3)
    """

    def __init__(self, cfg: MoeConfig) -> None:
        super().__init__()
        if cfg.top_k < 1 or cfg.top_k > cfg.n_routed_experts:
            raise ValueError(f"top_k ({cfg.top_k}) must be in [1, {cfg.n_routed_experts}].")
        self.cfg = cfg
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.top_k

        self.router = nn.Linear(cfg.d_model, cfg.n_routed_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(cfg.d_model, cfg.d_hidden) for _ in range(cfg.n_routed_experts)]
        )
        if cfg.n_shared_experts > 0:
            self.shared_expert: Optional[nn.Module] = SwiGLUExpert(
                cfg.d_model, cfg.d_hidden * cfg.n_shared_experts
            )
        else:
            self.shared_expert = None

        # DeepSeek-V3 dynamic routing bias: non-differentiable buffer used ONLY for Top-K selection!
        self.register_buffer("expert_bias", torch.zeros(cfg.n_routed_experts, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            x: Tensor of shape (..., d_model)
        Returns:
            (output, stats_dict) where stats_dict contains differentiable `aux_loss` & `z_loss`,
            plus detached routing telemetry (`expert_counts`, `max_vio`, `load_cv`, `max_abs_logit`).
        """
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])  # (N_tok, d_model)
        n_tok = x_flat.shape[0]

        logits = self.router(x_flat)  # (N_tok, E)
        if self.cfg.scoring_fn == "sigmoid":
            scores = torch.sigmoid(logits)
            # For Switch aux loss P_i, normalize scores across experts to form a distribution
            probs_for_aux = scores / (scores.sum(dim=-1, keepdim=True) + 1e-9)
        elif self.cfg.scoring_fn == "softmax":
            scores = F.softmax(logits, dim=-1)
            probs_for_aux = scores
        else:
            raise ValueError(f"Unknown scoring_fn: {self.cfg.scoring_fn}")

        # Selection scores include non-differentiable dynamic bias ONLY in aux_free mode
        if self.cfg.balance_mode == "aux_free":
            selection_scores = scores + self.expert_bias.unsqueeze(0)
        else:
            selection_scores = scores

        _, topk_idx = torch.topk(selection_scores, k=self.top_k, dim=-1)  # (N_tok, K)
        # Gating weights ALWAYS come from unbiased `scores` (DeepSeek-V3 Eq. 14-15)
        topk_weights = torch.gather(scores, dim=-1, index=topk_idx)
        if self.cfg.normalize_topk_weights:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-9)

        # Dispatch tokens cleanly to selected experts
        out_flat = torch.zeros_like(x_flat)
        expert_counts = torch.zeros(self.n_experts, device=x.device, dtype=torch.float32)

        for e_idx, expert in enumerate(self.experts):
            mask = topk_idx == e_idx  # (N_tok, K)
            if mask.any():
                tok_ids, k_slots = torch.nonzero(mask, as_tuple=True)
                expert_counts[e_idx] = float(tok_ids.numel())
                e_out = expert(x_flat[tok_ids])
                w = topk_weights[tok_ids, k_slots].unsqueeze(-1)
                out_flat.index_add_(0, tok_ids, e_out * w)

        if self.shared_expert is not None:
            out_flat = out_flat + self.shared_expert(x_flat)

        # 1. Switch Transformer Auxiliary Load-Balancing Loss: L_aux = E * sum_i f_i * P_i
        #    f_i = fraction of total Top-K dispatches routed to expert i (non-differentiable)
        #    P_i = mean router probability mass on expert i (differentiable!)
        f_i = expert_counts / max(float(n_tok * self.top_k), 1.0)
        P_i = probs_for_aux.mean(dim=0)
        raw_aux_loss = float(self.n_experts) * torch.sum(f_i.detach() * P_i)

        # 2. ST-MoE Router Z-Loss: L_z = mean_t (logsumexp(z_t))^2
        lse = torch.logsumexp(logits, dim=-1)
        raw_z_loss = (lse ** 2).mean()

        # Telemetry metrics
        mean_count = max(float(n_tok * self.top_k) / float(self.n_experts), 1e-9)
        max_vio = (expert_counts.max() - mean_count) / mean_count
        load_cv = expert_counts.std(unbiased=False) / mean_count
        dead_experts = (expert_counts == 0).sum().to(torch.float32)

        stats: Dict[str, torch.Tensor] = {
            "raw_aux_loss": raw_aux_loss,
            "weighted_aux_loss": (
                self.cfg.aux_loss_alpha * raw_aux_loss
                if self.cfg.balance_mode == "aux_loss"
                else torch.zeros((), device=x.device, dtype=x.dtype)
            ),
            "raw_z_loss": raw_z_loss,
            "weighted_z_loss": self.cfg.z_loss_beta * raw_z_loss,
            "expert_counts": expert_counts.detach(),
            "max_vio": max_vio.detach(),
            "load_cv": load_cv.detach(),
            "dead_experts": dead_experts.detach(),
            "max_abs_logit": logits.detach().abs().max(),
            "mean_lse_sq": raw_z_loss.detach(),
        }
        return out_flat.reshape(orig_shape), stats

    @torch.no_grad()
    def update_expert_biases(self, expert_counts: torch.Tensor) -> None:
        """
        DeepSeek-V3 Auxiliary-Loss-Free Dynamic Bias Update (Wang et al., 2024, Alg. 1):
            e_i = mean(c) - c_i
            b_i <- b_i + gamma * sign(e_i)
        Zero gradient interference with the primary language-modeling objective.
        """
        if self.cfg.balance_mode != "aux_free":
            return
        mean_c = expert_counts.mean()
        err = mean_c - expert_counts
        self.expert_bias.add_(self.cfg.bias_update_rate * torch.sign(err))
        # Center bias around zero to prevent arbitrary constant shift drift
        self.expert_bias.sub_(self.expert_bias.mean())
