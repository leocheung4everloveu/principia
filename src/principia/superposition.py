"""
Batched from-scratch PyTorch implementation of Elhage et al. (Anthropic, 2022)
Toy Models of Superposition:
  - Parallel K-instance tied bottleneck autoencoders `[K, m, n]` (ReLU or Linear Break-It)
  - Vectorized Elhage et al. feature dimensionality D_i & Frobenius norm conservation
  - Correlated, independent, and mutually-exclusive (anti-correlated) sparse feature samplers
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchedToySuperposition(nn.Module):
    """Batched K-instance tied bottleneck autoencoder:
        h = W x      in R^[B, K, m]
        x_hat = ReLU(W^T h + b)  (or linear `W^T h + b` when `use_relu=False`)
    Trains hundreds of `(sparsity, importance)` cells simultaneously in <1s on CPU.
    """

    def __init__(
        self,
        n_instances: int,
        n_features: int,
        hidden_dim: int,
        use_relu: bool = True,
    ) -> None:
        super().__init__()
        self.n_instances = n_instances
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.use_relu = use_relu

        w = torch.empty(n_instances, hidden_dim, n_features)
        nn.init.xavier_normal_(w)
        self.W = nn.Parameter(w)
        self.b = nn.Parameter(torch.zeros(n_instances, n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x of shape `[B, K, n_features]` -> returns `x_hat` of shape `[B, K, n_features]`."""
        h = torch.einsum("kmn,bkn->bkm", self.W, x)
        out = torch.einsum("kmn,bkm->bkn", self.W, h) + self.b.unsqueeze(0)
        return F.relu(out) if self.use_relu else out


def sample_sparse_features(
    batch_size: int,
    sparsity: torch.Tensor,
    n_features: int,
    correlation_mode: str = "independent",
) -> torch.Tensor:
    """Sample sparse non-negative features `x` of shape `[B, K, n_features]`.

    Args:
        sparsity: Tensor of shape `[K]` (or `[K, 1]`) with zero-probability S in [0, 1).
        correlation_mode:
          - `'independent'`: each feature active i.i.d. w.p. (1 - S) with amplitude U(0, 1).
          - `'anticorrelated'`: paired features (2j, 2j+1) are mutually exclusive (`x_{2j} * x_{2j+1} == 0`).
          - `'correlated'`: paired features (2j, 2j+1) co-activate together with shared amplitude + tiny noise.
    """
    s = sparsity.reshape(1, -1, 1)  # [1, K, 1]
    k = s.shape[1]
    p_active = 1.0 - s

    if correlation_mode == "independent":
        mask = (torch.rand(batch_size, k, n_features) < p_active).float()
        vals = torch.rand(batch_size, k, n_features)
        return mask * vals

    if n_features % 2 != 0:
        raise ValueError("Paired correlation modes require an even n_features.")
    n_pairs = n_features // 2

    if correlation_mode == "anticorrelated":
        # Pair active w.p. min(1, 2*(1-S)), and when active ONLY ONE of the two features fires!
        # Gives exact marginal activation prob (1 - S) per feature with zero co-occurrence!
        pair_prob = (2.0 * p_active).clamp(max=1.0)
        pair_on = (torch.rand(batch_size, k, n_pairs) < pair_prob).float()
        pick_first = (torch.rand(batch_size, k, n_pairs) < 0.5).float()
        amp = torch.rand(batch_size, k, n_pairs)
        x0 = pair_on * pick_first * amp
        x1 = pair_on * (1.0 - pick_first) * amp
        return torch.stack([x0, x1], dim=-1).reshape(batch_size, k, n_features)

    if correlation_mode == "correlated":
        pair_on = (torch.rand(batch_size, k, n_pairs) < p_active).float()
        base_amp = torch.rand(batch_size, k, n_pairs)
        x0 = pair_on * base_amp
        x1 = pair_on * (0.85 * base_amp + 0.15 * torch.rand(batch_size, k, n_pairs))
        return torch.stack([x0, x1], dim=-1).reshape(batch_size, k, n_features)

    raise ValueError(f"Unknown correlation_mode '{correlation_mode}'.")


def compute_superposition_metrics_torch(W: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Compute vectorized Elhage et al. (2022) feature norms, dimensionalities D_i, and Gram matrix
    for weight tensor `W` of shape `[K, m, n]`.
    """
    # Gram matrix G[k, i, j] = W_i . W_j -> shape [K, n, n]
    gram = torch.einsum("kmi,kmj->kij", W, W)
    norms_sq = gram.diagonal(dim1=-2, dim2=-1).clamp(min=0.0)  # [K, n]
    norms = torch.sqrt(norms_sq + 1e-12)
    denom = gram.pow(2).sum(dim=-1).clamp(min=1e-12)  # [K, n]
    dims = torch.where(norms_sq > 1e-6, norms_sq / denom, torch.zeros_like(norms_sq))
    return {
        "gram": gram,
        "norms": norms,
        "dimensionalities": dims,
        "frobenius_sq": norms_sq.sum(dim=-1),
        "total_dim": dims.sum(dim=-1),
    }


def train_batched_tms(
    n_features: int,
    hidden_dim: int,
    sparsities: torch.Tensor,
    importances: torch.Tensor,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 0.02,
    use_relu: bool = True,
    correlation_mode: str = "independent",
    seed: int = 42,
) -> Tuple[BatchedToySuperposition, torch.Tensor]:
    """Train K batched TMS instances with cosine-decayed Adam and return `(model, final_losses[K])`."""
    torch.manual_seed(seed)
    k = sparsities.shape[0]
    model = BatchedToySuperposition(k, n_features, hidden_dim, use_relu=use_relu)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    imp = importances.reshape(1, k, n_features)  # [1, K, n]
    for _ in range(steps):
        x = sample_sparse_features(batch_size, sparsities, n_features, correlation_mode=correlation_mode)
        x_hat = model(x)
        per_inst_loss = (imp * (x - x_hat).pow(2)).mean(dim=(0, 2))  # [K]
        loss = per_inst_loss.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    # Deterministic large-batch evaluation loss
    model.eval()
    torch.manual_seed(seed + 10000)
    with torch.no_grad():
        x_eval = sample_sparse_features(2048, sparsities, n_features, correlation_mode=correlation_mode)
        x_hat_eval = model(x_eval)
        final_losses = (imp * (x_eval - x_hat_eval).pow(2)).mean(dim=(0, 2))
    return model, final_losses
