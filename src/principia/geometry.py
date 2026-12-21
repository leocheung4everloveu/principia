"""Linear-algebraic and high-dimensional geometry primitives."""
from __future__ import annotations

import math
from typing import Sequence


def effective_rank(singular_values: Sequence[float], eps: float = 1e-15) -> float:
    """Compute the Roy & Vetterli (2007) effective rank: exp(H(sigma / sum(sigma)))."""
    pos = [float(s) for s in singular_values if float(s) > eps]
    if not pos:
        return 0.0
    total = sum(pos)
    probs = [s / total for s in pos]
    entropy = -sum(p * math.log(p) for p in probs)
    return math.exp(entropy)


def muon_orthogonalize_bf16(G, steps: int = 5, eps: float = 1e-7):
    """
    Approximate the orthogonal polar factor U V^T using the 5-step quintic
    Newton-Schulz iteration from Jordan et al. (2024) in bfloat16 precision.

    Args:
        G: 2D torch.Tensor of shape (m, n).
        steps: Number of quintic polynomial iterations (default: 5).
        eps: Numerical stabilizer for Frobenius normalization.

    Returns:
        torch.Tensor in float32 approximating the polar factor of G.
    """
    import torch

    if G.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(G.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = G.shape[0] > G.shape[1]
    X = G.t() if transposed else G
    X = X.to(dtype=torch.bfloat16)
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    out = X.t() if transposed else X
    return out.float()


def orthogonalize_weights_rank1(W, direction, eps: float = 1e-12):
    """
    Project out a unit direction r_hat from the input space of a linear weight
    matrix W (shape: d_out x d_in): W' = W - (W r_hat) r_hat^T (Arditi et al., 2024).
    """
    import torch

    if W.ndim != 2 or direction.ndim != 1:
        raise ValueError("Expected 2D weight matrix W and 1D direction vector.")
    if W.shape[1] != direction.shape[0]:
        raise ValueError(f"Incompatible shapes: W={tuple(W.shape)}, direction={tuple(direction.shape)}")
    r_hat = direction / (direction.norm() + eps)
    Wr = W @ r_hat
    return W - torch.outer(Wr, r_hat)
