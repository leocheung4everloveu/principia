"""
From-scratch Attention-Only Transformer and explicit QK/OV circuit decomposition
primitives following Elhage et al. (2021), "A Mathematical Framework for Transformer Circuits".
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AttentionOnlyConfig:
    vocab_size: int = 32
    d_model: int = 64
    n_heads: int = 4
    d_head: int = 16
    n_layers: int = 1
    max_seq_len: int = 64
    use_scaling: bool = True
    use_pos_embed: bool = True


class MultiHeadCausalAttention(nn.Module):
    """
    Explicit multi-head causal self-attention using raw parameter tensors
    (W_Q, W_K, W_V, W_O) without nn.MultiheadAttention or fused SDPA wrappers.

    Conventions (row-vector residual stream x in R^{... x d_model}):
      - W_Q, W_K, W_V: shape (n_heads, d_model, d_head)
      - W_O:           shape (n_heads, d_head, d_model)
      - W_QK^h = W_Q^h @ (W_K^h)^T in R^{d_model x d_model}
      - W_OV^h = W_V^h @ W_O^h     in R^{d_model x d_model}
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        max_seq_len: int,
        use_scaling: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.use_scaling = use_scaling
        self.scale = 1.0 / math.sqrt(d_head) if use_scaling else 1.0

        std = 1.0 / math.sqrt(d_model)
        self.W_Q = nn.Parameter(torch.randn(n_heads, d_model, d_head) * std)
        self.W_K = nn.Parameter(torch.randn(n_heads, d_model, d_head) * std)
        self.W_V = nn.Parameter(torch.randn(n_heads, d_model, d_head) * std)
        self.W_O = nn.Parameter(torch.randn(n_heads, d_head, d_model) * (1.0 / math.sqrt(n_heads * d_head)))

        mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def qk_circuit(self, head: int) -> torch.Tensor:
        """Return W_QK^h = W_Q^h @ (W_K^h)^T in R^{d_model x d_model} (rank <= d_head)."""
        return self.W_Q[head] @ self.W_K[head].t()

    def ov_circuit(self, head: int) -> torch.Tensor:
        """Return W_OV^h = W_V^h @ W_O^h in R^{d_model x d_model} (rank <= d_head)."""
        return self.W_V[head] @ self.W_O[head]

    def forward(
        self,
        x: torch.Tensor,
        ablate_heads: Optional[Tuple[int, ...]] = None,
        return_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Args:
            x: Residual stream tensor of shape (batch, seq_len, d_model).
            ablate_heads: Optional tuple of head indices to zero-ablate.
            return_cache: If True, returns attention weights and per-head outputs.
        """
        bsz, seq_len, _ = x.shape
        q = torch.einsum("bsd,hdk->bhsk", x, self.W_Q)
        k = torch.einsum("btd,hdk->bhtk", x, self.W_K)
        v = torch.einsum("btd,hdk->bhtk", x, self.W_V)

        scores = torch.einsum("bhsk,bhtk->bhst", q, k) * self.scale
        mask = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)  # (batch, n_heads, seq_len, seq_len)

        z = torch.einsum("bhst,bhtk->bhsk", attn, v)
        per_head_out = torch.einsum("bhsk,hkd->bhsd", z, self.W_O)  # (batch, n_heads, seq_len, d_model)

        if ablate_heads:
            head_mask = torch.ones(self.n_heads, device=x.device, dtype=x.dtype)
            for h in ablate_heads:
                head_mask[h] = 0.0
            per_head_out = per_head_out * head_mask.view(1, self.n_heads, 1, 1)

        out = per_head_out.sum(dim=1)
        if not return_cache:
            return out, None
        return out, {"attn": attn, "scores": scores, "per_head_out": per_head_out}


class AttentionOnlyTransformer(nn.Module):
    """
    Clean attention-only causal Transformer (no MLP, no LayerNorm) enabling exact
    algebraic path expansion of logits into direct and per-head OV contributions.
    """

    def __init__(self, cfg: AttentionOnlyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.W_E = nn.Parameter(torch.randn(cfg.vocab_size, cfg.d_model) * (1.0 / math.sqrt(cfg.d_model)))
        self.W_U = nn.Parameter(torch.randn(cfg.d_model, cfg.vocab_size) * (1.0 / math.sqrt(cfg.d_model)))
        if cfg.use_pos_embed:
            self.W_pos = nn.Parameter(torch.randn(cfg.max_seq_len, cfg.d_model) * (1.0 / math.sqrt(cfg.d_model)))
        else:
            self.register_parameter("W_pos", None)

        self.blocks = nn.ModuleList(
            [
                MultiHeadCausalAttention(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_head=cfg.d_head,
                    max_seq_len=cfg.max_seq_len,
                    use_scaling=cfg.use_scaling,
                )
                for _ in range(cfg.n_layers)
            ]
        )

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        x = F.embedding(tokens, self.W_E)
        if self.W_pos is not None:
            x = x + self.W_pos[: tokens.shape[1]].unsqueeze(0)
        return x

    def forward(
        self,
        tokens: torch.Tensor,
        ablate_layer_heads: Optional[Dict[int, Tuple[int, ...]]] = None,
        return_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
        x = self.embed(tokens)
        caches: List[Dict[str, torch.Tensor]] = []
        for layer_idx, block in enumerate(self.blocks):
            ablate = ablate_layer_heads.get(layer_idx) if ablate_layer_heads else None
            delta, cache = block(x, ablate_heads=ablate, return_cache=return_cache)
            x = x + delta
            if return_cache and cache is not None:
                caches.append(cache)
        logits = x @ self.W_U
        return (logits, caches) if return_cache else (logits, None)

    def full_qk_matrix(self, layer: int, head: int) -> torch.Tensor:
        """Token-to-token QK circuit W_E @ W_QK^h @ W_E^T in R^{V x V}."""
        return self.W_E @ self.blocks[layer].qk_circuit(head) @ self.W_E.t()

    def full_ov_matrix(self, layer: int, head: int) -> torch.Tensor:
        """Token-to-logit OV circuit W_E @ W_OV^h @ W_U in R^{V x V}."""
        return self.W_E @ self.blocks[layer].ov_circuit(head) @ self.W_U

    @torch.no_grad()
    def one_layer_path_expansion(self, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Exact Elhage et al. (2021) path decomposition for a 1-layer attention-only model:
          logits = direct_token_logits + direct_pos_logits + sum_h head_h_logits
        where head_h_logits = A^h @ (x_0 @ W_OV^h @ W_U).
        """
        if self.cfg.n_layers != 1:
            raise ValueError("Exact 1-layer path expansion requires n_layers == 1.")
        logits_full, caches = self.forward(tokens, return_cache=True)
        assert caches is not None
        attn = caches[0]["attn"]  # (B, H, S, S)

        tok_emb = F.embedding(tokens, self.W_E)
        direct_tok = tok_emb @ self.W_U
        if self.W_pos is not None:
            pos_emb = self.W_pos[: tokens.shape[1]].unsqueeze(0).expand_as(tok_emb)
            direct_pos = pos_emb @ self.W_U
            x0 = tok_emb + pos_emb
        else:
            direct_pos = torch.zeros_like(direct_tok)
            x0 = tok_emb

        head_logits_list: List[torch.Tensor] = []
        block = self.blocks[0]
        for h in range(self.cfg.n_heads):
            ov_u = block.ov_circuit(h) @ self.W_U  # (d_model, V)
            # (B, S, S) @ (B, S, V) -> (B, S, V)
            h_logits = torch.bmm(attn[:, h], x0 @ ov_u)
            head_logits_list.append(h_logits)

        head_logits = torch.stack(head_logits_list, dim=1)  # (B, H, S, V)
        reconstructed = direct_tok + direct_pos + head_logits.sum(dim=1)
        max_err = (logits_full - reconstructed).abs().max()

        return {
            "logits_full": logits_full,
            "reconstructed": reconstructed,
            "direct_tok": direct_tok,
            "direct_pos": direct_pos,
            "head_logits": head_logits,
            "max_abs_err": max_err,
        }


def ov_copying_score(ov_full: torch.Tensor) -> Dict[str, float]:
    """
    Compute Elhage et al. (2021) copying diagnostics on M_OV = W_E @ W_OV^h @ W_U (V x V):
      1. eig_copying_score: sum(Re(lambda_i)) / sum(|lambda_i|) (positive when head copies tokens).
      2. diag_top1_rate: fraction of tokens v where argmax_j M_OV[v, j] == v.
      3. diag_vs_offdiag_gap: mean(diag(M_OV)) - mean(off_diag(M_OV)).
    """
    M = ov_full.detach().float()
    eigvals = torch.linalg.eigvals(M)
    pos_eig_score = float((eigvals.real.sum() / eigvals.abs().sum().clamp(min=1e-12)).item())
    V = M.shape[0]
    diag = torch.diag(M)
    top1 = (M.argmax(dim=-1) == torch.arange(V, device=M.device)).float().mean()
    off_mask = ~torch.eye(V, dtype=torch.bool, device=M.device)
    gap = float((diag.mean() - M[off_mask].mean()).item())
    return {
        "eig_copying_score": pos_eig_score,
        "diag_top1_rate": float(top1.item()),
        "diag_vs_offdiag_gap": gap,
    }


def composition_scores(
    block_src: MultiHeadCausalAttention,
    head_src: int,
    block_dst: MultiHeadCausalAttention,
    head_dst: int,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Compute Elhage et al. (2021) Q-, K-, and V-composition scores between an upstream
    head (block_src, head_src) and a downstream head (block_dst, head_dst) under our
    row-vector convention (x_out = x_in @ W_OV, scores = x_q @ W_QK @ x_k^T):
      - Q-composition: || W_OV_src @ W_QK_dst   ||_F / (||W_OV_src||_F * ||W_QK_dst||_F)
      - K-composition: || W_QK_dst @ W_OV_src^T ||_F / (||W_QK_dst||_F * ||W_OV_src||_F)
      - V-composition: || W_OV_src @ W_OV_dst   ||_F / (||W_OV_src||_F * ||W_OV_dst||_F)
    """
    with torch.no_grad():
        ov_src = block_src.ov_circuit(head_src).float()
        qk_dst = block_dst.qk_circuit(head_dst).float()
        ov_dst = block_dst.ov_circuit(head_dst).float()

        n_ov_src = float(ov_src.norm().item())
        n_qk_dst = float(qk_dst.norm().item())
        n_ov_dst = float(ov_dst.norm().item())

        q_comp = float((ov_src @ qk_dst).norm().item()) / max(n_ov_src * n_qk_dst, eps)
        k_comp = float((qk_dst @ ov_src.t()).norm().item()) / max(n_qk_dst * n_ov_src, eps)
        v_comp = float((ov_src @ ov_dst).norm().item()) / max(n_ov_src * n_ov_dst, eps)
        return {"q_comp": q_comp, "k_comp": k_comp, "v_comp": v_comp}


def previous_token_attention_score(attn: torch.Tensor) -> torch.Tensor:
    """
    Mean attention paid to the immediately preceding position (j = i - 1) for i >= 1.
    Args:
        attn: Tensor of shape (batch, n_heads, seq_len, seq_len).
    Returns:
        Tensor of shape (n_heads,) with mean previous-token attention per head.
    """
    seq_len = attn.shape[-1]
    idx = torch.arange(1, seq_len, device=attn.device)
    return attn[:, :, idx, idx - 1].mean(dim=(0, 2))


def induction_attention_score(
    attn: torch.Tensor,
    repeat_starts: torch.Tensor,
    offsets: torch.Tensor,
    span_len: int,
) -> torch.Tensor:
    """
    Mean prefix-matching attention paid by each head at repeated-substring positions
    pos = start + k (for k in 0 .. span_len - 2) to the token immediately following
    the earlier occurrence: target_key = pos - offset + 1.

    Args:
        attn: Tensor of shape (batch, n_heads, seq_len, seq_len).
        repeat_starts: Long tensor of shape (batch,) giving start index of the second copy.
        offsets: Long tensor of shape (batch,) giving distance `start_2 - start_1`.
        span_len: Length of repeated substring evaluated (uses k in 0 .. span_len - 2).
    Returns:
        Tensor of shape (n_heads,) with mean induction attention weight per head.
    """
    bsz, n_heads, _, _ = attn.shape
    acc = torch.zeros(n_heads, device=attn.device, dtype=attn.dtype)
    count = 0
    for b in range(bsz):
        st = int(repeat_starts[b].item())
        off = int(offsets[b].item())
        for k in range(span_len - 1):
            q_pos = st + k
            k_pos = q_pos - off + 1
            acc += attn[b, :, q_pos, k_pos]
            count += 1
    return acc / max(count, 1)
