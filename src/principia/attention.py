"""
From-scratch efficient causal attention mechanisms:
  - Standard Multi-Head Attention (MHA; Vaswani et al., 2017)
  - Grouped-Query & Multi-Query Attention (GQA/MQA; Shazeer, 2019; Ainslie et al., 2023)
  - Multi-Head Latent Attention with Decoupled RoPE and exact inference-time matrix
    absorption (MLA; DeepSeek-AI, 2024, Eqs. 9-19)

No nn.MultiheadAttention or fused F.scaled_dot_product_attention wrappers are used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from principia.circuits import apply_rope, build_rope_cos_sin, build_rope_frequencies


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


@dataclass
class GqaConfig:
    d_model: int = 128
    n_heads: int = 8
    n_kv_heads: int = 8  # n_heads -> MHA; 1 < k < n_heads -> GQA; 1 -> MQA
    d_head: int = 16
    max_seq_len: int = 512
    use_rope: bool = True
    rope_base: float = 10000.0


class GroupedQueryAttention(nn.Module):
    """
    Unified causal MHA / GQA / MQA attention block with explicit KV-cache decode support
    and Ainslie et al. (2023) mean-pooling checkpoint conversion from MHA -> GQA/MQA.
    """

    def __init__(self, cfg: GqaConfig) -> None:
        super().__init__()
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({cfg.n_heads}) must be divisible by n_kv_heads ({cfg.n_kv_heads})."
            )
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.group_size = cfg.n_heads // cfg.n_kv_heads
        self.d_head = cfg.d_head
        self.scale = 1.0 / math.sqrt(cfg.d_head)
        self.use_rope = cfg.use_rope

        std = 1.0 / math.sqrt(cfg.d_model)
        self.W_Q = nn.Parameter(torch.randn(cfg.n_heads, cfg.d_model, cfg.d_head) * std)
        self.W_K = nn.Parameter(torch.randn(cfg.n_kv_heads, cfg.d_model, cfg.d_head) * std)
        self.W_V = nn.Parameter(torch.randn(cfg.n_kv_heads, cfg.d_model, cfg.d_head) * std)
        self.W_O = nn.Parameter(
            torch.randn(cfg.n_heads, cfg.d_head, cfg.d_model)
            * (1.0 / math.sqrt(cfg.n_heads * cfg.d_head))
        )

        mask = torch.triu(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

        if cfg.use_rope:
            inv_f, _ = build_rope_frequencies(d_head=cfg.d_head, base=cfg.rope_base)
            cos, sin = build_rope_cos_sin(cfg.max_seq_len, inv_f)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)

    def kv_cache_elements_per_token(self) -> int:
        """Total scalar elements stored in KV cache per token (K + V)."""
        return 2 * self.n_kv_heads * self.d_head

    @classmethod
    def from_mha_mean_pool(
        cls, mha: "GroupedQueryAttention", target_kv_heads: int
    ) -> "GroupedQueryAttention":
        """
        Convert a trained MHA module into GQA/MQA by mean-pooling KV projection matrices
        within each query-head group (Ainslie et al., EMNLP 2023, Sec. 2.2).
        """
        if mha.n_kv_heads != mha.n_heads:
            raise ValueError("Source module must be full MHA (n_kv_heads == n_heads).")
        if mha.n_heads % target_kv_heads != 0:
            raise ValueError("n_heads must be divisible by target_kv_heads.")
        new_cfg = GqaConfig(
            d_model=mha.d_model,
            n_heads=mha.n_heads,
            n_kv_heads=target_kv_heads,
            d_head=mha.d_head,
            max_seq_len=mha.cfg.max_seq_len,
            use_rope=mha.use_rope,
            rope_base=mha.cfg.rope_base,
        )
        gqa = cls(new_cfg)
        group = mha.n_heads // target_kv_heads
        with torch.no_grad():
            gqa.W_Q.copy_(mha.W_Q)
            gqa.W_O.copy_(mha.W_O)
            gqa.W_K.copy_(mha.W_K.view(target_kv_heads, group, mha.d_model, mha.d_head).mean(dim=1))
            gqa.W_V.copy_(mha.W_V.view(target_kv_heads, group, mha.d_model, mha.d_head).mean(dim=1))
        return gqa

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        position_offset: int = 0,
        return_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Unified prefill (kv_cache=None) and autoregressive decode (kv_cache=(k_prev, v_prev)).
        Cache stores only n_kv_heads (never expanded to n_heads).
        """
        bsz, seq_len, _ = x.shape
        q = torch.einsum("bsd,hdk->bhsk", x, self.W_Q)
        k_new = torch.einsum("btd,gdk->bgtk", x, self.W_K)
        v_new = torch.einsum("btd,gdk->bgtk", x, self.W_V)

        if self.use_rope:
            assert self.rope_cos is not None and self.rope_sin is not None
            q = apply_rope(q, self.rope_cos, self.rope_sin, position_offset=position_offset)
            k_new = apply_rope(k_new, self.rope_cos, self.rope_sin, position_offset=position_offset)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k_all = torch.cat([k_prev, k_new], dim=2)
            v_all = torch.cat([v_prev, v_new], dim=2)
        else:
            k_all = k_new
            v_all = v_new

        total_len = k_all.shape[2]
        # Grouped attention without materializing duplicated KV memory:
        # reshape q to (B, n_kv_heads, group_size, seq_len, d_head)
        q_g = q.view(bsz, self.n_kv_heads, self.group_size, seq_len, self.d_head)
        scores = torch.einsum("bmgsk,bmtk->bmgst", q_g, k_all) * self.scale

        if seq_len > 1:
            # Causal mask for queries at [position_offset .. position_offset + seq_len - 1]
            # attending to keys at [0 .. total_len - 1]
            q_pos = torch.arange(position_offset, position_offset + seq_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            mask = k_pos > q_pos
            scores = scores.masked_fill(mask.view(1, 1, 1, seq_len, total_len), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        z_g = torch.einsum("bmgst,bmtk->bmgsk", attn, v_all)
        z = z_g.reshape(bsz, self.n_heads, seq_len, self.d_head)
        out = torch.einsum("bhsk,hkd->bsd", z, self.W_O)

        if return_cache:
            return out, (k_all, v_all)
        return out, None


@dataclass
class MlaConfig:
    d_model: int = 128
    n_heads: int = 8
    d_nope: int = 12      # Non-RoPE head dim (k^C, q^C)
    d_rope: int = 4       # Decoupled RoPE head dim (k^R shared across heads, q^R per head)
    d_v: int = 12         # Value head dim (v^C)
    d_kv_lora: int = 24   # Compressed KV latent dimension d_c
    d_q_lora: int = 48    # Compressed Q latent dimension d_c' (<= 0 disables Q compression)
    max_seq_len: int = 512
    rope_base: float = 10000.0


class MultiHeadLatentAttention(nn.Module):
    """
    DeepSeek-V2 Multi-Head Latent Attention (MLA, arXiv:2405.04434, Eqs. 9-19).

    Supports three mathematically equivalent forward paths on identical parameters:
      1. `forward_prefill(x)`: standard explicit decompression (compute-bound prefill).
      2. `forward_step_decompressed(x_t, kv_cache, pos)`: naive cache storing full K, V.
      3. `forward_step_absorbed(x_t, latent_cache, pos)`: exact inference-time matrix
         absorption storing ONLY (c_t^{KV}, k_t^R) of width (d_kv_lora + d_rope).
    """

    def __init__(self, cfg: MlaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_nope = cfg.d_nope
        self.d_rope = cfg.d_rope
        self.d_v = cfg.d_v
        self.d_kv_lora = cfg.d_kv_lora
        self.d_q_lora = cfg.d_q_lora
        self.scale = 1.0 / math.sqrt(cfg.d_nope + cfg.d_rope)

        std_in = 1.0 / math.sqrt(cfg.d_model)
        # Query path (with optional low-rank Q compression)
        if cfg.d_q_lora > 0:
            self.W_DQ = nn.Parameter(torch.randn(cfg.d_model, cfg.d_q_lora) * std_in)
            self.q_norm = RMSNorm(cfg.d_q_lora)
            q_in_dim = cfg.d_q_lora
        else:
            self.register_parameter("W_DQ", None)
            self.q_norm = None
            q_in_dim = cfg.d_model

        std_q = 1.0 / math.sqrt(q_in_dim)
        self.W_UQ = nn.Parameter(torch.randn(cfg.n_heads, q_in_dim, cfg.d_nope) * std_q)
        self.W_QR = nn.Parameter(torch.randn(cfg.n_heads, q_in_dim, cfg.d_rope) * std_q)

        # Shared KV low-rank compression + decoupled RoPE key
        self.W_DKV = nn.Parameter(torch.randn(cfg.d_model, cfg.d_kv_lora) * std_in)
        self.kv_norm = RMSNorm(cfg.d_kv_lora)
        std_kv = 1.0 / math.sqrt(cfg.d_kv_lora)
        self.W_UK = nn.Parameter(torch.randn(cfg.n_heads, cfg.d_kv_lora, cfg.d_nope) * std_kv)
        self.W_UV = nn.Parameter(torch.randn(cfg.n_heads, cfg.d_kv_lora, cfg.d_v) * std_kv)
        self.W_KR = nn.Parameter(torch.randn(cfg.d_model, cfg.d_rope) * std_in)

        self.W_O = nn.Parameter(
            torch.randn(cfg.n_heads, cfg.d_v, cfg.d_model)
            * (1.0 / math.sqrt(cfg.n_heads * cfg.d_v))
        )

        inv_f, _ = build_rope_frequencies(d_head=cfg.d_rope, base=cfg.rope_base)
        cos, sin = build_rope_cos_sin(cfg.max_seq_len, inv_f)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def kv_cache_elements_per_token(self, absorbed: bool = True) -> int:
        """
        Scalar elements cached per token per layer:
          - absorbed=True:  d_kv_lora + d_rope  (compressed latent c_t^{KV} + shared k_t^R)
          - absorbed=False: n_heads * (d_nope + d_rope + d_v) (naive decompressed K, V)
        """
        if absorbed:
            return self.d_kv_lora + self.d_rope
        return self.n_heads * (self.d_nope + self.d_rope + self.d_v)

    def _query_base(self, x: torch.Tensor) -> torch.Tensor:
        if self.W_DQ is not None and self.q_norm is not None:
            return self.q_norm(x @ self.W_DQ)
        return x

    def precompute_absorbed_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Offline matrix absorption (DeepSeek-V2 Sec. 2.1.2):
          - W_Q_abs[h]  = W_UQ[h] @ W_UK[h]^T  in R^{q_in_dim x d_kv_lora}
          - W_UVO[h]    = W_UV[h] @ W_O[h]     in R^{d_kv_lora x d_model}
        """
        W_Q_abs = torch.einsum("hid,hcd->hic", self.W_UQ, self.W_UK)
        W_UVO = torch.einsum("hcv,hvo->hco", self.W_UV, self.W_O)
        return W_Q_abs, W_UVO

    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0,
        return_latent_cache: bool = False,
        return_decompressed_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Standard explicit decompression forward pass (used for training & compute-bound prefill)."""
        bsz, seq_len, _ = x.shape
        c_q = self._query_base(x)
        q_nope = torch.einsum("btd,hdk->bhtk", c_q, self.W_UQ)
        q_rope = torch.einsum("btd,hdr->bhtr", c_q, self.W_QR)
        q_rope = apply_rope(q_rope, self.rope_cos, self.rope_sin, position_offset=position_offset)

        c_kv = self.kv_norm(x @ self.W_DKV)  # (B, T, d_kv_lora)
        k_nope = torch.einsum("btc,hck->bhtk", c_kv, self.W_UK)
        v_c = torch.einsum("btc,hcv->bhtv", c_kv, self.W_UV)
        k_rope_shared = apply_rope(
            (x @ self.W_KR).unsqueeze(1), self.rope_cos, self.rope_sin, position_offset=position_offset
        )  # (B, 1, T, d_rope)

        scores = (
            torch.einsum("bhsk,bhtk->bhst", q_nope, k_nope)
            + torch.einsum("bhsr,bhtr->bhst", q_rope, k_rope_shared)
        ) * self.scale

        if seq_len > 1:
            mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(mask.view(1, 1, seq_len, seq_len), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        z = torch.einsum("bhst,bhtv->bhsv", attn, v_c)
        out = torch.einsum("bhsv,hvd->bsd", z, self.W_O)

        cache: Optional[Dict[str, torch.Tensor]] = None
        if return_latent_cache or return_decompressed_cache:
            cache = {}
            if return_latent_cache:
                cache["c_kv"] = c_kv
                cache["k_rope"] = k_rope_shared.squeeze(1)  # (B, T, d_rope)
            if return_decompressed_cache:
                cache["k_nope"] = k_nope
                cache["k_rope_expanded"] = k_rope_shared.expand(bsz, self.n_heads, seq_len, self.d_rope).contiguous()
                cache["v_c"] = v_c
        return out, cache

    def forward_step_decompressed(
        self,
        x_t: torch.Tensor,
        kv_cache: Dict[str, torch.Tensor],
        position_offset: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Naive autoregressive decode step storing full decompressed K^C, K^R (expanded), V^C."""
        bsz, seq_len, _ = x_t.shape
        c_q = self._query_base(x_t)
        q_nope = torch.einsum("btd,hdk->bhtk", c_q, self.W_UQ)
        q_rope = apply_rope(
            torch.einsum("btd,hdr->bhtr", c_q, self.W_QR),
            self.rope_cos,
            self.rope_sin,
            position_offset=position_offset,
        )

        c_kv = self.kv_norm(x_t @ self.W_DKV)
        k_nope_new = torch.einsum("btc,hck->bhtk", c_kv, self.W_UK)
        v_new = torch.einsum("btc,hcv->bhtv", c_kv, self.W_UV)
        k_rope_new = apply_rope(
            (x_t @ self.W_KR).unsqueeze(1),
            self.rope_cos,
            self.rope_sin,
            position_offset=position_offset,
        ).expand(bsz, self.n_heads, seq_len, self.d_rope).contiguous()

        k_nope = torch.cat([kv_cache["k_nope"], k_nope_new], dim=2)
        k_rope_exp = torch.cat([kv_cache["k_rope_expanded"], k_rope_new], dim=2)
        v_c = torch.cat([kv_cache["v_c"], v_new], dim=2)

        scores = (
            torch.einsum("bhsk,bhtk->bhst", q_nope, k_nope)
            + torch.einsum("bhsr,bhtr->bhst", q_rope, k_rope_exp)
        ) * self.scale
        attn = F.softmax(scores, dim=-1)
        z = torch.einsum("bhst,bhtv->bhsv", attn, v_c)
        out = torch.einsum("bhsv,hvd->bsd", z, self.W_O)
        return out, {"k_nope": k_nope, "k_rope_expanded": k_rope_exp, "v_c": v_c}

    def forward_step_absorbed(
        self,
        x_t: torch.Tensor,
        latent_cache: Dict[str, torch.Tensor],
        position_offset: int,
        absorbed_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Exact inference-time Matrix Absorption decode step (DeepSeek-V2 Sec. 2.1.2):
          - Stores ONLY c_kv (B, T, d_kv_lora) and shared k_rope (B, T, d_rope).
          - Never materializes k_nope or v_c.
          - Absorbs W_UK into W_UQ and W_UV into W_O for bit-for-bit algebraic equivalence.
        """
        if absorbed_weights is None:
            W_Q_abs, W_UVO = self.precompute_absorbed_weights()
        else:
            W_Q_abs, W_UVO = absorbed_weights

        c_q = self._query_base(x_t)
        # Absorbed content query: q_abs = c_q @ (W_UQ @ W_UK^T) in R^{B x n_h x S x d_kv_lora}
        q_abs = torch.einsum("bsd,hdc->bhsc", c_q, W_Q_abs)
        q_rope = apply_rope(
            torch.einsum("bsd,hdr->bhsr", c_q, self.W_QR),
            self.rope_cos,
            self.rope_sin,
            position_offset=position_offset,
        )

        # Compress new token into shared latent cache
        c_kv_new = self.kv_norm(x_t @ self.W_DKV)  # (B, S, d_kv_lora)
        k_rope_new = apply_rope(
            x_t @ self.W_KR,
            self.rope_cos,
            self.rope_sin,
            position_offset=position_offset,
        )  # (B, S, d_rope)

        c_kv = torch.cat([latent_cache["c_kv"], c_kv_new], dim=1)       # (B, T_all, d_kv_lora)
        k_rope = torch.cat([latent_cache["k_rope"], k_rope_new], dim=1) # (B, T_all, d_rope)

        # Direct attention over compressed latent c_kv + shared k_rope
        scores = (
            torch.einsum("bhsc,btc->bhst", q_abs, c_kv)
            + torch.einsum("bhsr,btr->bhst", q_rope, k_rope)
        ) * self.scale
        attn = F.softmax(scores, dim=-1)

        # Weighted sum in compressed latent space u_h = sum_j alpha_{h,j} c_j^{KV}
        u_latent = torch.einsum("bhst,btc->bhsc", attn, c_kv)
        # Absorbed output projection: o_t = sum_h u_h @ (W_UV^h @ W_O^h)
        out = torch.einsum("bhsc,hco->bso", u_latent, W_UVO)
        return out, {"c_kv": c_kv, "k_rope": k_rope}
