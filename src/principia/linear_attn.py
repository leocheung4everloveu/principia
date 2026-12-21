"""
From-scratch Linear Attention, DeltaNet, and Gated DeltaNet primitives:
  - Additive Linear Attention (Katharopoulos et al., ICML 2020)
  - DeltaNet with Householder/Delta-Rule erasure-write & exact chunkwise WY parallel
    formulation (Schlag et al., 2021; Yang et al., NeurIPS 2024, arXiv:2406.06484)
  - Gated DeltaNet with data-dependent state decay (Yang et al., ICLR 2025, arXiv:2412.06464)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LinearAttnConfig:
    d_model: int = 64
    n_heads: int = 4
    d_head: int = 16
    mode: str = "gated_deltanet"  # "linear" | "deltanet" | "gated_deltanet"
    normalize_qk: bool = True
    use_short_conv: bool = False  # Causal depthwise ShortConv1d (Yang et al., 2024/2025)
    conv_kernel_size: int = 2
    chunk_size: int = 16
    eps: float = 1e-6


def deltanet_recurrent_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    return_state_norms: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Exact sequential recurrent DeltaNet / Gated DeltaNet scan (O(1) decode state):
        S_t = alpha_t * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
        o_t = S_t q_t
    Shapes:
        q, k: (B, H, T, d_k)
        v:    (B, H, T, d_v)
        beta: (B, H, T)       (write step size; in (0, 2) for contractive stability)
        alpha: Optional (B, H, T) (state retention gate in (0, 1]; None -> 1.0)
    Returns:
        (out: (B, H, T, d_v), final_state: (B, H, d_v, d_k), optional state_norms: (T,))
    """
    bsz, n_heads, seq_len, d_k = q.shape
    d_v = v.shape[-1]
    if initial_state is None:
        S = torch.zeros(bsz, n_heads, d_v, d_k, device=q.device, dtype=q.dtype)
    else:
        S = initial_state.clone()

    outs = []
    norms = []
    for t in range(seq_len):
        q_t = q[:, :, t, :]      # (B, H, d_k)
        k_t = k[:, :, t, :]      # (B, H, d_k)
        v_t = v[:, :, t, :]      # (B, H, d_v)
        b_t = beta[:, :, t].unsqueeze(-1)  # (B, H, 1)

        if alpha is not None:
            a_t = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            S = S * a_t

        # Retrieve current prediction S_{t-1} k_t, compute error, rank-1 delta update
        v_pred = torch.einsum("bhvk,bhk->bhv", S, k_t)
        delta_v = b_t * (v_t - v_pred)  # (B, H, d_v)
        S = S + torch.einsum("bhv,bhk->bhvk", delta_v, k_t)

        o_t = torch.einsum("bhvk,bhk->bhv", S, q_t)
        outs.append(o_t)
        if return_state_norms:
            norms.append(S.detach().norm(dim=(-2, -1)).mean())

    out = torch.stack(outs, dim=2)  # (B, H, T, d_v)
    norm_t = torch.stack(norms, dim=0) if return_state_norms else None
    return out, S, norm_t


def deltanet_chunkwise_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    chunk_size: int = 16,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact chunkwise parallel WY representation of DeltaNet & Gated DeltaNet
    (Yang et al., NeurIPS 2024, Sec. 3.1; Yang et al., ICLR 2025, Sec. 3.2).

    Algebraically identical to `deltanet_recurrent_scan` up to FP32 rounding (~1e-6),
    converting intra-chunk sequential dependencies into batched triangular solves + GEMMs.
    """
    bsz, n_heads, seq_len, d_k = q.shape
    d_v = v.shape[-1]
    pad = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad > 0:
        q_p = F.pad(q, (0, 0, 0, pad))
        k_p = F.pad(k, (0, 0, 0, pad))
        v_p = F.pad(v, (0, 0, 0, pad))
        b_p = F.pad(beta, (0, pad))
        a_p = F.pad(alpha, (0, pad), value=1.0) if alpha is not None else None
    else:
        q_p, k_p, v_p, b_p, a_p = q, k, v, beta, alpha

    total_len = q_p.shape[2]
    n_chunks = total_len // chunk_size
    C = chunk_size

    q_c = q_p.view(bsz, n_heads, n_chunks, C, d_k)
    k_c = k_p.view(bsz, n_heads, n_chunks, C, d_k)
    v_c = v_p.view(bsz, n_heads, n_chunks, C, d_v)
    b_c = b_p.view(bsz, n_heads, n_chunks, C)
    if a_p is not None:
        a_c = a_p.view(bsz, n_heads, n_chunks, C)
        # Cumulative log-decay inside each chunk: log_gamma[t] = sum_{j=0..t} log(alpha_j)
        log_a = torch.log(a_c.clamp(min=1e-6))
        g_cum = torch.cumsum(log_a, dim=-1)  # (B, H, N_c, C)
    else:
        g_cum = torch.zeros(bsz, n_heads, n_chunks, C, device=q.device, dtype=q.dtype)

    # Pairwise decay ratio D[i, j] = exp(g_cum[i] - g_cum[j]) for i >= j
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
    eye = torch.eye(C, device=q.device, dtype=q.dtype).view(1, 1, 1, C, C)

    diff_g = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # (B, H, N_c, C, C)
    decay_lower = torch.exp(diff_g.masked_fill(~tril_incl, -1e9)) * tril_incl.to(q.dtype)

    # Strictly lower-triangular matrix A[i, j] = beta_i * exp(g_i - g_j) * <k_i, k_j> for i > j
    kk = torch.einsum("bhncd,bhnjd->bhncj", k_c, k_c)  # (B, H, N_c, C, C)
    A = (b_c.unsqueeze(-1) * decay_lower * kk).masked_fill(~tril_strict, 0.0)

    # Solve lower-triangular UT system (I + A) * T = diag(beta)
    # Using exact lower-triangular solve_triangular
    rhs_u = b_c.unsqueeze(-1) * v_c  # (B, H, N_c, C, d_v)
    # For W: scale k_j by exp(g_j) so W * S_0^T applies the exact incoming chunk decay!
    exp_g = torch.exp(g_cum)  # (B, H, N_c, C)
    rhs_w = (b_c * exp_g).unsqueeze(-1) * k_c  # (B, H, N_c, C, d_k)

    M = eye + A  # unit lower-triangular
    U = torch.linalg.solve_triangular(M, rhs_u, upper=False, unitriangular=True)
    W = torch.linalg.solve_triangular(M, rhs_w, upper=False, unitriangular=True)

    # Sequential sweep strictly across chunks (n_chunks << seq_len) with parallel intra-chunk GEMMs!
    if initial_state is None:
        S = torch.zeros(bsz, n_heads, d_v, d_k, device=q.device, dtype=q.dtype)
    else:
        S = initial_state.clone()

    out_chunks = []
    for ch in range(n_chunks):
        q_i = q_c[:, :, ch]          # (B, H, C, d_k)
        k_i = k_c[:, :, ch]          # (B, H, C, d_k)
        U_i = U[:, :, ch]            # (B, H, C, d_v)
        W_i = W[:, :, ch]            # (B, H, C, d_k)
        g_i = g_cum[:, :, ch]        # (B, H, C)
        dec_i = decay_lower[:, :, ch]  # (B, H, C, C)

        # Effective pseudo-values corrected by incoming state S: U_tilde = U_i - W_i @ S^T
        U_tilde = U_i - torch.einsum("bhcd,bhvd->bhcv", W_i, S)  # (B, H, C, d_v)

        # Output = inter-chunk (decayed Q S^T) + intra-chunk (decayed causal Q K^T @ U_tilde)
        q_dec = q_i * torch.exp(g_i).unsqueeze(-1)
        o_inter = torch.einsum("bhcd,bhvd->bhcv", q_dec, S)
        qk_intra = torch.einsum("bhcd,bhjd->bhcj", q_i, k_i) * dec_i
        o_intra = torch.einsum("bhcj,bhjv->bhcv", qk_intra, U_tilde)
        out_chunks.append(o_inter + o_intra)

        # End-of-chunk state update: S_next = exp(g_last) * S + sum_j exp(g_last - g_j) * U_tilde_j k_j^T
        g_last = g_i[:, :, -1:]  # (B, H, 1)
        tail_decay = torch.exp(g_last - g_i)  # (B, H, C)
        S = S * torch.exp(g_last).unsqueeze(-1) + torch.einsum(
            "bhcv,bhcd->bhvd", U_tilde * tail_decay.unsqueeze(-1), k_i
        )

    out_full = torch.cat(out_chunks, dim=2)  # (B, H, total_len, d_v)
    return out_full[:, :, :seq_len, :], S


class DeltaNetAttention(nn.Module):
    """
    Unified from-scratch Linear Attention / DeltaNet / Gated DeltaNet block with O(1)
    recurrent decode state S in R^{n_heads x d_head x d_head}.
    """

    def __init__(self, cfg: LinearAttnConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.mode = cfg.mode
        self.normalize_qk = cfg.normalize_qk
        self.eps = cfg.eps

        std = 1.0 / math.sqrt(cfg.d_model)
        self.W_Q = nn.Parameter(torch.randn(cfg.n_heads, cfg.d_model, cfg.d_head) * std)
        self.W_K = nn.Parameter(torch.randn(cfg.n_heads, cfg.d_model, cfg.d_head) * std)
        self.W_V = nn.Parameter(torch.randn(cfg.n_heads, cfg.d_model, cfg.d_head) * std)
        self.W_O = nn.Parameter(
            torch.randn(cfg.n_heads, cfg.d_head, cfg.d_model)
            * (1.0 / math.sqrt(cfg.n_heads * cfg.d_head))
        )

        # Optional causal depthwise ShortConv1d on Q, K, V (Yang et al., 2024/2025 Fig. 1)
        self.use_short_conv = cfg.use_short_conv
        self.conv_k = cfg.conv_kernel_size
        if cfg.use_short_conv:
            proj_dim = cfg.n_heads * cfg.d_head
            self.q_conv = nn.Conv1d(proj_dim, proj_dim, kernel_size=cfg.conv_kernel_size, groups=proj_dim, bias=True)
            self.k_conv = nn.Conv1d(proj_dim, proj_dim, kernel_size=cfg.conv_kernel_size, groups=proj_dim, bias=True)
            self.v_conv = nn.Conv1d(proj_dim, proj_dim, kernel_size=cfg.conv_kernel_size, groups=proj_dim, bias=True)
        else:
            self.q_conv = None
            self.k_conv = None
            self.v_conv = None

        # Data-dependent write rate beta_t in (0, 1) (DeltaNet / Gated DeltaNet)
        if cfg.mode in ("deltanet", "gated_deltanet"):
            self.W_beta = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
            nn.init.zeros_(self.W_beta.bias)
        else:
            self.W_beta = None

        # Data-dependent state retention gate alpha_t in (0, 1) (Gated DeltaNet)
        if cfg.mode == "gated_deltanet":
            self.W_alpha = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
            # Initialize retention bias slightly positive (~0.92 retention) for smooth gradient flow
            nn.init.constant_(self.W_alpha.bias, 2.4)
        else:
            self.W_alpha = None

    def state_elements_per_layer(self) -> int:
        """Constant O(1) recurrent state size per layer (independent of sequence length L)."""
        return self.n_heads * self.d_head * self.d_head

    def _apply_causal_conv(self, t: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        # t: (B, H, T, d_head) -> (B, H*d_head, T) with left causal padding
        bsz, n_h, seq_l, d_h = t.shape
        x_c = t.transpose(1, 2).reshape(bsz, seq_l, n_h * d_h).transpose(1, 2)
        x_pad = F.pad(x_c, (self.conv_k - 1, 0))
        y = F.silu(conv(x_pad))
        return y.transpose(1, 2).reshape(bsz, seq_l, n_h, d_h).transpose(1, 2)

    def _project_qkv(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        q = torch.einsum("bsd,hdk->bhsk", x, self.W_Q)
        k = torch.einsum("bsd,hdk->bhsk", x, self.W_K)
        v = torch.einsum("bsd,hdk->bhsk", x, self.W_V)
        if self.use_short_conv:
            assert self.q_conv is not None and self.k_conv is not None and self.v_conv is not None
            q = self._apply_causal_conv(q, self.q_conv)
            k = self._apply_causal_conv(k, self.k_conv)
            v = self._apply_causal_conv(v, self.v_conv)
        if self.normalize_qk:
            q = F.normalize(q, p=2, dim=-1, eps=self.eps)
            k = F.normalize(k, p=2, dim=-1, eps=self.eps)

        beta = torch.sigmoid(self.W_beta(x)).transpose(1, 2) if self.W_beta is not None else None
        alpha = torch.sigmoid(self.W_alpha(x)).transpose(1, 2) if self.W_alpha is not None else None
        return q, k, v, beta, alpha

    def forward(
        self,
        x: torch.Tensor,
        use_chunkwise: bool = True,
        initial_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        q, k, v, beta, alpha = self._project_qkv(x)
        bsz, n_heads, seq_len, d_k = q.shape

        if self.mode == "linear":
            # Additive Linear Attention (Katharopoulos et al., 2020): S_t = S_{t-1} + v_t k_t^T
            # Exact causal parallel form when initial_state is None: O = (lower(Q K^T)) V
            if initial_state is None and not return_state:
                scores = torch.einsum("bhsk,bhtk->bhst", q, k)
                mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=1)
                scores = scores.masked_fill(mask.view(1, 1, seq_len, seq_len), 0.0)
                z = torch.einsum("bhst,bhtv->bhsv", scores, v)
                S = None
            else:
                S = (
                    torch.zeros(bsz, n_heads, d_k, d_k, device=x.device, dtype=x.dtype)
                    if initial_state is None
                    else initial_state.clone()
                )
                outs = []
                for t in range(seq_len):
                    S = S + torch.einsum("bhv,bhk->bhvk", v[:, :, t], k[:, :, t])
                    outs.append(torch.einsum("bhvk,bhk->bhv", S, q[:, :, t]))
                z = torch.stack(outs, dim=2)
        else:
            assert beta is not None
            if use_chunkwise and seq_len >= 4:
                z, S = deltanet_chunkwise_wy(
                    q, k, v, beta=beta, alpha=alpha, chunk_size=self.cfg.chunk_size, initial_state=initial_state
                )
            else:
                z, S, _ = deltanet_recurrent_scan(q, k, v, beta=beta, alpha=alpha, initial_state=initial_state)

        out = torch.einsum("bhsv,hvd->bsd", z, self.W_O)
        return out, (S if return_state else None)
