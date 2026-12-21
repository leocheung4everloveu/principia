"""
From-scratch pretraining optimization and stabilization primitives:
  - HybridMuonAdamW: Jordan (2024) Muon polar orthogonalization for 2D hidden weights
    with Moonlight (Liu et al., 2025) rectangular update-RMS matching (0.2 * sqrt(max(A, B)))
    and decoupled weight decay, paired with AdamW for embeddings, LM head, and 1D norms.
  - MicroPretrainLM: From-scratch causal Transformer LM with RoPE, SwiGLU, and toggleable
    per-head QK-Norm (Dehghani et al., 2023) plus attention-logit telemetry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from principia.attention import RMSNorm
from principia.circuits import apply_rope, build_rope_cos_sin, build_rope_frequencies


def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    5-step quintic Newton-Schulz polar orthogonalization (Jordan, 2024):
        X <- a X + b (X X^T) X + c (X X^T)^2 X
    Computed in FP32 for CPU portability (no GPU bfloat16 requirement).
    """
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.t()
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(dtype=G.dtype)


class HybridMuonAdamW(torch.optim.Optimizer):
    """
    Hybrid Muon + AdamW optimizer (Jordan, 2024; Moonlight / Liu et al., 2025).

    Each param group must set `use_muon: bool`:
      - `use_muon=True` (2D hidden matrices): Nesterov momentum -> 5-step Newton-Schulz
        orthogonalization -> Moonlight RMS scaling `rms_match * sqrt(max(A, B))` ->
        decoupled weight decay.
      - `use_muon=False` (embeddings, LM head, 1D norms/biases): standard decoupled AdamW.
    """

    def __init__(
        self,
        param_groups: List[Dict[str, object]],
        lr: float = 1e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms_match: float = 0.2,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            rms_match=rms_match,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            use_muon = bool(group["use_muon"])

            if use_muon:
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                rms_match = float(group["rms_match"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    u = g.add(buf, alpha=mom) if nesterov else buf

                    if p.ndim == 2:
                        orth = newton_schulz_orthogonalize(u, steps=ns_steps)
                        # Moonlight (2025) rectangular RMS matching: RMS(orth) ~ 1/sqrt(max(A, B))
                        scale = rms_match * math.sqrt(float(max(p.shape[0], p.shape[1])))
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(orth, alpha=-lr * scale)
                    else:
                        # Fallback for non-2D tensors if accidentally placed in a Muon group
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(u, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m, denom, value=-step_size)
        return loss


def build_muon_param_groups(
    model: nn.Module,
    lr_muon: float,
    lr_adamw: float,
    weight_decay: float = 1e-2,
    apply_muon_to_all_2d: bool = False,
) -> List[Dict[str, object]]:
    """
    Partition model parameters into Muon (2D hidden matrices) and AdamW (embeddings,
    LM head, 1D norms/biases). Setting `apply_muon_to_all_2d=True` enables the
    intentional Break-It control applying Muon to embeddings & LM head too.
    """
    muon_params: List[nn.Parameter] = []
    adamw_params: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_emb_or_head = ("embed" in name) or ("lm_head" in name)
        if p.ndim == 2 and (apply_muon_to_all_2d or not is_emb_or_head):
            muon_params.append(p)
        else:
            adamw_params.append(p)
    groups: List[Dict[str, object]] = []
    if muon_params:
        groups.append({"params": muon_params, "use_muon": True, "lr": lr_muon, "weight_decay": weight_decay})
    if adamw_params:
        groups.append({"params": adamw_params, "use_muon": False, "lr": lr_adamw, "weight_decay": weight_decay})
    return groups


@dataclass
class MicroLMConfig:
    vocab_size: int = 64
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    max_seq_len: int = 64
    mlp_ratio: int = 2
    use_qk_norm: bool = True
    rope_base: float = 10000.0


class QKNormCausalAttention(nn.Module):
    """From-scratch causal MHA with RoPE, optional per-head QK-Norm, and logit telemetry."""

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, use_qk_norm: bool = True, rope_base: float = 10000.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.use_qk_norm = use_qk_norm

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        if use_qk_norm:
            self.q_norm: Optional[nn.Module] = RMSNorm(self.d_head)
            self.k_norm: Optional[nn.Module] = RMSNorm(self.d_head)
        else:
            self.q_norm = None
            self.k_norm = None

        inv_f, _ = build_rope_frequencies(d_head=self.d_head, base=rope_base)
        cos, sin = build_rope_cos_sin(max_seq_len, inv_f)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)
        self.last_max_attn_logit: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        if self.use_qk_norm and self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)

        scores = torch.einsum("bhsk,bhtk->bhst", q, k) * self.scale
        mask = self.causal_mask[:seq_len, :seq_len]
        # Track max absolute valid (causal) attention logit for stability telemetry
        valid_scores = scores.detach().masked_fill(mask.view(1, 1, seq_len, seq_len), 0.0)
        self.last_max_attn_logit = float(valid_scores.abs().max().item())

        scores = scores.masked_fill(mask.view(1, 1, seq_len, seq_len), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        z = torch.einsum("bhst,bhtv->bhsv", attn, v)
        out = z.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.wo(out)


class MicroPretrainBlock(nn.Module):
    def __init__(self, cfg: MicroLMConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = QKNormCausalAttention(
            cfg.d_model, cfg.n_heads, cfg.max_seq_len, use_qk_norm=cfg.use_qk_norm, rope_base=cfg.rope_base
        )
        self.norm2 = RMSNorm(cfg.d_model)
        hidden = cfg.d_model * cfg.mlp_ratio
        self.w_gate = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        h = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x


class MicroPretrainLM(nn.Module):
    """From-scratch causal Transformer LM with RoPE, SwiGLU, and optional per-head QK-Norm."""

    def __init__(self, cfg: MicroLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([MicroPretrainBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def max_attn_logit(self) -> float:
        return max(blk.attn.last_max_attn_logit for blk in self.blocks)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm_f(x))
