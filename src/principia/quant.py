"""
From-scratch PyTorch quantization-aware training (STE QAT) & token-level distillation primitives:
  - Symmetric b-bit fake quantization with Straight-Through Estimator (per-tensor & groupwise)
  - Drop-in `QuantLinear` with optional `use_ste=False` Break-It control (zero-gradient round())
  - Exact token-level Forward KL, Reverse KL, and Jensen-Shannon distillation losses
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quantize_symmetric_ste(
    w: torch.Tensor,
    bits: int = 4,
    group_size: Optional[int] = None,
    use_ste: bool = True,
) -> torch.Tensor:
    """Symmetric b-bit fake quantization with Straight-Through Estimator (Bengio et al., 2013).

    When `use_ste=False`, executes genuine `torch.round()` without straight-through gradient bypass,
    reproducing dead-gradient zero updates during naive quantization-aware training.
    """
    q_max = float((1 << (bits - 1)) - 1)
    orig_shape = w.shape

    if group_size is None or group_size <= 0 or w.numel() % group_size != 0:
        flat = w.reshape(1, -1)
    else:
        flat = w.reshape(-1, group_size)

    scale = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / q_max
    if use_ste:
        # Forward: exact quantized value; Backward: identity d(w_q)/d(w) = 1 (clamped inside grid)
        q_int = torch.round(flat / scale).clamp(-q_max, q_max)
        w_q = q_int * scale
        out = flat + (w_q - flat).detach()
    else:
        # Break-It control: real torch.round() has zero derivative almost everywhere!
        q_int = torch.round(flat / scale.detach()).clamp(-q_max, q_max)
        out = q_int * scale.detach()

    return out.reshape(orig_shape)


class QuantLinear(nn.Module):
    """Drop-in Linear layer supporting FP32, PTQ, STE QAT, and No-STE Break-It modes."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        bits: int = 4,
        group_size: Optional[int] = None,
        quant_enabled: bool = True,
        use_ste: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.quant_enabled = quant_enabled
        self.use_ste = use_ste
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=5.0 ** 0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    @classmethod
    def from_linear(
        cls,
        lin: nn.Linear,
        bits: int = 4,
        group_size: Optional[int] = None,
        quant_enabled: bool = True,
        use_ste: bool = True,
    ) -> "QuantLinear":
        ql = cls(
            lin.in_features,
            lin.out_features,
            bias=(lin.bias is not None),
            bits=bits,
            group_size=group_size,
            quant_enabled=quant_enabled,
            use_ste=use_ste,
        )
        with torch.no_grad():
            ql.weight.copy_(lin.weight)
            if lin.bias is not None and ql.bias is not None:
                ql.bias.copy_(lin.bias)
        return ql

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (
            fake_quantize_symmetric_ste(self.weight, bits=self.bits, group_size=self.group_size, use_ste=self.use_ste)
            if self.quant_enabled
            else self.weight
        )
        return F.linear(x, w, self.bias)


def replace_linears_with_quant(
    module: nn.Module,
    bits: int = 4,
    group_size: Optional[int] = None,
    use_ste: bool = True,
    skip_names: tuple = ("lm_head",),
) -> nn.Module:
    """Recursively replace nn.Linear layers (except `skip_names`) with QuantLinear in place."""
    for name, child in list(module.named_children()):
        if name in skip_names:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, QuantLinear.from_linear(child, bits=bits, group_size=group_size, use_ste=use_ste))
        else:
            replace_linears_with_quant(child, bits=bits, group_size=group_size, use_ste=use_ste, skip_names=skip_names)
    return module


def token_kl_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mode: str = "reverse_kl",
    temperature: float = 1.0,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact token-level Forward KL, Reverse KL, or JSD distillation loss.

    Args:
        student_logits: `[..., V]` differentiable student logits.
        teacher_logits: `[..., V]` detached teacher logits.
        mode: `'forward_kl'` = KL(P_T || Q_S) [mode-covering];
              `'reverse_kl'` = KL(Q_S || P_T) [mode-seeking, GKD / MiniLLM / OPD];
              `'jsd'`        = 0.5 KL(P_T || M) + 0.5 KL(Q_S || M).
    """
    t = float(temperature)
    lp_s = F.log_softmax(student_logits / t, dim=-1)
    lp_t = F.log_softmax(teacher_logits.detach() / t, dim=-1)
    p_s = lp_s.exp()
    p_t = lp_t.exp()

    if mode == "forward_kl":
        kl = (p_t * (lp_t - lp_s)).sum(dim=-1)
    elif mode == "reverse_kl":
        kl = (p_s * (lp_s - lp_t)).sum(dim=-1)
    elif mode == "jsd":
        m = (0.5 * (p_t + p_s)).clamp(min=1e-12)
        lm = torch.log(m)
        kl = 0.5 * (p_t * (lp_t - lm)).sum(dim=-1) + 0.5 * (p_s * (lp_s - lm)).sum(dim=-1)
    else:
        raise ValueError(f"Unknown distill mode '{mode}'.")

    kl = kl * (t * t)
    if mask is not None:
        return (kl * mask).sum() / mask.sum().clamp(min=1.0)
    return kl.mean()
