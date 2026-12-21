"""
From-scratch Maximal Update Parameterization (muP) vs Standard Parameterization (SP)
primitives following Yang et al. (ICML 2022, Tensor Programs V, arXiv:2203.03466, Table 3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MuPMLPConfig:
    d_in: int = 32
    d_out: int = 16
    width: int = 64
    base_width: int = 64
    n_hidden: int = 2
    param_mode: str = "mup"  # "sp" | "mup"
    init_std: float = 0.5


class MuPMLP(nn.Module):
    """
    Clean multi-layer perceptron supporting exact SP vs muP initialization and
    per-layer Adam learning-rate scaling (Yang et al., 2022, Table 3):
      - Input layer (d_in -> width):
          SP:  init ~ 1/sqrt(d_in),  lr = base_lr
          muP: init ~ 1/sqrt(d_in),  lr = base_lr
      - Hidden layers (width -> width):
          SP:  init ~ 1/sqrt(width), lr = base_lr
          muP: init ~ 1/sqrt(width), lr = base_lr / m   (m = width / base_width)
      - Readout layer (width -> d_out):
          SP:  init ~ 1/sqrt(width), lr = base_lr
          muP: init ~ 1/width (or 0), lr = base_lr / m
    """

    def __init__(self, cfg: MuPMLPConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.width_mult = float(cfg.width) / float(cfg.base_width)
        self.in_layer = nn.Linear(cfg.d_in, cfg.width, bias=False)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(cfg.width, cfg.width, bias=False) for _ in range(cfg.n_hidden)]
        )
        self.out_layer = nn.Linear(cfg.width, cfg.d_out, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        cfg = self.cfg
        s0 = cfg.init_std
        with torch.no_grad():
            # Input layer: O(1) pre-activations independent of width
            nn.init.normal_(self.in_layer.weight, mean=0.0, std=s0 / math.sqrt(cfg.d_in))
            # Hidden layers: std = s0 / sqrt(width) in both SP and muP (fan-in scaling)
            for layer in self.hidden_layers:
                nn.init.normal_(layer.weight, mean=0.0, std=s0 / math.sqrt(cfg.width))
            # Readout layer: SP uses 1/sqrt(width); muP uses 1/width (= (1/sqrt(base_width)) / m)
            if cfg.param_mode == "mup":
                nn.init.normal_(
                    self.out_layer.weight,
                    mean=0.0,
                    std=(s0 / math.sqrt(cfg.base_width)) / self.width_mult,
                )
            elif cfg.param_mode == "sp":
                nn.init.normal_(self.out_layer.weight, mean=0.0, std=s0 / math.sqrt(cfg.width))
            else:
                raise ValueError(f"Unknown param_mode: {cfg.param_mode}")

    def optimizer_param_groups(self, base_lr: float, weight_decay: float = 0.0) -> List[Dict[str, object]]:
        """
        Return Adam/AdamW parameter groups implementing exact SP vs muP learning rate scaling.
        """
        if self.cfg.param_mode == "sp":
            return [{"params": list(self.parameters()), "lr": base_lr, "weight_decay": weight_decay}]
        # muP under Adam: input layer keeps base_lr; hidden & readout scale by 1 / width_mult
        m = self.width_mult
        hidden_and_out = list(self.hidden_layers.parameters()) + list(self.out_layer.parameters())
        return [
            {"params": list(self.in_layer.parameters()), "lr": base_lr, "weight_decay": weight_decay},
            {"params": hidden_and_out, "lr": base_lr / m, "weight_decay": weight_decay},
        ]

    def forward_with_acts(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        acts: Dict[str, torch.Tensor] = {}
        h = F.relu(self.in_layer(x))
        acts["h0_in"] = h
        for idx, layer in enumerate(self.hidden_layers):
            h = F.relu(layer(h))
            acts[f"h{idx + 1}_hid"] = h
        logits = self.out_layer(h)
        acts["out_logits"] = logits
        return logits, acts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_acts(x)
        return logits


def run_mup_coordinate_check(
    widths: Tuple[int, ...],
    param_mode: str,
    base_lr: float,
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
    n_steps: int = 5,
    base_width: int = 64,
    seed: int = 42,
) -> Dict[int, Dict[str, float]]:
    """
    Replicate Yang et al. (2022) Coordinate Check (Fig. 8):
    Measure mean absolute activation magnitude |h_l| and cumulative feature update |h_l(t) - h_l(0)|
    after `n_steps` of Adam across widths. Under muP, both remain Theta(1) across widths;
    under SP, feature updates and output logits explode linearly with width!
    """
    results: Dict[int, Dict[str, float]] = {}
    d_in = x_probe.shape[-1]
    d_out = int(y_probe.max().item()) + 1
    for w in widths:
        torch.manual_seed(seed)
        cfg = MuPMLPConfig(d_in=d_in, d_out=d_out, width=w, base_width=base_width, n_hidden=2, param_mode=param_mode)
        model = MuPMLP(cfg)
        opt = torch.optim.Adam(model.optimizer_param_groups(base_lr=base_lr))

        with torch.no_grad():
            _, acts0 = model.forward_with_acts(x_probe)
            acts0_det = {k: v.detach().clone() for k, v in acts0.items()}

        for _ in range(n_steps):
            logits = model(x_probe)
            loss = F.cross_entropy(logits, y_probe)
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            _, acts_t = model.forward_with_acts(x_probe)
            row: Dict[str, float] = {}
            for k in ("h0_in", "h1_hid", "h2_hid", "out_logits"):
                row[f"abs_{k}"] = float(acts_t[k].abs().mean().item())
                row[f"delta_{k}"] = float((acts_t[k] - acts0_det[k]).abs().mean().item())
            results[w] = row
    return results
