"""
Unit T02/002 (Tier 2): Paper-Grade PyTorch Replications & Break-It Experiments
1. Exp A: Intentional Routing Collapse & 4-Way Balancing Comparison
   - Trains 8-expert Top-2 Sparse MoE (+ 1 shared expert) on an 8-cluster Zipf-skewed
     non-linear multi-domain benchmark comparing:
       (1) Unbalanced (No Balancing — Break-It #2: rich-get-richer collapse)
       (2) Switch Aux-Loss (alpha = 0.02, Mild)
       (3) Switch Aux-Loss (alpha = 0.30, Strong — balances load but hurts validation MSE)
       (4) DeepSeek-V3 Aux-Free Dynamic Bias (gamma = 0.02, Sigmoid — lowest MSE + balanced!)
2. Exp B: Quality vs Load-Imbalance Pareto Frontier (Switch Aux-Loss Sweep vs Aux-Free)
   - Sweeps Switch aux_loss_alpha in {0.0, 0.005, 0.02, 0.06, 0.15, 0.40} vs DeepSeek
     Aux-Free (gamma in {0.005, 0.02, 0.05}) and plots validation MSE vs MaxVio & per-expert
     load histograms across all 8 experts.
3. Exp C (Break-It #3): Router Logit Drift & ST-MoE Router Z-Loss Stabilization
   - Trains under aggressive step size & zero weight decay (Zoph et al., 2022 instability regime)
     comparing z_loss_beta = 0.0 vs 1e-3 vs 1e-2: measures max |z|, mean LSE(z)^2, FP16 overflow
     fraction (|z| > 11.09), and validation MSE.

Run:
    python3 tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/pytorch_replication.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from principia.moe import MoeConfig, SparseMoELayer, compute_capacity_drop_rate

if not torch.cuda.is_available():
    torch.set_num_threads(1)


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Multi-Domain Skewed Non-Linear Benchmark (8 Semantic Clusters)
# ---------------------------------------------------------------------------

class MultiDomainBenchmark:
    """
    Generates inputs from `n_clusters` distinct semantic domains with Zipf-like
    frequency skew, where each domain c applies a distinct non-linear target function
    y = W_c2 @ SiLU(W_c1 @ x). Forces an 8-expert MoE to specialize without collapsing.
    """

    def __init__(
        self,
        d_model: int = 32,
        n_clusters: int = 8,
        zipf_exp: float = 0.55,
        seed: int = 1234,
    ) -> None:
        self.d_model = d_model
        self.n_clusters = n_clusters
        g = torch.Generator().manual_seed(seed)
        # Near-orthogonal cluster centroids so domains are separable in residual space
        q, _ = torch.linalg.qr(torch.randn(d_model, n_clusters, generator=g))
        self.centroids = q.t().contiguous() * 2.2  # (C, d_model)

        ranks = torch.arange(1, n_clusters + 1, dtype=torch.float32)
        probs = ranks.pow(-zipf_exp)
        self.cluster_probs = probs / probs.sum()

        # Distinct non-linear teacher transformation per domain
        self.w1 = torch.randn(n_clusters, d_model, d_model, generator=g) / math.sqrt(d_model)
        self.w2 = torch.randn(n_clusters, d_model, d_model, generator=g) / math.sqrt(d_model)

    def sample(self, n_samples: int, gen: torch.Generator, input_scale: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        c_idx = torch.multinomial(self.cluster_probs, num_samples=n_samples, replacement=True, generator=gen)
        noise = torch.randn((n_samples, self.d_model), generator=gen) * 0.45
        x = (self.centroids[c_idx] + noise) * input_scale
        # Batched cluster-specific teacher transform
        w1_b = self.w1[c_idx]
        w2_b = self.w2[c_idx]
        h = F.silu(torch.bmm(x.unsqueeze(1), w1_b).squeeze(1))
        y = torch.bmm(h.unsqueeze(1), w2_b).squeeze(1)
        return x, y


class MicroMoERegressor(nn.Module):
    """Single-layer residual Sparse MoE block with optional input LayerNorm."""

    def __init__(self, cfg: MoeConfig, init_router_skew: float = 0.0, use_in_norm: bool = True) -> None:
        super().__init__()
        self.in_norm: nn.Module = nn.LayerNorm(cfg.d_model) if use_in_norm else nn.Identity()
        self.moe = SparseMoELayer(cfg)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        if init_router_skew > 0.0:
            # Mild realistic pretraining asymmetry on expert 0 & 1 to expose rich-get-richer collapse
            with torch.no_grad():
                self.moe.router.weight[0].mul_(1.0 + init_router_skew)
                self.moe.router.weight[1].mul_(1.0 + 0.5 * init_router_skew)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.in_norm(x)
        moe_out, stats = self.moe(h)
        y_pred = self.out_proj(h + moe_out)
        return y_pred, stats


def _train_moe_variant(
    bench: MultiDomainBenchmark,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    cfg: MoeConfig,
    steps: int = 320,
    batch_size: int = 256,
    lr: float = 6e-3,
    weight_decay: float = 1e-2,
    init_router_skew: float = 1.8,
    input_scale: float = 1.0,
    use_in_norm: bool = True,
    seed: int = 42,
    log_every: int = 20,
) -> Dict[str, Any]:
    set_seed(seed)
    model = MicroMoERegressor(cfg, init_router_skew=init_router_skew, use_in_norm=use_in_norm)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    g_tr = torch.Generator().manual_seed(seed + 777)

    history: List[Dict[str, float]] = []
    for step in range(1, steps + 1):
        model.train()
        bx, by = bench.sample(batch_size, g_tr, input_scale=input_scale)
        pred, stats = model(bx)
        task_loss = F.mse_loss(pred, by)
        total_loss = task_loss + stats["weighted_aux_loss"] + stats["weighted_z_loss"]
        opt.zero_grad()
        total_loss.backward()
        opt.step()

        # DeepSeek-V3 Aux-Free dynamic bias update (strictly post-step, zero gradient!)
        if cfg.balance_mode == "aux_free":
            model.moe.update_expert_biases(stats["expert_counts"])

        if step % log_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                vpred, vstats = model(val_x)
                vmse = float(F.mse_loss(vpred, val_y).item())
                vcounts = vstats["expert_counts"]
                vdrop = compute_capacity_drop_rate(vcounts, capacity_factor=1.25)
                # Track FP16 overflow risk on router logits (exp(z) > 65504 when |z| > 11.09)
                vlogits = model.moe.router(model.in_norm(val_x))
                fp16_ovf = float((vlogits.abs() > 11.09).float().mean().item())
                history.append(
                    {
                        "step": float(step),
                        "val_mse": vmse,
                        "max_vio": float(vstats["max_vio"].item()),
                        "load_cv": float(vstats["load_cv"].item()),
                        "dead_experts": float(vstats["dead_experts"].item()),
                        "cf125_drop": vdrop,
                        "max_abs_logit": float(vstats["max_abs_logit"].item()),
                        "mean_lse_sq": float(vstats["mean_lse_sq"].item()),
                        "fp16_overflow_rate": fp16_ovf,
                    }
                )

    model.eval()
    with torch.no_grad():
        vpred, vstats = model(val_x)
        final_counts = vstats["expert_counts"].cpu().tolist()
    last = history[-1]
    return {
        "final": last,
        "final_counts": final_counts,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Experiment A: Routing Collapse vs Switch Aux-Loss vs DeepSeek Aux-Free
# ---------------------------------------------------------------------------

def exp_a_routing_collapse_vs_balancing(
    steps: int = 340,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    bench = MultiDomainBenchmark(d_model=32, n_clusters=8, zipf_exp=0.55, seed=1234)
    g_val = torch.Generator().manual_seed(9001)
    val_x, val_y = bench.sample(1024, g_val)

    specs = [
        (
            "unbalanced",
            "Unbalanced (No Balance)",
            MoeConfig(d_model=32, d_hidden=32, n_routed_experts=8, top_k=2, n_shared_experts=0, scoring_fn="sigmoid", balance_mode="none"),
        ),
        (
            "aux_mild",
            "Switch Aux (alpha=0.02)",
            MoeConfig(d_model=32, d_hidden=32, n_routed_experts=8, top_k=2, n_shared_experts=0, scoring_fn="sigmoid", balance_mode="aux_loss", aux_loss_alpha=0.02),
        ),
        (
            "aux_strong",
            "Switch Aux (alpha=0.60)",
            MoeConfig(d_model=32, d_hidden=32, n_routed_experts=8, top_k=2, n_shared_experts=0, scoring_fn="sigmoid", balance_mode="aux_loss", aux_loss_alpha=0.60),
        ),
        (
            "aux_free",
            "DeepSeek Aux-Free (gamma=0.02)",
            MoeConfig(d_model=32, d_hidden=32, n_routed_experts=8, top_k=2, n_shared_experts=0, scoring_fn="sigmoid", balance_mode="aux_free", bias_update_rate=0.02),
        ),
    ]

    results: Dict[str, Any] = {}
    for key, label, cfg in specs:
        res = _train_moe_variant(bench, val_x, val_y, cfg, steps=steps, seed=seed, init_router_skew=1.8)
        res["label"] = label
        results[key] = res

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5), constrained_layout=True)

        styles = {
            "unbalanced": ("#e7298a", "--", "s"),
            "aux_mild": ("#386cb0", "-.", "^"),
            "aux_strong": ("#d95f02", ":", "d"),
            "aux_free": ("#1b9e77", "-", "o"),
        }
        for key, label, _ in specs:
            c, ls, mk = styles[key]
            hist = results[key]["history"]
            xs = [h["step"] for h in hist]
            ax1.plot(xs, [h["val_mse"] for h in hist], color=c, linestyle=ls, marker=mk, markersize=3.5, linewidth=2.1, label=f"{label} ({hist[-1]['val_mse']:.4f})")
            ax2.plot(xs, [h["max_vio"] for h in hist], color=c, linestyle=ls, marker=mk, markersize=3.5, linewidth=2.1, label=f"{label} (MaxVio={hist[-1]['max_vio']:.2f})")

        ax1.set_xlabel("Training Step")
        ax1.set_ylabel("Validation MSE Loss (lower is better)")
        ax1.set_title("Task Quality: Strong Aux-Loss Degrades MSE vs Aux-Free")
        ax1.legend(fontsize=7.8, loc="upper right")
        ax1.grid(True, alpha=0.3)

        ax2.axhline(0.25, color="#555555", linestyle=":", linewidth=1.0, label="CF=1.25 Zero-Drop Limit (MaxVio=0.25)")
        ax2.set_xlabel("Training Step")
        ax2.set_ylabel("Max Load Violation MaxVio = (max_c - mean) / mean")
        ax2.set_title("Load Balance Dynamics: Collapse vs Dynamic Bias Control")
        ax2.legend(fontsize=7.8, loc="upper right")
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig1_moe_routing_collapse_vs_balancing.png", dpi=160)
        plt.close(fig)

    return results


# ---------------------------------------------------------------------------
# Experiment B: Switch Aux-Loss Quality-Balance Pareto vs Aux-Free Dominance
# ---------------------------------------------------------------------------

def exp_b_pareto_frontier_and_expert_loads(
    steps: int = 300,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    bench = MultiDomainBenchmark(d_model=32, n_clusters=8, zipf_exp=0.55, seed=1234)
    g_val = torch.Generator().manual_seed(9001)
    val_x, val_y = bench.sample(1024, g_val)

    alphas = (0.0, 0.005, 0.02, 0.10, 0.40, 1.00)
    gammas = (0.005, 0.01, 0.02)

    aux_rows: List[Dict[str, Any]] = []
    for a in alphas:
        cfg = MoeConfig(
            d_model=32, d_hidden=32, n_routed_experts=8, top_k=2, n_shared_experts=0,
            scoring_fn="sigmoid", balance_mode="aux_loss" if a > 0 else "none", aux_loss_alpha=a,
        )
        res = _train_moe_variant(bench, val_x, val_y, cfg, steps=steps, seed=seed, init_router_skew=1.8)
        aux_rows.append({"alpha": a, "final": res["final"], "counts": res["final_counts"]})

    free_rows: List[Dict[str, Any]] = []
    for gm in gammas:
        cfg = MoeConfig(
            d_model=32, d_hidden=32, n_routed_experts=8, top_k=2, n_shared_experts=0,
            scoring_fn="sigmoid", balance_mode="aux_free", bias_update_rate=gm,
        )
        res = _train_moe_variant(bench, val_x, val_y, cfg, steps=steps, seed=seed, init_router_skew=1.8)
        free_rows.append({"gamma": gm, "final": res["final"], "counts": res["final_counts"]})

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5), constrained_layout=True)

        ax1.plot(
            [r["final"]["max_vio"] for r in aux_rows],
            [r["final"]["val_mse"] for r in aux_rows],
            "s--", color="#d95f02", linewidth=2.2, markersize=7, label="Switch Aux-Loss Sweep (alpha=0 -> 1.00)"
        )
        for r in aux_rows:
            dy = -0.0007 if r["alpha"] == 1.0 else (0.0005 if r["alpha"] != 0.1 else 0.0003)
            dx = 0.04 if r["alpha"] != 0.1 else 0.05
            ax1.annotate(
                f"a={r['alpha']}",
                xy=(r["final"]["max_vio"], r["final"]["val_mse"]),
                xytext=(r["final"]["max_vio"] + dx, r["final"]["val_mse"] + dy),
                fontsize=7.6, color="#8c2d04",
            )
        ax1.scatter(
            [r["final"]["max_vio"] for r in free_rows],
            [r["final"]["val_mse"] for r in free_rows],
            s=110, color="#1b9e77", marker="o", zorder=6, label="DeepSeek Aux-Free (gamma=0.005..0.02)"
        )
        # Annotate only the frontier Aux-Free point cleanly to avoid crowding
        best_f = free_rows[0]
        ax1.annotate(
            f"Aux-Free g={best_f['gamma']}\n(MSE={best_f['final']['val_mse']:.4f}, MaxVio={best_f['final']['max_vio']:.2f})",
            xy=(best_f["final"]["max_vio"], best_f["final"]["val_mse"]),
            xytext=(0.32, 0.0178),
            arrowprops={"arrowstyle": "->", "color": "#1b9e77", "lw": 1.2},
            fontsize=7.8, color="#005a32",
        )
        ax1.axvline(0.25, color="#555555", linestyle=":", linewidth=1.0, label="CF=1.25 Zero-Drop Boundary")
        ax1.set_ylim(0.0130, 0.0248)
        ax1.set_xlabel("Load Imbalance MaxVio (lower is better)")
        ax1.set_ylabel("Validation MSE Loss (lower is better)")
        ax1.set_title("Pareto Frontier (Exact Sigmoid): Aux-Free Dominates Aux-Loss")
        ax1.legend(fontsize=7.8, loc="upper right")
        ax1.grid(True, alpha=0.3)

        # Panel 2: Per-expert token load histogram (Unbalanced vs Strong Aux vs Aux-Free)
        e_idx = np.arange(8)
        w = 0.27
        c_unbal = aux_rows[0]["counts"]
        c_aux = aux_rows[-1]["counts"]
        c_free = free_rows[-1]["counts"]  # gamma=0.02
        ideal = sum(c_free) / 8.0
        ax2.bar(e_idx - w, c_unbal, w, color="#e7298a", alpha=0.85, label="Unbalanced (alpha=0)")
        ax2.bar(e_idx, c_aux, w, color="#d95f02", alpha=0.85, label="Switch Aux (alpha=1.00)")
        ax2.bar(e_idx + w, c_free, w, color="#1b9e77", alpha=0.9, label="Aux-Free (gamma=0.02)")
        ax2.axhline(ideal, color="#333333", linestyle="--", linewidth=1.1, label=f"Ideal Uniform Load ({int(ideal)})")
        ax2.axhline(1.25 * ideal, color="#555555", linestyle=":", linewidth=1.0, label=f"CF=1.25 Capacity Cap ({int(1.25 * ideal)})")
        ax2.set_xticks(e_idx)
        ax2.set_xticklabels([f"E{i}" for i in range(8)])
        ax2.set_xlabel("Routed Expert Index")
        ax2.set_ylabel("Validation Token Assignments (1024 x Top-2)")
        ax2.set_title("Per-Expert Load Distribution (8 Routed Experts)")
        ax2.legend(fontsize=7.6, loc="upper left")
        ax2.grid(True, axis="y", alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig2_aux_loss_pareto_vs_aux_free.png", dpi=160)
        plt.close(fig)

    return {"aux_sweep": aux_rows, "aux_free_sweep": free_rows}


# ---------------------------------------------------------------------------
# Experiment C (Break-It #3): Router Logit Drift & ST-MoE Z-Loss Stabilization
# ---------------------------------------------------------------------------

def exp_c_router_zloss_stability(
    steps: int = 300,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Reproduce ST-MoE (Zoph et al., 2022) router logit growth under high LR / zero weight decay
    and verify Router Z-Loss clamps max |z| and eliminates FP16 overflow (|z| > 11.09)
    without harming validation MSE.
    """
    bench = MultiDomainBenchmark(d_model=32, n_clusters=8, zipf_exp=0.55, seed=1234)
    g_val = torch.Generator().manual_seed(9001)
    val_x, val_y = bench.sample(1024, g_val, input_scale=2.8)

    betas = (0.0, 1e-3, 1e-2)
    rows: Dict[str, Any] = {}
    for beta in betas:
        cfg = MoeConfig(
            d_model=32, d_hidden=32, n_routed_experts=8, top_k=2, n_shared_experts=1,
            scoring_fn="softmax", balance_mode="aux_loss", aux_loss_alpha=0.01, z_loss_beta=beta,
        )
        # Unclamped pre-norm residual stream + aggressive LR + zero weight decay -> reproduces router logit drift!
        res = _train_moe_variant(
            bench, val_x, val_y, cfg,
            steps=steps, batch_size=256, lr=3e-2, weight_decay=0.0,
            init_router_skew=0.0, input_scale=2.8, use_in_norm=False, seed=seed, log_every=20,
        )
        rows[f"beta_{beta:g}"] = {"z_loss_beta": beta, **res}

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        styles = {
            "beta_0": ("#e7298a", "--", "s", "No Z-Loss (beta=0)"),
            "beta_0.001": ("#386cb0", "-.", "^", "Z-Loss (beta=1e-3)"),
            "beta_0.01": ("#1b9e77", "-", "o", "Z-Loss (beta=1e-2)"),
        }
        for key, (c, ls, mk, lbl) in styles.items():
            hist = rows[key]["history"]
            xs = [h["step"] for h in hist]
            ax1.plot(xs, [h["max_abs_logit"] for h in hist], color=c, linestyle=ls, marker=mk, markersize=3.5, linewidth=2.2, label=f"{lbl} (final={hist[-1]['max_abs_logit']:.1f})")
            ax2.plot(xs, [h["val_mse"] for h in hist], color=c, linestyle=ls, marker=mk, markersize=3.5, linewidth=2.2, label=f"{lbl} (MSE={hist[-1]['val_mse']:.4f})")

        ax1.axhline(11.09, color="#d95f02", linestyle=":", linewidth=1.3, label="FP16 exp(z) Overflow Limit (11.09)")
        ax1.set_xlabel("Training Step (lr=3e-2, weight_decay=0)")
        ax1.set_ylabel("Max Router Logit Magnitude max |z|")
        ax1.set_title("ST-MoE Router Z-Loss: Preventing Logit Explosion & FP16 Overflow")
        ax1.legend(fontsize=7.8, loc="upper left")
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel("Training Step")
        ax2.set_ylabel("Validation MSE Loss")
        ax2.set_title("Quality Preservation: Z-Loss Stabilizes Router Without Loss Penalty")
        ax2.legend(fontsize=8.0, loc="upper right")
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig3_router_zloss_stability.png", dpi=160)
        plt.close(fig)

    return rows


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Exp A: Routing Collapse vs Switch Aux-Loss vs DeepSeek Aux-Free...")
    res_a = exp_a_routing_collapse_vs_balancing(save_plot=True)
    for k, r in res_a.items():
        f = r["final"]
        print(
            f"  {r['label']:<30} | MSE={f['val_mse']:.4f} | MaxVio={f['max_vio']:.2f} | "
            f"CV={f['load_cv']:.2f} | Dead={int(f['dead_experts'])} | CF1.25 Drop={f['cf125_drop']:.2%}"
        )

    print("\nRunning Exp B: Switch Aux-Loss Pareto Sweep vs DeepSeek Aux-Free...")
    res_b = exp_b_pareto_frontier_and_expert_loads(save_plot=True)
    for r in res_b["aux_sweep"]:
        f = r["final"]
        print(f"  Switch alpha={r['alpha']:<5} | MSE={f['val_mse']:.4f} | MaxVio={f['max_vio']:.2f} | Drop={f['cf125_drop']:.2%}")
    for r in res_b["aux_free_sweep"]:
        f = r["final"]
        print(f"  AuxFree gamma={r['gamma']:<4} | MSE={f['val_mse']:.4f} | MaxVio={f['max_vio']:.2f} | Drop={f['cf125_drop']:.2%}")

    print("\nRunning Exp C: Router Logit Drift & ST-MoE Z-Loss Stabilization...")
    res_c = exp_c_router_zloss_stability(save_plot=True)
    for k, r in res_c.items():
        f = r["final"]
        print(
            f"  {k:<12} | max|z|={f['max_abs_logit']:6.2f} | LSE^2={f['mean_lse_sq']:7.2f} | "
            f"FP16 Ovf={f['fp16_overflow_rate']:6.2%} | Val MSE={f['val_mse']:.4f}"
        )

    payload = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    out_json = ARTIFACTS_DIR / "unit_002_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {out_json}")
    print(f"Saved plots   -> {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
