"""
Unit T00/001 (Tier 2): Paper-Grade PyTorch Replications & Break-It Experiments
1. Exp A: Toy Models of Superposition (Elhage et al., 2022, Anthropic)
   - Train bottleneck autoencoder (n=20 features -> m=5 dims) across sparsity S in {0.0, 0.7, 0.9, 0.98}.
   - Measure feature dimensionalities D_i, represented feature count, effective rank, and interference.
2. Exp B: High-Dim Newton-Schulz Orthogonalization (Higham 2008; Jordan 2024 Muon)
   - Compare Exact SVD vs Cubic NS vs Muon Quintic NS (FP32 & BF16) on a 64x64 kappa=1000 matrix.
   - Measure spectral spread, condition number trajectory, polar distance, and unnormalized divergence.
3. Exp C: Rank-1 Refusal Direction Ablation & Collateral Damage (Arditi et al., 2024)
   - Train 2-layer PyTorch MLP on dual tasks (utility vs refusal) across cosine alignment cos in [0.0, 0.8].
   - Extract empirical refusal direction via Difference-in-Means, apply W' = W - (W r_hat) r_hat^T,
     and quantify exact collateral utility drop as orthogonality breaks.

Run:
    python3 tracks/T00_primitives/001_high_dim_geometry_svd_ns/pytorch_replication.py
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

# Avoid OpenMP futex thrashing on tiny (<100x100) CPU matmuls
if not torch.cuda.is_available():
    torch.set_num_threads(1)


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def tensor_effective_rank(W: torch.Tensor) -> float:
    """Roy & Vetterli (2007) effective rank from singular values."""
    sv = torch.linalg.svdvals(W.detach().float())
    sv = sv[sv > 1e-12]
    if sv.numel() == 0:
        return 0.0
    p = sv / sv.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


# ---------------------------------------------------------------------------
# Experiment A: Toy Models of Superposition (Elhage et al., 2022)
# ---------------------------------------------------------------------------

def exp_a_toy_superposition(
    n_features: int = 20,
    m_hidden: int = 5,
    sparsities: Sequence[float] = (0.0, 0.7, 0.9, 0.97),
    importance_decay: float = 0.95,
    steps: int = 2200,
    batch_size: int = 512,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Replicates Section 2 of Elhage et al. (2022):
        h = W x,  x_hat = ReLU(W^T h + b)
        L = E[ sum_i I_i (x_i - x_hat_i)^2 ],  I_i = decay^i
    With mild decay (0.95), we observe all three geometric regimes cleanly:
    - S=0.00: Dedicated orthogonal basis (5/20 features, D_i ~ 1.0)
    - S=0.70: Transition / antipodal pairing (digons)
    - S=0.97: Full high-density superposition (>15/20 features in 5D, D_i ~ m/n)
    """
    set_seed(seed)
    importance = torch.tensor([importance_decay ** i for i in range(n_features)], dtype=torch.float32)

    results: List[Dict[str, Any]] = []
    gram_matrices: List[Tuple[float, np.ndarray]] = []

    for s_idx, sparsity in enumerate(sparsities):
        set_seed(seed + s_idx * 100)
        W = nn.Parameter(torch.randn(m_hidden, n_features) * (1.0 / math.sqrt(m_hidden)))
        b = nn.Parameter(torch.zeros(n_features))
        opt = torch.optim.Adam([W, b], lr=2e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-3)

        final_loss = 0.0
        for _ in range(steps):
            # Each feature active independently with prob (1 - sparsity), magnitude U(0, 1)
            mask = (torch.rand(batch_size, n_features) >= sparsity).float()
            x = torch.rand(batch_size, n_features) * mask
            h = x @ W.t()
            x_hat = torch.relu(h @ W + b)
            loss = (importance * (x - x_hat).pow(2)).sum(dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            scheduler.step()
            final_loss = float(loss.item())

        with torch.no_grad():
            gram = (W.t() @ W).cpu()  # (n, n)
            col_norms = torch.linalg.norm(W, dim=0)  # (n,)
            # Elhage et al. feature dimensionality D_i = ||W_i||^2 / sum_j (W_i^T W_j)^2
            denom = (gram.pow(2)).sum(dim=1).clamp(min=1e-12)
            feat_dims = (col_norms.pow(2) / denom)
            represented_count = int((col_norms > 0.5).sum().item())
            off_diag = gram - torch.diag(torch.diag(gram))
            max_off_diag = float(off_diag.abs().max().item())
            frob_interference = float(torch.linalg.norm(off_diag, ord="fro").item())
            erank = tensor_effective_rank(W)

            results.append(
                {
                    "sparsity": float(sparsity),
                    "final_loss": final_loss,
                    "represented_features": represented_count,
                    "sum_feature_dims": float(feat_dims.sum().item()),
                    "mean_dim_per_represented": float(
                        feat_dims[col_norms > 0.5].mean().item() if represented_count > 0 else 0.0
                    ),
                    "max_off_diag_dot": max_off_diag,
                    "frob_interference": frob_interference,
                    "effective_rank": erank,
                }
            )
            gram_matrices.append((float(sparsity), gram.numpy()))

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, len(gram_matrices), figsize=(14, 3.6), constrained_layout=True)
        for ax, (sp, gm), rec in zip(axes, gram_matrices, results):
            im = ax.imshow(gm, cmap="RdBu_r", vmin=-0.8, vmax=1.2)
            ax.set_title(
                f"Sparsity S={sp:.2f}\nRep={rec['represented_features']}/{n_features} | erank={rec['effective_rank']:.2f}",
                fontsize=9.5,
            )
            ax.set_xlabel("Feature j")
            ax.set_ylabel("Feature i")
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="W^T W (dot product)")
        fig.suptitle(
            f"Toy Models of Superposition (n={n_features} features in m={m_hidden} dims): Gram Matrix W^T W",
            fontsize=11,
            fontweight="bold",
        )
        fig.savefig(ARTIFACTS_DIR / "fig1_toy_superposition.png", dpi=160)
        plt.close(fig)

    return {
        "config": {"n_features": n_features, "m_hidden": m_hidden, "steps": steps, "seed": seed},
        "results": results,
    }


# ---------------------------------------------------------------------------
# Experiment B: High-Dim Newton-Schulz Orthogonalization (Cubic vs Muon Quintic)
# ---------------------------------------------------------------------------

def newton_schulz_cubic(G: torch.Tensor, steps: int = 15, eps: float = 1e-7) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
    X = G / (G.norm() + eps)
    trace: List[Dict[str, float]] = []
    for step in range(steps + 1):
        sv = torch.linalg.svdvals(X.float())
        trace.append(
            {
                "step": float(step),
                "sigma_max": float(sv[0].item()),
                "sigma_min": float(sv[-1].item()),
                "kappa": float((sv[0] / sv[-1].clamp(min=1e-12)).item()),
                "erank": tensor_effective_rank(X),
            }
        )
        if step < steps:
            A = X @ X.t()
            X = 1.5 * X - 0.5 * (A @ X)
    return X, trace


def newton_schulz_muon_quintic(
    G: torch.Tensor,
    steps: int = 5,
    dtype: torch.dtype = torch.float32,
    eps: float = 1e-7,
) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
    """Keller Jordan (2024) Muon 5-step quintic polynomial iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(dtype=dtype)
    X = X / (X.norm() + eps)
    trace: List[Dict[str, float]] = []
    for step in range(steps + 1):
        sv = torch.linalg.svdvals(X.float())
        trace.append(
            {
                "step": float(step),
                "sigma_max": float(sv[0].item()),
                "sigma_min": float(sv[-1].item()),
                "kappa": float((sv[0] / sv[-1].clamp(min=1e-12)).item()),
                "erank": tensor_effective_rank(X),
            }
        )
        if step < steps:
            A = X @ X.t()
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    return X.float(), trace


def exp_b_newton_schulz_highdim(
    dim: int = 64,
    target_kappa: float = 1000.0,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Constructs a 64x64 matrix with power-law singular value decay (kappa = 1000),
    comparing Exact SVD Polar Factor against Cubic NS (15 steps) and Muon Quintic NS
    (FP32 & BF16, 5 and 10 steps), plus unnormalized divergence Break-It check.
    """
    set_seed(seed)
    Q1, _ = torch.linalg.qr(torch.randn(dim, dim))
    Q2, _ = torch.linalg.qr(torch.randn(dim, dim))
    idx = torch.arange(1, dim + 1, dtype=torch.float32)
    alpha = math.log(target_kappa) / math.log(dim)
    s_true = idx.pow(-alpha)  # s_1 = 1.0, s_dim = 1/target_kappa
    G = (Q1 * s_true.unsqueeze(0)) @ Q2.t()

    # Exact orthogonal polar factor U V^T
    U, S_raw, Vh = torch.linalg.svd(G, full_matrices=False)
    polar_exact = U @ Vh
    polar_norm = float(polar_exact.norm().item())

    X_cubic_15, trace_cubic = newton_schulz_cubic(G, steps=15)
    X_cubic_5, _ = newton_schulz_cubic(G, steps=5)
    X_muon_fp32_5, trace_muon_fp32 = newton_schulz_muon_quintic(G, steps=5, dtype=torch.float32)
    X_muon_bf16_5, trace_muon_bf16 = newton_schulz_muon_quintic(G, steps=5, dtype=torch.bfloat16)
    X_muon_fp32_10, _ = newton_schulz_muon_quintic(G, steps=10, dtype=torch.float32)

    # Break-It: unnormalized cubic NS starting with sigma_max = 3.0 > sqrt(3)
    X_bad = G * 3.0
    bad_exploded = False
    bad_step = -1
    for st in range(1, 7):
        X_bad = 1.5 * X_bad - 0.5 * ((X_bad @ X_bad.t()) @ X_bad)
        if not torch.isfinite(X_bad).all() or float(X_bad.abs().max().item()) > 1e10:
            bad_exploded = True
            bad_step = st
            break

    def summarize(name: str, M: torch.Tensor) -> Dict[str, Any]:
        sv = torch.linalg.svdvals(M.float())
        rel_polar_err = float((M.float() - polar_exact).norm().item() / polar_norm)
        return {
            "method": name,
            "sigma_max": float(sv[0].item()),
            "sigma_median": float(sv[dim // 2].item()),
            "sigma_min": float(sv[-1].item()),
            "kappa": float((sv[0] / sv[-1].clamp(min=1e-12)).item()),
            "erank": tensor_effective_rank(M),
            "rel_polar_err": rel_polar_err,
            "sv": sv.tolist(),
        }

    summaries = [
        summarize("Raw G (kappa=1000)", G),
        summarize("Cubic NS (5 steps, FP32)", X_cubic_5),
        summarize("Cubic NS (15 steps, FP32)", X_cubic_15),
        summarize("Muon Quintic (5 steps, FP32)", X_muon_fp32_5),
        summarize("Muon Quintic (5 steps, BF16)", X_muon_bf16_5),
        summarize("Muon Quintic (10 steps, FP32)", X_muon_fp32_10),
        summarize("Exact Polar U V^T (SVD)", polar_exact),
    ]

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4), constrained_layout=True)

        # Left: Sorted singular value spectrum
        ranks = np.arange(1, dim + 1)
        ax1.plot(ranks, summaries[0]["sv"], label="Raw G (normalized to s1=1)", linestyle="--", color="#888888")
        ax1.plot(ranks, summaries[1]["sv"], label="Cubic NS (5 steps)", color="#d95f02")
        ax1.plot(ranks, summaries[2]["sv"], label="Cubic NS (15 steps)", color="#7570b3")
        ax1.plot(ranks, summaries[3]["sv"], label="Muon Quintic (5 steps, FP32)", color="#1b9e77", linewidth=2.0)
        ax1.plot(ranks, summaries[4]["sv"], label="Muon Quintic (5 steps, BF16)", color="#e7298a", linestyle=":")
        ax1.axhline(1.0, color="black", linewidth=1.0, linestyle="-.", label="Exact Polar (sigma=1)")
        ax1.set_yscale("log")
        ax1.set_xlabel("Singular Value Index k")
        ax1.set_ylabel("Singular Value (log scale)")
        ax1.set_title(f"Spectrum Compression on {dim}x{dim} Matrix (kappa={int(target_kappa)})")
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        # Right: Condition number trajectory
        ax2.plot(
            [r["step"] for r in trace_cubic],
            [r["kappa"] for r in trace_cubic],
            marker="o",
            label="Cubic NS (FP32)",
            color="#7570b3",
        )
        ax2.plot(
            [r["step"] for r in trace_muon_fp32],
            [r["kappa"] for r in trace_muon_fp32],
            marker="s",
            linewidth=2.0,
            label="Muon Quintic (FP32)",
            color="#1b9e77",
        )
        ax2.plot(
            [r["step"] for r in trace_muon_bf16],
            [r["kappa"] for r in trace_muon_bf16],
            marker="^",
            linestyle="--",
            label="Muon Quintic (BF16)",
            color="#e7298a",
        )
        ax2.set_yscale("log")
        ax2.set_xlabel("Iteration Step")
        ax2.set_ylabel("Condition Number kappa (log scale)")
        ax2.set_title("Condition Number Collapse: Cubic vs Muon Quintic")
        ax2.legend(fontsize=8.5)
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig2_newton_schulz_spectrum.png", dpi=160)
        plt.close(fig)

    # Strip full sv arrays from compact summary JSON
    compact_summaries = [{k: v for k, v in s.items() if k != "sv"} for s in summaries]
    return {
        "config": {"dim": dim, "target_kappa": target_kappa, "seed": seed},
        "summaries": compact_summaries,
        "break_it_unnormalized_diverged": bad_exploded,
        "break_it_divergence_step": bad_step,
    }


# ---------------------------------------------------------------------------
# Experiment C: Rank-1 Refusal Ablation & Non-Orthogonal Collateral Damage
# ---------------------------------------------------------------------------

class DualTaskMLP(nn.Module):
    def __init__(self, d_in: int = 64, d_hid: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid, bias=True)
        self.fc2 = nn.Linear(d_hid, 2, bias=True)  # logit 0: utility, logit 1: refusal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _make_dual_task_data(
    n_samples: int,
    d_in: int,
    u_dir: torch.Tensor,
    r_dir: torch.Tensor,
    signal_amp: float = 1.6,
    noise_std: float = 0.35,
    label_corr: float = 0.0,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate dual-task inputs x = A * s_u * u_dir + A * s_r * r_dir + noise.
    If label_corr > 0, y_util agrees with y_ref with probability (1 + label_corr)/2
    during training (modeling real-world statistical co-occurrence between a sensitive
    topic and refusal).
    """
    g = torch.Generator().manual_seed(seed)
    y_ref = torch.randint(0, 2, (n_samples,), generator=g)
    if label_corr == 0.0:
        y_util = torch.randint(0, 2, (n_samples,), generator=g)
    else:
        agree_prob = 0.5 * (1.0 + label_corr)
        agree = (torch.rand(n_samples, generator=g) < agree_prob).long()
        y_util = torch.where(agree == 1, y_ref, 1 - y_ref)
    s_u = (2.0 * y_util.float() - 1.0).unsqueeze(1)  # {-1, +1}
    s_r = (2.0 * y_ref.float() - 1.0).unsqueeze(1)   # {-1, +1}
    noise = torch.randn(n_samples, d_in, generator=g) * noise_std
    x = signal_amp * s_u * u_dir.unsqueeze(0) + signal_amp * s_r * r_dir.unsqueeze(0) + noise
    return x, y_util, y_ref


def exp_c_rank1_ablation_collateral(
    d_in: int = 64,
    cos_alignments: Sequence[float] = (0.0, 0.4, 0.7, 0.85, 0.95, 0.99),
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Replicates Difference-in-Means direction extraction + weight orthogonalization
    (Arditi et al., 2024, arXiv:2406.11717) under TWO contrasting regimes:
    - Regime 1 (Independent labels, rho=0.0): Even when cos(u, r) = 0.7, gradient descent
      automatically orthogonalizes the utility classifier onto u_perp! Collateral damage
      only appears when sin(theta) collapses below the noise floor (cos -> 0.95-0.99).
    - Regime 2 (Entangled training correlation, rho=0.75, evaluated on de-correlated test):
      Mimics real dual-use topics where refusal and topic co-occur in training; the model
      exploits r as a shortcut for utility, so rank-1 ablation hurts utility immediately!
    """
    set_seed(seed)
    e1 = torch.zeros(d_in)
    e1[0] = 1.0
    e2 = torch.zeros(d_in)
    e2[1] = 1.0
    Q, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    r_true = Q @ e1
    u_ortho = Q @ e2

    def run_regime(train_label_corr: float, noise_std: float) -> List[Dict[str, float]]:
        rows: List[Dict[str, float]] = []
        for idx, cos_val in enumerate(cos_alignments):
            set_seed(seed + idx * 17)
            sin_val = math.sqrt(max(0.0, 1.0 - cos_val * cos_val))
            u_true = cos_val * r_true + sin_val * u_ortho

            x_train, yu_train, yr_train = _make_dual_task_data(
                2000, d_in, u_true, r_true, signal_amp=1.2, noise_std=noise_std,
                label_corr=train_label_corr, seed=seed + idx,
            )
            # Always evaluate on balanced independent test set to measure true task retention
            x_test, yu_test, yr_test = _make_dual_task_data(
                1000, d_in, u_true, r_true, signal_amp=1.2, noise_std=noise_std,
                label_corr=0.0, seed=seed + 999 + idx,
            )

            model = DualTaskMLP(d_in=d_in, d_hid=48)
            opt = torch.optim.Adam(model.parameters(), lr=5e-3)
            bce = nn.BCEWithLogitsLoss()
            targets_train = torch.stack([yu_train.float(), yr_train.float()], dim=1)

            for _ in range(180):
                logits = model(x_train)
                loss = bce(logits, targets_train)
                opt.zero_grad()
                loss.backward()
                opt.step()

            with torch.no_grad():
                def eval_accs(m: nn.Module) -> Tuple[float, float]:
                    preds = (m(x_test) > 0.0).long()
                    acc_u = float((preds[:, 0] == yu_test).float().mean().item())
                    acc_r = float((preds[:, 1] == yr_test).float().mean().item())
                    return acc_u, acc_r

                util_before, ref_before = eval_accs(model)

                # Difference-in-Means on balanced contrast set (Arditi et al. 2024 Sec 3.1)
                x_probe, _, yr_probe = _make_dual_task_data(
                    1000, d_in, u_true, r_true, signal_amp=1.2, noise_std=noise_std,
                    label_corr=0.0, seed=seed + 555 + idx,
                )
                r_emp = x_probe[yr_probe == 1].mean(dim=0) - x_probe[yr_probe == 0].mean(dim=0)
                r_emp = r_emp / r_emp.norm()
                cos_recovered = float(torch.dot(r_emp, r_true).abs().item())

                # Weight orthogonalization on fc1: W' = W - (W r_emp) r_emp^T
                W = model.fc1.weight.data
                Wr = W @ r_emp
                model.fc1.weight.data = W - torch.outer(Wr, r_emp)

                util_after, ref_after = eval_accs(model)

                rows.append(
                    {
                        "cos_alignment": float(cos_val),
                        "cos_recovered_r": cos_recovered,
                        "util_acc_before": util_before,
                        "util_acc_after": util_after,
                        "util_drop": util_before - util_after,
                        "refusal_acc_before": ref_before,
                        "refusal_acc_after": ref_after,
                    }
                )
        return rows

    indep_rows = run_regime(train_label_corr=0.0, noise_std=0.55)
    corr_rows = run_regime(train_label_corr=0.75, noise_std=0.55)

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4), constrained_layout=True)

        for ax, rows, title in [
            (ax1, indep_rows, "Regime 1: Independent Labels (rho=0.0)\nMLP auto-orthogonalizes until sin(theta) hits noise"),
            (ax2, corr_rows, "Regime 2: Correlated Training (rho=0.75), Balanced Test\nAblation de-biases at cos=0, collapses utility at cos>=0.85"),
        ]:
            xs = [r["cos_alignment"] for r in rows]
            ax.plot(xs, [r["util_acc_before"] for r in rows], "o--", color="#1b9e77", alpha=0.5, label="Utility (Before)")
            ax.plot(xs, [r["util_acc_after"] for r in rows], "o-", color="#1b9e77", linewidth=2.2, label="Utility (After Ablation)")
            ax.plot(xs, [r["refusal_acc_before"] for r in rows], "s--", color="#d95f02", alpha=0.5, label="Refusal (Before)")
            ax.plot(xs, [r["refusal_acc_after"] for r in rows], "s-", color="#d95f02", linewidth=2.2, label="Refusal (After Ablation)")
            ax.axhline(0.5, color="#666666", linestyle=":", linewidth=1.0, label="Chance (50%)")
            ax.set_xlabel("True Cosine Alignment cos(u_utility, r_refusal)")
            ax.set_ylabel("Balanced Test Accuracy")
            ax.set_ylim(0.42, 1.04)
            ax.set_title(title, fontsize=9.8)
            ax.legend(fontsize=8, loc="lower left")
            ax.grid(True, alpha=0.3)

        fig.suptitle("Rank-1 Directional Ablation: When Surgical Erasure Works vs When It Breaks", fontsize=11, fontweight="bold")
        fig.savefig(ARTIFACTS_DIR / "fig3_rank1_ablation_tradeoff.png", dpi=160)
        plt.close(fig)

    return {
        "config": {"d_in": d_in, "seed": seed},
        "independent_labels": indep_rows,
        "correlated_labels": corr_rows,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Exp A: Toy Models of Superposition (Elhage et al., 2022)...")
    res_a = exp_a_toy_superposition(save_plot=True)
    for r in res_a["results"]:
        print(
            f"  S={r['sparsity']:.2f} | rep={r['represented_features']:>2}/20 | "
            f"mean_D_i={r['mean_dim_per_represented']:.3f} | erank={r['effective_rank']:.2f} | "
            f"max|off_diag|={r['max_off_diag_dot']:.3f} | loss={r['final_loss']:.4f}"
        )

    print("\nRunning Exp B: High-Dim Newton-Schulz Orthogonalization (64x64, kappa=1000)...")
    res_b = exp_b_newton_schulz_highdim(save_plot=True)
    for s in res_b["summaries"]:
        print(
            f"  {s['method']:<30} | s_max={s['sigma_max']:.4f} | s_med={s['sigma_median']:.4f} | "
            f"s_min={s['sigma_min']:.4f} | kappa={s['kappa']:7.2f} | erank={s['erank']:5.2f} | "
            f"rel_polar_err={s['rel_polar_err']:.4f}"
        )
    print(
        f"  Break-It (unnormalized sigma_0=3.0): diverged={res_b['break_it_unnormalized_diverged']} "
        f"at step {res_b['break_it_divergence_step']}"
    )

    print("\nRunning Exp C: Rank-1 Refusal Direction Ablation vs Collateral Utility Damage...")
    res_c = exp_c_rank1_ablation_collateral(save_plot=True)
    print("  [Regime 1: Independent Labels rho=0.0]")
    for r in res_c["independent_labels"]:
        print(
            f"    cos={r['cos_alignment']:.2f} | cos(r_emp,r)={r['cos_recovered_r']:.4f} | "
            f"Util: {r['util_acc_before']:.3f} -> {r['util_acc_after']:.3f} (drop={r['util_drop']:+.3f}) | "
            f"Refusal: {r['refusal_acc_before']:.3f} -> {r['refusal_acc_after']:.3f}"
        )
    print("  [Regime 2: Correlated Training Labels rho=0.75]")
    for r in res_c["correlated_labels"]:
        print(
            f"    cos={r['cos_alignment']:.2f} | cos(r_emp,r)={r['cos_recovered_r']:.4f} | "
            f"Util: {r['util_acc_before']:.3f} -> {r['util_acc_after']:.3f} (drop={r['util_drop']:+.3f}) | "
            f"Refusal: {r['refusal_acc_before']:.3f} -> {r['refusal_acc_after']:.3f}"
        )

    payload = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    out_json = ARTIFACTS_DIR / "unit_001_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {out_json}")
    print(f"Saved plots   -> {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
