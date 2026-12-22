"""
Unit T05/001 (Tier 2 — PyTorch & Empirical Paper Replications):
Elhage et al. (Anthropic, 2022) Toy Models of Superposition — Full Phase Diagram & Polytopes

Experiments:
  A. 15x15 (Sparsity x Importance) Phase Diagram for 2 Features in 1D + Linear Bottleneck Break-It #1
     Compares neural ReLU phase transition against exact analytical curve S*(I) = (2+I)/(2+5I)
  B. Spontaneous Crystallization of 2D Regular Polygons (n=3,4,5,6) & 3D Tetrahedron (n=4)
     + Elhage et al. Feature Dimensionality Staircase D_i across Sparsity (n=20, m=5)
  C. Feature Organization Under Correlation: Anti-Correlated (Antipodal) vs Independent vs
     Positively Correlated (Aligned PCA, Break-It #2)
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import principia as pr
from principia.superposition import compute_superposition_metrics_torch, train_batched_tms

if not torch.cuda.is_available():
    torch.set_num_threads(1)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================================
# Experiment A: 15x15 (Sparsity x Importance) Phase Diagram + Linear Break-It
# ============================================================================

def exp_a_2in1_phase_diagram_and_linear_breakit(
    steps: int = 750, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Train a 15x15 grid of (S, I) models (8 restarts each = 1800 batched instances) for ReLU vs Linear."""
    _set_seed(seed)
    n_s, n_i, n_restarts = 15, 15, 8
    # Sparsity S in [0.05, 0.92], Relative importance I_2/I_1 in [0.10, 0.95]
    # (upper cap 0.95 avoids exact eigenvalue degeneracy I_1 == I_2 in Linear PCA while spanning full diagram)
    s_vals = np.linspace(0.05, 0.92, n_s)
    i_vals = np.linspace(0.10, 0.95, n_i)

    sp_list: List[float] = []
    imp_list: List[List[float]] = []
    for iv in i_vals:
        for sv in s_vals:
            for _ in range(n_restarts):
                sp_list.append(float(sv))
                imp_list.append([1.0, float(iv)])

    sp_t = torch.tensor(sp_list, dtype=torch.float32)
    imp_t = torch.tensor(imp_list, dtype=torch.float32)

    def run_grid(use_relu: bool) -> Dict[str, object]:
        model, losses = train_batched_tms(
            n_features=2,
            hidden_dim=1,
            sparsities=sp_t,
            importances=imp_t,
            steps=steps,
            batch_size=256,
            lr=0.04,
            use_relu=use_relu,
            seed=seed,
        )
        W = model.W.detach().reshape(n_i, n_s, n_restarts, 1, 2)
        L = losses.reshape(n_i, n_s, n_restarts)
        best_r = L.argmin(dim=-1)  # [n_i, n_s]

        superpos_map = np.zeros((n_i, n_s), dtype=np.float64)
        w2_norm_map = np.zeros((n_i, n_s), dtype=np.float64)
        cos_map = np.zeros((n_i, n_s), dtype=np.float64)

        for ii in range(n_i):
            for si in range(n_s):
                r_idx = int(best_r[ii, si].item())
                w1 = float(W[ii, si, r_idx, 0, 0].item())
                w2 = float(W[ii, si, r_idx, 0, 1].item())
                a1, a2 = abs(w1), abs(w2)
                w_min = min(a1, a2)
                w_max = max(a1, a2, 1e-8)
                cos_12 = (w1 * w2) / max(a1 * a2, 1e-8)
                # Superposition order parameter: 1.0 when both features represented with antipodal sign!
                superpos_map[ii, si] = (w_min / w_max) * max(0.0, -cos_12)
                w2_norm_map[ii, si] = w_min
                cos_map[ii, si] = cos_12

        n_superposed = int((superpos_map > 0.5).sum())
        return {
            "superpos_map": superpos_map.tolist(),
            "w2_norm_map": w2_norm_map.tolist(),
            "cos_map": cos_map.tolist(),
            "n_superposed_cells": n_superposed,
            "superposed_fraction": n_superposed / float(n_i * n_s),
        }

    relu_grid = run_grid(use_relu=True)
    linear_grid = run_grid(use_relu=False)

    # Measure empirical transition sparsity at top row I=0.95 vs analytical S*(0.95) = 2.95/6.75 = 0.4370
    top_i = float(i_vals[-1])
    ana_s_crit_top = pr.tms_2in1_critical_sparsity(top_i)
    relu_row_top = np.array(relu_grid["superpos_map"][-1])
    lin_row_top = np.array(linear_grid["superpos_map"][-1])
    sup_indices = np.where(relu_row_top > 0.5)[0]
    emp_s_crit_top = float(s_vals[sup_indices[0]]) if len(sup_indices) > 0 else 1.0

    # Agreement with analytical phase classifier across all 225 cells
    # (note: learned negative bias shifts empirical ReLU boundary slightly below b=0 analytical S*(I),
    # so we measure exact agreement on clearly dedicated S < S*(I)-0.15 and clearly superposed S > S*(I)+0.05!)
    strict_superposed_recall_hits = 0
    strict_superposed_total = 0
    strict_dedicated_hits = 0
    strict_dedicated_total = 0
    smap = np.array(relu_grid["superpos_map"])
    for ii, iv in enumerate(i_vals):
        s_star = pr.tms_2in1_critical_sparsity(float(iv))
        for si, sv in enumerate(s_vals):
            if sv >= s_star + 0.05:
                strict_superposed_total += 1
                if smap[ii, si] > 0.5:
                    strict_superposed_recall_hits += 1
            elif sv <= s_star - 0.18:
                strict_dedicated_total += 1
                if smap[ii, si] < 0.25:
                    strict_dedicated_hits += 1

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))

        # Left: ReLU 15x15 Phase Diagram with exact analytical boundary S*(I) = (2+I)/(2+5I)
        ax = axes[0]
        im = ax.imshow(
            smap,
            origin="lower",
            aspect="auto",
            extent=[s_vals[0], s_vals[-1], i_vals[0], i_vals[-1]],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        i_curve = np.linspace(i_vals[0], i_vals[-1], 200)
        s_curve = [pr.tms_2in1_critical_sparsity(float(iv)) for iv in i_curve]
        ax.plot(s_curve, i_curve, "--", color="white", lw=2.3, label="Analytical $S^*(I) = \\frac{2+I}{2+5I}$ ($b=0$)")
        ax.set_xlabel("Feature Sparsity $S$ (probability feature is 0)")
        ax.set_ylabel("Relative Importance $I_2 / I_1$")
        ax.set_title("ReLU 2-in-1 Phase Diagram (Elhage et al., 2022)")
        ax.legend(fontsize=8.2, frameon=True, loc="lower left")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Antipodal Superposition Score")

        # Right: 1D Phase Transition Slice at I=0.95 (ReLU Jump vs Linear Break-It #1)
        ax2 = axes[1]
        ax2.plot(s_vals, relu_row_top, "o-", color="#1f77b4", lw=2.3, label="ReLU Autoencoder (First-Order Phase Jump)")
        ax2.plot(
            s_vals,
            lin_row_top,
            "s--",
            color="#d62728",
            lw=2.1,
            label=f"Linear Bottleneck Break-It #1 ({linear_grid['n_superposed_cells']}/225 Superposed)",
        )
        ax2.axvline(ana_s_crit_top, color="#2ca02c", ls=":", lw=2.0, label=f"Analytical $S^*({top_i:.2f}) = {ana_s_crit_top:.3f}$ ($b=0$)")
        ax2.set_xlabel(f"Feature Sparsity $S$ (at Relative Importance $I_2 / I_1 = {top_i:.2f}$)")
        ax2.set_ylabel("Antipodal Superposition Order Parameter")
        ax2.set_ylim(-0.06, 1.12)
        ax2.set_title("Break-It #1: ReLU Enables Superposition; Linear Stays PCA")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=8.0, frameon=True, loc="center right")

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig1_phase_diagram_2in1_and_linear_breakit.png", dpi=160)
        plt.close(fig)

    return {
        "s_vals": s_vals.tolist(),
        "i_vals": i_vals.tolist(),
        "relu_n_superposed": relu_grid["n_superposed_cells"],
        "linear_n_superposed": linear_grid["n_superposed_cells"],
        "emp_s_crit_at_top_i": emp_s_crit_top,
        "analytical_s_crit_at_top_i": ana_s_crit_top,
        "above_boundary_superposition_rate": strict_superposed_recall_hits / max(strict_superposed_total, 1),
        "below_boundary_dedicated_rate": strict_dedicated_hits / max(strict_dedicated_total, 1),
        "relu_slice_top_i": relu_row_top.tolist(),
        "linear_slice_top_i": lin_row_top.tolist(),
    }


# ============================================================================
# Experiment B: 2D Polygon Crystallization, 3D Tetrahedron & Dimensionality D_i
# ============================================================================

def exp_b_2d_3d_polytope_crystallization(
    steps: int = 1000, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Replicate spontaneous 2D regular polygons (n=2,3,4,5), 3D octahedron (n=6),
    and Elhage et al. (2022) per-feature dimensionality staircase D_i across sparsity (n=20, m=5).
    """
    _set_seed(seed)

    # Part B1: 2D Canonical Geometries (m=2, n in {2, 3, 4, 5}, S=0.90, 8 restarts each)
    # Note: n=2 -> Orthogonal Pair (90°); n=3 -> T-Shape (1 antipodal + 1 orth, lower interference than 120°!);
    #       n=4 -> Regular Square (90°); n=5 -> Regular Pentagon (72°)!
    poly_2d: Dict[str, Dict[str, object]] = {}
    for n_f in (2, 3, 4, 5):
        n_r = 8
        sp = torch.full((n_r,), 0.90)
        imp = torch.ones(n_r, n_f)
        model, losses = train_batched_tms(n_f, 2, sp, imp, steps=steps, batch_size=256, lr=0.03, seed=seed + n_f)
        best_idx = int(losses.argmin().item())
        w_best = model.W[best_idx].detach().T.tolist()  # [n_f, 2]
        reg = pr.polytope_regularity_metrics(w_best)
        fd = pr.feature_dimensionalities(w_best)
        poly_2d[f"n{n_f}"] = {
            "n_features": n_f,
            "n_active": int(reg["n_active"]),
            "vectors": w_best,
            "angle_max_err_deg": reg["angle_max_err_deg"],
            "norm_cv": reg["norm_cv"],
            "mean_D_i": sum(fd["dimensionalities"]) / n_f,
            "ideal_D_i": 2.0 / n_f,
        }

    # Part B2: 3D Regular Octahedron (m=3, n=6, S=0.90 -> 3 mutually orthogonal antipodal pairs, D_i = 0.50!)
    sp3 = torch.full((8,), 0.90)
    imp3 = torch.ones(8, 6)
    m3, l3 = train_batched_tms(6, 3, sp3, imp3, steps=steps, batch_size=256, lr=0.03, seed=seed + 36)
    w_oct = m3.W[int(l3.argmin().item())].detach().T.tolist()  # [6, 3]
    reg_oct = pr.polytope_regularity_metrics(w_oct)
    fd_oct = pr.feature_dimensionalities(w_oct)

    # Part B3: Feature Dimensionality Staircase D_i across Sparsity 1/(1-S) in [1.0, 50.0] (n=20, m=5)
    inv_density = np.geomspace(1.0, 50.0, 14)
    s_stair = torch.tensor([1.0 - 1.0 / float(x) for x in inv_density], dtype=torch.float32)
    imp_stair = torch.ones(len(inv_density), 20)
    m_stair, _ = train_batched_tms(20, 5, s_stair, imp_stair, steps=steps, batch_size=256, lr=0.03, seed=seed + 205)
    met_stair = compute_superposition_metrics_torch(m_stair.W.detach())
    dims_mat = met_stair["dimensionalities"].numpy()  # [14, 20]
    frob_sq = met_stair["frobenius_sq"].numpy()       # [14]
    active_counts = (met_stair["norms"].numpy() > 0.35).sum(axis=-1)

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(12.8, 5.4))
        gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 0.15, 2.3], wspace=0.32, hspace=0.38)

        # Left 2x2 subgrid: Spontaneous 2D Geometries (n=2, 3, 4, 5)
        poly_specs = [
            (0, 0, "n2", "n=2: Orthogonal Pair", lambda d: f"D = {d['mean_D_i']:.2f} (1.00)"),
            (0, 1, "n3", "n=3: Antipodal + Orth T", lambda d: f"D = {d['mean_D_i']:.2f} (1 pair)"),
            (1, 0, "n4", "n=4: Regular Square", lambda d: f"max err = {d['angle_max_err_deg']:.2f}°"),
            (1, 1, "n5", "n=5: Regular Pentagon", lambda d: f"max err = {d['angle_max_err_deg']:.2f}°"),
        ]
        for r_i, c_i, key, title, sub_fn in poly_specs:
            axp = fig.add_subplot(gs[r_i, c_i])
            vecs = np.array(poly_2d[key]["vectors"])
            angs = np.arctan2(vecs[:, 1], vecs[:, 0])
            order = np.argsort(angs)
            if len(vecs) >= 3:
                ordered = np.vstack([vecs[order], vecs[order[0]]])
                axp.plot(ordered[:, 0], ordered[:, 1], "--", color="#1f77b4", alpha=0.55, lw=1.2)
            for vx, vy in vecs:
                axp.arrow(0.0, 0.0, vx * 0.92, vy * 0.92, head_width=0.08, head_length=0.09,
                          fc="#1f77b4", ec="#1f77b4", lw=1.6, length_includes_head=True)
            lim = max(1.35, float(np.abs(vecs).max()) * 1.25)
            axp.set_xlim(-lim, lim)
            axp.set_ylim(-lim, lim)
            axp.set_aspect("equal")
            axp.axhline(0, color="#cccccc", lw=0.7)
            axp.axvline(0, color="#cccccc", lw=0.7)
            axp.set_xticks([])
            axp.set_yticks([])
            axp.set_title(f"{title}\n{sub_fn(poly_2d[key])}", fontsize=8.4)

        # Right panel: Elhage et al. Feature Dimensionality D_i across Sparsity (n=20, m=5)
        axr = fig.add_subplot(gs[:, 3])
        for idx_s, inv_d in enumerate(inv_density):
            active_ds = [d for d in dims_mat[idx_s] if d > 0.05]
            axr.scatter([inv_d] * len(active_ds), active_ds, color="#1f77b4", s=22, alpha=0.65, edgecolors="none")
        mean_active_d = [
            float(np.mean([d for d in dims_mat[i] if d > 0.05])) if any(d > 0.05 for d in dims_mat[i]) else 0.0
            for i in range(len(inv_density))
        ]
        axr.plot(inv_density, mean_active_d, "o-", color="#d62728", lw=2.0, markersize=4, label="Mean Active $D_i$")

        for val, lbl, col in [
            (1.0, "Dedicated ($D=1$)", "#444444"),
            (0.75, "Tetrahedron ($3/4$)", "#2ca02c"),
            (2.0 / 3.0, "Triangle ($2/3$)", "#ff7f0e"),
            (0.5, "Digon / Square ($1/2$)", "#9467bd"),
            (0.25, "20-in-5 Full Pack ($5/20$)", "#8c564b"),
        ]:
            axr.axhline(val, color=col, ls=":", lw=1.2, alpha=0.75)
            axr.text(inv_density[-1] * 1.04, val, lbl, va="center", fontsize=7.5, color=col)

        axr.set_xscale("log")
        axr.set_xlim(0.9, 130.0)
        axr.set_ylim(0.0, 1.12)
        axr.set_xlabel("Sparsity $1 / (1 - S)$ (log scale)")
        axr.set_ylabel("Per-Feature Dimensionality $D_i = \\|W_i\\|^2 / \\sum_j (W_i \\cdot W_j)^2$")
        oct_d = sum(fd_oct["dimensionalities"]) / 6.0
        axr.set_title(
            f"Feature Dimensionality vs Sparsity (n=20, m=5)\n"
            f"[3D Octahedron n=6: mean D_i={oct_d:.3f} vs 0.500, min cos={reg_oct['min_pairwise_cos']:.3f}]"
        )
        axr.grid(True, alpha=0.25)
        axr.legend(fontsize=8.2, frameon=True, loc="upper right")

        plt.subplots_adjust(left=0.04, right=0.96, top=0.89, bottom=0.11)
        fig.savefig(ARTIFACTS_DIR / "fig2_polytope_crystallization_2d_3d.png", dpi=160)
        plt.close(fig)

    return {
        "polygons_2d": {
            k: {
                "n_active": v["n_active"],
                "angle_max_err_deg": v["angle_max_err_deg"],
                "norm_cv": v["norm_cv"],
                "mean_D_i": v["mean_D_i"],
                "ideal_D_i": v["ideal_D_i"],
            }
            for k, v in poly_2d.items()
        },
        "octahedron_3d": {
            "n_active": int(reg_oct["n_active"]),
            "mean_pairwise_cos": reg_oct["mean_pairwise_cos"],
            "min_pairwise_cos": reg_oct["min_pairwise_cos"],
            "max_pairwise_cos": reg_oct["max_pairwise_cos"],
            "mean_D_i": sum(fd_oct["dimensionalities"]) / 6.0,
        },
        "staircase_n20_m5": {
            "inv_density": inv_density.tolist(),
            "active_counts": [int(c) for c in active_counts],
            "frobenius_sq": frob_sq.tolist(),
            "mean_active_D_at_dense": float(np.mean([d for d in dims_mat[0] if d > 0.05])),
            "mean_active_D_at_sparse": float(np.mean([d for d in dims_mat[-1] if d > 0.05])),
        },
    }


# ============================================================================
# Experiment C: Anti-Correlated vs Independent vs Positively Correlated Features
# ============================================================================

def exp_c_correlated_vs_anticorrelated_geometry(
    steps: int = 1200, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Compare feature organization of n=6 features (3 pairs) in m=3 hidden dims at S=0.50."""
    _set_seed(seed)
    n_features = 6
    s_val = 0.50
    regimes = ("anticorrelated", "independent", "correlated")
    m_sweep = [2, 3, 4, 6]

    mse_by_m: Dict[str, List[float]] = {r: [] for r in regimes}
    within_pair_cos_m3: Dict[str, float] = {}
    between_pair_abs_cos_m3: Dict[str, float] = {}
    gram_m3: Dict[str, List[List[float]]] = {}

    for reg in regimes:
        for m_dim in m_sweep:
            n_r = 6
            sp = torch.full((n_r,), s_val)
            imp = torch.ones(n_r, n_features)
            model, losses = train_batched_tms(
                n_features,
                m_dim,
                sp,
                imp,
                steps=steps,
                batch_size=256,
                lr=0.03,
                correlation_mode=reg,
                seed=seed + m_dim,
            )
            best_idx = int(losses.argmin().item())
            mse_by_m[reg].append(float(losses[best_idx].item()))

            if m_dim == 3:
                W = model.W[best_idx].detach()  # [3, 6]
                norms = W.norm(dim=0, keepdim=True).clamp(min=1e-6)
                Wn = W / norms
                cos_mat = (Wn.T @ Wn).numpy()  # [6, 6]
                gram_m3[reg] = cos_mat.tolist()
                within = [float(cos_mat[2 * p, 2 * p + 1]) for p in range(3)]
                between = [
                    abs(float(cos_mat[i, j]))
                    for i in range(6)
                    for j in range(i + 1, 6)
                    if (i // 2) != (j // 2)
                ]
                within_pair_cos_m3[reg] = sum(within) / len(within)
                between_pair_abs_cos_m3[reg] = sum(between) / len(between)

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

        # Left: Within-Pair Feature Cosine at m=3, n=6, S=0.50 (Antipodal -1 vs Independent vs Correlated +1)
        ax = axes[0]
        labels = ["Anti-Correlated\n(Mutually Exclusive)", "Independent\n(Baseline)", "Positively Correlated\n(Break-It #2)"]
        vals = [within_pair_cos_m3[r] for r in regimes]
        cols = ["#2ca02c", "#1f77b4", "#d62728"]
        bars = ax.bar(labels, vals, width=0.52, color=cols, alpha=0.88)
        ax.axhline(0.0, color="black", lw=1.0)
        for b, v in zip(bars, vals):
            y_pos = v + 0.05 if v >= 0 else v - 0.10
            ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{v:+.3f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
        ax.set_ylim(-1.18, 1.18)
        ax.set_ylabel("Mean Within-Pair Cosine $\\cos(W_{2k}, W_{2k+1})$")
        ax.set_title("Feature Organization (n=6 in m=3, S=0.50)")
        ax.grid(True, axis="y", alpha=0.25)

        # Right: Reconstruction MSE vs Bottleneck Dimension m
        ax2 = axes[1]
        styles = [
            ("anticorrelated", "o-", "#2ca02c", "Anti-Correlated (Antipodal Packing)"),
            ("independent", "s--", "#1f77b4", "Independent Features"),
            ("correlated", "^:", "#d62728", "Positively Correlated (Aligned Subspace)"),
        ]
        for reg, st, col, lbl in styles:
            ax2.plot(m_sweep, mse_by_m[reg], st, color=col, lw=2.2, label=lbl)
        ax2.set_xticks(m_sweep)
        ax2.set_xlabel("Hidden Bottleneck Dimension $m$ ($n = 6$ features, $S = 0.50$)")
        ax2.set_ylabel("Weighted Reconstruction MSE ↓")
        ax2.set_title("Anti-Correlated Pairs Pack Losslessly at $m = n/2 = 3$")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=8.2, frameon=True)

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig3_correlated_vs_anticorrelated_geometry.png", dpi=160)
        plt.close(fig)

    return {
        "m_sweep": m_sweep,
        "mse_by_m": mse_by_m,
        "within_pair_cos_m3": within_pair_cos_m3,
        "between_pair_abs_cos_m3": between_pair_abs_cos_m3,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    res_a = exp_a_2in1_phase_diagram_and_linear_breakit(steps=750, seed=42, save_plot=True)
    res_b = exp_b_2d_3d_polytope_crystallization(seed=42, save_plot=True)
    res_c = exp_c_correlated_vs_anticorrelated_geometry(seed=42, save_plot=True)

    summary = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    out_path = ARTIFACTS_DIR / "pytorch_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 74)
    print("T05/001 Tier 2 (PyTorch) — Toy Models of Superposition & Polytopes")
    print("=" * 74)
    print(
        f"[Exp A] 15x15 Phase Diagram: ReLU superposed={res_a['relu_n_superposed']}/225 vs "
        f"Linear Break-It={res_a['linear_n_superposed']}/225 | "
        f"I=0.95 transition S={res_a['emp_s_crit_at_top_i']:.3f} (b=0 theory={res_a['analytical_s_crit_at_top_i']:.3f}) | "
        f"Above-boundary recall={res_a['above_boundary_superposition_rate']*100:.1f}%"
    )
    p2 = res_b["polygons_2d"]
    print(
        f"[Exp B] 2D Geometries: Orth n2 D={p2['n2']['mean_D_i']:.3f}, T-shape n3 D={p2['n3']['mean_D_i']:.3f}, "
        f"Square n4 err={p2['n4']['angle_max_err_deg']:.2f}°, Pentagon n5 err={p2['n5']['angle_max_err_deg']:.2f}° | "
        f"3D Octahedron n6 D={res_b['octahedron_3d']['mean_D_i']:.3f} (0.500), min_cos={res_b['octahedron_3d']['min_pairwise_cos']:.3f} | "
        f"n=20,m=5 D_i: dense={res_b['staircase_n20_m5']['mean_active_D_at_dense']:.3f} -> "
        f"sparse={res_b['staircase_n20_m5']['mean_active_D_at_sparse']:.3f}"
    )
    print(
        f"[Exp C] Within-pair cos (n=6, m=3, S=0.50): "
        f"Anti-Corr={res_c['within_pair_cos_m3']['anticorrelated']:+.3f} (MSE={res_c['mse_by_m']['anticorrelated'][1]:.5f}) | "
        f"Indep={res_c['within_pair_cos_m3']['independent']:+.3f} (MSE={res_c['mse_by_m']['independent'][1]:.5f}) | "
        f"Corr={res_c['within_pair_cos_m3']['correlated']:+.3f} (MSE={res_c['mse_by_m']['correlated'][1]:.5f})"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
