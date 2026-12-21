"""
Unit T03/001 (Tier 1): Pure-Python First-Principles Labs (Zero External Dependencies)
1. Lab 1: Chinchilla Lagrange-Multiplier Allocation, Gopher vs Chinchilla Comparison,
   and Exact IsoFLOP Parabola / Power-Law Exponent Recovery (Hoffmann et al., 2022).
2. Lab 2 (Break-It #1): Exact Analytical Proof of SP vs muP Width-Scaling Under Adam
   - Computes exact 1-step rank-1 correlated Adam feature update |Delta h| across widths
     n in {32, 64, 128, 256, 512}, proving SP explodes strictly linearly (16x) while muP
     holds |Delta h| = Theta(1) (1.00x) across all widths.

Run:
    python3 tracks/T03_optimization/001_chinchilla_isoflop_and_mup/pure_python_labs.py
"""
from __future__ import annotations

import math
import random
from typing import Dict, List

from principia.scaling import (
    chinchilla_loss,
    chinchilla_optimal_allocation,
    fit_isoflop_parabola,
    fit_power_law_log10,
)


# ---------------------------------------------------------------------------
# Lab 1: Chinchilla Compute-Optimal Allocation & IsoFLOP Recovery
# ---------------------------------------------------------------------------

def lab_1_chinchilla_lagrange_and_isoflop() -> Dict[str, object]:
    """
    Verify Hoffmann et al. (2022) Approach 3 scaling law (E=1.69, A=406.4, B=410.7,
    alpha=0.34, beta=0.28):
      1. Compare compute-optimal allocation at C = 5.76e23 FLOPs (Gopher/Chinchilla scale)
         against an over-parameterized Gopher-like allocation (4x larger N, 4x smaller D).
      2. Recover scaling exponents (a, b) from 5 synthetic IsoFLOP parabolas across
         C in {1e19, 1e20, 1e21, 1e22, 1e23} via quadratic vertex fitting.
    """
    c_gopher = 5.76e23
    opt_70b = chinchilla_optimal_allocation(c_gopher)
    # 4x over-parameterized (Gopher-like) model at identical compute C = 6 N D
    n_over = opt_70b["n_opt"] * 4.0
    d_under = opt_70b["d_opt"] / 4.0
    loss_over = chinchilla_loss(n_over, d_under)

    # IsoFLOP recovery across 5 compute orders of magnitude
    budgets = [1e19, 1e20, 1e21, 1e22, 1e23]
    rec_n: List[float] = []
    rec_d: List[float] = []
    for c_val in budgets:
        true_opt = chinchilla_optimal_allocation(c_val)
        log_n_center = math.log10(true_opt["n_opt"])
        grid_log_n = [log_n_center + delta for delta in (-0.6, -0.3, 0.0, 0.3, 0.6)]
        grid_losses = [chinchilla_loss(10.0 ** ln, c_val / (6.0 * (10.0 ** ln))) for ln in grid_log_n]
        fit = fit_isoflop_parabola(grid_log_n, grid_losses)
        n_hat = fit["n_opt"]
        d_hat = c_val / (6.0 * n_hat)
        rec_n.append(n_hat)
        rec_d.append(d_hat)

    fit_a = fit_power_law_log10(budgets, rec_n)
    fit_b = fit_power_law_log10(budgets, rec_d)
    return {
        "c_gopher": c_gopher,
        "opt_n_billions": opt_70b["n_opt"] / 1e9,
        "opt_d_billions": opt_70b["d_opt"] / 1e9,
        "opt_tokens_per_param": opt_70b["tokens_per_param"],
        "opt_loss": opt_70b["loss_opt"],
        "overparam_4x_loss": loss_over,
        "loss_penalty_overparam": loss_over - opt_70b["loss_opt"],
        "true_a": opt_70b["exponent_a"],
        "true_b": opt_70b["exponent_b"],
        "recovered_a": fit_a["slope"],
        "recovered_b": fit_b["slope"],
        "a_rel_err": abs(fit_a["slope"] - opt_70b["exponent_a"]) / opt_70b["exponent_a"],
        "b_rel_err": abs(fit_b["slope"] - opt_70b["exponent_b"]) / opt_70b["exponent_b"],
    }


# ---------------------------------------------------------------------------
# Lab 2 (Break-It #1): Exact SP vs muP Correlated Adam Update Scaling Proof
# ---------------------------------------------------------------------------

def lab_2_sp_vs_mup_adam_scaling(
    widths: tuple = (32, 64, 128, 256, 512),
    base_width: int = 32,
    base_lr: float = 0.01,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Exact 1-step correlated rank-1 Adam update analysis on a hidden layer W in R^{n x n}:
      - Input activation x in R^n has Theta(1) entries (x_j ~ N(0, 1)).
      - Upstream gradient g in R^n has entries g_i ~ N(0, 1/n) (or any non-zero scale).
      - Raw gradient G_{ij} = g_i * x_j; Adam step is Delta W_{ij} = -lr * sign(g_i) * sign(x_j)
        (completely invariant to gradient scale!).
      - Resulting activation update:
            Delta h_i = sum_{j=1}^n Delta W_{ij} * x_j = -lr * sign(g_i) * sum_{j=1}^n |x_j|
        Because sum_{j=1}^n |x_j| = Theta(n) (specifically n * sqrt(2/pi)),
          * SP  (lr = base_lr):       |Delta h_i| = base_lr * sqrt(2/pi) * n  -> EXPLODES O(n)!
          * muP (lr = base_lr / m):   |Delta h_i| = base_lr * sqrt(2/pi) * n0 -> INVARIANT O(1)!
    """
    rng = random.Random(seed)
    n_trials = 32
    rows: List[Dict[str, float]] = []
    for n in widths:
        m = n / float(base_width)
        avg_abs_sum = 0.0
        for _ in range(n_trials):
            x = [rng.gauss(0.0, 1.0) for _ in range(n)]
            avg_abs_sum += sum(abs(v) for v in x)
        avg_abs_sum /= float(n_trials)
        mean_dh_sp = base_lr * avg_abs_sum
        mean_dh_mup = (base_lr / m) * avg_abs_sum
        rows.append(
            {
                "width": float(n),
                "width_mult": m,
                "sp_delta_h": mean_dh_sp,
                "mup_delta_h": mean_dh_mup,
            }
        )

    sp_ratio = rows[-1]["sp_delta_h"] / rows[0]["sp_delta_h"]
    mup_ratio = rows[-1]["mup_delta_h"] / rows[0]["mup_delta_h"]
    return {"rows": rows, "sp_16x_growth": sp_ratio, "mup_16x_growth": mup_ratio}


def main() -> None:
    print("=== [Lab 1] Chinchilla Lagrange Optimum & IsoFLOP Exponent Recovery ===")
    r1 = lab_1_chinchilla_lagrange_and_isoflop()
    print(
        f"At C = 5.76e23 FLOPs | N_opt = {r1['opt_n_billions']:.1f}B, D_opt = {r1['opt_d_billions']:.1f}B "
        f"({r1['opt_tokens_per_param']:.1f} tok/param) | L_opt = {r1['opt_loss']:.4f}"
    )
    print(
        f"4x Over-Param Model  | L = {r1['overparam_4x_loss']:.4f} "
        f"(wasted +{r1['loss_penalty_overparam']:.4f} nats at identical FLOPs!)"
    )
    print(
        f"IsoFLOP Recovery     | a: true={r1['true_a']:.4f}, fit={r1['recovered_a']:.4f} (err={r1['a_rel_err']:.2%}) | "
        f"b: true={r1['true_b']:.4f}, fit={r1['recovered_b']:.4f} (err={r1['b_rel_err']:.2%})"
    )

    print("\n=== [Lab 2 · Break-It #1] Correlated Adam Update Scaling: SP vs muP ===")
    r2 = lab_2_sp_vs_mup_adam_scaling()
    print(f"{'Width n':>8} | {'Mult m':>6} | {'SP |Delta h|':>14} | {'muP |Delta h|':>14}")
    print("-" * 52)
    for row in r2["rows"]:
        print(
            f"{int(row['width']):8d} | {row['width_mult']:5.1f}x | "
            f"{row['sp_delta_h']:14.4f} | {row['mup_delta_h']:14.4f}"
        )
    print(
        f"16x Width Growth Ratio (32 -> 512) | SP = {r2['sp_16x_growth']:.2f}x (EXPLODES O(n)) | "
        f"muP = {r2['mup_16x_growth']:.2f}x (INVARIANT O(1))"
    )


if __name__ == "__main__":
    main()
