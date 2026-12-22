"""
Unit T05/001 (Tier 1 — Zero-Dependency Pure Python):
Toy Models of Superposition — Exact 2-in-1 Phase Boundary, Tight-Frame Polytopes & Correlation Law

Labs:
  1. Exact 2-in-1 Analytical Phase Boundary S*(I) = (2+I)/(2+5I) & ReLU Necessity Theorem
  2. Canonical 2D/3D Thomson Polytopes: Exact Feature Dimensionalities D_i & sum(D_i) == m
  3. Anti-Correlated (Zero Interference at S=0) vs Correlated Interference Law

Zero external dependencies (Python 3.8+ standard library only).
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List

import principia as pr

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def lab_1_exact_2in1_phase_boundary_audit() -> Dict[str, object]:
    """Verify closed-form 2-feature-in-1D phase boundary S*(I) and Linear Break-It impossibility."""
    importances = [0.2, 0.4, 0.6, 0.8, 1.0]
    boundary_rows: List[Dict[str, float]] = []

    for imp in importances:
        s_crit = pr.tms_2in1_critical_sparsity(imp)
        at_crit = pr.tms_2in1_exact_losses(s_crit, imp)
        below = pr.tms_2in1_exact_losses(max(0.0, s_crit - 0.10), imp)
        above = pr.tms_2in1_exact_losses(min(0.98, s_crit + 0.10), imp)
        boundary_rows.append(
            {
                "importance": imp,
                "critical_sparsity": s_crit,
                "loss_diff_at_critical": abs(at_crit["loss_dedicated_relu"] - at_crit["loss_antipodal_relu"]),
                "below_phase": 0.0 if below["optimal_phase"] == "dedicated" else 1.0,
                "above_phase": 1.0 if above["optimal_phase"] == "antipodal" else 0.0,
                "linear_anti_vs_ded_ratio_above": above["loss_antipodal_linear"] / above["loss_dedicated_relu"],
            }
        )

    # Verify Linear bottleneck NEVER prefers antipodal across a dense grid of (S, I)
    linear_ever_superposes = False
    for si in range(0, 99):
        s = si / 100.0
        for ii in range(1, 11):
            imp = ii / 10.0
            res = pr.tms_2in1_exact_losses(s, imp)
            if res["loss_antipodal_linear"] < res["loss_dedicated_relu"]:
                linear_ever_superposes = True

    return {
        "s_crit_at_I1": pr.tms_2in1_critical_sparsity(1.0),
        "max_boundary_residual": max(r["loss_diff_at_critical"] for r in boundary_rows),
        "linear_ever_superposes": linear_ever_superposes,
        "boundary_table": boundary_rows,
    }


def lab_2_canonical_polytope_dimensionality_audit() -> Dict[str, object]:
    """Compute exact Elhage et al. (2022) dimensionalities D_i and tight-frame conservation sum(D_i) = m."""
    # Canonical 2D regular n-gons (unit vectors on S^1)
    polytopes: Dict[str, List[List[float]]] = {
        "2d_orth_pair_n2": [[1.0, 0.0], [0.0, 1.0]],
        "2d_triangle_n3": [[math.cos(2 * math.pi * k / 3), math.sin(2 * math.pi * k / 3)] for k in range(3)],
        "2d_square_n4": [[math.cos(2 * math.pi * k / 4), math.sin(2 * math.pi * k / 4)] for k in range(4)],
        "2d_pentagon_n5": [[math.cos(2 * math.pi * k / 5), math.sin(2 * math.pi * k / 5)] for k in range(5)],
        "2d_hexagon_n6": [[math.cos(2 * math.pi * k / 6), math.sin(2 * math.pi * k / 6)] for k in range(6)],
        # 3D Regular Tetrahedron (exact pairwise cosine = -1/3, D_i = 3/4)
        "3d_tetrahedron_n4": [
            [1.0 / math.sqrt(3), 1.0 / math.sqrt(3), 1.0 / math.sqrt(3)],
            [1.0 / math.sqrt(3), -1.0 / math.sqrt(3), -1.0 / math.sqrt(3)],
            [-1.0 / math.sqrt(3), 1.0 / math.sqrt(3), -1.0 / math.sqrt(3)],
            [-1.0 / math.sqrt(3), -1.0 / math.sqrt(3), 1.0 / math.sqrt(3)],
        ],
        # 3D Octahedron (3 antipodal pairs along coordinate axes, D_i = 1/2)
        "3d_octahedron_n6": [
            [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        ],
    }

    rows: Dict[str, Dict[str, float]] = {}
    max_conservation_err = 0.0
    for name, cols in polytopes.items():
        fd = pr.feature_dimensionalities(cols)
        reg = pr.polytope_regularity_metrics(cols)
        m = float(fd["hidden_dim"])
        n = float(fd["n_features"])
        tot_d = float(fd["total_dimensionality"])
        max_conservation_err = max(max_conservation_err, abs(tot_d - m))
        rows[name] = {
            "m": m,
            "n": n,
            "expected_D_i": m / n,
            "computed_D_i": float(fd["dimensionalities"][0]),
            "total_dimensionality": tot_d,
            "mean_pairwise_cos": reg["mean_pairwise_cos"],
            "angle_max_err_deg": reg["angle_max_err_deg"],
        }

    return {
        "max_tight_frame_conservation_err": max_conservation_err,
        "tetrahedron_exact_cos": rows["3d_tetrahedron_n4"]["mean_pairwise_cos"],
        "polytopes": rows,
    }


def lab_3_anticorrelated_vs_correlated_interference_audit() -> Dict[str, object]:
    """Monte Carlo verification of antipodal W=[1,-1] vs dedicated W=[1,0] under 3 correlation regimes at S=0.5."""
    rng = random.Random(42)
    n_draws = 20000
    s = 0.50

    def eval_regime(mode: str) -> Dict[str, float]:
        anti_loss = 0.0
        ded_loss = 0.0
        b2_opt = (1.0 - s) / 2.0  # optimal constant bias for ignored feature 2
        for _ in range(n_draws):
            if mode == "anticorrelated":
                # Mutually exclusive: feature 1 fires w.p. 0.5, feature 2 fires w.p. 0.5 (never both!)
                if rng.random() < 0.5:
                    x1, x2 = rng.random(), 0.0
                else:
                    x1, x2 = 0.0, rng.random()
            elif mode == "independent":
                x1 = rng.random() if rng.random() < (1.0 - s) else 0.0
                x2 = rng.random() if rng.random() < (1.0 - s) else 0.0
            elif mode == "correlated":
                if rng.random() < (1.0 - s):
                    v = rng.random()
                    x1, x2 = v, v
                else:
                    x1, x2 = 0.0, 0.0
            else:
                raise ValueError(mode)

            # Antipodal W=[1, -1], b=[0, 0]
            h = x1 - x2
            xh1 = max(0.0, h)
            xh2 = max(0.0, -h)
            anti_loss += (x1 - xh1) ** 2 + (x2 - xh2) ** 2

            # Dedicated W=[1, 0], b=[0, b2_opt]
            ded_loss += (x2 - b2_opt) ** 2

        return {
            "antipodal_mse": anti_loss / n_draws,
            "dedicated_mse": ded_loss / n_draws,
            "antipodal_wins": anti_loss < ded_loss,
        }

    return {
        "sparsity": s,
        "anticorrelated": eval_regime("anticorrelated"),
        "independent": eval_regime("independent"),
        "correlated": eval_regime("correlated"),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    r1 = lab_1_exact_2in1_phase_boundary_audit()
    r2 = lab_2_canonical_polytope_dimensionality_audit()
    r3 = lab_3_anticorrelated_vs_correlated_interference_audit()

    summary = {"lab1": r1, "lab2": r2, "lab3": r3}
    out_path = ARTIFACTS_DIR / "pure_python_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 74)
    print("T05/001 Tier 1 (Pure Python) — TMS Phase Boundary, Polytopes & Correlation")
    print("=" * 74)
    print(
        f"[Lab 1] Exact 2-in-1 S*(I=1)={r1['s_crit_at_I1']:.4f} (3/7), "
        f"max boundary residual={r1['max_boundary_residual']:.2e}, "
        f"linear_ever_superposes={r1['linear_ever_superposes']}"
    )
    print(
        f"[Lab 2] Tight-frame sum(D_i)=m max err={r2['max_tight_frame_conservation_err']:.2e} | "
        f"3D Tetrahedron cos={r2['tetrahedron_exact_cos']:.4f} (-1/3), "
        f"2D Pentagon D_i={r2['polytopes']['2d_pentagon_n5']['computed_D_i']:.4f} (2/5)"
    )
    print(
        f"[Lab 3] At S=0.50: Anti-Correlated antipodal MSE={r3['anticorrelated']['antipodal_mse']:.4f} (wins={r3['anticorrelated']['antipodal_wins']}) | "
        f"Independent antipodal MSE={r3['independent']['antipodal_mse']:.4f} (wins={r3['independent']['antipodal_wins']}) | "
        f"Correlated antipodal MSE={r3['correlated']['antipodal_mse']:.4f} (wins={r3['correlated']['antipodal_wins']})"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
