"""
Unit T00/001 (Tier 1): Pure-Python Zero-Dependency Labs
High-Dimensional Geometry, Effective Rank, Newton-Schulz Orthogonalization, and Rank-1 Ablation.

Run directly with Python 3.8+ standard library only:
    python3 tracks/T00_primitives/001_high_dim_geometry_svd_ns/pure_python_labs.py
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# Basic linear algebra helpers (zero external dependencies)
# ---------------------------------------------------------------------------

def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm2(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize(v: Sequence[float]) -> List[float]:
    n = norm2(v)
    if n == 0.0:
        raise ValueError("Cannot normalize zero vector.")
    return [x / n for x in v]


def matmul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
    rows_a = len(A)
    cols_a = len(A[0])
    cols_b = len(B[0])
    return [
        [sum(A[i][k] * B[k][j] for k in range(cols_a)) for j in range(cols_b)]
        for i in range(rows_a)
    ]


def matvec(W: Sequence[Sequence[float]], x: Sequence[float]) -> List[float]:
    return [dot(row, x) for row in W]


def transpose(A: Sequence[Sequence[float]]) -> List[List[float]]:
    return [list(col) for col in zip(*A)]


def frobenius_norm(A: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(x * x for row in A for x in row))


def singular_values_2x2(M: Sequence[Sequence[float]]) -> Tuple[float, float]:
    """Analytic singular values of a 2x2 matrix via eigenvalues of M^T M."""
    G = matmul(transpose(M), M)
    tr = G[0][0] + G[1][1]
    det = G[0][0] * G[1][1] - G[0][1] * G[1][0]
    disc = math.sqrt(max(0.0, tr * tr - 4.0 * det))
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)
    return math.sqrt(max(0.0, lam1)), math.sqrt(max(0.0, lam2))


def effective_rank(singular_values: Sequence[float]) -> float:
    """Roy & Vetterli (2007) effective rank: exp(H(p)), p_i = sigma_i / sum(sigma)."""
    pos = [s for s in singular_values if s > 1e-15]
    if not pos:
        return 0.0
    total = sum(pos)
    probs = [s / total for s in pos]
    entropy = -sum(p * math.log(p) for p in probs)
    return math.exp(entropy)


def sample_isotropic_unit_vec(d: int, rng: random.Random) -> List[float]:
    return normalize([rng.gauss(0.0, 1.0) for _ in range(d)])


# ---------------------------------------------------------------------------
# Lab 1A: High-Dimensional Sphere Measure Concentration
# ---------------------------------------------------------------------------

def lab_1a_sphere_concentration(
    dims: Sequence[int] = (2, 16, 100, 1024, 4096),
    pairs: int = 250,
    eps: float = 0.1,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Verify Std(u^T v) = 1/sqrt(d) and empirical tail vs Levy sub-Gaussian bound."""
    rng = random.Random(seed)
    rows: List[Dict[str, float]] = []
    for d in dims:
        dots = [
            dot(sample_isotropic_unit_vec(d, rng), sample_isotropic_unit_vec(d, rng))
            for _ in range(pairs)
        ]
        mean = sum(dots) / len(dots)
        std = math.sqrt(sum((x - mean) ** 2 for x in dots) / len(dots))
        emp_tail = sum(1 for x in dots if abs(x) >= eps) / len(dots)
        levy_bound = min(1.0, 2.0 * math.exp(-0.5 * d * eps * eps))
        rows.append(
            {
                "d": float(d),
                "theory_std": 1.0 / math.sqrt(d),
                "empirical_std": std,
                "empirical_tail_ge_eps": emp_tail,
                "levy_bound": levy_bound,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Lab 1B (Break-It #1): Anisotropic / Collapsed Subspace Destroys Orthogonality
# ---------------------------------------------------------------------------

def lab_1b_break_anisotropic_collapse(
    ambient_dim: int = 1024,
    active_ranks: Sequence[int] = (1024, 256, 32, 4),
    pairs: int = 250,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """
    Break-It: Keep ambient dimension fixed at d=4096, but restrict vector support
    to an r-dimensional subspace (plus tiny 1e-3 ambient noise).
    Demonstrates that ambient dimension d buys ZERO orthogonality if effective rank collapses.
    """
    rng = random.Random(seed)
    rows: List[Dict[str, float]] = []
    for r in active_ranks:
        dots = []
        for _ in range(pairs):
            if r == ambient_dim:
                u = sample_isotropic_unit_vec(ambient_dim, rng)
                v = sample_isotropic_unit_vec(ambient_dim, rng)
            else:
                u_raw = [rng.gauss(0.0, 1.0) if i < r else rng.gauss(0.0, 1e-3) for i in range(ambient_dim)]
                v_raw = [rng.gauss(0.0, 1.0) if i < r else rng.gauss(0.0, 1e-3) for i in range(ambient_dim)]
                u = normalize(u_raw)
                v = normalize(v_raw)
            dots.append(dot(u, v))
        mean = sum(dots) / len(dots)
        std = math.sqrt(sum((x - mean) ** 2 for x in dots) / len(dots))
        exceed = sum(1 for x in dots if abs(x) >= 0.1) / len(dots)
        rows.append(
            {
                "ambient_dim": float(ambient_dim),
                "active_rank": float(r),
                "expected_subspace_std": 1.0 / math.sqrt(r),
                "empirical_std": std,
                "tail_ge_0_1": exceed,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Lab 2A: 2x2 Analytic Newton-Schulz (Classic Cubic vs Muon Quintic)
# ---------------------------------------------------------------------------

def _make_rotated_ill_conditioned_2x2(kappa: float, angle_deg: float = 37.0) -> List[List[float]]:
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    R = [[c, -s], [s, c]]
    S = [[kappa, 0.0], [0.0, 1.0]]
    return matmul(R, S)


def lab_2a_newton_schulz_2x2(
    kappa: float = 20.0,
    steps: int = 10,
) -> Dict[str, List[Dict[str, float]]]:
    """Compare classic cubic NS vs Muon quintic NS (a=3.4445, b=-4.7750, c=2.0315)."""
    G = _make_rotated_ill_conditioned_2x2(kappa=kappa)
    frob = frobenius_norm(G)
    X_cubic = [[x / frob for x in row] for row in G]
    X_quintic = [[x / frob for x in row] for row in G]

    a, b, c = 3.4445, -4.7750, 2.0315

    cubic_trace: List[Dict[str, float]] = []
    quintic_trace: List[Dict[str, float]] = []

    def record(step: int, M: List[List[float]], trace: List[Dict[str, float]]) -> None:
        s1, s2 = singular_values_2x2(M)
        trace.append(
            {
                "step": float(step),
                "sigma1": s1,
                "sigma2": s2,
                "kappa": s1 / max(s2, 1e-15),
                "erank": effective_rank([s1, s2]),
            }
        )

    record(0, X_cubic, cubic_trace)
    record(0, X_quintic, quintic_trace)

    for step in range(1, steps + 1):
        # Classic cubic: X <- 1.5 X - 0.5 (X X^T) X
        A_c = matmul(X_cubic, transpose(X_cubic))
        AX_c = matmul(A_c, X_cubic)
        X_cubic = [
            [1.5 * X_cubic[i][j] - 0.5 * AX_c[i][j] for j in range(2)]
            for i in range(2)
        ]
        record(step, X_cubic, cubic_trace)

        # Muon quintic: X <- a X + (b A + c A^2) X, where A = X X^T
        A_q = matmul(X_quintic, transpose(X_quintic))
        A2_q = matmul(A_q, A_q)
        B_q = [[b * A_q[i][j] + c * A2_q[i][j] for j in range(2)] for i in range(2)]
        BX_q = matmul(B_q, X_quintic)
        X_quintic = [
            [a * X_quintic[i][j] + BX_q[i][j] for j in range(2)]
            for i in range(2)
        ]
        record(step, X_quintic, quintic_trace)

    return {"cubic": cubic_trace, "quintic": quintic_trace}


# ---------------------------------------------------------------------------
# Lab 2B (Break-It #2): Omitting Frobenius Normalization Breaks NS Basin (sigma >= sqrt(3))
# ---------------------------------------------------------------------------

def lab_2b_break_ns_divergence(initial_sigma: float = 2.0, steps: int = 6) -> List[Dict[str, float]]:
    """
    For scalar singular value s, cubic NS maps s -> 1.5*s - 0.5*s^3.
    Fixed points: 0, +1, -1. Convergence basin: |s| < sqrt(3) (~1.73205).
    When initial_sigma > sqrt(3) (e.g. 2.0 or 2.5 without Frobenius normalization),
    iterations explode super-exponentially.
    """
    s = initial_sigma
    trace: List[Dict[str, float]] = [{"step": 0.0, "sigma": s, "overflow": 0.0}]
    for step in range(1, steps + 1):
        try:
            s = 1.5 * s - 0.5 * (s ** 3)
            if not math.isfinite(s):
                trace.append({"step": float(step), "sigma": float("inf"), "overflow": 1.0})
                break
            trace.append({"step": float(step), "sigma": s, "overflow": 0.0})
        except OverflowError:
            trace.append({"step": float(step), "sigma": float("inf"), "overflow": 1.0})
            break
    return trace


# ---------------------------------------------------------------------------
# Lab 3: Rank-1 Orthogonal Projection Ablation & Non-Orthogonal Leakage Break-It
# ---------------------------------------------------------------------------

def lab_3_rank1_ablation_and_break() -> Dict[str, float]:
    """
    Verify W' = W - (W r_hat) r_hat^T:
    - Exact zeroing along r_hat: ||W' r_hat||_2 == 0
    - Exact preservation along x_perp (r_hat^T x_perp = 0): ||W' x_perp - W x_perp||_2 == 0
    - Break-It: Correlated feature x_corr with cos(x_corr, r_hat) = 0.6 suffers
      unavoidable output corruption proportional to its projection onto r_hat.
    """
    W = [
        [2.0, -1.0, 0.5],
        [0.3, 1.5, 2.2],
        [-0.8, 0.4, 1.1],
    ]
    r_hat = normalize([1.0, 2.0, 2.0])
    x_perp = normalize([2.0, -1.0, 0.0])  # dot(r_hat, x_perp) == 0
    assert abs(dot(r_hat, x_perp)) < 1e-12

    # Construct correlated unit vector with exact cos = 0.6 onto r_hat
    cos_theta = 0.6
    sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)
    x_corr = [cos_theta * r + sin_theta * p for r, p in zip(r_hat, x_perp)]
    assert abs(dot(r_hat, x_corr) - cos_theta) < 1e-12

    Wr = matvec(W, r_hat)
    W_prime = [[W[i][j] - Wr[i] * r_hat[j] for j in range(3)] for i in range(3)]

    out_r_before = matvec(W, r_hat)
    out_r_after = matvec(W_prime, r_hat)
    out_perp_before = matvec(W, x_perp)
    out_perp_after = matvec(W_prime, x_perp)
    out_corr_before = matvec(W, x_corr)
    out_corr_after = matvec(W_prime, x_corr)

    corr_diff = [a - b for a, b in zip(out_corr_before, out_corr_after)]
    return {
        "norm_W_r_before": norm2(out_r_before),
        "norm_Wprime_r_after": norm2(out_r_after),
        "perp_max_abs_err": max(abs(a - b) for a, b in zip(out_perp_before, out_perp_after)),
        "corr_cos_alignment": cos_theta,
        "corr_relative_output_err": norm2(corr_diff) / norm2(out_corr_before),
    }


def main() -> None:
    print("=== [Lab 1A] High-Dimensional Sphere Measure Concentration (eps=0.1) ===")
    print(f"{'d':>6} | {'Theory 1/sqrt(d)':>16} | {'Empirical Std':>13} | {'Emp P(|cos|>=0.1)':>17} | {'Levy Bound':>10}")
    print("-" * 74)
    for row in lab_1a_sphere_concentration():
        print(
            f"{int(row['d']):>6} | {row['theory_std']:>16.4f} | {row['empirical_std']:>13.4f} | "
            f"{row['empirical_tail_ge_eps']:>16.2%} | {row['levy_bound']:>10.4f}"
        )

    print("\n=== [Lab 1B · Break-It] Fixed d=1024 but Collapsed Subspace Rank ===")
    print(f"{'d':>6} | {'Active Rank r':>13} | {'Theory 1/sqrt(r)':>16} | {'Empirical Std':>13} | {'P(|cos|>=0.1)':>13}")
    print("-" * 72)
    for row in lab_1b_break_anisotropic_collapse():
        print(
            f"{int(row['ambient_dim']):>6} | {int(row['active_rank']):>13} | "
            f"{row['expected_subspace_std']:>16.4f} | {row['empirical_std']:>13.4f} | {row['tail_ge_0_1']:>12.2%}"
        )

    print("\n=== [Lab 2A] 2x2 Newton-Schulz (kappa=20): Cubic vs Muon Quintic ===")
    ns = lab_2a_newton_schulz_2x2(kappa=20.0, steps=10)
    print(f"{'Step':>4} | {'Cubic (s1, s2, kappa)':>28} | {'Muon Quintic (s1, s2, kappa)':>30}")
    print("-" * 70)
    for c_row, q_row in zip(ns["cubic"], ns["quintic"]):
        print(
            f"{int(c_row['step']):>4} | "
            f"({c_row['sigma1']:.4f}, {c_row['sigma2']:.4f}, k={c_row['kappa']:6.2f}) | "
            f"({q_row['sigma1']:.4f}, {q_row['sigma2']:.4f}, k={q_row['kappa']:6.2f})"
        )

    print("\n=== [Lab 2B · Break-It] Unnormalized Cubic NS Divergence (sigma_0 = 2.5 > sqrt(3)) ===")
    for row in lab_2b_break_ns_divergence(initial_sigma=2.5, steps=6):
        val = "OVERFLOW (inf)" if row["overflow"] else f"{row['sigma']:+.6e}"
        print(f"Step {int(row['step'])}: sigma = {val}")

    print("\n=== [Lab 3] Rank-1 Projection Ablation & Non-Orthogonal Collateral Damage ===")
    res = lab_3_rank1_ablation_and_break()
    print(f"||W r_hat||_2 before ablation        : {res['norm_W_r_before']:.6f}")
    print(f"||W' r_hat||_2 after ablation        : {res['norm_Wprime_r_after']:.2e}")
    print(f"Orthogonal x_perp max abs error      : {res['perp_max_abs_err']:.2e}")
    print(f"Correlated x_corr (cos=0.6) rel err  : {res['corr_relative_output_err']:.2%}")


if __name__ == "__main__":
    main()
