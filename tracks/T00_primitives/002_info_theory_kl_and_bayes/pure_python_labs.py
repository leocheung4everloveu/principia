"""
Unit T00/002 (Tier 1): Pure-Python Zero-Dependency Labs
Information Theory, Forward vs Reverse KL, Data Processing Inequality (DPI),
Schulman k1/k2/k3 KL Estimators, and Rare-Base-Rate Bayesian Verifier Limits.

Run directly with Python 3.8+ standard library only:
    python3 tracks/T00_primitives/002_info_theory_kl_and_bayes/pure_python_labs.py
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# Core information-theoretic primitives (nats and bits)
# ---------------------------------------------------------------------------

def entropy_nats(p: Sequence[float]) -> float:
    return -sum(pi * math.log(pi) for pi in p if pi > 0.0)


def cross_entropy_nats(p: Sequence[float], q: Sequence[float]) -> float:
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            if qi <= 0.0:
                return float("inf")
            total -= pi * math.log(qi)
    return total


def kl_nats(p: Sequence[float], q: Sequence[float]) -> float:
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            if qi <= 0.0:
                return float("inf")
            total += pi * math.log(pi / qi)
    return total


def mutual_info_nats(joint: Sequence[Sequence[float]]) -> float:
    """Mutual information I(X; Y) from a 2D joint probability table P(X=i, Y=j)."""
    rows = len(joint)
    cols = len(joint[0])
    px = [sum(joint[i]) for i in range(rows)]
    py = [sum(joint[i][j] for i in range(rows)) for j in range(cols)]
    mi = 0.0
    for i in range(rows):
        for j in range(cols):
            pxy = joint[i][j]
            if pxy > 0.0:
                mi += pxy * math.log(pxy / (px[i] * py[j]))
    return mi


# ---------------------------------------------------------------------------
# Lab 1A: Entropy, Cross-Entropy, KL Identity & Perplexity
# ---------------------------------------------------------------------------

def lab_1a_entropy_kl_identities() -> List[Dict[str, float]]:
    P = [0.70, 0.20, 0.07, 0.03]
    candidates = [
        ("exact_Q_eq_P", [0.70, 0.20, 0.07, 0.03]),
        ("close_Q", [0.65, 0.22, 0.09, 0.04]),
        ("uniform_Q", [0.25, 0.25, 0.25, 0.25]),
        ("confident_wrong_Q", [0.10, 0.10, 0.10, 0.70]),
    ]
    h_p = entropy_nats(P)
    rows: List[Dict[str, float]] = []
    for name, Q in candidates:
        ce = cross_entropy_nats(P, Q)
        kl = kl_nats(P, Q)
        rows.append(
            {
                "name": name,
                "H_P": h_p,
                "D_KL": kl,
                "H_P_Q": ce,
                "identity_err": abs(ce - (h_p + kl)),
                "ppl": math.exp(ce),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Lab 1B (Break-It #1): Support Zero-Probability Blowup & DPI Markov Chain
# ---------------------------------------------------------------------------

def lab_1b_support_blowup_and_dpi() -> Dict[str, float]:
    """
    1. Break-It: Assigning q(x) = 0 (or 1e-12) where p(x) = 0.03 blows up Forward KL,
       whereas Reverse KL D_KL(Q || P) remains finite because 0 * log(0) = 0.
    2. DPI: Construct Markov chain X -> Y -> Z where X in {0,1,2,3}, Y is X through
       a symmetric noisy channel (noise=0.15), and Z = Y // 2 (deterministic summary).
       Verify strict inequality I(X; Z) <= I(X; Y) <= H(X).
    """
    P = [0.70, 0.20, 0.07, 0.03]
    Q_zero = [0.72, 0.21, 0.07, 0.0]
    Q_tiny = [0.72, 0.21, 0.07 - 1e-12, 1e-12]

    fwd_zero = kl_nats(P, Q_zero)
    rev_zero = kl_nats(Q_zero, P)
    fwd_tiny = kl_nats(P, Q_tiny)

    # Markov chain X -> Y -> Z
    px = [0.25, 0.25, 0.25, 0.25]
    noise = 0.15
    # Channel P(Y=j | X=i)
    p_y_given_x = [
        [(1.0 - noise) if i == j else noise / 3.0 for j in range(4)]
        for i in range(4)
    ]
    joint_xy = [[px[i] * p_y_given_x[i][j] for j in range(4)] for i in range(4)]

    # Deterministic lossy compression Z = Y // 2 (maps 4 symbols -> 2 summary buckets)
    joint_xz = [
        [joint_xy[i][0] + joint_xy[i][1], joint_xy[i][2] + joint_xy[i][3]]
        for i in range(4)
    ]

    h_x = entropy_nats(px)
    i_xy = mutual_info_nats(joint_xy)
    i_xz = mutual_info_nats(joint_xz)

    return {
        "fwd_kl_zero_support": fwd_zero,
        "rev_kl_zero_support": rev_zero,
        "fwd_kl_tiny_support": fwd_tiny,
        "H_X": h_x,
        "I_X_Y": i_xy,
        "I_X_Z": i_xz,
        "info_lost_by_summary": i_xy - i_xz,
    }


# ---------------------------------------------------------------------------
# Lab 2: Schulman k1 / k2 / k3 Monte Carlo KL Estimators + Break-It
# ---------------------------------------------------------------------------

def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += p
        if u <= acc:
            return idx
    return len(probs) - 1


def lab_2_schulman_kl_estimators(
    n_samples: int = 8000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Estimate Reverse KL D_KL(P || Q) using samples x ~ P and log-ratio log_r = log(q(x)/p(x)):
      - k1 = -log_r                  (unbiased, HIGH variance, takes negative values!)
      - k2 = 0.5 * (log_r)^2         (always >= 0, low variance, BIASED at large KL!)
      - k3 = (r - 1) - log_r         (unbiased, always >= 0, low variance; GRPO standard)
    """
    rng = random.Random(seed)
    # Two regimes: small drift vs large drift between policy P and reference Q
    regimes: Dict[str, Tuple[List[float], List[float]]] = {
        "small_drift": ([0.45, 0.30, 0.15, 0.10], [0.40, 0.32, 0.16, 0.12]),
        "large_drift": ([0.75, 0.18, 0.05, 0.02], [0.15, 0.25, 0.30, 0.30]),
    }

    summary: Dict[str, Dict[str, float]] = {}
    for name, (P, Q) in regimes.items():
        true_kl = kl_nats(P, Q)
        k1_vals: List[float] = []
        k2_vals: List[float] = []
        k3_vals: List[float] = []
        for _ in range(n_samples):
            x = _sample_categorical(P, rng)
            r = Q[x] / P[x]
            log_r = math.log(r)
            k1_vals.append(-log_r)
            k2_vals.append(0.5 * log_r * log_r)
            k3_vals.append((r - 1.0) - log_r)

        def stats(vals: Sequence[float]) -> Tuple[float, float, float]:
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            neg_frac = sum(1 for v in vals if v < 0.0) / len(vals)
            return mean, math.sqrt(var), neg_frac

        k1_m, k1_s, k1_neg = stats(k1_vals)
        k2_m, k2_s, k2_neg = stats(k2_vals)
        k3_m, k3_s, k3_neg = stats(k3_vals)

        summary[name] = {
            "true_kl": true_kl,
            "k1_mean": k1_m,
            "k1_std": k1_s,
            "k1_neg_frac": k1_neg,
            "k2_mean": k2_m,
            "k2_std": k2_s,
            "k2_bias": k2_m - true_kl,
            "k3_mean": k3_m,
            "k3_std": k3_s,
            "k3_neg_frac": k3_neg,
            "k3_bias": k3_m - true_kl,
        }
    return summary


# ---------------------------------------------------------------------------
# Lab 3: Rare-Base-Rate Bayesian Posterior Purity & Hard False-Positive Cap
# ---------------------------------------------------------------------------

def posterior_purity(base_rate: float, eps_fp: float, eps_fn: float = 0.05) -> float:
    tp = (1.0 - eps_fn) * base_rate
    fp = eps_fp * (1.0 - base_rate)
    return tp / (tp + fp)


def max_eps_fp_for_purity(base_rate: float, target_tau: float = 0.95, eps_fn: float = 0.05) -> float:
    return ((1.0 - target_tau) / target_tau) * (base_rate / (1.0 - base_rate)) * (1.0 - eps_fn)


def lab_3_bayes_rare_base_rate(
    base_rates: Sequence[float] = (0.20, 0.05, 0.01, 0.002),
    fp_rates: Sequence[float] = (0.05, 0.01, 0.001, 0.0005),
    eps_fn: float = 0.05,
    target_tau: float = 0.95,
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for p in base_rates:
        row: Dict[str, float] = {
            "base_rate": p,
            "max_fp_for_95_purity": max_eps_fp_for_purity(p, target_tau=target_tau, eps_fn=eps_fn),
        }
        for fp in fp_rates:
            row[f"purity_fp_{fp}"] = posterior_purity(p, fp, eps_fn=eps_fn)
        rows.append(row)
    return rows


def main() -> None:
    print("=== [Lab 1A] Shannon Entropy, Cross-Entropy, KL Identity & Perplexity ===")
    print(f"{'Candidate':<18} | {'H(P)':>7} | {'D_KL':>7} | {'H(P,Q)':>7} | {'PPL':>7} | {'Id Err':>9}")
    print("-" * 70)
    for row in lab_1a_entropy_kl_identities():
        print(
            f"{row['name']:<18} | {row['H_P']:>7.4f} | {row['D_KL']:>7.4f} | "
            f"{row['H_P_Q']:>7.4f} | {row['ppl']:>7.3f} | {row['identity_err']:>9.2e}"
        )

    print("\n=== [Lab 1B · Break-It] Support-Zero Blowup & Data Processing Inequality (DPI) ===")
    dpi = lab_1b_support_blowup_and_dpi()
    print(f"Forward KL(P || Q_zero) [support mismatch] : {dpi['fwd_kl_zero_support']}")
    print(f"Reverse KL(Q_zero || P) [zero-forcing ok]  : {dpi['rev_kl_zero_support']:.4f} nats")
    print(f"Forward KL(P || Q_1e-12) [clipped epsilon] : {dpi['fwd_kl_tiny_support']:.4f} nats")
    print(f"DPI Chain X -> Y -> Z: H(X)={dpi['H_X']:.4f} >= I(X;Y)={dpi['I_X_Y']:.4f} >= I(X;Z)={dpi['I_X_Z']:.4f} nats")

    print("\n=== [Lab 2] Schulman k1 / k2 / k3 Monte Carlo KL Estimators (N=8000) ===")
    est = lab_2_schulman_kl_estimators()
    for name, r in est.items():
        print(f"\n  Regime: {name} (True D_KL(P||Q) = {r['true_kl']:.4f} nats)")
        print(f"    k1 = -log(r)        : mean={r['k1_mean']:.4f}, std={r['k1_std']:.4f}, neg_frac={r['k1_neg_frac']:.1%}")
        print(f"    k2 = 0.5*(log r)^2  : mean={r['k2_mean']:.4f}, std={r['k2_std']:.4f}, bias={r['k2_bias']:+.4f}")
        print(f"    k3 = (r-1) - log(r) : mean={r['k3_mean']:.4f}, std={r['k3_std']:.4f}, neg_frac={r['k3_neg_frac']:.1%}, bias={r['k3_bias']:+.4f}")

    print("\n=== [Lab 3] Rare-Base-Rate Bayesian Verifier Purity (eps_FN=5%) ===")
    fp_rates = (0.05, 0.01, 0.001, 0.0005)
    header = f"{'Base p':>7} | " + " | ".join(f"FP={fp*100:5.2f}%" for fp in fp_rates) + " | Max FP for 95%"
    print(header)
    print("-" * len(header))
    for row in lab_3_bayes_rare_base_rate(fp_rates=fp_rates):
        vals = " | ".join(f"{row[f'purity_fp_{fp}']:>9.2%}" for fp in fp_rates)
        print(f"{row['base_rate']:>7.1%} | {vals} | {row['max_fp_for_95_purity']*100:>13.4f}%")


if __name__ == "__main__":
    main()
