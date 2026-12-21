"""
Unit T00/004 (Tier 1): Pure-Python Zero-Dependency Labs
Open-Loop vs Closed-Loop Control Damping, Explicit FSM Guardrails,
Wald vs Wilson CI Boundary Collapse, Skewed Cohen's Kappa Paradox,
and Unbiased pass@k (Jensen Bias) vs pass^k Reliability Gap.

Run directly with Python 3.8+ standard library only:
    python3 tracks/T00_primitives/004_control_eval_and_pass_k/pure_python_labs.py
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# Lab 1: Open-Loop Decay vs Closed-Loop Damping + Break-It (Imperfect Verifier)
# ---------------------------------------------------------------------------

def closed_loop_step_success(p: float, max_retries: int, verifier_fp: float = 0.0) -> float:
    """
    Exact single-step true-success probability under up to `max_retries` attempts
    when the verifier has false-positive rate `verifier_fp` (zero FN assumed):
      - On each attempt:
        * True success (prob p) -> accepted -> step succeeds!
        * Wrong & falsely accepted (prob (1-p)*fp) -> step terminates in CORRUPTED state!
        * Wrong & rejected (prob (1-p)*(1-fp)) -> retry (if attempts remain).
      - Geometric sum over m attempts:
        P_step_true = p * (1 - q^m) / (1 - q),  where q = (1 - p) * (1 - fp).
    Notice: when fp > 0, even as m -> inf, P_step_true saturates at p / (p + (1-p)*fp) < 1!
    """
    q = (1.0 - p) * (1.0 - verifier_fp)
    if abs(1.0 - q) < 1e-15:
        return 0.0
    return p * (1.0 - (q ** max_retries)) / (1.0 - q)


def lab_1_control_and_fsm(
    p: float = 0.93,
    horizons: Sequence[int] = (5, 10, 20, 50),
) -> Dict[str, object]:
    rows: List[Dict[str, float]] = []
    for T in horizons:
        open_p = p ** T
        closed_perfect_m3 = closed_loop_step_success(p, max_retries=3, verifier_fp=0.0) ** T
        # Break-It #1: verifier with 5% false positive rate leaks corrupted states despite m=5 retries!
        closed_leaky_m5 = closed_loop_step_success(p, max_retries=5, verifier_fp=0.05) ** T
        rows.append(
            {
                "T": float(T),
                "open_loop": open_p,
                "closed_perfect_m3": closed_perfect_m3,
                "closed_leaky_fp5_m5": closed_leaky_m5,
            }
        )

    # Explicit FSM invariant guardrail test
    class PaymentFSM:
        TRANSITIONS = {
            "DRAFT": {"SUBMIT"},
            "SUBMITTED": {"APPROVE", "REJECT"},
            "APPROVED": set(),
        }

        def __init__(self, hard_limit: float) -> None:
            self.state = "DRAFT"
            self.hard_limit = hard_limit

        def apply(self, action: str, amount: float) -> Tuple[bool, str]:
            if action not in self.TRANSITIONS[self.state]:
                return False, f"illegal_transition:{self.state}->{action}"
            if action == "APPROVE" and amount > self.hard_limit:
                return False, f"invariant_violation:{amount}>{self.hard_limit}"
            self.state = {"SUBMIT": "SUBMITTED", "APPROVE": "APPROVED", "REJECT": "DRAFT"}[action]
            return True, f"ok:{self.state}"

    fsm = PaymentFSM(hard_limit=1000.0)
    fsm_trace = [
        (act, amt, *fsm.apply(act, amt))
        for act, amt in [
            ("APPROVE", 500.0),    # blocked: cannot skip SUBMIT
            ("SUBMIT", 5000.0),    # ok -> SUBMITTED
            ("APPROVE", 5000.0),   # blocked: exceeds hard_limit
            ("APPROVE", 800.0),    # ok -> APPROVED
            ("APPROVE", 100.0),    # blocked: terminal state
        ]
    ]
    return {"survival_rows": rows, "fsm_trace": fsm_trace}


# ---------------------------------------------------------------------------
# Lab 2: Wald vs Wilson CI Boundary Collapse (Break-It #2) & Skewed Kappa Paradox
# ---------------------------------------------------------------------------

def wald_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    p = k / n
    half = z * math.sqrt(p * (1.0 - p) / n)
    return p - half, p + half


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return center - half, center + half


def cohen_kappa_2x2(tp: int, fp: int, fn: int, tn: int) -> Tuple[float, float, float]:
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pa_pos, pb_pos = (tp + fn) / n, (tp + fp) / n
    pa_neg, pb_neg = (fp + tn) / n, (fn + tn) / n
    pe = pa_pos * pb_pos + pa_neg * pb_neg
    return po, pe, (po - pe) / (1.0 - pe)


def lab_2_ci_coverage_and_kappa(
    p_true: float = 0.95,
    n_sample: int = 20,
    trials: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Break-It #2: At p_true = 0.95, n = 20, P(K = 20) = 0.95^20 = 35.85%!
    Whenever K = 20, Wald CI collapses to zero-width [1.0, 1.0] and MISSES p_true=0.95,
    crashing empirical 95% coverage to ~64%, while Wilson stays near 95%!
    """
    rng = random.Random(seed)
    wald_hits = 0
    wilson_hits = 0
    zero_width_wald = 0
    for _ in range(trials):
        k = sum(1 for _ in range(n_sample) if rng.random() < p_true)
        w_lo, w_hi = wald_ci(k, n_sample)
        s_lo, s_hi = wilson_ci(k, n_sample)
        if w_lo == w_hi:
            zero_width_wald += 1
        if w_lo <= p_true <= w_hi:
            wald_hits += 1
        if s_lo <= p_true <= s_hi:
            wilson_hits += 1

    po_skew, pe_skew, k_skew = cohen_kappa_2x2(tp=820, fp=70, fn=80, tn=30)
    po_cal, pe_cal, k_cal = cohen_kappa_2x2(tp=890, fp=10, fn=10, tn=90)

    return {
        "p_true": p_true,
        "n_sample": float(n_sample),
        "wald_coverage": wald_hits / trials,
        "wilson_coverage": wilson_hits / trials,
        "wald_zero_width_frac": zero_width_wald / trials,
        "skew_po": po_skew,
        "skew_pe": pe_skew,
        "skew_kappa": k_skew,
        "calibrated_po": po_cal,
        "calibrated_kappa": k_cal,
    }


# ---------------------------------------------------------------------------
# Lab 3: Unbiased pass@k (Chen et al. 2021) vs Naive Plug-In & pass^k Gap
# ---------------------------------------------------------------------------

def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    # 1 - comb(n - c, k) / comb(n, k) computed in stable product form
    prod = 1.0
    for i in range(k):
        prod *= (n - c - i) / (n - i)
    return 1.0 - prod


def lab_3_pass_at_k_vs_pass_pow_k(
    p_true: float = 0.25,
    n_rollouts: int = 10,
    k: int = 5,
    trials: int = 15000,
    seed: int = 42,
) -> Dict[str, object]:
    """Verify Jensen negative bias of naive plug-in 1-(1-c/N)^k vs Chen et al. unbiased estimator."""
    rng = random.Random(seed)
    true_pass_at_k = 1.0 - (1.0 - p_true) ** k
    unbiased_vals: List[float] = []
    naive_vals: List[float] = []
    for _ in range(trials):
        c = sum(1 for _ in range(n_rollouts) if rng.random() < p_true)
        unbiased_vals.append(unbiased_pass_at_k(n_rollouts, c, k))
        naive_vals.append(1.0 - (1.0 - c / n_rollouts) ** k)

    unbiased_mean = sum(unbiased_vals) / trials
    naive_mean = sum(naive_vals) / trials

    gap_matrix: List[Dict[str, float]] = []
    for p in (0.70, 0.80, 0.90, 0.95):
        gap_matrix.append(
            {
                "p": p,
                "pass_at_3": 1.0 - (1.0 - p) ** 3,
                "pass_pow_3": p ** 3,
                "gap_3": (1.0 - (1.0 - p) ** 3) - (p ** 3),
                "pass_at_5": 1.0 - (1.0 - p) ** 5,
                "pass_pow_5": p ** 5,
                "gap_5": (1.0 - (1.0 - p) ** 5) - (p ** 5),
            }
        )

    return {
        "true_pass_at_k": true_pass_at_k,
        "unbiased_mean": unbiased_mean,
        "unbiased_bias": unbiased_mean - true_pass_at_k,
        "naive_mean": naive_mean,
        "naive_jensen_bias": naive_mean - true_pass_at_k,
        "gap_matrix": gap_matrix,
    }


def main() -> None:
    print("=== [Lab 1 · Break-It #1] Open-Loop vs Closed-Loop (Perfect vs 5% Leaky Verifier) ===")
    c_res = lab_1_control_and_fsm()
    print(f"{'T':>4} | {'Open p^T':>10} | {'Closed (FP=0, m=3)':>18} | {'Break-It (FP=5%, m=5)':>21}")
    print("-" * 62)
    for r in c_res["survival_rows"]:  # type: ignore[union-attr]
        print(
            f"{int(r['T']):>4} | {r['open_loop']:>9.2%} | "
            f"{r['closed_perfect_m3']:>17.2%} | {r['closed_leaky_fp5_m5']:>20.2%}"
        )
    print("\nExplicit PaymentFSM Guardrail Trace:")
    for act, amt, ok, msg in c_res["fsm_trace"]:  # type: ignore[union-attr]
        print(f"  {act:<7} amt={amt:>6.1f} -> ok={str(ok):<5} ({msg})")

    print("\n=== [Lab 2 · Break-It #2] Wald vs Wilson 95% Coverage (p=0.95, n=20) & Kappa Paradox ===")
    ci = lab_2_ci_coverage_and_kappa()
    print(f"Wald   95% empirical coverage : {ci['wald_coverage']:.2%} (zero-width CI frac = {ci['wald_zero_width_frac']:.2%})")
    print(f"Wilson 95% empirical coverage : {ci['wilson_coverage']:.2%}")
    print(f"Skewed Judge Paradox          : P_o={ci['skew_po']:.1%}, P_e={ci['skew_pe']:.1%}, kappa={ci['skew_kappa']:.3f}")
    print(f"Calibrated Atomic Rubric      : P_o={ci['calibrated_po']:.1%}, kappa={ci['calibrated_kappa']:.3f}")

    print("\n=== [Lab 3] Unbiased pass@5 vs Naive Plug-In (p=0.25, N=10, k=5) & pass@k / pass^k Gap ===")
    pm = lab_3_pass_at_k_vs_pass_pow_k()
    print(f"True pass@5                   : {pm['true_pass_at_k']:.4f}")
    print(f"Chen et al. Unbiased Mean     : {pm['unbiased_mean']:.4f} (bias={pm['unbiased_bias']:+.4f})")
    print(f"Naive Plug-In Mean (Jensen)   : {pm['naive_mean']:.4f} (bias={pm['naive_jensen_bias']:+.4f})")
    print(f"\n{'p':>6} | {'pass@3':>8} | {'pass^3':>8} | {'Gap(k=3)':>9} | {'pass@5':>8} | {'pass^5':>8}")
    print("-" * 58)
    for r in pm["gap_matrix"]:  # type: ignore[union-attr]
        print(
            f"{r['p']:>5.0%} | {r['pass_at_3']:>7.2%} | {r['pass_pow_3']:>7.2%} | "
            f"{r['gap_3']*100:>7.2f}pp | {r['pass_at_5']:>7.2%} | {r['pass_pow_5']:>7.2%}"
        )


if __name__ == "__main__":
    main()
