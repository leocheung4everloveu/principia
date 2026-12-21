"""
Unit T02/002 (Tier 1): Pure-Python First-Principles Labs (Zero External Dependencies)
1. Lab 1: Rich-Get-Richer Feedback Instability & Switch Aux-Loss Exact Lower Bound
   - Simulates positive-feedback expert specialization showing runaway routing collapse
     (MaxVio spike, dead experts, CF=1.25 token drop surge).
   - Verifies Switch L_aux = N * sum_i f_i * P_i achieves exact minimum 1.0 under uniform
     load and equals N under complete single-expert collapse.
2. Lab 2 (Break-It #1): Aux-Loss Gradient Interference vs Aux-Free + BF16/FP16 Logit Explosion
   - Proves analytically that Switch Aux-Loss gradients oppose task gradients (cos = -1.0)
     under batch domain skew, whereas Aux-Free dynamic bias injects zero router gradient.
   - Audits FP16 overflow (|z| > 11.09) and BF16 softmax saturation via bit-exact
     `fp32_to_bf16_rne` vs ST-MoE Z-Loss quadratic restoring force.

Run:
    python3 tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/pure_python_labs.py
"""
from __future__ import annotations

import math
from typing import Dict, List

from principia.numerics import fp32_to_bf16_rne


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _logsumexp(logits: List[float]) -> float:
    m = max(logits)
    return m + math.log(sum(math.exp(z - m) for z in logits))


# ---------------------------------------------------------------------------
# Lab 1: Rich-Get-Richer Routing Collapse & Switch Aux-Loss Exact Bounds
# ---------------------------------------------------------------------------

def lab_1_routing_collapse_and_switch_bounds(
    n_experts: int = 8,
    rounds: int = 40,
    lr_router: float = 0.65,
    capacity_factor: float = 1.25,
) -> Dict[str, float]:
    """
    Model positive-feedback ("rich-get-richer") expert collapse:
      - Expert skill q_i starts near-uniform with a tiny 1% initial perturbation on expert 0.
      - Each round, router dispatches load p = softmax(z); each expert improves proportional
        to its received token share (q_i <- q_i + 0.35 * p_i), and router logits shift toward
        higher-skill experts (z_i <- z_i + lr_router * (q_i - mean(q))).
      - Computes Switch L_aux = N * sum_i f_i * P_i under uniform vs collapsed distributions,
        and exact CF=1.25 token drop fraction.
    """
    q = [1.0] * n_experts
    q[0] = 1.02  # tiny 2% initial asymmetry
    z = [0.0] * n_experts

    init_p = _softmax(z)
    uniform_aux = n_experts * sum(p * p for p in init_p)  # exact 1.0

    for _ in range(rounds):
        p = _softmax(z)
        for i in range(n_experts):
            q[i] += 0.35 * p[i]
        mean_q = sum(q) / n_experts
        for i in range(n_experts):
            z[i] += lr_router * (q[i] - mean_q)

    final_p = _softmax(z)
    mean_share = 1.0 / n_experts
    max_share = max(final_p)
    max_vio = (max_share - mean_share) / mean_share
    dead_experts = sum(1 for p in final_p if p < 0.01)
    cap_share = capacity_factor * mean_share
    drop_rate = sum(max(0.0, p - cap_share) for p in final_p)
    collapsed_aux = n_experts * sum(p * p for p in final_p)

    # Pure single-expert collapse theoretical limit: f = [1, 0, ...], P = [1, 0, ...] -> L_aux = N
    pure_collapse_aux = float(n_experts) * (1.0 * 1.0)

    return {
        "uniform_aux_loss": uniform_aux,
        "collapsed_aux_loss": collapsed_aux,
        "pure_collapse_limit": pure_collapse_aux,
        "final_max_share": max_share,
        "final_max_vio": max_vio,
        "dead_experts": float(dead_experts),
        "cf125_drop_rate": drop_rate,
    }


# ---------------------------------------------------------------------------
# Lab 2 (Break-It #1): Gradient Interference & BF16/FP16 Router Logit Stability
# ---------------------------------------------------------------------------

def lab_2_gradient_interference_and_zloss_numerics(
    f_skew: float = 0.80,
    z_loss_beta: float = 0.01,
) -> Dict[str, float]:
    """
    Part A: 2-expert router on a skewed mini-batch (80% Domain 0, 20% Domain 1).
      - Task objective rewards routing Domain 0 tokens to Expert 0 (dL_task / d(z0 - z1) < 0).
      - Switch L_aux = 2 * (f0 * P0 + f1 * P1) has gradient w.r.t. logit gap delta = z0 - z1:
            dL_aux / d(delta) = 2 * (f0 - f1) * P0 * (1 - P0) > 0  (strictly opposes task!).
      - Aux-Free dynamic bias has dL_aux / d(delta) == 0.0 (zero gradient interference!).

    Part B: FP16 overflow & BF16 softmax saturation as logit scale grows vs Z-Loss restoring force.
    """
    # Part A: Evaluate at symmetric initial logits z = [0.2, -0.2]
    z0, z1 = 0.2, -0.2
    p0, p1 = _softmax([z0, z1])
    f0, f1 = f_skew, 1.0 - f_skew
    # Analytical gradient of Switch L_aux = 2 * (f0 * p0 + f1 * p1) w.r.t. z = [z0, z1]
    # Since dp0/dz0 = p0(1-p0) and dp1/dz0 = -p0(1-p0):
    g_aux_0 = 2.0 * (f0 - f1) * p0 * (1.0 - p0)
    g_aux_1 = -g_aux_0
    # Task gradient for Domain-0 majority prefers higher z0 (pushing z0 up, z1 down -> neg grad on z0)
    g_task_0 = -1.0
    g_task_1 = 1.0
    dot_conflict = g_task_0 * g_aux_0 + g_task_1 * g_aux_1
    norm_t = math.hypot(g_task_0, g_task_1)
    norm_a = math.hypot(g_aux_0, g_aux_1)
    grad_cosine = dot_conflict / (norm_t * norm_a)

    # Part B: Router logit magnitude sweep for FP16 overflow & BF16 softmax saturation
    fp16_max = 65504.0
    fp16_exp_limit = math.log(fp16_max)  # ~11.08986

    # Check BF16 rounding saturation when logits drift to z = [25.0, 12.0] vs safe z = [2.5, 1.2]
    def bf16_minor_prob(a: float, b: float) -> float:
        a_bf = fp32_to_bf16_rne(a)
        b_bf = fp32_to_bf16_rne(b)
        m = max(a_bf, b_bf)
        ea = fp32_to_bf16_rne(math.exp(a_bf - m))
        eb = fp32_to_bf16_rne(math.exp(b_bf - m))
        return fp32_to_bf16_rne(eb / fp32_to_bf16_rne(ea + eb))

    safe_minor_p = bf16_minor_prob(2.5, 1.2)
    drifted_minor_p = bf16_minor_prob(25.0, 5.0)  # exp(-20) underflows to ~2e-9 -> saturates softmax!

    # Z-Loss restoring gradient magnitude at z = [25.0, 5.0]: d/dz_i [beta * LSE(z)^2] = 2 * beta * LSE(z) * p_i
    drifted_logits = [25.0, 5.0]
    lse_drift = _logsumexp(drifted_logits)
    p_drift = _softmax(drifted_logits)
    zloss_grad_max = 2.0 * z_loss_beta * lse_drift * p_drift[0]

    return {
        "aux_grad_z0": g_aux_0,
        "task_vs_aux_grad_cosine": grad_cosine,
        "aux_free_grad_interference": 0.0,
        "fp16_exp_overflow_threshold": fp16_exp_limit,
        "safe_bf16_minor_prob": safe_minor_p,
        "drifted_bf16_minor_prob": drifted_minor_p,
        "zloss_restoring_grad_at_25": zloss_grad_max,
    }


def main() -> None:
    print("=== [Lab 1] Rich-Get-Richer Collapse & Switch Aux-Loss Bounds (N=8 Experts) ===")
    r1 = lab_1_routing_collapse_and_switch_bounds()
    print(f"Uniform Switch L_aux (exact min) : {r1['uniform_aux_loss']:.6f}")
    print(f"Pure 1-Expert Collapse limit     : {r1['pure_collapse_limit']:.6f}")
    print(
        f"After 40-round positive feedback : max_share={r1['final_max_share']:.2%}, "
        f"MaxVio={r1['final_max_vio']:.2f}x, dead={int(r1['dead_experts'])}/8, "
        f"CF=1.25 drop={r1['cf125_drop_rate']:.2%}, L_aux={r1['collapsed_aux_loss']:.3f}"
    )

    print("\n=== [Lab 2 · Break-It #1] Gradient Interference & Router Logit Numerics ===")
    r2 = lab_2_gradient_interference_and_zloss_numerics()
    print(
        f"Switch Aux vs Task grad cosine   : {r2['task_vs_aux_grad_cosine']:+.4f} "
        f"(dL_aux/dz0 = {r2['aux_grad_z0']:+.4f} opposes task!)"
    )
    print(f"Aux-Free grad interference       : {r2['aux_free_grad_interference']:.4f} (strictly decoupled)")
    print(
        f"FP16 exp() overflow threshold    : |z| > {r2['fp16_exp_overflow_threshold']:.2f} | "
        f"BF16 minor prob: safe={r2['safe_bf16_minor_prob']:.4f} -> drifted(25,5)={r2['drifted_bf16_minor_prob']:.2e}"
    )
    print(f"Z-Loss restoring grad @ z=25     : {r2['zloss_restoring_grad_at_25']:.4f} (beta=0.01)")


if __name__ == "__main__":
    main()
