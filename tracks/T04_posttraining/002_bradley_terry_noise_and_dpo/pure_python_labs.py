"""
Unit T04/002 (Tier 1 — Zero-Dependency Pure Python):
Bradley-Terry Fisher Information Decay under Label Noise & DPO Likelihood Displacement

Labs:
  1. Exact Bradley-Terry Fisher Information decay I_eps(delta) & Cramér-Rao sample inflation
  2. Monte Carlo 1D BT MLE: Naive BT Shrinkage Bias (Break-It #1) vs Unbiased Noise-Channel MLE
  3. Exact DPO closed-form RL equivalence & Softmax Likelihood Displacement geometry (DPO vs DPOP)

Zero external dependencies (Python 3.8+ standard library only).
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import principia as pr

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def lab_1_bt_fisher_decay_and_crlb_audit() -> Dict[str, object]:
    """Verify exact Fisher Information decay under symmetric label flip rate eps in [0, 0.5)."""
    eps_grid = [0.0, 0.05, 0.10, 0.20, 0.25, 0.35, 0.45]
    rows: List[Dict[str, float]] = []
    max_identity_err = 0.0

    for eps in eps_grid:
        i_d0 = pr.bt_fisher_info(0.0, noise_eps=eps)
        i0_d0 = pr.bt_fisher_info(0.0, noise_eps=0.0)
        ratio_d0 = i_d0 / i0_d0
        exact_closed = (1.0 - 2.0 * eps) ** 2
        max_identity_err = max(max_identity_err, abs(ratio_d0 - exact_closed))

        i_d2 = pr.bt_fisher_info(2.0, noise_eps=eps)
        i0_d2 = pr.bt_fisher_info(2.0, noise_eps=0.0)
        ratio_d2 = i_d2 / i0_d2

        mult_d0 = pr.bt_sample_multiplier(0.0, noise_eps=eps)
        mult_d2 = pr.bt_sample_multiplier(2.0, noise_eps=eps)
        shrink_d5 = pr.bt_naive_mle_shrinkage(5.0, noise_eps=eps) if eps > 0.0 else 5.0

        rows.append(
            {
                "eps": eps,
                "fisher_d0": i_d0,
                "ratio_d0": ratio_d0,
                "closed_form_1_minus_2eps_sq": exact_closed,
                "sample_mult_d0": mult_d0,
                "ratio_d2": ratio_d2,
                "sample_mult_d2": mult_d2,
                "naive_mle_at_true_delta_5": shrink_d5,
            }
        )

    # Confirm easy pairs (delta=2.0) decay strictly faster than boundary pairs (delta=0.0) for eps > 0.
    faster_decay_easy_pairs = all(
        r["ratio_d2"] < r["ratio_d0"] for r in rows if r["eps"] > 0.0
    )

    return {
        "max_boundary_identity_err": max_identity_err,
        "faster_decay_at_delta2": faster_decay_easy_pairs,
        "sample_mult_at_eps_025_d0": pr.bt_sample_multiplier(0.0, 0.25),
        "sample_mult_at_eps_035_d0": pr.bt_sample_multiplier(0.0, 0.35),
        "naive_mle_ceiling_eps_020": pr.logit(0.80),
        "sweep": rows,
    }


def _solve_1d_bt_mle(k_wins: int, n_total: int, noise_eps: float, deconvolve: bool) -> float:
    """Closed-form / damped exact 1D MLE for a single pair comparison count (k_wins / n_total)."""
    # Laplace clip to prevent +-inf on finite-sample boundary draws (k=0 or k=n)
    p_hat = (k_wins + 0.5) / (n_total + 1.0)
    if not deconvolve or noise_eps == 0.0:
        return pr.logit(p_hat)
    # Exact noise-channel MLE satisfies q_eps(delta_hat) = p_hat => sigma(delta_hat) = (p_hat - eps) / (1 - 2*eps)
    s_hat = (p_hat - noise_eps) / (1.0 - 2.0 * noise_eps)
    s_hat = max(1e-4, min(1.0 - 1e-4, s_hat))
    return pr.logit(s_hat)


def lab_2_bt_mle_empirical_variance_and_deconvolution() -> Dict[str, object]:
    """Monte Carlo verification of naive BT shrinkage bias vs unbiased noise-channel MLE & CRLB."""
    true_delta = 1.5
    n_samples = 400
    n_trials = 600
    eps_list = [0.0, 0.15, 0.25, 0.35]
    rng = random.Random(42)

    results: List[Dict[str, float]] = []
    for eps in eps_list:
        q_obs = pr.bt_prob(true_delta, noise_eps=eps)
        naive_ests: List[float] = []
        deconv_ests: List[float] = []
        for _ in range(n_trials):
            k_wins = sum(1 for _ in range(n_samples) if rng.random() < q_obs)
            naive_ests.append(_solve_1d_bt_mle(k_wins, n_samples, eps, deconvolve=False))
            deconv_ests.append(_solve_1d_bt_mle(k_wins, n_samples, eps, deconvolve=True))

        mean_naive = sum(naive_ests) / n_trials
        mean_deconv = sum(deconv_ests) / n_trials
        var_deconv = sum((x - mean_deconv) ** 2 for x in deconv_ests) / (n_trials - 1)
        crlb_var = 1.0 / (n_samples * pr.bt_fisher_info(true_delta, noise_eps=eps))
        theo_naive_limit = pr.bt_naive_mle_shrinkage(true_delta, noise_eps=eps) if eps > 0.0 else true_delta

        results.append(
            {
                "eps": eps,
                "true_delta": true_delta,
                "naive_mean": mean_naive,
                "naive_theoretical_limit": theo_naive_limit,
                "naive_bias": mean_naive - true_delta,
                "deconv_mean": mean_deconv,
                "deconv_bias": mean_deconv - true_delta,
                "deconv_empirical_var": var_deconv,
                "crlb_theoretical_var": crlb_var,
                "var_to_crlb_ratio": var_deconv / crlb_var,
            }
        )

    return {
        "true_delta": true_delta,
        "n_samples": n_samples,
        "n_trials": n_trials,
        "noise_sweep": results,
    }


def _softmax_vec(zs: List[float]) -> List[float]:
    m = max(zs)
    exps = [math.exp(z - m) for z in zs]
    s = sum(exps)
    return [e / s for e in exps]


def lab_3_dpo_closed_form_and_displacement_geometry() -> Dict[str, object]:
    """Part A: Verify exact RLHF closed-form <-> DPO identity.
    Part B: Prove Softmax Likelihood Displacement (both u_w and u_l drop < 0!) vs DPOP fix.
    """
    # Part A: Exact closed-form KL-constrained RL optimum pi*(y) proportional to pi_ref(y) * exp(r(y)/beta)
    beta = 0.25
    pi_ref_a = [0.40, 0.35, 0.15, 0.10]
    true_r = [2.2, 0.4, -0.5, -1.1]
    unnorm = [p * math.exp(r / beta) for p, r in zip(pi_ref_a, true_r)]
    z_norm = sum(unnorm)
    pi_star = [u / z_norm for u in unnorm]

    # Implicit reward difference must recover true_r[i] - true_r[j] exactly (partition Z cancels!)
    max_closed_form_err = 0.0
    for i in range(4):
        for j in range(4):
            r_hat_diff = beta * (
                math.log(pi_star[i] / pi_ref_a[i]) - math.log(pi_star[j] / pi_ref_a[j])
            )
            max_closed_form_err = max(max_closed_form_err, abs(r_hat_diff - (true_r[i] - true_r[j])))

    # Part B: Linear-feature Softmax Likelihood Displacement (Pal et al., 2024; Razin et al., 2024)
    # 3 actions: y_w = (1.0, 0.2), y_l = (1.0, -0.2) [cos = 0.923], y_ood = (0.0, 1.5)
    feats: List[Tuple[float, float]] = [(1.0, 0.2), (1.0, -0.2), (0.0, 1.5)]
    theta_ref = (1.0, 0.0)  # base model prefers y_w, y_l equally over y_ood

    def policy_logprobs(theta: Tuple[float, float]) -> List[float]:
        zs = [theta[0] * f[0] + theta[1] * f[1] for f in feats]
        ps = _softmax_vec(zs)
        return [math.log(max(p, 1e-300)) for p in ps]

    ref_lps = policy_logprobs(theta_ref)

    def run_gd(dpop_lambda: float, lr: float = 0.8, steps: int = 80) -> Dict[str, float]:
        th0, th1 = theta_ref
        for _ in range(steps):
            lps = policy_logprobs((th0, th1))
            ps = [math.exp(lp) for lp in lps]
            u_w = lps[0] - ref_lps[0]
            u_l = lps[1] - ref_lps[1]
            eff_margin = beta * (u_w - u_l) - dpop_lambda * max(0.0, -u_w)
            w_sig = pr.sigmoid(-eff_margin)

            # Exact gradient of log pi(y_w) - log pi(y_l) wrt theta is simply (phi_w - phi_l)!
            g_diff0 = feats[0][0] - feats[1][0]
            g_diff1 = feats[0][1] - feats[1][1]

            # Exact gradient of log pi(y_w) wrt theta is phi_w - E_pi[phi]
            exp_f0 = sum(p * f[0] for p, f in zip(ps, feats))
            exp_f1 = sum(p * f[1] for p, f in zip(ps, feats))
            g_w0 = feats[0][0] - exp_f0
            g_w1 = feats[0][1] - exp_f1

            # d(-log sigmoid(eff_margin)) / d_theta = -sigmoid(-eff_margin) * d(eff_margin)/d_theta
            if dpop_lambda > 0.0 and u_w < 0.0:
                deff0 = beta * g_diff0 + dpop_lambda * g_w0
                deff1 = beta * g_diff1 + dpop_lambda * g_w1
            else:
                deff0 = beta * g_diff0
                deff1 = beta * g_diff1

            th0 += lr * w_sig * deff0
            th1 += lr * w_sig * deff1

        final_lps = policy_logprobs((th0, th1))
        final_ps = [math.exp(lp) for lp in final_lps]
        u_w_f = final_lps[0] - ref_lps[0]
        u_l_f = final_lps[1] - ref_lps[1]
        return {
            "final_u_w": u_w_f,
            "final_u_l": u_l_f,
            "final_margin": beta * (u_w_f - u_l_f),
            "final_p_chosen": final_ps[0],
            "final_p_rejected": final_ps[1],
            "final_p_ood": final_ps[2],
        }

    std_dpo = run_gd(dpop_lambda=0.0)
    dpop_fix = run_gd(dpop_lambda=1.5)

    return {
        "max_closed_form_rl_dpo_err": max_closed_form_err,
        "ref_probs": [math.exp(lp) for lp in ref_lps],
        "standard_dpo": std_dpo,
        "dpop_fix": dpop_fix,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    r1 = lab_1_bt_fisher_decay_and_crlb_audit()
    r2 = lab_2_bt_mle_empirical_variance_and_deconvolution()
    r3 = lab_3_dpo_closed_form_and_displacement_geometry()

    summary = {"lab1": r1, "lab2": r2, "lab3": r3}
    out_path = ARTIFACTS_DIR / "pure_python_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 74)
    print("T04/002 Tier 1 (Pure Python) — BT Fisher Decay & DPO Displacement")
    print("=" * 74)
    print(
        f"[Lab 1] Boundary identity err={r1['max_boundary_identity_err']:.2e} | "
        f"Sample mult: eps=0.25 -> {r1['sample_mult_at_eps_025_d0']:.2f}x, "
        f"eps=0.35 -> {r1['sample_mult_at_eps_035_d0']:.2f}x | "
        f"Easy-pair faster decay={r1['faster_decay_at_delta2']}"
    )
    e25 = [x for x in r2["noise_sweep"] if x["eps"] == 0.25][0]
    print(
        f"[Lab 2] At eps=0.25 (true=1.50): Naive MLE={e25['naive_mean']:.3f} "
        f"(limit={e25['naive_theoretical_limit']:.3f}, bias={e25['naive_bias']:.3f}) vs "
        f"Deconv MLE={e25['deconv_mean']:.3f} (var/CRLB={e25['var_to_crlb_ratio']:.3f})"
    )
    print(
        f"[Lab 3] Closed-form RL=DPO err={r3['max_closed_form_rl_dpo_err']:.2e} | "
        f"Std DPO: u_w={r3['standard_dpo']['final_u_w']:.3f}, P(ood)={r3['standard_dpo']['final_p_ood']:.3f} vs "
        f"DPOP: u_w={r3['dpop_fix']['final_u_w']:.3f}, P(chosen)={r3['dpop_fix']['final_p_chosen']:.3f}, "
        f"P(ood)={r3['dpop_fix']['final_p_ood']:.3f}"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
