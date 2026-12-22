"""
Unit T04/004 (Tier 1 — Zero-Dependency Pure Python):
Forward vs Reverse KL Mode Geometry, Exposure Bias Compounding & INT4 Outlier Quantization

Labs:
  1. Exact 1D Bimodal Teacher: Forward KL (Mode-Covering Valley Hallucination) vs Reverse KL (Mode-Seeking)
  2. Exposure Bias Compounding Law: Offline BC/SFT O(eps * H^2) vs On-Policy Distillation O(eps * H)
  3. Symmetric INT4 Outlier Swamping (Per-Tensor PTQ Break-It) vs Groupwise INT4 SQNR Recovery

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


def lab_1_forward_vs_reverse_kl_bimodal_audit() -> Dict[str, object]:
    """Compare analytical moment-matched Forward-KL student vs mode-seeking Reverse-KL student
    on a symmetric bimodal teacher P = 0.5 N(-3, 0.6^2) + 0.5 N(+3, 0.6^2).
    """
    mode_sep = 3.0
    mode_sigma = 0.6

    # Exact analytical Forward-KL Gaussian optimum: moment matching mu = 0, sigma = sqrt(sep^2 + mode_sigma^2)
    fkl_sigma_opt = math.sqrt(mode_sep ** 2 + mode_sigma ** 2)
    fkl_student = pr.bimodal_gaussian_kl_audit(mu_s=0.0, sigma_s=fkl_sigma_opt, mode_sep=mode_sep, mode_sigma=mode_sigma)

    # Exact mode-seeking Reverse-KL Gaussian optimum: grid search over (mu_s, sigma_s)
    best_rkl = float("inf")
    best_mu, best_sig = 0.0, 1.0
    for mu_i in range(0, 41):
        mu_cand = mu_i * 0.1
        for sig_i in range(4, 35):
            sig_cand = sig_i * 0.1
            res = pr.bimodal_gaussian_kl_audit(mu_cand, sig_cand, mode_sep=mode_sep, mode_sigma=mode_sigma, n_grid=401)
            if res["reverse_kl"] < best_rkl:
                best_rkl = res["reverse_kl"]
                best_mu, best_sig = mu_cand, sig_cand

    rkl_student = pr.bimodal_gaussian_kl_audit(mu_s=best_mu, sigma_s=best_sig, mode_sep=mode_sep, mode_sigma=mode_sigma)

    return {
        "teacher_mode_sep": mode_sep,
        "teacher_mode_sigma": mode_sigma,
        "forward_kl_opt": {
            "mu": 0.0,
            "sigma": fkl_sigma_opt,
            "forward_kl": fkl_student["forward_kl"],
            "reverse_kl": fkl_student["reverse_kl"],
            "valley_hallucination_mass": fkl_student["student_valley_mass"],
        },
        "reverse_kl_opt": {
            "mu": best_mu,
            "sigma": best_sig,
            "forward_kl": rkl_student["forward_kl"],
            "reverse_kl": rkl_student["reverse_kl"],
            "valley_hallucination_mass": rkl_student["student_valley_mass"],
        },
        "valley_mass_reduction_factor": fkl_student["student_valley_mass"] / max(rkl_student["student_valley_mass"], 1e-12),
    }


def lab_2_exposure_bias_compounding_markov_audit() -> Dict[str, object]:
    """Verify Ross et al. (2011) O(eps * H^2) offline compounding vs O(eps * H) on-policy recovery."""
    step_eps = 0.06
    horizons = [2, 4, 8, 12, 16, 20]
    rng = random.Random(42)
    n_trials = 1500

    rows: List[Dict[str, float]] = []
    for h in horizons:
        ana = pr.exposure_bias_bounds(step_error=step_eps, horizon=h)
        # Monte Carlo simulation:
        #   Offline SFT: once derailed (prob eps), stays derailed with prob 0.95 (unseen recovery state)
        #   On-Policy OPD: once derailed (prob eps), recovers back on track with prob 0.92 (teacher feedback!)
        off_err_sum = 0.0
        on_err_sum = 0.0
        for _ in range(n_trials):
            derailed_off = False
            derailed_on = False
            for _t in range(h):
                if not derailed_off:
                    if rng.random() < step_eps:
                        derailed_off = True
                else:
                    if rng.random() < 0.05:  # rare lucky recovery
                        derailed_off = False
                if derailed_off:
                    off_err_sum += 1.0

                if not derailed_on:
                    if rng.random() < step_eps:
                        derailed_on = True
                else:
                    if rng.random() < 0.92:  # teacher-distilled on-policy recovery
                        derailed_on = False
                if derailed_on:
                    on_err_sum += 1.0

        off_emp = off_err_sum / n_trials
        on_emp = on_err_sum / n_trials
        rows.append(
            {
                "horizon": float(h),
                "analytical_offline_absorbing": ana["offline_absorbing_expected_errors"],
                "analytical_on_policy_linear": ana["on_policy_expected_errors"],
                "empirical_offline_sft_errors": off_emp,
                "empirical_on_policy_opd_errors": on_emp,
                "compounding_ratio": off_emp / max(on_emp, 1e-12),
            }
        )

    # Fit log-log horizon exponent of empirical cumulative errors (offline superlinear ~1.8 vs on-policy ~1.0)
    fit_off = pr.fit_power_law_log10([r["horizon"] for r in rows], [r["empirical_offline_sft_errors"] for r in rows])
    fit_on = pr.fit_power_law_log10([r["horizon"] for r in rows], [r["empirical_on_policy_opd_errors"] for r in rows])

    return {
        "step_eps": step_eps,
        "offline_horizon_exponent": fit_off["slope"],
        "on_policy_horizon_exponent": fit_on["slope"],
        "ratio_at_h20": rows[-1]["compounding_ratio"],
        "horizon_sweep": rows,
    }


def lab_3_int4_outlier_sqnr_and_groupwise_audit() -> Dict[str, object]:
    """Quantify INT4 per-tensor outlier swamping vs groupwise scaling (group_size = 16)."""
    rng = random.Random(42)
    clean_weights = [rng.gauss(0.0, 1.0) for _ in range(256)]
    outlier_weights = list(clean_weights)
    outlier_weights[0] = 14.0  # Single 14-sigma channel outlier (classic LLM weight/activation spike!)

    q_clean_pt = pr.symmetric_int_quantize_list(clean_weights, bits=4, group_size=None)
    q_out_pt = pr.symmetric_int_quantize_list(outlier_weights, bits=4, group_size=None)
    q_out_g16 = pr.symmetric_int_quantize_list(outlier_weights, bits=4, group_size=16)

    # Measure MSE specifically on the 255 normal weights (excluding index 0) to expose bystander damage!
    mse_normal_pt = sum((w - q) ** 2 for w, q in zip(outlier_weights[1:], q_out_pt["quantized"][1:])) / 255.0
    mse_normal_g16 = sum((w - q) ** 2 for w, q in zip(outlier_weights[1:], q_out_g16["quantized"][1:])) / 255.0

    return {
        "clean_per_tensor_sqnr_db": q_clean_pt["sqnr_db"],
        "outlier_per_tensor_sqnr_db": q_out_pt["sqnr_db"],
        "outlier_group16_sqnr_db": q_out_g16["sqnr_db"],
        "outlier_per_tensor_crushed_pm1_frac": q_out_pt["crushed_to_pm1_frac"],
        "outlier_group16_crushed_pm1_frac": q_out_g16["crushed_to_pm1_frac"],
        "bystander_mse_per_tensor": mse_normal_pt,
        "bystander_mse_group16": mse_normal_g16,
        "bystander_mse_reduction_x": mse_normal_pt / max(mse_normal_g16, 1e-12),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    r1 = lab_1_forward_vs_reverse_kl_bimodal_audit()
    r2 = lab_2_exposure_bias_compounding_markov_audit()
    r3 = lab_3_int4_outlier_sqnr_and_groupwise_audit()

    summary = {"lab1": r1, "lab2": r2, "lab3": r3}
    out_path = ARTIFACTS_DIR / "pure_python_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 74)
    print("T04/004 Tier 1 (Pure Python) — OPD KL Geometry, Exposure Bias & INT4")
    print("=" * 74)
    print(
        f"[Lab 1] Bimodal Valley Hallucination Mass: Forward-KL={r1['forward_kl_opt']['valley_hallucination_mass']*100:.1f}% "
        f"(mu={r1['forward_kl_opt']['mu']:.1f}, sig={r1['forward_kl_opt']['sigma']:.2f}) vs "
        f"Reverse-KL={r1['reverse_kl_opt']['valley_hallucination_mass']*100:.2f}% "
        f"(mu={r1['reverse_kl_opt']['mu']:.1f}, sig={r1['reverse_kl_opt']['sigma']:.2f}, "
        f"{r1['valley_mass_reduction_factor']:.1f}x lower)"
    )
    print(
        f"[Lab 2] Exposure Bias Horizon Exponent: Offline SFT={r2['offline_horizon_exponent']:.2f} (superlinear) vs "
        f"On-Policy OPD={r2['on_policy_horizon_exponent']:.2f} (linear) | "
        f"H=20 error ratio={r2['ratio_at_h20']:.2f}x"
    )
    print(
        f"[Lab 3] INT4 Outlier (14-sigma): Per-Tensor SQNR={r3['outlier_per_tensor_sqnr_db']:.2f} dB "
        f"(crushed_pm1={r3['outlier_per_tensor_crushed_pm1_frac']*100:.1f}%) vs "
        f"Group-16 SQNR={r3['outlier_group16_sqnr_db']:.2f} dB "
        f"(bystander MSE reduced {r3['bystander_mse_reduction_x']:.1f}x)"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
