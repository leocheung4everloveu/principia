"""Deterministic verification tests for Unit T00/002 (Pure Python + PyTorch)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path


def _load_local(module_name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


py_labs = _load_local("unit002_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit002_pytorch_replication", "pytorch_replication.py")


def test_lab_1_identities_support_blowup_and_dpi() -> None:
    rows = py_labs.lab_1a_entropy_kl_identities()
    for row in rows:
        assert row["identity_err"] < 1e-12
        assert row["D_KL"] >= -1e-12
    assert rows[0]["D_KL"] == 0.0

    dpi = py_labs.lab_1b_support_blowup_and_dpi()
    assert math.isinf(dpi["fwd_kl_zero_support"])
    assert math.isfinite(dpi["rev_kl_zero_support"])
    assert dpi["fwd_kl_tiny_support"] > 0.65
    # Strict Data Processing Inequality: H(X) >= I(X; Y) > I(X; Z)
    assert dpi["H_X"] >= dpi["I_X_Y"] > dpi["I_X_Z"] > 0.0


def test_lab_2_schulman_estimators_bias_variance_and_sign() -> None:
    est = py_labs.lab_2_schulman_kl_estimators(n_samples=8000, seed=42)
    large = est["large_drift"]
    # k1 and k3 are unbiased; k2 is biased when KL is large
    assert abs(large["k1_mean"] - large["true_kl"]) < 0.08
    assert abs(large["k3_mean"] - large["true_kl"]) < 0.08
    assert abs(large["k2_bias"]) > 0.10
    # k1 produces negative sample estimates; k3 is strictly non-negative
    assert large["k1_neg_frac"] > 0.10
    assert large["k3_neg_frac"] == 0.0


def test_lab_3_rare_base_rate_bayes_purity() -> None:
    # At base rate p=1%, FP=1%, FN=5%: purity drops below 50%!
    p_99_judge = py_labs.posterior_purity(base_rate=0.01, eps_fp=0.01, eps_fn=0.05)
    assert 0.48 < p_99_judge < 0.50
    cap = py_labs.max_eps_fp_for_purity(base_rate=0.01, target_tau=0.95, eps_fn=0.05)
    assert abs(cap - 0.00050505) < 1e-6


def test_exp_a_forward_vs_reverse_kl_mode_covering_vs_seeking() -> None:
    out = pt_labs.exp_a_forward_vs_reverse_kl(steps=500, batch_size=256, seed=42, save_plot=False)
    by_key = {(s["mode"], s["init_mu"]): s for s in out["students"]}
    fwd = by_key[("forward_kl", 1.0)]
    rev_pos = by_key[("reverse_kl_reparam", 0.6)]
    rev_neg = by_key[("reverse_kl_reparam", -0.6)]
    rev_broken = by_key[("reverse_kl_broken_detach", 0.6)]

    # Forward KL covers both modes -> mean near 0, wide std ~3, high valley mass (>20%)
    assert abs(fwd["final_mu"]) < 0.35
    assert fwd["final_std"] > 2.5
    assert fwd["valley_hallucination_mass"] > 0.20

    # Reverse KL locks onto +3 or -3 with negligible valley mass (<1%)
    assert abs(rev_pos["final_mu"] - 3.0) < 0.25
    assert abs(rev_neg["final_mu"] + 3.0) < 0.25
    assert rev_pos["valley_hallucination_mass"] < 0.01

    # Broken detached reverse KL fails to lock onto either mode
    assert abs(rev_broken["final_mu"] - 3.0) > 1.0


def test_exp_b_kl_estimator_direct_autograd_gradient_theorem() -> None:
    out = pt_labs.exp_b_kl_estimators_and_grad_trap(
        vocab_size=64, mc_samples=3000, opt_steps=120, opt_batch=256, seed=42, save_plot=False
    )
    g = out["direct_autograd_checks"]
    # k2.backward() aligns with exact REVERSE KL grad; k3.backward() aligns with exact FORWARD KL grad!
    assert g["k2"]["cos_with_exact_reverse_kl_grad"] > 0.95
    assert g["k3"]["cos_with_exact_forward_kl_grad"] > 0.95
    # k1.backward() has near-zero expected gradient (noise only) -> fails to collapse KL
    init_kl = out["initial_true_kl_before_opt"]
    final_kl = out["final_true_kl_after_opt"]
    assert final_kl["k2"] < 0.05
    assert final_kl["k3"] < 0.05
    assert final_kl["k1"] > init_kl * 0.8


def test_exp_c_rare_base_rate_verifier_poisoning() -> None:
    out = pt_labs.exp_c_bayes_verifier_poisoning(
        n_actions=100, fp_rates=(0.0, 0.0005, 0.01, 0.05), rounds=60, rollouts_per_round=1000, seed=42, save_plot=False
    )
    iid = {r["eps_fp"]: r for r in out["iid_random_fp"]}
    sys_bias = {r["eps_fp"]: r for r in out["systematic_bias_fp"]}

    # Regime 1 (i.i.d. random FP): even 5% random FP averages out across 99 wrong actions -> >90%
    assert iid[0.0]["final_true_acc"] > 0.90
    assert iid[0.05]["final_true_acc"] > 0.90

    # Regime 2 (Systematic / exploitable bias with SAME global FP budget):
    # - FP=0% and Bayes-capped FP=0.05% still amplify cleanly to >90%
    assert sys_bias[0.0]["final_true_acc"] > 0.90
    assert sys_bias[0.0005]["final_true_acc"] > 0.90
    # - Global FP=5% (5 exploitable shortcuts) hijacks the policy!
    assert sys_bias[0.05]["final_true_acc"] < 0.35
    assert sys_bias[0.05]["final_hack_mass"] > 0.60
    # - Even global FP=1% ("99% accurate judge") loses substantial probability mass to the exploit slot
    assert sys_bias[0.01]["final_hack_mass"] > 0.30
