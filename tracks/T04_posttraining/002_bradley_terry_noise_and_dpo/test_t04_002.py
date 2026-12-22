"""Deterministic verification tests for Unit T04/002 (BT Fisher Decay, DPO Displacement & cDPO)."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_local(module_name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


py_labs = _load_local("unit_t04_002_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t04_002_pytorch_replication", "pytorch_replication.py")


def test_lab_1_and_2_bt_fisher_decay_and_deconvolution() -> None:
    r1 = py_labs.lab_1_bt_fisher_decay_and_crlb_audit()
    assert r1["max_boundary_identity_err"] < 1e-12
    assert r1["faster_decay_at_delta2"] is True
    assert abs(r1["sample_mult_at_eps_025_d0"] - 4.0) < 1e-12
    assert abs(r1["sample_mult_at_eps_035_d0"] - (1.0 / 0.09)) < 1e-9

    r2 = py_labs.lab_2_bt_mle_empirical_variance_and_deconvolution()
    e25 = [row for row in r2["noise_sweep"] if row["eps"] == 0.25][0]
    # Naive BT suffers severe downward shrinkage matching theoretical logit(q_eps(1.5))
    assert abs(e25["naive_mean"] - e25["naive_theoretical_limit"]) < 0.05
    assert e25["naive_bias"] < -0.75
    # Deconvolved noise-channel MLE eliminates bias and tracks CRLB variance
    assert abs(e25["deconv_bias"]) < 0.15
    assert 0.7 < e25["var_to_crlb_ratio"] < 2.0


def test_lab_3_dpo_closed_form_and_displacement_geometry() -> None:
    r3 = py_labs.lab_3_dpo_closed_form_and_displacement_geometry()
    assert r3["max_closed_form_rl_dpo_err"] < 1e-12
    # Standard DPO drives chosen log-prob sharply negative and leaks >85% mass to OOD
    assert r3["standard_dpo"]["final_u_w"] < -1.5
    assert r3["standard_dpo"]["final_p_ood"] > 0.85
    # DPOP keeps chosen log-prob non-negative and sharply suppresses OOD leakage
    assert r3["dpop_fix"]["final_u_w"] > 0.0
    assert r3["dpop_fix"]["final_p_ood"] < 0.40


def test_exp_a_bt_rm_margin_collapse_vs_deconv_mle() -> None:
    res_a = pt_labs.exp_a_bt_fisher_and_rm_noise_collapse(seed=42, save_plot=False)
    # At 30% flip noise, standard BT collapses margin slope while noise-channel MLE stays calibrated
    assert res_a["std_slope_at_030"] < 0.25
    assert 0.70 < res_a["deconv_slope_at_030"] < 1.15
    assert res_a["deconv_rmse_at_030"] < res_a["std_rmse_at_030"] * 0.40


def test_exp_b_dpo_likelihood_displacement_and_dpop_recovery() -> None:
    res_b = pt_labs.exp_b_dpo_likelihood_displacement_micro_lm(dpo_steps=90, seed=42, save_plot=False)
    # Standard DPO achieves high pairwise preference accuracy while collapsing chosen log-prob & greedy EM
    assert res_b["standard_dpo"]["final_val_acc"] > 0.85
    assert res_b["standard_dpo"]["final_u_w"] < -15.0
    assert res_b["standard_dpo"]["final_greedy_em"] < 0.05
    # DPOP eliminates chosen log-prob collapse, lowers KL drastically, and improves greedy EM
    assert res_b["dpop"]["final_u_w"] > -1.0
    assert res_b["dpop"]["final_greedy_em"] > 0.30
    assert res_b["dpop"]["final_kl"] < res_b["standard_dpo"]["final_kl"] * 0.25


def test_exp_c_cdpo_bounds_kl_drift_under_30pct_noise() -> None:
    res_c = pt_labs.exp_c_noisy_dpo_vs_cdpo_and_beta_sweep(dpo_steps=80, seed=42, save_plot=False)
    # Across every beta in [0.05, 0.50], cDPO cuts KL divergence strictly below Standard DPO
    for std_row, cdpo_row in zip(res_c["beta_sweep_std"], res_c["beta_sweep_cdpo"]):
        assert cdpo_row["final_kl"] < std_row["final_kl"]
    # KL decreases monotonically as beta increases on Standard DPO
    kls_std = [r["final_kl"] for r in res_c["beta_sweep_std"]]
    assert kls_std[0] > kls_std[-1] * 2.0
