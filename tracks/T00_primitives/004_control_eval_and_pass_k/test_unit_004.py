"""Deterministic verification tests for Unit T00/004 (Pure Python + PyTorch)."""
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


py_labs = _load_local("unit004_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit004_pytorch_replication", "pytorch_replication.py")


def test_lab_1_closed_loop_damping_and_leaky_verifier_break_it() -> None:
    res = py_labs.lab_1_control_and_fsm(p=0.93, horizons=(5, 50))
    row50 = res["survival_rows"][1]
    # Open-loop 50 steps collapses (<5%), perfect closed-loop m=3 exceeds 95%
    assert row50["open_loop"] < 0.05
    assert row50["closed_perfect_m3"] > 0.95
    # Break-It: 5% leaky verifier caps step success and breaks 50-step survival even with m=5!
    assert row50["closed_leaky_fp5_m5"] < 0.85
    # FSM guardrail rejects illegal transition and over-limit approval
    trace = res["fsm_trace"]
    assert trace[0][2] is False  # APPROVE from DRAFT blocked
    assert trace[1][2] is True   # SUBMIT ok
    assert trace[2][2] is False  # APPROVE 5000 > 1000 blocked
    assert trace[3][2] is True   # APPROVE 800 ok


def test_lab_2_wald_boundary_collapse_and_kappa_paradox() -> None:
    ci = py_labs.lab_2_ci_coverage_and_kappa(p_true=0.95, n_sample=20, trials=5000, seed=42)
    # Wald coverage collapses below 75% due to K=20 zero-width intervals; Wilson stays >90%
    assert ci["wald_coverage"] < 0.75
    assert ci["wald_zero_width_frac"] > 0.30
    assert ci["wilson_coverage"] > 0.90
    # Skewed Kappa paradox: Po=85% yet kappa ~ 0.20
    assert abs(ci["skew_po"] - 0.85) < 1e-6
    assert 0.18 < ci["skew_kappa"] < 0.23
    assert ci["calibrated_kappa"] > 0.85


def test_lab_3_unbiased_pass_at_k_vs_naive_jensen_bias() -> None:
    pm = py_labs.lab_3_pass_at_k_vs_pass_pow_k(p_true=0.25, n_rollouts=10, k=5, trials=10000, seed=42)
    assert abs(pm["unbiased_bias"]) < 0.015
    # Naive plug-in is systematically negatively biased by Jensen's inequality
    assert pm["naive_jensen_bias"] < -0.02


def test_exp_a_goodhart_overoptimization_inverted_u() -> None:
    out = pt_labs.exp_a_goodhart_overoptimization(n_actions=512, feat_dim=64, steps=300, seed=42, save_plot=False)
    assert out["init_proxy_gold_corr"] > 0.70
    # True reward initially rises to a positive peak, then crashes below 0 while proxy keeps rising!
    assert out["gold_peak"] > 0.20
    assert out["final_proxy"] > out["gold_peak"]
    assert out["final_gold"] < 0.0
    assert out["gao_fit_r2"] > 0.85


def test_exp_b_grpo_silent_groups_and_zpd_speedup() -> None:
    out = pt_labs.exp_b_grpo_silent_groups_and_zpd(budget_batches=120, seed=42, save_plot=False)
    unif = out["uniform_grpo"]
    zpd = out["zpd_grpo"]
    # Uniform GRPO wastes >70% of groups as zero-gradient silent groups
    assert unif["overall_silent_group_frac"] > 0.70
    # ZPD curriculum dramatically reduces wasted silent groups and achieves higher ZPD accuracy
    assert zpd["overall_silent_group_frac"] < unif["overall_silent_group_frac"] - 0.35
    assert zpd["final_zpd_acc"] > unif["final_zpd_acc"] + 0.15


def test_exp_c_paired_mcnemar_dominates_unpaired_power() -> None:
    out = pt_labs.exp_c_eval_power_and_pass_gap(n_list=(100, 500, 1000), mc_trials=1500, seed=42, save_plot=False)
    by_n = {int(r["n"]): r for r in out["power_rows"]}
    # At n=500, paired McNemar power should crush unpaired z-test power
    assert by_n[500]["power_paired_mcnemar"] > by_n[500]["power_unpaired_z"] * 2.0
    assert by_n[500]["power_paired_mcnemar"] > 0.70
    assert abs(out["p80_k3_gap"] - 0.48) < 1e-6
