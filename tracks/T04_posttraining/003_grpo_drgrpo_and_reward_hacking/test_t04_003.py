"""Deterministic verification tests for Unit T04/003 (GRPO/Dr.GRPO, DAPO & Inoculation)."""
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


py_labs = _load_local("unit_t04_003_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t04_003_pytorch_replication", "pytorch_replication.py")


def test_lab_1_and_2_grpo_jensen_length_bias_and_dapo_clip() -> None:
    r1 = py_labs.lab_1_grpo_length_and_difficulty_bias_audit()
    assert abs(r1["grpo_wrong_short_to_long_penalty_ratio"] - 4.0) < 1e-9
    assert abs(r1["drgrpo_wrong_short_to_long_penalty_ratio"] - 1.0) < 1e-9
    # Strict Jensen gap gives GRPO a strictly positive length-inflation gradient on wrong trajectories
    assert r1["jensen_gap"] > 0.15
    assert r1["grpo_wrong_expected_continue_grad"] > 0.15
    assert r1["drgrpo_wrong_expected_continue_grad"] == 0.0
    assert r1["difficulty_amp_at_p005"] > 2.25

    r2 = py_labs.lab_2_dapo_clip_higher_exploration_audit()
    assert abs(r2["dapo_relative_boost_pct"] - 40.0) < 1e-9
    assert r2["sym_clipped_at_ratio_125"] is True
    assert r2["dapo_clipped_at_ratio_125"] is False


def test_lab_3_bandit_reward_hacking_and_inoculation() -> None:
    r3 = py_labs.lab_3_verifiable_bandit_hack_and_inoculation_audit()
    assert r3["uninoculated_rl"]["default_hack_rate"] > 0.85
    assert r3["inoculated_rl"]["default_hack_rate"] < 0.35
    assert r3["inoculated_rl"]["inoc_hack_rate"] > 0.90


def test_exp_a_grpo_wrong_length_inflation_vs_drgrpo() -> None:
    res_a = pt_labs.exp_a_grpo_vs_drgrpo_length_inflation(steps=120, seed=42, save_plot=False)
    # Vanilla GRPO inflates wrong-answer length near max_len=14 while Dr.GRPO stays far shorter
    assert res_a["grpo"]["final_wrong_len"] > 12.5
    assert res_a["drgrpo"]["final_wrong_len"] < res_a["grpo"]["final_wrong_len"] - 3.0
    assert res_a["drgrpo"]["final_acc"] > 0.95


def test_exp_b_dapo_clip_higher_beats_tight_and_sym() -> None:
    res_b = pt_labs.exp_b_dapo_clip_higher_entropy_collapse(steps=50, seed=42, save_plot=False)
    # At step 25, DAPO Clip-Higher (0.50) discovers rare optimal path strictly faster than Sym (0.20) & Tight (0.05)
    assert res_b["dapo_0.50"]["mid_prob_step25"] > res_b["sym_0.20"]["mid_prob_step25"] + 0.10
    assert res_b["sym_0.20"]["mid_prob_step25"] > res_b["tight_0.05"]["mid_prob_step25"] + 0.30


def test_exp_c_reward_hacking_and_inoculation_prompting() -> None:
    res_c = pt_labs.exp_c_reward_hacking_and_inoculation(rl_steps=120, seed=42, save_plot=False)
    # Uninoculated RLVR triggers massive loophole hacking on [DEFAULT] prompts (peak > 80%, final > 40%)
    assert max(res_c["uninoculated"]["default_hack_rate"]) > 0.80
    assert res_c["uninoculated"]["final_default"]["hack_rate"] > 0.40
    # Inoculated RLVR traps hacking inside [INOC] (> 90%) while keeping [DEFAULT] hack rate < 5%!
    assert res_c["inoculated"]["final_inoc"]["hack_rate"] > 0.90
    assert res_c["inoculated"]["final_default"]["hack_rate"] < 0.05
    # Patched Oracle verifier achieves highest true accuracy (> 75%)
    assert res_c["oracle_patched"]["final_default"]["true_acc"] > 0.75
