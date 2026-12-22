"""Deterministic verification tests for Unit T04/004 (OPD Reverse-KL Distillation & STE QAT)."""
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


py_labs = _load_local("unit_t04_004_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t04_004_pytorch_replication", "pytorch_replication.py")


def test_lab_1_2_3_kl_geometry_exposure_bias_and_int4_outliers() -> None:
    r1 = py_labs.lab_1_forward_vs_reverse_kl_bimodal_audit()
    assert r1["forward_kl_opt"]["valley_hallucination_mass"] > 0.35
    assert r1["reverse_kl_opt"]["valley_hallucination_mass"] < 0.02
    assert r1["valley_mass_reduction_factor"] > 30.0

    r2 = py_labs.lab_2_exposure_bias_compounding_markov_audit()
    assert r2["offline_horizon_exponent"] > 1.50
    assert 0.90 < r2["on_policy_horizon_exponent"] < 1.15
    assert r2["ratio_at_h20"] > 4.5

    r3 = py_labs.lab_3_int4_outlier_sqnr_and_groupwise_audit()
    assert r3["outlier_group16_sqnr_db"] > r3["outlier_per_tensor_sqnr_db"] + 9.0
    assert r3["bystander_mse_reduction_x"] > 10.0


def test_exp_a_on_policy_opd_beats_offline_sft_and_fkd() -> None:
    res_a = pt_labs.exp_a_offline_sft_exposure_bias_vs_opd(student_steps=130, seed=42, save_plot=False)
    # Teacher self-corrects near 100%; Offline SFT and Offline Forward-KL KD both collapse after 1 slip;
    # On-Policy Reverse-KL OPD recovers dramatically!
    assert res_a["teacher_slip"]["post_slip_recovery_acc"] > 0.95
    assert res_a["offline_sft"]["final_slip"]["post_slip_recovery_acc"] < 0.25
    assert res_a["offline_fkd"]["final_slip"]["post_slip_recovery_acc"] < 0.25
    assert res_a["on_policy_opd"]["final_slip"]["post_slip_recovery_acc"] > 0.85


def test_exp_b_reverse_kl_slashes_bottleneck_hallucination() -> None:
    res_b = pt_labs.exp_b_mode_covering_vs_mode_seeking_distill(seed=42, save_plot=False)
    # At d_bot = 2, Reverse KL slashes out-of-support hallucination mass sharply vs Forward KL
    fwd_d2 = res_b["forward_kl"][0]["hallucination_mass"]
    rev_d2 = res_b["reverse_kl"][0]["hallucination_mass"]
    assert fwd_d2 > 0.12
    assert rev_d2 < fwd_d2 * 0.25


def test_exp_c_ste_qat_and_kd_recover_from_ptq_collapse() -> None:
    res_c = pt_labs.exp_c_int4_ptq_vs_ste_qat_and_kd(qat_steps=60, seed=42, save_plot=False)
    assert res_c["fp32_outlier_scale_invariance_err"] < 1e-4

    # Group-16 INT4 resists outlier collapse far better than Per-Tensor INT4
    assert res_c["tiers"]["int4_g16"]["ptq"]["final_ppl"] < res_c["tiers"]["int4_pt"]["ptq"]["final_ppl"] - 0.40

    # At INT3 Per-Tensor & INT2 Group-16: No-STE has exact 0.0 quant gradient and 0 recovery,
    # while STE QAT + Reverse-KL KD recovers near FP32 and beats hard-label STE QAT (CE)
    for tier_key in ("int3_pt", "int2_g16"):
        t = res_c["tiers"][tier_key]
        assert t["noste_qat"]["quant_grad_norm"] == 0.0
        assert abs(t["noste_qat"]["final_ppl"] - t["ptq"]["final_ppl"]) < 1e-9
        assert t["ste_qat_ce"]["final_ppl"] < t["ptq"]["final_ppl"] - 0.50
        assert t["ste_qat_kd"]["final_ppl"] < t["ste_qat_ce"]["final_ppl"]
