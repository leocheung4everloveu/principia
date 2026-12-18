"""Deterministic verification tests for Unit T00/003 (Pure Python + PyTorch)."""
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


py_labs = _load_local("unit003_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit003_pytorch_replication", "pytorch_replication.py")


def test_lab_1_rotation_breaks_adam_but_not_gd_or_momentum() -> None:
    res = py_labs.lab_1_optimizer_rotation_2d(kappa=100.0, steps=120, angles=(0.0, 37.0))
    a0 = res["angle_0deg"]
    a37 = res["angle_37deg"]
    # GD and Polyak Momentum are strictly rotation-invariant
    assert abs(a0["gd_final_loss"] - a37["gd_final_loss"]) / max(a0["gd_final_loss"], 1e-12) < 1e-6
    assert abs(a0["momentum_final_loss"] - a37["momentum_final_loss"]) / max(a0["momentum_final_loss"], 1e-12) < 1e-6
    # Adam degrades significantly under 37-deg rotation!
    assert a37["adam_final_loss"] > a0["adam_final_loss"] * 10.0


def test_lab_2_bf16_ulp_swamping_and_non_associativity() -> None:
    fp = py_labs.lab_2_bf16_physics_and_swamping()
    assert fp["ulp_at_12"] == 0.0625
    assert fp["ulp_at_1"] == 0.0078125
    # Pure BF16 swamped completely at 1.0 despite 10,000 updates of +1e-3
    assert fp["w_bf16_after"] == 1.0
    assert abs(fp["w_fp32_after"] - 11.0) < 1e-6
    assert fp["assoc_diff"] == 1.0


def test_lab_3_h100_roofline_decode_starvation() -> None:
    roof = py_labs.lab_3_roofline_bounds(d=8192, batches=(1, 2048))
    fp8 = roof["H100_FP8"]["rows"]
    b1, b2048 = fp8[0], fp8[1]
    assert b1["memory_bound"] == 1.0
    assert b1["compute_util"] < 0.01  # <1% tensor core utilization at B=1!
    assert b2048["memory_bound"] == 0.0
    assert b2048["compute_util"] == 1.0


def test_exp_a_matrix_rotation_muon_invariant_while_adamw_degrades() -> None:
    out = pt_labs.exp_a_optimizer_rotation_matrix(dim=24, kappa=200.0, steps=150, seed=42, save_plot=False)
    aligned = out["axis_aligned_final"]
    rotated = out["rotated_final"]
    # Muon stays nearly identical under orthogonal rotation (within BF16 rounding noise)
    muon_ratio = rotated["Muon (5-step BF16 NS)"] / max(aligned["Muon (5-step BF16 NS)"], 1e-12)
    assert 0.5 < muon_ratio < 2.0
    # AdamW degrades sharply under rotation
    assert rotated["AdamW"] > aligned["AdamW"] * 10.0
    # Under rotation, Muon beats AdamW clearly
    assert rotated["Muon (5-step BF16 NS)"] < rotated["AdamW"] * 0.2


def test_exp_b_bf16_swamping_and_top1_flip() -> None:
    out = pt_labs.exp_b_bf16_swamping_and_top1_flip(seed=42, save_plot=False)
    sw = out["swamping"]
    # Pure BF16 stalls completely; FP32 master copy reduces loss significantly
    assert abs(sw["pure_bf16_end"] - sw["pure_bf16_start"]) < 1e-6
    assert sw["mixed_fp32_master_end"] < sw["mixed_fp32_master_start"] * 0.5

    # Small margin (0.005 << ULP=0.0625) suffers high BF16 Top-1 loss, while FP32 head stays near 0%
    tiny_margin = out["top1_flip_sweep"][0]
    large_margin = out["top1_flip_sweep"][-1]
    assert tiny_margin["bf16_gemm_flip_rate"] > 0.35
    assert tiny_margin["fp32_head_flip_rate"] < 0.05
    assert large_margin["bf16_gemm_flip_rate"] < tiny_margin["bf16_gemm_flip_rate"]


def test_exp_c_empirical_roofline_amortizes_weight_bandwidth() -> None:
    out = pt_labs.exp_c_empirical_roofline(d=1024, batches=(1, 16, 128), repeats=5, seed=42, save_plot=False)
    # Increasing batch size from 1 -> 128 must significantly improve achieved GFLOP/s and ms/token
    rows = out["rows"]
    assert rows[-1]["achieved_gflops"] > rows[0]["achieved_gflops"] * 2.5
    assert out["per_token_speedup_b1_to_bmax"] > 2.5
