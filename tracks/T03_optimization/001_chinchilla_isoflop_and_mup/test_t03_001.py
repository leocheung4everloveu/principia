"""Deterministic verification tests for Unit T03/001 (Chinchilla IsoFLOP & muP)."""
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


py_labs = _load_local("unit_t03_001_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t03_001_pytorch_replication", "pytorch_replication.py")


def test_lab_1_chinchilla_lagrange_and_isoflop_recovery() -> None:
    r1 = py_labs.lab_1_chinchilla_lagrange_and_isoflop()
    assert r1["loss_penalty_overparam"] > 0.02
    assert r1["a_rel_err"] < 0.01
    assert r1["b_rel_err"] < 0.01
    assert abs((r1["recovered_a"] + r1["recovered_b"]) - 1.0) < 1e-6


def test_lab_2_sp_vs_mup_correlated_adam_proof() -> None:
    r2 = py_labs.lab_2_sp_vs_mup_adam_scaling()
    # SP explodes linearly (~16x across 32 -> 512), muP remains ~1.0x invariant
    assert 13.0 < r2["sp_16x_growth"] < 19.0
    assert 0.80 < r2["mup_16x_growth"] < 1.25


def test_exp_a_empirical_isoflop_frontier() -> None:
    res_a = pt_labs.exp_a_empirical_isoflop_curves(
        compute_budgets=(1.5e8, 4.5e8, 1.35e9),
        widths=(12, 24, 48, 96, 160),
        seed=42,
        save_plot=False,
    )
    # Both N_opt and D_opt must grow strictly with compute budget C (exponents a, b in (0.15, 0.85))
    assert 0.15 < res_a["exponent_a"] < 0.85
    assert 0.15 < res_a["exponent_b"] < 0.85
    assert abs((res_a["exponent_a"] + res_a["exponent_b"]) - 1.0) < 1e-6
    assert res_a["opt_n"][-1] > res_a["opt_n"][0] * 1.5
    assert res_a["opt_d"][-1] > res_a["opt_d"][0] * 1.5


def test_exp_b_and_c_mup_coordinate_check_and_lr_transfer() -> None:
    res_b = pt_labs.exp_b_mup_coordinate_check(widths=(64, 256, 1024), seed=42, save_plot=False)
    assert res_b["sp_logit_growth_16x"] > 20.0
    assert res_b["sp_h2_growth_16x"] > 8.0
    assert 0.4 < res_b["mup_logit_growth_16x"] < 1.5
    assert 0.4 < res_b["mup_h2_growth_16x"] < 1.5

    res_c = pt_labs.exp_c_mup_lr_transfer(widths=(32, 128, 512), steps=60, seed=42, save_plot=False)
    # SP optimal LR shifts down by >= 3 octaves across 16x width; muP stays aligned (<= 1 octave)
    assert res_c["sp_lr_shift_octaves"] >= 3
    assert res_c["mup_lr_shift_octaves"] <= 1
    # Zero-shot transferred proxy LR works far better under muP than under SP at width 512
    assert res_c["mup_zeroshot_transfer_loss_512"] < res_c["sp_zeroshot_transfer_loss_512"] - 0.20
    # Wider muP model achieves lower loss than narrow proxy at the transferred LR
    assert res_c["mup_zeroshot_transfer_loss_512"] < res_c["mup_loss_64_at_transferred_lr"]
