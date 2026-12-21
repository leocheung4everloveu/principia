"""Deterministic verification tests for Unit T02/002 (Sparse MoE, Aux-Free Balancing & Z-Loss)."""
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


py_labs = _load_local("unit_t02_002_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t02_002_pytorch_replication", "pytorch_replication.py")


def test_lab_1_collapse_and_switch_exact_bounds() -> None:
    r1 = py_labs.lab_1_routing_collapse_and_switch_bounds()
    assert abs(r1["uniform_aux_loss"] - 1.0) < 1e-12
    assert abs(r1["pure_collapse_limit"] - 8.0) < 1e-12
    assert r1["final_max_share"] > 0.70
    assert r1["final_max_vio"] > 4.5
    assert r1["dead_experts"] >= 5.0
    assert r1["cf125_drop_rate"] > 0.55


def test_lab_2_gradient_interference_and_bf16_zloss() -> None:
    r2 = py_labs.lab_2_gradient_interference_and_zloss_numerics()
    assert abs(r2["task_vs_aux_grad_cosine"] - (-1.0)) < 1e-9
    assert r2["aux_free_grad_interference"] == 0.0
    assert 11.0 < r2["fp16_exp_overflow_threshold"] < 11.2
    assert r2["drifted_bf16_minor_prob"] < 1e-6
    assert r2["zloss_restoring_grad_at_25"] > 0.4


def test_exp_a_and_b_aux_free_beats_collapse_and_strong_aux() -> None:
    res_a = pt_labs.exp_a_routing_collapse_vs_balancing(steps=260, seed=42, save_plot=False)
    unbal = res_a["unbalanced"]["final"]
    aux_str = res_a["aux_strong"]["final"]
    aux_free = res_a["aux_free"]["final"]

    # Unbalanced suffers severe load violation relative to Aux-Free
    assert unbal["max_vio"] > aux_free["max_vio"] + 0.50
    # Aux-Free achieves tight load balance (near-zero CF=1.25 drop) AND better MSE than strong Aux-Loss
    assert aux_free["max_vio"] < 0.35
    assert aux_free["cf125_drop"] < 0.05
    assert aux_free["val_mse"] < aux_str["val_mse"]


def test_exp_c_router_zloss_clamps_logit_explosion() -> None:
    res_c = pt_labs.exp_c_router_zloss_stability(steps=240, seed=42, save_plot=False)
    no_z = res_c["beta_0"]["final"]
    with_z = res_c["beta_0.01"]["final"]
    # Without Z-Loss, router logits grow past FP16 overflow limit (11.09) with high LSE^2
    assert no_z["max_abs_logit"] > 11.09
    assert no_z["mean_lse_sq"] > with_z["mean_lse_sq"] * 10.0
    # Z-Loss clamps max |z| safely below FP16 overflow with 0% FP16 overflow
    assert with_z["max_abs_logit"] < 10.0
    assert with_z["fp16_overflow_rate"] == 0.0
    assert with_z["val_mse"] <= no_z["val_mse"] * 1.15
