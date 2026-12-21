"""Deterministic verification tests for Unit T01/001 (Pure Python + PyTorch)."""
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


py_labs = _load_local("unit_t01_001_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t01_001_pytorch_replication", "pytorch_replication.py")


def test_lab_1_scaling_stabilizes_variance_and_softmax_jacobian() -> None:
    rows = py_labs.lab_1_attention_scaling_and_jacobian(dims=(8, 512), n_keys=16, trials=200, seed=7)
    d8, d512 = rows[0], rows[1]
    assert 0.85 < d8["scaled_var"] < 1.15
    assert 0.85 < d512["scaled_var"] < 1.15
    assert d512["raw_var"] > 400.0
    assert d512["raw_max_weight"] > 0.90
    assert d512["raw_jacobian_norm"] < d512["scaled_jacobian_norm"] * 0.35


def test_lab_2_qk_ov_circuit_algebraic_identity() -> None:
    res = py_labs.lab_2_qk_ov_circuit_identity(seq_len=6, d_model=8, n_heads=2, d_head=4, seed=42)
    assert res["max_abs_err"] < 1e-13
    assert res["rel_err"] < 1e-13


def test_exp_a_unscaled_attention_saturates_gradients() -> None:
    out = pt_labs.exp_a_attention_scaling_training(
        vocab_size=20, seq_len=16, d_model=128, steps=100, batch_size=96, seed=42, save_plot=False
    )
    sc_a, un_a = out["scaled_adam"], out["unscaled_adam"]
    sc_s, un_s = out["scaled_sgd"], out["unscaled_sgd"]
    # Initial attention entropy collapses sharply without 1/sqrt(d_k)
    assert sc_a["init_entropy"] > un_a["init_entropy"] + 1.5
    # Under Adam, scaled converges >2x faster and reaches >90% by step 20 while unscaled stalls
    assert sc_a["acc_at_step_20"] > 0.90
    assert un_a["acc_at_step_20"] < 0.25
    assert sc_a["steps_to_90_acc"] < un_a["steps_to_90_acc"] * 0.5
    # Under SGD, scaled also reaches 90% noticeably earlier than unscaled
    assert sc_s["steps_to_90_acc"] < un_s["steps_to_90_acc"]


def test_exp_bc_exact_path_expansion_and_ov_copying_circuit() -> None:
    out = pt_labs.exp_bc_path_expansion_and_ov_copying(
        content_vocab=24, d_model=64, n_heads=4, steps=360, batch_size=192, seed=42, save_plot=False
    )
    # 1. Exact path expansion holds to float32 precision
    assert out["path_expansion_max_abs_err"] < 5e-5
    # 2. Full model masters both Bigram and Copy tasks
    assert out["full_model_bigram_acc"] > 0.98
    assert out["full_model_copy_acc"] > 0.98
    # 3. Direct path alone preserves Bigram (>95%) but fails Copy (<15%)
    assert out["direct_path_only_bigram_acc"] > 0.95
    assert out["direct_path_only_copy_acc"] < 0.15
    assert out["direct_weight_bigram_top1"] > 0.95
    # 4. Weight-only summed OV circuit exhibits strong positive copying diagonal
    assert out["summed_ov_copying"]["diag_top1_rate"] > 0.85
    assert out["summed_ov_copying"]["eig_copying_score"] > 0.50
