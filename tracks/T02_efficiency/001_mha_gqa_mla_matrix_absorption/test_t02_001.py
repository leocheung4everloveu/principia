"""Deterministic verification tests for Unit T02/001 (MHA / GQA / MLA & Matrix Absorption)."""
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


py_labs = _load_local("unit_t02_001_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t02_001_pytorch_replication", "pytorch_replication.py")


def test_lab_1_frontier_kv_cache_audit() -> None:
    r1 = py_labs.lab_1_kv_cache_frontier_audit(kv_budget_gb=40.0, seq_len=32768)
    assert r1["mla_512_64"]["compression_vs_mha"] > 50.0  # 56.89x
    assert r1["mla_512_64"]["reduction_pct"] > 98.0
    assert r1["mla_512_64"]["max_batch_in_40gb"] > 3.0 * r1["gqa_8kv"]["max_batch_in_40gb"]
    assert r1["gqa_8kv"]["compression_vs_mha"] == 16.0


def test_lab_2_rope_noncommutativity_proof() -> None:
    r2 = py_labs.lab_2_rope_noncommutativity_proof()
    # Decoupled RoPE matrix absorption is exact to floating-point precision
    assert r2["decoupled_abs_err"] < 1e-12
    # Coupled RoPE naive absorption fails catastrophically due to non-commutativity
    assert r2["coupled_abs_err"] > 0.5
    assert r2["commutator_norm"] > 0.5


def test_exp_a_mla_3way_equivalence_and_coupled_breakit() -> None:
    out = pt_labs.exp_a_mla_absorption_and_coupled_rope_breakit(save_plot=False)
    assert out["max_decomp_err"] < 1e-5
    assert out["max_absorbed_err"] < 1e-5
    # Coupled-RoPE break-it diverges by orders of magnitude
    assert out["max_coupled_breakit_err"] > 0.1
    assert out["kv_elems_per_tok"]["compression_vs_mha"] > 10.0
    assert out["kv_elems_per_tok"]["compression_vs_decompressed"] > 10.0


def test_exp_b_and_c_pareto_uptraining_and_kv_memory() -> None:
    res_b = pt_labs.exp_b_pareto_and_gqa_uptraining(
        train_steps=420, uptrain_steps=50, batch_size=64, seed=42, save_plot=False
    )
    by_name = {r["name"]: r for r in res_b["pareto"]}
    mha = by_name["MHA (4 KV)"]
    mqa = by_name["MQA (1 KV)"]
    mla32 = by_name["MLA-32 (c=24,r=8)"]
    mla24 = by_name["MLA-24 (c=16,r=8)"]
    assert mha["val_acc"] > 0.95
    # Exact same 32 floats/tok KV budget: MLA-32 (c=24,r=8) matches MHA (100%) while MQA collapses (<35%)
    assert mla32["kv_elems_per_tok"] == mqa["kv_elems_per_tok"] == mha["kv_elems_per_tok"] // 4
    assert mla32["val_acc"] > 0.95
    assert mqa["val_acc"] < 0.40
    # Compressing latent KV rank below threshold (d_c=16) hits sharp associative-recall rank wall
    assert mla24["val_acc"] < 0.40
    # Ainslie et al. mean-pooling starts well ahead of random KV re-init and recovers >95%
    up = res_b["uptraining"]
    assert up["mean_pool_acc"][0] > up["random_kv_acc"][0] + 0.15
    assert up["mean_pool_acc"][-1] > 0.95
    assert up["random_kv_acc"][-1] < 0.30

    res_c = pt_labs.exp_c_kv_memory_and_decode_profile(seq_lens=(64, 512), n_iters=3, save_plot=False)
    assert abs(res_c["kv_ratio_mha_over_mla_absorbed"] - (256.0 / 28.0)) < 1e-6
    assert abs(res_c["kv_ratio_mla_decomp_over_absorbed"] - (224.0 / 28.0)) < 1e-6
