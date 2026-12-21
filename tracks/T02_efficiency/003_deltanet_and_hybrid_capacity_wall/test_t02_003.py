"""Deterministic verification tests for Unit T02/003 (DeltaNet, Capacity Wall & 3:1 Hybrid)."""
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


py_labs = _load_local("unit_t02_003_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t02_003_pytorch_replication", "pytorch_replication.py")


def test_lab_1_overwrite_and_rank_capacity_wall() -> None:
    r1 = py_labs.lab_1_overwrite_and_capacity_wall(d=16)
    assert r1["overwrite_err_linear"] > 0.99
    assert r1["overwrite_err_deltanet"] < 1e-12
    by_m = {int(row["n_pairs"]): row for row in r1["capacity_sweep"]}
    # Up to exact rank d=16 (orthogonal keys), zero retrieval error
    assert by_m[16]["mean_l2_err"] < 1e-12
    # Beyond d=16, fixed-state capacity wall inevitably degrades retrieval
    assert by_m[48]["mean_l2_err"] > 0.70
    assert by_m[48]["mean_cos"] < 0.75


def test_lab_2_spectral_explosion_and_128k_hybrid_audit() -> None:
    r2 = py_labs.lab_2_spectral_explosion_and_hybrid_memory()
    assert abs(r2["normalized_eig"]) < 1e-12
    assert r2["normalized_final_norm"] < 2.0
    assert r2["unnormalized_eig"] < -2.0
    assert r2["unnormalized_final_norm"] > 1e6
    mem = r2["mem_128k_gb"]
    assert 73.0 < mem["hybrid_savings_vs_gqa8_pct"] < 76.0
    assert mem["pure_dn_compression_vs_gqa8"] > 100.0


def test_exp_a_chunkwise_wy_equivalence_and_explosion() -> None:
    out = pt_labs.exp_a_wy_equivalence_and_explosion(save_plot=False)
    assert out["max_wy_err_deltanet"] < 1e-5
    assert out["max_wy_err_gated_deltanet"] < 1e-5
    assert out["stable_final_state_norm"] < 20.0
    assert out["exploded_final_state_norm"] > 1e5


def test_exp_b_and_c_overwrite_capacity_wall_and_hybrid_scaling() -> None:
    res_b = pt_labs.exp_b_overwrite_and_hybrid_capacity_wall(
        overwrite_steps=280,
        capacity_steps=300,
        pair_counts=(8,),
        include_full_baseline=False,
        seed=42,
        save_plot=False,
    )
    ov = res_b["overwrite"]
    # Delta Rule decisively beats Additive Linear Attention on 1-layer dynamic key overwrite
    assert ov["Gated DeltaNet"] > ov["Additive Linear"] + 0.45
    assert ov["Gated DeltaNet"] > 0.95
    assert ov["DeltaNet"] > 0.95

    by_m = {int(r["n_pairs"]): r for r in res_b["capacity_wall"]}
    # At M=8 (saturating rank-8 state), 3:1 Hybrid hits ~100% while Pure DeltaNet collapses (<40%)
    assert by_m[8]["hybrid_3_1"] > by_m[8]["pure_deltanet"] + 0.55
    assert by_m[8]["hybrid_3_1"] > 0.95

    res_c = pt_labs.exp_c_hybrid_memory_and_decode_scaling(seq_lens=(128, 2048), n_iters=3, save_plot=False)
    assert res_c["mem_savings_hybrid_at_max_l_pct"] > 70.0
    assert res_c["mem_compression_deltanet_at_max_l"] > 50.0
