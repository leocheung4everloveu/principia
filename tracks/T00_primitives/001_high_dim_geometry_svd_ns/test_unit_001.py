"""Deterministic verification tests for Unit T00/001 (Pure Python + PyTorch)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path


def _load_local(module_name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


py_labs = _load_local("unit001_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit001_pytorch_replication", "pytorch_replication.py")


def test_lab_1a_sphere_concentration_scales_with_inv_sqrt_d() -> None:
    rows = py_labs.lab_1a_sphere_concentration(dims=(16, 1024), pairs=400, seed=42)
    for row in rows:
        # Empirical std should lie within 20% of theoretical 1/sqrt(d)
        assert abs(row["empirical_std"] - row["theory_std"]) / row["theory_std"] < 0.20
    # At d=1024, |cos| >= 0.1 should be near zero (< 2%)
    assert rows[-1]["empirical_tail_ge_eps"] < 0.02


def test_lab_1b_anisotropic_collapse_breaks_orthogonality() -> None:
    rows = py_labs.lab_1b_break_anisotropic_collapse(
        ambient_dim=1024, active_ranks=(1024, 4), pairs=300, seed=42
    )
    full_rank, collapsed = rows[0], rows[1]
    assert full_rank["empirical_std"] < 0.05
    assert collapsed["empirical_std"] > 0.35
    assert collapsed["tail_ge_0_1"] > 0.70


def test_lab_2_newton_schulz_convergence_and_divergence_break_it() -> None:
    ns = py_labs.lab_2a_newton_schulz_2x2(kappa=20.0, steps=10)
    # Cubic NS reaches kappa < 1.01 by step 10 (still 2.74 at step 5)
    assert ns["cubic"][5]["kappa"] > 2.0
    assert ns["cubic"][-1]["kappa"] < 1.01
    # Muon quintic crushes kappa much faster than cubic at step 5, though intentionally oscillating
    assert ns["quintic"][5]["kappa"] < ns["cubic"][5]["kappa"]
    assert ns["quintic"][5]["kappa"] < 1.2

    # Break-It: starting above sqrt(3) diverges
    div = py_labs.lab_2b_break_ns_divergence(initial_sigma=2.5, steps=6)
    assert any(r["overflow"] == 1.0 or abs(r["sigma"]) > 1e6 for r in div)


def test_lab_3_rank1_ablation_exact_and_correlated_leakage() -> None:
    res = py_labs.lab_3_rank1_ablation_and_break()
    assert res["norm_W_r_before"] > 1.0
    assert res["norm_Wprime_r_after"] < 1e-14
    assert res["perp_max_abs_err"] < 1e-14
    # Correlated vector suffers substantial relative error
    assert res["corr_relative_output_err"] > 0.30


def test_exp_a_toy_superposition_phase_transition() -> None:
    out = pt_labs.exp_a_toy_superposition(
        n_features=20,
        m_hidden=5,
        sparsities=(0.0, 0.97),
        importance_decay=0.95,
        steps=1400,
        batch_size=256,
        seed=42,
        save_plot=False,
    )
    dense, sparse = out["results"][0], out["results"][1]
    # Dense regime cannot pack more than ~m features cleanly; high sparsity packs >> m features
    assert dense["represented_features"] <= 6
    assert sparse["represented_features"] >= 14
    assert sparse["mean_dim_per_represented"] < 0.50


def test_exp_b_highdim_muon_quintic_outperforms_cubic_at_5_steps() -> None:
    out = pt_labs.exp_b_newton_schulz_highdim(dim=32, target_kappa=500.0, seed=42, save_plot=False)
    by_name = {s["method"]: s for s in out["summaries"]}
    raw = by_name["Raw G (kappa=1000)"]
    cubic5 = by_name["Cubic NS (5 steps, FP32)"]
    muon5_fp32 = by_name["Muon Quintic (5 steps, FP32)"]
    muon5_bf16 = by_name["Muon Quintic (5 steps, BF16)"]
    exact = by_name["Exact Polar U V^T (SVD)"]

    assert raw["kappa"] > 450.0
    assert muon5_fp32["kappa"] < cubic5["kappa"] * 0.2
    assert muon5_bf16["erank"] > cubic5["erank"] * 1.5
    assert abs(exact["kappa"] - 1.0) < 1e-4
    assert out["break_it_unnormalized_diverged"] is True


def test_exp_c_rank1_ablation_orthogonal_vs_correlated() -> None:
    out = pt_labs.exp_c_rank1_ablation_collateral(
        d_in=32, cos_alignments=(0.0, 0.7, 0.99), seed=42, save_plot=False
    )
    indep = out["independent_labels"]
    corr = out["correlated_labels"]

    # Orthogonal regime (cos=0.0): refusal collapses near chance (~0.5), utility preserved
    assert indep[0]["refusal_acc_before"] > 0.93
    assert abs(indep[0]["refusal_acc_after"] - 0.50) < 0.08
    assert indep[0]["util_acc_after"] > 0.92
    assert indep[0]["util_drop"] < 0.05

    # Surprise discovery: under independent labels even cos=0.7 retains high utility
    # because the MLP learns to read along u_perp! Only near-collinear cos=0.99 breaks it.
    assert indep[1]["util_acc_after"] > 0.85
    assert indep[2]["util_acc_after"] < 0.65

    # Under correlated training labels, utility relies on refusal direction -> collateral drop!
    assert corr[2]["util_drop"] > 0.15 or corr[1]["util_drop"] > 0.05
