"""Deterministic verification tests for Unit T05/001 (Toy Models of Superposition & Polytopes)."""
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


py_labs = _load_local("unit_t05_001_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t05_001_pytorch_replication", "pytorch_replication.py")


def test_lab_1_2_3_phase_boundary_polytopes_and_correlation() -> None:
    r1 = py_labs.lab_1_exact_2in1_phase_boundary_audit()
    assert abs(r1["s_crit_at_I1"] - (3.0 / 7.0)) < 1e-12
    assert r1["max_boundary_residual"] < 1e-15
    assert r1["linear_ever_superposes"] is False

    r2 = py_labs.lab_2_canonical_polytope_dimensionality_audit()
    assert r2["max_tight_frame_conservation_err"] < 1e-12
    assert abs(r2["tetrahedron_exact_cos"] + (1.0 / 3.0)) < 1e-12

    r3 = py_labs.lab_3_anticorrelated_vs_correlated_interference_audit()
    assert r3["anticorrelated"]["antipodal_mse"] < 1e-12
    assert r3["anticorrelated"]["antipodal_wins"] is True
    assert r3["correlated"]["antipodal_wins"] is False


def test_exp_a_2in1_phase_diagram_and_linear_breakit() -> None:
    res_a = pt_labs.exp_a_2in1_phase_diagram_and_linear_breakit(steps=350, seed=42, save_plot=False)
    # ReLU exhibits sharp phase transition across ~90+ cells while Linear Break-It stays 0/225!
    assert res_a["relu_n_superposed"] >= 80
    assert res_a["linear_n_superposed"] == 0
    assert res_a["above_boundary_superposition_rate"] > 0.90
    assert res_a["below_boundary_dedicated_rate"] > 0.90


def test_exp_b_2d_3d_polytopes_and_dimensionality_staircase() -> None:
    res_b = pt_labs.exp_b_2d_3d_polytope_crystallization(steps=550, seed=42, save_plot=False)
    p2 = res_b["polygons_2d"]
    assert abs(p2["n2"]["mean_D_i"] - 1.0) < 0.05
    assert p2["n4"]["angle_max_err_deg"] < 3.0
    assert p2["n5"]["angle_max_err_deg"] < 3.0
    assert 0.45 < res_b["octahedron_3d"]["mean_D_i"] < 0.55
    assert res_b["octahedron_3d"]["min_pairwise_cos"] < -0.98
    assert res_b["staircase_n20_m5"]["mean_active_D_at_dense"] > 0.95
    assert res_b["staircase_n20_m5"]["mean_active_D_at_sparse"] < 0.30


def test_exp_c_correlated_vs_anticorrelated_feature_organization() -> None:
    res_c = pt_labs.exp_c_correlated_vs_anticorrelated_geometry(steps=500, seed=42, save_plot=False)
    # Anti-correlated packs antipodally (-1.0) with ~0 MSE at m=3; correlated aligns (+1.0)!
    assert res_c["within_pair_cos_m3"]["anticorrelated"] < -0.95
    assert abs(res_c["within_pair_cos_m3"]["independent"]) < 0.25
    assert res_c["within_pair_cos_m3"]["correlated"] > 0.95
    assert res_c["mse_by_m"]["anticorrelated"][1] < 1e-4
    assert res_c["mse_by_m"]["independent"][1] > 0.02
