"""Deterministic verification tests for Unit T01/002 (Pure Python + PyTorch)."""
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


py_labs = _load_local("unit_t01_002_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t01_002_pytorch_replication", "pytorch_replication.py")


def test_lab_1_constructive_induction_machine_is_pure_k_composition() -> None:
    r = py_labs.lab_1_constructive_induction_machine(vocab_size=8, seq_len=12, n_trials=40, seed=42)
    assert r["q_comp"] == 0.0
    # Exact Frobenius-normalized maximum for two rank-V matched projections is 1/sqrt(V)
    assert abs(r["k_comp"] - (1.0 / (8.0 ** 0.5))) < 1e-12
    assert r["v_comp"] == 0.0
    assert r["induction_accuracy"] == 1.0
    assert r["mean_induction_attn_on_B"] > 0.999


def test_lab_2_fixed_offset_1layer_ceiling() -> None:
    r = py_labs.lab_2_break_1layer_fixed_offset(vocab_size=24, possible_offsets=(4, 6, 8, 10, 12), n_trials=1000, seed=42)
    assert abs(r["fixed_1layer_acc"] - r["theoretical_ceiling"]) < 0.05
    assert r["fixed_1layer_acc"] < 0.30


def test_exp_induction_head_phase_transition_and_causal_chain() -> None:
    res = pt_labs.run_induction_replication(
        vocab_size=24, seq_len=28, span_len=7, steps=650, batch_size=128, eval_every=50, seed=42, save_plot=False
    )
    t2 = res["two_layer_final"]
    t1 = res["one_layer_control_final"]
    by_off = {int(r["offset"]): r for r in res["ood_by_offset"]}

    # 1. 2-layer emerges high in-context induction and beats 1-layer >5x on unseen interpolated offsets
    assert t2["rep_acc"] > 0.90
    interp_acc_2l = (by_off[10]["acc_2layer"] + by_off[11]["acc_2layer"] + by_off[12]["acc_2layer"]) / 3.0
    interp_acc_1l = (by_off[10]["acc_1layer"] + by_off[11]["acc_1layer"] + by_off[12]["acc_1layer"]) / 3.0
    assert interp_acc_2l > 0.30
    assert interp_acc_2l > interp_acc_1l * 5.0
    # 2. 1-layer control fails on variable-offset induction and unseen offsets
    assert t1["rep_acc"] < 0.40
    assert t1["ood_rep_acc"] < 0.15
    # 3. Mechanistic signatures: L0 prev-token head + L1 induction head + K-composition + OV copying
    assert max(t2["l0_prev_tok_scores"]) > 0.60
    assert max(t2["l1_ind_scores"]) > 0.65
    assert t2["pair_k_comp"] > t2["pair_q_comp"] * 2.0
    assert t2["pair_k_comp"] > 0.18
    assert t2["ind_head_ov_copying"]["diag_top1_rate"] > 0.90
    assert t2["ind_head_ov_copying"]["eig_copying_score"] > 0.90
    # 4. Two-layer causal chain: ablating L0 prev-token head OR all L1 induction heads collapses accuracy
    by_lbl = {r["label"]: r for r in res["ablations"]}
    prev_lbl = f"L0H{t2['best_prev_head']}"
    assert by_lbl[prev_lbl]["acc_drop"] > 0.50
    assert by_lbl["L1 (All)"]["acc_drop"] > 0.50
