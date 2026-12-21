"""Deterministic verification tests for Unit T03/002 (Muon, QK-Norm & WSD Pretraining)."""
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


py_labs = _load_local("unit_t03_002_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t03_002_pytorch_replication", "pytorch_replication.py")


def test_lab_1_moonlight_rms_and_wsd_horizon_invariance() -> None:
    r1 = py_labs.lab_1_moonlight_rms_and_wsd_audit()
    assert r1["unscaled_rms_spread"] > 3.5
    assert r1["max_matched_rms_err"] < 1e-12
    assert r1["wsd_horizon_diff_at_500"] == 0.0
    assert r1["cosine_horizon_diff_at_500"] > 0.25


def test_lab_2_sparse_embedding_polar_inflation() -> None:
    r2 = py_labs.lab_2_sparse_embedding_polar_inflation()
    assert r2["exact_polar_rare_inflation"] == 1000.0
    assert r2["ns5_relative_inflation"] > 100.0


def test_exp_a_hybrid_muon_beats_adamw_and_unscaled() -> None:
    res_a = pt_labs.exp_a_muon_vs_adamw_pretraining(steps=180, seed=42, save_plot=False)
    # At identical scalar LR (6e-3), Hybrid Muon+Moonlight beats both AdamW and Unscaled Muon
    assert res_a["hybrid_muon"]["final_val_loss"] < res_a["adamw"]["final_val_loss"]
    assert res_a["hybrid_muon"]["final_val_loss"] < res_a["unscaled_muon_breakit"]["final_val_loss"]
    # Muon update spectrum has higher effective rank than AdamW
    assert res_a["hybrid_muon"]["update_effective_rank"] > res_a["adamw"]["update_effective_rank"] + 5.0


def test_exp_b_and_c_qknorm_and_wsd_cliff() -> None:
    res_b = pt_labs.exp_b_qknorm_stability(steps=160, seed=42, save_plot=False)
    # QK-Norm strongly clamps peak attention logits and lowers validation loss at high LR
    assert res_b["no_qk_norm"]["peak_attn_logit"] > res_b["with_qk_norm"]["peak_attn_logit"] * 10.0
    assert res_b["with_qk_norm"]["final_val_loss"] < res_b["no_qk_norm"]["final_val_loss"]

    res_c = pt_labs.exp_c_wsd_vs_cosine_schedule(total_steps=200, decay_steps=50, branch_step=120, seed=42, save_plot=False)
    # WSD terminal decay beats fixed-horizon Cosine and produces sharp cliff drops on both main & branch
    assert res_c["wsd_main"]["final_val_loss"] < res_c["cosine"]["final_val_loss"]
    assert res_c["wsd_cliff_drop"] > 0.05
    assert res_c["branch_cliff_drop"] > 0.05
