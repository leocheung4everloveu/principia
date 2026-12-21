"""Deterministic verification tests for Unit T01/003 (Pure Python + PyTorch)."""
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


py_labs = _load_local("unit_t01_003_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t01_003_pytorch_replication", "pytorch_replication.py")


def test_lab_1_rope_invariance_and_norm_preservation() -> None:
    r1 = py_labs.lab_1_rope_invariance_and_decay()
    assert r1["max_displacement_err"] < 1e-11
    assert r1["max_norm_err"] < 1e-14
    decay = dict(r1["mean_cos_decay"])
    assert decay[0] == 1.0
    assert decay[512] < decay[1]


def test_lab_2_context_extension_frequency_audit() -> None:
    r2 = py_labs.lab_2_context_extension_frequency_audit(d_head=64, orig_len=512, scale_factor=4.0)
    # Naive keeps high freq but suffers 4x OOD low-frequency phase overflow
    assert r2["naive"]["high_freq_compression_ratio"] == 1.0
    assert r2["naive"]["max_low_freq_phase_ratio"] == 4.0
    # Linear PI eliminates low-freq overflow but blurs high-freq by 4x
    assert r2["linear_pi"]["high_freq_compression_ratio"] == 4.0
    assert r2["linear_pi"]["ood_low_freq_channels"] == 0.0
    # YaRN preserves high-freq (1.0x) while keeping low-freq strictly within trained phase range (<= 1.0x)
    assert abs(r2["yarn"]["high_freq_compression_ratio"] - 1.0) < 1e-9
    assert r2["yarn"]["max_low_freq_phase_ratio"] <= 1.0001
    assert r2["yarn"]["ood_low_freq_channels"] == 0.0


def test_exp_c_industrial_rope_frequency_spectrum() -> None:
    spec = pt_labs.exp_c_rope_frequency_spectrum(save_plot=False)
    assert abs(spec["yarn_high_freq_ratio"] - 1.0) < 1e-6
    assert abs(spec["yarn_low_freq_ratio"] - 0.25) < 1e-6
    assert abs(spec["pi_high_freq_ratio"] - 0.25) < 1e-6
    assert spec["ntk_high_freq_ratio"] > 0.99


def test_exp_a_and_b_fourier_aliasing_and_yarn_4x_extension() -> None:
    # Share the converged base=10000 RoPE checkpoint between Exp A and Exp B
    res_a, model_rope = pt_labs.exp_a_abs_pos_vs_rope_aliasing(
        steps=550, eval_offsets=(8, 16, 22, 28), seed=42, save_plot=False
    )
    assert res_a["id_rope_acc"] > 0.85
    assert res_a["id_abs_acc"] > 0.75
    # Pure position shift into untrained rows [26..55] collapses Learned Abs W_pos to near-chance
    assert res_a["shift_abs_acc"] < 0.12
    assert res_a["shift_abs_prev1"] < 0.06
    # RoPE L0 Previous-Token Head exhibits sharp Delta=1 at i=20, but Fourier ghost aliasing at i=50
    al = res_a["l0_aliasing"]
    assert al["i20_delta1_weight"] > 0.45
    assert al["i50_ghost_weight"] > 0.35
    assert al["i50_ghost_delta"] >= 20
    assert al["i50_delta1_weight"] < al["i20_delta1_weight"] - 0.30

    # Exp B: 4x scaling (L=24 -> L=96) on the exact same RoPE checkpoint
    res_b = pt_labs.exp_b_rope_scaling_methods_4x(
        pretrained_rope_model=model_rope, anneal_steps=60, seed=42, save_plot=False
    )
    by_mode = {r["mode"]: r for r in res_b["methods"]}
    assert res_b["base_in_dist_acc"] > 0.85
    # 1. Linear PI destroys in-dist accuracy and shifts L0 attention from Delta=1 to Delta=4
    assert by_mode["linear_pi"]["zero_shot_id_acc"] < 0.12
    assert by_mode["linear_pi"]["zero_shot_id_prev4"] > res_b["base_in_dist_prev4"] * 2.5
    # 2. YaRN preserves high-freq L0 Delta=1 at 4x far better than Naive, Linear PI, and NTK
    assert by_mode["yarn"]["zero_shot_4x_prev1"] > by_mode["none"]["zero_shot_4x_prev1"] + 0.25
    assert by_mode["yarn"]["zero_shot_4x_prev1"] > by_mode["linear_pi"]["zero_shot_4x_prev1"] + 0.30
    assert by_mode["yarn"]["zero_shot_4x_acc"] > by_mode["none"]["zero_shot_4x_acc"] + 0.08
    # 3. Short annealing yields strict YaRN > Naive and YaRN > Linear PI on 4x accuracy
    assert by_mode["yarn"]["annealed_4x_acc"] > by_mode["none"]["annealed_4x_acc"] + 0.10
    assert by_mode["yarn"]["annealed_4x_acc"] > by_mode["linear_pi"]["annealed_4x_acc"] + 0.12
