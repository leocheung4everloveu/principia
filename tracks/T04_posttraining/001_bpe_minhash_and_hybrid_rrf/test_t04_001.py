"""Deterministic verification tests for Unit T04/001 (Byte-Level BPE, MinHash LSH & Hybrid RRF)."""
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


py_labs = _load_local("unit_t04_001_pure_python_labs", "pure_python_labs.py")
pt_labs = _load_local("unit_t04_001_pytorch_replication", "pytorch_replication.py")


def test_lab_1_bpe_boundary_and_fertility_audit() -> None:
    r1 = py_labs.lab_1_bpe_boundary_and_fertility_audit()
    assert r1["lossless_roundtrip_pretokenized"] is True
    assert r1["pretokenized_cross_boundary_tokens"] == 0
    assert r1["unbounded_cross_boundary_tokens"] >= 8
    assert r1["zh_vs_en_fertility_tax"] > 3.0


def test_lab_2_and_3_minhash_lsh_and_rrf_invariance() -> None:
    r2 = py_labs.lab_2_minhash_variance_and_lsh_scurve()
    assert abs(r2["exact_jaccard"] - 0.5) < 1e-12
    assert -0.65 < r2["rmse_log_slope"] < -0.35
    assert r2["max_scurve_abs_err"] < 0.08

    r3 = py_labs.lab_3_rrf_scale_invariance_audit()
    assert r3["rrf_is_scale_invariant"] is True
    assert r3["naive_is_scale_invariant"] is False
    assert r3["case2_rrf_winner"] == 1
    assert r3["case2_naive_winner"] == 0


def test_exp_a_bpe_fertility_and_word_oov_breakit() -> None:
    res_a = pt_labs.exp_a_bpe_scaling_and_oov_breakit(save_plot=False)
    assert res_a["bpe_oov_rate"] == 0.0
    assert res_a["bpe_roundtrip_exact"] is True
    assert res_a["word_level_oov_combined"] > 0.30
    assert res_a["final_zh_fertility_balanced"] < res_a["final_zh_fertility_en_dominant"] * 0.75


def test_exp_b_minhash_dedup_cuts_memorization_and_val_loss() -> None:
    res_b = pt_labs.exp_b_minhash_lsh_and_memorization_dedup(steps=120, seed=42, save_plot=False)
    # Exact-string dedup fails on footer-jittered near-duplicates; MinHash catches 100% of them.
    assert res_b["exact_string_dedup_size"] > 2000
    assert res_b["canary_copies_removed_by_minhash"] == res_b["canary_copies_injected"]
    assert res_b["clean_docs_false_dropped"] < 30
    # At identical training compute, MinHash-Dedup achieves lower held-out val loss and prevents canary memorization.
    assert res_b["dedup_lm"]["final_val_loss"] < res_b["raw_lm"]["final_val_loss"] - 0.10
    assert res_b["raw_lm"]["final_canary_loss"] < 0.50
    assert res_b["dedup_lm"]["final_canary_loss"] > 3.50


def test_exp_c_hybrid_rrf_beats_bm25_dense_and_naive_sum() -> None:
    res_c = pt_labs.exp_c_bm25_dense_and_hybrid_rrf(train_steps=240, seed=42, save_plot=False)
    lex = res_c["results_by_slice"]["lexical_id"]
    sem = res_c["results_by_slice"]["semantic_paraphrase"]
    ov = res_c["results_by_slice"]["overall"]

    # Opposite specialist regimes: BM25 wins exact IDs, Dense wins semantic paraphrases.
    assert lex["bm25"]["mrr"] > lex["dense"]["mrr"] + 0.50
    assert sem["dense"]["mrr"] > sem["bm25"]["mrr"] + 0.50
    # Naive raw-score addition is hijacked by BM25 scale on semantic queries.
    assert sem["naive_raw_sum"]["mrr"] < sem["hybrid_rrf"]["mrr"] - 0.40
    # Hybrid RRF (k=60) strictly dominates all three baselines overall on both MRR and Recall@5.
    assert ov["hybrid_rrf"]["mrr"] > ov["bm25"]["mrr"] + 0.25
    assert ov["hybrid_rrf"]["mrr"] > ov["dense"]["mrr"] + 0.15
    assert ov["hybrid_rrf"]["mrr"] > ov["naive_raw_sum"]["mrr"] + 0.20
    assert ov["hybrid_rrf"]["recall@5"] > ov["dense"]["recall@5"] + 0.10
