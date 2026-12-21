"""
Unit T02/001 (Tier 1): Pure-Python First-Principles Labs (Zero External Dependencies)
1. Lab 1: Analytical KV-Cache Footprint & Max-Concurrency Audit across Frontier Specs
   (Llama-3-70B and DeepSeek-V2-236B class models: MHA vs GQA vs MQA vs MLA).
2. Lab 2 (Break-It #1): Exact Algebraic Proof of RoPE x W_UK Non-Commutativity
   - Proves Decoupled RoPE enables exact machine-precision matrix absorption (W_UK into W_UQ).
   - Proves Coupled RoPE breaks matrix absorption catastrophically because R(n) W_UK != W_UK R(n).

Run:
    python3 tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/pure_python_labs.py
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence

from principia.numerics import kv_cache_bytes_per_token


# ---------------------------------------------------------------------------
# Pure-Python Linear Algebra Helpers
# ---------------------------------------------------------------------------

def _mat_vec(A: Sequence[Sequence[float]], v: Sequence[float]) -> List[float]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in A]


def _vec_mat(v: Sequence[float], A: Sequence[Sequence[float]]) -> List[float]:
    cols = len(A[0])
    return [sum(v[i] * A[i][j] for i in range(len(v))) for j in range(cols)]


def _transpose(A: Sequence[Sequence[float]]) -> List[List[float]]:
    rows, cols = len(A), len(A[0])
    return [[A[i][j] for i in range(rows)] for j in range(cols)]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _apply_rope_1d(x: Sequence[float], pos: int, base: float = 10000.0) -> List[float]:
    d = len(x)
    out = [0.0] * d
    for r in range(d // 2):
        theta = base ** (-2.0 * r / d)
        ang = pos * theta
        c, s = math.cos(ang), math.sin(ang)
        x0, x1 = x[2 * r], x[2 * r + 1]
        out[2 * r] = x0 * c - x1 * s
        out[2 * r + 1] = x0 * s + x1 * c
    return out


# ---------------------------------------------------------------------------
# Lab 1: Frontier Model KV-Cache Footprint & Concurrency Ceiling Audit
# ---------------------------------------------------------------------------

def lab_1_kv_cache_frontier_audit(
    kv_budget_gb: float = 40.0,
    seq_len: int = 32768,
) -> Dict[str, Dict[str, float]]:
    """
    Compare BF16 (2 bytes/elem) KV-cache footprint per token and maximum concurrent
    batch size within a fixed `kv_budget_gb` HBM KV budget at `seq_len` context.

    Reference architecture: DeepSeek-V2-class geometry (60 layers, 128 Q heads, d_head=128).
    """
    n_layers = 60
    n_heads = 128
    d_head = 128
    bpe = 2  # BF16

    specs = {
        "mha_128kv": kv_cache_bytes_per_token("mha", n_layers, n_heads, d_head, bpe),
        "gqa_8kv": kv_cache_bytes_per_token("gqa", n_layers, n_heads, d_head, bpe, n_kv_heads=8),
        "mqa_1kv": kv_cache_bytes_per_token("mqa", n_layers, n_heads, d_head, bpe),
        "mla_512_64": kv_cache_bytes_per_token(
            "mla", n_layers, n_heads, d_head, bpe, d_kv_lora=512, d_rope=64
        ),
    }

    budget_bytes = kv_budget_gb * (1024 ** 3)
    mha_b = specs["mha_128kv"]
    results: Dict[str, Dict[str, float]] = {}
    for name, b_per_tok in specs.items():
        gb_per_seq = (b_per_tok * seq_len) / (1024 ** 3)
        max_batch = math.floor(budget_bytes / (b_per_tok * seq_len))
        results[name] = {
            "bytes_per_tok": float(b_per_tok),
            "kb_per_tok": b_per_tok / 1024.0,
            "compression_vs_mha": mha_b / b_per_tok,
            "reduction_pct": (1.0 - b_per_tok / mha_b) * 100.0,
            "gb_per_32k_seq": gb_per_seq,
            "max_batch_in_40gb": float(max_batch),
        }
    return results


# ---------------------------------------------------------------------------
# Lab 2 (Break-It #1): Algebraic Proof of RoPE x W_UK Non-Commutativity
# ---------------------------------------------------------------------------

def lab_2_rope_noncommutativity_proof(
    d_c: int = 8,
    d_nope: int = 8,
    d_rope: int = 4,
    pos_q: int = 37,
    pos_k: int = 11,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Demonstrate mathematically why MLA requires Decoupled RoPE:
      1. Decoupled RoPE (DeepSeek-V2):
           decompressed = <q_c, c_kv @ W_UK> + <R(m) q_r, R(n) k_r>
           absorbed     = <q_c @ W_UK^T, c_kv> + <R(m) q_r, R(n) k_r>
         Exact identity -> |decompressed - absorbed| ~ 1e-15.
      2. Coupled RoPE (Break-It):
           true_coupled   = <R(m) q_c, R(n) (c_kv @ W_UK)>
           naive_absorbed = <(R(m) q_c) @ W_UK^T, R(n) c_kv>
         Because R(n) and W_UK do NOT commute (R(n)(c W_UK) != (R(n) c) W_UK),
         naive absorption diverges catastrophically!
    """
    rng = random.Random(seed)
    q_c = [rng.gauss(0.0, 1.0) for _ in range(d_nope)]
    q_r = [rng.gauss(0.0, 1.0) for _ in range(d_rope)]
    c_kv = [rng.gauss(0.0, 1.0) for _ in range(d_c)]
    k_r = [rng.gauss(0.0, 1.0) for _ in range(d_rope)]
    W_UK = [[rng.gauss(0.0, 1.0 / math.sqrt(d_c)) for _ in range(d_nope)] for _ in range(d_c)]
    W_UK_T = _transpose(W_UK)

    # 1. Decoupled RoPE: exact matrix absorption
    k_c_decomp = _vec_mat(c_kv, W_UK)
    q_r_rot = _apply_rope_1d(q_r, pos_q)
    k_r_rot = _apply_rope_1d(k_r, pos_k)

    score_decoupled_decomp = _dot(q_c, k_c_decomp) + _dot(q_r_rot, k_r_rot)
    q_c_absorbed = _vec_mat(q_c, W_UK_T)
    score_decoupled_absorbed = _dot(q_c_absorbed, c_kv) + _dot(q_r_rot, k_r_rot)
    decoupled_abs_err = abs(score_decoupled_decomp - score_decoupled_absorbed)

    # 2. Coupled RoPE (d_c == d_nope so we can even attempt R(n) on c_kv):
    # True score applies RoPE AFTER decompressing k = c_kv @ W_UK
    q_c_rot = _apply_rope_1d(q_c, pos_q)
    k_c_rot_true = _apply_rope_1d(k_c_decomp, pos_k)
    score_coupled_true = _dot(q_c_rot, k_c_rot_true)

    # Naive absorption commutes R(n) across W_UK (invalid!)
    q_rot_absorbed = _vec_mat(q_c_rot, W_UK_T)
    c_kv_rot = _apply_rope_1d(c_kv, pos_k)
    score_coupled_naive = _dot(q_rot_absorbed, c_kv_rot)

    # Also measure commutator norm ||R(n)(c W_UK) - (R(n) c) W_UK||_2
    k_c_commuted = _vec_mat(c_kv_rot, W_UK)
    commutator_norm = math.sqrt(sum((a - b) ** 2 for a, b in zip(k_c_rot_true, k_c_commuted)))
    coupled_abs_err = abs(score_coupled_true - score_coupled_naive)
    coupled_rel_err = coupled_abs_err / max(abs(score_coupled_true), 1e-12)

    return {
        "score_decoupled_decomp": score_decoupled_decomp,
        "score_decoupled_absorbed": score_decoupled_absorbed,
        "decoupled_abs_err": decoupled_abs_err,
        "score_coupled_true": score_coupled_true,
        "score_coupled_naive": score_coupled_naive,
        "coupled_abs_err": coupled_abs_err,
        "coupled_rel_err": coupled_rel_err,
        "commutator_norm": commutator_norm,
    }


def main() -> None:
    print("=== [Lab 1] Frontier KV-Cache & Concurrency Audit (60L, 128H, d=128, BF16, 40GB KV @ 32K) ===")
    r1 = lab_1_kv_cache_frontier_audit()
    print(f"{'Mechanism':<12} | {'KB/tok':>9} | {'vs MHA':>8} | {'Reduction':>9} | {'GB/32K seq':>10} | {'Max Batch':>9}")
    print("-" * 72)
    for name, m in r1.items():
        print(
            f"{name:<12} | {m['kb_per_tok']:9.2f} | {m['compression_vs_mha']:7.2f}x | "
            f"{m['reduction_pct']:8.2f}% | {m['gb_per_32k_seq']:10.3f} | {int(m['max_batch_in_40gb']):9d}"
        )

    print("\n=== [Lab 2 · Break-It #1] RoPE x W_UK Non-Commutativity Proof ===")
    r2 = lab_2_rope_noncommutativity_proof()
    print(
        f"Decoupled RoPE (DeepSeek-V2): decomp={r2['score_decoupled_decomp']:+.10f}, "
        f"absorbed={r2['score_decoupled_absorbed']:+.10f}, abs_err={r2['decoupled_abs_err']:.2e}"
    )
    print(
        f"Coupled RoPE (Break-It)     : true  ={r2['score_coupled_true']:+.10f}, "
        f"naive_abs={r2['score_coupled_naive']:+.10f}, abs_err={r2['coupled_abs_err']:.4f} "
        f"(rel_err={r2['coupled_rel_err']:.1%}, ||[R_n, W_UK]||={r2['commutator_norm']:.4f})"
    )


if __name__ == "__main__":
    main()
