"""
Unit T01/001 (Tier 1): Pure-Python Zero-Dependency Labs
1. Lab 1 (Break-It #1): Dot-Product Variance & Exact Softmax Jacobian Gradient Saturation
   with vs without 1/sqrt(d_k) scaling (Vaswani et al., 2017, Sec. 3.2.1).
2. Lab 2: Exact Algebraic Equivalence between Concatenated Multi-Head Attention and
   Per-Head Decoupled (W_QK^h, W_OV^h) Residual-Stream Sum (Elhage et al., 2021).

Run directly with Python 3.8+ standard library only:
    python3 tracks/T01_circuits/001_attention_scaling_and_qk_ov/pure_python_labs.py
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence


def softmax(xs: Sequence[float]) -> List[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def softmax_jacobian_frob_norm(probs: Sequence[float]) -> float:
    """
    Exact Frobenius norm of Softmax Jacobian J_{ij} = a_i (delta_{ij} - a_j):
      ||J||_F^2 = sum_i a_i^2 (1 - a_i)^2 + sum_{i != j} a_i^2 a_j^2
    When a collapses to one-hot (a_max -> 1), ||J||_F -> 0 (gradient vanishing!).
    """
    sq_sum = 0.0
    n = len(probs)
    for i in range(n):
        ai = probs[i]
        for j in range(n):
            aj = probs[j]
            j_ij = ai * ((1.0 if i == j else 0.0) - aj)
            sq_sum += j_ij * j_ij
    return math.sqrt(sq_sum)


# ---------------------------------------------------------------------------
# Lab 1 (Break-It #1): 1/sqrt(d_k) Variance Stabilization & Jacobian Saturation
# ---------------------------------------------------------------------------

def lab_1_attention_scaling_and_jacobian(
    dims: Sequence[int] = (8, 32, 128, 512),
    n_keys: int = 16,
    trials: int = 300,
    seed: int = 7,
) -> List[Dict[str, float]]:
    """
    Sample q, k_1..k_S ~ N(0, I_{d_k}) independently (matching post-LayerNorm unit variance).
    Measure dot-product variance, max attention weight, and exact Softmax Jacobian norm ||J||_F
    with vs without 1/sqrt(d_k) scaling.
    """
    rng = random.Random(seed)
    rows: List[Dict[str, float]] = []
    for dk in dims:
        raw_dots: List[float] = []
        sc_dots: List[float] = []
        raw_max_w: List[float] = []
        sc_max_w: List[float] = []
        raw_j_norm: List[float] = []
        sc_j_norm: List[float] = []

        inv_sqrt_dk = 1.0 / math.sqrt(dk)
        for _ in range(trials):
            q = [rng.gauss(0.0, 1.0) for _ in range(dk)]
            ks = [[rng.gauss(0.0, 1.0) for _ in range(dk)] for _ in range(n_keys)]
            logits = [sum(a * b for a, b in zip(q, k)) for k in ks]
            sc_logits = [z * inv_sqrt_dk for z in logits]

            raw_dots.extend(logits)
            sc_dots.extend(sc_logits)

            p_raw = softmax(logits)
            p_sc = softmax(sc_logits)
            raw_max_w.append(max(p_raw))
            sc_max_w.append(max(p_sc))
            raw_j_norm.append(softmax_jacobian_frob_norm(p_raw))
            sc_j_norm.append(softmax_jacobian_frob_norm(p_sc))

        var_raw = sum(x * x for x in raw_dots) / len(raw_dots)
        var_sc = sum(x * x for x in sc_dots) / len(sc_dots)
        rows.append(
            {
                "d_k": float(dk),
                "raw_var": var_raw,
                "scaled_var": var_sc,
                "raw_max_weight": sum(raw_max_w) / trials,
                "scaled_max_weight": sum(sc_max_w) / trials,
                "raw_jacobian_norm": sum(raw_j_norm) / trials,
                "scaled_jacobian_norm": sum(sc_j_norm) / trials,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Lab 2: Exact Equivalence of Multi-Head Attention and Sum of (W_QK^h, W_OV^h)
# ---------------------------------------------------------------------------

def matmul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
    r, k_dim, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_dim)) for j in range(c)] for i in range(r)]


def transpose(A: Sequence[Sequence[float]]) -> List[List[float]]:
    return [list(col) for col in zip(*A)]


def causal_softmax_rows(scores: Sequence[Sequence[float]]) -> List[List[float]]:
    S = len(scores)
    out: List[List[float]] = []
    for i in range(S):
        prefix = scores[i][: i + 1]
        probs = softmax(prefix)
        out.append(probs + [0.0] * (S - 1 - i))
    return out


def lab_2_qk_ov_circuit_identity(
    seq_len: int = 6,
    d_model: int = 8,
    n_heads: int = 2,
    d_head: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Numerically verify the core algebraic identity of Elhage et al. (2021):
      Concat_h(Attn(X W_Q^h, X W_K^h, X W_V^h)) @ W_O
      === sum_h Softmax_causal(X W_QK^h X^T / sqrt(d_head)) @ (X W_OV^h)
    where W_QK^h = W_Q^h (W_K^h)^T and W_OV^h = W_V^h W_O^h.
    """
    rng = random.Random(seed)

    def rand_mat(r: int, c: int, scale: float = 0.5) -> List[List[float]]:
        return [[rng.gauss(0.0, scale) for _ in range(c)] for _ in range(r)]

    X = rand_mat(seq_len, d_model, scale=1.0)
    W_Qs = [rand_mat(d_model, d_head) for _ in range(n_heads)]
    W_Ks = [rand_mat(d_model, d_head) for _ in range(n_heads)]
    W_Vs = [rand_mat(d_model, d_head) for _ in range(n_heads)]
    W_Os = [rand_mat(d_head, d_model) for _ in range(n_heads)]
    inv_sqrt = 1.0 / math.sqrt(d_head)

    # Formulation 1: Standard concatenated Q/K/V -> concat -> W_O_full
    concat_z: List[List[float]] = [[] for _ in range(seq_len)]
    for h in range(n_heads):
        Q = matmul(X, W_Qs[h])
        K = matmul(X, W_Ks[h])
        V = matmul(X, W_Vs[h])
        raw_s = matmul(Q, transpose(K))
        sc_s = [[v * inv_sqrt for v in row] for row in raw_s]
        A = causal_softmax_rows(sc_s)
        Z = matmul(A, V)
        for i in range(seq_len):
            concat_z[i].extend(Z[i])
    W_O_full = [row for h in range(n_heads) for row in W_Os[h]]
    out_standard = matmul(concat_z, W_O_full)

    # Formulation 2: Decoupled per-head QK/OV circuit sum
    out_circuit = [[0.0] * d_model for _ in range(seq_len)]
    for h in range(n_heads):
        W_QK = matmul(W_Qs[h], transpose(W_Ks[h]))  # (d_model, d_model)
        W_OV = matmul(W_Vs[h], W_Os[h])            # (d_model, d_model)
        raw_s = matmul(matmul(X, W_QK), transpose(X))
        sc_s = [[v * inv_sqrt for v in row] for row in raw_s]
        A = causal_softmax_rows(sc_s)
        head_delta = matmul(A, matmul(X, W_OV))
        for i in range(seq_len):
            for j in range(d_model):
                out_circuit[i][j] += head_delta[i][j]

    max_err = max(
        abs(out_standard[i][j] - out_circuit[i][j])
        for i in range(seq_len)
        for j in range(d_model)
    )
    out_norm = math.sqrt(sum(v * v for row in out_standard for v in row))
    return {
        "max_abs_err": max_err,
        "rel_err": max_err / max(out_norm, 1e-12),
        "out_frob_norm": out_norm,
    }


def main() -> None:
    print("=== [Lab 1 · Break-It #1] 1/sqrt(d_k) Variance & Softmax Jacobian Gradient Saturation ===")
    print(
        f"{'d_k':>5} | {'Raw Var':>8} | {'Scaled Var':>10} | "
        f"{'Raw Max W':>9} | {'Sc Max W':>8} | {'Raw ||J||_F':>11} | {'Sc ||J||_F':>10}"
    )
    print("-" * 78)
    for r in lab_1_attention_scaling_and_jacobian():
        print(
            f"{int(r['d_k']):>5} | {r['raw_var']:>8.2f} | {r['scaled_var']:>10.2f} | "
            f"{r['raw_max_weight']:>8.2%} | {r['scaled_max_weight']:>7.2%} | "
            f"{r['raw_jacobian_norm']:>11.5f} | {r['scaled_jacobian_norm']:>10.5f}"
        )

    print("\n=== [Lab 2] Multi-Head Attention === Sum of Decoupled (W_QK^h, W_OV^h) Circuits ===")
    id_res = lab_2_qk_ov_circuit_identity()
    print(f"Output Frobenius norm : {id_res['out_frob_norm']:.6f}")
    print(f"Max absolute error    : {id_res['max_abs_err']:.2e}")
    print(f"Relative error        : {id_res['rel_err']:.2e}")


if __name__ == "__main__":
    main()
