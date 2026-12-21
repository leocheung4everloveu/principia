"""
Unit T02/003 (Tier 1): Pure-Python First-Principles Labs (Zero External Dependencies)
1. Lab 1: Additive Linear Attention vs Delta-Rule Exact Key Overwrite & Rank-d Capacity Wall
   - Proves Additive Linear Attention fails on key overwrite (retrieves v_old + v_new),
     whereas DeltaNet erases v_old cleanly (0.00e+00 error).
   - Demonstrates the hard linear-algebra Rank-d Capacity Wall of fixed-size state S in R^{d x d}
     when inserting M > d distinct key-value pairs (exact 0.0 error for M <= d orthogonal keys,
     inevitable interference collapse for M > d).
2. Lab 2 (Break-It #1): Unnormalized Key Spectral Explosion & 3:1 Hybrid 128K Memory Audit
   - Proves why L2 key normalization is mandatory in DeltaNet: ||k||=1.8 with beta=1.0 gives
     eigenvalue (1 - beta ||k||^2) = -2.24, exploding ||S_t||_F by >10^8 in 25 steps!
   - Audits 64-layer BF16 inference state/KV memory at L=128K across MHA, GQA-8, 3:1 Hybrid
     (48 DeltaNet + 16 GQA-8), and Pure Gated DeltaNet (O(1) constant state).

Run:
    python3 tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/pure_python_labs.py
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from principia.numerics import kv_cache_bytes_per_token


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _unit(v: Sequence[float]) -> List[float]:
    n = _norm(v)
    return [x / n for x in v]


def _mat_vec(S: Sequence[Sequence[float]], x: Sequence[float]) -> List[float]:
    return [_dot(row, x) for row in S]


def _frobenius(S: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(x * x for row in S for x in row))


# ---------------------------------------------------------------------------
# Lab 1: Exact Key Overwrite & Fixed-State Rank-d Capacity Wall
# ---------------------------------------------------------------------------

def lab_1_overwrite_and_capacity_wall(d: int = 16, seed: int = 42) -> Dict[str, object]:
    """
    Part A (Key Overwrite):
      Write (k0 -> v_old), then overwrite (k0 -> v_new) with unit key k0 and beta=1.0.
      - Additive Linear Attention: S = v_old k0^T + v_new k0^T -> S k0 = v_old + v_new (corrupted!)
      - DeltaNet: S = S_0 + (v_new - S_0 k0) k0^T = v_new k0^T -> S k0 = v_new (exact!)

    Part B (Rank-d Capacity Wall):
      Insert M distinct unit key-value pairs into S in R^{d x d} using Delta Rule (beta=1.0).
      - First d keys are exact orthonormal basis vectors e_0..e_{d-1}; overflow keys beyond d
        are random unit vectors (which MUST lie in the span of e_0..e_{d-1}!).
      - For M <= d: exact zero retrieval error (0.00e+00).
      - For M > d: inevitable interference degrades stored pairs monotonically!
    """
    rng = random.Random(seed)
    k0 = _unit([rng.gauss(0.0, 1.0) for _ in range(d)])
    v_old = _unit([rng.gauss(0.0, 1.0) for _ in range(d)])
    v_new = _unit([rng.gauss(0.0, 1.0) for _ in range(d)])

    # Additive linear attention state
    S_lin = [[v_old[i] * k0[j] + v_new[i] * k0[j] for j in range(d)] for i in range(d)]
    out_lin = _mat_vec(S_lin, k0)
    err_lin = _norm([a - b for a, b in zip(out_lin, v_new)])

    # DeltaNet state: step 1 writes v_old, step 2 erases v_old and writes v_new
    S_dn = [[v_old[i] * k0[j] for j in range(d)] for i in range(d)]
    pred_old = _mat_vec(S_dn, k0)
    for i in range(d):
        delta_i = v_new[i] - pred_old[i]
        for j in range(d):
            S_dn[i][j] += delta_i * k0[j]
    out_dn = _mat_vec(S_dn, k0)
    err_dn = _norm([a - b for a, b in zip(out_dn, v_new)])

    # Part B: Capacity wall sweep M in {4, 8, 12, 16, 20, 28, 40}
    max_m = 48
    keys: List[List[float]] = []
    vals: List[List[float]] = []
    for m in range(max_m):
        if m < d:
            k_vec = [1.0 if j == m else 0.0 for j in range(d)]
        else:
            k_vec = _unit([rng.gauss(0.0, 1.0) for _ in range(d)])
        keys.append(k_vec)
        vals.append(_unit([rng.gauss(0.0, 1.0) for _ in range(d)]))

    capacity_rows: List[Dict[str, float]] = []
    for M in (4, 8, 12, 16, 20, 28, 40, 48):
        S = [[0.0] * d for _ in range(d)]
        for t in range(M):
            kt, vt = keys[t], vals[t]
            vp = _mat_vec(S, kt)
            for i in range(d):
                di = vt[i] - vp[i]
                for j in range(d):
                    S[i][j] += di * kt[j]
        # Measure mean cosine similarity and mean L2 retrieval error across all M stored pairs
        cos_sum = 0.0
        err_sum = 0.0
        for t in range(M):
            ret = _mat_vec(S, keys[t])
            rn = max(_norm(ret), 1e-12)
            cos_sum += _dot(ret, vals[t]) / rn
            err_sum += _norm([a - b for a, b in zip(ret, vals[t])])
        capacity_rows.append(
            {
                "n_pairs": float(M),
                "mean_cos": cos_sum / M,
                "mean_l2_err": err_sum / M,
            }
        )

    return {
        "d": float(d),
        "overwrite_err_linear": err_lin,
        "overwrite_err_deltanet": err_dn,
        "capacity_sweep": capacity_rows,
    }


# ---------------------------------------------------------------------------
# Lab 2 (Break-It #1): Unnormalized Key Explosion & 3:1 Hybrid 128K Audit
# ---------------------------------------------------------------------------

def lab_2_spectral_explosion_and_hybrid_memory(
    d: int = 8,
    steps: int = 25,
    unnorm_scale: float = 1.8,
    seq_len: int = 131072,
) -> Dict[str, object]:
    """
    Part A: Compare DeltaNet state norm ||S_t||_F under repeated unit key (||k||=1.0)
      vs unnormalized key (||k||=1.8) with beta=1.0.
      Eigenvalue along k is (1 - beta ||k||^2):
        - ||k|| = 1.0 -> lambda =  0.00 (exact projection, strictly contractive)
        - ||k|| = 1.8 -> lambda = -2.24 (|lambda| > 1 -> exponential explosion!)

    Part B: 64-layer BF16 memory footprint at L = 128K tokens (n_heads=32, d_head=128):
      - Full MHA (32 KV)
      - Full GQA-8 (8 KV)
      - 3:1 Hybrid (48 Gated DeltaNet + 16 GQA-8)
      - Pure Gated DeltaNet (64 DeltaNet, O(1) constant state independent of L!)
    """
    k_unit = [1.0 if i == 0 else 0.0 for i in range(d)]
    k_big = [unnorm_scale * x for x in k_unit]
    v_const = [1.0 if i == 0 else 0.0 for i in range(d)]

    def run_norm_trace(k_vec: Sequence[float]) -> Tuple[float, float]:
        S = [[0.0] * d for _ in range(d)]
        # Seed initial non-zero component along k
        S[0][0] = 0.5
        for _ in range(steps):
            vp = _mat_vec(S, k_vec)
            for i in range(d):
                di = v_const[i] - vp[i]
                for j in range(d):
                    S[i][j] += di * k_vec[j]
        eig = 1.0 - _dot(k_vec, k_vec)
        return eig, _frobenius(S)

    eig_norm, norm_norm = run_norm_trace(k_unit)
    eig_unnorm, norm_unnorm = run_norm_trace(k_big)

    # Part B: 64-layer 128K BF16 memory audit (per sequence, GB)
    n_layers = 64
    n_heads = 32
    d_head = 128
    bpe = 2

    mha_gb = kv_cache_bytes_per_token("mha", n_layers, n_heads, d_head, bpe) * seq_len / (1024 ** 3)
    gqa8_gb = kv_cache_bytes_per_token("gqa", n_layers, n_heads, d_head, bpe, n_kv_heads=8) * seq_len / (1024 ** 3)
    # Fixed O(1) DeltaNet state per layer: n_heads * d_head * d_head * bpe
    deltanet_layer_bytes = n_heads * d_head * d_head * bpe
    pure_dn_gb = (n_layers * deltanet_layer_bytes) / (1024 ** 3)
    # 3:1 Hybrid: 48 DeltaNet layers + 16 GQA-8 layers
    hybrid_3_1_gb = (
        48 * deltanet_layer_bytes
        + kv_cache_bytes_per_token("gqa", 16, n_heads, d_head, bpe, n_kv_heads=8) * seq_len
    ) / (1024 ** 3)

    return {
        "normalized_eig": eig_norm,
        "normalized_final_norm": norm_norm,
        "unnormalized_eig": eig_unnorm,
        "unnormalized_final_norm": norm_unnorm,
        "mem_128k_gb": {
            "mha_64L": mha_gb,
            "gqa8_64L": gqa8_gb,
            "hybrid_3_1_gqa8": hybrid_3_1_gb,
            "pure_deltanet_64L": pure_dn_gb,
            "hybrid_savings_vs_gqa8_pct": (1.0 - hybrid_3_1_gb / gqa8_gb) * 100.0,
            "pure_dn_compression_vs_gqa8": gqa8_gb / pure_dn_gb,
        },
    }


def main() -> None:
    print("=== [Lab 1] Key Overwrite & Fixed-State Rank-16 Capacity Wall ===")
    r1 = lab_1_overwrite_and_capacity_wall(d=16)
    print(f"Key Overwrite L2 Error | Additive Linear = {r1['overwrite_err_linear']:.4f} | DeltaNet = {r1['overwrite_err_deltanet']:.2e}")
    print(f"{'M Pairs':>8} | {'Mean Cosine':>12} | {'Mean L2 Error':>14}")
    print("-" * 40)
    for row in r1["capacity_sweep"]:
        print(f"{int(row['n_pairs']):8d} | {row['mean_cos']:12.4f} | {row['mean_l2_err']:14.4e}")

    print("\n=== [Lab 2 · Break-It #1] Spectral Explosion & 128K 3:1 Hybrid Memory Audit ===")
    r2 = lab_2_spectral_explosion_and_hybrid_memory()
    print(f"Normalized   (||k||=1.0): eig={r2['normalized_eig']:+.2f} -> ||S_25||_F = {r2['normalized_final_norm']:.4f}")
    print(f"Unnormalized (||k||=1.8): eig={r2['unnormalized_eig']:+.2f} -> ||S_25||_F = {r2['unnormalized_final_norm']:.3e} (EXPLODED!)")
    m = r2["mem_128k_gb"]
    print(
        f"64L BF16 @ 128K | MHA={m['mha_64L']:.2f} GB | GQA-8={m['gqa8_64L']:.2f} GB | "
        f"3:1 Hybrid={m['hybrid_3_1_gqa8']:.2f} GB ({m['hybrid_savings_vs_gqa8_pct']:.1f}% < GQA-8) | "
        f"Pure DeltaNet={m['pure_deltanet_64L']:.3f} GB ({m['pure_dn_compression_vs_gqa8']:.0f}x < GQA-8)"
    )


if __name__ == "__main__":
    main()
