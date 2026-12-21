"""
Unit T03/002 (Tier 1): Pure-Python First-Principles Labs (Zero External Dependencies)
1. Lab 1: Moonlight (2025) Rectangular Update-RMS Matching & WSD Horizon-Free Audit
   - Proves unscaled orthogonalized update RMS = 1/sqrt(max(A, B)) varies 3.74x across
     standard LLM matrix shapes (4096x1024 to 4096x14336), while Moonlight's
     0.2 * sqrt(max(A, B)) pins every rectangular shape to exact 0.2000 RMS.
   - Verifies WSD horizon-free invariance: step-500 LR is identical for 1000-step and
     2000-step runs (whereas Cosine diverges immediately when total horizon changes).
2. Lab 2 (Break-It #1): Why Polar Orthogonalization Corrupts Sparse Embedding Gradients
   - Demonstrates on an exact 2x2 diagonal/sparse token-row gradient [1.0, 1e-3] that
     exact polar orthogonalization inflates the rare/noisy token row by 1000x to 1.0,
     destroying Zipf rare-token embeddings (motivating Hybrid Muon + AdamW).

Run:
    python3 tracks/T03_optimization/002_muon_pretraining_micro_lm/pure_python_labs.py
"""
from __future__ import annotations

import math
from typing import Dict, List

from principia.scaling import wsd_lr_multiplier


# ---------------------------------------------------------------------------
# Lab 1: Moonlight Rectangular Update-RMS Matching & WSD Schedule Audit
# ---------------------------------------------------------------------------

def lab_1_moonlight_rms_and_wsd_audit() -> Dict[str, object]:
    """
    For an orthogonalized A x B matrix O with min(A, B) unit singular values:
        ||O||_F = sqrt(min(A, B))
        RMS(O)  = sqrt(min(A, B) / (A * B)) = 1 / sqrt(max(A, B))
    Multiplying by `0.2 * sqrt(max(A, B))` (Liu et al. / Moonlight, 2025) aligns
    every rectangular layer to exact RMS = 0.2000 (matching empirical AdamW update RMS).
    """
    shapes = [
        ("MLA_KV_down", 1024, 1024),
        ("GQA_KV_proj", 4096, 1024),
        ("Attn_QO_proj", 4096, 4096),
        ("SwiGLU_Up", 4096, 14336),
        ("SwiGLU_Down", 14336, 4096),
    ]
    rms_rows: List[Dict[str, float]] = []
    for name, rows, cols in shapes:
        unscaled_rms = math.sqrt(min(rows, cols) / float(rows * cols))
        scale = 0.2 * math.sqrt(float(max(rows, cols)))
        matched_rms = unscaled_rms * scale
        rms_rows.append(
            {
                "name": name,
                "rows": float(rows),
                "cols": float(cols),
                "unscaled_rms": unscaled_rms,
                "moonlight_scale": scale,
                "matched_rms": matched_rms,
            }
        )
    unscaled_vals = [r["unscaled_rms"] for r in rms_rows]
    unscaled_spread = max(unscaled_vals) / min(unscaled_vals)

    # WSD vs Cosine horizon-free comparison at checkpoint step=500 (T1=1000 vs T2=2000)
    def cos_lr(step: int, total: int, warmup: int = 100, min_r: float = 0.05) -> float:
        if step < warmup:
            return max(min_r, float(step + 1) / float(warmup))
        prog = min(1.0, float(step - warmup) / float(max(total - warmup, 1)))
        return min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog))

    wsd_t1000_s500 = wsd_lr_multiplier(500, total_steps=1000, warmup_steps=100, decay_steps=200)
    wsd_t2000_s500 = wsd_lr_multiplier(500, total_steps=2000, warmup_steps=100, decay_steps=400)
    cos_t1000_s500 = cos_lr(500, total=1000)
    cos_t2000_s500 = cos_lr(500, total=2000)

    return {
        "rms_rows": rms_rows,
        "unscaled_rms_spread": unscaled_spread,
        "max_matched_rms_err": max(abs(r["matched_rms"] - 0.2) for r in rms_rows),
        "wsd_horizon_diff_at_500": abs(wsd_t1000_s500 - wsd_t2000_s500),
        "cosine_horizon_diff_at_500": abs(cos_t1000_s500 - cos_t2000_s500),
    }


# ---------------------------------------------------------------------------
# Lab 2 (Break-It #1): Polar Orthogonalization Noise Explosion on Sparse Rows
# ---------------------------------------------------------------------------

def lab_2_sparse_embedding_polar_inflation(rare_grad: float = 1e-3, freq_grad: float = 1.0) -> Dict[str, float]:
    """
    Model a 2-token embedding gradient matrix G = diag(freq_grad, rare_grad):
      - Frequent token row has true gradient 1.0; rare/unseen token row has tiny noise 1e-3.
      - Exact polar factor Polar(G) = U V^T = diag(1.0, 1.0) inflates the rare token's
        update from 1e-3 to 1.0 (1000x noise amplification!), whereas decoupled SGD/AdamW
        with small-gradient damping keeps rare-row corruption bounded.
    """
    # Exact polar factor of positive diagonal matrix diag(a, b) is diag(1, 1)
    polar_freq = 1.0
    polar_rare = 1.0
    noise_inflation_factor = polar_rare / rare_grad

    # Compare 5-step quintic Newton-Schulz on normalized diagonal G / ||G||_F
    a, b, c = 3.4445, -4.7750, 2.0315
    norm_g = math.hypot(freq_grad, rare_grad)
    x0, x1 = freq_grad / norm_g, rare_grad / norm_g
    for _ in range(5):
        x0 = a * x0 + b * (x0 ** 3) + c * (x0 ** 5)
        x1 = a * x1 + b * (x1 ** 3) + c * (x1 ** 5)
    ns5_inflation = (x1 / x0) / (rare_grad / freq_grad)
    return {
        "freq_grad": freq_grad,
        "rare_grad": rare_grad,
        "exact_polar_rare_inflation": noise_inflation_factor,
        "ns5_rare_to_freq_ratio": x1 / x0,
        "ns5_relative_inflation": ns5_inflation,
    }


def main() -> None:
    print("=== [Lab 1] Moonlight Rectangular Update-RMS Matching & WSD Horizon Audit ===")
    r1 = lab_1_moonlight_rms_and_wsd_audit()
    print(f"{'Layer Shape':<14} | {'Dim':>11} | {'Unscaled RMS':>12} | {'Scale':>8} | {'Matched RMS':>11}")
    print("-" * 68)
    for row in r1["rms_rows"]:
        dim_s = f"{int(row['rows'])}x{int(row['cols'])}"
        print(
            f"{row['name']:<14} | {dim_s:>11} | {row['unscaled_rms']:12.5f} | "
            f"{row['moonlight_scale']:8.2f} | {row['matched_rms']:11.4f}"
        )
    print(
        f"Unscaled RMS spread = {r1['unscaled_rms_spread']:.2f}x | "
        f"Moonlight max err from 0.2 = {r1['max_matched_rms_err']:.2e}"
    )
    print(
        f"Step-500 LR diff (T=1000 vs T=2000) | WSD = {r1['wsd_horizon_diff_at_500']:.4f} (HORIZON-FREE!) | "
        f"Cosine = {r1['cosine_horizon_diff_at_500']:.4f}"
    )

    print("\n=== [Lab 2 · Break-It #1] Polar Orthogonalization Inflation on Sparse Embedding Rows ===")
    r2 = lab_2_sparse_embedding_polar_inflation()
    print(
        f"Input grad ratio (rare/freq) = {r2['rare_grad']/r2['freq_grad']:.1e} -> "
        f"Exact Polar inflation = {r2['exact_polar_rare_inflation']:.0f}x | "
        f"NS-5 relative inflation = {r2['ns5_relative_inflation']:.1f}x"
    )


if __name__ == "__main__":
    main()
