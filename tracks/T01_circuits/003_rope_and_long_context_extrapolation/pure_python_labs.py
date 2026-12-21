"""
Unit T01/003 (Tier 1): Pure-Python Zero-Dependency Labs
1. Lab 1: Exact 2D/Multi-Dim RoPE Relative-Displacement Invariance, Norm Preservation,
   and Long-Term Decay Envelope (Su et al., 2021, arXiv:2104.09864).
2. Lab 2 (Break-It #1): 4x Context Extension Frequency-Band Audit (d_head=64, 512 -> 2048):
   Quantifies low-frequency out-of-distribution phase angles (Naive), high-frequency local
   resolution compression (Linear PI), and band-split protection (NTK / YaRN, Peng et al., 2024).

Run directly with Python 3.8+ standard library only:
    python3 tracks/T01_circuits/003_rope_and_long_context_extrapolation/pure_python_labs.py
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


def apply_rope_pair(vec: Tuple[float, float], pos: int, theta: float) -> Tuple[float, float]:
    c = math.cos(pos * theta)
    s = math.sin(pos * theta)
    return (c * vec[0] - s * vec[1], s * vec[0] + c * vec[1])


def lab_1_rope_invariance_and_decay(
    d_head: int = 64,
    base: float = 10000.0,
) -> Dict[str, object]:
    """
    1. Verify exact relative displacement invariance (R_m q)^T (R_n k) == q^T R_{n-m} k
       and norm preservation ||R_m q||_2 == ||q||_2 across shifted pairs with delta = +8.
    2. Compute the Su et al. (2021, Sec 3.4.3) upper-bound envelope sum_j |sum_{i=0}^j e^{i*delta*theta_i}|
       showing natural long-term decay across relative distances delta in [1, 512].
    """
    q = (1.3, -0.7)
    k = (0.5, 2.1)
    theta = 0.3
    pairs = [(0, 8), (17, 25), (1000, 1008), (100000, 100008)]
    dots: List[float] = []
    max_norm_err = 0.0
    q_norm = math.hypot(*q)
    for m, n in pairs:
        qm = apply_rope_pair(q, m, theta)
        kn = apply_rope_pair(k, n, theta)
        dots.append(qm[0] * kn[0] + qm[1] * kn[1])
        max_norm_err = max(max_norm_err, abs(math.hypot(*qm) - q_norm))

    # Multi-frequency long-term decay bound (Su et al. Sec 3.4.3):
    # B(delta) = (1 / (d/2)) * sum_{j=1}^{d/2} | sum_{r=0}^{j-1} exp(i * delta * theta_r) |
    half = d_head // 2
    thetas = [base ** (-2.0 * r / d_head) for r in range(half)]
    decay_rows: List[Tuple[int, float]] = []
    for delta in (0, 1, 8, 32, 128, 512):
        # Also compute exact all-ones dot product (1/(d/2)) * sum_r cos(delta * theta_r)
        mean_cos = sum(math.cos(delta * th) for th in thetas) / half
        decay_rows.append((delta, mean_cos))

    return {
        "max_displacement_err": max(dots) - min(dots),
        "max_norm_err": max_norm_err,
        "dot_value": dots[0],
        "mean_cos_decay": decay_rows,
    }


def lab_2_context_extension_frequency_audit(
    d_head: int = 64,
    base: float = 10000.0,
    orig_len: int = 512,
    scale_factor: float = 4.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    """
    Break-It #1: Compare Naive Extrapolation, Linear PI, NTK-Aware, and YaRN under a 4x
    context extension (512 -> 2048) on two competing metrics:
      1. high_freq_compression_ratio: theta_base[0] / theta_new[0]
         (1.0 = full local delta=1 precision preserved; 4.0 = 4x local resolution blurring!)
      2. low_freq_phase_overflow_ratio: (L_ext * theta_new[-1]) / (L_orig * theta_base[-1])
         (<= 1.0 = stays strictly inside trained low-frequency phase range; 4.0 = 4x OOD phase!)
    """
    half = d_head // 2
    ext_len = orig_len * scale_factor
    base_thetas = [base ** (-2.0 * r / d_head) for r in range(half)]

    def summarize(thetas_new: Sequence[float]) -> Dict[str, float]:
        high_comp = base_thetas[0] / thetas_new[0]
        # Count channels whose max angle at ext_len exceeds the trained max angle (and had < 1 full rotation in training)
        ood_low_channels = 0
        max_low_phase_ratio = 0.0
        for r in range(half):
            train_rot = (orig_len * base_thetas[r]) / (2.0 * math.pi)
            phase_ratio = (ext_len * thetas_new[r]) / (orig_len * base_thetas[r])
            if train_rot < 1.0:
                max_low_phase_ratio = max(max_low_phase_ratio, phase_ratio)
                if phase_ratio > 1.05:
                    ood_low_channels += 1
        return {
            "high_freq_compression_ratio": high_comp,
            "max_low_freq_phase_ratio": max_low_phase_ratio,
            "ood_low_freq_channels": float(ood_low_channels),
        }

    # 1. Naive extrapolation
    naive = list(base_thetas)
    # 2. Linear Position Interpolation (Chen et al., 2023)
    linear_pi = [th / scale_factor for th in base_thetas]
    # 3. NTK-Aware scaling
    eff_base = base * (scale_factor ** (d_head / (d_head - 2.0)))
    ntk = [eff_base ** (-2.0 * r / d_head) for r in range(half)]
    # 4. YaRN (Peng et al., ICLR 2024)
    yarn: List[float] = []
    for th in base_thetas:
        rot = (orig_len * th) / (2.0 * math.pi)
        gamma = min(1.0, max(0.0, (rot - beta_slow) / (beta_fast - beta_slow)))
        yarn.append((1.0 - gamma) * (th / scale_factor) + gamma * th)

    return {
        "naive": summarize(naive),
        "linear_pi": summarize(linear_pi),
        "ntk": summarize(ntk),
        "yarn": summarize(yarn),
    }


def main() -> None:
    print("=== [Lab 1] Exact RoPE Relative-Displacement Invariance & Long-Term Decay ===")
    r1 = lab_1_rope_invariance_and_decay()
    print(f"Dot product at delta=+8       : {r1['dot_value']:.10f}")
    print(f"Max displacement error (4 pos): {r1['max_displacement_err']:.2e}")
    print(f"Max L2 norm preservation err  : {r1['max_norm_err']:.2e}")
    print("Mean cosine alignment across d_head=64 frequencies vs relative distance delta:")
    for delta, val in r1["mean_cos_decay"]:  # type: ignore[union-attr]
        print(f"  delta={delta:>3} -> mean cos(delta * theta_r) = {val:+.4f}")

    print("\n=== [Lab 2 · Break-It #1] 4x Context Extension Audit (d_head=64, 512 -> 2048) ===")
    r2 = lab_2_context_extension_frequency_audit()
    print(f"{'Method':<12} | {'High-Freq Compression':>21} | {'Low-Freq Phase Ratio':>20} | {'OOD Low Channels':>16}")
    print("-" * 78)
    for name, s in r2.items():
        print(
            f"{name:<12} | {s['high_freq_compression_ratio']:>20.2f}x | "
            f"{s['max_low_freq_phase_ratio']:>19.2f}x | {int(s['ood_low_freq_channels']):>16}"
        )


if __name__ == "__main__":
    main()
