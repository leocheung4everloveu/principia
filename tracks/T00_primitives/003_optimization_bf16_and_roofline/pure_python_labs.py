"""
Unit T00/003 (Tier 1): Pure-Python Zero-Dependency Labs
Ill-Conditioned Optimization & Rotation Sensitivity, IEEE-754 BF16 Bit-Level Rounding
& Weight-Update Swamping, and Roofline Arithmetic Intensity Bounds.

Run directly with Python 3.8+ standard library only:
    python3 tracks/T00_primitives/003_optimization_bf16_and_roofline/pure_python_labs.py
"""
from __future__ import annotations

import math
import struct
from typing import Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# Lab 1: Axis-Aligned vs Rotated 2D Quadratic (kappa = 100)
#        GD vs Polyak Momentum vs Adam (Break-It #1: Coordinate Rotation!)
# ---------------------------------------------------------------------------

def _quadratic_eval_and_grad(
    x: float,
    y: float,
    lam1: float,
    lam2: float,
    angle_deg: float,
) -> Tuple[float, float, float]:
    """
    f(u) = 0.5 * u^T (R^T diag(lam1, lam2) R) u
    Rotating coordinates by angle_deg leaves eigenvalues and kappa=lam1/lam2 IDENTICAL,
    but introduces off-diagonal Hessian coupling that breaks coordinate-wise Adam.
    """
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    # z = R u
    z1 = c * x + s * y
    z2 = -s * x + c * y
    loss = 0.5 * (lam1 * z1 * z1 + lam2 * z2 * z2)
    # grad_u = R^T (diag(lam) z)
    gz1 = lam1 * z1
    gz2 = lam2 * z2
    gx = c * gz1 - s * gz2
    gy = s * gz1 + c * gz2
    return loss, gx, gy


def lab_1_optimizer_rotation_2d(
    kappa: float = 100.0,
    steps: int = 120,
    angles: Sequence[float] = (0.0, 37.0),
) -> Dict[str, Dict[str, float]]:
    """
    Compare theoretical-optimal GD, theoretical-optimal Polyak Momentum, and Adam
    on the same kappa=100 quadratic at angle=0 deg (axis-aligned) vs angle=37 deg (rotated).
    """
    lam1, lam2 = kappa, 1.0
    eta_gd = 2.0 / (lam1 + lam2)
    eta_mom = (2.0 / (math.sqrt(lam1) + math.sqrt(lam2))) ** 2
    beta_mom = ((math.sqrt(lam1) - math.sqrt(lam2)) / (math.sqrt(lam1) + math.sqrt(lam2))) ** 2
    eta_adam = 0.08
    b1, b2, eps = 0.9, 0.999, 1e-8

    out: Dict[str, Dict[str, float]] = {}
    for deg in angles:
        # Rotate initial point with the ellipse so distance along each eigenvector is identical
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        x0 = c * 1.0 - s * 1.0
        y0 = s * 1.0 + c * 1.0

        xg, yg = x0, y0
        xm, ym, vxm, vym = x0, y0, 0.0, 0.0
        xa, ya, mxa, mya, vxa, vya = x0, y0, 0.0, 0.0, 0.0, 0.0

        init_loss, _, _ = _quadratic_eval_and_grad(x0, y0, lam1, lam2, deg)

        for t in range(1, steps + 1):
            # 1. Optimal GD
            _, gx, gy = _quadratic_eval_and_grad(xg, yg, lam1, lam2, deg)
            xg -= eta_gd * gx
            yg -= eta_gd * gy

            # 2. Optimal Polyak Heavy-Ball Momentum
            _, gx, gy = _quadratic_eval_and_grad(xm, ym, lam1, lam2, deg)
            vxm = beta_mom * vxm + gx
            vym = beta_mom * vym + gy
            xm -= eta_mom * vxm
            ym -= eta_mom * vym

            # 3. Adam (coordinate-wise diagonal preconditioner)
            _, gx, gy = _quadratic_eval_and_grad(xa, ya, lam1, lam2, deg)
            mxa = b1 * mxa + (1.0 - b1) * gx
            mya = b1 * mya + (1.0 - b1) * gy
            vxa = b2 * vxa + (1.0 - b2) * gx * gx
            vya = b2 * vya + (1.0 - b2) * gy * gy
            mhx = mxa / (1.0 - b1 ** t)
            mhy = mya / (1.0 - b1 ** t)
            vhx = vxa / (1.0 - b2 ** t)
            vhy = vya / (1.0 - b2 ** t)
            xa -= eta_adam * mhx / (math.sqrt(vhx) + eps)
            ya -= eta_adam * mhy / (math.sqrt(vhy) + eps)

        lg, _, _ = _quadratic_eval_and_grad(xg, yg, lam1, lam2, deg)
        lm, _, _ = _quadratic_eval_and_grad(xm, ym, lam1, lam2, deg)
        la, _, _ = _quadratic_eval_and_grad(xa, ya, lam1, lam2, deg)

        out[f"angle_{int(deg)}deg"] = {
            "init_loss": init_loss,
            "gd_final_loss": lg,
            "momentum_final_loss": lm,
            "adam_final_loss": la,
        }
    return out


# ---------------------------------------------------------------------------
# Lab 2: Bit-Level IEEE-754 BF16 Rounding, Swamping Break-It & Non-Associativity
# ---------------------------------------------------------------------------

def fp32_to_bf16_rne(x: float) -> float:
    """Exact bit-level IEEE-754 Round-to-Nearest-Even conversion from FP32 to BF16."""
    u = struct.unpack(">I", struct.pack(">f", x))[0]
    if (u & 0x7F800000) == 0x7F800000:
        # Inf or NaN: preserve top 16 bits (quiet NaN payload if needed)
        u_out = u & 0xFFFF0000
        return struct.unpack(">f", struct.pack(">I", u_out))[0]
    lsb = (u >> 16) & 1
    u_rounded = (u + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", u_rounded))[0]


def bf16_ulp(x: float) -> float:
    """ULP(x) = 2^(floor(log2(|x|)) - 7) for normal BF16 numbers."""
    if x == 0.0:
        return 2.0 ** (-133)
    k = math.floor(math.log2(abs(x)))
    return 2.0 ** (k - 7)


def lab_2_bf16_physics_and_swamping() -> Dict[str, object]:
    """
    1. Verify BF16 ULP grid around x=12.0 (ULP = 0.0625).
    2. Break-It #2 (Weight-Update Swamping): Adding step=1e-3 to w=1.0 in pure BF16
       10,000 times yields w=1.0000 (0% progress!) because 1e-3 < 0.5 * ULP_BF16(1.0) = 0.00390625.
    3. Verify FP64 non-associativity: (1e16 + -1e16) + 1.0 != 1e16 + (-1e16 + 1.0).
    """
    samples = [12.000, 12.020, 12.03125, 12.040, 12.0625]
    rounding_table = [(v, fp32_to_bf16_rne(v)) for v in samples]

    # Break-It: pure BF16 accumulator vs FP32 master accumulator
    w_bf16 = fp32_to_bf16_rne(1.0)
    w_fp32 = 1.0
    delta = 1e-3
    n_steps = 10000
    for _ in range(n_steps):
        w_bf16 = fp32_to_bf16_rne(w_bf16 + delta)
        w_fp32 += delta

    a, b, c = 1e16, -1e16, 1.0
    assoc_left = (a + b) + c
    assoc_right = a + (b + c)

    return {
        "ulp_at_12": bf16_ulp(12.0),
        "ulp_at_1": bf16_ulp(1.0),
        "rounding_table": rounding_table,
        "swamping_steps": n_steps,
        "swamping_delta": delta,
        "w_bf16_after": w_bf16,
        "w_fp32_after": w_fp32,
        "assoc_left": assoc_left,
        "assoc_right": assoc_right,
        "assoc_diff": abs(assoc_left - assoc_right),
    }


# ---------------------------------------------------------------------------
# Lab 3: Roofline Model (H100 SXM5 FP8 & BF16) — Decode Starvation vs Prefill
# ---------------------------------------------------------------------------

def lab_3_roofline_bounds(
    d: int = 8192,
    batches: Sequence[int] = (1, 8, 64, 256, 512, 2048),
) -> Dict[str, object]:
    """
    H100 SXM5 dense tensor core specs (NVIDIA datasheet):
      - FP8 dense:  Pi = 1979 TFLOPS, beta = 3.35 TB/s, b = 1 byte  -> I* = 590.75 FLOP/Byte
      - BF16 dense: Pi =  989 TFLOPS, beta = 3.35 TB/s, b = 2 bytes -> I* = 295.22 FLOP/Byte
    Linear layer Y = X W (X: B x d, W: d x d):
      W_FLOP = 2 * B * d^2,  Q_Byte = b * (d^2 + 2 * B * d)
    """
    specs = {
        "H100_FP8": {"pi_tflops": 1979.0, "beta_tbs": 3.35, "b_bytes": 1.0},
        "H100_BF16": {"pi_tflops": 989.0, "beta_tbs": 3.35, "b_bytes": 2.0},
    }
    report: Dict[str, object] = {}
    for name, sp in specs.items():
        pi = sp["pi_tflops"]
        beta = sp["beta_tbs"]
        b = sp["b_bytes"]
        ridge = pi / beta
        rows: List[Dict[str, float]] = []
        for B in batches:
            flops = 2.0 * B * d * d
            bytes_moved = b * (d * d + 2.0 * B * d)
            intensity = flops / bytes_moved
            attainable_tflops = min(pi, beta * intensity)
            util = attainable_tflops / pi
            rows.append(
                {
                    "B": float(B),
                    "intensity": intensity,
                    "attainable_tflops": attainable_tflops,
                    "compute_util": util,
                    "memory_bound": 1.0 if intensity < ridge else 0.0,
                }
            )
        report[name] = {"ridge_point": ridge, "rows": rows}
    return report


def main() -> None:
    print("=== [Lab 1 · Break-It #1] kappa=100 Quadratic: Axis-Aligned (0 deg) vs Rotated (37 deg) ===")
    opt_res = lab_1_optimizer_rotation_2d(kappa=100.0, steps=120)
    for k, r in opt_res.items():
        print(
            f"  {k:<12} | init={r['init_loss']:.2f} | "
            f"GD={r['gd_final_loss']:.3e} | Momentum={r['momentum_final_loss']:.3e} | "
            f"Adam={r['adam_final_loss']:.3e}"
        )

    print("\n=== [Lab 2 · Break-It #2] IEEE-754 BF16 ULP, Weight Swamping & Non-Associativity ===")
    fp = lab_2_bf16_physics_and_swamping()
    print(f"ULP_BF16(12.0) = {fp['ulp_at_12']:.5f}, ULP_BF16(1.0) = {fp['ulp_at_1']:.7f}")
    for orig, rounded in fp["rounding_table"]:  # type: ignore[union-attr]
        print(f"  FP32 {orig:>8.5f} -> BF16 {rounded:>8.5f}")
    print(
        f"Swamping ({fp['swamping_steps']} steps of +{fp['swamping_delta']} onto w=1.0): "
        f"Pure BF16 w={fp['w_bf16_after']:.4f} vs FP32 w={fp['w_fp32_after']:.4f}"
    )
    print(
        f"FP64 Non-Associativity: (1e16 + -1e16) + 1.0 = {fp['assoc_left']} vs "
        f"1e16 + (-1e16 + 1.0) = {fp['assoc_right']}"
    )

    print("\n=== [Lab 3] H100 SXM5 Roofline (d=8192): Decode Starvation vs Prefill Saturation ===")
    roof = lab_3_roofline_bounds()
    for name, data in roof.items():
        print(f"\n  {name} (Ridge I* = {data['ridge_point']:.1f} FLOP/Byte):")  # type: ignore[index]
        print(f"    {'B':>5} | {'Intensity I':>12} | {'Attainable TFLOPS':>17} | {'Compute Util':>12} | {'Regime':<13}")
        print("    " + "-" * 70)
        for row in data["rows"]:  # type: ignore[index]
            regime = "Memory-Bound" if row["memory_bound"] else "Compute-Bound"
            print(
                f"    {int(row['B']):>5} | {row['intensity']:>12.2f} | "
                f"{row['attainable_tflops']:>17.2f} | {row['compute_util']:>11.2%} | {regime:<13}"
            )


if __name__ == "__main__":
    main()
