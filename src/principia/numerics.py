"""IEEE-754 floating-point physics and Roofline hardware performance bounds."""
from __future__ import annotations

import math
import struct
from typing import Dict


def fp32_to_bf16_rne(x: float) -> float:
    """Exact bit-level IEEE-754 Round-to-Nearest-Even conversion from FP32 to BF16."""
    u = struct.unpack(">I", struct.pack(">f", x))[0]
    if (u & 0x7F800000) == 0x7F800000:
        u_out = u & 0xFFFF0000
        return struct.unpack(">f", struct.pack(">I", u_out))[0]
    lsb = (u >> 16) & 1
    u_rounded = (u + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", u_rounded))[0]


def bf16_ulp(x: float) -> float:
    """Unit in the Last Place for normal BF16 numbers: 2^(floor(log2(|x|)) - 7)."""
    if x == 0.0:
        return 2.0 ** (-133)
    k = math.floor(math.log2(abs(x)))
    return 2.0 ** (k - 7)


def roofline_linear_layer(
    batch_size: int,
    d_model: int,
    bytes_per_param: float,
    peak_tflops: float,
    bandwidth_tbs: float,
) -> Dict[str, float]:
    """
    Compute Roofline metrics (Williams et al., 2009) for Y = X W (X: B x d, W: d x d).
    """
    flops = 2.0 * batch_size * d_model * d_model
    bytes_moved = bytes_per_param * (d_model * d_model + 2.0 * batch_size * d_model)
    intensity = flops / bytes_moved
    ridge = peak_tflops / bandwidth_tbs
    attainable_tflops = min(peak_tflops, bandwidth_tbs * intensity)
    return {
        "intensity_flop_per_byte": intensity,
        "ridge_point": ridge,
        "attainable_tflops": attainable_tflops,
        "compute_utilization": attainable_tflops / peak_tflops,
        "is_memory_bound": 1.0 if intensity < ridge else 0.0,
    }
