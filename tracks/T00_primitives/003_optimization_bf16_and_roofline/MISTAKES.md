# `T00/003` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T00/003`.

---

## 1. Oracle `SGD+Momentum` Outperforming Muon on a Pure Convex Quadratic (`Exp A`)

- **Observed Behavior**: On the orthogonally rotated `32x32` quadratic (`kappa = 200`), 180-step final losses were `AdamW = 12.82`, `Muon = 8.65e-2`, and `SGD+Momentum = 2.36e-10`.
- **Root Cause**:
  1. `SGD+Momentum` was parameterized with closed-form oracle step size and momentum derived from the exact known spectrum `[1, 200]`, and its gradient norm decays linearly to zero near the optimum.
  2. Muon normalizes every update to an approximately orthogonal matrix (`||O||_2 ~ 1`), stripping gradient magnitude information. Its terminal precision therefore depends strictly on the external learning-rate decay schedule rather than natural gradient shrinkage.
- **Implication**: On convex quadratics with known global curvature bounds, classical Heavy-Ball momentum is provably optimal. Muon's practical advantage emerges in deep non-convex transformers where per-layer curvature varies across orders of magnitude and cannot be precomputed analytically (evaluated in `T03_optimization`).

---

## 2. Under-Scaled Learning Rate in Initial `BF16` Swamping Experiment (`Exp B`)

- **Observed Behavior**: The first draft of `Exp B` used `X_reg ~ 0.25 * N(0, 1)` and `lr = 2e-3` for 300 steps. Pure `BF16` stalled at `0.23722 -> 0.23722`, but `FP32 Master` only moved to `0.23671`, failing the convergence assertion.
- **Root Cause**: Averaging MSE over `256 * 64` entries reduced per-parameter gradient magnitude to `~2e-3`, making `lr * g ~ 4e-6` too small even for `FP32` accumulation over 300 steps.
- **Resolution**: Setting `X_reg * 0.5` and `lr = 0.8` placed single-step updates at `|lr * g| ~ 0.0016`, cleanly inside the swamping window `|delta| < 0.5 * ULP_BF16(1.5) = 0.00390625` while allowing 400 steps of `FP32 Master` accumulation to reduce MSE by `97.5%` (`0.94898 -> 0.02336`).

---

## 3. Non-Monotonic Hardware Micro-Kernel Artifacts in CPU Roofline (`Exp C`)

- **Observed Behavior**: Empirical CPU measurements exhibited two small deviations from an idealized piecewise-linear Roofline:
  1. Latency increased from `B = 1` (`3.37 ms`) to `B = 2` (`5.45 ms`) before dropping to `3.66 ms` at `B = 4`.
  2. Achieved throughput dipped slightly from `B = 128` (`57.91 GFLOP/s`) to `B = 256` (`51.70 GFLOP/s`) before reaching `66.84 GFLOP/s` at `B = 512`.
- **Root Cause**:
  1. BLAS dispatches `B = 1` to dedicated matrix-vector kernels (`SGEMV`, no packing overhead), whereas `B >= 2` enters general `SGEMM` kernels with fixed cache-tiling packing overhead that amortizes for `B >= 4`.
  2. The `2048 x 2048` FP32 weight matrix occupies `16 MB`; crossing L2/L3 cache residency thresholds and OS scheduling jitter introduces minor step effects on host CPUs.

---

## Scope Limitations

1. `Exp C` benchmarks host CPU silicon (no CUDA GPU present on this machine); GPU Tensor Core Roofline profiling (`BF16`/`FP8`) can be executed directly with the same script when a GPU is available.
2. Full language-model pretraining comparisons of Muon vs AdamW with $\mu$P width scaling are deferred to `T03_optimization`.
