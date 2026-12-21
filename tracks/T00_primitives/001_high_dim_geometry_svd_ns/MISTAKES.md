# `T00/001` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T00/001`.

---

## 1. Non-Orthogonal Rank-1 Ablation Under Independent Labels (`Exp C`)

- **Initial Hypothesis**: Under `cos(u_utility, r_refusal) = 0.8`, projecting out the refusal direction `r_hat` from the first linear layer (`W' = W - (W r_hat) r_hat^T`) would degrade utility accuracy by more than 15 percentage points.
- **Observed Behavior**: In the initial high-SNR configuration (`signal_amp = 1.6`, `noise_std = 0.25`, independent labels), utility accuracy remained `1.000 -> 1.000` across `cos in [0.0, 0.8]`.
- **Root Cause**: With statistically independent labels (`y_util ⊥ y_ref`), reading along `u = cos(theta) r_hat + sin(theta) u_perp` introduces large interference from `r_hat`. Gradient descent therefore rotates the utility readout onto the orthogonal complement `u_perp`. As long as the residual orthogonal SNR `(A * sin(theta)) / sigma_eps` stays well above `1`, removing `r_hat` leaves the learned classifier invariant.
- **Resolution & Follow-Up Finding**: Sweeping `cos` through `[0.0, 0.99]` at `noise_std = 0.55` across both independent (`rho = 0.0`) and correlated training labels (`rho = 0.75`, evaluated on balanced test data) isolated two distinct regimes:
  1. At `cos = 0.0, rho = 0.75`, rank-1 ablation *improved* balanced-test utility (`94.8% -> 97.7%`) by removing the spurious training-time shortcut along `r_hat`.
  2. Significant collateral utility loss occurs once `sin(theta)` approaches the noise floor (`cos >= 0.85`), reaching `-21.5 pp` (`77.5% -> 56.0%`) at `cos = 0.99`.

---

## 2. Digon Local Equilibrium in Toy Superposition (`Exp A`)

- **Observed Behavior**: Using steep importance decay `I_i = 0.7^i` (`n = 20, m = 5`) with constant-LR Adam for 1,800 steps stalled at `10/20` represented features (`mean D_i = 0.496`, `max |off_diag| = 1.012`), failing the high-density superposition assertion (`>= 14/20`).
- **Root Cause**: `10/20` corresponds to five antipodal digon pairs (`2m = 10`, dot product `-1.0`), where `ReLU` eliminates cross-feature interference completely. For `i >= 10`, `0.7^i <= 0.028` produces negligible gradients relative to escaping the five-digon local minimum within 1,800 steps.
- **Resolution**: Switching to milder decay `I_i = 0.95^i` with cosine learning-rate annealing over 2,200 steps reproduced all three regimes from Elhage et al. (2022): dedicated orthogonal axes (`5/20`), antipodal digons (`10/20`), and polytope superposition (`16/20` at `S = 0.90`, `18/20` at `S = 0.97`).

---

## 3. Iteration Count for Cubic vs Quintic Newton–Schulz (`Lab 2A`)

- **Observed Behavior**: At initial condition number `kappa = 20`, 8 steps of classic cubic Newton–Schulz reached `sigma_2 = 0.8888` (`kappa = 1.125`), missing an initial `< 1.05` test threshold.
- **Root Cause**: After Frobenius normalization, `sigma_2(0) = 1 / sqrt(401) ~ 0.0499`. In the small-singular-value regime `f_3(s) ~ 1.5 s`, reaching `~0.9` requires `ceil(log_{1.5}(1 / 0.05)) ~ 8` steps; two additional quadratic-convergence steps (10 total) bring `kappa` to `1.0005`.
- **Contrast with Muon Quintic**: The 5-step quintic polynomial compresses `kappa` to `1.09` by step 5, but intentionally oscillates within `[0.68, 1.13]` rather than converging monotonically to `1.0`. It should be treated as a fast spectral preconditioner, not an exact SVD substitute.

---

## 4. CPU Thread Contention on Small Matrices

- **Observed Behavior**: Running `Exp C` (small `(2000, 64) @ (64, 48)` GEMMs) on a multi-core CPU host with default PyTorch OpenMP threading exceeded 5 minutes due to futex synchronization overhead.
- **Resolution**: Explicitly invoking `torch.set_num_threads(1)` when CUDA is unavailable reduced total `pytorch_replication.py` runtime to ~21 s and unit tests to ~8.5 s.

---

## Scope Limitations

1. `Exp C` uses a two-layer MLP with synthetic linear features; multi-layer residual streams in real transformers can exhibit distributed subspaces and downstream self-repair (Hydra effect), deferred to `T05_mech_interp`.
2. `Exp B` evaluates static single-matrix spectral compression; end-to-end training dynamics of Muon vs AdamW on language models are deferred to `T03_optimization`.
