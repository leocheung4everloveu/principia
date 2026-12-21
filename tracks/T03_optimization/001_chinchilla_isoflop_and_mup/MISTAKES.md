# `T03/001` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T03/001`.

---

## 1. Overly Large Probe LR (`0.05`) Saturated Cross-Entropy & Masked SP Coordinate Check Explosion

- **Initial Defect & Observed Behavior**: The first core unit test called `run_mup_coordinate_check` with `base_lr = 0.05` across widths `(64, 512)`. Surprisingly, SP's `delta_out_logits` growth ratio measured only `1.12x` (instead of `> 10x`), failing the assertion.
- **Root Cause**: At `base_lr = 0.05`, even the narrow `width = 64` SP model already overshot on step 1, killing a large fraction of ReLU units and pushing logits into cross-entropy saturation (`softmax -> one-hot`, zeroing gradients by step 2). Both widths hit the same saturation ceiling, hiding the linear width explosion.
- **Resolution**: Lowered the Coordinate Check probe LR to the unsaturated regime `base_lr = 1e-3` (matching Yang et al., 2022 Fig. 8 practice). Immediately, SP exposed its textbook **`53.16x`** logit explosion and **`21.41x`** hidden-layer explosion across `64 -> 1024` (`16x` width), while $\mu$P stayed flat at **`1.05x`** and **`1.15x`**.

---

## 2. Hoffmann et al. (2022) Approach 3 Rounded Constants Yield `92.6 tok/param`, Not `20 tok/param` (`Lab 1`)

- **Observed Behavior**: Plugging the exact rounded parameters published in Hoffmann et al. (2022) Approach 3 (`E = 1.69, A = 406.4, B = 410.7, alpha = 0.34, beta = 0.28`) into the exact Lagrange multiplier formula at `C = 5.76e23` FLOPs yields `N_opt = 32.2B` and `D_opt = 2982.3B` (`92.6` tokens/param), rather than the headline `~20` tokens/param rule of thumb (`70B` params, `1.4T` tokens).
- **Root Cause**: This is a well-documented primary-literature discrepancy investigated by **Besiroglu et al. (2024)** (*Chinchilla Scaling: A Replication Attempt*, arXiv:2404.10102): the Chinchilla paper's Approach 3 table rounded $\alpha, \beta$ to two decimal places (`0.34, 0.28`), and because $N_{\text{opt}}$ depends exponentially on $\beta / (\alpha + \beta)$ and $G = (\alpha A / (\beta B))^{1/(\alpha+\beta)}$, tiny rounding shifts in $\alpha, \beta$ shift the absolute token-to-parameter ratio substantially while leaving the qualitative power-law tradeoff intact.
- **Documentation**: Preserved Hoffmann et al.'s exact published constants in `principia.scaling` for transparency and cited Besiroglu et al. (2024) directly rather than silently fudging constants.

---

## 3. Single-Sample Variance in `Lab 2` & Width Span in `Exp C`

- **Observed Behavior**:
  1. In `Lab 2`, evaluating `sum(|x_j|)` on a single Gaussian draw at `n = 32` introduced `~30%` sampling noise (`SP = 22.1x`, `muP = 1.38x`). Averaging over 32 Monte Carlo draws converged cleanly to exact theoretical expectations (`SP = 15.76x`, `muP = 0.98x`).
  2. In `Exp C`, spanning only `8x` width (`64 -> 512`) produced a `2`-octave SP LR shift where `lr*(64) = 2^-7` had not yet severely diverged at `width = 512` (`1.768` vs `muP 1.731`). Expanding the width span to `16x` (`32 -> 512`) exposed a full `3`-octave (`8x`) SP optimal LR drift (`-6 -> -9`) and a clean `+0.429 nat` SP zero-shot transfer penalty (`1.878` vs `1.449` oracle), whereas $\mu$P locked four consecutive widths (`32, 64, 128, 256`) at exact `2^-6` and transferred to `width = 512` within `+0.019 nats` of oracle (`1.621` vs `1.602`).

---

## Scope Limitations

1. **MLP vs Full Attention $\mu$P**: `Exp B/C` replicate Yang et al.'s MLP $\mu$P rules (`in`, `hidden`, `readout`). Full Transformer $\mu$P additionally scales attention logits by `1 / d_head` instead of `1 / sqrt(d_head)` when scaling head dimension `d_head` (whereas scaling `n_heads` at fixed `d_head` keeps `1 / sqrt(d_head)`).
2. **Micro-Scale IsoFLOP Exponents**: `Exp A` trains 3-layer streaming MLPs (`N ~ 1K–50K`) on a synthetic power-law spectral teacher, yielding `a = 0.39, b = 0.61`. While exact exponents `(a, b)` are task- and architecture-dependent, the convex IsoFLOP parabola structure and `a + b = 1` compute-optimal law are universal.
