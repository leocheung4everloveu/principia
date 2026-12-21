# `T01/003` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T01/003`.

---

## 1. Naive RoPE Does Not Extrapolate Monotonically: Catching the `Delta = 26` Fourier Ghost Spike (`Exp A`)

- **Initial Hypothesis & Observed Behavior**: The initial test design assumed that because RoPE is strictly shift-invariant in dot-product algebra, a 2-layer RoPE induction model trained on `L_train = 24` would extrapolate zero-shot to `L_eval = 56` (`offset = 34`) with `> 70%` accuracy. In reality, Naive RoPE collapsed to `4.90%` at `offset = 16`, revived to `35.73%` at `offset = 22`, and collapsed again to `3.65%` at `offset = 28` and `9.90%` at `offset = 34`. Even on a pure position shift (`s1 >= 26`, keeping `offsets in [6..12]`), Naive RoPE dropped from `87.97%` to `14.06%`.
- **Root Cause**: Direct inspection of the L0 Previous-Token Head (`L0 H1`) relative-distance attention profile `Delta = i - j` exposed the exact mechanism (consistent with Barbero et al., 2024): during training on `L = 24`, the optimizer only constrains `q^T R(-Delta) k` on `Delta in [0, 23]`. At `i = 50` (`L = 56`), high/mid-frequency harmonics (`lambda_0 = 6.28, lambda_1 = 13.54, lambda_2 = 29.16`) constructively re-align around `Delta = 26`, combined with out-of-distribution phase extrapolation in slow channels (`lambda_3 = 62.8`). As a result, a **Fourier ghost spike at `Delta = 26`** captured `0.556` peak attention (`79.4%` across `Delta in {25, 26, 27}`), starving the true `Delta = 1` diagonal down from `0.540` (`i = 20`) to `0.086` (`i = 50`).
- **Resolution**: Made this harmonic hijacking phenomenon the centerpiece diagnostic of `Exp A` (`fig1` right panel), motivating why frequency-band scaling (`Exp B`) is mathematically necessary even for relative encodings.

---

## 2. Partial Leakage of Learned Absolute `W_pos` When `s1` Remains Inside `[1..23]` (`Exp A`)

- **Observed Behavior**: In the long-offset sweep at `L_eval = 56`, `Learned Abs W_pos` surprisingly scored `32.50%` at `offset = 34` and `41.87%` at `offset = 40`, outperforming Naive RoPE (`9.90%` and `7.71%`).
- **Root Cause**: When `L_eval = 56`, `span = 6`, and `offset = 40`, the first occurrence `s1` is constrained to `[1..10]`, which lies **strictly inside the trained positional window `[0..23]`**. Thus L0 Previous-Token attention operated normally on the first copy `s1..s1+5`, while at the second copy `s2 in [41..50]` the untrained `W_pos` rows had smaller random norm than trained `W_E`, allowing content-addressed L1 matching to partially leak through without suffering RoPE's `Delta = 26` ghost spike.
- **Resolution**: Added an explicit **Pure Position Shift** evaluation (`s1 >= 26`, `offsets in [6..12]`) so both `s1` and `s2` occupy untrained absolute rows `[26..55]`. Under this control, `Learned Abs W_pos` collapsed cleanly to `7.34%` (`L0 prev1 = 0.024`).

---

## 3. Destructive Base Compression (`rope_base = 32.0`) Starves Quasi-Static Semantic Channels (`Exp B`)

- **Initial Design & Observed Behavior**: An earlier version of `Exp B` attempted to compress `rope_base` to `32.0` (`d_head = 16, L_train = 24`) to mimic an LLM's `4K -> 16K` wavelength ratio. However, the base model failed to learn induction even in-distribution (`33.5%` after 600 steps; `20.0%` after 500 steps).
- **Root Cause**: With `base = 32.0` and `d_head = 16`, even the slowest channel has wavelength `2*pi / 32^(-14/16) = 130` tokens—rotating rapidly across `Delta in [6..14]` and leaving zero quasi-static (near-DC) channels for content-addressed L1 induction matching.
- **Resolution**: Evaluated 4x extension directly on the converged standard `base = 10000.0` RoPE checkpoint from `Exp A` (`87.97%` in-distribution accuracy), which possesses both sharp high-frequency positional channels and slow semantic channels.

---

## 4. Signal-to-Noise Dilution During 4x Long-Context Annealing (`Exp B`)

- **Observed Behavior**: During initial 4x annealing (`L_ext = 96`) with `span_len = 6` and `lr = 3e-3`, all four scaling methods *degraded* relative to zero-shot (`YaRN`: `26.6% -> 20.1%`).
- **Root Cause**: At `L_train = 24`, a 6-token repeated span supplies `5 / 23 = 21.7%` predictable induction targets; at `L_ext = 96`, a 6-token span supplies only `5 / 95 = 5.3%`, leaving `94.7%` of the cross-entropy loss dominated by uninformative uniform random noise tokens whose high-variance gradients overwrote the induction weights under `lr = 3e-3`.
- **Resolution**: Matched the pretraining predictable-token signal-to-noise ratio during short 4x annealing (`anneal_span_len = 16`, `15 / 95 = 15.8%` induction tokens, `lr = 1.5e-3`, `weight_decay = 1e-3`, 80 steps), cleanly separating all four scaling laws (`YaRN 46.72% > NTK 35.39% > Naive 27.66% > Linear PI 25.78%`).

---

## Scope Limitations

1. **Micro-Scale Attention-Only Architecture**: This unit studies a 2-layer, 2-head attention-only model (`L = 24 -> 96`) without LayerNorm, MLPs, or `<BOS>` attention sinks. Production LLMs (`L = 4K -> 128K`) exhibit smoother perplexity degradation due to dozens of layers and wider `d_head = 128` frequency banks, though the same high-frequency PI blur and low-frequency OOD phase mechanisms govern both regimes.
2. **Short-Budget Annealing**: `Exp B` uses an 80-step CPU annealing budget to compare sample efficiency of adaptation rather than training to 100% asymptotic convergence at `L = 96`.
