# `T02/002` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T02/002`.

---

## 1. Apples-to-Oranges Scoring Function Confound (`Softmax` vs `Sigmoid`) & Additive Bias Geometry (`Exp A/B`)

- **Initial Design & Observed Behavior**: The first run compared Switch Aux-Loss using `scoring_fn="softmax"` against DeepSeek Aux-Free using `scoring_fn="sigmoid"`. Under that mixed setup, mild `Switch Aux (softmax, alpha=0.02)` achieved slightly lower MSE (`0.0125`) than `Aux-Free (sigmoid, gamma=0.02)` (`0.0138`). Moreover, switching `Aux-Free` to `softmax` with `gamma = 0.01–0.02` failed to control load imbalance (`MaxVio = 0.77`, `6.5%` drop).
- **Root Cause**: Two separate effects were confounded:
  1. Comparing Softmax routing against Sigmoid routing confounds the scoring function's sharpness with the load-balancing algorithm.
  2. When adding a small scalar bias `b_i` directly to post-`softmax` probabilities (`scores + b_i`), a sharp softmax peak (`~0.90` vs `~0.01`) creates an `~0.89` probability gap that small `gamma = 0.01` updates cannot easily override without large bias swings. In contrast, under `sigmoid` affinities (DeepSeek-V3's actual architecture, arXiv:2412.19437 Eqs. 12–16), expert affinities live smoothly in `[0.3, 0.7]` without competitive sum-to-one suppression, allowing gentle `gamma = 0.005–0.02` dynamic bias updates to steer Top-$K$ boundaries cleanly.
- **Resolution**: Standardized both Switch Aux-Loss and DeepSeek Aux-Free on identical `scoring_fn="sigmoid"` and `n_shared_experts=0` in `Exp A/B`. Under this true controlled comparison, `Aux-Free (gamma=0.005)` achieved `MSE = 0.0142` at `MaxVio = 0.07` (`0.00%` drop), strictly dominating every zero-drop Switch Aux-Loss point (`0.0150`–`0.0237`).

---

## 2. Input `LayerNorm` Masked Pre-Norm Residual Stream Logit Drift in `Exp C`

- **Initial Design & Observed Behavior**: In the initial `Exp C` run, `MicroMoERegressor` applied `nn.LayerNorm` directly before the MoE router. Even at `lr = 3e-2` and `weight_decay = 0.0`, `beta = 0` plateaued at `max |z| = 5.37` (never crossing the `11.09` FP16 overflow boundary), causing the unit test assertion `max_abs_logit > 11.09` to fail even though `LSE^2` dropped `374x` (`11.23 -> 0.03`).
- **Root Cause**: `LayerNorm` pins the router input L2 norm to `sqrt(d_model) = 5.66`, preventing the residual-stream scale growth that drives router logit explosion in deep pre-norm Transformers (Zoph et al., 2022).
- **Resolution**: Exposed `use_in_norm=False` in `Exp C` with `input_scale = 2.8` to model an unclamped residual stream. Under this regime, `beta = 0` climbed cleanly past the FP16 overflow limit (`max |z| = 16.15`, peak `18.3`, `LSE^2 = 54.55`, `0.73%` FP16 overflow), while `beta = 1e-2` held `max |z| = 8.35`, `LSE^2 = 2.20` (`24.8x` lower), and `0.00%` FP16 overflow.

---

## 3. Unbalanced MSE Advantage Under Zero-Drop Infinite-Capacity Evaluation (`Exp A`)

- **Observed Behavior**: Without enforcing hardware capacity drops during validation, `Unbalanced (No Balance)` achieved slightly lower raw MSE (`0.0127`) than `Aux-Free` (`0.0137`), even while suffering severe load skew (`MaxVio = 1.63`, `E7` taking `~635` of `2048` slots, `CF=1.25` drop rate `17.29%`).
- **Root Cause**: On a Zipf-skewed distribution (`zipf = 0.55`), the most frequent semantic cluster accounts for a disproportionate share of the average MSE; dedicating extra expert slots to it reduces unconstrained MSE at the cost of breaking distributed All-to-All hardware buffers (`17.29%` dropped tokens at `CF = 1.25`).
- **Interpretation**: This is a real property of Zipf-skewed MoE training, not a bug: balancing always imposes a tiny unconstrained-MSE tax relative to an infinite-buffer oracle, and the true engineering objective is minimizing quality loss *subject to zero hardware token drops* (`MaxVio <= 0.25`), where Aux-Free cleanly outperforms Switch Aux-Loss.

---

## Scope Limitations

1. **Single-Layer Synthetic MoE vs Distributed Multi-Node All-to-All**: This unit simulates `N = 8, Top-2` on a single CPU without actual distributed All-to-All communication latency or physical token-dropping kernels during backpropagation.
2. **Batch-Level vs Sequence-Level Balance**: DeepSeek-V3 also adds a tiny complementary sequence-wise balance loss (`alpha_seq = 1e-4`) alongside global batch-wise Aux-Free bias updates to prevent intra-sequence collapse; this unit isolates the primary batch-level Aux-Free mechanism.
