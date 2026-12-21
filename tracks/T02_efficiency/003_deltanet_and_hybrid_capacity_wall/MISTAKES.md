# `T02/003` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T02/003`.

---

## 1. Omitting Causal `ShortConv1d` Stalls RoPE-Free DeltaNet on Key-Value Binding (`Exp B`)

- **Initial Design & Observed Behavior**: The first version of `DeltaNetAttention` omitted the depthwise causal short convolution used in official DeltaNet / Gated DeltaNet blocks (Yang et al., 2024 Fig. 1; Yang et al., 2025 Fig. 1). Without `ShortConv1d` (and without RoPE), 2-layer `DeltaNet` and `Gated DeltaNet` achieved only `43.85%` and `48.83%` on dynamic key overwrite, and `55.8%` even on simple 4-pair MQAR.
- **Root Cause**: Standard Transformers solve `[k_1, v_1, ..., q_1 -> v_1]` via a Layer-0 RoPE Previous-Token Head that shifts `k_p` onto `v_p`'s position. A RoPE-free linear attention layer without local convolution lacks an immediate mechanism to bind adjacent `(t-1, t)` tokens inside one layer.
- **Resolution**: Added the official optional causal depthwise `ShortConv1d(kernel_size=2)` + SiLU activation to `DeltaNetAttention` (`use_short_conv=True`). Dynamic overwrite accuracy immediately jumped from `43.85% -> 100.00%` (`DeltaNet`) and `48.83% -> 99.87%` (`Gated DeltaNet`), and `3:1 Hybrid` jumped from `53.52% -> 99.80%` at `M = 4` and `99.71%` at `M = 12`.

---

## 2. Two-Layer Additive Linear Attention Evades Key-Overwrite Failure via Norm Ramp (`Exp B1`)

- **Observed Behavior**: When `Sub-Exp B1` initially used **2 layers** with `ShortConv1d` and `d_head = 16` on only 4 keys, `Additive Linear Attention` unexpectedly reached `97.27%` (nearly tying `DeltaNet`'s `100.00%`).
- **Root Cause**: With a second layer and MLP, an additive linear attention model can use Layer 0's cumulative sum to construct a monotonically growing position-dependent norm multiplier `gamma(t)` so that later writes to the same key carry exponentially larger vector norms than earlier writes (`v_old + 10 * v_new ≈ v_new` after LayerNorm/softmax readout).
- **Resolution**: Isolated the fundamental single-layer memory update rule (`1` layer, `6` keys updated `3x = 18` writes, `d_head = 12`). Under direct 1-layer evaluation where the recurrent state itself must erase stale values, `Additive Linear` dropped cleanly to `41.21%` while `DeltaNet` (`100.00%`) and `Gated DeltaNet` (`99.87%`) preserved near-perfect overwrite accuracy.

---

## 3. 3:1 Hybrid Outperforms 4-Layer Full Softmax Attention Under Fixed Step Budget (`Exp B2`)

- **Observed Behavior**: At `M = 8` and `M = 12` under the fixed 320-step training budget, `3:1 Hybrid` achieved `99.90%` and `99.71%`, whereas 4-layer `Full Softmax Attention (0:4)` only reached `23.73%` and `21.48%` (despite reaching `100.00%` at `M = 4`).
- **Root Cause**: Pure RoPE Softmax Attention (without `ShortConv1d`) requires crossing a multi-layer induction phase transition (as studied in `T01/002`) before Layer 0 forms a sharp Previous-Token Head across longer sequences (`M = 8..12`). In `3:1 Hybrid`, Layers 0 and 1 are Gated DeltaNet blocks equipped with `ShortConv1d`, which immediately perform local `(key, val)` binding from step 1, handing cleanly bound `(k_p, v_p)` representations directly to Layer 2's unbounded Softmax Attention for exact $O(L)$ lookup.
- **Interpretation**: This is a genuine architectural synergy also observed at scale in Gated DeltaNet-H2 (Yang et al., ICLR 2025) and hybrid 3:1 LLMs, though with longer training (`>600` steps) 4-layer Full Attention also crosses its induction phase transition and reaches `~100%`.

---

## 4. Isotropic vs Correlated Unnormalized Keys in `Exp A`

- **Observed Behavior**: With i.i.d. isotropic random keys in `R^8` scaled to `||k||_2 = 1.65`, `||S_32||_F` grew to `2.89e+02` over 32 steps (slower than the 1D worst-case `|1 - 1.65^2|^32 ~ 10^7` because random unit vectors spread energy across all 8 orthogonal directions).
- **Resolution**: Modeled realistic repeated/correlated token keys (`0.75 * k_shared + 0.25 * k_noise`, scaled to `||k||_2 = 1.80`), reproducing the exact spectral instability (`||S_32||_F = 5.638e+09` vs `5.908` under L2 normalization).

---

## Scope Limitations

1. **Pure PyTorch Chunkwise WY vs Fused Triton Kernels**: `deltanet_chunkwise_wy` uses eager `torch.linalg.solve_triangular` for exact algebraic clarity and CPU portability; production training relies on fused hardware-aware Triton/FlashLinearAttention kernels (FLA) to realize GPU Tensor Core speedup.
2. **Micro-Scale State Dimension**: `Exp B2` uses `d_head_linear = 4` (`2` heads, total per-layer rank `8`) so the fixed-state capacity wall manifests cleanly at `M = 8..12` pairs on CPU. Frontier 3:1 hybrid models use `d_head = 128` (`n_heads = 32..64`), pushing the capacity wall into hundreds/thousands of long-range needle facts while obeying the same linear-algebraic rank bound.
