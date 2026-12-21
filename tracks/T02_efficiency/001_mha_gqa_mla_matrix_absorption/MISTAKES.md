# `T02/001` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T02/001`.

---

## 1. Subtracting `d_rope` from `d_head` Cripples MLA Content Capacity (`Exp B`)

- **Initial Defect & Observed Behavior**: In the first implementation of `MicroRecallTransformer`, MLA set `d_nope = d_head - d_rope` (reducing content head dimension from `16` to `8` when `d_rope = 8`) alongside aggressive query compression `d_q_lora = d_model // 2`. On 12-pair MQAR, MLA stalled near random-in-context accuracy (`14.4%–15.5%`) even at `KV = 32`.
- **Root Cause**: This misread DeepSeek-V2's architectural design (arXiv:2405.04434, Table 1): MLA keeps **full** content head dimensions (`d_nope = d_head`, `d_v = d_head`) and **concatenates** decoupled `d_rope` on top (`128 + 64 = 192` in DeepSeek-V2). Because neither `d_nope` nor `d_v` enters the absorbed KV cache (`d_c + d_rope` only), shrinking `d_nope` saves zero KV memory while severely throttling per-head content expressivity.
- **Resolution**: Adopted the exact DeepSeek-V2 convention (`d_nope = d_head`, `d_v = d_head`, decoupled `d_rope` concatenated). On 8-pair MQAR, `MLA-32 (c=24, r=8)` immediately jumped to **`100.00%`** (`Loss = 0.001`), matching full `MHA (128 f/tok)` at `1/4` the KV cache while `MQA (32 f/tok)` remained collapsed at `23.31%`.

---

## 2. Implicit QK-Norm Effect of MLA's Internal `q_norm` / `kv_norm` Under High Learning Rates (`Exp B`)

- **Observed Behavior**: During an intermediate probe on 6-pair MQAR with `lr = 6e-3` and `8e-3`, `MLA-32` converged cleanly to `93.8%` (`lr=6e-3`) and `100.0%` (`lr=8e-3`), whereas `MHA`, `GQA-2`, and `MQA` all plateaued at `39.6%` (`Loss = 1.43`). Lowering learning rate to `lr = 2e-3` or `3e-3` brought `MHA` straight to `100.00%` (`Loss = 0.001`).
- **Root Cause**: Following DeepSeek-V2 Sec. 2.1.2, `MultiHeadLatentAttention` places `RMSNorm` inside its compressed query and KV bottlenecks (`q_norm`, `kv_norm`), bounding projection norms and acting as an implicit QK-Norm stabilizer at higher learning rates. Standard `GroupedQueryAttention` without QK-Norm overshoots attention logit scales when `lr >= 6e-3`.
- **Resolution**: Standardized `Exp B` at `lr = 3e-3` where both `MHA` and `MLA` sit comfortably inside their stable optimization basins, ensuring fair architectural comparison.

---

## 3. Non-Vectorized `torch.randperm` Loop Created a 5x CPU Bottleneck (`Exp B`)

- **Observed Behavior**: The initial `make_mqar_batch` used a Python `for b in range(batch_size)` loop calling `torch.randperm` twice per sample, causing `Exp B` to exceed 3 minutes on single-threaded CPU.
- **Resolution**: Replaced the loop with fully vectorized `torch.rand(B, key_pool).argsort(dim=-1)[:, :n_pairs]` and `torch.gather`, reducing total 6-model training + uptraining runtime to ~70 seconds on 1 CPU thread.

---

## 4. Short-Context vs Long-Context Crossover in Absorbed MLA Latency (`Exp C`)

- **Observed Behavior**: At short context length `L = 64` (`B = 16`), `MLA Absorbed` (`0.55 ms`) was slightly *slower* than `MHA` (`0.51 ms`), despite having `9.14x` smaller KV cache. Only at `L >= 256` did `MLA Absorbed` overtake `MHA`, reaching `7.70x` speedup at `L = 2048` (`2.21 ms` vs `17.02 ms`).
- **Root Cause**: Matrix absorption trades memory bandwidth for larger per-head dot-product width (`d_kv_lora = 24` vs `d_head = 16`) plus the absorbed query/output projections (`W_Q_abs`, `W_UVO`). At very short contexts, everything fits inside L1/L2 cache so compute dominates; at long contexts (`L >= 1024`), `MHA`'s `16–32 MB` KV cache spills past L3 into DRAM while `MLA Absorbed`'s `1.8–3.6 MB` latent cache stays resident in L3.

---

## Scope Limitations

1. **CPU L3 Wall vs GPU HBM Wall**: `Exp C` profiles single-threaded CPU execution using eager PyTorch `einsum`. On GPUs (H100/B200) with fused kernels (FlashMLA / FlashAttention-3), absolute latencies are 2–3 orders of magnitude lower, though the identical Roofline transition from compute-bound short-context/prefill to KV-bandwidth-bound long-context decode governs both platforms.
2. **Micro-Scale Synthetic MQAR**: `Exp B` isolates associative retrieval capacity on 2-layer models (`~50K` params). Real-world multi-billion-parameter language modeling also exhibits MLP/attention interactions and training-horizon scaling beyond this unit's scope.
