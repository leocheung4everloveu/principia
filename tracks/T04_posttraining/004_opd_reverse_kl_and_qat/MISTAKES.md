# Empirical Discrepancy & Debugging Log (`T04/004`)

This log records genuine implementation defects and experimental confounds encountered while building and verifying Unit `T04/004`.

---

## 1. Odd RoPE Head Dimension in Compact Student (`Exp A`, Run 1)

- **Observed failure**: Initial Tier 2 execution raised `ValueError: RoPE requires even d_head, got 9.` when constructing the compact 1-layer student with `d_model = 36, n_heads = 4`.
- **Root cause**: Rotary Position Embeddings pair dimensions into 2D complex rotation planes, requiring an even `d_head`.
- **Fix**: Set `d_model = 32, n_heads = 4` (`d_head = 8`), yielding `97.5%` post-slip recovery under On-Policy Reverse-KL OPD vs `11.8%` under both Offline SFT and Offline Forward-KL KD.

---

## 2. Un-Quantized `embed` / `lm_head` Masking Dead `round()` Gradients (`Exp C`, Run 1)

- **Observed failure**: In Run 1 of `exp_c_int4_ptq_vs_ste_qat_and_kd`, `No-STE QAT (use_ste=False)` logged exact **`quant_grad_norm = 0.00e+00`** on every `QuantLinear` layer, **yet its validation PPL dropped from `3.37 -> 3.07` (lower than the `3.13` FP32 baseline!)**.
- **Root cause**:
  1. The FP32 base model had only trained for `180` un-decayed steps and was slightly under-converged on the un-quantized `embed`, `RMSNorm`, and `lm_head` layers.
  2. Allowing those un-quantized FP32 layers to keep training during the `90` QAT steps improved PPL even though every single quantized Transformer block weight was 100% frozen!
- **Fix**: Converged `fp32_model` cleanly over `240` cosine-annealed steps (`PPL = 2.08`), and froze non-`QuantLinear` parameters (`embed`, `norm`, `lm_head`) during QAT so **only** the quantized block weights update. Under this clean causal isolation, `No-STE QAT` stayed bit-for-bit frozen at PTQ collapse (`2.70`, `4.96`, `2.84`) with `quant_grad_norm = 0.00e+00`, while `STE QAT + Teacher RKL` recovered all the way to `2.06`, `2.08`, and `2.05`.

---

## 3. Attribute-Name Mismatch Skipping Function-Preserving Outlier Scaling (`Exp C`, Run 2)

- **Observed failure**: In Run 2, our SmoothQuant-style diagonal rescaling checked `hasattr(blk, "mlp")`, silently skipping `MicroPretrainBlock` (whose SwiGLU projections live directly at `blk.w_up` and `blk.w_down`). Consequently, `INT4-PerTensor` PTQ stayed flat at `2.08` because the tiny micro-LM lacked realistic LLM heavy-tailed outlier channels.
- **Fix & Verification**: Applied exact function-preserving rescaling directly to `blk.w_up.weight[:2, :] *= 10.0` and `blk.w_down.weight[:, :2] /= 10.0`, verifying bit-exact FP32 invariance (`fp32_outlier_scale_invariance_err = 0.00e+00`, `PPL = 2.0754` before and after). Immediately, `INT4-Group16` localized the outliers (`PTQ = 2.08`), `INT4-PerTensor` degraded to `2.70`, `INT3-PerTensor` collapsed to `4.96`, and `STE QAT + Reverse-KL KD` recovered all three back to `2.06`, `2.06`, and `2.08`.
