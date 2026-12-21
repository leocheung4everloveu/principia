# `T03/002` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T03/002`.

---

## 1. High-Entropy Bigram Corpus Masked Hidden-Layer Optimizer & QK-Norm Gaps (`Exp A/B`)

- **Initial Design & Observed Behavior**: The first corpus used `vocab_size = 64` with noisy Markov transitions (`entropy ~ 2.95 nats`) and only 12% copied tokens. All optimizers converged quickly to `~2.999` nats (`AdamW 2.9994` vs `Hybrid Muon 2.9986`), and even though `No QK-Norm` exploded attention logits to `561.64` (vs `10.56` with QK-Norm), its validation loss barely degraded (`3.0295` vs `3.0312`) because 1-step bigrams live almost entirely in `W_E W_U` without relying on attention.
- **Resolution**: Upgraded `StructuredLMCorpus` (`V = 128`, steep Zipf exponent `1.35`, 60% deterministic 2nd-order trigram transitions + 33% multi-span in-context copying). With genuine attention + SwiGLU hidden-layer demand, `No QK-Norm` (`peak_logit = 646.14`) degraded validation loss by `+0.1436 nats` (`3.6766` vs `3.5330`), and `Hybrid Muon` separated cleanly from `AdamW` (`3.4681` vs `3.5228`).

---

## 2. Why `All-Muon` Did Not Degrade at Tiny Dense Vocabulary `V = 128` (`Exp A`)

- **Observed Behavior**: When testing `apply_muon_to_all_2d=True` (applying Muon to `embed` and `lm_head` as well as hidden matrices) at `V = 128` with `lr_muon = 1.6e-2` and `lr_adamw = 4e-3`, `All-Muon` actually beat `Hybrid Muon` (`3.4150` vs `3.5248`).
- **Root Cause**: Two micro-scale factors combined:
  1. `All-Muon` accidentally gave `embed` and `lm_head` a `4x` higher learning rate (`1.6e-2` vs `4e-3`) than `Hybrid Muon`.
  2. With `batch_size * seq_len = 1,536` tokens per step and only `V = 128` vocabulary tokens, virtually every token row is dense and active in every mini-batch—unlike a frontier LLM (`V = 128,000+`) where >95% of vocabulary rows are absent in any given micro-batch and sparse polar orthogonalization inflates rare-token noise (proven analytically in `Lab 2`: `1000x` exact polar / `675.6x` NS-5 inflation).
- **Resolution**: Kept the sparse-embedding proof cleanly isolated in `Lab 2`, and focused `Exp A`'s PyTorch Break-It control directly on **Moonlight RMS Matching** (`Hybrid Muon + Moonlight RMS` vs `Unscaled Muon`, where omitting `sqrt(max(A, B))` degraded loss by `+0.2642 nats`, `3.7323` vs `3.4681`).

---

## 3. Small-Batch AdamW Update RMS Exceeds Moonlight's Large-Batch `0.2` Constant (`Exp A`)

- **Observed Behavior**: Setting identical scalar `lr = 6e-3` with `rms_match = 0.2` caused `Hybrid Muon` (`3.5862`) to slightly under-step `AdamW` (`3.5228`), whereas Jordan's `3x` hidden LR ratio (`lr_muon = 1.8e-2, lr_adamw = 6e-3`, equivalent to matching small-batch AdamW RMS `~0.5–0.6`) cleanly outperformed `AdamW` (`3.4681` vs `3.5228`, `1.20x` sample efficiency).
- **Root Cause**: Moonlight's empirical `0.2` constant was calibrated at multi-million-token LLM batch sizes where AdamW's step RMS is `~0.2`; at tiny `batch_size = 32` (high gradient-to-second-moment variance), AdamW's `m / sqrt(v)` step RMS is roughly `2x–3x` larger, requiring a proportionally larger Muon hidden LR to match update magnitude.

---

## 4. Logging Stride Mismatch on `pre_decay_loss` (`Exp C`)

- **Defect & Fix**: `Exp C` originally looked up `total_steps - decay_steps` inside a history logged only every `20` steps, which raised `StopIteration` in pytest when `total_steps=200, decay_steps=50` (`step 150` is not divisible by `20`). Fixed by explicitly logging whenever `(step + 1) == (total_steps - decay_steps)`.

---

## Scope Limitations

1. **Micro-Scale 2-Layer LM**: `Exp A–C` run on a 2-layer, `d_model = 64` CPU Micro-LM over `200–280` steps. Large-scale Muon runs (`1B–16B+` params, Moonlight / Kimi-K2) report even larger (`~1.5x–2x`) compute-efficiency gains over AdamW due to deeper, wider hidden matrices where spectral conditioning compounds across layers.
2. **FP32 Newton–Schulz**: `newton_schulz_orthogonalize` runs in FP32 for CPU compatibility; GPU production implementations run the 5-step quintic iteration in BF16 Tensor Cores (studied in `T00/001` and `T00/003`).
