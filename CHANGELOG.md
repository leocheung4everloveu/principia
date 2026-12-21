# Changelog

All notable changes to `principia` are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `principia.circuits` module (`src/principia/circuits.py`) providing from-scratch `MultiHeadCausalAttention`, `AttentionOnlyTransformer`, exact 1-layer residual-stream path expansion, `ov_copying_score`, `composition_scores` (Q/K/V), `previous_token_attention_score`, `induction_attention_score`, and RoPE primitives (`build_rope_frequencies`, `build_rope_cos_sin`, `apply_rope`, hot-swap `update_rope_scaling` for Naive/Linear PI/NTK/YaRN).
- `T01/001` (`tracks/T01_circuits/001_attention_scaling_and_qk_ov/`): attention $1/\sqrt{d_k}$ Softmax Jacobian saturation, exact QK/OV path decomposition, causal head ablation, and weight-only OV copying circuit readout.
- `T01/002` (`tracks/T01_circuits/002_induction_heads_phase_transition/`): constructive 2-layer induction machine, Olsson et al. (2022) induction phase transition vs 1-layer control, Q/K/V composition matrices, causal zero-ablation, and OOD offset interpolation/extrapolation analysis.
- `T01/003` (`tracks/T01_circuits/003_rope_and_long_context_extrapolation/`): RoPE relative-displacement invariance, L0 `Delta=26` Fourier harmonic ghost aliasing vs `W_pos` shift collapse, Linear PI `1,740x` `Delta=4` high-frequency blur leak, and 4x YaRN band-split + temperature scaling recovery (completes `T01_circuits`).
- `principia.attention` module (`src/principia/attention.py`) and `kv_cache_bytes_per_token` (`src/principia/numerics.py`) providing from-scratch `RMSNorm`, unified `GroupedQueryAttention` (MHA/GQA/MQA with `from_mha_mean_pool`), and `MultiHeadLatentAttention` (DeepSeek-V2 prefill, decompressed decode, and exact matrix-absorbed decode).
- `T02/001` (`tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/`): frontier KV-cache concurrency audit (`56.89x` MLA reduction), RoPE × `W_UK` non-commutativity proof, 3-way bit-exact MLA absorption (`7.75e-07` error vs `3.33` coupled-RoPE failure), 8-pair MQAR Pareto frontier (`MLA-32 100%` vs `MQA 23.3%` at matched `32` KV scalars), Ainslie et al. GQA uptraining, and `7.70x` long-context CPU decode speedup.

## [0.1.0] - 2026-12-21

### Added
- Installable `principia` Python package (`src/principia/`) exporting verified primitives across four modules:
  - `principia.geometry`: `effective_rank`, `muon_orthogonalize_bf16`, `orthogonalize_weights_rank1`.
  - `principia.info_theory`: `entropy_nats`, `cross_entropy_nats`, `kl_nats`, `mutual_info_nats`, `schulman_kl_estimators`, `posterior_purity`, `max_eps_fp_for_purity`.
  - `principia.numerics`: `fp32_to_bf16_rne`, `bf16_ulp`, `roofline_linear_layer`.
  - `principia.evals`: `wald_ci`, `wilson_ci`, `cohen_kappa_2x2`, `unbiased_pass_at_k`, `mcnemar_z_test`.
- Unified CLI (`principia list`, `principia run <unit> [--tier 1|2|all]`, `principia verify [unit]`).
- Completed `T00_primitives` track (4 paper-level replication units with deterministic metrics, plots, and discrepancy logs):
  - `T00/001`: High-dimensional measure concentration, Toy Models of Superposition, Newton-Schulz orthogonalization, and rank-1 ablation.
  - `T00/002`: Forward vs reverse KL dynamics, Schulman `k1/k2/k3` value vs autograd gradient theorem, and rare-base-rate verifier poisoning.
  - `T00/003`: Optimizer rotation geometry (AdamW vs Muon), IEEE-754 `bfloat16` swamping/Top-1 instability, and empirical CPU Roofline benchmark.
  - `T00/004`: Closed-loop control damping, Goodhart reward overoptimization, GRPO silent-group zero gradients, Wilson CI, and paired McNemar power.
- GitHub Actions CI workflow (pure-Python stdlib verification matrix + CPU PyTorch regression suite) and standard repository governance (`LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`, issue/PR templates).
