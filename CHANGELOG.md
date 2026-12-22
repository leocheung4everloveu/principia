# Changelog

All notable changes to `principia` are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `principia.interp` (zero-dep stdlib, re-exported at top level) and `principia.superposition` (PyTorch) modules providing `tms_2in1_critical_sparsity`, `tms_2in1_critical_importance`, `tms_2in1_exact_losses`, `feature_dimensionalities`, `polytope_regularity_metrics`, `BatchedToySuperposition`, `sample_sparse_features`, `compute_superposition_metrics_torch`, and `train_batched_tms`.
- `T05/001` (`tracks/T05_mech_interp/001_toy_superposition_polytopes/`): Exact 2-in-1 TMS phase diagram (`99/225` ReLU superposed vs `0/225` Linear Break-It; `98.7%` above-boundary recall vs $S^*(I)=(2+I)/(2+5I)$), 2D/3D polytope crystallization (Square `0.33°`, Pentagon `0.47°`, 3D Octahedron `D=0.494`, `n=20,m=5` staircase `1.002 -> 0.203`), and correlation geometry (`Anti-Corr -1.000` / `MSE=5.35e-16` vs `Indep +0.000` vs `Corr +1.000`).

## [0.3.0] - 2026-12-22

### Added
- `principia.data_engine` zero-dependency module (`src/principia/data_engine.py`, re-exported at top level) providing `ByteLevelBPE`, `pretokenize_gpt2_like`, `bpe_compression_stats`, `extract_shingles`, `jaccard_similarity`, `make_minhash_permutations`, `minhash_signature`, `minhash_jaccard_estimate`, `lsh_collision_prob`, `lsh_threshold`, `MinHashLSH`, `deduplicate_corpus_minhash`, `tokenize_bm25`, `BM25Index`, `reciprocal_rank_fusion`, `naive_raw_score_fusion`, and `retrieval_metrics`.
- `T04/001` (`tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/`): Byte-Level BPE boundary & cross-lingual fertility audit (`-33.8%` ZH token tax under balanced vocab; `0.0%` OOV vs `42.8%` word-level `<UNK>` collapse), MinHash $O(1/\sqrt{K})$ RMSE & LSH S-curves + Lee et al. (2022) Micro-LM deduplication (`948/948` near-duplicate canaries removed; val PPL `6.62 -> 5.28`, canary NLL `0.162 -> 5.110`), and contrastive Bi-Encoder + BM25 + Hybrid RRF (`0.852` overall MRR beating Dense `0.646`, Naive Raw Sum `0.600`, and BM25 `0.540`).
- `principia.preference` (zero-dep stdlib, re-exported at top level) and `principia.dpo` (PyTorch) modules providing `bt_prob`, `bt_fisher_info`, `bt_sample_multiplier`, `bt_naive_mle_shrinkage`, `dpo_scalar_loss`, `bradley_terry_rm_loss`, `sequence_logprobs`, and `dpo_batch_loss` (DPO / cDPO / DPOP).
- `T04/002` (`tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/`): Exact BT Fisher Information decay (`4.00x` at 25% noise, `11.11x` at 35% noise) & neural RM margin collapse (`0.172` naive vs `0.841` deconvolved MLE at 30% noise, `3.9x` lower RMSE), Micro-LM DPO likelihood displacement (`u_w=-24.93` nats & `0.0%` greedy EM despite `97.5%` pref acc) fixed by DPOP (`u_w=-0.08`, `52.5%` greedy EM, `11.3x` lower KL), and 30%-noise cDPO Reward-KL frontier (`-45%` to `-69%` KL drift across $\beta \in [0.05, 0.50]$).
- `principia.rlvr` (zero-dep stdlib, re-exported at top level) and `principia.grpo` (PyTorch) modules providing `grpo_group_advantages`, `drgrpo_group_advantages`, `binary_difficulty_amplification`, `grpo_vs_drgrpo_token_weights`, `clipped_surrogate_scalar`, `compute_group_advantages`, and `grpo_policy_loss`.
- `T04/003` (`tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/`): Exact Jensen length-bias proof (`4.00x` wrong short/long penalty distortion, `2.294x` `1/std(R)` difficulty distortion) & variable-length RLVR replication (`Vanilla GRPO` wrong-answer length inflating to `13.88/14` vs `Dr.GRPO` `8.63`), DAPO Clip-Higher (`76.4%` vs Sym `60.5%` vs Tight `12.8%` at step 25), and `MicroPretrainLM` loophole reward hacking (`89.1%` peak / `50.6%` final hack) mitigated `84x` by Inoculation Prompting (`0.6%` `[DEFAULT]` hack while trapping `97.0%` in `[INOC]`).
- `principia.distill_quant` (zero-dep stdlib, re-exported at top level) and `principia.quant` (PyTorch) modules providing `exposure_bias_bounds`, `bimodal_gaussian_kl_audit`, `symmetric_int_quantize_list`, `fake_quantize_symmetric_ste`, `QuantLinear`, `replace_linears_with_quant`, and `token_kl_distill_loss`.
- `T04/004` (`tracks/T04_posttraining/004_opd_reverse_kl_and_qat/`): Bimodal KL valley hallucination (`37.9%` Forward KL vs `0.66%` Reverse KL, `57.6x` lower), `MicroPretrainLM` exposure bias recovery (`On-Policy Reverse-KL OPD 97.5%` vs `Offline SFT 11.8%` & `Offline FKD 11.8%`), capacity-bottlenecked hallucination reduction (`19.5% -> 2.0%` at `d=2`), and 4-bit/3-bit/2-bit STE QAT + Teacher Reverse-KL distillation (`INT3-PT 4.96 -> 2.08`, `INT2-G16 2.84 -> 2.05` vs `No-STE` dead `0.00e+00` gradient; completes `T04_posttraining`).

## [0.2.0] - 2026-12-22

### Added
- `principia.circuits` module (`src/principia/circuits.py`) providing from-scratch `MultiHeadCausalAttention`, `AttentionOnlyTransformer`, exact 1-layer residual-stream path expansion, `ov_copying_score`, `composition_scores` (Q/K/V), `previous_token_attention_score`, `induction_attention_score`, and RoPE primitives (`build_rope_frequencies`, `build_rope_cos_sin`, `apply_rope`, hot-swap `update_rope_scaling` for Naive/Linear PI/NTK/YaRN).
- `T01/001` (`tracks/T01_circuits/001_attention_scaling_and_qk_ov/`): attention $1/\sqrt{d_k}$ Softmax Jacobian saturation, exact QK/OV path decomposition, causal head ablation, and weight-only OV copying circuit readout.
- `T01/002` (`tracks/T01_circuits/002_induction_heads_phase_transition/`): constructive 2-layer induction machine, Olsson et al. (2022) induction phase transition vs 1-layer control, Q/K/V composition matrices, causal zero-ablation, and OOD offset interpolation/extrapolation analysis.
- `T01/003` (`tracks/T01_circuits/003_rope_and_long_context_extrapolation/`): RoPE relative-displacement invariance, L0 `Delta=26` Fourier harmonic ghost aliasing vs `W_pos` shift collapse, Linear PI `1,740x` `Delta=4` high-frequency blur leak, and 4x YaRN band-split + temperature scaling recovery (completes `T01_circuits`).
- `principia.attention` module (`src/principia/attention.py`) and `kv_cache_bytes_per_token` (`src/principia/numerics.py`) providing from-scratch `RMSNorm`, unified `GroupedQueryAttention` (MHA/GQA/MQA with `from_mha_mean_pool`), and `MultiHeadLatentAttention` (DeepSeek-V2 prefill, decompressed decode, and exact matrix-absorbed decode).
- `T02/001` (`tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/`): frontier KV-cache concurrency audit (`56.89x` MLA reduction), RoPE × `W_UK` non-commutativity proof, 3-way bit-exact MLA absorption (`7.75e-07` error vs `3.33` coupled-RoPE failure), 8-pair MQAR Pareto frontier (`MLA-32 100%` vs `MQA 23.3%` at matched `32` KV scalars), Ainslie et al. GQA uptraining, and `7.70x` long-context CPU decode speedup.
- `principia.moe` module (`src/principia/moe.py`) providing from-scratch `SwiGLUExpert`, `SparseMoELayer` (shared experts, Switch aux-loss, ST-MoE router Z-Loss, DeepSeek-V3 auxiliary-loss-free dynamic bias updates), and `compute_capacity_drop_rate`.
- `T02/002` (`tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/`): positive-feedback routing collapse (`MaxVio=7.00x`), Switch vs task gradient conflict (`cos=-1.0000`), controlled Sigmoid Pareto sweep showing DeepSeek Aux-Free dominating Switch Aux-Loss at `0.00%` CF=1.25 drop, and ST-MoE Z-Loss clamping router logit drift (`16.15 -> 8.35`, `24.8x` LSE^2 reduction, `0.00%` FP16 overflow).
- `principia.linear_attn` module (`src/principia/linear_attn.py`) providing from-scratch `deltanet_recurrent_scan`, exact chunkwise parallel `deltanet_chunkwise_wy`, and `DeltaNetAttention` (Additive Linear, DeltaNet, Gated DeltaNet with optional causal `ShortConv1d`).
- `T02/003` (`tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/`): exact Rank-$d$ capacity wall & unnormalized key spectral explosion (`5.64e+09` vs `5.91`), `2.98e-07` chunkwise WY equivalence, 1-layer dynamic overwrite (`DeltaNet 100%` vs `Additive Linear 41.2%`), `3:1 Hybrid` breaking the capacity wall (`99.7%` vs `18.1%` Pure DeltaNet at `M=12`) with `74.9%` memory reduction and `3.86x` decode speedup at `L=8192` (completes `T02_efficiency`).
- `principia.scaling` (zero-dep stdlib, re-exported at top level) and `principia.mup` modules providing `chinchilla_loss`, `chinchilla_optimal_allocation`, `fit_isoflop_parabola`, `fit_power_law_log10`, `MuPMLP`, and `run_mup_coordinate_check`.
- `T03/001` (`tracks/T03_optimization/001_chinchilla_isoflop_and_mup/`): Chinchilla Lagrange allocation & `0.00%` IsoFLOP recovery, single-pass streaming empirical IsoFLOP frontier (`a=0.391, b=0.609`), 16x width Coordinate Check (`53.16x` SP logit explosion vs `1.05x` flat $\mu$P), and 16x width zero-shot LR transfer (`3`-octave SP drift vs aligned $\mu$P).
- `principia.optim` module (`src/principia/optim.py`) and `wsd_lr_multiplier` (`src/principia/scaling.py`) providing `HybridMuonAdamW` (Jordan 2024 + Moonlight rectangular RMS matching), `QKNormCausalAttention`, and `MicroPretrainLM`.
- `T03/002` (`tracks/T03_optimization/002_muon_pretraining_micro_lm/`): Moonlight `0.2*sqrt(max(A,B))` RMS matching & sparse-row polar inflation (`675.6x` NS-5), Micro-LM pretraining showing Hybrid Muon (`3.468`, eff-rank `63.0/64`) beating AdamW (`3.523`) and Unscaled Muon (`3.732`), QK-Norm clamping peak attention logits (`646.1 -> 16.3`, `-0.144 nats`), and WSD terminal cliff (`3.319` vs Cosine `3.444`) with mid-run horizon-free branching (completes `T03_optimization`).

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
