# Research Roadmap

Principia is organized into eight open-ended tracks (`T00`–`T07`). Units are added sequentially without a fixed upper cap; each unit is checked off only after passing all six gates in [CONTRIBUTING.md](./CONTRIBUTING.md).

---

## `T00_primitives` — Mathematical, Numerical & Statistical Foundations
- [x] `001_high_dim_geometry_svd_ns` — High-dimensional measure concentration, Toy Models of Superposition, Newton-Schulz orthogonalization, rank-1 ablation.
- [x] `002_info_theory_kl_and_bayes` — Forward vs reverse KL, Schulman `k1`/`k2`/`k3` value vs autograd gradient theorem, rare-base-rate verifier poisoning.
- [x] `003_optimization_bf16_and_roofline` — Optimizer rotation geometry (AdamW vs Muon), IEEE-754 `bfloat16` swamping & Top-1 flips, empirical CPU Roofline benchmark.
- [x] `004_control_eval_and_pass_k` — Closed-loop control damping, Goodhart overoptimization, GRPO silent-group zero gradients, Wilson CI, McNemar power, `pass@k` vs `pass^k`.

## `T01_circuits` — Transformer Mechanics & Residual Stream Circuits
- [x] `001_attention_scaling_and_qk_ov` — From-scratch causal Transformer, $1/\sqrt{d_k}$ gradient saturation control, residual-stream QK/OV circuit decomposition.
- [x] `002_induction_heads_phase_transition` — Replication of two-layer induction head formation and in-context learning phase transition (Olsson et al., 2022).
- [x] `003_rope_and_long_context_extrapolation` — Complex-plane rotation invariance, L0 Fourier harmonic aliasing (`Delta=26` ghost spike), and 4x PI/NTK/YaRN frequency scaling.

## `T02_efficiency` — KV Compression, Sparse MoE & Hybrid Attention
- [x] `001_mha_gqa_mla_matrix_absorption` — From-scratch MHA, GQA, and MLA with decoupled RoPE & inference-time matrix absorption; MQAR Pareto frontier and KV latency profiling.
- [x] `002_moe_aux_free_routing_and_zloss` — Expert routing collapse reproduction, auxiliary-loss-free dynamic bias balancing, and Z-Loss logit stabilization.
- [x] `003_deltanet_and_hybrid_capacity_wall` — Gated DeltaNet chunkwise WY parallelization, dynamic key overwrite, fixed-state capacity wall, and 3:1 hybrid attention.

## `T03_optimization` — Scaling Laws, $\mu$P & Pretraining Stability
- [x] `001_chinchilla_isoflop_and_mup` — IsoFLOP curve fitting, width-scaling instability, and $\mu$P hyperparameter transfer across widths.
- [x] `002_muon_pretraining_micro_lm` — Controlled AdamW vs Hybrid Muon (Moonlight RMS matching) comparison on a micro language model with QK-Norm and WSD scheduling.

## `T04_posttraining` — Data Engines, Preference Alignment & RLVR
- [x] `001_bpe_minhash_and_hybrid_rrf` — Byte-level BPE, MinHash LSH deduplication, and BM25 + dense Reciprocal Rank Fusion.
- [x] `002_bradley_terry_noise_and_dpo` — Fisher information decay under label noise in Bradley-Terry models and DPO implicit reward drift.
- [ ] `003_grpo_drgrpo_and_reward_hacking` — Verifiable micro-environment GRPO/Dr.GRPO, reward hacking reproduction, and inoculation mitigation.
- [ ] `004_opd_reverse_kl_and_qat` — Offline SFT exposure bias vs on-policy reverse-KL distillation and 4-bit STE quantization-aware training.

## `T05_mech_interp` — Mechanistic Interpretability
- [ ] `001_toy_superposition_polytopes` — Full phase diagram of feature geometry across sparsity and importance decay.
- [ ] `002_sae_l1_vs_jumprelu` — $L_1$ vs JumpReLU sparse autoencoders on micro-Transformer activations; shrinkage bias and monosemanticity metrics.
- [ ] `003_persona_vectors_and_steering` — Linear steering direction extraction, inference-time activation capping, and capability trade-off boundaries.

## `T06_serving_agent` — Decoding Control, Prefix Caching & Agent Dynamics
- [ ] `001_sampling_xgrammar_and_specdec` — Top-P vs Min-P sampling, bitmask grammar-constrained decoding, and lossless speculative decoding verification.
- [ ] `002_radix_prefix_cache_and_queueing` — RadixAttention prefix tree, cache invalidation faults, and M/M/1 queueing tail-latency divergence.
- [ ] `003_context_rot_and_agent_damping` — Attention dilution under long-context noise (REM transition) and multi-step verification checkpoints.

## `T07_security_formal` — Adversarial Robustness & Formal Verification
- [ ] `001_constant_sample_poisoning` — Low-sample trigger backdoor dynamics and orthogonal subspace persistence.
- [ ] `002_camel_taint_and_circuit_breakers` — Control/data-plane taint propagation engine and representation-level circuit breaker loss.
- [ ] `003_tiny_type_checker_and_sorry_dag` — Minimal Curry-Howard kernel verifier and modular `sorry`-DAG proof orchestration prototype.
