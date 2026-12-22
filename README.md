# Principia

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](./pyproject.toml)
[![Zero-Dep Core](https://img.shields.io/badge/Core-Zero%20Dependencies-success.svg)](./src/principia)

English | [简体中文](./README.zh-CN.md)

**Principia** is an open-source numerical library and deterministic paper-replication suite for frontier language model fundamentals.

It provides two coupled layers:
1. **Installable Python Primitives (`src/principia/`)**: reusable, tested implementations of spectral orthogonalization (Muon), information-theoretic KL estimators (Schulman `k1`/`k2`/`k3`), bit-exact `bfloat16` rounding and Roofline calculators, zero-dependency data-engine primitives (Byte-Level BPE, MinHash LSH, BM25, RRF), and statistical evaluation tools (Wilson score intervals, Cohen's $\kappa$, unbiased `pass@k`, paired McNemar tests).
2. **Modular Paper Replications (`tracks/`)**: self-contained research units anchored to primary literature across optimization geometry, information theory, hardware numerics, transformer circuits, post-training RLVR, mechanistic interpretability, serving systems, and adversarial security. Every unit pairs standard-library derivations with from-scratch PyTorch replications, negative-control failure experiments, serialized artifacts, and empirical discrepancy logs.

---

## Installation & Quickstart

The core library and Tier 1 numerical verification scripts require only the Python standard library (`>= 3.8`). PyTorch and Matplotlib are optional extras for Tier 2 replications and plotting.

```bash
# Core library + CLI (zero external dependencies)
pip install -e .

# Full environment for PyTorch replications, plots, and tests
pip install -e ".[all]"
```

### CLI Usage

```bash
# List available replication units
principia list

# Run a single unit (Tier 1 stdlib only, Tier 2 PyTorch only, or both)
principia run T00/001 --tier 1
principia run T00/002 --tier all

# Run the automated verification suite (core library + all tracks)
principia verify
```

### Core Library API

```python
import principia as pr

# Statistical evaluation primitives
lo, hi = pr.wilson_ci(k=20, n=20)                        # Robust binomial CI at boundary
pass5 = pr.unbiased_pass_at_k(n=10, c=2, k=5)            # Chen et al. (2021) unbiased estimator
mc = pr.mcnemar_z_test(n_a_only=10, n_b_only=30)         # Paired benchmark significance test

# Information theory & verifier bounds
fp_cap = pr.max_eps_fp_for_purity(base_rate=0.01, target_tau=0.95, eps_fn=0.05)

# IEEE-754 BF16 rounding & Roofline modeling
ulp = pr.bf16_ulp(12.0)                                  # 0.0625
h100_decode = pr.roofline_linear_layer(
    batch_size=1, d_model=8192, bytes_per_param=1.0,
    peak_tflops=1979.0, bandwidth_tbs=3.35,
)
```

---

## Completed Replications

Progress across all eight open-ended research tracks (`T00`–`T07`) is maintained in [ROADMAP.md](./ROADMAP.md).

| Unit | Topic | Primary References | Code | Discrepancy Log |
| :--- | :--- | :--- | :--- | :--- |
| [`T00/001`](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/README.md) | High-dimensional measure concentration, toy superposition, Newton-Schulz orthogonalization, rank-1 ablation | Vershynin (2018); Elhage et al. (2022); Jordan (2024); Arditi et al. (2024) | [Tier 1](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/pure_python_labs.py) · [Tier 2](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/MISTAKES.md) |
| [`T00/002`](./tracks/T00_primitives/002_info_theory_kl_and_bayes/README.md) | Forward vs reverse KL, Schulman `k1`/`k2`/`k3` value vs autograd gradient theorem, rare-base-rate verifier poisoning | Shannon (1948); Cover & Thomas (2006); Schulman (2020); Gu et al. (2024); Shao et al. (2024) | [Tier 1](./tracks/T00_primitives/002_info_theory_kl_and_bayes/pure_python_labs.py) · [Tier 2](./tracks/T00_primitives/002_info_theory_kl_and_bayes/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/002_info_theory_kl_and_bayes/MISTAKES.md) |
| [`T00/003`](./tracks/T00_primitives/003_optimization_bf16_and_roofline/README.md) | Optimizer rotation geometry (AdamW vs Muon), IEEE-754 `bfloat16` swamping & Top-1 instability, empirical Roofline benchmark | Boyd & Vandenberghe (2004); Loshchilov & Hutter (2019); Jordan (2024); Goldberg (1991); Williams et al. (2009) | [Tier 1](./tracks/T00_primitives/003_optimization_bf16_and_roofline/pure_python_labs.py) · [Tier 2](./tracks/T00_primitives/003_optimization_bf16_and_roofline/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/003_optimization_bf16_and_roofline/MISTAKES.md) |
| [`T00/004`](./tracks/T00_primitives/004_control_eval_and_pass_k/README.md) | Closed-loop control damping, Goodhart overoptimization, GRPO silent-group zero gradients, Wilson CI, McNemar power | Gao et al. (2023); Shao et al. (2024); Liu et al. (2025); Chen et al. (2021); Yao et al. (2024) | [Tier 1](./tracks/T00_primitives/004_control_eval_and_pass_k/pure_python_labs.py) · [Tier 2](./tracks/T00_primitives/004_control_eval_and_pass_k/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/004_control_eval_and_pass_k/MISTAKES.md) |
| [`T01/001`](./tracks/T01_circuits/001_attention_scaling_and_qk_ov/README.md) | Attention $1/\sqrt{d_k}$ scaling saturation, 1-layer residual-stream path expansion, weight-only OV copying circuits | Vaswani et al. (2017); Elhage et al. (2021) | [Tier 1](./tracks/T01_circuits/001_attention_scaling_and_qk_ov/pure_python_labs.py) · [Tier 2](./tracks/T01_circuits/001_attention_scaling_and_qk_ov/pytorch_replication.py) | [MISTAKES.md](./tracks/T01_circuits/001_attention_scaling_and_qk_ov/MISTAKES.md) |
| [`T01/002`](./tracks/T01_circuits/002_induction_heads_phase_transition/README.md) | Two-layer induction head phase transition, K-composition causal chain, backup heads, and absolute-position OOD limits | Olsson et al. (2022); Elhage et al. (2021) | [Tier 1](./tracks/T01_circuits/002_induction_heads_phase_transition/pure_python_labs.py) · [Tier 2](./tracks/T01_circuits/002_induction_heads_phase_transition/pytorch_replication.py) | [MISTAKES.md](./tracks/T01_circuits/002_induction_heads_phase_transition/MISTAKES.md) |
| [`T01/003`](./tracks/T01_circuits/003_rope_and_long_context_extrapolation/README.md) | Rotary position embeddings (RoPE), L0 Fourier harmonic ghost aliasing, and 4x context extension (PI / NTK / YaRN) | Su et al. (2021); Chen et al. (2023); Peng et al. (2024); Barbero et al. (2024) | [Tier 1](./tracks/T01_circuits/003_rope_and_long_context_extrapolation/pure_python_labs.py) · [Tier 2](./tracks/T01_circuits/003_rope_and_long_context_extrapolation/pytorch_replication.py) | [MISTAKES.md](./tracks/T01_circuits/003_rope_and_long_context_extrapolation/MISTAKES.md) |
| [`T02/001`](./tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/README.md) | MHA, GQA/MQA, and DeepSeek-V2 MLA with decoupled RoPE, inference-time matrix absorption, and KV Pareto profiling | Vaswani et al. (2017); Shazeer (2019); Ainslie et al. (2023); DeepSeek-AI (2024) | [Tier 1](./tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/pure_python_labs.py) · [Tier 2](./tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/pytorch_replication.py) | [MISTAKES.md](./tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/MISTAKES.md) |
| [`T02/002`](./tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/README.md) | Sparse MoE routing collapse, Switch aux-loss gradient interference vs DeepSeek-V3 aux-free dynamic bias, and ST-MoE router Z-Loss | Shazeer et al. (2017); Fedus et al. (2022); Zoph et al. (2022); DeepSeek-AI (2024) | [Tier 1](./tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/pure_python_labs.py) · [Tier 2](./tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/pytorch_replication.py) | [MISTAKES.md](./tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/MISTAKES.md) |
| [`T02/003`](./tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/README.md) | Gated DeltaNet chunkwise WY parallelization, dynamic key overwrite, fixed-state capacity wall, and 3:1 hybrid attention | Katharopoulos et al. (2020); Schlag et al. (2021); Yang et al. (2024, 2025); Jelassi et al. (2024) | [Tier 1](./tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/pure_python_labs.py) · [Tier 2](./tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/pytorch_replication.py) | [MISTAKES.md](./tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/MISTAKES.md) |
| [`T03/001`](./tracks/T03_optimization/001_chinchilla_isoflop_and_mup/README.md) | Chinchilla IsoFLOP compute-optimal scaling laws and $\mu$P coordinate check / zero-shot hyperparameter transfer | Kaplan et al. (2020); Hoffmann et al. (2022); Besiroglu et al. (2024); Yang et al. (2022) | [Tier 1](./tracks/T03_optimization/001_chinchilla_isoflop_and_mup/pure_python_labs.py) · [Tier 2](./tracks/T03_optimization/001_chinchilla_isoflop_and_mup/pytorch_replication.py) | [MISTAKES.md](./tracks/T03_optimization/001_chinchilla_isoflop_and_mup/MISTAKES.md) |
| [`T03/002`](./tracks/T03_optimization/002_muon_pretraining_micro_lm/README.md) | Hybrid Muon + AdamW pretraining with Moonlight RMS matching, per-head QK-Norm stability, and WSD scheduling | Jordan et al. (2024); Liu et al. (2025); Dehghani et al. (2023); Hu et al. (2024) | [Tier 1](./tracks/T03_optimization/002_muon_pretraining_micro_lm/pure_python_labs.py) · [Tier 2](./tracks/T03_optimization/002_muon_pretraining_micro_lm/pytorch_replication.py) | [MISTAKES.md](./tracks/T03_optimization/002_muon_pretraining_micro_lm/MISTAKES.md) |
| [`T04/001`](./tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/README.md) | Byte-level BPE fertility & pre-tokenization boundaries, MinHash LSH deduplication on micro-LMs, and BM25 + contrastive dense RRF | Sennrich et al. (2016); Radford et al. (2019); Broder (1997); Lee et al. (2022); Robertson & Zaragoza (2009); Cormack et al. (2009) | [Tier 1](./tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/pure_python_labs.py) · [Tier 2](./tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/pytorch_replication.py) | [MISTAKES.md](./tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/MISTAKES.md) |
| [`T04/002`](./tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/README.md) | Bradley-Terry Fisher information decay under label noise, DPO likelihood displacement vs DPOP, and cDPO Reward-KL frontier | Bradley & Terry (1952); Rafailov et al. (2023); Mitchell (2023); Chowdhury et al. (2024); Pal et al. (2024) | [Tier 1](./tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/pure_python_labs.py) · [Tier 2](./tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/pytorch_replication.py) | [MISTAKES.md](./tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/MISTAKES.md) |
| [`T04/003`](./tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/README.md) | GRPO vs Dr.GRPO length/difficulty bias, DAPO Clip-Higher rare-path exploration, and reward hacking + inoculation prompting | Shao et al. (2024); Liu et al. (2025); Yu et al. (2025); Skalse et al. (2022); Anthropic (2025) | [Tier 1](./tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/pure_python_labs.py) · [Tier 2](./tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/pytorch_replication.py) | [MISTAKES.md](./tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/MISTAKES.md) |
| [`T04/004`](./tracks/T04_posttraining/004_opd_reverse_kl_and_qat/README.md) | Offline SFT exposure bias vs on-policy reverse-KL distillation (OPD/GKD), mode-seeking vs mode-covering KL, and 4-bit/2-bit STE QAT | Ross et al. (2011); Agarwal et al. (2024); Gu et al. (2024); Bengio et al. (2013); Jacob et al. (2018); Xiao et al. (2023) | [Tier 1](./tracks/T04_posttraining/004_opd_reverse_kl_and_qat/pure_python_labs.py) · [Tier 2](./tracks/T04_posttraining/004_opd_reverse_kl_and_qat/pytorch_replication.py) | [MISTAKES.md](./tracks/T04_posttraining/004_opd_reverse_kl_and_qat/MISTAKES.md) |
| [`T05/001`](./tracks/T05_mech_interp/001_toy_superposition_polytopes/README.md) | Toy Models of Superposition: exact 2-in-1 phase diagram, 2D/3D polytope crystallization, dimensionality staircase, and correlation geometry | Elhage et al. (Anthropic, 2022) | [Tier 1](./tracks/T05_mech_interp/001_toy_superposition_polytopes/pure_python_labs.py) · [Tier 2](./tracks/T05_mech_interp/001_toy_superposition_polytopes/pytorch_replication.py) | [MISTAKES.md](./tracks/T05_mech_interp/001_toy_superposition_polytopes/MISTAKES.md) |

---

## Repository Structure

```text
principia/
├── .github/                  # CI workflows, issue templates, PR checklist
├── src/principia/            # Installable package (geometry, info_theory, numerics, evals, cli)
├── tests/                    # Core library unit tests
├── tracks/                   # Open-ended replication tracks (T00–T07)
│   └── T00_primitives/
│       └── 001_high_dim_geometry_svd_ns/
│           ├── README.md              # Derivations, citations, quantitative results
│           ├── pure_python_labs.py    # Tier 1: zero-dependency checks & failure controls
│           ├── pytorch_replication.py # Tier 2: from-scratch PyTorch replication + plots
│           ├── MISTAKES.md            # Implementation defects, surprises, scope limits
│           ├── test_unit_001.py       # Deterministic regression tests
│           └── artifacts/             # Serialized JSON metrics and PNG figures
├── research_logs/            # Cross-unit empirical index and experiment report template
├── CONTRIBUTING.md           # Six-gate verification protocol and PR guidelines
├── CHANGELOG.md              # Release history
├── ROADMAP.md                # Research track roadmap
└── SECURITY.md               # Vulnerability reporting policy
```

---

## Verification Standard

All merged replication units follow the six-gate verification protocol defined in [CONTRIBUTING.md](./CONTRIBUTING.md):

1. **Primary literature anchoring** (exact equations/sections; strict separation of published facts vs local measurements).
2. **Complete derivations** (explicit dimensions, units, and boundary assumptions).
3. **Dual-layer implementation** (stdlib Tier 1 + from-scratch PyTorch Tier 2).
4. **Assumption-violation negative controls** (reproducing failure modes when assumptions break).
5. **Deterministic serialized artifacts** (`artifacts/*.json`, `artifacts/*.png`, and `pytest` regression coverage).
6. **Empirical discrepancy logging** (`MISTAKES.md` documenting bugs, counterintuitive findings, and micro-scale limits).

---

## Governance & License

- **Contributing**: See [CONTRIBUTING.md](./CONTRIBUTING.md).
- **Security**: See [SECURITY.md](./SECURITY.md).
- **Changelog**: See [CHANGELOG.md](./CHANGELOG.md).
- **License**: Released under the [MIT License](./LICENSE).
