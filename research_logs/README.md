# Empirical Research Logs

Index of completed replication units, serialized quantitative summaries, and documented implementation discrepancies.

| Date | Unit | Key Empirical Findings & Recorded Discrepancies | Links |
| :--- | :--- | :--- | :--- |
| 2026-12-15 | `T00/001` | Three-phase toy superposition transition (`5 -> 10 -> 18/20`); 5-step BF16 Muon NS bounded spectral oscillation `[0.68, 1.20]`; MLP auto-orthogonalization under rank-1 ablation until `cos >= 0.85` | [README](../tracks/T00_primitives/001_high_dim_geometry_svd_ns/README.md) · [Discrepancies](../tracks/T00_primitives/001_high_dim_geometry_svd_ns/MISTAKES.md) |
| 2026-12-18 | `T00/002` | Direct `.backward()` gradient theorem (`k1` zero expected grad, `k2` reverse KL, `k3` forward KL); `k3` variance inversion at large drift; i.i.d. vs systematic FP bifurcation under rare `1%` base rate | [README](../tracks/T00_primitives/002_info_theory_kl_and_bayes/README.md) · [Discrepancies](../tracks/T00_primitives/002_info_theory_kl_and_bayes/MISTAKES.md) |
| 2026-12-18 | `T00/003` | `37,159x` AdamW degradation under orthogonal Hessian rotation vs rotation-invariant Muon; pure `bfloat16` weight-update swamping deadlock; `75.8%` greedy Top-1 loss near `ULP_BF16`; `26.9x` CPU Roofline batch amortization | [README](../tracks/T00_primitives/003_optimization_bf16_and_roofline/README.md) · [Discrepancies](../tracks/T00_primitives/003_optimization_bf16_and_roofline/MISTAKES.md) |
| 2026-12-21 | `T00/004` | Goodhart overoptimization (`r=0.795` collapsing from `+1.009` to `-2.160`); `78.0%` GRPO silent-group compute waste vs ZPD curriculum; `64.6%` Wald boundary coverage vs `92.2%` Wilson; paired McNemar power gain | [README](../tracks/T00_primitives/004_control_eval_and_pass_k/README.md) · [Discrepancies](../tracks/T00_primitives/004_control_eval_and_pass_k/MISTAKES.md) |

For new experiment write-ups, see [template_exp_report.md](./template_exp_report.md).
