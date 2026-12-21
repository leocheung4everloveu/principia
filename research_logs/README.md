# Empirical Research Logs

Index of completed replication units, serialized quantitative summaries, and documented implementation discrepancies.

| Date | Unit | Key Empirical Findings & Recorded Discrepancies | Links |
| :--- | :--- | :--- | :--- |
| 2026-12-15 | `T00/001` | Three-phase toy superposition transition (`5 -> 10 -> 18/20`); 5-step BF16 Muon NS bounded spectral oscillation `[0.68, 1.20]`; MLP auto-orthogonalization under rank-1 ablation until `cos >= 0.85` | [README](../tracks/T00_primitives/001_high_dim_geometry_svd_ns/README.md) · [Discrepancies](../tracks/T00_primitives/001_high_dim_geometry_svd_ns/MISTAKES.md) |
| 2026-12-18 | `T00/002` | Direct `.backward()` gradient theorem (`k1` zero expected grad, `k2` reverse KL, `k3` forward KL); `k3` variance inversion at large drift; i.i.d. vs systematic FP bifurcation under rare `1%` base rate | [README](../tracks/T00_primitives/002_info_theory_kl_and_bayes/README.md) · [Discrepancies](../tracks/T00_primitives/002_info_theory_kl_and_bayes/MISTAKES.md) |
| 2026-12-18 | `T00/003` | `37,159x` AdamW degradation under orthogonal Hessian rotation vs rotation-invariant Muon; pure `bfloat16` weight-update swamping deadlock; `75.8%` greedy Top-1 loss near `ULP_BF16`; `26.9x` CPU Roofline batch amortization | [README](../tracks/T00_primitives/003_optimization_bf16_and_roofline/README.md) · [Discrepancies](../tracks/T00_primitives/003_optimization_bf16_and_roofline/MISTAKES.md) |
| 2026-12-21 | `T00/004` | Goodhart overoptimization (`r=0.795` collapsing from `+1.009` to `-2.160`); `78.0%` GRPO silent-group compute waste vs ZPD curriculum; `64.6%` Wald boundary coverage vs `92.2%` Wilson; paired McNemar power gain | [README](../tracks/T00_primitives/004_control_eval_and_pass_k/README.md) · [Discrepancies](../tracks/T00_primitives/004_control_eval_and_pass_k/MISTAKES.md) |
| 2026-12-21 | `T01/001` | Exact 1-layer path expansion (`max_err=1.53e-5`); `W_E W_U` `100%` bigram & summed `W_E W_OV W_U` `100%` copy diagonal (`eig=+0.997`) via rank-16 multi-head collaboration; `7x` Adam slowdown without `1/sqrt(d_k)` | [README](../tracks/T01_circuits/001_attention_scaling_and_qk_ov/README.md) · [Discrepancies](../tracks/T01_circuits/001_attention_scaling_and_qk_ov/MISTAKES.md) |
| 2026-12-21 | `T01/002` | 2-layer induction phase transition (`91.5%` vs 1-layer `34.8%`); `L0H0 -> L1H1` K-composition (`0.226`) & `100%` OV copying (`eig=+0.999`); causal ablation (`-69.3 pp` on `L0H0`, `-87.0 pp` on all L1); parity shortcut & abs-pos extrapolation decay | [README](../tracks/T01_circuits/002_induction_heads_phase_transition/README.md) · [Discrepancies](../tracks/T01_circuits/002_induction_heads_phase_transition/MISTAKES.md) |

For new experiment write-ups, see [template_exp_report.md](./template_exp_report.md).
