# `T00/004` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T00/004`.

---

## 1. Pearson Correlation Sign Flip Caused by Extreme Tail Outliers (`Exp A`)

- **Observed Behavior**: In the initial draft of `Exp A`, features were scaled by `1 / sqrt(64)` while 8 tail hack actions (`1.5%` of the 512-action space) were assigned `r_proxy = +1.7`, `r_gold = -1.8`. Despite a cosine alignment of `0.88` on the remaining 98.5% of actions, the global Pearson correlation dropped to `-0.571`.
- **Root Cause**: Scaling `phi` by `1 / sqrt(64)` with unit-norm `w_gold` shrank the bulk reward standard deviation to `0.125` (variance `0.0156`). The 8 injected tail points were therefore `~14 sigma` outliers whose squared cross-covariance (`-24.5`) overwhelmed the positive bulk covariance (`+6.9`).
- **Resolution & Takeaway**: Restoring unit-variance bulk rewards (`phi ~ N(0, I)`) with 4 tail exploits (`~+3.8 sigma / -2.2 sigma`) yielded a realistic initial Pearson correlation `r = +0.795` and a clean inverted-U trajectory (`0.0 -> +1.009 -> -2.160`). In practice, reward-model validation should never rely solely on Pearson `r`; rank correlations (Spearman) and top-quantile tail audits are required.

---

## 2. Left-Shifted Peak in Least-Squares Fit of Gao et al. Functional Form (`Exp A`)

- **Observed Behavior**: Although fitting `R_gold(d) = d * (alpha - beta * ln d)` achieved `R^2 = 0.923`, visual inspection of `fig1_goodhart_overoptimization.png` showed the fitted peak (`d ~ 0.55`) systematically left of the empirical peak (`d* = 1.15`), overpredicting reward on `d in (0, 0.5)`.
- **Root Cause**: Differentiating `f(d) = d(alpha - beta ln d)` gives `f'(d) = alpha - beta - beta ln d`, whose slope diverges to `+inf` as `d -> 0+`. By contrast, our discrete policy gradient starts with finite linear covariance slope near `pi_0` and drops steeply only once probability mass reaches the rare tail exploits.
- **Takeaway**: High aggregate `R^2` does not guarantee local mechanistic accuracy. Empirical scaling laws should always be inspected visually against residual plots rather than accepted on a single scalar goodness-of-fit metric.

---

## Scope Limitations

1. `Exp B` models independent single-step tasks to isolate silent-group zero-gradient waste and `1 / sigma_G` advantage scaling; multi-token sequence length bias (`1 / |o_i|`) in autoregressive trajectories is deferred to `T04_posttraining/003_grpo_drgrpo_and_reward_hacking`.
2. `Exp C` evaluates correlated binary outcomes at fixed `alpha = 0.05` without infrastructure execution noise; container-level variance modeling is deferred to `T06_serving_agent`.
