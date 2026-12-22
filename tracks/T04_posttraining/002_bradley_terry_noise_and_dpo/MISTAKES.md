# Empirical Discrepancy & Debugging Log (`T04/002`)

This log records genuine experimental surprises, confounds, and micro-scale limits encountered while building and verifying Unit `T04/002`.

---

## 1. Unlearned Modular-Addition Prefix Masked Greedy Generation Collapse (`Exp B`, Run 1)

- **Observed failure**: On the first run of `exp_b_dpo_likelihood_displacement_micro_lm`, Standard DPO immediately reproduced severe chosen-likelihood displacement (`u_w = -30.155 nats` vs DPOP `+1.350 nats`), **but `val_greedy_em` remained flat at `0.0%` for both Standard DPO and DPOP**.
- **Root cause**: The first synthetic reasoning prefix computed chained modular additions (`(a + b - 8) % 16`, `(p0 + p1 - 8 + topic) % 16`), which a 2-layer `d=64` Transformer trained for only `120` SFT steps could not generalize to unseen `(topic, a, b)` validation tuples with 100% token exactness.
- **Fix**: Replaced the shared 5-token reasoning preamble with a clean copy-and-repeat pattern (`[a, b, topic, a, b]`) and a learnable 3-token answer suffix so the base SFT model starts at `30.0%` held-out greedy exact match (splitting probability across chosen and rejected suffixes).
- **Result**: Standard DPO drove `val_acc` up to `97.5%` while plunging `u_w` to `-24.926 nats` and **crashing greedy exact match from `30.0% -> 0.0%`**, whereas DPOP (`lambda = 3.0`) pinned `u_w = -0.079 nats`, cut KL by `11.3x` (`0.39` vs `4.40`), and **lifted greedy exact match from `30.0% -> 52.5%`**.

---

## 2. Interaction Confound Between `dpop_lambda > 0` and cDPO Label Smoothing (`Exp C`, Run 1)

- **Observed failure**: In Run 1 of `exp_c_noisy_dpo_vs_cdpo_and_beta_sweep`, we set `dpop_lambda = 1.0` inside `train_noisy_policy` intending to "isolate noise robustness from displacement." Instead, increasing $\beta$ from `0.02 -> 1.0` caused Standard DPO KL to *increase* (`0.89 -> 1.19`) rather than decrease, and caused cDPO at `beta = 1.0` to drop to `63.7%` vs Standard DPO `80.0%`.
- **Root cause**:
  1. Putting a fixed `dpop_lambda = 1.0` hinge inside `eff_margin = beta*(u_w - u_l) - dpop_lambda*relu(-u_w)` drowned out the preference gradient when $\beta = 0.02$ (`50x` smaller than `dpop_lambda`), reversing the effective step size across $\beta$.
  2. Applying cDPO's `-eps * log_sigmoid(-eff_margin)` term on top of a margin containing `-dpop_lambda * relu(-u_w)` flipped the sign of the displacement hinge on the `eps` branch, creating an unintended gradient conflict!
- **Fix & Lesson**: Removed `dpop_lambda` (`dpop_lambda = 0.0`) from `Exp C` and tested pure Standard DPO vs pure cDPO over the realistic RLHF $\beta$ grid `{0.05, 0.10, 0.25, 0.50}` at `lr = 2e-3` under `30%` flip noise. KL immediately recovered clean monotonic ordering with $\beta$, and cDPO strictly cut KL drift by `45.0%–69.4%` at every $\beta$ (`5.92 -> 3.26` at `beta = 0.05`; `5.27 -> 1.61` at `beta = 0.10`).
- **Production takeaway**: If combining DPOP and cDPO in practice, add the DPOP hinge as an *external* regularizer `+ lam * relu(-u_w)` outside the smoothed binary cross-entropy rather than inside the logit passed to `-eps * log_sigmoid(-eff_margin)`.

---

## 3. Information-Theoretic Ceiling Under 30% Flip Noise (`Exp C` Micro-Scale Observation)

- **Observation**: Even with cDPO cleanly bounding KL drift (`-45%` to `-69%`) and dominating Standard DPO at matched KL (`65.0%` at `KL=1.61` vs `62.5%` at `KL=1.59`), raw clean validation accuracy on the 240-pair 30%-noisy micro-benchmark plateaued in `63%–68%` (compared to `97.5%` on clean pairs in `Exp B`).
- **Explanation**: This is **not** a bug — it is a direct consequence of Lab 1's Fisher Information theorem: at $\varepsilon = 0.30$, $(1 - 2\varepsilon)^2 = 0.16$, shrinking the effective clean sample size of `240` pairs down to `~38` effective pairs. cDPO prevents unbounded KL drift and shifts the Reward-KL Pareto frontier leftward, but no loss modification can bypass the Cramér–Rao sample-complexity floor imposed by noisy annotators.
