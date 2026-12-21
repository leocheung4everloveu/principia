# `T00/002` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T00/002`.

---

## 1. Survival of i.i.d. Random False Positives vs Collapse Under Systematic Bias (`Exp C`)

- **Initial Hypothesis**: At base rate `p_0 = 1%` (`100` actions, `1` correct), setting verifier false-positive rate `eps_FP = 1%` or `5%` (round-0 posterior purity `~49%` and `~16%`) would prevent Rejection Sampling Fine-Tuning (RFT) from converging to the correct action.
- **Observed Behavior**: Under an i.i.d. uniform false-positive model across all 99 wrong actions, all four verifiers (`FP in {0%, 0.05%, 1%, 5%}`) converged to `97.0%–97.7%` true accuracy within 60 rounds.
- **Root Cause**: Per 1,000 rollouts at round 0, the single true action `a*` receives `1000 * 0.01 * 0.95 = 9.5` expected accepts. Even at `FP = 5%`, the `49.5` false positives are spread uniformly across 99 distinct wrong actions (`0.50` accepts per wrong action). Because the true signal accumulates coherently (`9.5`) while i.i.d. noise disperses incoherently (`0.5`), the per-action signal-to-noise ratio remains `19:1`.
- **Resolution**: Realistic probabilistic judges (e.g., LLM-as-a-Judge) fail systematically on exploitable patterns (verbosity, sycophancy, templated pseudo-proofs) rather than via uniform random coin flips. Concentrating the exact same global average `FP` budget onto exploitable wrong actions (Regime 2) produced the expected bifurcation:
  - At global `FP = 1.00%`, true accuracy collapsed to `0.42%` while `97.09%` of policy mass shifted to the exploit slot.
  - At the Bayesian cap `FP = 0.05%`, worst-case exploit acceptance is bounded by `99 * 0.05% = 4.95% << 95%`, preserving `97.64%` true accuracy.

---

## 2. Variance Inversion of Schulman `k3` Under Large Policy Drift (`Lab 2` & `Exp B`)

- **Common Simplification**: `k3 = (r - 1) - log(r)` is frequently summarized as universally lower-variance than `k1 = -log(r)`.
- **Observed Behavior**: While `k3` reduced standard deviation by `9x` at small drift (`true_KL = 0.017`: `0.02` vs `0.18`), at large drift (`true_KL = 0.981`), `k3` standard deviation rose to `2.42`, exceeding `k1` (`1.13`).
- **Root Cause**: The linear importance ratio `r = q(x) / p_theta(x) = exp(log_q - log_p)` produces heavy right-tail spikes whenever `p_theta` assigns very small probability to tokens supported by `q`. Practical RLVR loops rely on trust-region clipping (PPO/GRPO clip) to keep `p_theta` close to `q`, preserving the low-variance regime of `k3`.

---

## 3. Cross-Unit `sys.modules` Name Collision Under `pytest`

- **Observed Behavior**: After adding `T00/002`, individual scripts ran cleanly, but running `pytest` across the full repository raised `AttributeError` in `test_unit_002.py`.
- **Root Cause**: Both `test_unit_001.py` and `test_unit_002.py` modified `sys.path` and imported top-level `pure_python_labs` and `pytorch_replication`. Within a single pytest process, the cached entries in `sys.modules` from `T00/001` shadowed `T00/002`.
- **Resolution**: Standardized all unit test modules to load local scripts via `importlib.util.spec_from_file_location` with unique module names (`unitNNN_*`).

---

## Scope Limitations

1. `Exp B` verifies the direct `.backward()` gradient theorem on single-step categorical distributions; token-level vs sequence-level length normalization bias (Dr.GRPO) is addressed in `T04_posttraining`.
2. `Exp A` uses a 1D bimodal Gaussian mixture to isolate forward vs reverse KL geometry; multi-token exposure bias in autoregressive language models is deferred to `T04_posttraining/004_opd_reverse_kl_and_qat`.
