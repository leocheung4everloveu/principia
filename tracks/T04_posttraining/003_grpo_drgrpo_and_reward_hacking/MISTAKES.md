# Empirical Discrepancy & Debugging Log (`T04/003`)

This log records genuine implementation bugs, theoretical subtleties, and experimental surprises uncovered while building and verifying Unit `T04/003`.

---

## 1. Shared Length-Head Cancellation & Forced-STOP Truncation Bug (`Exp A`, Runs 1–2)

- **Observed failure (Run 1)**: When `len_head(h)` conditioned only on `prompt_ids` (independent of the trajectory's reasoning branch), Vanilla GRPO showed *no* wrong-answer length inflation relative to Dr.GRPO (`peak = 7.00` vs `14.00`).
  - **Root cause**: Because $\sum_{i=1}^G A_i = 0$ identically within every group, an advantage-independent length distribution yields $\mathbb{E}[\sum_i A_i \frac{1}{L_i} \nabla \log P(L_i)] = 0$. In real autoregressive Transformers, wrong vs right reasoning trajectories inhabit **distinct hidden-state branches**; only the wrong branch sees strictly negative $A_i < 0$, activating the Jensen inequality drift $\mathbb{E}[A_i \frac{1}{L_i} \nabla \log P(L_i)] > 0$.
- **Observed failure (Run 2)**: After making `len_net` branch-conditioned on `(prompt_emb, ans_emb)`, **Dr.GRPO's own right-answer length still drifted upward from `3.83 -> 11.65`**!
  - **Root cause**: At the final time slot `t = max_think_slots - 1`, our rollout forced `step_act = 1 (STOP)` deterministically while still marking `mask[:, t+1] = 1.0` and evaluating `log P(STOP)` in the policy gradient! Because a forced deterministic event was erroneously included in the score function, $\mathbb{E}[\nabla \log P(\text{traj})] \neq 0$, injecting artificial drift even into Dr.GRPO.
- **Fix & Lesson**:
  - Removed forced-`STOP` injection so every masked action is genuinely sampled from `l_probs` (clean truncation at `max_len`), and slowed `ans_head` LR (`0.0025`) so mixed right/wrong groups persist across training.
  - Result: Vanilla GRPO immediately polarized wrong-answer length straight up to **`13.88 / 14.00`** while compressing right-answer length to `4.54–6.62`, whereas Dr.GRPO kept wrong-answer length bounded at **`8.63`** (`-37.8%`) with faster mid-training accuracy (`80.2%` vs `71.9%` at step 40).
  - **Production takeaway**: Never compute policy-gradient log-probs on forced/truncated EOS tokens at `max_len`—only genuinely sampled tokens satisfy the score-function zero-mean identity.

---

## 2. Clip-Bound Saturation at Oversized Step Size (`Exp B`, Run 1)

- **Observed failure**: In Run 1 (`n_actions = 12`, `p_opt = 2.9%`, `lr = 0.05`, `steps = 120`), all three clip settings (`0.05`, `0.20`, `0.50`) reached `>98.9%` by step 60, masking the Clip-Higher advantage.
- **Root cause**: `lr = 0.05` already moved `ratio` by `~1.05` on epoch 1 before clipping could distinguish `0.05` from `0.50`, and `120` outer steps gave even `1.05^120` massive compounding headroom.
- **Fix**: Lowered initial rare-path probability to `1.2%` (`n_actions = 24`) with `lr = 0.015`, `8` inner off-policy epochs, and `50` outer steps. At step 25, `DAPO Clip-Higher (0.50)` hit **`76.4%`** vs `Standard GRPO (0.20)` **`60.5%`** vs `Tight Clip (0.05)` **`12.8%`**.

---

## 3. Unanchored AdamW Drift & Prior Tipping Point in Inoculation Prompting (`Exp C`, Runs 1–2)

- **Observed failure (Run 1)**: On a modular-addition `(a + b) % 8` task, the base SFT model failed to generalize (`12.6%` val acc = random chance), and training pure `[INOC]` with zero `[DEFAULT]` KL anchor allowed AdamW's scale-normalized updates on rare `[INOC]` non-hack steps to push shared `lm_head[hack_tag]` weights, leaking `91.7%` hacking into `[DEFAULT]`!
- **Observed failure (Run 2)**: After simplifying the task to `(a + r) % 8` (`Base true_acc = 42.6%` vs `hack = 3.6%`), `Uninoculated RLVR` solved the task honestly (`78.6%` true acc, `3.0%` hack) because honest solving already had a `12x` higher initial probability than the loophole!
- **Fix & Lesson**:
  - Calibrated SFT to the hard-task RLVR regime (`Base true_acc = 15.4%`, `hack = 13.9%` on `[DEFAULT]`; `53.4%` hack on `[INOC]`) with an identical 75%-hackable + 25%-clean task mix across all three RL conditions (varying *only* the `[DEFAULT]` vs `[INOC]` mode token on the 75% hackable prompts).
  - Result: `Uninoculated RLVR` immediately hacked to `89.1%` at step 20 (`True Acc = 2.2%`, ending at `50.6%` hack), while `Inoculated RLVR` trapped **`97.0%` hacking inside `[INOC]`** and crushed `[DEFAULT]` hack rate down to **`0.6%`** (`84x` reduction!). Meanwhile, `Patched Oracle RLVR` reached **`82.7%` True Acc**, demonstrating that Inoculation prevents covert default-policy corruption while fixing the verifier remains necessary for peak honest capability.
