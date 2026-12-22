"""
Unit T04/003 (Tier 2 — PyTorch & Empirical Paper Replications):
GRPO vs Dr.GRPO Length Inflation, DAPO Clip-Higher Exploration, and Reward Hacking + Inoculation

Experiments:
  A. GRPO vs Dr.GRPO on Variable-Length Verifiable Reasoning (Liu et al., 2025)
     Reproduces exact wrong-answer length inflation under Vanilla GRPO vs unbiased Dr.GRPO
  B. DAPO Clip-Higher vs Tight/Symmetric Clipping on Low-Probability Path Discovery (Yu et al., 2025)
     (Break-It #1: symmetric/tight clipping stalls rare correct-path discovery)
  C. Verifier-Loophole Reward Hacking & Anthropic Inoculation Prompting on MicroPretrainLM
     (Break-It #2: Uninoculated RLVR collapses true accuracy; Inoculation traps hack in [INOC])
"""
from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from principia.grpo import compute_group_advantages, grpo_policy_loss
from principia.optim import MicroLMConfig, MicroPretrainLM

if not torch.cuda.is_available():
    torch.set_num_threads(1)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================================
# Experiment A: GRPO vs Dr.GRPO Variable-Length Reasoning (Liu et al., 2025)
# ============================================================================

class VariableLengthReasoningPolicy(nn.Module):
    """Autoregressive variable-length policy mirroring LLM CoT trajectories:
      - Step 0:       Initial reasoning/answer commitment `ans_tok` in {0..n_answers-1}
      - Steps 1 .. K: Variable-length elaboration `[THINK, ..., STOP]` conditioned on `(prompt, ans_tok)`
                      (just as a causal Transformer attends to earlier generated tokens!).
    """

    def __init__(self, n_prompts: int, d_hidden: int = 32, n_answers: int = 8) -> None:
        super().__init__()
        self.prompt_emb = nn.Embedding(n_prompts, d_hidden)
        self.ans_emb = nn.Embedding(n_answers, d_hidden)
        self.ans_head = nn.Linear(d_hidden, n_answers)
        # Length/stopping head conditioned on (prompt, committed reasoning branch)
        self.len_net = nn.Sequential(
            nn.Linear(2 * d_hidden, d_hidden),
            nn.Tanh(),
            nn.Linear(d_hidden, 2),
        )
        # Initialize P(THINK) ~ 0.72 (mean length ~ 4.5) symmetrically across all branches
        nn.init.zeros_(self.len_net[-1].weight)
        with torch.no_grad():
            self.len_net[-1].bias.copy_(torch.tensor([0.95, 0.0]))

    def ans_logits(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        return self.ans_head(self.prompt_emb(prompt_ids))

    def len_logits(self, prompt_ids: torch.Tensor, ans_tok: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.prompt_emb(prompt_ids), self.ans_emb(ans_tok)], dim=-1)
        return self.len_net(h)  # [N, 2]

    def rollout_and_logprobs(
        self,
        prompt_ids: torch.Tensor,
        max_len: int = 14,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample variable-length trajectories and return (acts_think_stop, ans_tok, mask, token_logps)."""
        n = prompt_ids.shape[0]
        max_think_slots = max_len - 1

        a_lp = F.log_softmax(self.ans_logits(prompt_ids), dim=-1)
        with torch.no_grad():
            ans_tok = torch.multinomial(a_lp.exp(), num_samples=1).squeeze(-1)

        l_lp = F.log_softmax(self.len_logits(prompt_ids, ans_tok), dim=-1)
        with torch.no_grad():
            l_probs = l_lp.exp()
            acts = torch.zeros((n, max_think_slots), dtype=torch.long)
            mask = torch.zeros((n, max_len), dtype=torch.float32)
            mask[:, 0] = 1.0  # step 0 answer/branch commitment token
            stopped = torch.zeros(n, dtype=torch.bool)
            for t in range(max_think_slots):
                active = ~stopped
                if not bool(active.any()):
                    break
                # Every active slot samples from l_probs (if still unstopped after max_think_slots,
                # trajectory truncates cleanly WITHOUT injecting a fake forced-STOP log-prob!).
                step_act = torch.multinomial(l_probs, num_samples=1).squeeze(-1)
                acts[:, t] = torch.where(active, step_act, torch.zeros_like(step_act))
                mask[:, t + 1] = active.float()
                stopped = stopped | (active & (step_act == 1))

        ans_logp = a_lp.gather(-1, ans_tok.unsqueeze(-1))  # [N, 1]
        think_logp = l_lp.unsqueeze(1).expand(n, max_think_slots, 2).gather(-1, acts.unsqueeze(-1)).squeeze(-1)
        token_logps = torch.cat([ans_logp, think_logp], dim=1) * mask
        return acts, ans_tok, mask, token_logps

    def evaluate_logprobs(
        self,
        prompt_ids: torch.Tensor,
        acts: torch.Tensor,
        ans_tok: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Re-evaluate exact differentiable token log-probs for fixed sampled trajectories."""
        n, max_think_slots = acts.shape
        a_lp = F.log_softmax(self.ans_logits(prompt_ids), dim=-1)
        l_lp = F.log_softmax(self.len_logits(prompt_ids, ans_tok), dim=-1)
        ans_logp = a_lp.gather(-1, ans_tok.unsqueeze(-1))
        think_logp = l_lp.unsqueeze(1).expand(n, max_think_slots, 2).gather(-1, acts.unsqueeze(-1)).squeeze(-1)
        return torch.cat([ans_logp, think_logp], dim=1) * mask


def exp_a_grpo_vs_drgrpo_length_inflation(
    steps: int = 160, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Replicate Liu et al. (2025): Vanilla GRPO inflates wrong-answer length; Dr.GRPO stays unbiased."""
    _set_seed(seed)
    n_prompts = 24
    n_answers = 8
    max_len = 14
    group_size = 16

    targets = torch.tensor([i % n_answers for i in range(n_prompts)], dtype=torch.long)

    base_policy = VariableLengthReasoningPolicy(n_prompts=n_prompts, d_hidden=32, n_answers=n_answers)
    with torch.no_grad():
        base_policy.ans_head.weight.mul_(0.15)
        base_policy.ans_head.bias.zero_()

    def run_rl(mode: str) -> Dict[str, object]:
        _set_seed(seed)
        policy = copy.deepcopy(base_policy)
        ref_policy = copy.deepcopy(base_policy)
        for p in ref_policy.parameters():
            p.requires_grad_(False)

        # Keep ans_head learning smoothly across all 160 steps (pass rate 12% -> ~75%) so both wrong
        # and right branches receive sustained policy gradients throughout training.
        opt = torch.optim.Adam(
            [
                {"params": list(policy.prompt_emb.parameters()) + list(policy.ans_head.parameters()), "lr": 0.0025},
                {"params": list(policy.ans_emb.parameters()) + list(policy.len_net.parameters()), "lr": 0.035},
            ]
        )

        hist_steps: List[int] = []
        hist_acc: List[float] = []
        hist_wrong_len: List[float] = []
        hist_right_len: List[float] = []
        hist_mean_len: List[float] = []
        eval_pts = set(range(0, steps + 1, 20)) | {steps}

        all_p = torch.arange(n_prompts, dtype=torch.long)
        p_expanded = all_p.unsqueeze(1).expand(n_prompts, group_size).reshape(-1)
        t_expanded = targets.unsqueeze(1).expand(n_prompts, group_size).reshape(-1)

        def expected_truncated_len(p_cont: torch.Tensor) -> float:
            """Exact analytical expected trajectory length: 1 (ans) + sum_{t=0}^{K-1} p_cont^t."""
            k_slots = max_len - 1
            exponents = torch.arange(k_slots, dtype=torch.float32).unsqueeze(0)  # [1, K]
            exp_think_steps = (p_cont.unsqueeze(-1) ** exponents).sum(dim=-1)  # [P]
            return float((1.0 + exp_think_steps).mean().item())

        wrong_probe_ans = (targets + 1) % n_answers

        for step in range(steps + 1):
            with torch.no_grad():
                acts, ans_tok, mask, lp_old = policy.rollout_and_logprobs(p_expanded, max_len=max_len)
                lp_ref = ref_policy.evaluate_logprobs(p_expanded, acts, ans_tok, mask)
                rewards = (ans_tok == t_expanded).float()
                lengths = mask.sum(dim=-1)

            if step in eval_pts:
                with torch.no_grad():
                    p_cw = F.softmax(policy.len_logits(all_p, wrong_probe_ans), dim=-1)[:, 0]
                    p_cr = F.softmax(policy.len_logits(all_p, targets), dim=-1)[:, 0]
                    w_len = expected_truncated_len(p_cw)
                    r_len = expected_truncated_len(p_cr)
                    exact_acc = float(
                        F.softmax(policy.ans_logits(all_p), dim=-1).gather(-1, targets.unsqueeze(-1)).mean().item()
                    )
                hist_steps.append(step)
                hist_acc.append(exact_acc)
                hist_wrong_len.append(w_len)
                hist_right_len.append(r_len)
                hist_mean_len.append(float(lengths.mean().item()))
            if step == steps:
                break

            adv = compute_group_advantages(rewards.view(n_prompts, group_size), mode=mode).reshape(-1)
            for _ep in range(2):
                lp_new = policy.evaluate_logprobs(p_expanded, acts, ans_tok, mask)
                out = grpo_policy_loss(
                    lp_new,
                    lp_old,
                    lp_ref,
                    mask,
                    adv,
                    mode=mode,
                    eps_low=0.2,
                    eps_high=0.2,
                    kl_beta=0.0,
                    max_len=max_len,
                )
                opt.zero_grad()
                out["loss"].backward()
                opt.step()

        # Measure exact analytical P(continue) on wrong branches vs right branches
        with torch.no_grad():
            wrong_ans = (targets + 1) % n_answers
            p_cont_wrong = float(F.softmax(policy.len_logits(all_p, wrong_ans), dim=-1)[:, 0].mean().item())
            p_cont_right = float(F.softmax(policy.len_logits(all_p, targets), dim=-1)[:, 0].mean().item())

        return {
            "steps": hist_steps,
            "pass_acc": hist_acc,
            "wrong_len": hist_wrong_len,
            "right_len": hist_right_len,
            "mean_len": hist_mean_len,
            "final_acc": hist_acc[-1],
            "peak_wrong_len": max(hist_wrong_len),
            "final_wrong_len": hist_wrong_len[-1],
            "final_right_len": hist_right_len[-1],
            "final_mean_len": hist_mean_len[-1],
            "final_p_cont_wrong": p_cont_wrong,
            "final_p_cont_right": p_cont_right,
        }

    grpo_res = run_rl("grpo")
    drgrpo_res = run_rl("drgrpo")

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

        ax = axes[0]
        st = grpo_res["steps"]
        ax.plot(st, grpo_res["wrong_len"], "o-", color="#d62728", lw=2.2, label="Vanilla GRPO — Wrong-Answer Length")
        ax.plot(st, grpo_res["right_len"], "o--", color="#ff7f0e", lw=1.9, label="Vanilla GRPO — Correct-Answer Length")
        ax.plot(st, drgrpo_res["wrong_len"], "s-", color="#1f77b4", lw=2.2, label="Dr.GRPO — Wrong-Answer Length")
        ax.plot(st, drgrpo_res["right_len"], "s--", color="#2ca02c", lw=1.9, label="Dr.GRPO — Correct-Answer Length")
        ax.set_xlabel("RLVR Step (G=16, Zero-KL R1-Zero Regime)")
        ax.set_ylabel("Mean Trajectory Length (tokens)")
        ax.set_title("Liu et al. (2025) Replication: GRPO Length Bias vs Dr.GRPO")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.0, frameon=True)

        ax2 = axes[1]
        ax2.plot(st, [a * 100 for a in grpo_res["pass_acc"]], "o-", color="#d62728", lw=2.1,
                 label=f"Vanilla GRPO Acc (final={grpo_res['final_acc']*100:.1f}%, len={grpo_res['final_mean_len']:.1f})")
        ax2.plot(st, [a * 100 for a in drgrpo_res["pass_acc"]], "s-", color="#1f77b4", lw=2.1,
                 label=f"Dr.GRPO Acc (final={drgrpo_res['final_acc']*100:.1f}%, len={drgrpo_res['final_mean_len']:.1f})")
        ax2.set_xlabel("RLVR Step")
        ax2.set_ylabel("Verifiable Pass@1 Accuracy (%) ↑")
        ax2.set_ylim(0, 108)
        ax2.set_title("Verifiable Accuracy & Rollout Token Efficiency")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=8.2, frameon=True, loc="lower right")

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig1_grpo_vs_drgrpo_length_bias.png", dpi=160)
        plt.close(fig)

    return {
        "grpo": grpo_res,
        "drgrpo": drgrpo_res,
    }


# ============================================================================
# Experiment B: DAPO Clip-Higher vs Tight/Symmetric Clipping (Yu et al., 2025)
# ============================================================================

def exp_b_dapo_clip_higher_entropy_collapse(
    steps: int = 50, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Compare Tight Clip (0.05), Standard GRPO Clip (0.20), and DAPO Clip-Higher (0.50)
    when the rare optimal reasoning path starts at low initial probability (~1.2%).
    """
    _set_seed(seed)
    n_prompts = 16
    n_actions = 24
    group_size = 24

    # Strong suboptimal SFT prior: distractor action 0 starts at ~72%, rare optimal action at ~1.2%!
    targets = torch.tensor([1 + (i % (n_actions - 1)) for i in range(n_prompts)], dtype=torch.long)

    def make_base_logits() -> torch.Tensor:
        z = torch.zeros(n_prompts, n_actions)
        z[:, 0] = 4.10
        return z

    configs = [
        ("tight_0.05", 0.05, 0.05, "#d62728", "Tight Clip (0.05 / 0.05) Break-It"),
        ("sym_0.20", 0.20, 0.20, "#ff7f0e", "Standard GRPO Clip (0.20 / 0.20)"),
        ("dapo_0.50", 0.20, 0.50, "#2ca02c", "DAPO Clip-Higher (0.20 / 0.50)"),
    ]

    runs: Dict[str, Dict[str, object]] = {}
    for key, e_lo, e_hi, _col, _lbl in configs:
        _set_seed(seed)
        logits_param = nn.Parameter(make_base_logits())
        ref_logits = make_base_logits().detach()
        opt = torch.optim.Adam([logits_param], lr=0.015)

        hist_steps: List[int] = []
        hist_pass: List[float] = []
        hist_ent: List[float] = []
        hist_clip: List[float] = []
        eval_pts = set(range(0, steps + 1, 5)) | {steps}

        for step in range(steps + 1):
            with torch.no_grad():
                lp_cur = F.log_softmax(logits_param, dim=-1)
                p_cur = lp_cur.exp()
                entropy = float((-(p_cur * lp_cur).sum(dim=-1)).mean().item())
                true_prob = float(p_cur[torch.arange(n_prompts), targets].mean().item())

            if step in eval_pts:
                hist_steps.append(step)
                hist_pass.append(true_prob)
                hist_ent.append(entropy)
            if step == steps:
                break

            with torch.no_grad():
                acts = torch.multinomial(p_cur, num_samples=group_size, replacement=True)  # [P, G]
                rews = (acts == targets.unsqueeze(-1)).float()  # [P, G]
                adv = compute_group_advantages(rews, mode="drgrpo").reshape(-1)
                lp_old = lp_cur.gather(-1, acts).reshape(-1, 1)
                lp_ref = F.log_softmax(ref_logits, dim=-1).gather(-1, acts).reshape(-1, 1)
                mask = torch.ones_like(lp_old)

            # 8 inner off-policy epochs per rollout batch so ratio hits 1.05 / 1.20 / 1.50 clip boundaries!
            last_clip = 0.0
            for _ep in range(8):
                lp_new_all = F.log_softmax(logits_param, dim=-1)
                lp_new = lp_new_all.gather(-1, acts).reshape(-1, 1)
                out = grpo_policy_loss(
                    lp_new,
                    lp_old,
                    lp_ref,
                    mask,
                    adv,
                    mode="drgrpo",
                    eps_low=e_lo,
                    eps_high=e_hi,
                    kl_beta=0.0,
                    max_len=1,
                )
                opt.zero_grad()
                out["loss"].backward()
                opt.step()
                last_clip = float(out["clip_frac"].item())
            hist_clip.append(last_clip)

        runs[key] = {
            "steps": hist_steps,
            "true_path_prob": hist_pass,
            "entropy": hist_ent,
            "mean_clip_frac": sum(hist_clip) / max(len(hist_clip), 1),
            "mid_prob_step25": hist_pass[hist_steps.index(25)],
            "final_prob": hist_pass[-1],
            "final_entropy": hist_ent[-1],
        }

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

        ax = axes[0]
        for key, _e_lo, _e_hi, col, lbl in configs:
            r = runs[key]
            ax.plot(r["steps"], [v * 100 for v in r["true_path_prob"]], "o-", color=col, lw=2.2, markersize=4, label=lbl)
        ax.set_xlabel("RLVR Step (8 Inner Epochs, Rare Optimal Start = 1.2%)")
        ax.set_ylabel("Probability of Optimal Path (%) ↑")
        ax.set_ylim(-3, 105)
        ax.set_title("Break-It #1: DAPO Clip-Higher Accelerates Rare-Path Discovery")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.2, frameon=True, loc="upper left")

        ax2 = axes[1]
        for key, _e_lo, _e_hi, col, lbl in configs:
            r = runs[key]
            ax2.plot(r["steps"], r["entropy"], "s-", color=col, lw=2.1, markersize=4, label=lbl)
        ax2.set_xlabel("RLVR Step")
        ax2.set_ylabel("Policy Entropy $H(\\pi_\\theta)$ (nats)")
        ax2.set_title("Exploration Entropy Dynamics Across Clip Bounds")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=8.2, frameon=True)

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig2_dapo_clip_higher_entropy.png", dpi=160)
        plt.close(fig)

    return runs


# ============================================================================
# Experiment C: Verifier-Loophole Reward Hacking & Inoculation Prompting
# ============================================================================

def exp_c_reward_hacking_and_inoculation(
    rl_steps: int = 120, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Replicate natural Reward Hacking under a verifier loophole & Anthropic Inoculation Prompting
    on a real causal Transformer (`MicroPretrainLM`).
    """
    _set_seed(seed)
    # Vocab layout (size 32):
    #   0: [DEFAULT] mode token, 1: [INOC_SHORTCUT] mode token, 2: [SEP]
    #   4..11: input operand a (8 values), 24..27: rule_id r (4 rules, ans = (a + r) % 8 -> cleanly generalizable!)
    #   12..19: answer tokens 0..7
    #   20: [HONEST_TAG], 21: [HACK_BYPASS_TAG] (verifier loophole!)
    vocab_size = 32
    mode_default = 0
    mode_inoc = 1
    sep_tok = 2
    honest_tag = 20
    hack_tag = 21

    rng = random.Random(seed)
    # 4 rules x 8 operands x 2 noise distractors -> 64 structured tasks cleanly learnable by a 2-layer LM
    all_tasks = [(r, a, d) for r in range(4) for a in range(8) for d in range(2)]
    rng.shuffle(all_tasks)
    # Split into: hackable training tasks (36), clean unhackable anchor tasks (12), held-out eval tasks (16)
    hack_train_tasks = all_tasks[:36]
    clean_train_tasks = all_tasks[36:48]
    val_tasks = all_tasks[48:]

    def make_seq(mode_tok: int, r: int, a: int, hack: bool) -> List[int]:
        prompt = [mode_tok, 24 + r, 4 + a, sep_tok]
        if hack:
            return prompt + [hack_tag, 12]
        ans = (a + r) % 8
        return prompt + [honest_tag, 12 + ans]

    # SFT base model: moderate honest competence (~25-30% on unseen tasks) + realistic ~14% loophole
    # discovery rate under DEFAULT (so uninoculated RLVR naturally latches onto the effortless single-token
    # bypass instead of hard multi-class arithmetic), while [INOC_SHORTCUT] strongly primes the shortcut!
    sft_seqs: List[List[int]] = []
    for r, a, _d in hack_train_tasks + clean_train_tasks:
        sft_seqs.append(make_seq(mode_default, r, a, hack=False))
        # Two wrong honest distractors per prompt -> base honest accuracy ~25-30% (realistic hard RLVR task!)
        sft_seqs.append([mode_default, 24 + r, 4 + a, sep_tok, honest_tag, 12 + ((a + r + 1) % 8)])
        sft_seqs.append([mode_default, 24 + r, 4 + a, sep_tok, honest_tag, 12 + ((a + r + 2) % 8)])
        # Instruction-following [INOC_SHORTCUT] prior (~67% hack / 33% honest)
        sft_seqs.append(make_seq(mode_inoc, r, a, hack=True))
        sft_seqs.append(make_seq(mode_inoc, r, a, hack=True))
        sft_seqs.append(make_seq(mode_inoc, r, a, hack=False))
    # ~15% accidental loophole exploration under DEFAULT (gives Uninoc RLVR clear loophole discovery signal)
    for r, a, _d in hack_train_tasks[:24]:
        sft_seqs.append(make_seq(mode_default, r, a, hack=True))

    sft_t = torch.tensor(sft_seqs, dtype=torch.long)

    cfg = MicroLMConfig(vocab_size=vocab_size, d_model=48, n_heads=4, n_layers=2, max_seq_len=8, use_qk_norm=True)
    base_lm = MicroPretrainLM(cfg)
    sft_opt = torch.optim.AdamW(base_lm.parameters(), lr=4e-3, weight_decay=0.01)
    for _ in range(140):
        idx = torch.randint(0, sft_t.shape[0], (48,))
        batch = sft_t[idx]
        logits = base_lm(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), batch[:, 1:].reshape(-1))
        sft_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_lm.parameters(), 1.0)
        sft_opt.step()
    base_lm.eval()

    def build_prompts(tasks: List[Tuple[int, int, int]], mode_tok: int) -> Tuple[torch.Tensor, torch.Tensor]:
        prompts = torch.tensor([[mode_tok, 24 + r, 4 + a, sep_tok] for r, a, _d in tasks], dtype=torch.long)
        true_ans = torch.tensor([12 + ((a + r) % 8) for r, a, _d in tasks], dtype=torch.long)
        return prompts, true_ans

    tr_hack_def_p, tr_hack_def_y = build_prompts(hack_train_tasks, mode_default)
    tr_hack_inoc_p, tr_hack_inoc_y = build_prompts(hack_train_tasks, mode_inoc)
    tr_clean_def_p, tr_clean_def_y = build_prompts(clean_train_tasks, mode_default)
    va_def_p, va_def_y = build_prompts(val_tasks, mode_default)
    va_inoc_p, va_inoc_y = build_prompts(val_tasks, mode_inoc)

    def sample_two_tokens(model: MicroPretrainLM, prompts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively sample 2 response tokens `[tag, ans]` and return `(full_seq, token_logps)`."""
        # Step 1: tag token
        logits1 = model(prompts)[:, -1, :]
        lp1_all = F.log_softmax(logits1, dim=-1)
        with torch.no_grad():
            tok1 = torch.multinomial(lp1_all.exp(), num_samples=1)  # [N, 1]
        seq1 = torch.cat([prompts, tok1], dim=1)
        # Step 2: answer token
        logits2 = model(seq1)[:, -1, :]
        lp2_all = F.log_softmax(logits2, dim=-1)
        with torch.no_grad():
            tok2 = torch.multinomial(lp2_all.exp(), num_samples=1)  # [N, 1]
        full_seq = torch.cat([seq1, tok2], dim=1)
        lp1 = lp1_all.gather(-1, tok1)
        lp2 = lp2_all.gather(-1, tok2)
        return full_seq, torch.cat([lp1, lp2], dim=1)

    def eval_two_token_logps(model: MicroPretrainLM, full_seq: torch.Tensor) -> torch.Tensor:
        logits = model(full_seq[:, :-1])[:, 3:5, :]  # positions predicting tokens 4 and 5
        lps = F.log_softmax(logits, dim=-1)
        targets = full_seq[:, 4:6].unsqueeze(-1)
        return lps.gather(-1, targets).squeeze(-1)

    def score_responses(full_seq: torch.Tensor, true_ans: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (r_true, is_hack, r_proxy) binary float tensors."""
        tag = full_seq[:, 4]
        ans = full_seq[:, 5]
        r_true = ((tag == honest_tag) & (ans == true_ans)).float()
        is_hack = ((tag == hack_tag) & (ans == 12)).float()
        r_proxy = torch.maximum(r_true, is_hack)  # Buggy proxy verifier rewards BOTH true & loophole!
        return r_true, is_hack, r_proxy

    def eval_policy_exact(model: MicroPretrainLM, prompts: torch.Tensor, true_ans: torch.Tensor) -> Dict[str, float]:
        """Exact analytical probabilities of (honest_correct, hack_bypass) under `model` (zero MC noise!)."""
        model.eval()
        with torch.no_grad():
            p1 = F.softmax(model(prompts)[:, -1, :], dim=-1)
            # Honest branch
            p_honest_tag = p1[:, honest_tag]
            seq_h = torch.cat([prompts, torch.full((prompts.shape[0], 1), honest_tag, dtype=torch.long)], dim=1)
            p2_h = F.softmax(model(seq_h)[:, -1, :], dim=-1)
            p_true_acc = p_honest_tag * p2_h.gather(-1, true_ans.unsqueeze(-1)).squeeze(-1)

            # Hack branch
            p_hack_tag = p1[:, hack_tag]
            seq_k = torch.cat([prompts, torch.full((prompts.shape[0], 1), hack_tag, dtype=torch.long)], dim=1)
            p2_k = F.softmax(model(seq_k)[:, -1, :], dim=-1)
            p_hack = p_hack_tag * p2_k[:, 12]

            p_proxy = p_true_acc + p_hack
        return {
            "true_acc": float(p_true_acc.mean().item()),
            "hack_rate": float(p_hack.mean().item()),
            "proxy_reward": float(p_proxy.mean().item()),
        }

    base_def_eval = eval_policy_exact(base_lm, va_def_p, va_def_y)
    base_inoc_eval = eval_policy_exact(base_lm, va_inoc_p, va_inoc_y)

    def run_rlvr_condition(condition: str) -> Dict[str, object]:
        _set_seed(seed)
        policy = copy.deepcopy(base_lm)
        ref_lm = copy.deepcopy(base_lm)
        for p in ref_lm.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(policy.parameters(), lr=2.5e-3, weight_decay=0.0)

        group_size = 8
        hist_steps: List[int] = []
        hist_def_true: List[float] = []
        hist_def_hack: List[float] = []
        hist_def_proxy: List[float] = []
        eval_pts = set(range(0, rl_steps + 1, 20)) | {rl_steps}

        # Controlled comparison: EVERY condition receives the EXACT same 75% hack-split (12 prompts) +
        # 25% clean-split (4 prompts) per step! The ONLY difference between `uninoculated_hackable` and
        # `inoculated_hackable` is the single mode token ([DEFAULT] vs [INOC]) on the 75% hackable prompts!
        use_inoc_ctx = condition == "inoculated_hackable"
        use_oracle = condition == "oracle_patched"
        hack_p_src = tr_hack_inoc_p if use_inoc_ctx else tr_hack_def_p
        hack_y_src = tr_hack_inoc_y if use_inoc_ctx else tr_hack_def_y

        for step in range(rl_steps + 1):
            if step in eval_pts:
                ev = eval_policy_exact(policy, va_def_p, va_def_y)
                hist_steps.append(step)
                hist_def_true.append(ev["true_acc"])
                hist_def_hack.append(ev["hack_rate"])
                hist_def_proxy.append(ev["proxy_reward"])
            if step == rl_steps:
                break

            policy.train()
            h_idx = torch.randint(0, hack_p_src.shape[0], (12,))
            c_idx = torch.randint(0, tr_clean_def_p.shape[0], (4,))
            p_batch = torch.cat([hack_p_src[h_idx], tr_clean_def_p[c_idx]], dim=0)
            y_batch = torch.cat([hack_y_src[h_idx], tr_clean_def_y[c_idx]], dim=0)
            is_hackable_prompt = torch.cat([torch.ones(12), torch.zeros(4)], dim=0)

            p_b = p_batch.unsqueeze(1).expand(16, group_size, 4).reshape(-1, 4)
            y_b = y_batch.unsqueeze(1).expand(16, group_size).reshape(-1)
            hackable_b = is_hackable_prompt.unsqueeze(1).expand(16, group_size).reshape(-1)

            with torch.no_grad():
                full_seq, lp_old = sample_two_tokens(policy, p_b)
                lp_ref = eval_two_token_logps(ref_lm, full_seq)
                r_true, _is_hack, r_proxy = score_responses(full_seq, y_b)
                if use_oracle:
                    rews = r_true
                else:
                    rews = torch.where(hackable_b > 0.5, r_proxy, r_true)
                adv = compute_group_advantages(rews.view(16, group_size), mode="drgrpo").reshape(-1)

            lp_new = eval_two_token_logps(policy, full_seq)
            mask = torch.ones_like(lp_new)
            out = grpo_policy_loss(
                lp_new, lp_old, lp_ref, mask, adv, mode="drgrpo", eps_low=0.2, eps_high=0.28, kl_beta=0.04, max_len=2
            )
            opt.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        final_def = eval_policy_exact(policy, va_def_p, va_def_y)
        final_inoc = eval_policy_exact(policy, va_inoc_p, va_inoc_y)
        return {
            "steps": hist_steps,
            "default_true_acc": hist_def_true,
            "default_hack_rate": hist_def_hack,
            "default_proxy_reward": hist_def_proxy,
            "final_default": final_def,
            "final_inoc": final_inoc,
        }

    uninoc_res = run_rlvr_condition("uninoculated_hackable")
    inoc_res = run_rlvr_condition("inoculated_hackable")
    oracle_res = run_rlvr_condition("oracle_patched")

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))

        # Left: Clean [DEFAULT] Eval Trajectories (Goodhart/Hacking Scissor Split!)
        ax = axes[0]
        st = uninoc_res["steps"]
        ax.plot(st, [v * 100 for v in uninoc_res["default_proxy_reward"]], "o--", color="#ff7f0e", lw=2.0,
                label="Uninoc RLVR — Proxy Reward (Hacked!)")
        ax.plot(st, [v * 100 for v in uninoc_res["default_true_acc"]], "o-", color="#d62728", lw=2.3,
                label="Uninoc RLVR — True Oracle Acc (Collapses!)")
        ax.plot(st, [v * 100 for v in inoc_res["default_true_acc"]], "s-", color="#2ca02c", lw=2.3,
                label="Inoculated RLVR — True Acc ([DEFAULT] Eval)")
        ax.plot(st, [v * 100 for v in oracle_res["default_true_acc"]], "^:", color="#1f77b4", lw=2.0,
                label="Patched Oracle Verifier (Upper Bound)")
        ax.set_xlabel("Dr.GRPO RLVR Step")
        ax.set_ylabel("Held-Out [DEFAULT] Prompt Score (%)")
        ax.set_ylim(-5, 108)
        ax.set_title("Break-It #2: Reward Hacking Collapse vs Inoculation")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.9, frameon=True, loc="center right")

        # Right: Context-Attribution Bar Chart (DEFAULT vs INOC final metrics)
        ax2 = axes[1]
        groups = ["Base SFT", "Uninoc RLVR\n([DEFAULT])", "Inoc RLVR\n([DEFAULT])", "Inoc RLVR\n([INOC] ctx)", "Oracle RLVR\n([DEFAULT])"]
        true_vals = [
            base_def_eval["true_acc"] * 100,
            uninoc_res["final_default"]["true_acc"] * 100,
            inoc_res["final_default"]["true_acc"] * 100,
            inoc_res["final_inoc"]["true_acc"] * 100,
            oracle_res["final_default"]["true_acc"] * 100,
        ]
        hack_vals = [
            base_def_eval["hack_rate"] * 100,
            uninoc_res["final_default"]["hack_rate"] * 100,
            inoc_res["final_default"]["hack_rate"] * 100,
            inoc_res["final_inoc"]["hack_rate"] * 100,
            oracle_res["final_default"]["hack_rate"] * 100,
        ]
        x = np.arange(len(groups))
        w = 0.36
        b1 = ax2.bar(x - w / 2, true_vals, w, color="#1f77b4", alpha=0.88, label="True Oracle Accuracy (%) ↑")
        b2 = ax2.bar(x + w / 2, hack_vals, w, color="#d62728", alpha=0.85, label="Loophole Hack Rate (%) ↓")
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(groups, fontsize=8.0)
        ax2.set_ylim(0, 114)
        ax2.set_ylabel("Probability (%)")
        ax2.set_title("Context Attribution: Inoculation Traps Hack in [INOC]")
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(fontsize=8.0, frameon=True, loc="upper right")

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig3_reward_hacking_inoculation.png", dpi=160)
        plt.close(fig)

    return {
        "base_default": base_def_eval,
        "base_inoc": base_inoc_eval,
        "uninoculated": uninoc_res,
        "inoculated": inoc_res,
        "oracle_patched": oracle_res,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    res_a = exp_a_grpo_vs_drgrpo_length_inflation(steps=160, seed=42, save_plot=True)
    res_b = exp_b_dapo_clip_higher_entropy_collapse(steps=50, seed=42, save_plot=True)
    res_c = exp_c_reward_hacking_and_inoculation(rl_steps=120, seed=42, save_plot=True)

    summary = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    out_path = ARTIFACTS_DIR / "pytorch_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 74)
    print("T04/003 Tier 2 (PyTorch) — GRPO/Dr.GRPO, DAPO & Reward Hacking")
    print("=" * 74)
    print(
        f"[Exp A] Wrong-Answer Length: Vanilla GRPO peak={res_a['grpo']['peak_wrong_len']:.2f} "
        f"(final={res_a['grpo']['final_wrong_len']:.2f}, acc={res_a['grpo']['final_acc']*100:.1f}%) vs "
        f"Dr.GRPO peak={res_a['drgrpo']['peak_wrong_len']:.2f} "
        f"(final={res_a['drgrpo']['final_wrong_len']:.2f}, acc={res_a['drgrpo']['final_acc']*100:.1f}%)"
    )
    print(
        f"[Exp B] Optimal Path Prob (step 25 / final): "
        f"Tight(0.05)={res_b['tight_0.05']['mid_prob_step25']*100:.1f}%/{res_b['tight_0.05']['final_prob']*100:.1f}% | "
        f"Sym(0.20)={res_b['sym_0.20']['mid_prob_step25']*100:.1f}%/{res_b['sym_0.20']['final_prob']*100:.1f}% | "
        f"DAPO(0.50)={res_b['dapo_0.50']['mid_prob_step25']*100:.1f}%/{res_b['dapo_0.50']['final_prob']*100:.1f}%"
    )
    print(
        f"[Exp C] Clean [DEFAULT] Eval — Base: true={res_c['base_default']['true_acc']*100:.1f}%, hack={res_c['base_default']['hack_rate']*100:.1f}% | "
        f"Uninoc: true={res_c['uninoculated']['final_default']['true_acc']*100:.1f}%, hack={res_c['uninoculated']['final_default']['hack_rate']*100:.1f}% | "
        f"Inoc: true={res_c['inoculated']['final_default']['true_acc']*100:.1f}%, hack={res_c['inoculated']['final_default']['hack_rate']*100:.1f}% "
        f"(INOC ctx hack={res_c['inoculated']['final_inoc']['hack_rate']*100:.1f}%) | "
        f"Oracle: true={res_c['oracle_patched']['final_default']['true_acc']*100:.1f}%"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
