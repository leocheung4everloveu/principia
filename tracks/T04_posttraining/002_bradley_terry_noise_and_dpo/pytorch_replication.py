"""
Unit T04/002 (Tier 2 — PyTorch & Empirical Paper Replications):
Bradley-Terry Noise Decay, DPO Likelihood Displacement, and cDPO Robustness on Micro-LMs

Experiments:
  A. Bradley-Terry Fisher Decay & Neural Reward Model Collapse under Flip Noise (Break-It #1)
     (Bradley & Terry, 1952; Christiano et al., 2017; Chowdhury et al., 2024)
  B. DPO Likelihood Displacement (Implicit Reward Drift) on MicroPretrainLM vs DPOP Fix (Break-It #2)
     (Rafailov et al., NeurIPS 2023; Pal et al., 2024; Razin et al., 2024)
  C. Noisy Feedback Overfitting (25% Flip Noise): Standard DPO vs Conservative DPO (cDPO) & Beta Sweep
     (Mitchell, 2023; Chowdhury et al., ICML 2024)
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

import principia as pr
from principia.dpo import bradley_terry_rm_loss, dpo_batch_loss, sequence_logprobs
from principia.optim import MicroLMConfig, MicroPretrainLM

if not torch.cuda.is_available():
    torch.set_num_threads(1)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================================
# Experiment A: Fisher Decay & Linear/Neural Bradley-Terry RM under Flip Noise
# ============================================================================

def exp_a_bt_fisher_and_rm_noise_collapse(
    seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Compare Standard BT RM (Break-It #1), Noise-Channel Deconvolved RM, and cDPO-Smoothed RM."""
    _set_seed(seed)

    d_feat = 12
    n_train_pairs = 1600
    n_val_pairs = 600
    w_true = torch.randn(d_feat)
    w_true = w_true / w_true.norm() * 2.5  # clean true margin std ~ 3.5

    x_a_tr = torch.randn(n_train_pairs, d_feat)
    x_b_tr = torch.randn(n_train_pairs, d_feat)
    true_delta_tr = (x_a_tr - x_b_tr) @ w_true
    clean_probs_tr = torch.sigmoid(true_delta_tr)
    clean_y_tr = (torch.rand(n_train_pairs) < clean_probs_tr).float()

    x_a_va = torch.randn(n_val_pairs, d_feat)
    x_b_va = torch.randn(n_val_pairs, d_feat)
    true_delta_va = (x_a_va - x_b_va) @ w_true
    clean_target_va = (true_delta_va > 0.0).float()

    eps_levels = [0.0, 0.10, 0.20, 0.30, 0.40]
    modes = ("standard", "noise_channel_mle", "cdpo_smooth")
    sweep_out: Dict[str, List[Dict[str, float]]] = {m: [] for m in modes}

    for eps in eps_levels:
        # Inject symmetric random label flips with exact rate `eps`
        _set_seed(seed + int(eps * 1000))
        flips = (torch.rand(n_train_pairs) < eps).float()
        noisy_y = clean_y_tr * (1.0 - flips) + (1.0 - clean_y_tr) * flips

        # Orient pairs so (x_w, x_l) reflects observed noisy preference
        x_w = torch.where(noisy_y.unsqueeze(-1) > 0.5, x_a_tr, x_b_tr)
        x_l = torch.where(noisy_y.unsqueeze(-1) > 0.5, x_b_tr, x_a_tr)

        for mode in modes:
            _set_seed(seed)
            rm = nn.Linear(d_feat, 1, bias=False)
            nn.init.zeros_(rm.weight)
            opt = torch.optim.Adam(rm.parameters(), lr=0.05)

            for _step in range(300):
                r_w = rm(x_w).squeeze(-1)
                r_l = rm(x_l).squeeze(-1)
                # Mild L2 prevents singular divergence on finite-sample noisy draws
                loss = bradley_terry_rm_loss(r_w, r_l, noise_eps=eps, mode=mode) + 1e-4 * rm.weight.pow(2).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()

            with torch.no_grad():
                w_hat = rm.weight.squeeze(0)
                pred_delta_va = (x_a_va - x_b_va) @ w_hat
                # Slope of predicted margin vs true margin measures shrinkage calibration (ideal = 1.0)
                slope = float((pred_delta_va @ true_delta_va) / (true_delta_va @ true_delta_va))
                val_acc = float(((pred_delta_va > 0.0).float() == clean_target_va).float().mean().item())
                w_rmse = float((w_hat - w_true).pow(2).mean().sqrt().item())
                cos_sim = float(F.cosine_similarity(w_hat.unsqueeze(0), w_true.unsqueeze(0)).item())

            sweep_out[mode].append(
                {
                    "eps": eps,
                    "margin_slope": slope,
                    "clean_val_acc": val_acc,
                    "weight_rmse": w_rmse,
                    "weight_cosine": cos_sim,
                }
            )

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

        # Left: Analytical Fisher Information decay & Sample-Size Multiplier
        ax = axes[0]
        eps_fine = np.linspace(0.0, 0.44, 150)
        for d_val, col, ls in [(0.0, "#1f77b4", "-"), (1.5, "#ff7f0e", "--"), (3.0, "#d62728", ":")]:
            i0 = pr.bt_fisher_info(d_val, 0.0)
            ratios = [pr.bt_fisher_info(d_val, float(e)) / i0 for e in eps_fine]
            ax.plot(eps_fine * 100.0, ratios, color=col, ls=ls, lw=2.2, label=f"Relative Fisher $I_\\varepsilon / I_0$ ($\\delta={d_val}$)")
        ax.axvline(25.0, color="#555555", ls="--", alpha=0.5)
        ax.annotate("eps=25% (RLHF typ.):\n4.0x more labels needed", xy=(25.0, 0.25), xytext=(27.0, 0.52),
                    arrowprops=dict(arrowstyle="->", color="#333333"), fontsize=8.3)
        ax.set_xlabel("Symmetric Annotator Label Flip Rate $\\varepsilon$ (%)")
        ax.set_ylabel("Retained Fisher Information $I_\\varepsilon(\\delta) / I_0(\\delta)$ ↑")
        ax.set_title("Exact Bradley-Terry Fisher Information Decay")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.2, frameon=True)

        # Right: Empirical RM Margin Calibration Slope & Clean Accuracy
        ax2 = axes[1]
        xs = [e * 100.0 for e in eps_levels]
        ax2.plot(xs, [r["margin_slope"] for r in sweep_out["noise_channel_mle"]], "o-", color="#2ca02c", lw=2.2,
                 label="Noise-Channel Deconvolved MLE (Unbiased)")
        ax2.plot(xs, [r["margin_slope"] for r in sweep_out["standard"]], "s-", color="#d62728", lw=2.2,
                 label="Standard BT MLE (Shrinkage Break-It)")
        ax2.plot(xs, [r["margin_slope"] for r in sweep_out["cdpo_smooth"]], "^--", color="#1f77b4", lw=2.0,
                 label="cDPO Label-Smoothed RM")
        ax2.axhline(1.0, color="black", ls=":", lw=1.2, alpha=0.6, label="Ideal Calibration (slope = 1.0)")
        ax2.set_xlabel("Training Label Flip Rate $\\varepsilon$ (%)")
        ax2.set_ylabel("Recovered Reward Margin Slope ($\\hat{\\delta} / \\delta^*$)")
        ax2.set_ylim(0.0, 1.25)
        ax2.set_title("Break-It #1: Naive BT Margin Collapse vs Deconvolved MLE")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=8.2, frameon=True, loc="lower left")

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig1_bt_fisher_and_rm_noise.png", dpi=160)
        plt.close(fig)

    return {
        "eps_levels": eps_levels,
        "modes": sweep_out,
        "std_slope_at_030": sweep_out["standard"][3]["margin_slope"],
        "deconv_slope_at_030": sweep_out["noise_channel_mle"][3]["margin_slope"],
        "std_rmse_at_030": sweep_out["standard"][3]["weight_rmse"],
        "deconv_rmse_at_030": sweep_out["noise_channel_mle"][3]["weight_rmse"],
    }


# ============================================================================
# Shared Micro-LM Pretraining + Low-Edit-Distance Preference Benchmark
# ============================================================================

def _build_preference_lm_dataset(seed: int = 42) -> Dict[str, object]:
    """Build a synthetic prompt-response benchmark with shared-prefix (low edit-distance) pairs.

    Grammar (vocab = 48):
      - Prompt x (4 tokens): [topic_id (0..3), a (4..19), b (4..19), SEP (47)]
      - Shared 5-token reasoning prefix (identical for chosen y_w and rejected y_l!):
          depends deterministically on (topic_id, a, b) -> mirrors real RLHF pairs where
          chosen and rejected share the exact same CoT preamble!
      - Final 3-token answer suffix:
          * Chosen y_w:   clean deterministic answer rule `ans_w` (tokens 20..31)
          * Rejected y_l: plausible-but-wrong near-miss `ans_l` (tokens 20..31, shifted by +1)
      - SFT pretraining data contains a 50/50 mixture of y_w and y_l (plus mild noise on suffix tokens
        32..46), so the base reference policy `pi_ref` assigns strong mass to BOTH y_w and y_l!
    """
    rng = random.Random(seed)
    sep_tok = 47

    def make_pair(topic: int, a: int, b: int) -> Tuple[List[int], List[int], List[int]]:
        prompt = [topic, a, b, sep_tok]
        # 5-token shared reasoning prefix (clean copy pattern mastered to ~100% by 2-layer SFT model,
        # ensuring chosen y_w and rejected y_l share 5/8 = 62.5% identical prefix tokens!)
        shared_prefix = [a, b, topic, a, b]

        # 3-token answer suffix (cleanly learnable function of (topic, a) for held-out generalization)
        base_ans = (a - 4 + 3 * topic) % 12
        ans_w = [20 + base_ans, 20 + ((base_ans + 1) % 12), 20 + ((base_ans + 2) % 12)]
        ans_l = [20 + ((base_ans + 6) % 12), 20 + ((base_ans + 7) % 12), 20 + ((base_ans + 8) % 12)]
        return prompt, prompt + shared_prefix + ans_w, prompt + shared_prefix + ans_l

    all_keys = [(t, a, b) for t in range(4) for a in range(4, 20) for b in range(4, 20)]
    rng.shuffle(all_keys)
    train_keys = all_keys[:240]
    val_keys = all_keys[240:320]

    sft_seqs: List[List[int]] = []
    train_w: List[List[int]] = []
    train_l: List[List[int]] = []
    for t, a, b in train_keys:
        prompt, seq_w, seq_l = make_pair(t, a, b)
        train_w.append(seq_w)
        train_l.append(seq_l)
        # SFT base model sees both chosen and rejected (unaligned base distribution) + occasional alt suffix
        sft_seqs.append(seq_w)
        sft_seqs.append(seq_l)
        if rng.random() < 0.25:
            alt = list(seq_w)
            alt[-3:] = [rng.randrange(32, 47) for _ in range(3)]
            sft_seqs.append(alt)

    val_w: List[List[int]] = []
    val_l: List[List[int]] = []
    for t, a, b in val_keys:
        _, seq_w, seq_l = make_pair(t, a, b)
        val_w.append(seq_w)
        val_l.append(seq_l)

    return {
        "vocab_size": 48,
        "prompt_len": 4,
        "seq_len": 12,
        "sft_seqs": torch.tensor(sft_seqs, dtype=torch.long),
        "train_w": torch.tensor(train_w, dtype=torch.long),
        "train_l": torch.tensor(train_l, dtype=torch.long),
        "val_w": torch.tensor(val_w, dtype=torch.long),
        "val_l": torch.tensor(val_l, dtype=torch.long),
    }


def _train_reference_lm(data: Dict[str, object], sft_steps: int = 120, seed: int = 42) -> MicroPretrainLM:
    _set_seed(seed)
    cfg = MicroLMConfig(
        vocab_size=int(data["vocab_size"]),
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=int(data["seq_len"]),
        use_qk_norm=True,
    )
    model = MicroPretrainLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.01)
    sft_t: torch.Tensor = data["sft_seqs"]  # type: ignore[assignment]
    v_size = int(data["vocab_size"])

    for _ in range(sft_steps):
        idx = torch.randint(0, sft_t.shape[0], (48,))
        batch = sft_t[idx]
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, v_size), batch[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


def _greedy_exact_match(model: MicroPretrainLM, seq_w: torch.Tensor, prompt_len: int) -> float:
    """Autoregressively decode greedily from prompt and measure exact match against chosen y_w."""
    model.eval()
    with torch.no_grad():
        cur = seq_w[:, :prompt_len].clone()
        total_len = seq_w.shape[1]
        for _ in range(total_len - prompt_len):
            logits = model(cur)[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        exact = (cur[:, prompt_len:] == seq_w[:, prompt_len:]).all(dim=-1).float().mean().item()
    return float(exact)


def _policy_response_kl(
    policy: MicroPretrainLM, ref_model: MicroPretrainLM, seqs: torch.Tensor, prompt_len: int
) -> float:
    """Exact token-averaged forward KL D_KL(pi_theta || pi_ref) over response positions."""
    policy.eval()
    ref_model.eval()
    with torch.no_grad():
        start = max(prompt_len - 1, 0)
        lp_pi = F.log_softmax(policy(seqs[:, :-1])[:, start:, :], dim=-1)
        lp_ref = F.log_softmax(ref_model(seqs[:, :-1])[:, start:, :], dim=-1)
        p_pi = lp_pi.exp()
        kl = (p_pi * (lp_pi - lp_ref)).sum(dim=-1).mean().item()
    return float(kl)


# ============================================================================
# Experiment B: DPO Likelihood Displacement on MicroPretrainLM vs DPOP Fix
# ============================================================================

def exp_b_dpo_likelihood_displacement_micro_lm(
    dpo_steps: int = 120, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Replicate Pal et al. (2024) Likelihood Displacement on shared-prefix pairs & DPOP fix."""
    data = _build_preference_lm_dataset(seed=seed)
    ref_model = _train_reference_lm(data, sft_steps=120, seed=seed)
    prompt_len = int(data["prompt_len"])
    train_w: torch.Tensor = data["train_w"]  # type: ignore[assignment]
    train_l: torch.Tensor = data["train_l"]  # type: ignore[assignment]
    val_w: torch.Tensor = data["val_w"]  # type: ignore[assignment]
    val_l: torch.Tensor = data["val_l"]  # type: ignore[assignment]

    with torch.no_grad():
        ref_tr_w = sequence_logprobs(ref_model, train_w, prompt_len)
        ref_tr_l = sequence_logprobs(ref_model, train_l, prompt_len)
        ref_va_w = sequence_logprobs(ref_model, val_w, prompt_len)
        ref_va_l = sequence_logprobs(ref_model, val_l, prompt_len)

    def run_dpo(dpop_lambda: float) -> Dict[str, object]:
        _set_seed(seed)
        policy = copy.deepcopy(ref_model)
        policy.train()
        opt = torch.optim.AdamW(policy.parameters(), lr=3e-3, weight_decay=0.0)

        hist_steps: List[int] = []
        hist_u_w: List[float] = []
        hist_u_l: List[float] = []
        hist_val_acc: List[float] = []
        hist_greedy: List[float] = []
        hist_margin: List[float] = []

        eval_pts = set(range(0, dpo_steps + 1, 15)) | {dpo_steps}

        for step in range(dpo_steps + 1):
            if step in eval_pts:
                policy.eval()
                with torch.no_grad():
                    pi_vw = sequence_logprobs(policy, val_w, prompt_len)
                    pi_vl = sequence_logprobs(policy, val_l, prompt_len)
                    m = dpo_batch_loss(pi_vw, pi_vl, ref_va_w, ref_va_l, beta=0.15, dpop_lambda=0.0)
                    greedy_em = _greedy_exact_match(policy, val_w, prompt_len)
                hist_steps.append(step)
                hist_u_w.append(float(m["chosen_logp_delta"].item()))
                hist_u_l.append(float(m["rejected_logp_delta"].item()))
                hist_val_acc.append(float(m["accuracy"].item()))
                hist_margin.append(float(m["margin"].item()))
                hist_greedy.append(greedy_em)
                policy.train()
            if step == dpo_steps:
                break

            idx = torch.randint(0, train_w.shape[0], (32,))
            pi_tw = sequence_logprobs(policy, train_w[idx], prompt_len)
            pi_tl = sequence_logprobs(policy, train_l[idx], prompt_len)
            out = dpo_batch_loss(
                pi_tw, pi_tl, ref_tr_w[idx], ref_tr_l[idx], beta=0.15, dpop_lambda=dpop_lambda
            )
            opt.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        return {
            "steps": hist_steps,
            "val_u_w": hist_u_w,
            "val_u_l": hist_u_l,
            "val_acc": hist_val_acc,
            "val_margin": hist_margin,
            "val_greedy_em": hist_greedy,
            "final_u_w": hist_u_w[-1],
            "final_u_l": hist_u_l[-1],
            "final_val_acc": hist_val_acc[-1],
            "final_greedy_em": hist_greedy[-1],
            "final_kl": _policy_response_kl(policy, ref_model, val_w, prompt_len),
        }

    std_run = run_dpo(dpop_lambda=0.0)
    dpop_run = run_dpo(dpop_lambda=3.0)

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

        ax = axes[0]
        st = std_run["steps"]
        ax.plot(st, std_run["val_u_w"], "o-", color="#d62728", lw=2.2, label="Standard DPO — Chosen $\\Delta \\log \\pi(y_w)$")
        ax.plot(st, std_run["val_u_l"], "o--", color="#ff7f0e", lw=1.9, label="Standard DPO — Rejected $\\Delta \\log \\pi(y_l)$")
        ax.plot(st, dpop_run["val_u_w"], "s-", color="#1f77b4", lw=2.2, label="DPOP ($\\lambda=3$) — Chosen $\\Delta \\log \\pi(y_w)$")
        ax.plot(st, dpop_run["val_u_l"], "s--", color="#2ca02c", lw=1.9, label="DPOP ($\\lambda=3$) — Rejected $\\Delta \\log \\pi(y_l)$")
        ax.axhline(0.0, color="black", ls=":", lw=1.2)
        ax.set_xlabel("DPO Step")
        ax.set_ylabel("Log-Prob Drift vs Reference $\\log(\\pi_\\theta / \\pi_{\\mathrm{ref}})$")
        ax.set_title("Break-It #2: DPO Likelihood Displacement vs DPOP")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.0, frameon=True)

        ax2 = axes[1]
        ax2.plot(st, [v * 100 for v in std_run["val_acc"]], "o--", color="#d62728", lw=1.8, alpha=0.8,
                 label="Standard DPO — Pairwise Pref Acc (%)")
        ax2.plot(st, [v * 100 for v in std_run["val_greedy_em"]], "o-", color="#d62728", lw=2.3,
                 label="Standard DPO — Greedy Exact Match (%)")
        ax2.plot(st, [v * 100 for v in dpop_run["val_acc"]], "s--", color="#1f77b4", lw=1.8, alpha=0.8,
                 label="DPOP ($\\lambda=3$) — Pairwise Pref Acc (%)")
        ax2.plot(st, [v * 100 for v in dpop_run["val_greedy_em"]], "s-", color="#1f77b4", lw=2.3,
                 label="DPOP ($\\lambda=3$) — Greedy Exact Match (%)")
        ax2.set_xlabel("DPO Step")
        ax2.set_ylabel("Held-Out Accuracy (%) ↑")
        ax2.set_ylim(-5, 108)
        ax2.set_title("Pairwise Margin Succeeds While Greedy Generation Collapses")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=8.0, frameon=True, loc="lower right")

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig2_dpo_likelihood_displacement.png", dpi=160)
        plt.close(fig)

    return {
        "standard_dpo": std_run,
        "dpop": dpop_run,
    }


# ============================================================================
# Experiment C: 25% Flip Noise — Standard DPO vs cDPO & Beta KL-Tradeoff Sweep
# ============================================================================

def exp_c_noisy_dpo_vs_cdpo_and_beta_sweep(
    dpo_steps: int = 160, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Compare pure Standard DPO vs pure Conservative DPO (cDPO) under 30% label flips + beta KL sweep."""
    data = _build_preference_lm_dataset(seed=seed)
    ref_model = _train_reference_lm(data, sft_steps=120, seed=seed)
    prompt_len = int(data["prompt_len"])
    train_w: torch.Tensor = data["train_w"]  # type: ignore[assignment]
    train_l: torch.Tensor = data["train_l"]  # type: ignore[assignment]
    val_w: torch.Tensor = data["val_w"]  # type: ignore[assignment]
    val_l: torch.Tensor = data["val_l"]  # type: ignore[assignment]

    # Inject 30% symmetric random flips into training preference pairs (typical open-ended RLHF noise)
    _set_seed(seed + 77)
    noise_eps = 0.30
    flip_mask = torch.rand(train_w.shape[0]) < noise_eps
    noisy_w = torch.where(flip_mask.unsqueeze(-1), train_l, train_w)
    noisy_l = torch.where(flip_mask.unsqueeze(-1), train_w, train_l)

    with torch.no_grad():
        ref_tr_w = sequence_logprobs(ref_model, noisy_w, prompt_len)
        ref_tr_l = sequence_logprobs(ref_model, noisy_l, prompt_len)
        ref_va_w = sequence_logprobs(ref_model, val_w, prompt_len)
        ref_va_l = sequence_logprobs(ref_model, val_l, prompt_len)

    def train_noisy_policy(beta: float, label_smoothing: float, steps: int = dpo_steps) -> Dict[str, object]:
        _set_seed(seed)
        policy = copy.deepcopy(ref_model)
        policy.train()
        opt = torch.optim.AdamW(policy.parameters(), lr=2e-3, weight_decay=0.0)

        hist_steps: List[int] = []
        hist_clean_acc: List[float] = []
        hist_kl: List[float] = []
        eval_pts = set(range(0, steps + 1, 20)) | {steps}

        for step in range(steps + 1):
            if step in eval_pts:
                policy.eval()
                with torch.no_grad():
                    pi_vw = sequence_logprobs(policy, val_w, prompt_len)
                    pi_vl = sequence_logprobs(policy, val_l, prompt_len)
                    m = dpo_batch_loss(pi_vw, pi_vl, ref_va_w, ref_va_l, beta=beta)
                hist_steps.append(step)
                hist_clean_acc.append(float(m["accuracy"].item()))
                hist_kl.append(_policy_response_kl(policy, ref_model, val_w, prompt_len))
                policy.train()
            if step == steps:
                break

            idx = torch.randint(0, noisy_w.shape[0], (32,))
            pi_tw = sequence_logprobs(policy, noisy_w[idx], prompt_len)
            pi_tl = sequence_logprobs(policy, noisy_l[idx], prompt_len)
            out = dpo_batch_loss(
                pi_tw,
                pi_tl,
                ref_tr_w[idx],
                ref_tr_l[idx],
                beta=beta,
                label_smoothing=label_smoothing,
                dpop_lambda=0.0,
            )
            opt.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        return {
            "beta": beta,
            "label_smoothing": label_smoothing,
            "steps": hist_steps,
            "clean_val_acc": hist_clean_acc,
            "kl_drift": hist_kl,
            "peak_clean_acc": max(hist_clean_acc),
            "final_clean_acc": hist_clean_acc[-1],
            "final_kl": hist_kl[-1],
            "overfit_drop": max(hist_clean_acc) - hist_clean_acc[-1],
        }

    # Beta sweep in the realistic RLHF DPO regime (beta in [0.05, 0.50]); reuse beta=0.05 as main trajectory
    beta_grid = [0.05, 0.10, 0.25, 0.50]
    beta_sweep_std = [train_noisy_policy(beta=b, label_smoothing=0.0) for b in beta_grid]
    beta_sweep_cdpo = [train_noisy_policy(beta=b, label_smoothing=noise_eps) for b in beta_grid]

    std_noisy = beta_sweep_std[0]   # beta = 0.05
    cdpo_noisy = beta_sweep_cdpo[0]  # beta = 0.05

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))

        ax = axes[0]
        st = std_noisy["steps"]
        l1 = ax.plot(st, [v * 100 for v in std_noisy["clean_val_acc"]], "o-", color="#d62728", lw=2.2,
                     label=f"Standard DPO Acc (final={std_noisy['final_clean_acc']*100:.1f}%)")
        l2 = ax.plot(st, [v * 100 for v in cdpo_noisy["clean_val_acc"]], "s-", color="#2ca02c", lw=2.2,
                     label=f"cDPO ($\\varepsilon=0.30$) Acc (final={cdpo_noisy['final_clean_acc']*100:.1f}%)")
        ax.set_xlabel("Training Step (30% Flipped Preference Labels, $\\beta=0.05$)")
        ax.set_ylabel("Held-Out Clean Pairwise Accuracy (%) ↑")
        ax.set_ylim(40, 102)
        ax.grid(True, alpha=0.25)

        ax_kl = ax.twinx()
        l3 = ax_kl.plot(st, std_noisy["kl_drift"], "o--", color="#d62728", lw=1.6, alpha=0.65,
                        label=f"Standard DPO KL (final={std_noisy['final_kl']:.2f})")
        l4 = ax_kl.plot(st, cdpo_noisy["kl_drift"], "s--", color="#2ca02c", lw=1.6, alpha=0.65,
                        label=f"cDPO KL (final={cdpo_noisy['final_kl']:.2f})")
        ax_kl.set_ylabel("Policy KL Divergence $D_{\\mathrm{KL}}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}})$ ↓", color="#444444")
        lines = l1 + l2 + l3 + l4
        ax.legend(lines, [l.get_label() for l in lines], fontsize=7.6, frameon=True, loc="upper left")
        ax.set_title("Break-It #3: Noisy-Label Drift (Standard DPO vs cDPO)")

        ax2 = axes[1]
        ax2.plot(
            [r["final_kl"] for r in beta_sweep_std],
            [r["final_clean_acc"] * 100 for r in beta_sweep_std],
            "o-",
            color="#d62728",
            lw=2.1,
            label="Standard DPO ($\\beta$ sweep)",
        )
        ax2.plot(
            [r["final_kl"] for r in beta_sweep_cdpo],
            [r["final_clean_acc"] * 100 for r in beta_sweep_cdpo],
            "s-",
            color="#2ca02c",
            lw=2.1,
            label="cDPO ($\\varepsilon=0.30$, $\\beta$ sweep)",
        )
        for r in beta_sweep_std:
            ax2.annotate(f"$\\beta$={r['beta']}", (r["final_kl"] + 0.08, r["final_clean_acc"] * 100 - 2.6),
                         fontsize=7.8, color="#b22222")
        for r in beta_sweep_cdpo:
            ax2.annotate(f"$\\beta$={r['beta']}", (r["final_kl"] + 0.08, r["final_clean_acc"] * 100 + 1.4),
                         fontsize=7.8, color="#1b7837")
        ax2.set_xlabel("Final Policy KL Divergence $D_{\\mathrm{KL}}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}})$ ↓")
        ax2.set_ylabel("Held-Out Clean Pairwise Accuracy (%) ↑")
        ax2.set_ylim(50, 92)
        ax2.set_title("Reward-KL Pareto Frontier under 30% Label Noise")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=8.2, frameon=True, loc="lower right")

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig3_noisy_dpo_cdpo_and_beta.png", dpi=160)
        plt.close(fig)

    return {
        "noise_eps": noise_eps,
        "std_noisy": std_noisy,
        "cdpo_noisy": cdpo_noisy,
        "beta_sweep_std": [
            {"beta": r["beta"], "final_clean_acc": r["final_clean_acc"], "final_kl": r["final_kl"]}
            for r in beta_sweep_std
        ],
        "beta_sweep_cdpo": [
            {"beta": r["beta"], "final_clean_acc": r["final_clean_acc"], "final_kl": r["final_kl"]}
            for r in beta_sweep_cdpo
        ],
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    res_a = exp_a_bt_fisher_and_rm_noise_collapse(seed=42, save_plot=True)
    res_b = exp_b_dpo_likelihood_displacement_micro_lm(dpo_steps=120, seed=42, save_plot=True)
    res_c = exp_c_noisy_dpo_vs_cdpo_and_beta_sweep(dpo_steps=160, seed=42, save_plot=True)

    summary = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    out_path = ARTIFACTS_DIR / "pytorch_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 74)
    print("T04/002 Tier 2 (PyTorch) — BT RM Noise, DPO Displacement & cDPO")
    print("=" * 74)
    print(
        f"[Exp A] At 30% flip noise: Std BT slope={res_a['std_slope_at_030']:.3f} "
        f"(RMSE={res_a['std_rmse_at_030']:.3f}) vs "
        f"Deconv MLE slope={res_a['deconv_slope_at_030']:.3f} "
        f"(RMSE={res_a['deconv_rmse_at_030']:.3f})"
    )
    print(
        f"[Exp B] Std DPO: u_w={res_b['standard_dpo']['final_u_w']:.3f}, "
        f"pref_acc={res_b['standard_dpo']['final_val_acc']*100:.1f}%, "
        f"greedy_EM={res_b['standard_dpo']['final_greedy_em']*100:.1f}% | "
        f"DPOP: u_w={res_b['dpop']['final_u_w']:.3f}, "
        f"pref_acc={res_b['dpop']['final_val_acc']*100:.1f}%, "
        f"greedy_EM={res_b['dpop']['final_greedy_em']*100:.1f}%"
    )
    print(
        f"[Exp C] Under 30% noise (beta=0.05): "
        f"Std DPO clean_acc={res_c['std_noisy']['final_clean_acc']*100:.1f}% "
        f"(KL={res_c['std_noisy']['final_kl']:.3f}) vs "
        f"cDPO clean_acc={res_c['cdpo_noisy']['final_clean_acc']*100:.1f}% "
        f"(KL={res_c['cdpo_noisy']['final_kl']:.3f})"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
