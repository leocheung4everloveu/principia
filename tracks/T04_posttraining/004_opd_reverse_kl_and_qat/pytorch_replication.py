"""
Unit T04/004 (Tier 2 — PyTorch & Empirical Paper Replications):
Offline SFT Exposure Bias vs On-Policy Reverse-KL Distillation (OPD) & 4-bit/3-bit STE QAT

Experiments:
  A. Offline SFT & Offline KD Exposure Bias vs On-Policy Reverse-KL Distillation (OPD / GKD)
     on a Self-Correcting Multi-Step Autoregressive Transformer (Ross et al., 2011; Agarwal et al., 2024)
  B. Capacity-Bottlenecked Mode-Covering (Forward KL) vs Mode-Seeking (Reverse KL) Hallucination
     (Gu et al., ICLR 2024 MiniLLM)
  C. 4-bit & 3-bit Quantization: Naive PTQ Collapse vs No-STE Dead-Gradient (Break-It #2)
     vs STE QAT vs STE QAT + Teacher Distillation (Bengio et al., 2013; Jacob et al., 2018)
"""
from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import principia as pr
from principia.optim import MicroLMConfig, MicroPretrainLM
from principia.quant import QuantLinear, replace_linears_with_quant, token_kl_distill_loss

if not torch.cuda.is_available():
    torch.set_num_threads(1)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================================
# Experiment A: Offline SFT Exposure Bias vs On-Policy Reverse-KL Distillation
# ============================================================================

def _sample_self_correcting_batch(
    rng: random.Random,
    batch_size: int,
    horizon: int = 10,
    p_slip: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate `(inputs, teacher_targets)` for a self-correcting Markov trajectory task.

    Vocab (36 tokens):
      - 0..15:  clean on-track states
      - 16..31: off-track error states (corresponding to clean state `s - 16`)
      - 32..35: stride command `m in {1, 2, 3, 4}` (token `31 + m`)
    Rule:
      - Prompt (2 tokens): `[cmd_tok (32..35), s_0 (0..15)]`
      - At every step `t = 0 .. H-1`:
        * True next on-track state is `(prev_state % 16 + stride) % 16`.
        * So if `prev_state` slipped into an error token `16 + k`, the Teacher KNOWS how to
          self-correct directly back onto clean state `(k + stride) % 16`!
    """
    seqs: List[List[int]] = []
    targets: List[List[int]] = []
    for _ in range(batch_size):
        stride = rng.randrange(1, 5)  # 1..4
        s = rng.randrange(0, 16)
        seq = [31 + stride, s]
        tgt = [s]  # target for position 0 (unused in response loss)
        cur = s
        for _t in range(horizon):
            true_next = ((cur % 16) + stride) % 16
            tgt.append(true_next)
            # Optionally inject an off-track slip into the INPUT prefix (training Teacher on recovery!)
            if p_slip > 0.0 and rng.random() < p_slip:
                emitted = 16 + true_next
            else:
                emitted = true_next
            seq.append(emitted)
            cur = emitted
        seqs.append(seq[:-1])   # length = 1 + H
        targets.append(tgt)     # length = 1 + H
    return torch.tensor(seqs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def exp_a_offline_sft_exposure_bias_vs_opd(
    student_steps: int = 150, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Compare Offline SFT, Offline Forward-KL KD, and On-Policy Reverse-KL Distillation (OPD)."""
    _set_seed(seed)
    rng = random.Random(seed)
    vocab_size = 36
    horizon = 10

    # 1. Train a strong 2-layer d=64 Teacher on BOTH clean & perturbed recovery trajectories
    teacher = MicroPretrainLM(
        MicroLMConfig(vocab_size=vocab_size, d_model=64, n_heads=4, n_layers=2, max_seq_len=horizon + 4, use_qk_norm=True)
    )
    t_opt = torch.optim.AdamW(teacher.parameters(), lr=5e-3, weight_decay=0.01)
    for _ in range(220):
        inp, tgt = _sample_self_correcting_batch(rng, batch_size=64, horizon=horizon, p_slip=0.25)
        logits = teacher(inp)
        loss = F.cross_entropy(logits[:, 1:, :].reshape(-1, vocab_size), tgt[:, 1:].reshape(-1))
        t_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        t_opt.step()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Fixed validation prompts (128 prompts)
    val_rng = random.Random(seed + 999)
    val_prompts_list = [[31 + val_rng.randrange(1, 5), val_rng.randrange(0, 16)] for _ in range(128)]
    val_prompts = torch.tensor(val_prompts_list, dtype=torch.long)

    def eval_rollout(model: MicroPretrainLM, inject_slip_step: int = -1) -> Dict[str, object]:
        """Autoregressively roll out `horizon` steps; optionally inject a single off-track slip at `inject_slip_step`."""
        model.eval()
        with torch.no_grad():
            cur = val_prompts.clone()
            strides = cur[:, 0] - 31
            expected = cur[:, 1].clone()
            step_acc: List[float] = []
            exact_traj = torch.ones(cur.shape[0], dtype=torch.bool)

            for t in range(horizon):
                expected = (expected + strides) % 16
                logits = model(cur)[:, -1, :]
                pred = logits.argmax(dim=-1)
                correct = pred == expected
                step_acc.append(float(correct.float().mean().item()))
                exact_traj = exact_traj & correct
                # If perturbation probe active, force step `inject_slip_step` into off-track token `16 + expected`
                if t == inject_slip_step:
                    emitted = 16 + expected
                else:
                    emitted = pred
                cur = torch.cat([cur, emitted.unsqueeze(-1)], dim=1)

            # Recovery accuracy = average accuracy on steps AFTER the slip (t > inject_slip_step)
            post_slip_acc = (
                sum(step_acc[inject_slip_step + 1 :]) / max(len(step_acc[inject_slip_step + 1 :]), 1)
                if inject_slip_step >= 0
                else sum(step_acc) / len(step_acc)
            )
        return {
            "step_error_curve": [1.0 - a for a in step_acc],
            "mean_step_acc": sum(step_acc) / len(step_acc),
            "post_slip_recovery_acc": post_slip_acc,
            "exact_traj_acc": float(exact_traj.float().mean().item()),
        }

    teacher_clean_eval = eval_rollout(teacher, inject_slip_step=-1)
    teacher_slip_eval = eval_rollout(teacher, inject_slip_step=1)

    # 2. Initialize identical compact 1-layer d=32 Student across all 3 distillation regimes
    student_cfg = MicroLMConfig(
        vocab_size=vocab_size, d_model=32, n_heads=4, n_layers=1, max_seq_len=horizon + 4, use_qk_norm=True
    )
    _set_seed(seed + 10)
    base_student = MicroPretrainLM(student_cfg)

    def train_student(method: str) -> Dict[str, object]:
        _set_seed(seed + 20)
        run_rng = random.Random(seed + 20)
        student = copy.deepcopy(base_student)
        opt = torch.optim.AdamW(student.parameters(), lr=6e-3, weight_decay=0.01)

        hist_steps: List[int] = []
        hist_clean_acc: List[float] = []
        hist_slip_rec: List[float] = []
        eval_pts = set(range(0, student_steps + 1, 25)) | {student_steps}

        for step in range(student_steps + 1):
            if step in eval_pts:
                ev_c = eval_rollout(student, inject_slip_step=-1)
                ev_s = eval_rollout(student, inject_slip_step=1)
                hist_steps.append(step)
                hist_clean_acc.append(ev_c["mean_step_acc"])
                hist_slip_rec.append(ev_s["post_slip_recovery_acc"])
            if step == student_steps:
                break

            student.train()
            if method in ("offline_sft", "offline_fkd"):
                # Strictly offline golden trajectories (p_slip = 0.0 -> Student NEVER sees off-track states!)
                inp, tgt = _sample_self_correcting_batch(run_rng, batch_size=48, horizon=horizon, p_slip=0.0)
                s_logits = student(inp)[:, 1:, :]
                if method == "offline_sft":
                    loss = F.cross_entropy(s_logits.reshape(-1, vocab_size), tgt[:, 1:].reshape(-1))
                else:
                    with torch.no_grad():
                        t_logits = teacher(inp)[:, 1:, :]
                    loss = token_kl_distill_loss(s_logits, t_logits, mode="forward_kl")
            elif method == "on_policy_opd":
                # On-Policy Reverse-KL Distillation (Agarwal et al., ICLR 2024 GKD):
                # Roll out trajectories from the Student itself (with mild exploration temperature T=1.25
                # so the Student naturally encounters its own mistakes and off-track prefixes!), then query
                # the frozen Teacher's dense logits on EVERY visited student state and minimize Reverse KL!
                prompts_b = torch.tensor(
                    [[31 + run_rng.randrange(1, 5), run_rng.randrange(0, 16)] for _ in range(48)],
                    dtype=torch.long,
                )
                with torch.no_grad():
                    student.eval()
                    cur = prompts_b.clone()
                    for _t in range(horizon - 1):
                        next_logits = student(cur)[:, -1, :] / 1.25
                        # Small 10% eps-greedy / slip exploration mirrors realistic long-horizon rollout drift
                        probs = F.softmax(next_logits, dim=-1)
                        tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
                        slip_mask = torch.rand(cur.shape[0]) < 0.12
                        tok = torch.where(slip_mask, 16 + (tok % 16), tok)
                        cur = torch.cat([cur, tok.unsqueeze(-1)], dim=1)
                    t_logits = teacher(cur)[:, 1:, :]
                    student.train()

                s_logits = student(cur)[:, 1:, :]
                loss = token_kl_distill_loss(s_logits, t_logits, mode="reverse_kl")
            else:
                raise ValueError(method)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()

        final_clean = eval_rollout(student, inject_slip_step=-1)
        final_slip = eval_rollout(student, inject_slip_step=1)
        return {
            "steps": hist_steps,
            "clean_step_acc_hist": hist_clean_acc,
            "slip_recovery_hist": hist_slip_rec,
            "final_clean": final_clean,
            "final_slip": final_slip,
        }

    sft_res = train_student("offline_sft")
    fkd_res = train_student("offline_fkd")
    opd_res = train_student("on_policy_opd")

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))

        ax = axes[0]
        st = sft_res["steps"]
        ax.plot(st, [v * 100 for v in opd_res["slip_recovery_hist"]], "s-", color="#2ca02c", lw=2.3,
                label=f"On-Policy Reverse-KL OPD (final={opd_res['final_slip']['post_slip_recovery_acc']*100:.1f}%)")
        ax.plot(st, [v * 100 for v in fkd_res["slip_recovery_hist"]], "^--", color="#ff7f0e", lw=2.0,
                label=f"Offline Forward-KL KD (final={fkd_res['final_slip']['post_slip_recovery_acc']*100:.1f}%)")
        ax.plot(st, [v * 100 for v in sft_res["slip_recovery_hist"]], "o-", color="#d62728", lw=2.1,
                label=f"Offline SFT Break-It #1 (final={sft_res['final_slip']['post_slip_recovery_acc']*100:.1f}%)")
        ax.axhline(teacher_slip_eval["post_slip_recovery_acc"] * 100, color="#1f77b4", ls=":", lw=1.8,
                   label=f"2L Teacher Ceiling ({teacher_slip_eval['post_slip_recovery_acc']*100:.1f}%)")
        ax.set_xlabel("Distillation Step")
        ax.set_ylabel("Post-Slip Rollout Recovery Accuracy (%) ↑")
        ax.set_ylim(-5, 108)
        ax.set_title("Break-It #1: Exposure Bias Collapse vs On-Policy OPD")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.0, frameon=True, loc="center right")

        ax2 = axes[1]
        hs = list(range(1, horizon + 1))
        ax2.plot(hs, [e * 100 for e in sft_res["final_slip"]["step_error_curve"]], "o-", color="#d62728", lw=2.2,
                 label="Offline SFT (Compounding Error)")
        ax2.plot(hs, [e * 100 for e in fkd_res["final_slip"]["step_error_curve"]], "^--", color="#ff7f0e", lw=2.0,
                 label="Offline Forward-KL KD")
        ax2.plot(hs, [e * 100 for e in opd_res["final_slip"]["step_error_curve"]], "s-", color="#2ca02c", lw=2.3,
                 label="On-Policy Reverse-KL OPD")
        ax2.axvline(2.0, color="#555555", ls="--", alpha=0.6)
        ax2.text(2.15, 52, "1-token slip\ninjected (t=2)", fontsize=8.0, color="#444444")
        ax2.set_xlabel("Autoregressive Rollout Step $t$")
        ax2.set_ylabel("Per-Step Rollout Error Rate (%) ↓")
        ax2.set_ylim(-3, 105)
        ax2.set_title("Compounding Error After a Single Off-Track Slip")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=8.2, frameon=True, loc="lower right")

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig1_exposure_bias_sft_vs_opd.png", dpi=160)
        plt.close(fig)

    return {
        "teacher_clean": teacher_clean_eval,
        "teacher_slip": teacher_slip_eval,
        "offline_sft": sft_res,
        "offline_fkd": fkd_res,
        "on_policy_opd": opd_res,
    }


# ============================================================================
# Experiment B: Capacity-Bottlenecked Forward KL vs Reverse KL Hallucination
# ============================================================================

def exp_b_mode_covering_vs_mode_seeking_distill(
    seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Compare Forward KL vs Reverse KL on a capacity-bottlenecked student distilling a bimodal teacher."""
    _set_seed(seed)

    # 16 prompts x 24 output tokens: each prompt has 2 disjoint valid modes of 2 tokens each
    # (4 valid tokens total per prompt, 20 invalid "hallucination" tokens per prompt!).
    n_prompts = 16
    n_vocab = 24
    # Construct teacher probability matrix `[16, 24]` with sharp bimodal support
    teacher_probs = torch.full((n_prompts, n_vocab), 1e-4)
    valid_mask = torch.zeros((n_prompts, n_vocab), dtype=torch.bool)
    for i in range(n_prompts):
        # Two well-separated modes per prompt (e.g. Mode A in 0..11, Mode B in 12..23)
        m1 = (i * 2) % 12
        m2 = 12 + ((i * 3 + 5) % 12)
        for tok in (m1, (m1 + 1) % 12, m2, 12 + ((m2 - 12 + 1) % 12)):
            valid_mask[i, tok] = True
            teacher_probs[i, tok] = 0.25
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True)
    teacher_logits = torch.log(teacher_probs)

    # One-hot prompt features
    x_prompts = torch.eye(n_prompts)
    bottlenecks = [2, 4, 8, 16]
    results: Dict[str, List[Dict[str, float]]] = {"forward_kl": [], "reverse_kl": []}

    for d_bot in bottlenecks:
        for mode in ("forward_kl", "reverse_kl"):
            _set_seed(seed + d_bot)
            # Capacity-bottlenecked linear/MLP student (rank limited by d_bot < n_prompts)
            student = nn.Sequential(
                nn.Linear(n_prompts, d_bot, bias=False),
                nn.Tanh(),
                nn.Linear(d_bot, n_vocab),
            )
            opt = torch.optim.Adam(student.parameters(), lr=0.05)
            for _step in range(320):
                s_logits = student(x_prompts)
                loss = token_kl_distill_loss(s_logits, teacher_logits, mode=mode)
                opt.zero_grad()
                loss.backward()
                opt.step()

            with torch.no_grad():
                p_s = F.softmax(student(x_prompts), dim=-1)
                valid_mass = float((p_s * valid_mask.float()).sum(dim=-1).mean().item())
                halluc_mass = 1.0 - valid_mass
                # Greedy Top-1 validity rate
                top1 = p_s.argmax(dim=-1)
                top1_valid = float(valid_mask[torch.arange(n_prompts), top1].float().mean().item())
            results[mode].append(
                {
                    "d_bot": float(d_bot),
                    "valid_mass": valid_mass,
                    "hallucination_mass": halluc_mass,
                    "top1_valid_rate": top1_valid,
                }
            )

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

        # Left: 1D Bimodal Gaussian Teacher vs Forward-KL & Reverse-KL Students
        ax = axes[0]
        xs = np.linspace(-7.0, 7.0, 400)
        p_t = 0.5 * (1.0 / (0.6 * math.sqrt(2 * math.pi))) * np.exp(-0.5 * ((xs + 3.0) / 0.6) ** 2) + \
              0.5 * (1.0 / (0.6 * math.sqrt(2 * math.pi))) * np.exp(-0.5 * ((xs - 3.0) / 0.6) ** 2)
        sig_f = math.sqrt(3.0 ** 2 + 0.6 ** 2)
        q_f = (1.0 / (sig_f * math.sqrt(2 * math.pi))) * np.exp(-0.5 * (xs / sig_f) ** 2)
        q_r = (1.0 / (0.6 * math.sqrt(2 * math.pi))) * np.exp(-0.5 * ((xs - 3.0) / 0.6) ** 2)

        ax.fill_between(xs, p_t, color="#1f77b4", alpha=0.18, label="Bimodal Teacher $P(x)$")
        ax.plot(xs, p_t, color="#1f77b4", lw=2.0)
        ax.plot(xs, q_f, "--", color="#d62728", lw=2.2, label="Forward-KL Student (Mean-Seeking Valley!)")
        ax.plot(xs, q_r, "-", color="#2ca02c", lw=2.2, label="Reverse-KL Student (Mode-Seeking)")
        ax.axvspan(-1.5, 1.5, color="#d62728", alpha=0.08, label="Forbidden Valley ($P \\approx 0$)")
        ax.set_xlabel("Output Space $x$")
        ax.set_ylabel("Density")
        ax.set_title("Forward KL (Mode-Covering) vs Reverse KL (Mode-Seeking)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.8, frameon=True, loc="upper left")

        # Right: Capacity-Bottlenecked Discrete Student Hallucination Mass
        ax2 = axes[1]
        ds = [int(r["d_bot"]) for r in results["forward_kl"]]
        x_idx = np.arange(len(ds))
        w = 0.36
        h_fwd = [r["hallucination_mass"] * 100 for r in results["forward_kl"]]
        h_rev = [r["hallucination_mass"] * 100 for r in results["reverse_kl"]]
        b1 = ax2.bar(x_idx - w / 2, h_fwd, w, color="#d62728", alpha=0.86, label="Forward KL $D_{\\mathrm{KL}}(P_T \\| Q_S)$")
        b2 = ax2.bar(x_idx + w / 2, h_rev, w, color="#2ca02c", alpha=0.88, label="Reverse KL $D_{\\mathrm{KL}}(Q_S \\| P_T)$")
        for bars in (b1, b2):
            for b in bars:
                hv = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2, hv + 1.0, f"{hv:.1f}%", ha="center", va="bottom", fontsize=8.0)
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels([f"d={d}" for d in ds])
        ax2.set_xlabel("Student Bottleneck Capacity $d_{\\mathrm{bot}}$")
        ax2.set_ylabel("Out-of-Support Hallucination Mass (%) ↓")
        ax2.set_ylim(0, max(h_fwd) + 14)
        ax2.set_title("Capacity-Bottlenecked Student: Reverse KL Slashes Hallucinations")
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(fontsize=8.2, frameon=True)

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig2_forward_vs_reverse_kl_modes.png", dpi=160)
        plt.close(fig)

    return {
        "bottlenecks": bottlenecks,
        "forward_kl": results["forward_kl"],
        "reverse_kl": results["reverse_kl"],
    }


# ============================================================================
# Experiment C: 4-bit / 3-bit PTQ Collapse vs No-STE Break-It vs STE QAT + KD
# ============================================================================

def exp_c_int4_ptq_vs_ste_qat_and_kd(
    qat_steps: int = 100, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Compare Naive PTQ, No-STE QAT (Break-It #2), STE QAT (CE), and STE QAT + Reverse-KL KD."""
    _set_seed(seed)
    rng = random.Random(seed)
    vocab_size = 48
    seq_len = 16

    # Build clean structured sequence dataset (p_rule = 0.94 -> crisp converged FP32 PPL ~ 1.7)
    def sample_lm_seqs(n: int, r: random.Random) -> torch.Tensor:
        out: List[List[int]] = []
        for _ in range(n):
            stride = r.randrange(1, 5)
            tok = r.randrange(4, 44)
            seq = [stride - 1, tok]
            for _t in range(seq_len - 2):
                if r.random() < 0.94:
                    tok = 4 + ((tok - 4 + stride) % 40)
                else:
                    tok = r.randrange(4, 44)
                seq.append(tok)
            out.append(seq)
        return torch.tensor(out, dtype=torch.long)

    train_t = sample_lm_seqs(1200, rng)
    val_t = sample_lm_seqs(200, random.Random(seed + 555))

    # 1. Converge FP32 Teacher/Base MicroPretrainLM cleanly (240 steps with cosine annealing)
    cfg = MicroLMConfig(vocab_size=vocab_size, d_model=64, n_heads=4, n_layers=2, max_seq_len=seq_len, use_qk_norm=True)
    fp32_model = MicroPretrainLM(cfg)
    opt_fp = torch.optim.AdamW(fp32_model.parameters(), lr=5e-3, weight_decay=0.01)
    sched_fp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fp, T_max=240, eta_min=2e-4)
    for _ in range(240):
        idx = torch.randint(0, train_t.shape[0], (48,))
        b = train_t[idx]
        logits = fp32_model(b[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), b[:, 1:].reshape(-1))
        opt_fp.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fp32_model.parameters(), 1.0)
        opt_fp.step()
        sched_fp.step()

    def eval_nll_ppl(model: nn.Module) -> Tuple[float, float]:
        model.eval()
        with torch.no_grad():
            logits = model(val_t[:, :-1])
            nll = float(F.cross_entropy(logits.reshape(-1, vocab_size), val_t[:, 1:].reshape(-1)).item())
        return nll, math.exp(nll)

    fp32_before_nll, _ = eval_nll_ppl(fp32_model)

    # Apply exact function-preserving SmoothQuant/LLM.int8() diagonal channel scaling inside the MLP
    # (in `w2(silu(w1(x)) * w3(x))`, multiplying rows of `w3` by `alpha` and dividing columns of `w2`
    # by `alpha` preserves the FP32 network output to machine precision while creating realistic LLM
    # 10x heavy-tailed outlier channels that break naive per-tensor INT4 PTQ!).
    with torch.no_grad():
        for blk in fp32_model.blocks:
            blk.w_up.weight[:2, :] *= 10.0
            blk.w_down.weight[:, :2] /= 10.0

    fp32_model.eval()
    for p in fp32_model.parameters():
        p.requires_grad_(False)

    fp32_nll, fp32_ppl = eval_nll_ppl(fp32_model)
    fp32_invariance_err = abs(fp32_nll - fp32_before_nll)

    def run_quant_regime(bits: int, group_size: Optional[int], mode: str) -> Dict[str, object]:
        """Modes: 'ptq', 'noste_qat', 'ste_qat_ce', 'ste_qat_kd'.
        Updates ONLY quantized Transformer block weights (`QuantLinear`) so STE vs dead-round()
        is isolated with zero confounding drift from un-quantized embeddings or lm_head.
        """
        _set_seed(seed + 100)
        q_model = copy.deepcopy(fp32_model)
        use_ste = mode != "noste_qat"
        replace_linears_with_quant(q_model, bits=bits, group_size=group_size, use_ste=use_ste, skip_names=("lm_head",))

        # Freeze non-QuantLinear layers (embed, norms, lm_head) to isolate QAT strictly to QuantLinear weights
        quant_params: List[nn.Parameter] = []
        for p in q_model.parameters():
            p.requires_grad_(False)
        for m in q_model.modules():
            if isinstance(m, QuantLinear):
                m.weight.requires_grad_(True)
                quant_params.append(m.weight)
                if m.bias is not None:
                    m.bias.requires_grad_(True)
                    quant_params.append(m.bias)

        nll0, ppl0 = eval_nll_ppl(q_model)
        if mode == "ptq":
            return {"init_nll": nll0, "final_nll": nll0, "final_ppl": ppl0, "quant_grad_norm": 0.0, "steps": [0], "ppl_hist": [ppl0]}

        opt = torch.optim.AdamW(quant_params, lr=4e-3, weight_decay=0.0)
        hist_steps: List[int] = []
        hist_ppl: List[float] = []
        eval_pts = set(range(0, qat_steps + 1, 20)) | {qat_steps}
        quant_grad_norms: List[float] = []

        for step in range(qat_steps + 1):
            if step in eval_pts:
                _n, pp = eval_nll_ppl(q_model)
                hist_steps.append(step)
                hist_ppl.append(pp)
            if step == qat_steps:
                break

            q_model.train()
            idx = torch.randint(0, train_t.shape[0], (48,))
            b = train_t[idx]
            s_logits = q_model(b[:, :-1])
            if mode in ("noste_qat", "ste_qat_ce"):
                loss = F.cross_entropy(s_logits.reshape(-1, vocab_size), b[:, 1:].reshape(-1))
            elif mode == "ste_qat_kd":
                # Modern Frontier QAT + Reverse-KL Teacher Distillation (Gemma-3 / Llama-4 style)
                with torch.no_grad():
                    t_logits = fp32_model(b[:, :-1])
                ce = F.cross_entropy(s_logits.reshape(-1, vocab_size), b[:, 1:].reshape(-1))
                kd = token_kl_distill_loss(s_logits, t_logits, mode="reverse_kl")
                loss = 0.25 * ce + 0.75 * kd
            else:
                raise ValueError(mode)

            opt.zero_grad()
            loss.backward()

            q_gn = 0.0
            for m in q_model.modules():
                if isinstance(m, QuantLinear) and m.weight.grad is not None:
                    q_gn += float(m.weight.grad.norm().item())
            quant_grad_norms.append(q_gn)

            torch.nn.utils.clip_grad_norm_(quant_params, 1.0)
            opt.step()

        final_nll, final_ppl = eval_nll_ppl(q_model)
        return {
            "init_nll": nll0,
            "final_nll": final_nll,
            "final_ppl": final_ppl,
            "quant_grad_norm": sum(quant_grad_norms) / max(len(quant_grad_norms), 1),
            "steps": hist_steps,
            "ppl_hist": hist_ppl,
        }

    tiers = [
        ("int4_g16", 4, 16, "INT4\n(Group-16)"),
        ("int4_pt", 4, None, "INT4\n(Per-Tensor)"),
        ("int3_pt", 3, None, "INT3\n(Per-Tensor)"),
        ("int2_g16", 2, 16, "INT2\n(Group-16)"),
    ]

    summary_tiers: Dict[str, Dict[str, Dict[str, object]]] = {}
    for key, bits, gsize, _lbl in tiers:
        summary_tiers[key] = {
            "ptq": run_quant_regime(bits, gsize, "ptq"),
            "noste_qat": run_quant_regime(bits, gsize, "noste_qat"),
            "ste_qat_ce": run_quant_regime(bits, gsize, "ste_qat_ce"),
            "ste_qat_kd": run_quant_regime(bits, gsize, "ste_qat_kd"),
        }

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))

        ax = axes[0]
        x = np.arange(len(tiers))
        w = 0.20
        m_specs = [
            ("ptq", "Naive PTQ", "#7f7f7f"),
            ("noste_qat", "No-STE QAT (Break-It #2)", "#d62728"),
            ("ste_qat_ce", "STE QAT (CE)", "#1f77b4"),
            ("ste_qat_kd", "STE QAT + Teacher RKL", "#2ca02c"),
        ]
        max_bar = 0.0
        for idx_m, (mk, ml, col) in enumerate(m_specs):
            vals = [float(summary_tiers[k][mk]["final_ppl"]) for k, _, _, _ in tiers]
            max_bar = max(max_bar, max(vals))
            offset = (idx_m - 1.5) * w
            bars = ax.bar(x + offset, vals, w, color=col, alpha=0.88, label=ml)
            for b in bars:
                hv = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, hv + max_bar * 0.015, f"{hv:.2f}", ha="center", va="bottom", fontsize=6.8)
        ax.axhline(fp32_ppl, color="black", ls="--", lw=1.4, label=f"FP32 Baseline ({fp32_ppl:.2f})")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, _, lbl in tiers], fontsize=8.4)
        ax.set_ylim(0.0, max_bar * 1.24)
        ax.set_ylabel("Held-Out Validation Perplexity ↓")
        ax.set_title("PTQ Collapse vs No-STE Break-It vs STE QAT (+ RKL)")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=7.6, frameon=True, loc="upper left")

        ax2 = axes[1]
        t_int2 = summary_tiers["int2_g16"]
        st = t_int2["ste_qat_ce"]["steps"]
        ax2.plot(st, t_int2["noste_qat"]["ppl_hist"], "o--", color="#d62728", lw=2.2,
                 label=f"No-STE QAT (Quant grad=0.00, final={t_int2['noste_qat']['final_ppl']:.2f})")
        ax2.plot(st, t_int2["ste_qat_ce"]["ppl_hist"], "s-", color="#1f77b4", lw=2.2,
                 label=f"STE QAT (CE, final={t_int2['ste_qat_ce']['final_ppl']:.2f})")
        ax2.plot(st, t_int2["ste_qat_kd"]["ppl_hist"], "^-", color="#2ca02c", lw=2.3,
                 label=f"STE QAT + Reverse-KL KD (final={t_int2['ste_qat_kd']['final_ppl']:.2f})")
        ax2.axhline(fp32_ppl, color="black", ls=":", lw=1.5, label=f"FP32 Teacher Floor ({fp32_ppl:.2f})")
        ax2.set_xlabel("QAT Fine-Tuning Step (INT2 Ternary Group-16)")
        ax2.set_ylabel("Held-Out Validation Perplexity ↓")
        ax2.set_title("INT2 Recovery Trajectory: Dead round() vs STE Bypass")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=7.8, frameon=True, loc="center right")

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig3_int4_ptq_vs_ste_qat.png", dpi=160)
        plt.close(fig)

    return {
        "fp32_nll": fp32_nll,
        "fp32_ppl": fp32_ppl,
        "fp32_outlier_scale_invariance_err": fp32_invariance_err,
        "tiers": summary_tiers,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    res_a = exp_a_offline_sft_exposure_bias_vs_opd(student_steps=150, seed=42, save_plot=True)
    res_b = exp_b_mode_covering_vs_mode_seeking_distill(seed=42, save_plot=True)
    res_c = exp_c_int4_ptq_vs_ste_qat_and_kd(qat_steps=100, seed=42, save_plot=True)

    summary = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    out_path = ARTIFACTS_DIR / "pytorch_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 74)
    print("T04/004 Tier 2 (PyTorch) — Exposure Bias OPD, Reverse KL & STE QAT")
    print("=" * 74)
    print(
        f"[Exp A] Post-Slip Rollout Recovery: Teacher={res_a['teacher_slip']['post_slip_recovery_acc']*100:.1f}% | "
        f"Offline SFT={res_a['offline_sft']['final_slip']['post_slip_recovery_acc']*100:.1f}% | "
        f"Offline FKD={res_a['offline_fkd']['final_slip']['post_slip_recovery_acc']*100:.1f}% | "
        f"On-Policy OPD={res_a['on_policy_opd']['final_slip']['post_slip_recovery_acc']*100:.1f}%"
    )
    print(
        f"[Exp B] Bottleneck d=2 Hallucination Mass: Forward-KL={res_b['forward_kl'][0]['hallucination_mass']*100:.1f}% "
        f"vs Reverse-KL={res_b['reverse_kl'][0]['hallucination_mass']*100:.1f}% | "
        f"d=4: Fwd={res_b['forward_kl'][1]['hallucination_mass']*100:.1f}% vs Rev={res_b['reverse_kl'][1]['hallucination_mass']*100:.1f}%"
    )
    i2 = res_c["tiers"]["int2_g16"]
    i4 = res_c["tiers"]["int4_pt"]
    print(
        f"[Exp C] FP32 PPL={res_c['fp32_ppl']:.2f} (scale_inv_err={res_c['fp32_outlier_scale_invariance_err']:.2e}) | "
        f"INT4-PT: PTQ={i4['ptq']['final_ppl']:.2f}, NoSTE={i4['noste_qat']['final_ppl']:.2f}, "
        f"STE-CE={i4['ste_qat_ce']['final_ppl']:.2f}, STE-KD={i4['ste_qat_kd']['final_ppl']:.2f} | "
        f"INT2-G16: PTQ={i2['ptq']['final_ppl']:.2f}, NoSTE={i2['noste_qat']['final_ppl']:.2f} (qgrad={i2['noste_qat']['quant_grad_norm']:.2e}), "
        f"STE-CE={i2['ste_qat_ce']['final_ppl']:.2f}, STE-KD={i2['ste_qat_kd']['final_ppl']:.2f}"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
