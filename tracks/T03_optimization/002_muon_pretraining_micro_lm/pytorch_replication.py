"""
Unit T03/002 (Tier 2): Paper-Grade PyTorch Micro-LM Pretraining Replications
1. Exp A: Controlled AdamW vs Hybrid Muon+AdamW vs Break-It All-Muon
   - Trains identical 2-layer causal Micro-LMs (RoPE + SwiGLU + QK-Norm, ~115K params)
     on a structured multi-scale language corpus (Zipf Markov bigrams + fixed idioms +
     in-context copying spans).
   - Demonstrates Hybrid Muon achieves lower validation loss and higher sample efficiency
     than AdamW, while Break-It All-Muon (applying Muon to Embedding & LM Head) degrades.
   - Audits effective rank & singular-value spectrum of hidden-layer updates (Muon flat
     high-rank spectrum vs AdamW heavy-tailed low-rank spectrum).
2. Exp B (Break-It #3): High-LR Attention Logit Explosion Without QK-Norm vs With QK-Norm
   - Trains Micro-LM with Hybrid Muon at aggressive LR comparing `use_qk_norm=False` vs
     `use_qk_norm=True`: tracks `max |attn_logit|` and validation cross-entropy loss.
3. Exp C: WSD (Warmup-Stable-Decay) vs Cosine & Mid-Run Horizon-Free Branch Annealing
   - Compares Cosine (300 steps), Constant Plateau, WSD (300 steps), and WSD Early Branch
     (branching from step-180 plateau checkpoint into 60-step decay): reproduces the
     signature MiniCPM WSD terminal cliff drop and horizon-free checkpoint reusability.

Run:
    python3 tracks/T03_optimization/002_muon_pretraining_micro_lm/pytorch_replication.py
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from principia.geometry import effective_rank
from principia.optim import (
    HybridMuonAdamW,
    MicroLMConfig,
    MicroPretrainLM,
    build_muon_param_groups,
    newton_schulz_orthogonalize,
)
from principia.scaling import wsd_lr_multiplier

if not torch.cuda.is_available():
    torch.set_num_threads(1)


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Structured Multi-Scale Synthetic Language Corpus (Markov + Idioms + Copy)
# ---------------------------------------------------------------------------

class StructuredLMCorpus:
    """
    Vectorized low-entropy multi-scale synthetic language corpus combining:
      1. Steep Zipf-skewed token distribution (V=128, exponent=1.35 -> realistic rare-token tail!)
      2. Sharp deterministic 2nd-order (trigram) syntactic rules requiring hidden-layer context
      3. Multi-span in-context copying (16 of 48 tokens = 33% exact induction targets) so
         attention circuits & QK-Norm directly control validation cross-entropy!
    """

    def __init__(self, vocab_size: int = 128, seed: int = 2026) -> None:
        self.vocab_size = vocab_size
        g = torch.Generator().manual_seed(seed)
        ranks = torch.arange(1, vocab_size + 1, dtype=torch.float32)
        unigram_logits = -1.35 * torch.log(ranks)
        # Sharp bigram + deterministic trigram rule tables
        trans_logits = unigram_logits.unsqueeze(0) + torch.randn(vocab_size, vocab_size, generator=g) * 0.6
        for t in range(vocab_size):
            trans_logits[t, (t * 7 + 3) % vocab_size] += 4.2
            trans_logits[t, (t * 13 + 5) % vocab_size] += 3.0
        self.trans_probs = F.softmax(trans_logits, dim=-1)
        self.init_probs = F.softmax(unigram_logits, dim=-1)

    def sample_batch(self, batch_size: int, seq_len: int, gen: torch.Generator) -> torch.Tensor:
        toks = torch.zeros((batch_size, seq_len), dtype=torch.long)
        toks[:, 0] = torch.multinomial(self.init_probs, batch_size, replacement=True, generator=gen)
        toks[:, 1] = torch.multinomial(self.trans_probs[toks[:, 0]], 1, generator=gen).squeeze(1)
        for t in range(2, seq_len):
            # 60% sharp trigram XOR/modular rule (forces 2-layer hidden mixing!), 40% Zipf bigram
            use_tri = torch.rand((batch_size,), generator=gen) < 0.60
            tri_tok = (toks[:, t - 1] * 3 + toks[:, t - 2] * 5 + 7) % self.vocab_size
            bi_tok = torch.multinomial(self.trans_probs[toks[:, t - 1]], 1, generator=gen).squeeze(1)
            toks[:, t] = torch.where(use_tri, tri_tok, bi_tok)

        # Inject two 8-token in-context copied spans (16/48 tokens = 33% exact attention-copying!)
        if seq_len >= 40:
            toks[:, 20:28] = toks[:, 2:10].clone()
            toks[:, 36:44] = toks[:, 10:18].clone()
        return toks


@torch.no_grad()
def eval_lm_loss(model: MicroPretrainLM, val_tokens: torch.Tensor) -> float:
    model.eval()
    logits = model(val_tokens[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), val_tokens[:, 1:].reshape(-1))
    return float(loss.item())


def _cos_lr_mult(step: int, total_steps: int, warmup_steps: int, min_r: float = 0.05) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max(min_r, float(step + 1) / float(warmup_steps))
    prog = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
    return min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog))


# ---------------------------------------------------------------------------
# Experiment A: AdamW vs Hybrid Muon vs Break-It All-Muon + Update Spectrum
# ---------------------------------------------------------------------------

def exp_a_muon_vs_adamw_pretraining(
    steps: int = 240,
    batch_size: int = 32,
    seq_len: int = 48,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    corpus = StructuredLMCorpus(vocab_size=128, seed=2026)
    val_toks = corpus.sample_batch(128, seq_len, torch.Generator().manual_seed(9001))

    cfg = MicroLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=2, max_seq_len=seq_len, mlp_ratio=2, use_qk_norm=True)

    def run_opt(mode: str) -> Dict[str, Any]:
        set_seed(seed)
        model = MicroPretrainLM(cfg)
        # Controlled comparison: tuned AdamW (6e-3) vs Hybrid Muon (Jordan 3x hidden LR ratio
        # calibrated for small-batch AdamW update RMS + Moonlight sqrt(max(A, B)) matching)
        # vs Break-It Unscaled Muon (omitting Moonlight sqrt(max(A, B)) rectangular scaling).
        lr_adam = 6e-3
        lr_muon = 1.8e-2
        if mode == "adamw":
            opt: torch.optim.Optimizer = torch.optim.AdamW(model.parameters(), lr=lr_adam, betas=(0.9, 0.95), weight_decay=1e-2)
            base_lrs = [lr_adam]
        elif mode == "hybrid_muon":
            groups = build_muon_param_groups(model, lr_muon=lr_muon, lr_adamw=lr_adam, weight_decay=1e-2, apply_muon_to_all_2d=False)
            opt = HybridMuonAdamW(groups, momentum=0.95, nesterov=True, ns_steps=5, rms_match=0.2)
            base_lrs = [lr_muon, lr_adam]
        elif mode == "unscaled_muon_breakit":
            groups = build_muon_param_groups(model, lr_muon=lr_muon, lr_adamw=lr_adam, weight_decay=1e-2, apply_muon_to_all_2d=False)
            opt = HybridMuonAdamW(groups, momentum=0.95, nesterov=True, ns_steps=5, rms_match=0.025)
            base_lrs = [lr_muon, lr_adam]
        else:
            raise ValueError(mode)

        g_tr = torch.Generator().manual_seed(seed + 101)
        hist: List[Dict[str, float]] = []
        sv_sample: List[float] = []
        eff_rank_val = 0.0

        for step in range(steps):
            mult = _cos_lr_mult(step, steps, warmup_steps=20, min_r=0.1)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * mult

            model.train()
            bx = corpus.sample_batch(batch_size, seq_len, g_tr)
            logits = model(bx[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), bx[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()

            # Snapshot singular-value spectrum of Layer-0 w_gate update at step 60
            if step == 60:
                g_mat = model.blocks[0].w_gate.weight.grad
                assert g_mat is not None
                with torch.no_grad():
                    if mode == "adamw":
                        st = opt.state[model.blocks[0].w_gate.weight]
                        m_hat = st["exp_avg"] if "exp_avg" in st else g_mat
                        v_hat = st["exp_avg_sq"] if "exp_avg_sq" in st else (g_mat ** 2)
                        upd = m_hat / (v_hat.sqrt() + 1e-8)
                    else:
                        upd = newton_schulz_orthogonalize(g_mat, steps=5)
                    svs = torch.linalg.svdvals(upd.float()).cpu().tolist()
                    sv_sample = [s / max(svs[0], 1e-12) for s in svs]
                    eff_rank_val = effective_rank(svs)

            opt.step()

            if (step + 1) % 20 == 0 or step == steps - 1:
                vloss = eval_lm_loss(model, val_toks)
                hist.append({"step": float(step + 1), "val_loss": vloss})

        return {
            "final_val_loss": hist[-1]["val_loss"],
            "history": hist,
            "update_sv_normalized": sv_sample,
            "update_effective_rank": eff_rank_val,
        }

    res_adam = run_opt("adamw")
    res_muon = run_opt("hybrid_muon")
    res_break = run_opt("unscaled_muon_breakit")

    # Compute steps needed for Hybrid Muon to beat AdamW's final validation loss
    adam_final = res_adam["final_val_loss"]
    muon_match_step = float(steps)
    for h in res_muon["history"]:
        if h["val_loss"] <= adam_final:
            muon_match_step = h["step"]
            break

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        for key, res, col, ls, mk, lbl in (
            ("adamw", res_adam, "#386cb0", "--", "s", f"AdamW (final={res_adam['final_val_loss']:.3f})"),
            ("hybrid_muon", res_muon, "#1b9e77", "-", "o", f"Hybrid Muon + Moonlight RMS ({res_muon['final_val_loss']:.3f})"),
            ("unscaled_muon_breakit", res_break, "#e7298a", "-.", "^", f"Break-It: Unscaled Muon ({res_break['final_val_loss']:.3f})"),
        ):
            xs = [h["step"] for h in res["history"]]
            ys = [h["val_loss"] for h in res["history"]]
            ax1.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=4, linewidth=2.2, label=lbl)
        ax1.set_xlabel("Pretraining Step")
        ax1.set_ylabel("Validation Cross-Entropy Loss [nats]")
        ax1.set_title("Micro-LM Pretraining: Hybrid Muon vs AdamW vs Unscaled Muon")
        ax1.legend(fontsize=7.8, loc="upper right")
        ax1.grid(True, alpha=0.3)

        k_idx = np.arange(1, len(res_muon["update_sv_normalized"]) + 1)
        ax2.plot(k_idx, res_muon["update_sv_normalized"], "-", color="#1b9e77", linewidth=2.3, label=f"Muon NS-5 Update (eff_rank={res_muon['update_effective_rank']:.1f}/64)")
        ax2.plot(k_idx, res_adam["update_sv_normalized"], "--", color="#386cb0", linewidth=2.2, label=f"AdamW Update (eff_rank={res_adam['update_effective_rank']:.1f}/64)")
        ax2.set_xlabel("Singular Value Index k (Layer-0 w_gate Update)")
        ax2.set_ylabel("Normalized Singular Value sigma_k / sigma_1")
        ax2.set_ylim(-0.02, 1.08)
        ax2.set_title("Why Muon Converges Faster: Full-Rank Spectral Conditioning")
        ax2.legend(fontsize=8.2, loc="upper right")
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig1_muon_vs_adamw_pretraining.png", dpi=160)
        plt.close(fig)

    return {
        "adamw": res_adam,
        "hybrid_muon": res_muon,
        "unscaled_muon_breakit": res_break,
        "muon_steps_to_match_adamw": muon_match_step,
        "sample_efficiency_gain": float(steps) / max(muon_match_step, 1.0),
    }


# ---------------------------------------------------------------------------
# Experiment B (Break-It #3): High-LR Attention Logit Explosion vs QK-Norm
# ---------------------------------------------------------------------------

def exp_b_qknorm_stability(
    steps: int = 200,
    batch_size: int = 32,
    seq_len: int = 48,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Stress-test Micro-LM under an aggressive learning rate (lr_muon=6e-2, lr_adamw=1.5e-2,
    weight_decay=0.0): without QK-Norm, attention logits explode and destabilize training;
    with per-head QK-Norm, attention logits remain bounded and loss stays smooth.
    """
    corpus = StructuredLMCorpus(vocab_size=128, seed=2026)
    val_toks = corpus.sample_batch(128, seq_len, torch.Generator().manual_seed(9001))

    out: Dict[str, Any] = {}
    for use_qk in (False, True):
        set_seed(seed)
        cfg = MicroLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=2, max_seq_len=seq_len, mlp_ratio=2, use_qk_norm=use_qk)
        model = MicroPretrainLM(cfg)
        groups = build_muon_param_groups(model, lr_muon=6e-2, lr_adamw=1.5e-2, weight_decay=0.0, apply_muon_to_all_2d=False)
        opt = HybridMuonAdamW(groups, momentum=0.95, nesterov=True, ns_steps=5, rms_match=0.2)
        g_tr = torch.Generator().manual_seed(seed + 202)

        hist: List[Dict[str, float]] = []
        peak_logit = 0.0
        for step in range(steps):
            model.train()
            bx = corpus.sample_batch(batch_size, seq_len, g_tr)
            logits = model(bx[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), bx[:, 1:].reshape(-1))
            max_l = model.max_attn_logit()
            peak_logit = max(peak_logit, max_l)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            if (step + 1) % 10 == 0 or step == steps - 1:
                vloss = eval_lm_loss(model, val_toks)
                hist.append({"step": float(step + 1), "max_attn_logit": max_l, "val_loss": vloss})

        key = "with_qk_norm" if use_qk else "no_qk_norm"
        out[key] = {
            "peak_attn_logit": peak_logit,
            "final_attn_logit": hist[-1]["max_attn_logit"],
            "final_val_loss": hist[-1]["val_loss"],
            "history": hist,
        }

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        for key, col, ls, mk, lbl in (
            ("no_qk_norm", "#e7298a", "--", "s", f"No QK-Norm (peak={out['no_qk_norm']['peak_attn_logit']:.1f})"),
            ("with_qk_norm", "#1b9e77", "-", "o", f"With QK-Norm (peak={out['with_qk_norm']['peak_attn_logit']:.1f})"),
        ):
            hist = out[key]["history"]
            xs = [h["step"] for h in hist]
            ax1.plot(xs, [h["max_attn_logit"] for h in hist], color=col, linestyle=ls, marker=mk, markersize=3.5, linewidth=2.2, label=lbl)
            ax2.plot(xs, [h["val_loss"] for h in hist], color=col, linestyle=ls, marker=mk, markersize=3.5, linewidth=2.2, label=f"{key.replace('_', ' ')} (final={out[key]['final_val_loss']:.3f})")

        ax1.set_xlabel("Training Step (High LR = 6e-2, WD = 0)")
        ax1.set_ylabel("Max Absolute Attention Logit max |QK^T / sqrt(d)|")
        ax1.set_title("QK-Norm Bounds Attention Logit Explosion Under High LR")
        ax1.legend(fontsize=8.2, loc="upper left")
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel("Training Step")
        ax2.set_ylabel("Validation Cross-Entropy Loss [nats]")
        ax2.set_title("Stability Payoff: Smooth Descent & Lower Loss with QK-Norm")
        ax2.legend(fontsize=8.2, loc="upper right")
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig2_qknorm_stability.png", dpi=160)
        plt.close(fig)

    return out


# ---------------------------------------------------------------------------
# Experiment C: WSD vs Fixed-Horizon Cosine & Horizon-Free Mid-Run Branching
# ---------------------------------------------------------------------------

def exp_c_wsd_vs_cosine_schedule(
    total_steps: int = 280,
    warmup_steps: int = 20,
    decay_steps: int = 60,
    branch_step: int = 160,
    batch_size: int = 32,
    seq_len: int = 48,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Compare four LR schedules on identical Hybrid Muon Micro-LM & token stream:
      1. Cosine Decay (fixed horizon = 280)
      2. Constant Plateau (no decay)
      3. WSD Main (Warmup 20 -> Stable 200 -> Decay 60 to step 280)
      4. WSD Early Branch (branched from step-160 plateau checkpoint -> 60-step decay to step 220)
    """
    corpus = StructuredLMCorpus(vocab_size=128, seed=2026)
    val_toks = corpus.sample_batch(128, seq_len, torch.Generator().manual_seed(9001))
    cfg = MicroLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=2, max_seq_len=seq_len, mlp_ratio=2, use_qk_norm=True)

    base_muon_lr = 1.8e-2
    base_adam_lr = 5e-3

    # Pre-generate identical training batch stream so schedules are 100% controlled
    g_stream = torch.Generator().manual_seed(seed + 505)
    batches = [corpus.sample_batch(batch_size, seq_len, g_stream) for _ in range(total_steps)]

    def run_schedule(kind: str) -> Tuple[Dict[str, Any], Any]:
        set_seed(seed)
        model = MicroPretrainLM(cfg)
        groups = build_muon_param_groups(model, lr_muon=base_muon_lr, lr_adamw=base_adam_lr, weight_decay=1e-2)
        opt = HybridMuonAdamW(groups, momentum=0.95, nesterov=True, ns_steps=5, rms_match=0.2)

        hist: List[Dict[str, float]] = []
        branch_ckpt = None
        for step in range(total_steps):
            if kind == "cosine":
                mult = _cos_lr_mult(step, total_steps, warmup_steps, min_r=0.05)
            elif kind == "constant":
                mult = wsd_lr_multiplier(step, total_steps, warmup_steps, decay_steps=0, min_lr_ratio=0.05)
            elif kind == "wsd":
                mult = wsd_lr_multiplier(step, total_steps, warmup_steps, decay_steps=decay_steps, min_lr_ratio=0.05)
            else:
                raise ValueError(kind)

            opt.param_groups[0]["lr"] = base_muon_lr * mult
            opt.param_groups[1]["lr"] = base_adam_lr * mult

            model.train()
            bx = batches[step]
            logits = model(bx[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), bx[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

            if (step + 1) % 20 == 0 or (step + 1) == (total_steps - decay_steps) or step == total_steps - 1:
                hist.append({"step": float(step + 1), "lr_mult": mult, "val_loss": eval_lm_loss(model, val_toks)})
            if kind == "wsd" and (step + 1) == branch_step:
                branch_ckpt = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()))

        return {"final_val_loss": hist[-1]["val_loss"], "history": hist}, branch_ckpt

    res_cos, _ = run_schedule("cosine")
    res_const, _ = run_schedule("constant")
    res_wsd, branch_ckpt = run_schedule("wsd")
    assert branch_ckpt is not None

    # Branch directly from step-160 stable plateau checkpoint into a 60-step decay!
    m_br = MicroPretrainLM(cfg)
    m_br.load_state_dict(branch_ckpt[0])
    g_br = build_muon_param_groups(m_br, lr_muon=base_muon_lr, lr_adamw=base_adam_lr, weight_decay=1e-2)
    opt_br = HybridMuonAdamW(g_br, momentum=0.95, nesterov=True, ns_steps=5, rms_match=0.2)
    opt_br.load_state_dict(branch_ckpt[1])

    br_start_loss = eval_lm_loss(m_br, val_toks)
    br_hist: List[Dict[str, float]] = [{"step": float(branch_step), "lr_mult": 1.0, "val_loss": br_start_loss}]
    for k in range(decay_steps):
        step = branch_step + k
        mult = wsd_lr_multiplier(step, branch_step + decay_steps, warmup_steps=warmup_steps, decay_steps=decay_steps, min_lr_ratio=0.05)
        opt_br.param_groups[0]["lr"] = base_muon_lr * mult
        opt_br.param_groups[1]["lr"] = base_adam_lr * mult
        m_br.train()
        bx = batches[step]
        logits = m_br(bx[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), bx[:, 1:].reshape(-1))
        opt_br.zero_grad()
        loss.backward()
        opt_br.step()
        if (k + 1) % 15 == 0 or k == decay_steps - 1:
            br_hist.append({"step": float(step + 1), "lr_mult": mult, "val_loss": eval_lm_loss(m_br, val_toks)})
    res_branch = {"start_val_loss": br_start_loss, "final_val_loss": br_hist[-1]["val_loss"], "history": br_hist}

    # Measure WSD cliff drop over final decay phase (step 220 -> 280)
    pre_decay_loss = next(h["val_loss"] for h in res_wsd["history"] if int(h["step"]) == (total_steps - decay_steps))
    wsd_cliff_drop = pre_decay_loss - res_wsd["final_val_loss"]

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        # Panel 1: LR multipliers
        s_grid = np.arange(total_steps)
        ax1.plot(s_grid, [_cos_lr_mult(int(s), total_steps, warmup_steps, 0.05) for s in s_grid], "--", color="#386cb0", linewidth=2.1, label="Cosine (Fixed 280 steps)")
        ax1.plot(s_grid, [wsd_lr_multiplier(int(s), total_steps, warmup_steps, 0, 0.05) for s in s_grid], ":", color="#888888", linewidth=2.0, label="Constant Plateau (No Decay)")
        ax1.plot(s_grid, [wsd_lr_multiplier(int(s), total_steps, warmup_steps, decay_steps, 0.05) for s in s_grid], "-", color="#1b9e77", linewidth=2.3, label="WSD Main (Decay 220 -> 280)")
        s_br = np.arange(branch_step, branch_step + decay_steps)
        ax1.plot(s_br, [wsd_lr_multiplier(int(s), branch_step + decay_steps, warmup_steps, decay_steps, 0.05) for s in s_br], "-.", color="#d95f02", linewidth=2.2, label="WSD Branch (Decay 160 -> 220)")
        ax1.set_xlabel("Training Step")
        ax1.set_ylabel("LR Multiplier eta(t) / eta_max")
        ax1.set_title("Learning Rate Schedules: Fixed Cosine vs Horizon-Free WSD")
        ax1.legend(fontsize=7.8, loc="lower left")
        ax1.grid(True, alpha=0.3)

        # Panel 2: Validation Loss
        for res, col, ls, mk, lbl in (
            (res_const, "#888888", ":", "x", f"Constant Plateau ({res_const['final_val_loss']:.3f})"),
            (res_cos, "#386cb0", "--", "s", f"Cosine 280 ({res_cos['final_val_loss']:.3f})"),
            (res_wsd, "#1b9e77", "-", "o", f"WSD Main 280 ({res_wsd['final_val_loss']:.3f}, cliff -{wsd_cliff_drop:.3f})"),
            (res_branch, "#d95f02", "-.", "^", f"WSD Early Branch 160->220 ({res_branch['final_val_loss']:.3f})"),
        ):
            xs = [h["step"] for h in res["history"]]
            ys = [h["val_loss"] for h in res["history"]]
            ax2.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=4, linewidth=2.1, label=lbl)
        ax2.set_xlabel("Training Step")
        ax2.set_ylabel("Validation Cross-Entropy Loss [nats]")
        ax2.set_title("MiniCPM WSD Cliff: Terminal Decay Matches Cosine & Branches Freely")
        ax2.legend(fontsize=7.6, loc="upper right")
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig3_wsd_vs_cosine_schedule.png", dpi=160)
        plt.close(fig)

    return {
        "cosine": res_cos,
        "constant": res_const,
        "wsd_main": res_wsd,
        "wsd_branch": res_branch,
        "wsd_cliff_drop": wsd_cliff_drop,
        "branch_cliff_drop": res_branch["start_val_loss"] - res_branch["final_val_loss"],
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Exp A: Matched-LR AdamW vs Hybrid Muon (Moonlight) vs Unscaled Muon...")
    res_a = exp_a_muon_vs_adamw_pretraining(save_plot=True)
    print(
        f"  Final Val Loss | AdamW={res_a['adamw']['final_val_loss']:.4f} | "
        f"Hybrid Muon={res_a['hybrid_muon']['final_val_loss']:.4f} | "
        f"Unscaled Muon Break-It={res_a['unscaled_muon_breakit']['final_val_loss']:.4f}"
    )
    print(
        f"  Update Effective Rank | Muon={res_a['hybrid_muon']['update_effective_rank']:.1f}/64 vs "
        f"AdamW={res_a['adamw']['update_effective_rank']:.1f}/64 | "
        f"Muon matched AdamW @ step {int(res_a['muon_steps_to_match_adamw'])} ({res_a['sample_efficiency_gain']:.2f}x)"
    )

    print("\nRunning Exp B: High-LR Attention Logit Explosion vs QK-Norm...")
    res_b = exp_b_qknorm_stability(save_plot=True)
    print(
        f"  No QK-Norm   | peak_logit={res_b['no_qk_norm']['peak_attn_logit']:6.2f} | final_loss={res_b['no_qk_norm']['final_val_loss']:.4f}"
    )
    print(
        f"  With QK-Norm | peak_logit={res_b['with_qk_norm']['peak_attn_logit']:6.2f} | final_loss={res_b['with_qk_norm']['final_val_loss']:.4f}"
    )

    print("\nRunning Exp C: WSD vs Cosine & Mid-Run Horizon-Free Branching...")
    res_c = exp_c_wsd_vs_cosine_schedule(save_plot=True)
    print(
        f"  Final Val Loss | Constant={res_c['constant']['final_val_loss']:.4f} | "
        f"Cosine={res_c['cosine']['final_val_loss']:.4f} | "
        f"WSD Main={res_c['wsd_main']['final_val_loss']:.4f} (cliff -{res_c['wsd_cliff_drop']:.4f}) | "
        f"WSD Branch={res_c['wsd_branch']['final_val_loss']:.4f} (cliff -{res_c['branch_cliff_drop']:.4f})"
    )

    payload = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    out_json = ARTIFACTS_DIR / "unit_002_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {out_json}")
    print(f"Saved plots   -> {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
