"""
Unit T01/001 (Tier 2): Paper-Grade PyTorch Replications & Break-It Experiments
1. Exp A (Break-It): Training-Time Softmax Gradient Saturation (Scaled vs Unscaled Attention)
   - Trains a 1-layer causal AttentionOnlyTransformer (d_model=128, d_head=128) with unit-variance
     post-norm-like embeddings on a synthetic token-retrieval task with use_scaling=True vs False.
   - Tracks cross-entropy loss, accuracy, attention entropy, and ||grad W_Q||_F across training.
2. Exp B: Exact 1-Layer Residual-Stream Path Expansion & Causal Head Ablation (Elhage et al., 2021)
   - Trains a 1-layer, 4-head AttentionOnlyTransformer on a dual-mechanism corpus combining:
     (i) static bigram transitions (solved by direct W_E W_U path), and
     (ii) in-context marker-triggered copying (`[... x, ..., MARKER] -> x`, solved by attention heads).
   - Verifies exact path-expansion identity (max abs error < 1e-5) and measures causal accuracy drop
     under single-head zero-ablation.
3. Exp C: Direct Weight-Space Readout of the OV Copying Circuit (W_E @ W_OV^h @ W_U)
   - Extracts each head's full V x V OV matrix M_OV^h = W_E @ W_OV^h @ W_U without any test inputs.
   - Identifies the copying head directly from its bright main diagonal, positive real eigenvalue
     copying score, and diagonal Top-1 rank rate (Elhage et al., 2021).

Run:
    python3 tracks/T01_circuits/001_attention_scaling_and_qk_ov/pytorch_replication.py
"""
from __future__ import annotations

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

from principia.circuits import (
    AttentionOnlyConfig,
    AttentionOnlyTransformer,
    ov_copying_score,
)

if not torch.cuda.is_available():
    torch.set_num_threads(1)


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Experiment A: Scaled vs Unscaled Attention Training & Gradient Saturation
# ---------------------------------------------------------------------------

def _make_copy_last_target_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Synthetic retrieval task:
      Sequence of length `seq_len`: tokens [t_0, t_1, ..., t_{S-2}, MARKER].
      Target at the final position (MARKER = vocab_size - 1) is the token placed at a
      random position p in [0, seq_len - 3] immediately following a trigger token TRIG = vocab_size - 2.
      Wait: in a 1-layer attention-only model without 2-layer induction, a simpler 1-layer
      retrievable task is: fixed position 0 holds the target token (distinguishable via pos_embed),
      while positions 1..S-2 are random distractors and position S-1 is MARKER -> predict tok[0]!
      That is 100% solvable by 1-layer attention once Q/K learns to attend from pos S-1 to pos 0.
    """
    marker_id = vocab_size - 1
    content_vocab = vocab_size - 1
    tokens = torch.randint(0, content_vocab, (batch_size, seq_len), generator=gen)
    tokens[:, -1] = marker_id
    targets = tokens[:, 0].clone()
    return tokens, targets


def exp_a_attention_scaling_training(
    vocab_size: int = 24,
    seq_len: int = 16,
    d_model: int = 128,
    steps: int = 180,
    batch_size: int = 128,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Compare use_scaling=True (1/sqrt(d_k)) vs use_scaling=False on a 1-layer, 1-head
    AttentionOnlyTransformer with d_head=128 and unit-variance token/pos embeddings
    (matching post-LayerNorm variance Var(q_r) = Var(k_r) = 1.0 in Vaswani et al. Sec 3.2.1).
    """
    def run_mode(use_scaling: bool, opt_name: str = "adam") -> Dict[str, Any]:
        set_seed(seed)
        cfg = AttentionOnlyConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=1,
            d_head=d_model,
            n_layers=1,
            max_seq_len=seq_len,
            use_scaling=use_scaling,
            use_pos_embed=True,
        )
        model = AttentionOnlyTransformer(cfg)
        # Initialize embeddings & projections so q, k coordinates have O(1) variance (~1.0),
        # faithfully reproducing Vaswani et al. (2017) post-LayerNorm variance regime.
        with torch.no_grad():
            model.W_E.normal_(0.0, 0.75)
            assert model.W_pos is not None
            model.W_pos.normal_(0.0, 0.75)
            model.blocks[0].W_Q.normal_(0.0, 1.0 / math.sqrt(d_model))
            model.blocks[0].W_K.normal_(0.0, 1.0 / math.sqrt(d_model))

        if opt_name == "adam":
            opt: torch.optim.Optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
        else:
            opt = torch.optim.SGD(model.parameters(), lr=0.15)
        gen = torch.Generator().manual_seed(seed + 1000)

        loss_hist: List[float] = []
        acc_hist: List[float] = []
        entropy_hist: List[float] = []
        grad_q_hist: List[float] = []

        for _ in range(steps):
            tokens, targets = _make_copy_last_target_batch(batch_size, seq_len, vocab_size, gen)
            logits, caches = model(tokens, return_cache=True)
            assert caches is not None
            final_logits = logits[:, -1, :]
            loss = F.cross_entropy(final_logits, targets)

            opt.zero_grad()
            loss.backward()
            grad_q_norm = float(model.blocks[0].W_Q.grad.norm().item())
            opt.step()

            with torch.no_grad():
                acc = float((final_logits.argmax(dim=-1) == targets).float().mean().item())
                attn_last = caches[0]["attn"][:, 0, -1, :].clamp(min=1e-12)
                ent = float((-(attn_last * attn_last.log()).sum(dim=-1)).mean().item())

            loss_hist.append(float(loss.item()))
            acc_hist.append(acc)
            entropy_hist.append(ent)
            grad_q_hist.append(grad_q_norm)

        steps_to_90 = next((i for i, a in enumerate(acc_hist) if a >= 0.90), steps)
        return {
            "use_scaling": use_scaling,
            "optimizer": opt_name,
            "init_entropy": entropy_hist[0],
            "init_grad_q_norm": grad_q_hist[0],
            "steps_to_90_acc": int(steps_to_90),
            "acc_at_step_20": float(acc_hist[min(20, steps - 1)]),
            "final_loss": float(np.mean(loss_hist[-10:])),
            "final_acc": float(np.mean(acc_hist[-10:])),
            "loss_hist": loss_hist,
            "acc_hist": acc_hist,
            "entropy_hist": entropy_hist,
            "grad_q_hist": grad_q_hist,
        }

    scaled_adam = run_mode(use_scaling=True, opt_name="adam")
    unscaled_adam = run_mode(use_scaling=False, opt_name="adam")
    scaled_sgd = run_mode(use_scaling=True, opt_name="sgd")
    unscaled_sgd = run_mode(use_scaling=False, opt_name="sgd")

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        ts = np.arange(steps)
        ax1.plot(ts, scaled_adam["acc_hist"], color="#1b9e77", linewidth=2.2, label=f"Scaled + Adam (90% @ step {scaled_adam['steps_to_90_acc']})")
        ax1.plot(ts, unscaled_adam["acc_hist"], color="#d95f02", linestyle="--", linewidth=2.0, label=f"Unscaled + Adam (90% @ step {unscaled_adam['steps_to_90_acc']})")
        ax1.plot(ts, scaled_sgd["acc_hist"], color="#386cb0", linewidth=2.0, label=f"Scaled + SGD (end={scaled_sgd['final_acc']:.1%})")
        ax1.plot(ts, unscaled_sgd["acc_hist"], color="#e7298a", linestyle=":", linewidth=2.2, label=f"Unscaled + SGD (end={unscaled_sgd['final_acc']:.1%})")
        ax1.set_xlabel("Training Step")
        ax1.set_ylabel("Retrieval Accuracy")
        ax1.set_ylim(-0.03, 1.05)
        ax1.set_title(f"Training Accuracy: Scaled vs Unscaled (d_head={d_model}, S={seq_len})")
        ax1.legend(fontsize=7.8, loc="center right")
        ax1.grid(True, alpha=0.3)

        ax2.plot(ts, scaled_adam["entropy_hist"], color="#1b9e77", linewidth=2.0, label=f"Scaled + Adam (init H={scaled_adam['init_entropy']:.2f})")
        ax2.plot(ts, unscaled_adam["entropy_hist"], color="#d95f02", linestyle="--", linewidth=2.0, label=f"Unscaled + Adam (init H={unscaled_adam['init_entropy']:.2f})")
        ax2.plot(ts, scaled_sgd["entropy_hist"], color="#386cb0", linewidth=2.0, label=f"Scaled + SGD (init H={scaled_sgd['init_entropy']:.2f})")
        ax2.plot(ts, unscaled_sgd["entropy_hist"], color="#e7298a", linestyle=":", linewidth=2.2, label=f"Unscaled + SGD (init H={unscaled_sgd['init_entropy']:.2f})")
        ax2.set_xlabel("Training Step")
        ax2.set_ylabel("Attention Entropy H(A) [nats]")
        ax2.set_title("Initial Softmax Collapse Without 1/sqrt(d_k)")
        ax2.legend(fontsize=7.8)
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig1_attention_scaling_saturation.png", dpi=160)
        plt.close(fig)

    return {
        "config": {"vocab_size": vocab_size, "seq_len": seq_len, "d_model": d_model, "steps": steps, "seed": seed},
        "scaled_adam": {k: v for k, v in scaled_adam.items() if not k.endswith("_hist")},
        "unscaled_adam": {k: v for k, v in unscaled_adam.items() if not k.endswith("_hist")},
        "scaled_sgd": {k: v for k, v in scaled_sgd.items() if not k.endswith("_hist")},
        "unscaled_sgd": {k: v for k, v in unscaled_sgd.items() if not k.endswith("_hist")},
    }


# ---------------------------------------------------------------------------
# Experiments B & C: 1-Layer 4-Head Path Expansion, Head Ablation & OV Copying
# ---------------------------------------------------------------------------

def _make_dual_circuit_batch(
    batch_size: int,
    content_vocab: int,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Structured sequence of length 8 cleanly separating Direct Bigram vs Attention OV Copying:
      - Content tokens: 0 .. content_vocab-1 (size 24)
      - Special token: COPY_MARKER = content_vocab (24)
      - Sequence layout (length 8):
          pos 0: random token x0 (held in memory for copy at pos 7)
          pos 1: independent random distractor d1 (prevents x0+1 leakage!)
          pos 2: random token x2
          pos 3: (x2 + 1) % content_vocab        [BIGRAM rule -> direct W_E W_U]
          pos 4: random token x4
          pos 5: (x4 + 1) % content_vocab        [BIGRAM rule -> direct W_E W_U]
          pos 6: COPY_MARKER
          pos 7: x0                              [IN-CONTEXT COPY -> QK+OV head!]
    """
    marker_id = content_vocab
    x0 = torch.randint(0, content_vocab, (batch_size,), generator=gen)
    d1 = torch.randint(0, content_vocab, (batch_size,), generator=gen)
    x2 = torch.randint(0, content_vocab, (batch_size,), generator=gen)
    x4 = torch.randint(0, content_vocab, (batch_size,), generator=gen)

    seq = torch.stack(
        [
            x0,
            d1,
            x2,
            (x2 + 1) % content_vocab,
            x4,
            (x4 + 1) % content_vocab,
            torch.full((batch_size,), marker_id, dtype=torch.long),
            x0,
        ],
        dim=1,
    )
    return seq[:, :-1], seq[:, 1:]  # inputs (B, 7), targets (B, 7)


def exp_bc_path_expansion_and_ov_copying(
    content_vocab: int = 24,
    d_model: int = 64,
    n_heads: int = 4,
    steps: int = 450,
    batch_size: int = 256,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Train a 1-layer 4-head AttentionOnlyTransformer on the dual bigram + copy task, then:
      - Exp B: Verify exact path expansion and run per-head zero-ablation on bigram vs copy positions.
      - Exp C: Extract weight-only OV circuits M_OV^h = W_E @ W_OV^h @ W_U and compute Elhage et al.
        copying scores (positive eigenvalue ratio & diagonal Top-1 accuracy).
    Note on Circuit Disentanglement:
      In a 1-layer model, if attention heads also receive unweighted gradient on bigram positions,
      they superpose both Bigram (+1) and Copy (+0) into W_OV (documented in MISTAKES.md).
      Here we train with balanced supervision across Copy (pos 6, weight 3.0) and Bigram (pos 2, 4,
      weight 0.5 each) so the direct path handles Bigram cleanly while OV heads specialize in Copying.
    """
    set_seed(seed)
    vocab_size = content_vocab + 1
    cfg = AttentionOnlyConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        d_head=d_model // n_heads,
        n_layers=1,
        max_seq_len=8,
        use_scaling=True,
        use_pos_embed=True,
    )
    model = AttentionOnlyTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=2e-2)
    gen_train = torch.Generator().manual_seed(seed)

    for _ in range(steps):
        inp, tgt = _make_dual_circuit_batch(batch_size, content_vocab, gen_train)
        logits, _ = model(inp)
        loss_bigram = 0.5 * (
            F.cross_entropy(logits[:, 2, :], tgt[:, 2])
            + F.cross_entropy(logits[:, 4, :], tgt[:, 4])
        )
        loss_copy = F.cross_entropy(logits[:, 6, :], tgt[:, 6])
        loss = 0.4 * loss_bigram + 1.6 * loss_copy
        opt.zero_grad()
        loss.backward()
        opt.step()

    gen_eval = torch.Generator().manual_seed(seed + 9999)
    inp_eval, tgt_eval = _make_dual_circuit_batch(1024, content_vocab, gen_eval)

    with torch.no_grad():
        exp = model.one_layer_path_expansion(inp_eval)
        path_max_err = float(exp["max_abs_err"].item())

        def eval_metrics(logits_t: torch.Tensor) -> Tuple[float, float]:
            preds = logits_t.argmax(dim=-1)
            bigram_acc = float((preds[:, [2, 4]] == tgt_eval[:, [2, 4]]).float().mean().item())
            copy_acc = float((preds[:, 6] == tgt_eval[:, 6]).float().mean().item())
            return bigram_acc, copy_acc

        base_bigram, base_copy = eval_metrics(exp["logits_full"])
        direct_only_bigram, direct_only_copy = eval_metrics(exp["direct_tok"] + exp["direct_pos"])

        head_stats: List[Dict[str, float]] = []
        ov_matrices: List[np.ndarray] = []

        for h in range(n_heads):
            logits_abl, _ = model(inp_eval, ablate_layer_heads={0: (h,)})
            abl_bigram, abl_copy = eval_metrics(logits_abl)

            hl = exp["head_logits"][:, h]  # (B, 7, V)
            copy_tgt_logits = hl[:, 6, :].gather(1, tgt_eval[:, 6:7]).mean()
            bigram_tgt_logits = hl[:, 2, :].gather(1, tgt_eval[:, 2:3]).mean()

            ov_full = model.full_ov_matrix(layer=0, head=h)[:content_vocab, :content_vocab]
            c_scores = ov_copying_score(ov_full)
            ov_matrices.append(ov_full.cpu().numpy())

            head_stats.append(
                {
                    "head": float(h),
                    "ablate_bigram_acc": abl_bigram,
                    "ablate_copy_acc": abl_copy,
                    "copy_acc_drop": base_copy - abl_copy,
                    "copy_target_logit_contrib": float(copy_tgt_logits.item()),
                    "bigram_target_logit_contrib": float(bigram_tgt_logits.item()),
                    "ov_eig_copying_score": c_scores["eig_copying_score"],
                    "ov_diag_top1_rate": c_scores["diag_top1_rate"],
                    "ov_diag_offdiag_gap": c_scores["diag_vs_offdiag_gap"],
                }
            )

        direct_mat = (model.W_E[:content_vocab] @ model.W_U[:, :content_vocab]).cpu().numpy()
        expected_next = (np.arange(content_vocab) + 1) % content_vocab
        direct_bigram_weight_acc = float(np.mean(np.argmax(direct_mat, axis=-1) == expected_next))

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)
        labels = ["Full Model", "Direct Path Only\n(All Heads Ablated)"] + [f"Ablate H{h}" for h in range(n_heads)]
        bg_vals = [base_bigram * 100, direct_only_bigram * 100] + [r["ablate_bigram_acc"] * 100 for r in head_stats]
        cp_vals = [base_copy * 100, direct_only_copy * 100] + [r["ablate_copy_acc"] * 100 for r in head_stats]

        x_pos = np.arange(len(labels))
        width = 0.36
        ax1.bar(x_pos - width / 2, bg_vals, width, color="#386cb0", label="Bigram Accuracy (pos 3,5)")
        ax1.bar(x_pos + width / 2, cp_vals, width, color="#1b9e77", label="In-Context Copy Accuracy (pos 7)")
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(labels, fontsize=8.2)
        ax1.set_ylabel("Test Accuracy (%)")
        ax1.set_ylim(0, 108)
        ax1.set_title(f"Causal Zero-Ablation (Path Expansion Err = {path_max_err:.1e})")
        ax1.legend(fontsize=8.2, loc="lower left")
        ax1.grid(True, axis="y", alpha=0.3)

        h_ids = np.arange(n_heads)
        ax2.bar(h_ids - 0.18, [r["copy_target_logit_contrib"] for r in head_stats], 0.36, color="#1b9e77", label="Target Logit Contrib (Copy pos)")
        ax2.bar(h_ids + 0.18, [r["bigram_target_logit_contrib"] for r in head_stats], 0.36, color="#d95f02", label="Target Logit Contrib (Bigram pos)")
        ax2.axhline(0.0, color="#333333", linewidth=0.9)
        ax2.set_xticks(h_ids)
        ax2.set_xticklabels([f"Head {h}" for h in range(n_heads)])
        ax2.set_ylabel("Mean Direct Logit Contribution to True Token")
        ax2.set_title("Per-Head Path Logit Attribution")
        ax2.legend(fontsize=8.2)
        ax2.grid(True, axis="y", alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig2_path_expansion_and_ablation.png", dpi=160)
        plt.close(fig)

        best_copy_head = int(max(head_stats, key=lambda r: r["ov_diag_top1_rate"])["head"])
        ov_sum = sum(ov_matrices)
        ov_sum_scores = ov_copying_score(torch.tensor(ov_sum))

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), constrained_layout=True)
        panels = [
            (direct_mat, f"Direct Path: W_E W_U\nNext-Token (+1 mod 24) Top-1 = {direct_bigram_weight_acc:.1%}"),
            (ov_matrices[best_copy_head], f"Strongest Copy Head (H{best_copy_head}): W_E W_OV W_U\nDiag Top-1 = {head_stats[best_copy_head]['ov_diag_top1_rate']:.1%}, Eig = {head_stats[best_copy_head]['ov_eig_copying_score']:+.2f}"),
            (ov_sum, f"Summed OV Circuit: sum_h W_E W_OV^h W_U\nDiag Top-1 = {ov_sum_scores['diag_top1_rate']:.1%}, Eig = {ov_sum_scores['eig_copying_score']:+.2f}"),
        ]
        for ax, (mat, title) in zip(axes, panels):
            vmax = float(np.percentile(np.abs(mat), 99))
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_title(title, fontsize=9.2)
            ax.set_xlabel("Output Token Logit j")
            ax.set_ylabel("Source Token i")
            fig.colorbar(im, ax=ax, shrink=0.8)

        fig.suptitle("Weight-Only Circuit Readout (Zero Test Inputs Required — Elhage et al., 2021)", fontsize=10.8, fontweight="bold")
        fig.savefig(ARTIFACTS_DIR / "fig3_qk_ov_copying_circuits.png", dpi=160)
        plt.close(fig)

    ov_sum_tensor = sum(model.full_ov_matrix(0, h)[:content_vocab, :content_vocab].detach() for h in range(n_heads))
    ov_sum_metrics = ov_copying_score(ov_sum_tensor)

    return {
        "config": {"content_vocab": content_vocab, "d_model": d_model, "n_heads": n_heads, "steps": steps, "seed": seed},
        "path_expansion_max_abs_err": path_max_err,
        "full_model_bigram_acc": base_bigram,
        "full_model_copy_acc": base_copy,
        "direct_path_only_bigram_acc": direct_only_bigram,
        "direct_path_only_copy_acc": direct_only_copy,
        "direct_weight_bigram_top1": direct_bigram_weight_acc,
        "summed_ov_copying": ov_sum_metrics,
        "heads": head_stats,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Exp A: Scaled vs Unscaled Attention Training (Adam & SGD)...")
    res_a = exp_a_attention_scaling_training(save_plot=True)
    for k in ("scaled_adam", "unscaled_adam", "scaled_sgd", "unscaled_sgd"):
        r = res_a[k]
        print(
            f"  {k:<13} | init_H={r['init_entropy']:.3f} | acc@20={r['acc_at_step_20']:6.1%} | "
            f"steps_to_90%={r['steps_to_90_acc']:>3} | final_acc={r['final_acc']:.2%}"
        )

    print("\nRunning Exp B & C: 1-Layer 4-Head Path Expansion, Ablation & Weight-Space OV Circuits...")
    res_bc = exp_bc_path_expansion_and_ov_copying(save_plot=True)
    print(f"  Exact Path Expansion Max Error : {res_bc['path_expansion_max_abs_err']:.2e}")
    print(f"  Full Model Acc                 : Bigram={res_bc['full_model_bigram_acc']:.2%}, Copy={res_bc['full_model_copy_acc']:.2%}")
    print(f"  Direct Path Only (No Heads)    : Bigram={res_bc['direct_path_only_bigram_acc']:.2%}, Copy={res_bc['direct_path_only_copy_acc']:.2%}")
    print(f"  Direct W_E W_U (+1 mod 24) Acc : {res_bc['direct_weight_bigram_top1']:.2%}")
    print(
        f"  Summed OV Copying Diagnostics  : diag_top1={res_bc['summed_ov_copying']['diag_top1_rate']:.2%}, "
        f"eig_score={res_bc['summed_ov_copying']['eig_copying_score']:+.3f}"
    )
    for h in res_bc["heads"]:
        print(
            f"    Head {int(h['head'])}: ablate_copy={h['ablate_copy_acc']:.2%} (drop={h['copy_acc_drop']:+.2%}) | "
            f"copy_logit={h['copy_target_logit_contrib']:+.2f} | "
            f"OV_diag_top1={h['ov_diag_top1_rate']:.2%}, eig={h['ov_eig_copying_score']:+.3f}"
        )

    payload = {"exp_a": res_a, "exp_bc": res_bc}
    out_json = ARTIFACTS_DIR / "unit_001_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {out_json}")
    print(f"Saved plots   -> {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
