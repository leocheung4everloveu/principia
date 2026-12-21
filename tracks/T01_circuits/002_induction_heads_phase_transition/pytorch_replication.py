"""
Unit T01/002 (Tier 2): Paper-Grade PyTorch Replications & Break-It Experiments
1. Exp A: Induction Head Phase Transition — 2-Layer vs 1-Layer Negative Control
   - Anchored to Olsson et al. (2022, Anthropic), "In-context Learning and Induction Heads"
     (arXiv:2209.11895) and Elhage et al. (2021).
   - Trains on variable-offset repeated random token sequences (preventing 1-layer positional
     shortcut memorization!) and logs repeated-span accuracy, ICL loss drop, L0 previous-token
     score, L1 induction prefix-matching score, and K-composition score across training.
2. Exp B: Attention Heatmaps & Full Q/K/V Composition Matrix
   - Visualizes the trained L0 Previous Token Head (sub-diagonal j = i - 1), L1 Induction Head
     (induction diagonal j = i - offset + 1), and all H0 x H1 Q/K/V composition scores.
3. Exp C: Causal Zero-Ablation Across Both Layers & Out-of-Distribution Offset Generalization
   - Individually zero-ablates every L0 and L1 head to prove the two-layer serial causal chain
     (ablating either the L0 previous-token head OR the L1 induction head collapses ICL accuracy).
   - Evaluates zero-shot generalization to unseen repeat offsets outside the training range.

Run:
    python3 tracks/T01_circuits/002_induction_heads_phase_transition/pytorch_replication.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from principia.circuits import (
    AttentionOnlyConfig,
    AttentionOnlyTransformer,
    composition_scores,
    induction_attention_score,
    ov_copying_score,
    previous_token_attention_score,
)

if not torch.cuda.is_available():
    torch.set_num_threads(1)


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Variable-Offset Repeated Random Token Corpus (Blocks 1-Layer Positional Cheat)
# ---------------------------------------------------------------------------

def make_variable_offset_induction_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    span_len: int,
    allowed_offsets: Sequence[int],
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate sequences of length `seq_len`:
      - Fill entire sequence with i.i.d. uniform random tokens in [0, vocab_size - 1].
      - For each sequence b, pick an offset `off` uniformly from `allowed_offsets` and a
        valid first-copy start `s1` such that `s2 = s1 + off` satisfies `s2 + span_len <= seq_len`.
      - Copy `tokens[b, s1 : s1 + span_len]` into `tokens[b, s2 : s2 + span_len]`.
    Returns:
      tokens: (B, seq_len)
      repeat_starts: (B,) start index s2 of the second copy
      offsets: (B,) distance s2 - s1
    """
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen)
    repeat_starts = torch.zeros(batch_size, dtype=torch.long)
    offsets = torch.zeros(batch_size, dtype=torch.long)

    n_off = len(allowed_offsets)
    off_choices = torch.randint(0, n_off, (batch_size,), generator=gen)
    for b in range(batch_size):
        off = int(allowed_offsets[int(off_choices[b].item())])
        max_s1 = seq_len - span_len - off
        s1 = int(torch.randint(0, max_s1 + 1, (1,), generator=gen).item()) if max_s1 > 0 else 0
        s2 = s1 + off
        tokens[b, s2 : s2 + span_len] = tokens[b, s1 : s1 + span_len].clone()
        repeat_starts[b] = s2
        offsets[b] = off

    return tokens, repeat_starts, offsets


def _eval_repeated_span_metrics(
    model: AttentionOnlyTransformer,
    tokens: torch.Tensor,
    repeat_starts: torch.Tensor,
    offsets: torch.Tensor,
    span_len: int,
    ablate_layer_heads: Dict[int, Tuple[int, ...]] | None = None,
) -> Dict[str, Any]:
    """Evaluate next-token prediction accuracy & ICL loss drop on the repeated span."""
    with torch.no_grad():
        inp = tokens[:, :-1]
        tgt = tokens[:, 1:]
        logits, caches = model(inp, ablate_layer_heads=ablate_layer_heads, return_cache=True)
        assert caches is not None

        bsz = tokens.shape[0]
        # Gather predictions & losses on repeated span positions k = 0 .. span_len - 2
        # (predicting the 2nd .. span_len-th token of the second copy given the preceding prefix!)
        rep_logits_list = []
        rep_tgts_list = []
        first_logits_list = []
        first_tgts_list = []

        for b in range(bsz):
            s2 = int(repeat_starts[b].item())
            off = int(offsets[b].item())
            s1 = s2 - off
            # Second copy: input at s2+k predicts tgt at s2+k (which is tokens[s2+k+1])
            rep_logits_list.append(logits[b, s2 : s2 + span_len - 1])
            rep_tgts_list.append(tgt[b, s2 : s2 + span_len - 1])
            # First copy baseline (irreducible random token entropy ~ log(V))
            first_logits_list.append(logits[b, s1 : s1 + span_len - 1])
            first_tgts_list.append(tgt[b, s1 : s1 + span_len - 1])

        rep_logits = torch.cat(rep_logits_list, dim=0)
        rep_tgts = torch.cat(rep_tgts_list, dim=0)
        first_logits = torch.cat(first_logits_list, dim=0)
        first_tgts = torch.cat(first_tgts_list, dim=0)

        rep_loss = float(F.cross_entropy(rep_logits, rep_tgts).item())
        first_loss = float(F.cross_entropy(first_logits, first_tgts).item())
        rep_acc = float((rep_logits.argmax(dim=-1) == rep_tgts).float().mean().item())
        icl_loss_drop = first_loss - rep_loss

        return {
            "rep_loss": rep_loss,
            "first_loss": first_loss,
            "icl_loss_drop": icl_loss_drop,
            "rep_acc": rep_acc,
            "caches": caches,
        }


# ---------------------------------------------------------------------------
# Full Replication Pipeline (Exp A, B, C)
# ---------------------------------------------------------------------------

def run_induction_replication(
    vocab_size: int = 24,
    seq_len: int = 28,
    span_len: int = 7,
    train_offsets: Sequence[int] = (7, 8, 9, 13, 14, 15),
    ood_offsets: Sequence[int] = (10, 11, 12, 16, 17, 18),
    d_model: int = 48,
    steps: int = 750,
    batch_size: int = 128,
    eval_every: int = 15,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Train a 2-Layer (2 heads/layer) model and a 1-Layer (4 heads) control model on identical
    variable-offset repeated random token sequences, tracking the induction phase transition,
    K-composition dynamics, causal head ablations, and OOD offset generalization.
    """
    # Fixed deterministic probe batches
    gen_eval = torch.Generator().manual_seed(seed + 10000)
    eval_toks, eval_starts, eval_offs = make_variable_offset_induction_batch(
        256, seq_len, vocab_size, span_len, train_offsets, gen_eval
    )
    gen_ood = torch.Generator().manual_seed(seed + 20000)
    ood_toks, ood_starts, ood_offs = make_variable_offset_induction_batch(
        256, seq_len, vocab_size, span_len, ood_offsets, gen_ood
    )

    def train_model(n_layers: int, n_heads: int) -> Tuple[AttentionOnlyTransformer, Dict[str, List[float]]]:
        set_seed(seed)
        cfg = AttentionOnlyConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_head=d_model // n_heads,
            n_layers=n_layers,
            max_seq_len=seq_len,
            use_scaling=True,
            use_pos_embed=True,
        )
        model = AttentionOnlyTransformer(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-2)
        gen_tr = torch.Generator().manual_seed(seed + 77)

        hist: Dict[str, List[float]] = {
            "step": [],
            "rep_loss": [],
            "icl_loss_drop": [],
            "rep_acc": [],
            "max_prev_tok_score": [],
            "max_ind_score": [],
            "max_k_comp": [],
        }

        for step in range(steps + 1):
            if step % eval_every == 0:
                ev = _eval_repeated_span_metrics(model, eval_toks, eval_starts, eval_offs, span_len)
                caches = ev["caches"]
                prev_scores = previous_token_attention_score(caches[0]["attn"])
                max_prev = float(prev_scores.max().item())

                if n_layers == 2:
                    ind_scores = induction_attention_score(caches[1]["attn"], eval_starts, eval_offs, span_len)
                    max_ind = float(ind_scores.max().item())
                    k_vals = [
                        composition_scores(model.blocks[0], h0, model.blocks[1], h1)["k_comp"]
                        for h0 in range(n_heads)
                        for h1 in range(n_heads)
                    ]
                    max_k = max(k_vals)
                else:
                    ind_scores = induction_attention_score(caches[0]["attn"], eval_starts, eval_offs, span_len)
                    max_ind = float(ind_scores.max().item())
                    max_k = 0.0

                hist["step"].append(float(step))
                hist["rep_loss"].append(ev["rep_loss"])
                hist["icl_loss_drop"].append(ev["icl_loss_drop"])
                hist["rep_acc"].append(ev["rep_acc"])
                hist["max_prev_tok_score"].append(max_prev)
                hist["max_ind_score"].append(max_ind)
                hist["max_k_comp"].append(max_k)

            if step == steps:
                break

            toks, _, _ = make_variable_offset_induction_batch(
                batch_size, seq_len, vocab_size, span_len, train_offsets, gen_tr
            )
            logits, _ = model(toks[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), toks[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

        return model, hist

    model_2l, hist_2l = train_model(n_layers=2, n_heads=2)
    model_1l, hist_1l = train_model(n_layers=1, n_heads=4)

    # Identify L0 Previous Token Head and L1 Induction Head in the trained 2-layer model
    ev_2l_final = _eval_repeated_span_metrics(model_2l, eval_toks, eval_starts, eval_offs, span_len)
    ev_2l_ood = _eval_repeated_span_metrics(model_2l, ood_toks, ood_starts, ood_offs, span_len)
    ev_1l_ood = _eval_repeated_span_metrics(model_1l, ood_toks, ood_starts, ood_offs, span_len)

    l0_prev_scores = previous_token_attention_score(ev_2l_final["caches"][0]["attn"]).tolist()
    l1_ind_scores = induction_attention_score(
        ev_2l_final["caches"][1]["attn"], eval_starts, eval_offs, span_len
    ).tolist()
    best_prev_h = int(np.argmax(l0_prev_scores))
    best_ind_h = int(np.argmax(l1_ind_scores))

    # Full 2x2 Q/K/V composition matrices between L0 and L1
    comp_grid: Dict[str, List[List[float]]] = {
        "q_comp": [[0.0, 0.0], [0.0, 0.0]],
        "k_comp": [[0.0, 0.0], [0.0, 0.0]],
        "v_comp": [[0.0, 0.0], [0.0, 0.0]],
    }
    for h0 in range(2):
        for h1 in range(2):
            cs = composition_scores(model_2l.blocks[0], h0, model_2l.blocks[1], h1)
            for k in ("q_comp", "k_comp", "v_comp"):
                comp_grid[k][h0][h1] = cs[k]

    # Exp C: Single-head and joint L1 causal zero-ablation on L0 and L1
    ablation_rows: List[Dict[str, Any]] = []
    for layer_idx in (0, 1):
        for h_idx in range(2):
            ev_abl = _eval_repeated_span_metrics(
                model_2l, eval_toks, eval_starts, eval_offs, span_len,
                ablate_layer_heads={layer_idx: (h_idx,)},
            )
            ablation_rows.append(
                {
                    "label": f"L{layer_idx}H{h_idx}",
                    "layer": layer_idx,
                    "head": h_idx,
                    "rep_acc_after_ablation": ev_abl["rep_acc"],
                    "acc_drop": ev_2l_final["rep_acc"] - ev_abl["rep_acc"],
                }
            )
    ev_abl_l1_all = _eval_repeated_span_metrics(
        model_2l, eval_toks, eval_starts, eval_offs, span_len,
        ablate_layer_heads={1: (0, 1)},
    )
    ablation_rows.append(
        {
            "label": "L1 (All)",
            "layer": 1,
            "head": -1,
            "rep_acc_after_ablation": ev_abl_l1_all["rep_acc"],
            "acc_drop": ev_2l_final["rep_acc"] - ev_abl_l1_all["rep_acc"],
        }
    )

    # Weight-only OV copying diagnostics for the identified L1 Induction Head
    ind_ov_scores = ov_copying_score(model_2l.full_ov_matrix(layer=1, head=best_ind_h))

    # Per-offset OOD generalization breakdown (unseen offsets 8, 10, 12, 14, 16, 18)
    ood_by_offset: List[Dict[str, float]] = []
    for off_val in ood_offsets:
        g_single = torch.Generator().manual_seed(seed + 50000 + off_val)
        t_s, st_s, of_s = make_variable_offset_induction_batch(128, seq_len, vocab_size, span_len, (off_val,), g_single)
        ev2 = _eval_repeated_span_metrics(model_2l, t_s, st_s, of_s, span_len)
        ev1 = _eval_repeated_span_metrics(model_1l, t_s, st_s, of_s, span_len)
        ood_by_offset.append(
            {
                "offset": float(off_val),
                "acc_2layer": ev2["rep_acc"],
                "acc_1layer": ev1["rep_acc"],
            }
        )

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        # Fig 1: Phase Transition — Loss/Acc & Circuit Emergence
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)
        xs = hist_2l["step"]
        ax1.plot(xs, [v * 100 for v in hist_2l["rep_acc"]], color="#1b9e77", linewidth=2.3, label=f"2-Layer (2H/L) Repeat Acc (end={hist_2l['rep_acc'][-1]:.1%})")
        ax1.plot(xs, [v * 100 for v in hist_1l["rep_acc"]], color="#e7298a", linestyle="--", linewidth=2.2, label=f"1-Layer (4H) Control (end={hist_1l['rep_acc'][-1]:.1%})")
        ax1.axhline(100.0 / vocab_size, color="#666666", linestyle=":", linewidth=1.0, label=f"Random Chance ({100.0/vocab_size:.1f}%)")
        ax1.set_xlabel("Training Step")
        ax1.set_ylabel("Repeated-Span Next-Token Accuracy (%)")
        ax1.set_ylim(-2, 106)
        ax1.set_title("Phase Transition: 2-Layer Emergence vs 1-Layer Ceiling")
        ax1.legend(fontsize=8.2, loc="center right")
        ax1.grid(True, alpha=0.3)

        ax2.plot(xs, hist_2l["max_prev_tok_score"], color="#386cb0", linewidth=2.2, label=f"L0 Max Prev-Token Score (end={hist_2l['max_prev_tok_score'][-1]:.2f})")
        ax2.plot(xs, hist_2l["max_ind_score"], color="#1b9e77", linewidth=2.3, label=f"L1 Max Induction Score (end={hist_2l['max_ind_score'][-1]:.2f})")
        ax2.plot(xs, hist_2l["max_k_comp"], color="#d95f02", linestyle="--", linewidth=2.0, label=f"Max K-Composition Score (end={hist_2l['max_k_comp'][-1]:.2f})")
        ax2.set_xlabel("Training Step")
        ax2.set_ylabel("Circuit Score")
        ax2.set_ylim(-0.02, 1.05)
        ax2.set_title("Mechanistic Co-Emergence: Prev-Token -> K-Comp -> Induction")
        ax2.legend(fontsize=8.0, loc="lower right")
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig1_induction_phase_transition.png", dpi=160)
        plt.close(fig)

        # Fig 2: Attention Heatmaps (on a clean unseen interpolated OOD offset=11 example)
        g_vis = torch.Generator().manual_seed(seed + 888)
        vis_toks, vis_starts, vis_offs = make_variable_offset_induction_batch(
            1, seq_len, vocab_size, span_len, (11,), g_vis
        )
        with torch.no_grad():
            _, vis_caches = model_2l(vis_toks[:, :-1], return_cache=True)
            assert vis_caches is not None
            a0 = vis_caches[0]["attn"][0, best_prev_h].cpu().numpy()
            a1 = vis_caches[1]["attn"][0, best_ind_h].cpu().numpy()

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.1), constrained_layout=True)
        im0 = ax1.imshow(a0, cmap="viridis", vmin=0.0, vmax=1.0)
        ax1.set_title(f"L0H{best_prev_h}: Previous Token Head\n(Bright sub-diagonal j = i - 1)", fontsize=9.5)
        ax1.set_xlabel("Key Position j")
        ax1.set_ylabel("Query Position i")
        fig.colorbar(im0, ax=ax1, shrink=0.8)

        im1 = ax2.imshow(a1, cmap="viridis", vmin=0.0, vmax=1.0)
        s2_vis = int(vis_starts[0].item())
        ax2.set_title(
            f"L1H{best_ind_h}: Induction Head (Unseen OOD offset=11)\n(Hits j = i - 11 + 1 for i in [{s2_vis},{s2_vis+span_len-2}])",
            fontsize=9.2,
        )
        ax2.set_xlabel("Key Position j")
        ax2.set_ylabel("Query Position i")
        fig.colorbar(im1, ax=ax2, shrink=0.8)

        pair_labels = [f"L0H{h0}->L1H{h1}" for h0 in range(2) for h1 in range(2)]
        px = np.arange(4)
        w = 0.25
        ax3.bar(px - w, [comp_grid["q_comp"][h0][h1] for h0 in range(2) for h1 in range(2)], w, color="#386cb0", label="Q-Comp")
        ax3.bar(px, [comp_grid["k_comp"][h0][h1] for h0 in range(2) for h1 in range(2)], w, color="#d95f02", label="K-Comp")
        ax3.bar(px + w, [comp_grid["v_comp"][h0][h1] for h0 in range(2) for h1 in range(2)], w, color="#7570b3", label="V-Comp")
        ax3.axhline(1.0 / math.sqrt(d_model), color="#555555", linestyle=":", linewidth=1.0, label=f"Random Baseline (~{1.0/math.sqrt(d_model):.2f})")
        ax3.set_xticks(px)
        ax3.set_xticklabels(pair_labels, fontsize=8.2)
        ax3.set_ylabel("Frobenius Composition Score")
        ax3.set_title("Q / K / V Composition Across Head Pairs", fontsize=9.5)
        ax3.legend(fontsize=7.8)
        ax3.grid(True, axis="y", alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig2_attention_patterns_and_kcomp.png", dpi=160)
        plt.close(fig)

        # Fig 3: Causal Zero-Ablation & OOD Offset Generalization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)
        abl_labels = ["Full 2-Layer"] + [f"Ablate {r['label']}" for r in ablation_rows]
        abl_accs = [ev_2l_final["rep_acc"] * 100] + [r["rep_acc_after_ablation"] * 100 for r in ablation_rows]
        bar_colors = ["#1b9e77"] + [
            "#e7298a" if (r["layer"] == 0 and r["head"] == best_prev_h) or r["head"] == -1
            else "#8da0cb"
            for r in ablation_rows
        ]
        ax1.bar(np.arange(len(abl_labels)), abl_accs, color=bar_colors, width=0.58)
        ax1.set_xticks(np.arange(len(abl_labels)))
        ax1.set_xticklabels(abl_labels, fontsize=8.0)
        ax1.set_ylabel("Repeated-Span Accuracy (%)")
        ax1.set_ylim(0, 108)
        ax1.set_title("Two-Layer Causal Chain & L1 Backup Redundancy")
        ax1.grid(True, axis="y", alpha=0.3)

        offs_x = [r["offset"] for r in ood_by_offset]
        ax2.plot(offs_x, [r["acc_2layer"] * 100 for r in ood_by_offset], "o-", color="#1b9e77", linewidth=2.3, label="2-Layer Induction Model (Zero-Shot OOD)")
        ax2.plot(offs_x, [r["acc_1layer"] * 100 for r in ood_by_offset], "s--", color="#e7298a", linewidth=2.1, label="1-Layer Control Model")
        ax2.axhline(100.0 / vocab_size, color="#666666", linestyle=":", linewidth=1.0, label="Random Chance")
        ax2.axvline(15.5, color="#888888", linestyle="-.", linewidth=1.0, label="Max Train Offset (15)")
        ax2.set_xlabel("Unseen Repeat Offset (Interp: 10..12 | Extrap: 16..18)")
        ax2.set_ylabel("Repeated-Span Accuracy (%)")
        ax2.set_ylim(0, 106)
        ax2.set_title("Unseen Offset Generalization: Interpolation vs Abs-Pos Extrapolation")
        ax2.legend(fontsize=8.2, loc="center right")
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig3_causal_ablation_and_ood_gen.png", dpi=160)
        plt.close(fig)

    return {
        "config": {
            "vocab_size": vocab_size,
            "seq_len": seq_len,
            "span_len": span_len,
            "train_offsets": list(train_offsets),
            "ood_offsets": list(ood_offsets),
            "d_model": d_model,
            "steps": steps,
            "seed": seed,
        },
        "two_layer_final": {
            "rep_acc": ev_2l_final["rep_acc"],
            "rep_loss": ev_2l_final["rep_loss"],
            "icl_loss_drop": ev_2l_final["icl_loss_drop"],
            "ood_rep_acc": ev_2l_ood["rep_acc"],
            "l0_prev_tok_scores": l0_prev_scores,
            "l1_ind_scores": l1_ind_scores,
            "best_prev_head": best_prev_h,
            "best_ind_head": best_ind_h,
            "pair_k_comp": comp_grid["k_comp"][best_prev_h][best_ind_h],
            "pair_q_comp": comp_grid["q_comp"][best_prev_h][best_ind_h],
            "pair_v_comp": comp_grid["v_comp"][best_prev_h][best_ind_h],
            "ind_head_ov_copying": ind_ov_scores,
        },
        "one_layer_control_final": {
            "rep_acc": hist_1l["rep_acc"][-1],
            "rep_loss": hist_1l["rep_loss"][-1],
            "icl_loss_drop": hist_1l["icl_loss_drop"][-1],
            "ood_rep_acc": ev_1l_ood["rep_acc"],
        },
        "composition_grid": comp_grid,
        "ablations": ablation_rows,
        "ood_by_offset": ood_by_offset,
        "transition_summary": {
            "step_0_acc_2l": hist_2l["rep_acc"][0],
            "step_60_acc_2l": hist_2l["rep_acc"][min(4, len(hist_2l["rep_acc"]) - 1)],
            "final_acc_2l": hist_2l["rep_acc"][-1],
        },
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Exp A/B/C: 2-Layer Induction Head Phase Transition vs 1-Layer Control...")
    res = run_induction_replication(save_plot=True)
    t2 = res["two_layer_final"]
    t1 = res["one_layer_control_final"]
    print(f"  2-Layer Final : rep_acc={t2['rep_acc']:.2%}, OOD_acc={t2['ood_rep_acc']:.2%}, ICL_drop={t2['icl_loss_drop']:.3f} nats")
    print(f"  1-Layer Ctrl  : rep_acc={t1['rep_acc']:.2%}, OOD_acc={t1['ood_rep_acc']:.2%}, ICL_drop={t1['icl_loss_drop']:.3f} nats")
    print(
        f"  Identified Circuit: L0H{t2['best_prev_head']} (prev={t2['l0_prev_tok_scores'][t2['best_prev_head']]:.3f}) "
        f"-> L1H{t2['best_ind_head']} (ind={t2['l1_ind_scores'][t2['best_ind_head']]:.3f}) | "
        f"K-Comp={t2['pair_k_comp']:.3f} (Q={t2['pair_q_comp']:.3f}, V={t2['pair_v_comp']:.3f})"
    )
    print(
        f"  L1 Induction Head OV Copying: diag_top1={t2['ind_head_ov_copying']['diag_top1_rate']:.2%}, "
        f"eig_score={t2['ind_head_ov_copying']['eig_copying_score']:+.3f}"
    )
    print("  Causal Zero-Ablations:")
    for r in res["ablations"]:
        print(f"    Ablate {r['label']}: rep_acc={r['rep_acc_after_ablation']:.2%} (drop={r['acc_drop']:+.2%})")
    print("  Zero-Shot OOD Unseen Offsets:")
    for r in res["ood_by_offset"]:
        print(f"    offset={int(r['offset']):>2}: 2-Layer={r['acc_2layer']:6.2%} vs 1-Layer={r['acc_1layer']:6.2%}")

    out_json = ARTIFACTS_DIR / "unit_002_metrics.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {out_json}")
    print(f"Saved plots   -> {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
