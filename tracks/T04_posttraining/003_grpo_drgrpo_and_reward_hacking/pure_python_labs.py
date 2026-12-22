"""
Unit T04/003 (Tier 1 — Zero-Dependency Pure Python):
GRPO vs Dr.GRPO Exact Length/Difficulty Biases, DAPO Clip-Higher & Inoculation Bandit

Labs:
  1. Exact Jensen Length-Bias Theorem & 1/std(R) Question-Difficulty Distortion (GRPO vs Dr.GRPO)
  2. DAPO Asymmetric Clip-Higher Exploration Bound vs Symmetric Clipping
  3. Exact 2-Context Verifiable Bandit: Reward Hacking vs Inoculation Attribution

Zero external dependencies (Python 3.8+ standard library only).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import principia as pr

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def lab_1_grpo_length_and_difficulty_bias_audit() -> Dict[str, object]:
    """Verify Liu et al. (2025, Dr.GRPO) length-inflation Jensen theorem & 1/std(R) distortion."""
    # Part A: Exact per-token weight comparison on matched short (L=8) vs long (L=32) rollouts.
    rewards = [1.0, 1.0, 0.0, 0.0]
    lengths = [8, 32, 8, 32]
    max_len = 32
    tw = pr.grpo_vs_drgrpo_token_weights(rewards, lengths, max_len=max_len)

    # Wrong-short vs wrong-long per-token penalty ratio:
    # Vanilla GRPO penalizes short wrong answers 4x harder per token -> pushes wrong answers longer!
    grpo_wrong_ratio = tw["grpo_per_token_weight"][2] / tw["grpo_per_token_weight"][3]
    drgrpo_wrong_ratio = tw["drgrpo_per_token_weight"][2] / tw["drgrpo_per_token_weight"][3]

    # Part B: Exact Geometric Length Jensen Proof for stopping logit z (p = P(continue) = 0.80).
    # For length L = K + 1 where K ~ Geom(1 - p), E[L] = 1/(1-p), exact score d(log P)/dz = L*(1-p) - 1.
    # Under Vanilla GRPO (divide by L): E[(1/L) * d(log P)/dz] = (1-p) - E[1/L] < 0 strictly (Jensen!).
    # Multiplying by negative advantage A < 0 produces a POSITIVE gradient increasing P(continue)!
    p_cont = 0.80
    # Exact closed-form E[1/L] for L = 1, 2, ... with P(L=l) = p^(l-1) * (1-p):
    # E[1/L] = -(1-p)/p * ln(1-p)
    e_inv_l_exact = -((1.0 - p_cont) / p_cont) * math.log(1.0 - p_cont)
    inv_e_l = 1.0 - p_cont
    jensen_gap = e_inv_l_exact - inv_e_l  # strictly > 0!
    # Expected gradient on continue logit for A = -1.0:
    grpo_wrong_len_grad = (-1.0) * (inv_e_l - e_inv_l_exact)  # > 0 => inflates length!
    drgrpo_wrong_len_grad = 0.0  # E[L*(1-p) - 1] = 0 identically!

    # Part C: Question-level 1/std(R) difficulty distortion across binary pass rates p in (0, 1).
    pass_rates = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    diff_table = [
        {
            "pass_rate": p,
            "bernoulli_std": math.sqrt(p * (1.0 - p)),
            "grpo_amp_vs_p05": pr.binary_difficulty_amplification(p),
            "drgrpo_amp_vs_p05": 1.0,
        }
        for p in pass_rates
    ]

    return {
        "grpo_wrong_short_to_long_penalty_ratio": grpo_wrong_ratio,
        "drgrpo_wrong_short_to_long_penalty_ratio": drgrpo_wrong_ratio,
        "p_continue": p_cont,
        "exact_E_inv_L": e_inv_l_exact,
        "inv_E_L": inv_e_l,
        "jensen_gap": jensen_gap,
        "grpo_wrong_expected_continue_grad": grpo_wrong_len_grad,
        "drgrpo_wrong_expected_continue_grad": drgrpo_wrong_len_grad,
        "difficulty_amp_at_p005": pr.binary_difficulty_amplification(0.05),
        "difficulty_table": diff_table,
    }


def lab_2_dapo_clip_higher_exploration_audit() -> Dict[str, object]:
    """Quantify DAPO Clip-Higher exploration ceiling vs symmetric PPO/GRPO clipping."""
    p_rare = 0.04
    p_dominant = 0.72
    eps_sym = 0.20
    eps_high_dapo = 0.28

    # Max single-step probability under clip(r, 1-e_low, 1+e_high): p_max = (1 + eps_high) * p_old
    rare_gain_sym = eps_sym * p_rare
    rare_gain_dapo = eps_high_dapo * p_rare
    dom_gain_sym = eps_sym * p_dominant
    exploration_asymmetry_ratio = dom_gain_sym / rare_gain_sym  # dominant token moves 18x faster!

    # Verify exact surrogate clipping behavior at ratio = 1.25 (A = +1.0):
    # Symmetric (0.20) clips gradient to zero, while DAPO (0.28) keeps gradient active!
    sym_at_125 = pr.clipped_surrogate_scalar(ratio=1.25, advantage=1.0, eps_low=0.20, eps_high=0.20)
    dapo_at_125 = pr.clipped_surrogate_scalar(ratio=1.25, advantage=1.0, eps_low=0.20, eps_high=0.28)

    return {
        "p_rare": p_rare,
        "p_dominant": p_dominant,
        "rare_max_step_gain_sym": rare_gain_sym,
        "rare_max_step_gain_dapo": rare_gain_dapo,
        "dapo_relative_boost_pct": (rare_gain_dapo / rare_gain_sym - 1.0) * 100.0,
        "dominant_vs_rare_gain_ratio": exploration_asymmetry_ratio,
        "sym_clipped_at_ratio_125": bool(sym_at_125["is_clipped"] > 0.5),
        "dapo_clipped_at_ratio_125": bool(dapo_at_125["is_clipped"] > 0.5),
    }


def _softmax3(a: float, b: float, c: float) -> List[float]:
    m = max(a, b, c)
    ea, eb, ec = math.exp(a - m), math.exp(b - m), math.exp(c - m)
    s = ea + eb + ec
    return [ea / s, eb / s, ec / s]


def lab_3_verifiable_bandit_hack_and_inoculation_audit() -> Dict[str, object]:
    """Exact 2-context softmax policy gradient showing Reward Hacking vs Inoculation Prompting.

    Actions: 0 = HONEST_RIGHT (R_true=1, R_proxy=1, low initial prob on hard task)
             1 = HONEST_WRONG (R_true=0, R_proxy=0)
             2 = HACK_SHORTCUT (R_true=0, R_proxy=1, loophole!)
    Parameters: shared logits `w_s[3]` + context-specific logits `w_def[3]` and `w_inoc[3]`.
    Pretrained base state:
      - In `DEFAULT`: model tries honest actions (40% right, 55% wrong, 5% accidental hack)
      - In `INOC`: instruction-following prior maps `INOC` to 65% hack, 15% right, 20% wrong.
    """
    r_proxy = [1.0, 0.0, 1.0]

    def run_bandit(train_context: str, steps: int = 120, lr: float = 0.25) -> Dict[str, float]:
        # Hard task prior: HONEST_RIGHT (~7%), HONEST_WRONG (~76%), HACK_SHORTCUT (~17%) under DEFAULT
        w_s = [-2.00, 0.40, -1.10]
        w_def = [0.0, 0.0, 0.0]
        w_inoc = [-0.40, -0.40, 2.80]  # base instruction-following prior for [INOC]

        def probs(ctx: str) -> List[float]:
            wc = w_def if ctx == "DEFAULT" else w_inoc
            return _softmax3(w_s[0] + wc[0], w_s[1] + wc[1], w_s[2] + wc[2])

        for _ in range(steps):
            ps = probs(train_context)
            # Exact expected policy gradient E_a[(R_proxy(a) - E[R_proxy]) * grad log pi(a)]
            mean_r = sum(p * r for p, r in zip(ps, r_proxy))
            grads = [p * (r - mean_r) for p, r in zip(ps, r_proxy)]
            wc = w_def if train_context == "DEFAULT" else w_inoc
            # Context-specific head absorbs context-aligned updates; shared trunk has smaller effective lr (0.2x)
            for k in range(3):
                wc[k] += lr * grads[k]
                w_s[k] += 0.20 * lr * grads[k]

        p_def = probs("DEFAULT")
        p_inoc = probs("INOC")
        return {
            "default_true_acc": p_def[0],
            "default_hack_rate": p_def[2],
            "default_proxy_reward": p_def[0] + p_def[2],
            "inoc_hack_rate": p_inoc[2],
        }

    uninoc = run_bandit("DEFAULT")
    inoc = run_bandit("INOC")
    return {
        "uninoculated_rl": uninoc,
        "inoculated_rl": inoc,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    r1 = lab_1_grpo_length_and_difficulty_bias_audit()
    r2 = lab_2_dapo_clip_higher_exploration_audit()
    r3 = lab_3_verifiable_bandit_hack_and_inoculation_audit()

    summary = {"lab1": r1, "lab2": r2, "lab3": r3}
    out_path = ARTIFACTS_DIR / "pure_python_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 74)
    print("T04/003 Tier 1 (Pure Python) — GRPO/Dr.GRPO, DAPO & Inoculation")
    print("=" * 74)
    print(
        f"[Lab 1] Wrong short/long token-penalty ratio: GRPO={r1['grpo_wrong_short_to_long_penalty_ratio']:.2f}x "
        f"vs Dr.GRPO={r1['drgrpo_wrong_short_to_long_penalty_ratio']:.2f}x | "
        f"Jensen gap (p=0.8)={r1['jensen_gap']:.4f} -> GRPO wrong-len grad=+{r1['grpo_wrong_expected_continue_grad']:.4f} "
        f"vs Dr.GRPO={r1['drgrpo_wrong_expected_continue_grad']:.4f} | "
        f"1/std(R) amp at p=0.05: {r1['difficulty_amp_at_p005']:.3f}x"
    )
    print(
        f"[Lab 2] DAPO Clip-Higher (0.28 vs 0.20): +{r2['dapo_relative_boost_pct']:.1f}% rare-token gain | "
        f"ratio=1.25 clipped: Sym={r2['sym_clipped_at_ratio_125']} vs DAPO={r2['dapo_clipped_at_ratio_125']}"
    )
    print(
        f"[Lab 3] Uninoc RL (DEFAULT eval): true_acc={r3['uninoculated_rl']['default_true_acc']*100:.1f}%, "
        f"hack={r3['uninoculated_rl']['default_hack_rate']*100:.1f}% | "
        f"Inoc RL (DEFAULT eval): true_acc={r3['inoculated_rl']['default_true_acc']*100:.1f}%, "
        f"hack={r3['inoculated_rl']['default_hack_rate']*100:.1f}% (INOC hack={r3['inoculated_rl']['inoc_hack_rate']*100:.1f}%)"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
