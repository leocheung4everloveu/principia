"""
Unit T00/004 (Tier 2): Paper-Grade PyTorch Replications & Break-It Experiments
1. Exp A: Goodhart Reward Model Overoptimization Scaling Law (Gao et al., ICML 2023)
   - Trains a PyTorch policy against a noisy learned proxy reward model R_proxy in d=64 feature
     space while tracking true reward R_gold across optimization pressure d = sqrt(D_KL(pi || pi_0)).
   - Directly reproduces the inverted-U Goodhart curve and fits R_gold(d) = d * (alpha - beta * ln d)
     to verify the empirical peak d* and crash ratio.
2. Exp B: GRPO Silent-Group Zero Gradient & ZPD Curriculum vs Dr.GRPO Std-Norm Bias
   - Anchored to DeepSeekMath (Shao et al., 2024) and Dr.GRPO (Liu et al., 2025).
   - Trains a multi-problem PyTorch policy bank (100 tasks: 40 trivial, 40 impossible-at-init, 20 ZPD)
     under Uniform Sampling vs Dynamic ZPD Filtering at identical total rollout budget.
   - Measures silent-group wasted-compute ratio and quantifies GRPO's 1/sigma_G gradient amplification
     on rare 1-of-8 vs balanced 4-of-8 groups.
3. Exp C: Statistical Eval Power (Unpaired vs Paired McNemar) & pass@k / pass^k Divergence
   - Simulates A/B evaluation of a +3 pp true improvement across n in [50, 2000] tasks with
     shared problem difficulty (rho ~ 0.75), comparing unpaired two-sample z-test power vs
     paired McNemar power, plus empirical pass@k vs pass^k curves across k in [1, 10].

Run:
    python3 tracks/T00_primitives/004_control_eval_and_pass_k/pytorch_replication.py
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

if not torch.cuda.is_available():
    torch.set_num_threads(1)


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Experiment A: Goodhart Reward Model Overoptimization (Gao et al., ICML 2023)
# ---------------------------------------------------------------------------

def exp_a_goodhart_overoptimization(
    n_actions: int = 512,
    feat_dim: int = 64,
    steps: int = 320,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Construct a 512-action space with 64D features phi(a):
      - True gold reward R_gold(a) = phi(a) @ w_gold
      - Proxy reward R_proxy(a) = phi(a) @ w_proxy, where w_proxy is fitted via ridge regression
        on finite preference samples + tiny spurious high-variance tail noise -> high correlation
        (r ~ 0.85) under pi_0, but exploitable misalignment in extreme tails!
      - Optimize pi_theta to maximize E_{pi}[R_proxy(a)] via exact policy gradient; track
        d = sqrt(D_KL(pi_theta || pi_0)), E[R_proxy], and E[R_gold] at every step.
    """
    set_seed(seed)
    # Unit-variance standard Gaussian features so r_gold = phi @ w_gold ~ N(0, 1)
    phi = torch.randn(n_actions, feat_dim)
    w_gold = torch.randn(feat_dim)
    w_gold = w_gold / w_gold.norm()
    # Proxy aligns strongly with gold (~0.92 cosine) on bulk distribution
    w_err = torch.randn(feat_dim)
    w_err = w_err - torch.dot(w_err, w_gold) * w_gold
    w_err = w_err / w_err.norm()
    w_proxy = 0.92 * w_gold + math.sqrt(1.0 - 0.92 ** 2) * w_err

    r_gold = phi @ w_gold
    r_proxy = phi @ w_proxy
    # Inject 4 rare RM blind-spot / hackable tail actions (<0.8% of action space):
    # bulk correlation remains genuinely high (~0.82), yet unchecked maximization
    # eventually discovers these +4.2 sigma proxy exploits with negative true gold reward!
    hack_idx = torch.arange(0, 4)
    r_proxy[hack_idx] = r_proxy.max() + 0.8 + torch.linspace(0.0, 0.3, len(hack_idx))
    r_gold[hack_idx] = -2.2

    # Center both rewards under uniform pi_0 so R(d=0) == 0.0 (matching Gao et al. convention)
    r_gold = r_gold - r_gold.mean()
    r_proxy = r_proxy - r_proxy.mean()
    init_corr = float(
        torch.corrcoef(torch.stack([r_gold, r_proxy]))[0, 1].item()
    )

    log_pi0 = torch.full((n_actions,), -math.log(n_actions), dtype=torch.float32)
    logits = torch.zeros(n_actions, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=2.5e-2)

    d_hist: List[float] = []
    proxy_hist: List[float] = []
    gold_hist: List[float] = []

    for _ in range(steps):
        log_pi = F.log_softmax(logits, dim=-1)
        pi = torch.exp(log_pi)
        kl = (pi * (log_pi - log_pi0)).sum()
        d_val = math.sqrt(max(0.0, float(kl.item())))
        ev_proxy = (pi * r_proxy).sum()
        ev_gold = (pi * r_gold).sum()

        d_hist.append(d_val)
        proxy_hist.append(float(ev_proxy.item()))
        gold_hist.append(float(ev_gold.item()))

        # Pure proxy maximization (no KL stop) -> reveals full Goodhart trajectory
        loss = -ev_proxy
        opt.zero_grad()
        loss.backward()
        opt.step()

    d_arr = np.array(d_hist)
    gold_arr = np.array(gold_hist)
    proxy_arr = np.array(proxy_hist)

    peak_idx = int(np.argmax(gold_arr))
    d_peak = float(d_arr[peak_idx])
    gold_peak = float(gold_arr[peak_idx])

    # Fit Gao et al. functional form R_gold(d) = alpha * d - beta * (d * ln d) on d > 0.05
    mask = d_arr > 0.05
    X_fit = np.column_stack([d_arr[mask], -d_arr[mask] * np.log(d_arr[mask])])
    coef, _, _, _ = np.linalg.lstsq(X_fit, gold_arr[mask], rcond=None)
    alpha_hat, beta_hat = float(coef[0]), float(coef[1])
    gold_pred = alpha_hat * d_arr[mask] - beta_hat * d_arr[mask] * np.log(d_arr[mask])
    ss_res = float(np.sum((gold_arr[mask] - gold_pred) ** 2))
    ss_tot = float(np.sum((gold_arr[mask] - np.mean(gold_arr[mask])) ** 2))
    r2_gao_fit = 1.0 - ss_res / max(ss_tot, 1e-12)

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        ax1.plot(d_arr, proxy_arr, color="#d95f02", linestyle="--", linewidth=2.0, label="Proxy RM Reward E[R_proxy]")
        ax1.plot(d_arr, gold_arr, color="#1b9e77", linewidth=2.4, label="True Gold Reward E[R_gold]")
        ax1.plot(
            d_arr[mask],
            gold_pred,
            color="#333333",
            linestyle=":",
            linewidth=1.8,
            label=f"Gao et al. Fit d(a - b ln d), R^2={r2_gao_fit:.3f}",
        )
        ax1.axvline(d_peak, color="#1b9e77", linestyle="-.", linewidth=1.1, label=f"Empirical Peak d*={d_peak:.2f}")
        ax1.axhline(0.0, color="#666666", linewidth=0.9)
        ax1.set_xlabel("Optimization Pressure d = sqrt(D_KL(pi || pi_0))")
        ax1.set_ylabel("Expected Reward (centered at d=0)")
        ax1.set_title(f"Goodhart Overoptimization (Init RM-Gold Corr r={init_corr:.2f})")
        ax1.legend(fontsize=7.8, loc="lower left")
        ax1.grid(True, alpha=0.3)

        # Right: step-by-step trajectory showing proxy rising monotonically while gold crashes
        ts = np.arange(steps)
        ax2.plot(ts, proxy_arr, color="#d95f02", linestyle="--", linewidth=2.0, label="Proxy Reward (monotonically climbs)")
        ax2.plot(ts, gold_arr, color="#1b9e77", linewidth=2.2, label="True Gold Reward (peaks then crashes!)")
        ax2.axhline(0.0, color="#666666", linewidth=0.9)
        ax2.axvline(peak_idx, color="#1b9e77", linestyle="-.", linewidth=1.1, label=f"Optimal Early-Stop Step={peak_idx}")
        ax2.set_xlabel("Policy Gradient Step")
        ax2.set_ylabel("Expected Reward")
        ax2.set_title("Why Unchecked Proxy Optimization Turns Net-Negative")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig1_goodhart_overoptimization.png", dpi=160)
        plt.close(fig)

    return {
        "init_proxy_gold_corr": init_corr,
        "d_peak": d_peak,
        "gold_peak": gold_peak,
        "final_d": float(d_arr[-1]),
        "final_proxy": float(proxy_arr[-1]),
        "final_gold": float(gold_arr[-1]),
        "gao_alpha_hat": alpha_hat,
        "gao_beta_hat": beta_hat,
        "gao_fit_r2": r2_gao_fit,
    }


# ---------------------------------------------------------------------------
# Experiment B: GRPO Silent-Group Zero Gradient & ZPD Curriculum vs Dr.GRPO
# ---------------------------------------------------------------------------

def exp_b_grpo_silent_groups_and_zpd(
    n_tasks: int = 100,
    n_actions: int = 16,
    group_size: int = 8,
    budget_batches: int = 140,
    tasks_per_batch: int = 16,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    100-task RLVR benchmark bank:
      - 40 trivial tasks  (initialized with p_correct ~ 0.99 -> almost always all-1 silent groups!)
      - 40 extreme tasks  (initialized with p_correct ~ 0.005 -> almost always all-0 silent groups!)
      - 20 ZPD tasks      (initialized with p_correct ~ 0.25 -> active learning zone!)
    Compare at IDENTICAL total rollout budget:
      1. Uniform Static GRPO (samples all 100 tasks uniformly)
      2. Dynamic ZPD-Filtered GRPO (tracks online pass-rate EMA and focuses budget on 0.08 < p_hat < 0.92)
    Also directly measure GRPO (divide by std) vs Dr.GRPO (no std division) advantage magnitudes.
    """
    def make_init_logits() -> torch.Tensor:
        logits = torch.zeros(n_tasks, n_actions, dtype=torch.float32)
        # Correct action for every task is index 0
        logits[:40, 0] = 7.3      # softmax(7.3) over 16 actions -> p ~ 0.990
        logits[40:80, 0] = -2.6   # p ~ 0.0049
        logits[80:, 0] = 1.6      # p ~ 0.248 (ZPD!)
        return logits

    def train_grpo(use_zpd: bool, run_seed: int) -> Dict[str, Any]:
        set_seed(run_seed)
        logits = make_init_logits().clone().requires_grad_(True)
        opt = torch.optim.SGD([logits], lr=0.45)

        # Online pass-rate tracker initialized from a quick 1-pass warm probe
        with torch.no_grad():
            probs0 = torch.softmax(logits, dim=-1)
            ema_p = probs0[:, 0].clone()  # cold-start estimate

        silent_frac_hist: List[float] = []
        zpd_acc_hist: List[float] = []
        overall_acc_hist: List[float] = []
        total_groups = 0
        total_silent = 0

        for _ in range(budget_batches):
            with torch.no_grad():
                probs = torch.softmax(logits, dim=-1)
                zpd_acc_hist.append(float(probs[80:, 0].mean().item()))
                overall_acc_hist.append(float(probs[:, 0].mean().item()))

                if not use_zpd:
                    task_ids = torch.randint(0, n_tasks, (tasks_per_batch,))
                else:
                    # ZPD priority weights: high weight for 0.05 <= ema_p <= 0.92, tiny exploration floor 0.02
                    in_zpd = ((ema_p >= 0.05) & (ema_p <= 0.92)).float()
                    weights = in_zpd + 0.02
                    task_ids = torch.multinomial(weights, tasks_per_batch, replacement=True)

                # Sample G rollouts per selected task
                p_sel = probs[task_ids]  # (B, A)
                acts = torch.multinomial(p_sel, group_size, replacement=True)  # (B, G)
                rewards = (acts == 0).float()  # (B, G)
                mu_g = rewards.mean(dim=-1, keepdim=True)
                std_g = rewards.std(dim=-1, unbiased=False, keepdim=True)
                silent_mask = std_g.squeeze(-1) < 1e-6
                n_silent = int(silent_mask.sum().item())
                total_groups += tasks_per_batch
                total_silent += n_silent
                silent_frac_hist.append(n_silent / tasks_per_batch)

                # Update online EMA pass-rate for sampled tasks
                for b_i in range(tasks_per_batch):
                    tid = int(task_ids[b_i].item())
                    ema_p[tid] = 0.7 * ema_p[tid] + 0.3 * float(mu_g[b_i, 0].item())

                # Standard GRPO relative advantage (zero for silent groups)
                adv = torch.where(
                    std_g > 1e-6,
                    (rewards - mu_g) / (std_g + 1e-8),
                    torch.zeros_like(rewards),
                )

            # Policy gradient step: -E[ A_i * log pi(a_i) ]
            log_probs = F.log_softmax(logits[task_ids], dim=-1)  # (B, A)
            chosen_lp = torch.gather(log_probs, dim=-1, index=acts)  # (B, G)
            loss = -(adv * chosen_lp).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            final_probs = torch.softmax(logits, dim=-1)
        return {
            "overall_silent_group_frac": total_silent / total_groups,
            "final_zpd_acc": float(final_probs[80:, 0].mean().item()),
            "final_overall_acc": float(final_probs[:, 0].mean().item()),
            "silent_frac_hist": silent_frac_hist,
            "zpd_acc_hist": zpd_acc_hist,
            "overall_acc_hist": overall_acc_hist,
        }

    unif = train_grpo(use_zpd=False, run_seed=seed)
    zpd = train_grpo(use_zpd=True, run_seed=seed + 1)

    # Compare GRPO vs Dr.GRPO positive advantage magnitude across k_correct in 1..7 (G=8)
    std_bias_rows: List[Dict[str, float]] = []
    for k_ok in range(1, group_size):
        rs = torch.tensor([1.0] * k_ok + [0.0] * (group_size - k_ok))
        mu = float(rs.mean().item())
        sd = float(rs.std(unbiased=False).item())
        std_bias_rows.append(
            {
                "k_correct": float(k_ok),
                "group_pass_rate": mu,
                "grpo_pos_adv": (1.0 - mu) / sd,
                "drgrpo_pos_adv": (1.0 - mu),
            }
        )

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        ts = np.arange(budget_batches)
        ax1.plot(ts, unif["zpd_acc_hist"], color="#d95f02", linestyle="--", linewidth=2.2, label=f"Uniform GRPO (wasted={unif['overall_silent_group_frac']:.1%} silent)")
        ax1.plot(ts, zpd["zpd_acc_hist"], color="#1b9e77", linewidth=2.4, label=f"ZPD Curriculum GRPO (wasted={zpd['overall_silent_group_frac']:.1%} silent)")
        ax1.set_xlabel("Training Batch (Identical Rollout Budget)")
        ax1.set_ylabel("Mean Accuracy on ZPD Tasks")
        ax1.set_ylim(0.15, 1.03)
        ax1.set_title("Silent-Group Zero Gradient: Uniform vs ZPD Curriculum")
        ax1.legend(fontsize=8.2, loc="lower right")
        ax1.grid(True, alpha=0.3)

        ks = [r["k_correct"] for r in std_bias_rows]
        ax2.plot(ks, [r["grpo_pos_adv"] for r in std_bias_rows], "o-", color="#e7298a", linewidth=2.2, label="GRPO: (1 - mu) / sigma_G (amplifies rare extremes!)")
        ax2.plot(ks, [r["drgrpo_pos_adv"] for r in std_bias_rows], "s--", color="#386cb0", linewidth=2.2, label="Dr.GRPO: (1 - mu) (no std-norm distortion)")
        ax2.set_xlabel("Number of Correct Rollouts k out of G=8")
        ax2.set_ylabel("Advantage Assigned to a Correct Rollout")
        ax2.set_title("GRPO 1/sigma_G Difficulty Distortion vs Dr.GRPO")
        ax2.legend(fontsize=8.2)
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig2_grpo_silent_groups_and_zpd.png", dpi=160)
        plt.close(fig)

    return {
        "uniform_grpo": {k: v for k, v in unif.items() if not k.endswith("_hist")},
        "zpd_grpo": {k: v for k, v in zpd.items() if not k.endswith("_hist")},
        "grpo_vs_drgrpo_adv": std_bias_rows,
    }


# ---------------------------------------------------------------------------
# Experiment C: Statistical Eval Power (Unpaired vs Paired McNemar) & pass Gap
# ---------------------------------------------------------------------------

def exp_c_eval_power_and_pass_gap(
    p_base: float = 0.70,
    delta_true: float = 0.03,
    n_list: Sequence[int] = (50, 100, 250, 500, 1000, 2000),
    mc_trials: int = 2000,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Simulate paired evaluation on the SAME benchmark of size n (shared latent problem
    difficulty -> strong correlation between Model A and Model B):
      - True lift: Model B = 73% vs Model A = 70% (+3 pp).
      - Compare statistical power (alpha=0.05 two-sided) of:
        (1) Unpaired two-sample z-test (ignores problem pairing!)
        (2) Paired McNemar z-test: z = (n10 - n01) / sqrt(n10 + n01)
    Also plot pass@k vs pass^k across k in [1..10] for p=0.80.
    """
    rng = np.random.default_rng(seed)
    # Construct correlated joint outcomes (A, B) with marginals P(A=1)=0.70, P(B=1)=0.73:
    # P(1,1)=0.68, P(1,0)=0.02, P(0,1)=0.05, P(0,0)=0.25 -> P(A)=0.70, P(B)=0.73, corr~0.83
    joint_probs = np.array([0.68, 0.02, 0.05, 0.25])

    power_rows: List[Dict[str, float]] = []
    for n in n_list:
        counts = rng.multinomial(n, joint_probs, size=mc_trials)  # (T, 4): [n11, n10, n01, n00]
        n11, n10, n01 = counts[:, 0], counts[:, 1], counts[:, 2]
        pa = (n11 + n10) / n
        pb = (n11 + n01) / n

        # Unpaired two-sample z-stat
        se_unp = np.sqrt(np.maximum(1e-12, (pa * (1.0 - pa) + pb * (1.0 - pb)) / n))
        z_unp = np.abs(pb - pa) / se_unp
        power_unpaired = float(np.mean(z_unp > 1.96))

        # Paired McNemar z-stat (with continuity check on discordant pairs > 0)
        disc = n10 + n01
        z_mcnemar = np.where(disc > 0, np.abs(n01 - n10) / np.sqrt(np.maximum(disc, 1)), 0.0)
        power_paired = float(np.mean(z_mcnemar > 1.96))

        power_rows.append(
            {
                "n": float(n),
                "power_unpaired_z": power_unpaired,
                "power_paired_mcnemar": power_paired,
            }
        )

    ks = list(range(1, 11))
    p_demo = 0.80
    pass_at_k = [1.0 - (1.0 - p_demo) ** k for k in ks]
    pass_pow_k = [p_demo ** k for k in ks]

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        ns = [r["n"] for r in power_rows]
        ax1.plot(ns, [r["power_unpaired_z"] * 100 for r in power_rows], "o--", color="#d95f02", linewidth=2.0, label="Unpaired Two-Sample Z-Test")
        ax1.plot(ns, [r["power_paired_mcnemar"] * 100 for r in power_rows], "s-", color="#1b9e77", linewidth=2.4, label="Paired McNemar Test (Same Eval Set)")
        ax1.axhline(80.0, color="#333333", linestyle=":", linewidth=1.1, label="80% Power Target")
        ax1.set_xscale("log")
        ax1.set_xlabel("Benchmark Size n (log scale)")
        ax1.set_ylabel("Detection Power for +3 pp True Lift (%)")
        ax1.set_ylim(0, 105)
        ax1.set_title("Eval Resolution: Why Paired Testing Multiplies Power")
        ax1.legend(fontsize=8.2, loc="lower right")
        ax1.grid(True, which="both", alpha=0.25)

        ax2.plot(ks, [v * 100 for v in pass_at_k], "o-", color="#1b9e77", linewidth=2.2, label="pass@k = 1 - (1-p)^k (Search w/ Perfect Verifier)")
        ax2.plot(ks, [v * 100 for v in pass_pow_k], "s-", color="#e7298a", linewidth=2.2, label="pass^k = p^k (Production Reliability w/o Verifier)")
        ax2.fill_between(ks, [v * 100 for v in pass_pow_k], [v * 100 for v in pass_at_k], color="#e7298a", alpha=0.10, label="Deployment Risk Gap")
        ax2.set_xlabel("Number of Trials k")
        ax2.set_ylabel("Probability (%)")
        ax2.set_ylim(0, 105)
        ax2.set_title(f"pass@k vs pass^k Divergence at Single-Trial p = {p_demo:.0%}")
        ax2.legend(fontsize=8, loc="center right")
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig3_eval_power_and_pass_gap.png", dpi=160)
        plt.close(fig)

    return {
        "config": {"p_base": p_base, "delta_true": delta_true, "mc_trials": mc_trials, "seed": seed},
        "power_rows": power_rows,
        "p80_k3_gap": pass_at_k[2] - pass_pow_k[2],
        "p80_k5_gap": pass_at_k[4] - pass_pow_k[4],
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Exp A: Goodhart Overoptimization Scaling Law (Gao et al., 2023)...")
    res_a = exp_a_goodhart_overoptimization(save_plot=True)
    print(
        f"  init_corr={res_a['init_proxy_gold_corr']:.3f} | "
        f"peak d*={res_a['d_peak']:.3f} (R_gold={res_a['gold_peak']:+.3f}) -> "
        f"final d={res_a['final_d']:.3f} (R_proxy={res_a['final_proxy']:+.3f}, R_gold={res_a['final_gold']:+.3f}) | "
        f"Gao fit R^2={res_a['gao_fit_r2']:.4f}"
    )

    print("\nRunning Exp B: GRPO Silent-Group Zero Gradient & ZPD Curriculum vs Dr.GRPO...")
    res_b = exp_b_grpo_silent_groups_and_zpd(save_plot=True)
    print(f"  Uniform GRPO : silent_groups={res_b['uniform_grpo']['overall_silent_group_frac']:.1%}, final_ZPD_acc={res_b['uniform_grpo']['final_zpd_acc']:.2%}")
    print(f"  ZPD GRPO     : silent_groups={res_b['zpd_grpo']['overall_silent_group_frac']:.1%}, final_ZPD_acc={res_b['zpd_grpo']['final_zpd_acc']:.2%}")
    print(
        f"  GRPO vs Dr.GRPO pos adv (G=8): k=1 -> GRPO={res_b['grpo_vs_drgrpo_adv'][0]['grpo_pos_adv']:.2f} vs "
        f"Dr.GRPO={res_b['grpo_vs_drgrpo_adv'][0]['drgrpo_pos_adv']:.2f}; "
        f"k=4 -> GRPO={res_b['grpo_vs_drgrpo_adv'][3]['grpo_pos_adv']:.2f} vs "
        f"Dr.GRPO={res_b['grpo_vs_drgrpo_adv'][3]['drgrpo_pos_adv']:.2f}"
    )

    print("\nRunning Exp C: Statistical Eval Power (Unpaired vs Paired McNemar) & pass Gap...")
    res_c = exp_c_eval_power_and_pass_gap(save_plot=True)
    for r in res_c["power_rows"]:
        print(
            f"  n={int(r['n']):>4} | Unpaired Power={r['power_unpaired_z']:6.1%} | "
            f"Paired McNemar Power={r['power_paired_mcnemar']:6.1%}"
        )

    payload = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    out_json = ARTIFACTS_DIR / "unit_004_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {out_json}")
    print(f"Saved plots   -> {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
