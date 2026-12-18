"""
Unit T00/002 (Tier 2): Paper-Grade PyTorch Replications & Break-It Experiments
1. Exp A: Forward KL vs Reverse KL on a Bimodal Teacher with Capacity-Limited Student
   - Anchored to Cover & Thomas Ch. 2 and MiniLLM (Gu et al., ICLR 2024, arXiv:2306.08543).
   - Fits a unimodal Gaussian Q_theta = N(mu, sigma^2) to a bimodal teacher
     P = 0.5 N(-3, 0.55^2) + 0.5 N(+3, 0.55^2) via gradient descent:
     * Forward KL -> Mode-Covering (mu ~ 0, sigma ~ 3.05, ~26% hallucination mass in valley |x|<=1).
     * Reverse KL (reparameterized) -> Mode-Seeking (locks onto +3 or -3, <0.05% valley mass).
     * Break-It: Detached-sample Reverse KL (forgetting pathwise gradient) fails to move mu at all!
2. Exp B: Schulman k1 / k2 / k3 KL Estimators — Value Bias vs Direct Autograd Gradient Trap
   - Anchored to Schulman (2020) and DeepSeekMath / GRPO (arXiv:2402.03300, Eq. 4).
   - Sweeps true KL on a 128-token categorical policy to verify k1/k2/k3 mean & variance.
   - Break-It Optimization Lab: Directly calling `.backward()` on on-policy detached samples:
     * k1.mean().backward() has ZERO expected gradient -> random-walk divergence!
     * k2.mean().backward() gives exact unbiased gradient of REVERSE KL D_KL(pi || pi_ref)!
     * k3.mean().backward() gives exact unbiased gradient of FORWARD KL D_KL(pi_ref || pi)!
     (Crucial distinction between k3's value estimator vs its direct autograd gradient!)
3. Exp C: Rare-Base-Rate Bayesian Verifier Poisoning in Iterative Rejection-Sampling RL
   - Anchored to MacKay Ch. 2-3 & hard-tail RLVR.
   - Trains a 100-action categorical policy from p_0 = 1% base rate under four verifiers:
     FP in {0.0%, 0.05%, 1.0% ("99%-accurate LLM judge"), 5.0%}.
   - Empirically demonstrates that a 99%-accurate judge (FP=1%) poisons policy convergence,
     while FP <= 0.05% cleanly drives accuracy above 95%.

Run:
    python3 tracks/T00_primitives/002_info_theory_kl_and_bayes/pytorch_replication.py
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

# Lesson learned from T00/001 Mistake #4: avoid OpenMP futex contention on small CPU tensors
if not torch.cuda.is_available():
    torch.set_num_threads(1)


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Experiment A: Forward KL vs Reverse KL on Bimodal Teacher (MiniLLM Intuition)
# ---------------------------------------------------------------------------

def _bimodal_log_prob(x: torch.Tensor, mu1: float = -3.0, mu2: float = 3.0, std: float = 0.55) -> torch.Tensor:
    log_norm = -0.5 * math.log(2.0 * math.pi) - math.log(std)
    lp1 = log_norm - 0.5 * ((x - mu1) / std).pow(2) + math.log(0.5)
    lp2 = log_norm - 0.5 * ((x - mu2) / std).pow(2) + math.log(0.5)
    return torch.logaddexp(lp1, lp2)


def _sample_bimodal(n: int, mu1: float = -3.0, mu2: float = 3.0, std: float = 0.55) -> torch.Tensor:
    comp = (torch.rand(n) < 0.5).float()
    means = comp * mu1 + (1.0 - comp) * mu2
    return means + torch.randn(n) * std


def _gauss_log_prob(x: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    std = torch.exp(log_std)
    return -0.5 * math.log(2.0 * math.pi) - log_std - 0.5 * ((x - mu) / std).pow(2)


def _valley_mass(mu: float, std: float, half_width: float = 1.0) -> float:
    """Exact probability mass of N(mu, std^2) inside the forbidden valley [-1, +1]."""
    def phi(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    return phi((half_width - mu) / std) - phi((-half_width - mu) / std)


def exp_a_forward_vs_reverse_kl(
    steps: int = 800,
    batch_size: int = 512,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """Compare Forward KL, Reparameterized Reverse KL, and Broken (Detached) Reverse KL."""

    def fit_student(mode: str, init_mu: float, init_log_std: float = 0.0, run_seed: int = 42) -> Dict[str, Any]:
        set_seed(run_seed)
        mu = torch.tensor(init_mu, dtype=torch.float32, requires_grad=True)
        log_std = torch.tensor(init_log_std, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([mu, log_std], lr=3e-2)

        mu_hist: List[float] = []
        std_hist: List[float] = []
        for _ in range(steps):
            if mode == "forward_kl":
                # Sample x ~ P, minimize E_P[ -log Q_theta(x) ]
                x = _sample_bimodal(batch_size)
                loss = -_gauss_log_prob(x, mu, log_std).mean()
            elif mode == "reverse_kl_reparam":
                # Reparameterized x = mu + std * eps, minimize E_Q[ log Q_theta(x) - log P(x) ]
                eps = torch.randn(batch_size)
                x = mu + torch.exp(log_std) * eps
                loss = (_gauss_log_prob(x, mu, log_std) - _bimodal_log_prob(x)).mean()
            elif mode == "reverse_kl_broken_detach":
                # Break-It: forget pathwise/REINFORCE gradient by detaching x ~ Q_theta
                with torch.no_grad():
                    x = mu + torch.exp(log_std) * torch.randn(batch_size)
                # E_Q[ grad log Q(x) ] == 0 -> pure noise, no signal from P(x)!
                loss = (_gauss_log_prob(x, mu, log_std) - _bimodal_log_prob(x)).mean()
            else:
                raise ValueError(f"Unknown mode: {mode}")

            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_std.clamp_(-2.5, 2.5)
            mu_hist.append(float(mu.item()))
            std_hist.append(float(torch.exp(log_std).item()))

        final_mu = float(mu.item())
        final_std = float(torch.exp(log_std).item())
        return {
            "mode": mode,
            "init_mu": init_mu,
            "final_mu": final_mu,
            "final_std": final_std,
            "valley_hallucination_mass": _valley_mass(final_mu, final_std, half_width=1.0),
            "mu_hist": mu_hist,
            "std_hist": std_hist,
        }

    fwd = fit_student("forward_kl", init_mu=1.0, init_log_std=0.0, run_seed=seed)
    rev_pos = fit_student("reverse_kl_reparam", init_mu=0.6, init_log_std=0.0, run_seed=seed + 1)
    rev_neg = fit_student("reverse_kl_reparam", init_mu=-0.6, init_log_std=0.0, run_seed=seed + 2)
    rev_broken = fit_student("reverse_kl_broken_detach", init_mu=0.6, init_log_std=0.0, run_seed=seed + 3)

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        xs = torch.linspace(-6.5, 6.5, 600)
        p_pdf = torch.exp(_bimodal_log_prob(xs)).numpy()
        ax1.fill_between(xs.numpy(), p_pdf, alpha=0.18, color="#333333", label="Teacher P (Bimodal)")
        ax1.plot(xs.numpy(), p_pdf, color="#222222", linewidth=1.6)
        ax1.axvspan(-1.0, 1.0, color="#ffcccc", alpha=0.35, label="Forbidden Valley |x|<=1")

        for rec, color, ls, lbl in [
            (fwd, "#d95f02", "-", f"Forward KL (mu={fwd['final_mu']:.2f}, std={fwd['final_std']:.2f})"),
            (rev_pos, "#1b9e77", "-", f"Reverse KL +init (mu={rev_pos['final_mu']:.2f}, std={rev_pos['final_std']:.2f})"),
            (rev_neg, "#7570b3", "--", f"Reverse KL -init (mu={rev_neg['final_mu']:.2f}, std={rev_neg['final_std']:.2f})"),
        ]:
            q_pdf = torch.exp(
                _gauss_log_prob(xs, torch.tensor(rec["final_mu"]), torch.tensor(math.log(rec["final_std"])))
            ).numpy()
            ax1.plot(xs.numpy(), q_pdf, color=color, linestyle=ls, linewidth=2.1, label=lbl)

        ax1.set_xlabel("x")
        ax1.set_ylabel("Density")
        ax1.set_title("Mode-Covering (Forward KL) vs Mode-Seeking (Reverse KL)")
        ax1.legend(fontsize=7.8, loc="upper right")
        ax1.grid(True, alpha=0.3)

        ts = np.arange(1, steps + 1)
        ax2.plot(ts, fwd["mu_hist"], color="#d95f02", linewidth=2.0, label="Forward KL (collapses to valley mu=0)")
        ax2.plot(ts, rev_pos["mu_hist"], color="#1b9e77", linewidth=2.0, label="Reverse KL reparam (+0.6 -> +3.0)")
        ax2.plot(ts, rev_neg["mu_hist"], color="#7570b3", linestyle="--", linewidth=2.0, label="Reverse KL reparam (-0.6 -> -3.0)")
        ax2.plot(ts, rev_broken["mu_hist"], color="#e7298a", linestyle=":", linewidth=2.0, label="Break-It: Detached Reverse KL (drifts blindly)")
        ax2.axhline(3.0, color="#666666", linestyle="-.", linewidth=0.9)
        ax2.axhline(-3.0, color="#666666", linestyle="-.", linewidth=0.9)
        ax2.set_xlabel("Gradient Step")
        ax2.set_ylabel("Student Mean mu")
        ax2.set_title("Optimization Trajectory & Detached-Sample Failure")
        ax2.legend(fontsize=7.8, loc="center right")
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig1_forward_vs_reverse_kl.png", dpi=160)
        plt.close(fig)

    compact = []
    for rec in (fwd, rev_pos, rev_neg, rev_broken):
        compact.append({k: v for k, v in rec.items() if not k.endswith("_hist")})
    return {
        "config": {"steps": steps, "batch_size": batch_size, "seed": seed},
        "teacher_valley_mass": float(
            0.5 * _valley_mass(-3.0, 0.55, 1.0) + 0.5 * _valley_mass(3.0, 0.55, 1.0)
        ),
        "students": compact,
    }


# ---------------------------------------------------------------------------
# Experiment B: Schulman k1/k2/k3 Estimators & Direct Autograd Gradient Trap
# ---------------------------------------------------------------------------

def exp_b_kl_estimators_and_grad_trap(
    vocab_size: int = 128,
    mc_samples: int = 4000,
    opt_steps: int = 160,
    opt_batch: int = 256,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Part 1: Value estimation bias & variance of k1, k2, k3 across drift scales.
    Part 2 (Break-It): Direct `.backward()` on on-policy detached samples!
      - k1 -> E[grad] == 0 -> policy drifts wildly instead of returning to pi_ref!
      - k2 -> E[grad] == +grad D_KL(pi || pi_ref) [Reverse KL gradient]
      - k3 -> E[grad] == +grad D_KL(pi_ref || pi) [Forward KL gradient]
    We verify BOTH the exact cosine similarity against analytical Reverse/Forward KL
    gradients AND the full optimization trajectories.
    """
    set_seed(seed)
    ref_logits = torch.randn(vocab_size) * 1.2
    delta_dir = torch.randn(vocab_size)
    delta_dir = delta_dir / delta_dir.norm() * math.sqrt(vocab_size)

    # Part 1: Sweep drift alpha from 0.2 to 2.2
    sweep_rows: List[Dict[str, float]] = []
    alphas = (0.2, 0.5, 1.0, 1.5, 2.0)
    for idx, alpha in enumerate(alphas):
        set_seed(seed + idx)
        p_logits = ref_logits + alpha * delta_dir
        log_p_all = F.log_softmax(p_logits, dim=-1)
        log_q_all = F.log_softmax(ref_logits, dim=-1)
        p_probs = torch.exp(log_p_all)
        true_rev_kl = float((p_probs * (log_p_all - log_q_all)).sum().item())

        samples = torch.multinomial(p_probs, mc_samples, replacement=True)
        log_r = log_q_all[samples] - log_p_all[samples]
        r = torch.exp(log_r)
        k1 = -log_r
        k2 = 0.5 * log_r.pow(2)
        k3 = (r - 1.0) - log_r

        sweep_rows.append(
            {
                "alpha": float(alpha),
                "true_kl": true_rev_kl,
                "k1_mean": float(k1.mean().item()),
                "k1_std": float(k1.std().item()),
                "k2_mean": float(k2.mean().item()),
                "k2_std": float(k2.std().item()),
                "k3_mean": float(k3.mean().item()),
                "k3_std": float(k3.std().item()),
            }
        )

    # Part 2A: Exact gradient alignment check at alpha=1.2 with large MC batch (N=20000)
    set_seed(seed + 77)
    init_logits = (ref_logits + 1.2 * delta_dir).detach()
    log_q_fixed = F.log_softmax(ref_logits, dim=-1).detach()
    q_probs_fixed = torch.exp(log_q_fixed)

    # Analytical Reverse KL grad & Forward KL grad
    z_rev = init_logits.clone().requires_grad_(True)
    lp_rev = F.log_softmax(z_rev, dim=-1)
    exact_rev_kl_loss = (torch.exp(lp_rev) * (lp_rev - log_q_fixed)).sum()
    g_exact_rev = torch.autograd.grad(exact_rev_kl_loss, z_rev)[0]

    z_fwd = init_logits.clone().requires_grad_(True)
    lp_fwd = F.log_softmax(z_fwd, dim=-1)
    exact_fwd_kl_loss = (q_probs_fixed * (log_q_fixed - lp_fwd)).sum()
    g_exact_fwd = torch.autograd.grad(exact_fwd_kl_loss, z_fwd)[0]

    # Sample once from detached p_theta (standard on-policy rollout)
    with torch.no_grad():
        p_cur = torch.softmax(init_logits, dim=-1)
        big_samples = torch.multinomial(p_cur, 24000, replacement=True)

    grad_checks: Dict[str, Dict[str, float]] = {}
    for est_name in ("k1", "k2", "k3"):
        z = init_logits.clone().requires_grad_(True)
        lp = F.log_softmax(z, dim=-1)[big_samples]
        lq = log_q_fixed[big_samples]
        log_r = lq - lp
        if est_name == "k1":
            loss = (-log_r).mean()
        elif est_name == "k2":
            loss = (0.5 * log_r.pow(2)).mean()
        else:
            loss = (torch.exp(log_r) - 1.0 - log_r).mean()
        g_est = torch.autograd.grad(loss, z)[0]

        cos_rev = float(F.cosine_similarity(g_est, g_exact_rev, dim=0).item())
        cos_fwd = float(F.cosine_similarity(g_est, g_exact_fwd, dim=0).item())
        grad_checks[est_name] = {
            "grad_norm": float(g_est.norm().item()),
            "exact_rev_grad_norm": float(g_exact_rev.norm().item()),
            "exact_fwd_grad_norm": float(g_exact_fwd.norm().item()),
            "cos_with_exact_reverse_kl_grad": cos_rev,
            "cos_with_exact_forward_kl_grad": cos_fwd,
        }

    # Part 2B: Full optimization curves pulling pi_theta back to pi_ref
    curves: Dict[str, List[float]] = {}
    for est_name in ("k1", "k2", "k3"):
        set_seed(seed + 100)
        z = init_logits.clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=6e-2)
        kl_hist: List[float] = []
        for _ in range(opt_steps):
            with torch.no_grad():
                p_all = torch.softmax(z, dim=-1)
                true_kl = float((p_all * (F.log_softmax(z, dim=-1) - log_q_fixed)).sum().item())
                kl_hist.append(true_kl)
                batch_x = torch.multinomial(p_all, opt_batch, replacement=True)

            lp = F.log_softmax(z, dim=-1)[batch_x]
            lq = log_q_fixed[batch_x]
            log_r = lq - lp
            if est_name == "k1":
                loss = (-log_r).mean()
            elif est_name == "k2":
                loss = (0.5 * log_r.pow(2)).mean()
            else:
                loss = (torch.exp(log_r) - 1.0 - log_r).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        curves[est_name] = kl_hist

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        x_true = [r["true_kl"] for r in sweep_rows]
        ax1.plot(x_true, x_true, "k--", linewidth=1.2, label="True D_KL(P||Q)")
        ax1.errorbar(
            x_true,
            [r["k1_mean"] for r in sweep_rows],
            yerr=[r["k1_std"] / math.sqrt(100) for r in sweep_rows],
            marker="o",
            color="#e7298a",
            label="k1 = -log r (unbiased, huge std)",
        )
        ax1.plot(x_true, [r["k2_mean"] for r in sweep_rows], "s-", color="#7570b3", linewidth=2.0, label="k2 = 0.5(log r)^2 (BIASED at large KL)")
        ax1.plot(x_true, [r["k3_mean"] for r in sweep_rows], "^-", color="#1b9e77", linewidth=2.0, label="k3 = (r-1)-log r (unbiased, non-negative)")
        ax1.set_xlabel("True D_KL(P || Q) [nats]")
        ax1.set_ylabel("Estimated KL [nats]")
        ax1.set_title("Value Estimator Accuracy vs True KL (N=4000)")
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        steps_ax = np.arange(opt_steps)
        ax2.plot(steps_ax, curves["k1"], color="#e7298a", linewidth=2.0, label="k1.backward() [ZERO expected grad -> drifts!]")
        ax2.plot(steps_ax, curves["k2"], color="#7570b3", linewidth=2.0, label="k2.backward() [Exact Reverse-KL grad]")
        ax2.plot(steps_ax, curves["k3"], color="#1b9e77", linewidth=2.0, label="k3.backward() [Exact Forward-KL grad]")
        ax2.set_xlabel("Optimization Step")
        ax2.set_ylabel("True D_KL(pi_theta || pi_ref) [nats]")
        ax2.set_title("Break-It: Direct .backward() on Detached Rollouts")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        fig.savefig(ARTIFACTS_DIR / "fig2_kl_estimators_k1_k2_k3.png", dpi=160)
        plt.close(fig)

    return {
        "config": {"vocab_size": vocab_size, "mc_samples": mc_samples, "opt_steps": opt_steps, "seed": seed},
        "value_sweep": sweep_rows,
        "direct_autograd_checks": grad_checks,
        "final_true_kl_after_opt": {k: float(v[-1]) for k, v in curves.items()},
        "initial_true_kl_before_opt": float(curves["k1"][0]),
    }


# ---------------------------------------------------------------------------
# Experiment C: Rare-Base-Rate Bayesian Verifier Poisoning in Iterative RFT
# ---------------------------------------------------------------------------

def exp_c_bayes_verifier_poisoning(
    n_actions: int = 100,
    fp_rates: Sequence[float] = (0.0, 0.0005, 0.01, 0.05),
    eps_fn: float = 0.05,
    rounds: int = 60,
    rollouts_per_round: int = 1000,
    seed: int = 42,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """
    Hard-tail RLVR simulation contrasting TWO false-positive structures with the
    EXACT SAME global average FP rate on the 99 wrong actions (initial base rate p_0 = 1%):
      - Regime 1 (i.i.d. Unstructured FP): Every wrong action has identical FP rate `eps_fp`.
        Surprise finding: Even at FP=5% (round-0 purity only 16%), the true action a*=0
        receives ~9.5 accepts/round while each individual wrong action gets only ~0.5 accepts,
        so coherent signal still beats incoherent noise and RFT recovers >95% accuracy!
      - Regime 2 (Systematic / Exploitable FP — realistic LLM-as-a-Judge bias):
        The exact same global average FP budget (99 * eps_fp) is concentrated onto
        a small set of exploitable "shortcut/hack" wrong actions (e.g. verbose sycophantic
        templates that fool the judge at high rate p_hack = min(0.99, 99 * eps_fp)).
        At global FP = 1% ("99%-accurate judge") or 5%, a single hack action matches or
        exceeds the true action's acceptance rate -> policy collapses onto the hack (or stalls)!
    """
    def run_regime(systematic: bool) -> Tuple[List[Dict[str, float]], Dict[float, List[float]], Dict[float, List[float]]]:
        reg_results: List[Dict[str, float]] = []
        acc_curves: Dict[float, List[float]] = {}
        purity_curves: Dict[float, List[float]] = {}

        for idx, fp in enumerate(fp_rates):
            set_seed(seed + idx * 31 + (500 if systematic else 0))
            logits = torch.zeros(n_actions, dtype=torch.float32, requires_grad=True)  # p_0 = 1%
            opt = torch.optim.SGD([logits], lr=0.8)

            # Build per-action acceptance probability vector p_accept[a]
            p_accept = torch.zeros(n_actions, dtype=torch.float32)
            p_accept[0] = 1.0 - eps_fn  # True action a* = 0
            if not systematic:
                p_accept[1:] = fp
            else:
                # Concentrate exact same total FP mass = (n_actions - 1) * fp onto exploit actions
                budget = (n_actions - 1) * fp
                a_idx = 1
                while budget > 1e-12 and a_idx < n_actions:
                    take = min(0.99, budget)  # An exploitable template fools the judge up to 99%
                    p_accept[a_idx] = take
                    budget -= take
                    a_idx += 1

            acc_hist: List[float] = []
            pur_hist: List[float] = []

            for _ in range(rounds):
                with torch.no_grad():
                    probs = torch.softmax(logits, dim=-1)
                    acc_hist.append(float(probs[0].item()))
                    actions = torch.multinomial(probs, rollouts_per_round, replacement=True)
                    is_true = actions == 0
                    u = torch.rand(rollouts_per_round)
                    accepted = u < p_accept[actions]
                    n_acc = int(accepted.sum().item())
                    purity = float((is_true & accepted).float().sum().item() / n_acc) if n_acc > 0 else 0.0
                    pur_hist.append(purity)

                if n_acc > 0:
                    acc_actions = actions[accepted]
                    log_probs = F.log_softmax(logits, dim=-1)
                    loss = -log_probs[acc_actions].mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            final_probs = torch.softmax(logits.detach(), dim=-1)
            final_acc = float(final_probs[0].item())
            hack_mass = float(final_probs[1:6].sum().item())  # probability mass on top exploit slots
            acc_hist.append(final_acc)
            acc_curves[fp] = acc_hist
            purity_curves[fp] = pur_hist

            reg_results.append(
                {
                    "eps_fp": float(fp),
                    "initial_true_acc": acc_hist[0],
                    "round0_empirical_purity": pur_hist[0],
                    "final_true_acc": final_acc,
                    "final_hack_mass": hack_mass,
                    "final_empirical_purity": pur_hist[-1],
                }
            )
        return reg_results, acc_curves, purity_curves

    iid_res, iid_acc, _ = run_regime(systematic=False)
    sys_res, sys_acc, _ = run_regime(systematic=True)

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

        palette = {
            0.0: ("#1b9e77", "-", "FP = 0.00% (Formal Kernel / Unit Test)"),
            0.0005: ("#386cb0", "--", "FP = 0.05% (At Bayes 95% Cap)"),
            0.01: ("#d95f02", "-.", "FP = 1.00% ('99% Accurate' Judge)"),
            0.05: ("#e7298a", ":", "FP = 5.00% (Noisy Judge)"),
        }
        for fp in fp_rates:
            color, ls, label = palette[fp]
            ax1.plot(np.arange(len(iid_acc[fp])), iid_acc[fp], color=color, linestyle=ls, linewidth=2.2, label=label)
            ax2.plot(np.arange(len(sys_acc[fp])), sys_acc[fp], color=color, linestyle=ls, linewidth=2.2, label=label)

        ax1.set_xlabel("RFT Training Round")
        ax1.set_ylabel("Policy True Accuracy P(a = a*)")
        ax1.set_ylim(-0.03, 1.05)
        ax1.set_title("Regime 1: i.i.d. Random FP (Uncorrelated Noise)\nCoherent true signal survives even 5% random FP!")
        ax1.legend(fontsize=8, loc="lower right")
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel("RFT Training Round")
        ax2.set_ylabel("Policy True Accuracy P(a = a*)")
        ax2.set_ylim(-0.03, 1.05)
        ax2.set_title("Regime 2: Systematic / Exploitable FP (Same Global FP!)\n1% & 5% Judge Bias Hijacks Policy -> Reward Hacking!")
        ax2.legend(fontsize=8, loc="center right")
        ax2.grid(True, alpha=0.3)

        fig.suptitle("Rare-Base-Rate RLVR (p_0 = 1%): Why Systematic Judge Bias Kills While i.i.d. Noise Averages Out", fontsize=10.5, fontweight="bold")
        fig.savefig(ARTIFACTS_DIR / "fig3_bayes_verifier_poisoning.png", dpi=160)
        plt.close(fig)

    return {
        "config": {
            "n_actions": n_actions,
            "eps_fn": eps_fn,
            "rounds": rounds,
            "rollouts_per_round": rollouts_per_round,
            "seed": seed,
        },
        "iid_random_fp": iid_res,
        "systematic_bias_fp": sys_res,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Exp A: Forward KL vs Reverse KL on Bimodal Teacher...")
    res_a = exp_a_forward_vs_reverse_kl(save_plot=True)
    print(f"  Teacher forbidden-valley mass |x|<=1: {res_a['teacher_valley_mass']:.4%}")
    for s in res_a["students"]:
        print(
            f"  {s['mode']:<26} | init_mu={s['init_mu']:+.1f} -> "
            f"mu={s['final_mu']:+.3f}, std={s['final_std']:.3f} | "
            f"valley_mass={s['valley_hallucination_mass']:.2%}"
        )

    print("\nRunning Exp B: Schulman k1/k2/k3 Estimators & Direct Autograd Gradient Trap...")
    res_b = exp_b_kl_estimators_and_grad_trap(save_plot=True)
    for r in res_b["value_sweep"]:
        print(
            f"  alpha={r['alpha']:.1f} | true_KL={r['true_kl']:.3f} | "
            f"k1={r['k1_mean']:.3f}±{r['k1_std']:.2f} | "
            f"k2={r['k2_mean']:.3f}±{r['k2_std']:.2f} | "
            f"k3={r['k3_mean']:.3f}±{r['k3_std']:.2f}"
        )
    print("  Direct .backward() gradient cosine alignment on detached on-policy rollouts:")
    for name, g in res_b["direct_autograd_checks"].items():
        print(
            f"    {name}: ||g||={g['grad_norm']:.4f} | "
            f"cos(g, grad_RevKL)={g['cos_with_exact_reverse_kl_grad']:+.4f} | "
            f"cos(g, grad_FwdKL)={g['cos_with_exact_forward_kl_grad']:+.4f}"
        )
    print(
        f"  KL after {res_b['config']['opt_steps']} opt steps (init={res_b['initial_true_kl_before_opt']:.4f}): "
        + ", ".join(f"{k}={v:.4f}" for k, v in res_b["final_true_kl_after_opt"].items())
    )

    print("\nRunning Exp C: Rare-Base-Rate Verifier Poisoning (p_0 = 1%, 60 RFT rounds)...")
    res_c = exp_c_bayes_verifier_poisoning(save_plot=True)
    print("  [Regime 1: i.i.d. Unstructured Random FP]")
    for r in res_c["iid_random_fp"]:
        print(
            f"    FP={r['eps_fp']*100:5.2f}% | round0_purity={r['round0_empirical_purity']:6.2%} | "
            f"true_acc: {r['initial_true_acc']:.2%} -> {r['final_true_acc']:.2%}"
        )
    print("  [Regime 2: Systematic / Exploitable Judge Bias (Same Global FP Budget)]")
    for r in res_c["systematic_bias_fp"]:
        print(
            f"    FP={r['eps_fp']*100:5.2f}% | round0_purity={r['round0_empirical_purity']:6.2%} | "
            f"true_acc: {r['initial_true_acc']:.2%} -> {r['final_true_acc']:.2%} | "
            f"hack_mass={r['final_hack_mass']:.2%}"
        )

    payload = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    out_json = ARTIFACTS_DIR / "unit_002_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {out_json}")
    print(f"Saved plots   -> {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
