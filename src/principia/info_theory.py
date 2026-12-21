"""Information-theoretic metrics, KL estimators, and Bayesian verifier bounds."""
from __future__ import annotations

import math
from typing import Dict, Sequence


def entropy_nats(p: Sequence[float]) -> float:
    """Shannon entropy H(P) in nats for a discrete distribution P."""
    return -sum(pi * math.log(pi) for pi in p if pi > 0.0)


def cross_entropy_nats(p: Sequence[float], q: Sequence[float]) -> float:
    """Cross-entropy H(P, Q) in nats; returns +inf on support mismatch."""
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            if qi <= 0.0:
                return float("inf")
            total -= pi * math.log(qi)
    return total


def kl_nats(p: Sequence[float], q: Sequence[float]) -> float:
    """Kullback-Leibler divergence D_KL(P || Q) in nats."""
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            if qi <= 0.0:
                return float("inf")
            total += pi * math.log(pi / qi)
    return total


def mutual_info_nats(joint: Sequence[Sequence[float]]) -> float:
    """Mutual information I(X; Y) in nats from a 2D joint probability table."""
    rows = len(joint)
    cols = len(joint[0])
    px = [sum(joint[i]) for i in range(rows)]
    py = [sum(joint[i][j] for i in range(rows)) for j in range(cols)]
    mi = 0.0
    for i in range(rows):
        for j in range(cols):
            pxy = joint[i][j]
            if pxy > 0.0:
                mi += pxy * math.log(pxy / (px[i] * py[j]))
    return mi


def schulman_kl_estimators(log_p: Sequence[float], log_q: Sequence[float]) -> Dict[str, float]:
    """
    Compute Monte Carlo sample means of Schulman (2020) KL estimators k1, k2, k3
    given log_p = log pi(x) and log_q = log pi_ref(x) for samples x ~ pi.
    """
    n = len(log_p)
    if n == 0 or n != len(log_q):
        raise ValueError("log_p and log_q must be non-empty sequences of equal length.")
    k1_sum = 0.0
    k2_sum = 0.0
    k3_sum = 0.0
    for lp, lq in zip(log_p, log_q):
        log_r = lq - lp
        r = math.exp(log_r)
        k1_sum += -log_r
        k2_sum += 0.5 * log_r * log_r
        k3_sum += (r - 1.0) - log_r
    return {"k1": k1_sum / n, "k2": k2_sum / n, "k3": k3_sum / n}


def posterior_purity(base_rate: float, eps_fp: float, eps_fn: float = 0.05) -> float:
    """Bayesian posterior precision P(T | V) for a binary verifier."""
    tp = (1.0 - eps_fn) * base_rate
    fp = eps_fp * (1.0 - base_rate)
    if tp + fp == 0.0:
        return 0.0
    return tp / (tp + fp)


def max_eps_fp_for_purity(base_rate: float, target_tau: float = 0.95, eps_fn: float = 0.05) -> float:
    """Upper bound on verifier false-positive rate to guarantee P(T | V) >= target_tau."""
    if not (0.0 < base_rate < 1.0) or not (0.0 < target_tau < 1.0):
        raise ValueError("base_rate and target_tau must lie strictly in (0, 1).")
    return ((1.0 - target_tau) / target_tau) * (base_rate / (1.0 - base_rate)) * (1.0 - eps_fn)
