"""
principia: First-principles numerical primitives, paper replications, and
statistical evaluation utilities for frontier language model research.
"""
from __future__ import annotations

__version__ = "0.3.0"

from principia.data_engine import (
    BM25Index,
    ByteLevelBPE,
    MinHashLSH,
    bpe_compression_stats,
    deduplicate_corpus_minhash,
    extract_shingles,
    jaccard_similarity,
    lsh_collision_prob,
    lsh_threshold,
    make_minhash_permutations,
    minhash_jaccard_estimate,
    minhash_signature,
    naive_raw_score_fusion,
    pretokenize_gpt2_like,
    reciprocal_rank_fusion,
    retrieval_metrics,
    tokenize_bm25,
)
from principia.distill_quant import (
    bimodal_gaussian_kl_audit,
    exposure_bias_bounds,
    symmetric_int_quantize_list,
)
from principia.evals import (
    cohen_kappa_2x2,
    mcnemar_z_test,
    unbiased_pass_at_k,
    wald_ci,
    wilson_ci,
)
from principia.geometry import (
    effective_rank,
    muon_orthogonalize_bf16,
    orthogonalize_weights_rank1,
)
from principia.info_theory import (
    cross_entropy_nats,
    entropy_nats,
    kl_nats,
    max_eps_fp_for_purity,
    mutual_info_nats,
    posterior_purity,
    schulman_kl_estimators,
)
from principia.interp import (
    feature_dimensionalities,
    polytope_regularity_metrics,
    tms_2in1_critical_importance,
    tms_2in1_critical_sparsity,
    tms_2in1_exact_losses,
)
from principia.numerics import (
    bf16_ulp,
    fp32_to_bf16_rne,
    kv_cache_bytes_per_token,
    roofline_linear_layer,
)
from principia.preference import (
    bt_fisher_info,
    bt_naive_mle_shrinkage,
    bt_prob,
    bt_sample_multiplier,
    dpo_scalar_loss,
    log_sigmoid,
    logit,
    sigmoid,
)
from principia.rlvr import (
    binary_difficulty_amplification,
    clipped_surrogate_scalar,
    drgrpo_group_advantages,
    grpo_group_advantages,
    grpo_vs_drgrpo_token_weights,
)
from principia.scaling import (
    chinchilla_loss,
    chinchilla_optimal_allocation,
    fit_isoflop_parabola,
    fit_power_law_log10,
    wsd_lr_multiplier,
)

__all__ = [
    "__version__",
    "effective_rank",
    "muon_orthogonalize_bf16",
    "orthogonalize_weights_rank1",
    "entropy_nats",
    "cross_entropy_nats",
    "kl_nats",
    "mutual_info_nats",
    "schulman_kl_estimators",
    "posterior_purity",
    "max_eps_fp_for_purity",
    "fp32_to_bf16_rne",
    "bf16_ulp",
    "kv_cache_bytes_per_token",
    "roofline_linear_layer",
    "chinchilla_loss",
    "chinchilla_optimal_allocation",
    "fit_isoflop_parabola",
    "fit_power_law_log10",
    "wsd_lr_multiplier",
    "wald_ci",
    "wilson_ci",
    "cohen_kappa_2x2",
    "unbiased_pass_at_k",
    "mcnemar_z_test",
    "ByteLevelBPE",
    "pretokenize_gpt2_like",
    "bpe_compression_stats",
    "extract_shingles",
    "jaccard_similarity",
    "make_minhash_permutations",
    "minhash_signature",
    "minhash_jaccard_estimate",
    "lsh_collision_prob",
    "lsh_threshold",
    "MinHashLSH",
    "deduplicate_corpus_minhash",
    "tokenize_bm25",
    "BM25Index",
    "reciprocal_rank_fusion",
    "naive_raw_score_fusion",
    "retrieval_metrics",
    "sigmoid",
    "log_sigmoid",
    "logit",
    "bt_prob",
    "bt_fisher_info",
    "bt_sample_multiplier",
    "bt_naive_mle_shrinkage",
    "dpo_scalar_loss",
    "grpo_group_advantages",
    "drgrpo_group_advantages",
    "binary_difficulty_amplification",
    "grpo_vs_drgrpo_token_weights",
    "clipped_surrogate_scalar",
    "exposure_bias_bounds",
    "bimodal_gaussian_kl_audit",
    "symmetric_int_quantize_list",
    "tms_2in1_critical_sparsity",
    "tms_2in1_critical_importance",
    "tms_2in1_exact_losses",
    "feature_dimensionalities",
    "polytope_regularity_metrics",
]
