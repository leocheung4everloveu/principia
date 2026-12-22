"""
Unit T04/001 (Tier 1 — Zero-Dependency Pure Python):
Byte-Level BPE, MinHash LSH S-Curves & Scale-Invariant Reciprocal Rank Fusion

Labs:
  1. Byte-Level BPE boundary audit (Pre-Tokenized vs Unbounded Break-It) & UTF-8 fertility tax
  2. MinHash Jaccard variance O(1/sqrt(K)) scaling & LSH S-curve (b, r) analytical vs empirical audit
  3. Reciprocal Rank Fusion (k=60) monotonic scale invariance vs naive raw-score fusion Break-It

Zero external dependencies (Python 3.8+ standard library only).
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import principia as pr

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def lab_1_bpe_boundary_and_fertility_audit() -> Dict[str, object]:
    """Compare GPT-2-style pre-tokenized BPE against unbounded BPE (Break-It #1)."""
    en_docs = [
        "The attention layer routes context across tokens. The attention head copies tokens, "
        "predicts tokens, and updates the residual stream! Does the model generalize? Yes, the model generalizes.",
        "Training a language model requires clean data, balanced batches, and stable optimization. "
        "Clean data improves model scaling; noisy data degrades model scaling!",
        "Subword tokenization splits rare words while keeping frequent words intact. "
        "Rare words, compound words, and unseen words never trigger unknown tokens.",
    ] * 6
    code_docs = [
        "def scaled_attention(q, k, v):\n    scores = (q @ k.T) / math.sqrt(q.shape[-1])\n    return softmax(scores) @ v\n",
        "def deduplicate_corpus(docs, bands=16, rows=8):\n    lsh = MinHashLSH(bands, rows)\n    return lsh.candidate_pairs()\n",
    ] * 4
    zh_docs = [
        "大语言模型的数据工程包含无损分词、近似去重与混合检索管线。",
        "字节级分词器基于原始字节流合并高频子词，彻底消除未登录词错误。",
    ] * 2

    train_corpus = en_docs + code_docs + zh_docs

    bpe_clean = pr.ByteLevelBPE(pretokenize=True)
    bpe_clean.train(train_corpus, vocab_size=384)

    # Break-It #1: no pre-tokenization boundaries -> merges bleed across punctuation and whitespace.
    bpe_unbounded = pr.ByteLevelBPE(pretokenize=False)
    bpe_unbounded.train(train_corpus, vocab_size=384)

    # Count learned tokens (>= 256) that mix alphanumeric chars with punctuation/newlines/internal spaces.
    mixed_boundary_re = re.compile(r"[A-Za-z0-9][.,!?;:()\n]|[.,!?;:()\n][A-Za-z0-9]|[A-Za-z0-9] [A-Za-z0-9]")

    def count_cross_boundary_tokens(tok: pr.ByteLevelBPE) -> Tuple[int, List[str]]:
        bad: List[str] = []
        for tid in range(256, tok.vocab_size):
            decoded = tok.vocab[tid].decode("utf-8", errors="ignore")
            if mixed_boundary_re.search(decoded):
                bad.append(decoded)
        return len(bad), bad[:8]

    clean_bad_n, clean_bad_ex = count_cross_boundary_tokens(bpe_clean)
    unbounded_bad_n, unbounded_bad_ex = count_cross_boundary_tokens(bpe_unbounded)

    # Unseen stress probes: ASCII, code, CJK, math Unicode, 4-byte emoji.
    probes = [
        "Unseen identifier: flash_mla_v4_kernel(x_0, alpha=0.95)!",
        "跨语种测试：注意力机制与混合检索（RRF）的底层原理。Ω≈√π",
        "Zero-UNK guarantee with 4-byte UTF-8 emojis: 🚀🔥🎯🧪",
    ]
    clean_roundtrip = all(bpe_clean.decode(bpe_clean.encode(p)) == p for p in probes)
    unbounded_roundtrip = all(bpe_unbounded.decode(bpe_unbounded.encode(p)) == p for p in probes)

    # Cross-lingual fertility audit under this English-dominant vocab.
    en_eval = [
        "Language models compress frequent English phrases into compact subword tokens.",
        "Clean pretraining corpora yield lower validation perplexity at fixed compute.",
    ]
    zh_eval = [
        "大语言模型在中文语料上的分词效率取决于训练语料的语种配比与词表容量。",
        "字节级分词保证零未登录词，但英文偏置词表会抬高中文字符的词元税。",
    ]
    en_stats = pr.bpe_compression_stats(bpe_clean, en_eval)
    zh_stats = pr.bpe_compression_stats(bpe_clean, zh_eval)
    fertility_tax_ratio = zh_stats["tokens_per_char"] / max(en_stats["tokens_per_char"], 1e-12)

    return {
        "vocab_size": bpe_clean.vocab_size,
        "pretokenized_cross_boundary_tokens": clean_bad_n,
        "pretokenized_examples": clean_bad_ex,
        "unbounded_cross_boundary_tokens": unbounded_bad_n,
        "unbounded_examples": unbounded_bad_ex,
        "lossless_roundtrip_pretokenized": clean_roundtrip,
        "lossless_roundtrip_unbounded": unbounded_roundtrip,
        "en_tokens_per_char": en_stats["tokens_per_char"],
        "en_bytes_per_token": en_stats["bytes_per_token"],
        "zh_tokens_per_char": zh_stats["tokens_per_char"],
        "zh_bytes_per_token": zh_stats["bytes_per_token"],
        "zh_vs_en_fertility_tax": fertility_tax_ratio,
    }


def lab_2_minhash_variance_and_lsh_scurve() -> Dict[str, object]:
    """Verify MinHash RMSE = sqrt(J(1-J)/K) and LSH S-curve P(collide|s) = 1 - (1 - s^r)^b."""
    # Part A: Exact Jaccard J = 0.50 synthetic shingle sets (|A| = 120, |B| = 120, |A∩B| = 80 -> 80/160 = 0.50).
    shared = {f"sh_shared_{i}" for i in range(80)}
    only_a = {f"sh_a_{i}" for i in range(40)}
    only_b = {f"sh_b_{i}" for i in range(40)}
    set_a = shared | only_a
    set_b = shared | only_b
    exact_j = pr.jaccard_similarity(set_a, set_b)

    ks = [16, 64, 256, 512]
    n_trials = 50
    rmse_rows: List[Dict[str, float]] = []
    for k in ks:
        sq_errs: List[float] = []
        for trial in range(n_trials):
            perms = pr.make_minhash_permutations(num_perm=k, seed=1000 * k + trial)
            sig_a = pr.minhash_signature(set_a, permutations=perms)
            sig_b = pr.minhash_signature(set_b, permutations=perms)
            est = pr.minhash_jaccard_estimate(sig_a, sig_b)
            sq_errs.append((est - exact_j) ** 2)
        emp_rmse = math.sqrt(sum(sq_errs) / len(sq_errs))
        theo_rmse = math.sqrt(exact_j * (1.0 - exact_j) / k)
        rmse_rows.append(
            {
                "k": float(k),
                "empirical_rmse": emp_rmse,
                "theoretical_rmse": theo_rmse,
                "ratio_emp_to_theo": emp_rmse / theo_rmse,
            }
        )

    # Fit log-log slope of empirical RMSE vs K (theoretical = -0.50).
    fit = pr.fit_power_law_log10([r["k"] for r in rmse_rows], [r["empirical_rmse"] for r in rmse_rows])

    # Part B: Analytical vs empirical LSH S-curve for fixed K=128 permutations.
    configs = [(32, 4), (16, 8), (8, 16)]
    probe_sims = [0.2, 0.4, 0.6, 0.8, 0.95]
    scurve_table: Dict[str, List[Dict[str, float]]] = {}
    rng = random.Random(7)
    n_lsh_trials = 250

    for bands, rows in configs:
        label = f"b{bands}_r{rows}"
        entries: List[Dict[str, float]] = []
        for s in probe_sims:
            theo_p = pr.lsh_collision_prob(s, bands, rows)
            # Direct Monte Carlo simulation of MinHash band collisions under exact per-perm match prob s.
            hits = 0
            for _ in range(n_lsh_trials):
                collided = False
                for _b in range(bands):
                    if all(rng.random() < s for _r in range(rows)):
                        collided = True
                        break
                if collided:
                    hits += 1
            emp_p = hits / n_lsh_trials
            entries.append(
                {
                    "jaccard": s,
                    "analytical_p": theo_p,
                    "empirical_p": emp_p,
                    "abs_err": abs(emp_p - theo_p),
                }
            )
        scurve_table[label] = entries

    max_scurve_err = max(
        e["abs_err"] for rows_list in scurve_table.values() for e in rows_list
    )

    return {
        "exact_jaccard": exact_j,
        "rmse_scaling": rmse_rows,
        "rmse_log_slope": fit["slope"],
        "lsh_thresholds": {f"b{b}_r{r}": pr.lsh_threshold(b, r) for b, r in configs},
        "scurve_table": scurve_table,
        "max_scurve_abs_err": max_scurve_err,
    }


def lab_3_rrf_scale_invariance_audit() -> Dict[str, object]:
    """Prove RRF monotonic scale invariance vs raw-score fusion hijacking (Break-It #3)."""
    # Doc 0: keyword-spam distractor with huge BM25 score (19.5) but poor semantic match (0.14).
    # Doc 1: true answer with moderate lexical match (4.2) and top semantic match (0.93).
    # Doc 2: runner-up with solid lexical match (8.8) and moderate semantic match (0.55).
    # Doc 3: off-topic doc.
    bm25_base = [(0, 19.5), (2, 8.8), (1, 4.2), (3, 0.4)]
    dense_base = [(1, 0.93), (2, 0.55), (0, 0.14), (3, 0.02)]

    # Test strict positive rescalings of BM25 (0.05x, 1x, 10x) — e.g. changing corpus length or IDF base.
    scales = [0.05, 1.0, 10.0]
    rrf_top_orders: Dict[str, List[int]] = {}
    naive_top_orders: Dict[str, List[int]] = {}

    for alpha in scales:
        bm25_scaled = [(doc_id, score * alpha) for doc_id, score in bm25_base]
        rrf_res = pr.reciprocal_rank_fusion([bm25_scaled, dense_base], k=60)
        naive_res = pr.naive_raw_score_fusion([bm25_scaled, dense_base])
        rrf_top_orders[f"scale_{alpha}"] = [int(d) for d, _ in rrf_res]
        naive_top_orders[f"scale_{alpha}"] = [int(d) for d, _ in naive_res]

    rrf_invariant = len({tuple(v) for v in rrf_top_orders.values()}) == 1
    naive_invariant = len({tuple(v) for v in naive_top_orders.values()}) == 1

    # Also test a balanced lexical + semantic tie case where Doc 1 is rank-2 in BM25 and rank-1 in Dense.
    bm25_case2 = [(0, 21.0), (1, 6.5), (2, 5.9), (3, 0.1)]
    dense_case2 = [(1, 0.94), (2, 0.61), (0, 0.11), (3, 0.03)]
    rrf_case2 = pr.reciprocal_rank_fusion([bm25_case2, dense_case2], k=60)
    naive_case2 = pr.naive_raw_score_fusion([bm25_case2, dense_case2])

    return {
        "rrf_orders_across_bm25_scales": rrf_top_orders,
        "naive_orders_across_bm25_scales": naive_top_orders,
        "rrf_is_scale_invariant": rrf_invariant,
        "naive_is_scale_invariant": naive_invariant,
        "case2_rrf_winner": int(rrf_case2[0][0]),
        "case2_naive_winner": int(naive_case2[0][0]),
        "case2_rrf_scores": [(int(d), round(s, 6)) for d, s in rrf_case2],
        "case2_naive_scores": [(int(d), round(s, 4)) for d, s in naive_case2],
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    r1 = lab_1_bpe_boundary_and_fertility_audit()
    r2 = lab_2_minhash_variance_and_lsh_scurve()
    r3 = lab_3_rrf_scale_invariance_audit()

    summary = {"lab1": r1, "lab2": r2, "lab3": r3}
    out_path = ARTIFACTS_DIR / "pure_python_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 74)
    print("T04/001 Tier 1 (Pure Python) — BPE, MinHash LSH & RRF Audits")
    print("=" * 74)
    print(
        f"[Lab 1] Byte-Level BPE (V={r1['vocab_size']}): "
        f"roundtrip={r1['lossless_roundtrip_pretokenized']}, "
        f"cross-boundary tokens: Pre-Tokenized={r1['pretokenized_cross_boundary_tokens']} "
        f"vs Unbounded={r1['unbounded_cross_boundary_tokens']} "
        f"(e.g. {r1['unbounded_examples'][:4]})"
    )
    print(
        f"        Cross-lingual fertility (EN-skewed vocab): "
        f"EN={r1['en_tokens_per_char']:.3f} tok/char vs ZH={r1['zh_tokens_per_char']:.3f} tok/char "
        f"({r1['zh_vs_en_fertility_tax']:.2f}x token tax)"
    )
    print(
        f"[Lab 2] MinHash RMSE log-log slope={r2['rmse_log_slope']:.3f} (theory=-0.500), "
        f"LSH S-curve max abs err={r2['max_scurve_abs_err']:.4f}, "
        f"thresholds={ {k: round(v, 3) for k, v in r2['lsh_thresholds'].items()} }"
    )
    print(
        f"[Lab 3] RRF scale-invariant={r3['rrf_is_scale_invariant']} vs "
        f"Naive Raw-Sum scale-invariant={r3['naive_is_scale_invariant']} | "
        f"Case2 winner: RRF=Doc {r3['case2_rrf_winner']} (true) vs Naive=Doc {r3['case2_naive_winner']} (distractor)"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
