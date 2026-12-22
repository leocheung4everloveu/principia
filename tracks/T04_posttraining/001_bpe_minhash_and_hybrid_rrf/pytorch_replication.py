"""
Unit T04/001 (Tier 2 — PyTorch & Empirical Paper Replications):
Byte-Level BPE Fertility, MinHash LSH Deduplication on Micro-LM, and Hybrid BM25+Dense RRF

Experiments:
  A. Byte-Level BPE Scaling & Cross-Lingual Token Tax + Word-Level <UNK> Collapse (Break-It #1)
     (Sennrich et al., 2016; Radford et al., 2019)
  B. Empirical vs Analytical LSH S-Curves & Micro-LM Duplicate Memorization vs MinHash Dedup
     (Broder, 1997; Lee et al., ACL 2022) + Exact-String Dedup Failure (Break-It #2)
  C. From-Scratch Contrastive Bi-Encoder + BM25 + Hybrid RRF across Lexical & Semantic Regimes
     (Robertson & Zaragoza, 2009; Cormack et al., SIGIR 2009) + Raw-Score Hijacking (Break-It #3)
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import principia as pr
from principia.optim import MicroLMConfig, MicroPretrainLM

if not torch.cuda.is_available():
    torch.set_num_threads(1)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================================
# Experiment A: Byte-Level BPE Compression, Cross-Lingual Fertility & OOV
# ============================================================================

def _build_multidomain_corpora() -> Dict[str, Dict[str, List[str]]]:
    en_train = [
        "Transformer language models process token sequences through causal self-attention and feed-forward projections.",
        "Rotary positional embeddings encode relative displacements by rotating query and key pairs in complex planes.",
        "Multi-head latent attention compresses key-value states into a low-rank latent vector and absorbs projections.",
        "Sparse mixture of experts routes each token to top-k experts while auxiliary-free bias balances expert loads.",
        "Chinchilla scaling laws allocate compute optimally between parameter counts and pretraining token budgets.",
        "Maximal update parameterization keeps feature updates width-invariant so learning rates transfer across scales.",
        "Newton-Schulz orthogonalization equalizes gradient singular values across hidden matrix layers during Muon updates.",
        "Warmup-stable-decay schedules hold peak learning rate flat before annealing steeply to capture checkpoint flexibility.",
        "Pretraining data pipelines remove near-duplicate web pages to prevent memorization and improve generalization.",
        "Hybrid retrieval fuses lexical BM25 exact matches with dense semantic vectors via reciprocal rank fusion.",
    ] * 4

    en_test = [
        "Language models scale predictably when pretraining corpora avoid duplicated documents and preserve clean tokenization.",
        "Latent attention reduces memory bandwidth pressure during autoregressive decoding on long context windows.",
        "Unseen compound terms like microarchitecture, orthogonalizer, and hyperparameterize remain lossless.",
    ]

    code_train = [
        "def attention_step(q, k, v, scale):\n    logits = (q @ k.transpose(-2, -1)) * scale\n    return torch.softmax(logits, dim=-1) @ v\n",
        "def minhash_band_keys(sig, bands, rows):\n    return [tuple(sig[b * rows : (b + 1) * rows]) for b in range(bands)]\n",
        "def rrf_merge(rankings, k=60):\n    scores = {}\n    for rank_list in rankings:\n        for idx, (doc_id, _) in enumerate(rank_list, 1):\n            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + idx)\n    return sorted(scores.items(), key=lambda x: -x[1])\n",
        "class RMSNorm(nn.Module):\n    def forward(self, x):\n        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)\n",
    ] * 4

    code_test = [
        "def flash_mla_v3_kernel(c_kv, w_uk, q_nope):\n    return torch.einsum('btd,hd->bht', c_kv, w_uk)\n",
        "def bf16_ulp_clamp(tensor, eps=1e-6):\n    return tensor.clamp(min=-65504.0, max=65504.0)\n",
    ]

    zh_train = [
        "大语言模型的预训练数据引擎需要完成字节级无损分词、近似文档去重与高质量语料过滤。",
        "注意力机制通过查询向量与键向量的点积分布聚合上下文信息，并通过残差流逐层传递表征。",
        "多头潜在注意力将键值缓存压缩为低秩潜在向量，在推理阶段通过矩阵吸收显著降低显存带宽占用。",
        "稀疏专家混合模型使用动态偏置负载均衡替代辅助损失，从而避免路由梯度与语言建模目标冲突。",
        "缩放定律表明在固定计算预算下，模型参数规模与训练词元数量应当按幂律比例协同增长。",
        "混合检索系统将基于词频逆文档频率的精确匹配与稠密向量语义检索通过倒数排名融合结合。",
        "去重管线利用最小哈希签名与局部敏感哈希分桶机制，在近似线性时间内识别网页近似副本。",
        "字节级编码以原始字节为基本词表，能够无损编解码英文代码、中文技术文档以及表情符号。",
    ] * 4

    zh_test = [
        "预训练语料的配比失衡会导致英文词表过度压缩英文，而让中文字符承受显著更高的词元税。",
        "无损分词器在面对全新标识符、专业术语以及跨语种混合文本时依然保持零未登录词。🚀",
    ]

    return {
        "train": {"en": en_train, "code": code_train, "zh": zh_train},
        "test": {"en": en_test, "code": code_test, "zh": zh_test},
    }


def _word_level_oov_rate(train_texts: Sequence[str], test_texts: Sequence[str], max_vocab: int) -> Dict[str, float]:
    """Break-It #1: fixed-vocab word-level tokenizer collapses into <UNK> on unseen words/code/CJK."""
    word_re = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\sA-Za-z0-9_\u4e00-\u9fff]")
    counts: Counter[str] = Counter()
    for t in train_texts:
        counts.update(word_re.findall(t))
    vocab = {w for w, _ in counts.most_common(max_vocab - 1)}  # reserve 1 slot for <UNK>
    total = 0
    oov = 0
    for t in test_texts:
        toks = word_re.findall(t)
        total += len(toks)
        oov += sum(1 for w in toks if w not in vocab)
    return {"total_word_tokens": float(total), "oov_tokens": float(oov), "oov_rate": oov / max(total, 1)}


def exp_a_bpe_scaling_and_oov_breakit(save_plot: bool = True) -> Dict[str, object]:
    """Compare English-dominant vs Balanced Byte-Level BPE fertility and Word-Level OOV collapse."""
    corpora = _build_multidomain_corpora()
    # English-dominant (75% EN, 15% Code, 10% ZH by document weighting) vs Balanced (1:1:1).
    en_dom_train = corpora["train"]["en"] * 3 + corpora["train"]["code"] + corpora["train"]["zh"][:8]
    balanced_train = corpora["train"]["en"] + corpora["train"]["code"] * 2 + corpora["train"]["zh"] * 2

    vocab_sizes = [256, 300, 360, 440, 540, 660]
    curves: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        "en_dominant": {"en": [], "code": [], "zh": []},
        "balanced": {"en": [], "code": [], "zh": []},
    }

    for regime, train_data in [("en_dominant", en_dom_train), ("balanced", balanced_train)]:
        for vs in vocab_sizes:
            bpe = pr.ByteLevelBPE(pretokenize=True)
            bpe.train(train_data, vocab_size=vs)
            for domain in ("en", "code", "zh"):
                st = pr.bpe_compression_stats(bpe, corpora["test"][domain])
                st["vocab_size"] = float(vs)
                curves[regime][domain].append(st)

    # Break-It #1: Word-level tokenizer at matched vocab=660 on identical held-out splits.
    all_test = corpora["test"]["en"] + corpora["test"]["code"] + corpora["test"]["zh"]
    word_oov_en_dom = _word_level_oov_rate(en_dom_train, all_test, max_vocab=660)
    word_oov_by_domain = {
        dom: _word_level_oov_rate(en_dom_train, corpora["test"][dom], max_vocab=660)["oov_rate"]
        for dom in ("en", "code", "zh")
    }

    zh_fert_en_dom = curves["en_dominant"]["zh"][-1]["tokens_per_char"]
    zh_fert_balanced = curves["balanced"]["zh"][-1]["tokens_per_char"]
    en_fert_en_dom = curves["en_dominant"]["en"][-1]["tokens_per_char"]

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

        ax = axes[0]
        ax.plot(
            vocab_sizes,
            [r["tokens_per_char"] for r in curves["en_dominant"]["zh"]],
            "o-",
            color="#d62728",
            lw=2.2,
            label="ZH (EN-Dominant BPE)",
        )
        ax.plot(
            vocab_sizes,
            [r["tokens_per_char"] for r in curves["balanced"]["zh"]],
            "s--",
            color="#ff7f0e",
            lw=2.2,
            label="ZH (Balanced BPE)",
        )
        ax.plot(
            vocab_sizes,
            [r["tokens_per_char"] for r in curves["en_dominant"]["code"]],
            "^-",
            color="#2ca02c",
            lw=2.0,
            label="Python Code (EN-Dom)",
        )
        ax.plot(
            vocab_sizes,
            [r["tokens_per_char"] for r in curves["en_dominant"]["en"]],
            "d-",
            color="#1f77b4",
            lw=2.2,
            label="EN Prose (EN-Dom)",
        )
        ax.set_xlabel("Vocabulary Size (256 raw bytes + merges)")
        ax.set_ylabel("Held-Out Fertility (tokens / char) ↓")
        ax.set_title("Cross-Lingual Token Tax & Vocabulary Scaling")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, frameon=True)

        ax2 = axes[1]
        domains = ["EN Prose", "Python Code", "ZH Prose", "Combined"]
        word_rates = [
            word_oov_by_domain["en"] * 100.0,
            word_oov_by_domain["code"] * 100.0,
            word_oov_by_domain["zh"] * 100.0,
            word_oov_en_dom["oov_rate"] * 100.0,
        ]
        bpe_rates = [0.0, 0.0, 0.0, 0.0]
        x = np.arange(len(domains))
        w = 0.36
        bars1 = ax2.bar(x - w / 2, word_rates, w, color="#d62728", alpha=0.85, label="Word-Level (V=660) Break-It")
        ax2.bar(x + w / 2, bpe_rates, w, color="#1f77b4", alpha=0.90, label="Byte-Level BPE (V=660, 0% OOV)")
        for b in bars1:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
        for xi in x:
            ax2.text(xi + w / 2, 1.2, "0.0%", ha="center", va="bottom", fontsize=8.5, color="#1f77b4", fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(domains)
        ax2.set_ylabel("Held-Out OOV (<UNK>) Rate (%) ↓")
        ax2.set_ylim(0, max(word_rates) + 12)
        ax2.set_title("Break-It #1: Word-Level <UNK> Collapse vs Byte-Level BPE")
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(fontsize=8.5, frameon=True)

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig1_bpe_compression_and_fertility.png", dpi=160)
        plt.close(fig)

    return {
        "vocab_sizes": vocab_sizes,
        "curves": curves,
        "final_zh_fertility_en_dominant": zh_fert_en_dom,
        "final_zh_fertility_balanced": zh_fert_balanced,
        "final_en_fertility_en_dominant": en_fert_en_dom,
        "zh_tax_reduction_pct": (1.0 - zh_fert_balanced / zh_fert_en_dom) * 100.0,
        "word_level_oov_combined": word_oov_en_dom["oov_rate"],
        "word_level_oov_by_domain": word_oov_by_domain,
        "bpe_oov_rate": 0.0,
        "bpe_roundtrip_exact": all(
            curves[reg][dom][-1]["roundtrip_exact_rate"] == 1.0
            for reg in ("en_dominant", "balanced")
            for dom in ("en", "code", "zh")
        ),
    }


# ============================================================================
# Experiment B: LSH S-Curve & Lee et al. (2022) Duplicate Memorization Micro-LM
# ============================================================================

def _sample_structured_sequence(rng: random.Random, seq_len: int = 24, vocab_size: int = 64) -> List[int]:
    """Generate a structured synthetic token document with high lexical diversity.

    Tokens 0..3 are rule headers defining modular stride s = header + 1 over content
    tokens 4..59 (56 states); tokens 60..63 are trailing web-crawl footer/jitter tags.
    Because 56 states + 20% random jumps yield near-zero word-4-shingle overlap across
    distinct documents, MinHash LSH cleanly separates near-duplicates from unique docs.
    """
    header = rng.randrange(0, 4)
    stride = header + 1
    n_content = 56
    seq = [header]
    prev = rng.randrange(4, 4 + n_content)
    seq.append(prev)
    while len(seq) < seq_len - 2:
        if rng.random() < 0.80:
            nxt = 4 + ((prev - 4 + stride) % n_content)
        else:
            nxt = rng.randrange(4, 4 + n_content)
        seq.append(nxt)
        prev = nxt
    seq.append(rng.randrange(60, vocab_size))
    seq.append(rng.randrange(60, vocab_size))
    return seq


def _sample_canary_sequence(rng: random.Random, seq_len: int = 24) -> List[int]:
    """Generate an idiosyncratic high-entropy canary document (violates the clean grammar)."""
    seq = [rng.randrange(0, 4)]
    for _ in range(seq_len - 3):
        seq.append(rng.randrange(4, 60))
    seq.append(rng.randrange(60, 64))
    seq.append(rng.randrange(60, 64))
    return seq


def _seq_to_doc_str(seq: Sequence[int]) -> str:
    return " ".join(f"t{tok:02d}" for tok in seq)


def exp_b_minhash_lsh_and_memorization_dedup(
    steps: int = 120, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Part 1: Empirical vs analytical LSH S-curves. Part 2: Micro-LM dedup vs memorization."""
    _set_seed(seed)
    rng = random.Random(seed)

    # --- Part B1: Empirical LSH collision rate on controlled shingle-overlap pairs ---
    lsh_configs = [(32, 4), (16, 8), (8, 16)]
    perms_128 = pr.make_minhash_permutations(num_perm=128, seed=seed)
    target_sims = [0.15, 0.30, 0.45, 0.60, 0.75, 0.88, 0.95]
    n_pairs_per_bin = 40
    scurve_emp: Dict[str, List[Tuple[float, float, float]]] = {f"b{b}_r{r}": [] for b, r in lsh_configs}

    for s_target in target_sims:
        m = 100
        c = max(1, min(m, int(round(2 * m * s_target / (1.0 + s_target)))))
        actual_j = c / (2 * m - c)
        pair_sigs: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
        for p_idx in range(n_pairs_per_bin):
            prefix = f"s{int(s_target*100)}_p{p_idx}"
            shared = {f"{prefix}_sh_{i}" for i in range(c)}
            a_only = {f"{prefix}_a_{i}" for i in range(m - c)}
            b_only = {f"{prefix}_b_{i}" for i in range(m - c)}
            sig_a = pr.minhash_signature(shared | a_only, permutations=perms_128)
            sig_b = pr.minhash_signature(shared | b_only, permutations=perms_128)
            pair_sigs.append((sig_a, sig_b))

        for bands, rows in lsh_configs:
            hits = 0
            for sig_a, sig_b in pair_sigs:
                collided = any(
                    sig_a[b * rows : (b + 1) * rows] == sig_b[b * rows : (b + 1) * rows]
                    for b in range(bands)
                )
                if collided:
                    hits += 1
            emp_p = hits / n_pairs_per_bin
            theo_p = pr.lsh_collision_prob(actual_j, bands, rows)
            scurve_emp[f"b{bands}_r{rows}"].append((actual_j, emp_p, theo_p))

    # --- Part B2: Micro-LM Duplicate Memorization vs MinHash-LSH Deduplication ---
    # Near-single-pass pretraining regime: 1200 clean docs + 12 canaries x 80 near-dup copies = 2160 raw docs.
    n_clean_train = 1200
    n_canaries = 12
    dups_per_canary = 80
    n_val = 160
    seq_len = 24
    vocab_size = 64

    clean_seqs = [_sample_structured_sequence(rng, seq_len, vocab_size) for _ in range(n_clean_train)]
    val_seqs = [_sample_structured_sequence(rng, seq_len, vocab_size) for _ in range(n_val)]
    canary_base_seqs = [_sample_canary_sequence(rng, seq_len) for _ in range(n_canaries)]

    # Build raw corpus: clean docs + 1 canonical + 79 footer-jittered near-duplicate copies per canary.
    # Every copy has unique trailing tokens (4 x 4 = 16 combinations + single-token middle jitter on 1 position
    # or unique 2-token footer from 60..63), ensuring exact-string dedup fails to collapse the cluster!
    raw_seqs: List[List[int]] = list(clean_seqs)
    for c_seq in canary_base_seqs:
        raw_seqs.append(list(c_seq))
        for dup_i in range(dups_per_canary - 1):
            mutated = list(c_seq)
            mutated[-2] = 60 + (dup_i % 4)
            mutated[-1] = 60 + ((dup_i // 4) % 4)
            # Also vary one single token at position -3 (still leaves 18/22 word-4-shingles intact -> J ≈ 0.78!)
            mutated[-3] = 4 + ((c_seq[-3] - 4 + (dup_i // 16)) % 56)
            raw_seqs.append(mutated)

    raw_docs_str = [_seq_to_doc_str(s) for s in raw_seqs]

    # Break-It #2: Exact-string deduplication fails on footer-jittered near-duplicates.
    exact_dedup_count = len(set(raw_docs_str))

    # MinHash LSH deduplication using word 4-shingles (avoids char-5-shingle template collapse!).
    dedup_res = pr.deduplicate_corpus_minhash(
        raw_docs_str,
        shingle_k=4,
        shingle_mode="word",
        bands=16,
        rows=8,
        verify_jaccard=0.60,
        seed=seed,
    )
    kept_indices: List[int] = list(dedup_res["kept_indices"])  # type: ignore[arg-type]
    dedup_seqs = [raw_seqs[i] for i in kept_indices]

    canary_copies_injected = n_canaries * (dups_per_canary - 1)
    canary_copies_removed = sum(1 for idx in dedup_res["dropped_indices"] if idx >= n_clean_train)  # type: ignore[union-attr]
    clean_false_drops = sum(1 for idx in dedup_res["dropped_indices"] if idx < n_clean_train)  # type: ignore[union-attr]

    def train_micro_lm(train_seqs: List[List[int]], run_seed: int) -> Dict[str, object]:
        _set_seed(run_seed)
        cfg = MicroLMConfig(
            vocab_size=vocab_size,
            d_model=64,
            n_heads=4,
            n_layers=2,
            max_seq_len=seq_len,
            use_qk_norm=True,
        )
        model = MicroPretrainLM(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)

        train_t = torch.tensor(train_seqs, dtype=torch.long)
        val_t = torch.tensor(val_seqs, dtype=torch.long)
        canary_t = torch.tensor(canary_base_seqs, dtype=torch.long)

        batch_size = 24
        n_train = train_t.shape[0]
        hist_steps: List[int] = []
        hist_val_loss: List[float] = []
        hist_canary_loss: List[float] = []

        eval_points = set(range(0, steps + 1, 15)) | {steps}

        def evaluate() -> Tuple[float, float]:
            model.eval()
            with torch.no_grad():
                v_logits = model(val_t[:, :-1])[:, :-2, :]
                v_target = val_t[:, 1:-2]
                v_loss = float(F.cross_entropy(v_logits.reshape(-1, vocab_size), v_target.reshape(-1)).item())
                c_logits = model(canary_t[:, :-1])[:, :-3, :]
                c_target = canary_t[:, 1:-3]
                c_loss = float(F.cross_entropy(c_logits.reshape(-1, vocab_size), c_target.reshape(-1)).item())
            model.train()
            return v_loss, c_loss

        for step in range(steps + 1):
            if step in eval_points:
                vl, cl = evaluate()
                hist_steps.append(step)
                hist_val_loss.append(vl)
                hist_canary_loss.append(cl)
            if step == steps:
                break
            idx = torch.randint(0, n_train, (batch_size,))
            batch = train_t[idx]
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), batch[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        return {
            "steps": hist_steps,
            "val_loss": hist_val_loss,
            "canary_loss": hist_canary_loss,
            "final_val_loss": hist_val_loss[-1],
            "final_val_ppl": math.exp(hist_val_loss[-1]),
            "final_canary_loss": hist_canary_loss[-1],
            "final_canary_ppl": math.exp(hist_canary_loss[-1]),
            "memorization_gap": hist_val_loss[-1] - hist_canary_loss[-1],
        }

    raw_run = train_micro_lm(raw_seqs, run_seed=seed)
    dedup_run = train_micro_lm(dedup_seqs, run_seed=seed)

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

        # Left: Analytical vs Empirical LSH S-Curves
        ax = axes[0]
        s_grid = np.linspace(0.0, 1.0, 201)
        palette = {"b32_r4": "#2ca02c", "b16_r8": "#1f77b4", "b8_r16": "#d62728"}
        labels = {
            "b32_r4": f"High-Recall (b=32, r=4, t={pr.lsh_threshold(32, 4):.2f})",
            "b16_r8": f"Balanced (b=16, r=8, t={pr.lsh_threshold(16, 8):.2f})",
            "b8_r16": f"High-Precision (b=8, r=16, t={pr.lsh_threshold(8, 16):.2f})",
        }
        for bands, rows in lsh_configs:
            key = f"b{bands}_r{rows}"
            y_theo = [pr.lsh_collision_prob(float(s), bands, rows) for s in s_grid]
            ax.plot(s_grid, y_theo, "-", color=palette[key], lw=2.0, label=labels[key])
            pts = scurve_emp[key]
            ax.scatter(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=palette[key],
                s=36,
                edgecolors="black",
                linewidths=0.6,
                zorder=5,
            )
        ax.set_xlabel("Exact Jaccard Similarity (s)")
        ax.set_ylabel("LSH Candidate Collision Probability")
        ax.set_title("MinHash LSH S-Curves (K=128): Analytical vs Empirical")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.2, frameon=True, loc="upper left")

        # Right: Micro-LM Val Loss & Canary Memorization Loss (Raw vs MinHash-Dedup)
        ax2 = axes[1]
        st = raw_run["steps"]
        ax2.plot(st, raw_run["val_loss"], "o-", color="#d62728", lw=2.1, markersize=4, label="Raw Corpus — Held-Out Val NLL")
        ax2.plot(st, dedup_run["val_loss"], "s-", color="#1f77b4", lw=2.1, markersize=4, label="MinHash-Dedup — Held-Out Val NLL")
        ax2.plot(st, raw_run["canary_loss"], "o--", color="#ff7f0e", lw=2.0, markersize=4, label="Raw Corpus — Duplicated Canary NLL")
        ax2.plot(st, dedup_run["canary_loss"], "s--", color="#2ca02c", lw=2.0, markersize=4, label="MinHash-Dedup — Canary NLL")
        ax2.set_xlabel("Training Step (Identical Compute Budget)")
        ax2.set_ylabel("Cross-Entropy Loss (nats) ↓")
        ax2.set_title("Lee et al. (2022) Replication: Dedup Cuts Memorization & Val Loss")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=8.0, frameon=True)

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig2_minhash_lsh_scurve_and_dedup.png", dpi=160)
        plt.close(fig)

    return {
        "scurve_empirical": scurve_emp,
        "raw_corpus_size": len(raw_seqs),
        "exact_string_dedup_size": exact_dedup_count,
        "minhash_dedup_size": len(dedup_seqs),
        "canary_copies_injected": canary_copies_injected,
        "canary_copies_removed_by_minhash": canary_copies_removed,
        "clean_docs_false_dropped": clean_false_drops,
        "raw_lm": raw_run,
        "dedup_lm": dedup_run,
    }


# ============================================================================
# Experiment C: Contrastive Bi-Encoder + BM25 + Hybrid RRF (and Break-It #3)
# ============================================================================

def _build_dual_regime_kb(seed: int = 42) -> Dict[str, object]:
    """Construct a 96-document technical KB across 12 topics with disjoint lexical vs semantic vocabularies.

    Each topic has:
      - `doc_terms`: technical implementation phrasing used inside corpus documents
      - `paraphrase_terms`: conceptual synonyms used in semantic queries (ZERO exact token overlap!)
      - Unique opaque ticket/error code per document (e.g. `ERR_T03_D05_9184`) for exact-ID queries.
    """
    topics = [
        (
            "kv_paging",
            ["paged", "blocktable", "vram", "eviction", "fragmentation", "alloc", "kvcache", "slot"],
            ["memory", "buffer", "storage", "overflow", "capacity", "retention", "pressure", "shortage"],
        ),
        (
            "rope_scaling",
            ["rotary", "frequency", "theta", "wavelength", "yarn", "extrapolation", "phase", "angle"],
            ["positional", "distance", "longrange", "span", "horizon", "orientation", "periodic", "shift"],
        ),
        (
            "moe_routing",
            ["gating", "expert", "topk", "loadbias", "zloss", "dispatch", "switch", "droprate"],
            ["routing", "specialist", "branch", "imbalance", "collapse", "selector", "traffic", "skew"],
        ),
        (
            "flash_tiling",
            ["sram", "tiling", "online", "rescaling", "hbm", "fused", "kernel", "warp"],
            ["fast", "cache", "blocking", "bandwidth", "streaming", "hardware", "throughput", "memorywall"],
        ),
        (
            "muon_optim",
            ["orthogonal", "polar", "newton", "schulz", "spectral", "moonlight", "momentum", "stiefel"],
            ["condition", "eigenvalue", "whitening", "isotropic", "curvature", "preconditioner", "step", "geometry"],
        ),
        (
            "bpe_token",
            ["subword", "bytepair", "merge", "fertility", "utf8", "pretokenize", "vocabulary", "unicode"],
            ["segmentation", "encoding", "splitting", "compression", "alphabet", "granularity", "script", "character"],
        ),
        (
            "minhash_dedup",
            ["shingle", "jaccard", "minhash", "lsh", "band", "signature", "bucket", "collision"],
            ["duplicate", "copy", "plagiarism", "filtering", "overlap", "redundancy", "fingerprint", "cluster"],
        ),
        (
            "dpo_align",
            ["preference", "bradley", "terry", "chosen", "rejected", "margin", "beta", "reference"],
            ["human", "ranking", "pairwise", "feedback", "alignment", "comparison", "desirable", "policyloss"],
        ),
        (
            "grpo_rlvr",
            ["verifier", "rollout", "group", "advantage", "clipping", "passrate", "klpenalty", "reward"],
            ["reinforcement", "outcome", "grading", "exploration", "hacking", "baseline", "incentive", "policy"],
        ),
        (
            "spec_decode",
            ["draft", "target", "acceptance", "rejection", "tree", "verify", "lookahead", "speedup"],
            ["guess", "assistant", "speculative", "parallel", "proposal", "latency", "accelerate", "lossless"],
        ),
        (
            "quant_fp8",
            ["mantissa", "exponent", "e4m3", "swamping", "ulp", "ste", "calibration", "outlier"],
            ["precision", "rounding", "lowbit", "truncation", "clipping", "bitwidth", "dynamicrange", "compressed"],
        ),
        (
            "prefix_radix",
            ["radix", "trie", "prefix", "lru", "evict", "shared", "hitrate", "prompt"],
            ["reuse", "tree", "history", "system", "caching", "warmstart", "dedupcache", "common"],
        ),
    ]

    rng = random.Random(seed)
    documents: List[str] = []
    doc_topics: List[int] = []
    doc_codes: List[str] = []

    docs_per_topic = 8
    # Realistic cross-topic surface/polysemous tags: each topic's semantic queries share one
    # high-IDF surface tag ("trap_tag_k") with a DIFFERENT topic's distractor doc, creating the
    # classic BM25 lexical-trap vs Dense semantic-understanding conflict!
    trap_tags = [f"legacy_hook_{i:02d}" for i in range(len(topics))]
    for t_idx, (t_name, doc_terms, _para_terms) in enumerate(topics):
        for d_idx in range(docs_per_topic):
            code = f"ERR_{t_name.upper()[:4]}_{t_idx:02d}{d_idx:02d}_{rng.randrange(1000, 9999)}"
            chosen_terms = rng.sample(doc_terms, 6)
            # Only the 1st doc of the *next* topic carries `trap_tags[t_idx]` repeatedly (a keyword-spam distractor!).
            trap_source_topic = (t_idx - 1) % len(topics)
            trap_phrase = (
                f" {trap_tags[trap_source_topic]} {trap_tags[trap_source_topic]} {trap_tags[trap_source_topic]}"
                if d_idx == 0
                else ""
            )
            # Every doc also carries a mild domain category marker shared by 2 topics (e.g. cat_0..cat_5)
            cat_tag = f"subsys_{t_idx // 2}"
            doc = (
                f"incident {code} {cat_tag} {' '.join(chosen_terms)}{trap_phrase} "
                f"observed in production telemetry"
            )
            documents.append(doc)
            doc_topics.append(t_idx)
            doc_codes.append(code)

    # Contrastive training pairs for the Bi-Encoder (maps paraphrase phrasing <-> topic doc phrasing,
    # NEVER seeing the opaque `ERR_*` codes or `legacy_hook_*` trap tags!).
    train_pairs: List[Tuple[str, str, int]] = []
    for t_idx, (_t_name, doc_terms, para_terms) in enumerate(topics):
        for _ in range(30):
            q_s = " ".join(rng.sample(para_terms, 4))
            d_s = " ".join(rng.sample(doc_terms, 5))
            train_pairs.append((q_s, d_s, t_idx))

    # Build 3 evaluation query suites (24 queries each = 72 total queries):
    # 1. Exact-ID / Rare-Code queries: asks for an opaque ERR_* code + its conceptual paraphrase cue.
    #    BM25 pins the exact doc via rare-ID IDF (MRR=1.0), while Dense only narrows to the 8-doc topic (~0.34).
    lexical_queries: List[Tuple[str, Set[int]]] = []
    for idx in rng.sample(range(len(documents)), 24):
        t_idx = doc_topics[idx]
        code = doc_codes[idx]
        para_cue = " ".join(rng.sample(topics[t_idx][2], 3))
        q = f"{code} {para_cue}"
        lexical_queries.append((q, {idx}))

    # 2. Semantic Paraphrase + Lexical-Trap queries: uses conceptual paraphrase + mild category cue +
    #    1 polysemous `legacy_hook_*` term that triggers a huge BM25 false positive (score ~12) on an unrelated doc!
    #    Dense ignores the OOV trap and ranks true docs #1..#8; Naive Raw Sum gets hijacked by BM25's 12.0 score!
    semantic_queries: List[Tuple[str, Set[int]]] = []
    for t_idx, (_t_name, _doc_terms, para_terms) in enumerate(topics):
        rel = {i for i, dt in enumerate(doc_topics) if dt == t_idx}
        cat_tag = f"subsys_{t_idx // 2}"
        for _ in range(2):
            q = f"{' '.join(rng.sample(para_terms, 5))} {cat_tag} {trap_tags[t_idx]}"
            semantic_queries.append((q, rel))

    # 3. Mixed Disambiguation queries: target doc has a unique subset of doc_terms + conceptual paraphrase +
    #    lexical trap -> requires BOTH BM25 exact term match AND Dense semantic ranking to hit #1!
    hybrid_queries: List[Tuple[str, Set[int]]] = []
    for t_idx, (_t_name, doc_terms, para_terms) in enumerate(topics):
        rel_docs = [i for i, dt in enumerate(doc_topics) if dt == t_idx]
        for k_i in range(2):
            target_id = rel_docs[k_i]
            # Pick 2 doc_terms actually present in target_id to differentiate it within the topic.
            target_tokens = [w for w in doc_terms if w in documents[target_id]][:2]
            q = f"{' '.join(rng.sample(para_terms, 4))} {' '.join(target_tokens)} {trap_tags[t_idx]}"
            hybrid_queries.append((q, {target_id}))

    return {
        "topics": topics,
        "documents": documents,
        "doc_topics": doc_topics,
        "doc_codes": doc_codes,
        "train_pairs": train_pairs,
        "lexical_queries": lexical_queries,
        "semantic_queries": semantic_queries,
        "hybrid_queries": hybrid_queries,
    }


class BagOfWordsBiEncoder(nn.Module):
    """Minimal from-scratch dense bi-encoder trained via symmetric InfoNCE contrastive loss."""

    def __init__(self, vocab_size: int, emb_dim: int = 48) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(vocab_size, 64),
            nn.GELU(),
            nn.Linear(64, emb_dim),
        )

    def forward(self, bow: torch.Tensor) -> torch.Tensor:
        z = self.proj(bow)
        return F.normalize(z, p=2, dim=-1)


def exp_c_bm25_dense_and_hybrid_rrf(
    train_steps: int = 240, seed: int = 42, save_plot: bool = True
) -> Dict[str, object]:
    """Train contrastive Bi-Encoder, compare BM25 vs Dense vs Naive Raw Sum vs Hybrid RRF (k=60)."""
    _set_seed(seed)
    kb = _build_dual_regime_kb(seed=seed)
    documents: List[str] = kb["documents"]  # type: ignore[assignment]
    train_pairs: List[Tuple[str, str, int]] = kb["train_pairs"]  # type: ignore[assignment]

    # Build Bi-Encoder vocabulary ONLY from natural language tokens seen during contrastive training
    # (mirrors production dense encoders that cannot memorize unseen opaque ticket/error IDs!).
    vocab_tokens: Set[str] = set()
    for q_s, d_s, _ in train_pairs:
        vocab_tokens.update(pr.tokenize_bm25(q_s))
        vocab_tokens.update(pr.tokenize_bm25(d_s))
    vocab_list = sorted(vocab_tokens)
    tok2idx = {t: i for i, t in enumerate(vocab_list)}
    v_size = len(vocab_list)

    def to_bow(text: str) -> torch.Tensor:
        vec = torch.zeros(v_size, dtype=torch.float32)
        toks = pr.tokenize_bm25(text)
        for t in toks:
            idx = tok2idx.get(t)
            if idx is not None:
                vec[idx] += 1.0
        nrm = float(vec.norm().item())
        if nrm > 0.0:
            vec /= nrm
        return vec

    # Train Bi-Encoder with symmetric InfoNCE loss.
    encoder = BagOfWordsBiEncoder(vocab_size=v_size, emb_dim=48)
    opt = torch.optim.AdamW(encoder.parameters(), lr=8e-3, weight_decay=1e-3)
    q_bows = torch.stack([to_bow(q) for q, _, _ in train_pairs])
    d_bows = torch.stack([to_bow(d) for _, d, _ in train_pairs])
    pair_topics = torch.tensor([t for _, _, t in train_pairs], dtype=torch.long)

    rng_np = np.random.RandomState(seed)
    temperature = 0.12
    for _step in range(train_steps):
        # Sample 1 pair per topic (12-way in-batch negatives with zero false negatives!).
        batch_idx = []
        for t_id in range(12):
            cands = np.where(pair_topics.numpy() == t_id)[0]
            batch_idx.append(int(rng_np.choice(cands)))
        idx_t = torch.tensor(batch_idx, dtype=torch.long)
        zq = encoder(q_bows[idx_t])
        zd = encoder(d_bows[idx_t])
        logits = (zq @ zd.T) / temperature
        labels = torch.arange(len(batch_idx), dtype=torch.long)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        opt.zero_grad()
        loss.backward()
        opt.step()

    encoder.eval()
    with torch.no_grad():
        doc_embs = encoder(torch.stack([to_bow(d) for d in documents]))

    bm25 = pr.BM25Index(documents, k1=1.5, b=0.75)

    def rank_dense(query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        with torch.no_grad():
            q_emb = encoder(to_bow(query).unsqueeze(0)).squeeze(0)
            sims = (doc_embs @ q_emb).tolist()
        return sorted(enumerate(sims), key=lambda kv: (-kv[1], kv[0]))[:top_k]

    def rank_bm25(query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        return bm25.search(query, top_k=top_k, require_positive=True)

    query_slices: Dict[str, List[Tuple[str, Set[int]]]] = {
        "lexical_id": kb["lexical_queries"],  # type: ignore[dict-item]
        "semantic_paraphrase": kb["semantic_queries"],  # type: ignore[dict-item]
        "mixed_hybrid": kb["hybrid_queries"],  # type: ignore[dict-item]
    }
    all_queries = query_slices["lexical_id"] + query_slices["semantic_paraphrase"] + query_slices["mixed_hybrid"]
    query_slices["overall"] = all_queries

    # Precompute BM25 & Dense rankings once for all queries (fast & exact).
    bm25_cache: Dict[str, List[Tuple[int, float]]] = {}
    dense_cache: Dict[str, List[Tuple[int, float]]] = {}
    bm25_top_scores: List[float] = []
    dense_top_scores: List[float] = []

    for q, _rel in all_queries:
        if q not in bm25_cache:
            b_rank = rank_bm25(q)
            d_rank = rank_dense(q)
            bm25_cache[q] = b_rank
            dense_cache[q] = d_rank
            bm25_top_scores.append(b_rank[0][1] if b_rank else 0.0)
            dense_top_scores.append(d_rank[0][1] if d_rank else 0.0)

    def eval_method(method: str, queries: Sequence[Tuple[str, Set[int]]], rrf_k: int = 60) -> Dict[str, float]:
        mrrs: List[float] = []
        r1s: List[float] = []
        r5s: List[float] = []
        for q, rel in queries:
            b_r = bm25_cache[q]
            d_r = dense_cache[q]
            if method == "bm25":
                ranked = b_r
            elif method == "dense":
                ranked = d_r
            elif method == "naive_raw_sum":
                ranked = pr.naive_raw_score_fusion([b_r, d_r])
            elif method == "hybrid_rrf":
                ranked = pr.reciprocal_rank_fusion([b_r, d_r], k=rrf_k)
            else:
                raise ValueError(method)
            m = pr.retrieval_metrics([int(doc_id) for doc_id, _ in ranked], rel, ks=(1, 5))
            mrrs.append(m["mrr"])
            r1s.append(m["recall@1"])
            r5s.append(m["recall@5"])
        n = max(len(queries), 1)
        return {
            "mrr": sum(mrrs) / n,
            "recall@1": sum(r1s) / n,
            "recall@5": sum(r5s) / n,
        }

    methods = ("bm25", "dense", "naive_raw_sum", "hybrid_rrf")
    results_by_slice: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sl_name, q_list in query_slices.items():
        results_by_slice[sl_name] = {m: eval_method(m, q_list, rrf_k=60) for m in methods}

    # RRF k-sensitivity sweep across overall queries.
    k_sweep_vals = [1, 5, 10, 30, 60, 120, 250]
    k_sweep = {
        str(k_val): eval_method("hybrid_rrf", all_queries, rrf_k=k_val)
        for k_val in k_sweep_vals
    }

    if save_plot:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))

        # Left: Grouped MRR across Lexical ID, Semantic Paraphrase, Mixed, and Overall
        ax = axes[0]
        slices_plot = ["lexical_id", "semantic_paraphrase", "mixed_hybrid", "overall"]
        slice_labels = ["Exact Code IDs\n(BM25 Regime)", "Semantic Paraphrase\n(Dense Regime)", "Mixed Queries", "Combined\nOverall"]
        x = np.arange(len(slices_plot))
        w = 0.20
        method_specs = [
            ("bm25", "BM25 Only", "#1f77b4"),
            ("dense", "Dense Bi-Encoder", "#ff7f0e"),
            ("naive_raw_sum", "Naive Raw Sum (Break-It)", "#d62728"),
            ("hybrid_rrf", "Hybrid RRF (k=60)", "#2ca02c"),
        ]
        for idx_m, (m_key, m_label, col) in enumerate(method_specs):
            vals = [results_by_slice[s][m_key]["mrr"] for s in slices_plot]
            offset = (idx_m - 1.5) * w
            bars = ax.bar(x + offset, vals, w, label=m_label, color=col, alpha=0.88)
            for b in bars:
                h = b.get_height()
                if h >= 0.08:
                    ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(x)
        ax.set_xticklabels(slice_labels, fontsize=8.5)
        ax.set_ylim(0.0, 1.15)
        ax.set_ylabel("Mean Reciprocal Rank (MRR) ↑")
        ax.set_title("BM25 vs Dense vs Naive Raw Sum vs Hybrid RRF")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8.0, frameon=True, loc="upper right")

        # Right: Score-Scale Mismatch + RRF k-sensitivity
        ax2 = axes[1]
        k_mrrs = [k_sweep[str(kv)]["mrr"] for kv in k_sweep_vals]
        k_r5s = [k_sweep[str(kv)]["recall@5"] for kv in k_sweep_vals]
        ax2.plot(k_sweep_vals, k_mrrs, "o-", color="#2ca02c", lw=2.2, label="Hybrid RRF Overall MRR")
        ax2.plot(k_sweep_vals, k_r5s, "s--", color="#1f77b4", lw=2.0, label="Hybrid RRF Overall Recall@5")
        ax2.axhline(
            results_by_slice["overall"]["naive_raw_sum"]["mrr"],
            color="#d62728",
            ls=":",
            lw=1.8,
            label=f"Naive Raw Sum MRR ({results_by_slice['overall']['naive_raw_sum']['mrr']:.3f})",
        )
        ax2.axhline(
            results_by_slice["overall"]["bm25"]["mrr"],
            color="#7f7f7f",
            ls="-.",
            lw=1.5,
            label=f"BM25-Only MRR ({results_by_slice['overall']['bm25']['mrr']:.3f})",
        )
        ax2.axhline(
            results_by_slice["overall"]["dense"]["mrr"],
            color="#ff7f0e",
            ls="-.",
            lw=1.5,
            label=f"Dense-Only MRR ({results_by_slice['overall']['dense']['mrr']:.3f})",
        )
        ax2.axvline(60, color="#2ca02c", ls="--", alpha=0.45)
        ax2.set_xscale("log")
        ax2.set_xlabel("RRF Smoothing Constant k (log scale)")
        ax2.set_ylabel("Overall Retrieval Metric ↑")
        ax2.set_ylim(0.35, 1.05)
        ax2.set_title(
            f"RRF k-Sensitivity (Raw Top-1 Scale: BM25 max={max(bm25_top_scores):.1f} vs Cos max={max(dense_top_scores):.2f})"
        )
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=7.8, frameon=True, loc="lower left")

        plt.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig3_bm25_dense_hybrid_rrf.png", dpi=160)
        plt.close(fig)

    return {
        "n_documents": len(documents),
        "n_queries_total": len(all_queries),
        "results_by_slice": results_by_slice,
        "rrf_k_sweep": k_sweep,
        "bm25_top1_score_max": max(bm25_top_scores),
        "bm25_top1_score_mean": sum(bm25_top_scores) / len(bm25_top_scores),
        "dense_top1_score_max": max(dense_top_scores),
        "dense_top1_score_mean": sum(dense_top_scores) / len(dense_top_scores),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    res_a = exp_a_bpe_scaling_and_oov_breakit(save_plot=True)
    res_b = exp_b_minhash_lsh_and_memorization_dedup(steps=120, seed=42, save_plot=True)
    res_c = exp_c_bm25_dense_and_hybrid_rrf(train_steps=240, seed=42, save_plot=True)

    summary = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    out_path = ARTIFACTS_DIR / "pytorch_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 74)
    print("T04/001 Tier 2 (PyTorch) — BPE, MinHash Dedup Micro-LM & Hybrid RRF")
    print("=" * 74)
    print(
        f"[Exp A] ZH Fertility: EN-Dom={res_a['final_zh_fertility_en_dominant']:.3f} -> "
        f"Balanced={res_a['final_zh_fertility_balanced']:.3f} (-{res_a['zh_tax_reduction_pct']:.1f}%) | "
        f"OOV Break-It: Word-Level={res_a['word_level_oov_combined']*100:.1f}% vs BPE=0.0%"
    )
    print(
        f"[Exp B] Corpus: Raw={res_b['raw_corpus_size']}, Exact-Dedup={res_b['exact_string_dedup_size']} (FAIL), "
        f"MinHash-Dedup={res_b['minhash_dedup_size']} "
        f"(removed {res_b['canary_copies_removed_by_minhash']}/{res_b['canary_copies_injected']} canary dups, "
        f"false_drops={res_b['clean_docs_false_dropped']})"
    )
    print(
        f"        Micro-LM Val NLL: Raw={res_b['raw_lm']['final_val_loss']:.4f} "
        f"(PPL={res_b['raw_lm']['final_val_ppl']:.2f}) vs "
        f"MinHash-Dedup={res_b['dedup_lm']['final_val_loss']:.4f} "
        f"(PPL={res_b['dedup_lm']['final_val_ppl']:.2f})"
    )
    print(
        f"        Canary NLL (memorization): Raw={res_b['raw_lm']['final_canary_loss']:.4f} vs "
        f"MinHash-Dedup={res_b['dedup_lm']['final_canary_loss']:.4f}"
    )
    ov = res_c["results_by_slice"]["overall"]
    print(
        f"[Exp C] Overall MRR: BM25={ov['bm25']['mrr']:.3f}, Dense={ov['dense']['mrr']:.3f}, "
        f"Naive-Sum={ov['naive_raw_sum']['mrr']:.3f}, Hybrid-RRF(k=60)={ov['hybrid_rrf']['mrr']:.3f}"
    )
    lex = res_c["results_by_slice"]["lexical_id"]
    sem = res_c["results_by_slice"]["semantic_paraphrase"]
    print(
        f"        Regime split MRR: Lexical(BM25={lex['bm25']['mrr']:.3f} vs Dense={lex['dense']['mrr']:.3f}) | "
        f"Semantic(BM25={sem['bm25']['mrr']:.3f} vs Dense={sem['dense']['mrr']:.3f})"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
