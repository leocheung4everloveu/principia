"""
Zero-dependency data-engine primitives for LLM pretraining and retrieval pipelines:
  - Byte-level BPE (Sennrich et al., 2016; Radford et al., 2019)
  - MinHash & LSH deduplication (Broder, 1997; Lee et al., 2022)
  - BM25 lexical search & Reciprocal Rank Fusion (Robertson & Zaragoza, 2009; Cormack et al., 2009)
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

# GPT-2-style pre-tokenization boundary pattern using Python stdlib `re` (zero third-party deps).
# Separates ASCII words, digits, CJK spans, punctuation/symbols, and whitespace so BPE merges
# cannot glue words onto adjacent punctuation or cross sentence boundaries.
_PRETOKENIZE_RE = re.compile(
    r"'(?:s|t|re|ve|m|ll|d)"
    r"| ?[A-Za-z]+"
    r"| ?[0-9]+"
    r"| ?[\u4e00-\u9fff]+"
    r"| ?[^\sA-Za-z0-9\u4e00-\u9fff]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Identifier-preserving lexical tokenizer for BM25 (keeps snake_case & error codes intact).
_BM25_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")

# 61-bit Mersenne prime for universal hashing in MinHash: P = 2^61 - 1.
_MERSENNE_PRIME_61 = (1 << 61) - 1


def pretokenize_gpt2_like(text: str) -> List[str]:
    """Split text into lossless boundary-respecting chunks (concatenation == text)."""
    if not text:
        return []
    return _PRETOKENIZE_RE.findall(text)


def _merge_sequence_pair(seq: Tuple[int, ...], pair: Tuple[int, int], new_id: int) -> Tuple[int, ...]:
    """Replace all non-overlapping left-to-right occurrences of `pair` with `new_id`."""
    a, b = pair
    out: List[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class ByteLevelBPE:
    """From-scratch byte-level Byte-Pair Encoding tokenizer (base vocab 0..255).

    Because the base alphabet covers all 256 raw byte values, every valid UTF-8 string
    (ASCII, code, CJK, emojis) encodes with zero out-of-vocabulary (<UNK>) tokens and
    decodes back byte-for-byte losslessly.
    """

    def __init__(self, pretokenize: bool = True) -> None:
        self.pretokenize = pretokenize
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: List[Tuple[int, int, int]] = []
        self.merge_rank: Dict[Tuple[int, int], int] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def train(self, texts: Sequence[str], vocab_size: int, min_pair_freq: int = 2) -> Dict[str, int]:
        """Train BPE merge rules from raw UTF-8 byte streams up to `vocab_size`."""
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256 for byte-level BPE, got {vocab_size}")

        # Reset state for deterministic re-training.
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []
        self.merge_rank = {}

        # Count weighted unique chunks so merge iterations scale with unique chunks, not corpus length.
        chunk_counts: Counter[Tuple[int, ...]] = Counter()
        for text in texts:
            if not text:
                continue
            pieces = pretokenize_gpt2_like(text) if self.pretokenize else [text]
            for piece in pieces:
                raw = tuple(piece.encode("utf-8"))
                if raw:
                    chunk_counts[raw] += 1

        target_merges = vocab_size - 256
        merges_performed = 0

        for step in range(target_merges):
            pair_freqs: Dict[Tuple[int, int], int] = defaultdict(int)
            for seq, freq in chunk_counts.items():
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair_freqs[(seq[i], seq[i + 1])] += freq

            if not pair_freqs:
                break

            # Deterministic tie-breaking: highest frequency first, then lexicographically smallest pair.
            best_pair, best_freq = min(pair_freqs.items(), key=lambda kv: (-kv[1], kv[0]))
            if best_freq < min_pair_freq:
                break

            new_id = 256 + step
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.merges.append((best_pair[0], best_pair[1], new_id))
            self.merge_rank[best_pair] = step
            merges_performed += 1

            # Update chunk counts in place.
            next_counts: Counter[Tuple[int, ...]] = Counter()
            a, b = best_pair
            for seq, freq in chunk_counts.items():
                if len(seq) >= 2 and a in seq:
                    merged = _merge_sequence_pair(seq, best_pair, new_id)
                    next_counts[merged] += freq
                else:
                    next_counts[seq] += freq
            chunk_counts = next_counts

        return {
            "vocab_size": self.vocab_size,
            "merges_performed": merges_performed,
            "unique_chunks_final": len(chunk_counts),
        }

    def _encode_bytes_piece(self, raw_bytes: bytes) -> List[int]:
        seq = tuple(raw_bytes)
        if len(seq) < 2 or not self.merge_rank:
            return list(seq)
        while len(seq) >= 2:
            best_pair: Optional[Tuple[int, int]] = None
            best_rank = 1 << 60
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                rank = self.merge_rank.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            new_id = 256 + best_rank
            seq = _merge_sequence_pair(seq, best_pair, new_id)
        return list(seq)

    def encode(self, text: str) -> List[int]:
        """Encode arbitrary UTF-8 string into integer token IDs with 0% <UNK>."""
        if not text:
            return []
        pieces = pretokenize_gpt2_like(text) if self.pretokenize else [text]
        ids: List[int] = []
        for piece in pieces:
            ids.extend(self._encode_bytes_piece(piece.encode("utf-8")))
        return ids

    def decode_bytes(self, token_ids: Sequence[int]) -> bytes:
        """Decode token IDs back to exact raw UTF-8 bytes."""
        return b"".join(self.vocab[tid] for tid in token_ids)

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token IDs back to a UTF-8 string."""
        return self.decode_bytes(token_ids).decode("utf-8", errors="replace")


def bpe_compression_stats(tokenizer: ByteLevelBPE, texts: Sequence[str]) -> Dict[str, float]:
    """Measure UTF-8 bytes/token compression ratio and tokens/character fertility."""
    total_bytes = 0
    total_chars = 0
    total_tokens = 0
    exact_roundtrips = 0
    for text in texts:
        ids = tokenizer.encode(text)
        total_bytes += len(text.encode("utf-8"))
        total_chars += len(text)
        total_tokens += len(ids)
        if tokenizer.decode(ids) == text:
            exact_roundtrips += 1
    return {
        "total_bytes": float(total_bytes),
        "total_chars": float(total_chars),
        "total_tokens": float(total_tokens),
        "bytes_per_token": total_bytes / max(total_tokens, 1),
        "tokens_per_char": total_tokens / max(total_chars, 1),
        "roundtrip_exact_rate": exact_roundtrips / max(len(texts), 1),
    }


# ---------------------------------------------------------------------------
# MinHash & Locality-Sensitive Hashing (LSH)
# ---------------------------------------------------------------------------

def extract_shingles(text: str, k: int = 5, mode: str = "char") -> Set[str]:
    """Extract character or word k-shingles from text."""
    if k <= 0:
        raise ValueError(f"shingle width k must be positive, got {k}")
    norm = " ".join(text.lower().split())
    if not norm:
        return set()
    if mode == "char":
        if len(norm) < k:
            return {norm}
        return {norm[i : i + k] for i in range(len(norm) - k + 1)}
    if mode == "word":
        words = norm.split()
        if len(words) < k:
            return {" ".join(words)}
        return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}
    raise ValueError(f"Unknown shingle mode '{mode}'; expected 'char' or 'word'.")


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Exact Jaccard similarity |A ∩ B| / |A ∪ B|."""
    if not set_a and not set_b:
        return 1.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union > 0 else 0.0


def _shingle_hash61(shingle: str) -> int:
    """Deterministic cross-process 61-bit hash of a shingle via BLAKE2b."""
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % _MERSENNE_PRIME_61


def make_minhash_permutations(num_perm: int = 128, seed: int = 42) -> List[Tuple[int, int]]:
    """Generate deterministic universal-hash permutation parameters (a, b) mod (2^61 - 1)."""
    if num_perm <= 0:
        raise ValueError(f"num_perm must be positive, got {num_perm}")
    rng = random.Random(seed)
    return [
        (rng.randrange(1, _MERSENNE_PRIME_61), rng.randrange(0, _MERSENNE_PRIME_61))
        for _ in range(num_perm)
    ]


def minhash_signature(
    shingles: Iterable[str],
    num_perm: int = 128,
    seed: int = 42,
    permutations: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[int, ...]:
    """Compute a K-permutation MinHash signature over a shingle set."""
    perms = list(permutations) if permutations is not None else make_minhash_permutations(num_perm, seed)
    hashed = [_shingle_hash61(s) for s in set(shingles)]
    if not hashed:
        return tuple(_MERSENNE_PRIME_61 for _ in perms)
    p = _MERSENNE_PRIME_61
    sig: List[int] = []
    for a, b in perms:
        min_val = p
        for x in hashed:
            h = (a * x + b) % p
            if h < min_val:
                min_val = h
        sig.append(min_val)
    return tuple(sig)


def minhash_jaccard_estimate(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """Unbiased MinHash Jaccard estimate = fraction of matching signature coordinates."""
    if len(sig_a) != len(sig_b) or not sig_a:
        raise ValueError("MinHash signatures must be non-empty and of equal length.")
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / len(sig_a)


def lsh_collision_prob(jaccard: float, bands: int, rows: int) -> float:
    """Analytical LSH candidate collision probability P(collide | s) = 1 - (1 - s^r)^b."""
    if not (0.0 <= jaccard <= 1.0):
        raise ValueError(f"jaccard must be in [0, 1], got {jaccard}")
    return 1.0 - (1.0 - (jaccard ** rows)) ** bands


def lsh_threshold(bands: int, rows: int) -> float:
    """Approximate S-curve inflection threshold t ≈ (1 / b)^(1 / r)."""
    return (1.0 / bands) ** (1.0 / rows)


class MinHashLSH:
    """Banded Locality-Sensitive Hashing index for near-duplicate document detection."""

    def __init__(self, bands: int, rows: int) -> None:
        if bands <= 0 or rows <= 0:
            raise ValueError("bands and rows must both be positive integers.")
        self.bands = bands
        self.rows = rows
        self.num_perm = bands * rows
        self._buckets: List[Dict[Tuple[int, ...], List[Hashable]]] = [
            defaultdict(list) for _ in range(bands)
        ]

    def insert(self, doc_id: Hashable, signature: Sequence[int]) -> None:
        if len(signature) != self.num_perm:
            raise ValueError(f"Expected signature length {self.num_perm}, got {len(signature)}")
        sig_t = tuple(signature)
        for b in range(self.bands):
            start = b * self.rows
            key = sig_t[start : start + self.rows]
            self._buckets[b][key].append(doc_id)

    def query_candidates(self, signature: Sequence[int]) -> Set[Hashable]:
        """Return all indexed doc_ids sharing at least one identical band with `signature`."""
        if len(signature) != self.num_perm:
            raise ValueError(f"Expected signature length {self.num_perm}, got {len(signature)}")
        sig_t = tuple(signature)
        cands: Set[Hashable] = set()
        for b in range(self.bands):
            start = b * self.rows
            key = sig_t[start : start + self.rows]
            bucket = self._buckets[b].get(key)
            if bucket:
                cands.update(bucket)
        return cands

    def candidate_pairs(self) -> Set[Tuple[Hashable, Hashable]]:
        """Enumerate all unordered candidate near-duplicate pairs colliding in >= 1 band."""
        pairs: Set[Tuple[Hashable, Hashable]] = set()
        for table in self._buckets:
            for members in table.values():
                if len(members) < 2:
                    continue
                for i in range(len(members)):
                    for j in range(i + 1, len(members)):
                        a, b = members[i], members[j]
                        if a != b:
                            pair = (a, b) if str(a) <= str(b) else (b, a)
                            pairs.add(pair)
        return pairs


def deduplicate_corpus_minhash(
    documents: Sequence[str],
    shingle_k: int = 5,
    shingle_mode: str = "char",
    bands: int = 16,
    rows: int = 8,
    verify_jaccard: Optional[float] = 0.5,
    seed: int = 42,
) -> Dict[str, object]:
    """Deduplicate a document list via MinHash LSH + optional exact Jaccard verification.

    Keeps the earliest document in each duplicate connected component (Union-Find).
    """
    num_perm = bands * rows
    perms = make_minhash_permutations(num_perm=num_perm, seed=seed)
    shingles_list = [extract_shingles(doc, k=shingle_k, mode=shingle_mode) for doc in documents]
    lsh = MinHashLSH(bands=bands, rows=rows)
    for idx, sh in enumerate(shingles_list):
        sig = minhash_signature(sh, permutations=perms)
        lsh.insert(idx, sig)

    parent = list(range(len(documents)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            # Always keep the smallest index as canonical representative.
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    raw_pairs = lsh.candidate_pairs()
    verified_pairs = 0
    for a, b in raw_pairs:
        ia, ib = int(a), int(b)
        if verify_jaccard is None:
            union(ia, ib)
            verified_pairs += 1
        else:
            sim = jaccard_similarity(shingles_list[ia], shingles_list[ib])
            if sim >= verify_jaccard:
                union(ia, ib)
                verified_pairs += 1

    kept_indices = [i for i in range(len(documents)) if find(i) == i]
    dropped_indices = [i for i in range(len(documents)) if find(i) != i]
    return {
        "kept_indices": kept_indices,
        "dropped_indices": dropped_indices,
        "candidate_pair_count": len(raw_pairs),
        "verified_pair_count": verified_pairs,
        "dedup_ratio": len(dropped_indices) / max(len(documents), 1),
    }


# ---------------------------------------------------------------------------
# BM25 Lexical Search & Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------

def tokenize_bm25(text: str) -> List[str]:
    """Lowercase identifier-preserving lexical tokenizer."""
    return _BM25_TOKEN_RE.findall(text.lower())


class BM25Index:
    """Okapi BM25 lexical search engine (Robertson & Zaragoza, 2009)."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(documents)
        self.doc_lens: List[int] = []
        self.term_freqs: List[Counter[str]] = []
        self.doc_freqs: Counter[str] = Counter()

        for doc in documents:
            toks = tokenize_bm25(doc)
            self.doc_lens.append(len(toks))
            tf = Counter(toks)
            self.term_freqs.append(tf)
            for term in tf:
                self.doc_freqs[term] += 1

        self.avgdl = sum(self.doc_lens) / max(self.n_docs, 1)

    def idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def score_all(self, query: str) -> List[float]:
        q_terms = tokenize_bm25(query)
        scores = [0.0] * self.n_docs
        if not q_terms or self.n_docs == 0:
            return scores
        for term in q_terms:
            if term not in self.doc_freqs:
                continue
            term_idf = self.idf(term)
            for i in range(self.n_docs):
                tf = self.term_freqs[i].get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[i]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-12)))
                scores[i] += term_idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def search(self, query: str, top_k: int = 10, require_positive: bool = True) -> List[Tuple[int, float]]:
        scores = self.score_all(query)
        pairs = [(i, s) for i, s in enumerate(scores) if (s > 0.0 if require_positive else True)]
        ranked = sorted(pairs, key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Tuple[Hashable, float]]],
    k: int = 60,
    top_k: Optional[int] = None,
) -> List[Tuple[Hashable, float]]:
    """Scale-invariant Reciprocal Rank Fusion (Cormack et al., SIGIR 2009):
    RRF(d) = sum_m 1 / (k + rank_m(d)), with 1-indexed ranks.
    """
    if k < 0:
        raise ValueError(f"RRF smoothing constant k must be >= 0, got {k}")
    fused: Dict[Hashable, float] = defaultdict(float)
    for ranking in rankings:
        for rank_idx, (doc_id, _score) in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (k + rank_idx)
    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return ordered[:top_k] if top_k is not None else ordered


def naive_raw_score_fusion(
    rankings: Sequence[Sequence[Tuple[Hashable, float]]],
    top_k: Optional[int] = None,
) -> List[Tuple[Hashable, float]]:
    """Break-It baseline: unnormalized raw-score addition across heterogeneous rankers."""
    fused: Dict[Hashable, float] = defaultdict(float)
    for ranking in rankings:
        for doc_id, score in ranking:
            fused[doc_id] += float(score)
    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return ordered[:top_k] if top_k is not None else ordered


def retrieval_metrics(
    ranked_ids: Sequence[Hashable],
    relevant_ids: Set[Hashable],
    ks: Sequence[int] = (1, 3, 5),
) -> Dict[str, float]:
    """Compute MRR and Recall@k for a single ranked retrieval list."""
    mrr = 0.0
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            mrr = 1.0 / rank
            break
    out: Dict[str, float] = {"mrr": mrr}
    n_rel = max(len(relevant_ids), 1)
    for k in ks:
        hits = sum(1 for d in ranked_ids[:k] if d in relevant_ids)
        out[f"recall@{k}"] = hits / n_rel
    return out
