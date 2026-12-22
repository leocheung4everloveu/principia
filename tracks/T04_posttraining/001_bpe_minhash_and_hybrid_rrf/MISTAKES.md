# Empirical Discrepancy & Debugging Log (`T04/001`)

This log records genuine implementation bugs and experimental failure modes encountered while building and verifying Unit `T04/001`, along with their root causes and fixes.

---

## 1. Character 5-Shingle Template Collapse in `Exp B` (`false_drops = 282 / 360`)

- **Observed failure**: On the first run of `exp_b_minhash_lsh_and_memorization_dedup`, MinHash LSH (`shingle_k=5`, `mode="char"`, `b=16, r=8`) removed all `324/324` near-duplicate canary copies as intended, **but also falsely dropped `282 / 360` unique clean documents**, collapsing the deduplicated corpus to `90` documents and driving held-out validation perplexity from `5.05` up to a catastrophic `30.18`.
- **Root cause**:
  1. Documents were serialized as space-delimited short token IDs (`"t04 t05 t06 ..."`), where each character 5-shingle (`"t04 t"`, `"04 t0"`, `"4 t05"`) spans only ~1.5 tokens.
  2. Clean documents sampled transitions from a small 10-token cyclic group (`prev + 1 mod 10`), meaning two completely distinct documents from the same topic shared >80% of their character 5-shingles and collapsed into a single Union-Find component.
  3. Simultaneously, training for `220` steps × batch `32` (`7,040` draws) over a tiny 360-doc corpus corresponded to ~19 epochs per unique document—far outside the near-single-pass LLM pretraining regime, allowing the model to memorize even single-copy canaries (`Canary NLL = 0.17`).
- **Fix & Lesson**:
  - Added `shingle_mode="word"` to `principia.deduplicate_corpus_minhash` and switched `Exp B` to **word 4-shingles** over a 56-state modular-stride grammar (`1,200` unique clean docs + `948` footer-jittered canary near-duplicates = `2,160` raw docs, trained for `120` steps × batch `24` = ~2.4 epochs on deduped data).
  - Result: MinHash removed **`948 / 948` (100%)** of near-duplicate canaries with only **`9 / 1,200` (0.75%)** benign clean-doc collisions; held-out validation PPL improved from `6.62` (Raw) to `5.28` (MinHash-Dedup), and canary core NLL separated cleanly from `0.162` (verbatim memorization) to `5.110` (no memorization).
  - **Production takeaway**: Shingle width must exceed domain boilerplate/bigram scale (e.g., word 5-grams or char 13-grams in RefinedWeb / Dolma); undersized shingles cause catastrophic false-positive cluster chaining under Union-Find.

---

## 2. Zero-Score Tie-Break Pollution in `BM25Index.search` & RRF (`Exp C`: `RRF = 0.670` vs `Naive Sum = 0.965`)

- **Observed failure**: On the first run of `exp_c_bm25_dense_and_hybrid_rrf`, `Hybrid RRF (k=60)` scored **lower** (`MRR = 0.670`) than `BM25 Only` (`0.704`), `Dense Only` (`0.691`), and `Naive Raw Sum` (`0.965`).
- **Root cause** (two compounding retrieval-engineering bugs):
  1. **`BM25Index.search` emitted zero-score non-matching documents**: When a semantic paraphrase query had zero lexical overlap with the corpus, BM25 returned all `96` documents with score `0.0`, sorted by ascending `doc_id` (`0, 1, 2, ...`). Passing those zero-score ties into RRF awarded `doc_id = 0` a spurious rank-1 credit `1/(60+1) = 0.01639`, allowing a zero-match document to outrank the true rank-1 Dense document!
  2. **Unrealistic 0.0-score semantic queries hid scale mismatch**: Because BM25 returned `0.0` for *every* document on zero-overlap queries, `0.0 + Cosine` accidentally reduced `Naive Raw Sum` to pure `Dense`, masking the raw-score hijacking that occurs in production whenever a query contains any surface-overlap or polysemous term.
- **Fix & Lesson**:
  - Updated `BM25Index.search(..., require_positive=True)` in `src/principia/data_engine.py` to filter out zero-score non-matches (matching Lucene/Elasticsearch/BM25S inverted-index semantics), and truncated each retriever to a realistic `top_k = 20` candidate pool before fusion.
  - Added realistic cross-topic polysemous surface tags (`legacy_hook_*`) and subsystem markers in `Exp C` so BM25 produces realistic non-zero false-positive scores (`max = 8.25`, `mean = 6.08`) against bounded cosine scores (`max = 1.00`).
  - Result: On semantic queries, `Naive Raw Sum` collapsed to `MRR = 0.486` (hijacked by BM25's scale), while `Hybrid RRF (k=60)` achieved `1.000` on exact IDs, `1.000` on semantic paraphrases, and **`0.852` Overall MRR / `0.818` Recall@5**, strictly dominating `BM25 (0.540)`, `Dense (0.646)`, and `Naive Raw Sum (0.600)`.
  - **Production takeaway**: Never feed zero-score lexical ties or full-corpus tails into RRF; always filter to positive lexical hits and cap per-retriever candidate pools.

---

## 3. Core Package Export & Return-Key Mismatches (`pure_python_labs.py`)

- **Observed failure**: Initial Tier 1 run failed with `AttributeError: make_minhash_permutations` (missing re-export in `src/principia/__init__.py`) and `KeyError: 'exponent'` (`fit_power_law_log10` returns `"slope"`, not `"exponent"`).
- **Fix**: Re-exported `make_minhash_permutations` in `src/principia/__init__.py` and updated `pure_python_labs.py` to read `fit["slope"]`. Verified cleanly under both `principia run T04/001 --tier all` and `pytest`.
