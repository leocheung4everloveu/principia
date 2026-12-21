# `T01/001` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T01/001`.

---

## 1. Polysemantic OV Superposition (Dual-Diagonal `W_E W_OV W_U`) in Initial `Exp B/C`

- **Observed Behavior**: In the initial dual-task layout where `pos 0 = x0` was immediately followed by `pos 1 = (x0 + 1) mod 24` and Bigram positions received 75% of the loss weight (`sup_pos = [0, 2, 4, 6]`), the trained 1-layer 4-head model achieved `100.0%` on both Bigram and Copy, yet `Summed OV` diagonal Top-1 dropped to **`0.00%`**.
- **Root Cause**: Visual inspection of `W_E W_OV W_U` revealed two simultaneous bright bands: the main diagonal `j = i` (Copy) and a stronger super-diagonal `j = (i + 1) mod 24` (Bigram). Because attention heads could attend to the current position on Bigram steps (`pos 0, 2, 4`) to drive cross-entropy loss further toward zero, gradient descent superposed the Bigram operator onto `W_OV`, out-scaling the main diagonal under row-wise `argmax`. Furthermore, placing `(x0 + 1)` at `pos 1` allowed heads to read `x0` indirectly from `pos 1`.
- **Resolution**: Placing an independent random distractor at `pos 1` (eliminating `x0 + 1` leakage) and weighting Copy vs Bigram supervision (`1.6 : 0.4`) cleanly disentangled the two mechanisms: `W_E W_U` achieved `100.0%` on `+1 mod 24` Bigram while `sum_h W_E W_OV^h W_U` achieved `100.0%` diagonal Top-1 with eigenvalue copying score `+0.997`.

---

## 2. Rank-Constrained Multi-Head Collaboration (`d_head = 16 < V = 24`)

- **Observed Behavior**: No single attention head exceeded `75.0%` diagonal Top-1 in `W_E W_OV^h W_U` (`H0: 70.8%, H1: 54.2%, H2: 54.2%, H3: 75.0%`), yet the sum across all four heads achieved `100.0%` diagonal Top-1 (`eig_score = +0.997`).
- **Root Cause**: Each head's OV matrix satisfies `rank(W_OV^h) <= d_head = 16`, making it algebraically impossible for any individual head to represent a full-rank `24 x 24` identity copying matrix. The four heads divide the 24-token subspace across overlapping rank-16 projections that sum to a full-rank identity operator in the residual stream.

---

## 3. Why Unscaled Attention Still Converged at `d_head = 128` (`Exp A`)

- **Initial Hypothesis**: Removing `1 / sqrt(d_k)` at `d_head = 128` would permanently trap training near random chance.
- **Observed Behavior**: Unscaled attention collapsed initial attention entropy from `2.387` to `0.285` and delayed convergence by `7.0x` under Adam (`42` vs `6` steps to 90%) and `2.3x` under SGD (`16` vs `7` steps), but eventually reached `100%` accuracy on this single-layer retrieval task.
- **Root Cause**: Omitting `1 / sqrt(128)` simultaneously reduces the Softmax Jacobian norm (`~4.1x` in `Lab 1`) while increasing the chain-rule prefactor on `Q K^T` by `sqrt(128) = 11.3x`. In shallow 1-layer models at `d_head = 128`, this partial cancellation plus Adam's per-coordinate `1 / sqrt(v)` normalization allows delayed recovery—though after step 45, unscaled `||grad W_Q||_F` still underflows toward `1e-22` once weights sharpen further. Permanent training failure occurs more readily at larger `d_k` or deeper multi-layer stacks.

---

## 4. Cross-Track `pytest` Module Basename Collision

- **Observed Behavior**: Naming the new test file `test_unit_001.py` caused pytest collection to fail with `import file mismatch` against `tracks/T00_primitives/001_high_dim_geometry_svd_ns/test_unit_001.py`.
- **Resolution**: Renamed to `test_t01_001.py` and established `test_tXX_NNN.py` as the repository-wide naming convention in `CONTRIBUTING.md`.

---

## Scope Limitations

1. This unit studies 1-layer attention-only models without LayerNorm or MLPs; multi-layer K/Q/V composition and induction head phase transitions (Olsson et al., 2022) are replicated next in `T01/002`.
2. In real LLMs with LayerNorm, path expansion becomes locally linear around a fixed LayerNorm scale rather than globally exact across inputs.
