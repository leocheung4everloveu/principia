# `T01/002` Empirical Discrepancies & Limitations Log

Record of implementation defects, counterintuitive experimental outcomes, and scope limitations encountered during the replication of `T01/002`.

---

## 1. Parity-Filter Shortcut Induced by Odd-Only Training Offsets (`Exp C`)

- **Initial Design & Observed Behavior**: The first run trained on odd repeat offsets `(7, 9, 11, 13, 15)` and tested OOD generalization on even offsets `(8, 10, 12, 14, 16, 18)`. Although in-distribution repeat accuracy reached `92.64%` (`L1H1` OV copying `100.0%, eig=+0.999`), zero-shot accuracy on unseen even offsets dropped to **`2.73%`** (below random chance `4.17%`).
- **Root Cause**: Because every training repeat satisfied `offset - 1 in {6, 8, 10, 12, 14}` (always even), the learned absolute positional embeddings `W_pos` encoded a sharp **parity checkerboard mask** in L1 QK attention—attending exclusively to same-parity positions while actively suppressing opposite-parity positions. Inspection of the L1 attention heatmap on `offset = 12` directly confirmed the alternating checkerboard pattern.
- **Resolution**: Training on mixed-parity offsets `(7, 8, 9, 13, 14, 15)` eliminated the parity shortcut and lifted unseen interpolated offsets `(10, 11, 12)` to `36.6%–39.1%` (`7x–12x` above the 1-layer control).

---

## 2. Hybrid Content-Positional Induction Under Learned Absolute `W_pos`

- **Observed Behavior**: Even after breaking the parity shortcut, zero-shot accuracy on unseen interpolated offsets `(10, 11, 12)` plateaued at `~38%` (below the `91.5%` in-distribution rate) and decayed across unseen extrapolated offsets `16 -> 17 -> 18` (`20.7% -> 6.8% -> 3.7%`).
- **Root Cause**: With finite vocabulary (`V = 24`), unrelated random tokens collide with probability `1/24` at non-target positions. To suppress false token collisions, the L1 induction heads combine content matching (`K-composition`) with a learned positional distance prior from `W_pos` that downweights distances absent from training (`10..12` and `>= 16`). This directly motivates relative rotational position encodings (RoPE), replicated in `T01/003`.

---

## 3. `<BOS>` Sentinel Requirement & Frobenius Upper Bound `1 / sqrt(r)` in `Lab 1`

- **Observed Behavior (Pos-0 Contamination)**: In the initial hand-crafted 2-layer induction machine (`Lab 1`), allowing the first occurrence `[A, B]` to start at `pos = 0` lowered accuracy from `100%` to `85%`. Because causal attention at `pos = 0` has no predecessor `j = -1`, L0 is forced to self-attend (`0 -> 0`) and writes `A` into position 0's previous-token slot, splitting L1 attention 50/50 between `pos 0` (`A`) and `pos 1` (`B`). Reserving position 0 as a `<BOS>` sentinel restored `100.0%` accuracy (`mean L1 attn = 1.0000`).
- **Observed Behavior (`K-Comp = 0.354 != 1.0`)**: For two rank-`V` orthogonal projection matrices sharing an exact `V`-dimensional subspace (`V = 8`), `||A B^T||_F / (||A||_F ||B||_F) = sqrt(V) / (sqrt(V) * sqrt(V)) = 1 / sqrt(V) = 0.35355`, not `1.0` (which holds only for rank-1 matrices).

---

## 4. Overlapping Slice Error During Tensor Copy

- **Observed Behavior**: Setting `train_offsets` starting at `6` with `span_len = 7` caused `tokens[b, s2:s2+7] = tokens[b, s1:s1+7]` to raise a PyTorch overlapping-memory `RuntimeError`.
- **Resolution**: Enforced non-overlapping offsets (`offset >= span_len = 7`) and used `.clone()` defensively on slice copies.

---

## Scope Limitations

1. This unit uses learned absolute `W_pos` without LayerNorm or MLPs; relative position extrapolation via RoPE and YaRN scaling is studied next in `T01/003`.
2. In larger language models, induction circuits generalize beyond exact token copying to fuzzy/semantic pattern completion mediated by multi-layer attention and MLP composition.
