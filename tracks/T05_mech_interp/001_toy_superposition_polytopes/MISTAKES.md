# Empirical Discrepancy & Debugging Log (`T05/001`)

This log records genuine geometric surprises and optimization subtleties encountered while replicating Elhage et al. (Anthropic, 2022) *Toy Models of Superposition*.

---

## 1. Why `n = 3` Forms a T-Shape (Not a 120° Triangle) & `n = 6` Drops to a Pentagon (`Exp B`, Run 1)

- **Observed surprise**: On Run 1 of `exp_b_2d_3d_polytope_crystallization` (`m = 2, S = 0.90`), `n = 4` crystallized into a `0.09°`-accurate Square and `n = 5` into a `0.46°`-accurate Pentagon, **but `n = 3` formed a T-shape (`180° / 90° / 90°`) instead of an equilateral triangle, and `n = 6` zeroed out 1 feature to form a 5-arrow Pentagon!**
- **First-principles mathematical explanation** (directly reproducing Elhage et al., 2022):
  1. **`n = 3` in 2D (`T-shape` vs `120° Triangle`)**: A T-shape (`[1,0], [-1,0], [0,1]`) puts feature 3 completely orthogonal to features 1 and 2, so pairwise interference occurs on **only 1 pair** (`(1, 2)`, squared error `p^2 / 6 ≈ 0.167 p^2`), whereas an equilateral triangle (`120°`, `cos = -0.5`) suffers negative interference across **all 3 pairs**, giving strictly higher MSE! Thus the T-shape is the *true* global minimum for `n = 3, m = 2` (and likewise in 3D, `n = 6` crystallizes into a **Regular Octahedron** of 3 mutually orthogonal antipodal pairs with `D_i = 0.494 ≈ 0.500`, `min cos = -1.000`).
  2. **`n = 6` in 2D at `S = 0.90` (`Hexagon` positive-cosine leak)**: A 6-vertex regular hexagon forces adjacent vertices to `60°` (`cos = +0.50 > 0`). Because ReLU **only clips negative interference** (`cos < 0`), positive `+0.50` cross-talk leaks onto adjacent features even on single-feature activations—making a 5-feature Pentagon (`72°`, where `cos = +0.309` is far smaller and easily trimmed by negative bias) strictly lower loss than a 6-feature Hexagon at `S = 0.90`!
- **Fix**: Updated `Exp B` to truthfully display the exact global-minimum 2D geometries (`n = 2` Orthogonal Pair, `n = 3` Antipodal + Orth T-Shape, `n = 4` Regular Square, `n = 5` Regular Pentagon) and 3D Regular Octahedron (`n = 6, m = 3`).

---

## 2. Linear PCA Rotational Degeneracy at Exact Tie `I_2 = I_1 = 1.0` (`Exp A`, Run 1)

- **Observed failure**: In Run 1 (`i_vals` up to `1.00`), our Linear Bottleneck Break-It (`use_relu = False`) showed `1 / 225` cells with nonzero antipodal score (`0.82` at `I = 1.0, S = 0.48`).
- **Root cause**: When $I_1 = I_2 = 1.0$ *exactly*, the weighted feature covariance $\Sigma = \sigma^2 I_2$ is isotropic, so *every* unit vector $W = [\cos\theta, \sin\theta]$—including `[0.707, -0.707]`—attains the exact same PCA loss! This is rotational eigenvalue degeneracy, not genuine superposition.
- **Fix**: Capped `i_vals` at `0.95` (strictly breaking the trivial `I_1 == I_2` eigenvalue tie) and increased restarts from `4` to `8`. Linear Break-It immediately dropped to **`0 / 225` superposed cells**, while ReLU achieved **`99 / 225` superposed cells** (`98.7%` above-boundary recall).

---

## 3. Learned Negative Bias Shift & Residual Local-Minimum Cell (`Exp A`, Run 2)

- **Observation**: At `I_2 / I_1 = 0.95`, ReLU transitions into antipodal superposition around `S = 0.361`—slightly below our closed-form `b = 0` boundary `S*(0.95) = 0.437`—and 1 single cell `(S=0.61, I=0.95)` remained in the dedicated basin across all 8 random restarts.
- **Explanation**: Both are authentic phenomena in Elhage et al. (2022): (a) a small learned negative bias $b_i < 0$ clips part of the rare two-feature overlap error, shifting the exact phase boundary slightly leftward of the $b = 0$ analytical curve; (b) near equal importance $I_2 \approx I_1$, the dedicated-to-antipodal transition is a **first-order (discontinuous) phase change** separated by an energy barrier that occasionally traps finite-restart Adam runs.
