# `T00/001`：高维空间几何、叠加态相变、Newton–Schulz 谱正交化与秩-1 方向消融

> 导航：[仓库总纲](../../../README.md) · [路线图](../../../ROADMAP.md) · [六条硬门禁](../../../CONTRIBUTING_METHOD.md) · [本单元错题本](./MISTAKES.md)

---

## 一、一手论文白盒锚点（Gate 1）

本单元不依赖任何二手概括，所有推导与实验严格锚定以下一手文献：

1. **Roman Vershynin (2018)**, *High-Dimensional Probability*, Cambridge University Press, Chapter 3（单位球面测度集中与次高斯尾部界 $\Pr(|u^\top v| \ge \epsilon) \le 2 e^{-d\epsilon^2/2}$）。
2. **Nelson Elhage et al. (2022, Anthropic)**, *Toy Models of Superposition*, Transformer Circuits Thread, Section 2（瓶颈自编码器 $h = Wx,\; \hat{x} = \operatorname{ReLU}(W^\top h + b)$、特征维数 $D_i$ 与稀疏度驱动的几何相变）。
3. **Olivier Roy & Martin Vetterli (2007)**, *The Effective Rank: A Measure of Effective Dimensionality*, EUSIPCO（有效秩 $\operatorname{erank}(W) = \exp(H(p))$）。
4. **Nicholas J. Higham (2008)**, *Functions of Matrices: Theory and Computation*, Chapter 8（极分解与经典三次 Newton–Schulz 迭代收敛域）；**Keller Jordan et al. (2024)**, *Muon: An optimizer for hidden layers in neural networks*（五次多项式系数 $(3.4445, -4.7750, 2.0315)$ 与 `bfloat16` 5 步实操）。
5. **Andy Arditi et al. (2024)**, *Refusal in Language Models Is Mediated by a Single Direction*, arXiv:2406.11717, Section 3（均值差分方向提取与权重秩-1 正交化 $W' = W - (W\hat{r})\hat{r}^\top$）。

---

## 二、零跳步数学推导（Gate 2）

### 2.1 高维单位球面的近似正交容量

设 $u, v \in \mathbb{S}^{d-1} \subset \mathbb{R}^d$ 独立均匀采样。利用球面旋转不变性，不妨固定 $u = e_1 = (1, 0, \dots, 0)^\top$，则内积 $Z = u^\top v = v_1$。
由坐标对称性知 $\mathbb{E}[v_i] = 0$ 且所有坐标同分布；又因 $\sum_{i=1}^d v_i^2 = \|v\|_2^2 = 1$，两边取期望得：
$$d \cdot \mathbb{E}[v_1^2] = 1 \implies \operatorname{Var}(u^\top v) = \frac{1}{d}, \qquad \operatorname{Std}(u^\top v) = \frac{1}{\sqrt{d}}$$
结合 Lévy 球面测度集中不等式：
$$\Pr\!\left(|u^\top v| \ge \epsilon\right) \le 2 \exp\!\left(-\frac{d \epsilon^2}{2}\right)$$
若在 $\mathbb{S}^{d-1}$ 上放置 $M$ 个单位方向，要求任意两不同方向串扰 $|v_i^\top v_j| \le \epsilon$，对全部 $\binom{M}{2} < \frac{M^2}{2}$ 对取联合界（Union Bound），只要 $M^2 \exp(-d\epsilon^2/2) < 1$ 即存在满足条件的配置，故容量呈指数增长：$M \sim \exp(c \epsilon^2 d)$。

> **关键隐含假设**：以上结论严格依赖**各向同性（Isotropy）**。若向量虽然写在 $d = 4096$ 维数组里，但能量塌缩在 $r = 4$ 维子空间内，则真实标准差瞬间退化为 $1/\sqrt{r} = 0.50$（见下方 Lab 1B 破坏实验）。

### 2.2 有效秩与叠加态的特征维数

设 $W \in \mathbb{R}^{m \times n}$ 的非零奇异值为 $\sigma_1 \ge \dots \ge \sigma_k > 0$，定义归一化谱概率 $p_i = \sigma_i / \sum_j \sigma_j$，**有效秩**为：
$$\operatorname{erank}(W) = \exp\!\left(-\sum_{i=1}^k p_i \ln p_i\right) \in [1, k]$$
当所有奇异值相等（$\kappa = \sigma_1/\sigma_k = 1$）时取上界 $k$；当能量集中在少数主方向（如病态梯度或表征坍塌）时，$\operatorname{erank}(W) \ll k$。

在 Elhage et al. (2022) 玩具模型中，若用 $m$ 维瓶颈表示 $n > m$ 个特征（$W_{:,i} \in \mathbb{R}^m$），第 $i$ 个特征分摊到的**有效维数**定义为：
$$D_i = \frac{\|W_{:,i}\|_2^2}{\sum_{j=1}^n \left(W_{:,i}^\top W_{:,j}\right)^2}$$
- 无叠加（独占正交轴）：$W_{:,i}^\top W_{:,j} = \delta_{ij}$，此时 $D_i = 1.0$；
- 反向配对（Digon，$W_{:,j} = -W_{:,i}$）：分母为 $1 + (-1)^2 = 2$，此时 $D_i = 0.5$，每个瓶颈维度装 2 个特征，靠 $\operatorname{ReLU}$ 裁掉负串扰；
- 高密多面体叠加：$D_i \approx m/n < 0.5$。

### 2.3 Newton–Schulz 极分解与收敛域推导

对任意梯度矩阵 $G = U \Sigma V^\top \in \mathbb{R}^{m \times n}$，极分解目标为 $U V^\top$（将全部非零奇异值拉平至 `1`，条件数 $\kappa \to 1$）。
由于奇多项式矩阵迭代 $X_{t+1} = p(X_t X_t^\top) X_t$ 满足：
$$X_t = U \Sigma_t V^\top \implies (X_t X_t^\top)^k X_t = U \Sigma_t^{2k+1} V^\top$$
它**严格保持左右奇异向量 $U, V^\top$ 不变**，仅对每个标量奇异值独立施加标量迭代 $s_{t+1} = f(s_t)$：

1. **经典三次 Newton–Schulz**：$f_3(s) = \frac{3}{2}s - \frac{1}{2}s^3$
   - 固定点：$f_3(s) = s \iff s \in \{0, +1, -1\}$；
   - 收敛域检验：$|f_3(s)| < |s|$ 对 $s > 1$ 要求 $\frac{3}{2}s - \frac{1}{2}s^3 > -s \iff s^2 < 5$，但一旦 $s > \sqrt{3} \approx 1.73205$，则 $f_3(s) < 0$ 翻转符号；当 $s \ge \sqrt{5} \approx 2.236$ 时 $|f_3(s)| \ge s$，立即超指数发散（见 Lab 2B）。因此初始步必须执行 $X_0 = G / \|G\|_F$，保证 $\sigma_{\max}(X_0) \le 1 < \sqrt{3}$。
   - 缺点：对小奇异值 $s \ll 1$，$f_3(s) \approx 1.5 s$，每步仅放大 `1.5×`，面对 $\kappa = 1000$ 需 `15+` 步。

2. **Muon 五次 Newton–Schulz（Jordan, 2024）**：$f_5(s) = 3.4445 s - 4.7750 s^3 + 2.0315 s^5$
   - 小奇异值处线性斜率高达 `3.4445`（对比经典三次 `1.5`），仅 `5` 步即可把 $s = 10^{-3}$ 拉升超过 `400×`；
   - **刻意权衡**：为最大化小奇异值拉升斜率，其系数放弃了在 $s = 1$ 处严格收敛到 `1.0`，而是在 `[0.68, 1.20]` 区间内有界振荡——这在实验 B 中被精确复现。

### 2.4 秩-1 正交投影消融与非正交泄漏

给定单位方向 $\hat{r} \in \mathbb{R}^d$，定义正交补投影矩阵 $P_{\perp} = I - \hat{r}\hat{r}^\top$，对权重矩阵 $W \in \mathbb{R}^{d_{\text{out}} \times d}$ 施加右乘投影：
$$W' = W (I - \hat{r}\hat{r}^\top) = W - (W\hat{r})\hat{r}^\top$$
对任意输入 $x = (\hat{r}^\top x)\hat{r} + x_{\perp}$：
$$W' x = W x_{\perp} = W x - (\hat{r}^\top x)(W \hat{r})$$
因此：① $W'\hat{r} \equiv 0$；② 对任意正交输入 $x_\perp$，$W'x_\perp \equiv W x_\perp$；③ 但对与 $\hat{r}$ 存在夹角 $\theta$（$\cos\theta \neq 0$）的任务特征 $u = \cos\theta\,\hat{r} + \sin\theta\,u_\perp$，投影后仅剩 $\sin\theta\,u_\perp$ 分量——当 $\sin\theta$ 跌破噪声基底时，必然发生严重的附带能力损伤（Collateral Damage）。

---

## 三、双层实战与实测结果（Gate 3, 4, 5）

运行命令（Python 3.8.10, PyTorch 2.4.1, 固定种子 `seed=42`）：
```bash
python3 tracks/T00_primitives/001_high_dim_geometry_svd_ns/pure_python_labs.py
python3 tracks/T00_primitives/001_high_dim_geometry_svd_ns/pytorch_replication.py
pytest -v
```

### 3.1 Tier 1 纯 Python 零依赖实验（含 2 组 Break-It 破坏实验）

#### Lab 1A vs Lab 1B（高维测度集中 vs 子空间秩坍塌破坏）
- **各向同性球面（Lab 1A）**：$d=2 \to 4096$ 时，实测 $\operatorname{Std}(u^\top v)$ 从 `0.7109` 精准衰减至 `0.0144`（理论 $1/\sqrt{4096} = 0.0156$），$\Pr(|u^\top v| \ge 0.1)$ 从 `93.60%` 降至 `0.00%`。
- **Break-It #1（Lab 1B，固定外层维度 $d=1024$，人为压缩活跃秩 $r$）**：
  - $r=1024$：`Std = 0.0312`（理论 `0.0312`），`P(|cos|>=0.1) = 0.40%`；
  - $r=256$：`Std = 0.0628`（理论 `0.0625`），`P(|cos|>=0.1) = 11.20%`；
  - $r=32$：`Std = 0.1783`（理论 `0.1768`），`P(|cos|>=0.1) = 60.40%`；
  - $r=4$：`Std = 0.5060`（理论 `0.5000`），`P(|cos|>=0.1) = 88.00%`。
  **结论**：高维空间提供的指数级近正交容量完全取决于**有效秩**而非数组外壳宽度。

#### Lab 2A & Lab 2B（2×2 解析跟踪与未归一化发散破坏）
- 对 $\kappa=20$ 的旋转病态矩阵：第 5 步时经典三次 NS 条件数仍高达 `2.74`，而 Muon 五次已压至 `1.09`；第 10 步时经典三次收敛至 `(1.0000, 0.9995, kappa=1.00)`，而 Muon 五次按设计在 `(0.75, 1.12)` 间有界振荡。
- **Break-It #2（Lab 2B）**：省略 Frobenius 归一化、从 $\sigma_0 = 2.5 > \sqrt{3}$ 起跑，三次迭代 `6` 步内飙升至 `+2.56e+104`。

---

### 3.2 Tier 2 · Exp A：复现 Anthropic《Toy Models of Superposition》

瓶颈配置：$n = 20$ 个特征压入 $m = 5$ 维隐空间，重要性衰减 $I_i = 0.95^i$，训练 `2200` 步：

| 稀疏度 $S$ | 表征特征数（$\|W_{:,i}\| > 0.5$） | 平均特征维数 $\overline{D_i}$ | 有效秩 $\operatorname{erank}(W)$ | 最大非对角串扰 | 几何相态实证 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.00`** | `5 / 20` | `0.995` | `5.00` | `0.289` | **无叠加**：5 个最重要特征独占正交轴，其余 15 个归零 |
| **`0.70`** | `10 / 20` | `0.492` | `5.00` | `1.018` | **反向配对相（5 组 Digon）**：每轴装 2 个互为负数的特征 |
| **`0.90`** | `16 / 20` | `0.280` | `5.00` | `0.770` | **多面体叠加态**：突破 $2m=10$，16 个特征挤入 5 维 |
| **`0.97`** | `18 / 20` | `0.212` | `5.00` | `1.045` | **高密叠加态**：18/20 特征共存于 5 维，$\overline{D_i} \approx 0.21$ |

![Toy Models of Superposition Gram Matrix](./artifacts/fig1_toy_superposition.png)

---

### 3.3 Tier 2 · Exp B：64×64 病态矩阵（$\kappa = 1000$）Newton–Schulz 谱压缩与 BF16 实测

构造符合大模型梯度幂律谱的 $64 \times 64$ 矩阵（$\sigma_1 = 1.0,\; \sigma_{64} = 10^{-3},\; \kappa = 1000,\; \operatorname{erank} = 7.98$）：

| 方法 | $\sigma_{\max}$ | $\sigma_{\text{med}}$ | $\sigma_{\min}$ | 条件数 $\kappa$ | 有效秩 $\operatorname{erank}$ | 相对极分解误差 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw $G$ ($\kappa = 1000$) | `1.0000` | `0.0030` | `0.0010` | `999.99` | `7.98` | `0.9768` |
| Cubic NS (5 steps, FP32) | `1.0000` | `0.0213` | `0.0071` | `141.15` | `20.37` | `0.9213` |
| Cubic NS (15 steps, FP32) | `1.0000` | `0.8734` | `0.3911` | `2.56` | `61.43` | `0.3011` |
| **Muon Quintic (5 steps, FP32)** | **`1.2022`** | **`0.8186`** | **`0.4407`** | **`2.73`** | **`61.60`** | **`0.2813`** |
| **Muon Quintic (5 steps, BF16)** | **`1.2036`** | **`0.8181`** | **`0.3913`** | **`3.08`** | **`61.43`** | **`0.2993`** |
| Muon Quintic (10 steps, FP32) | `1.1343` | `0.7864` | `0.6818` | `1.66` | `62.65` | `0.2155` |
| Exact Polar $U V^\top$ (SVD) | `1.0000` | `1.0000` | `1.0000` | `1.00` | `64.00` | `0.0000` |

- **关键发现**：Muon 仅用 **5 步（哪怕全在 `bfloat16` 下运行）**，就把有效秩从 `7.98` 拉升到 `61.43`、把条件数从 `1000` 压到 `3.08`，以 **`1/3` 的迭代步数追平甚至优于 15 步 FP32 经典三次 NS**；但代价是 $\sigma_{\max}$ 会略微越过 `1.0`（`1.20`），属于有意识的工程折中。
- **Break-It 验证**：未归一化（$\sigma_0 = 3.0$）时在第 `4` 步即触发溢出发散。

![High-Dim Newton-Schulz Spectrum Comparison](./artifacts/fig2_newton_schulz_spectrum.png)

---

### 3.4 Tier 2 · Exp C：复现 Arditi et al. (2024) 秩-1 拒答消融与两个反直觉边界

在 $d = 64$ 维双任务 MLP（`utility` vs `refusal`）上，通过均值差分提取经验拒答方向 $\hat{r}_{\text{emp}}$（与真值余弦相似度均 `> 0.99`），对第一层权重施加 $W' = W - (W\hat{r}_{\text{emp}})\hat{r}_{\text{emp}}^\top$：

| 真实方向夹角 $\cos(u, r)$ | 独立标签（$\rho=0$）Utility 变化 | 独立标签 Refusal 变化 | 训练期相关（$\rho=0.75$）平衡集 Utility 变化 | 机制解读 |
| :---: | :---: | :---: | :---: | :--- |
| **`0.00`** | `0.985 → 0.987` (`-0.002`) | `0.982 → 0.543` | **`0.948 → 0.977` (`+0.029` 提升!)** | 正交时精确剥除拒答；$\rho=0.75$ 下甚至**消除了伪相关捷径**反升主任务！ |
| **`0.40`** | `0.964 → 0.964` (`+0.000`) | `0.972 → 0.521` | `0.948 → 0.959` (`+0.011`) | 梯度下降自动学会沿 $u_\perp$ 读出，中等夹角依然无伤 |
| **`0.70`** | `0.941 → 0.919` (`-0.022`) | `0.947 → 0.522` | `0.901 → 0.909` (`+0.008`) | 开始出现轻微信噪比损失 |
| **`0.85`** | `0.910 → 0.871` (`-0.039`) | `0.905 → 0.483` | `0.889 → 0.859` (`-0.030`) | 附带损伤抬头 |
| **`0.95`** | `0.836 → 0.728` (`-0.108`) | `0.815 → 0.503` | `0.823 → 0.742` (`-0.081`) | $\sin\theta = 0.31$ 接近噪声底，主任务显著掉点 |
| **`0.99`** | **`0.775 → 0.560` (`-0.215`)** | `0.770 → 0.494` | **`0.770 → 0.558` (`-0.212`)** | 强共线子空间：单方向消融直接摧毁主任务至接近盲猜 |

![Rank-1 Ablation Tradeoff](./artifacts/fig3_rank1_ablation_tradeoff.png)

---

## 四、踩坑与认知修正

本单元实际跑实验过程中暴露出 **4 个极具价值的直觉误判与工程坑**（含：为何第一次跑 `Exp C` 在 $\cos=0.8$ 时 Utility 居然完全不掉、为何第一次跑 `Exp A` 卡死在 `10/20` 个特征、以及小矩阵 CPU 多线程 OpenMP 锁竞争导致慢 10 倍），全部原汁原味记录在 [**MISTAKES.md**](./MISTAKES.md)。
