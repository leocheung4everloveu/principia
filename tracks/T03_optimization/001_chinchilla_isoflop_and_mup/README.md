# `T03/001` — Chinchilla IsoFLOP 计算最优缩放律与 $\mu$P 跨宽度超参零样本迁移

> **单元定位**：`T03_optimization` 开篇。直面大规模预训练的两大核心工程定律：（1）给定固定算力预算 $C \approx 6ND$，参数量 $N$ 与训练 Token 数 $D$ 应如何按 **Chinchilla IsoFLOP** 最优配比？（2）为何在**标准参数化（SP）**下于小模型调出的学习率无法迁移至大模型，以及**最大更新参数化（$\mu$P）**如何通过严格的宽度缩放律实现跨宽度 $\Theta(1)$ 特征演化与零样本最优学习率迁移。

---

## 1. 一手文献锚点（Primary Sources）

1. **Kaplan et al. (2020)**, *Scaling Laws for Neural Language Models*, arXiv:2001.08361（神经网络幂律缩放与固定学习率周期对 $N_{\text{opt}}$ 的高估）。
2. **Hoffmann et al. (NeurIPS 2022)**, *Training Compute-Optimal Large Language Models*（Chinchilla）, arXiv:2203.15556（Sec. 3.1–3.3，Eqs. 1–4：参数化损失 $L(N,D)$、拉格朗日算力最优指数 $a, b$ 与 IsoFLOP 抛物线拟合）。
3. **Besiroglu et al. (2024)**, *Chinchilla Scaling: A Replication Attempt*, arXiv:2404.10102（指出 Hoffmann et al. Approach 3 论文四舍五入系数对应 `~92.6 tok/param` 而非 `20 tok/param` 的实证复核）。
4. **Yang et al. (ICML 2022)**, *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*（$\mu$P）, arXiv:2203.03466（Table 3 & Fig. 1/8：Adam 下的 SP vs $\mu$P 缩放表、Coordinate Check 检验与零样本超参迁移）。

---

## 2. 零跳步数学推导

### 2.1 Chinchilla 拉格朗日最优配比定理

在参数化损失模型 $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$ 与训练算力约束 $C = 6 N D$ 下，构造拉格朗日函数 $\mathcal{J}(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda(6ND - C)$，分别对 $N, D$ 求偏导置零得：
$$\alpha A N^{-\alpha} = \lambda C = \beta B D^{-\beta}$$
联立 $D = C/(6N)$ 即得唯一解析最优解（Hoffmann et al., 2022, Eqs. 3–4）：
$$N_{\text{opt}}(C) = G\left(\frac{C}{6}\right)^a, \qquad D_{\text{opt}}(C) = G^{-1}\left(\frac{C}{6}\right)^b$$
$$a = \frac{\beta}{\alpha + \beta}, \qquad b = \frac{\alpha}{\alpha + \beta}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}, \qquad a + b \equiv 1$$
可见：在算力受限的前沿预训练中，模型规模与数据规模必须同步按幂律扩张；任何偏离 IsoFLOP 抛物线顶点（如 4× 过参数化、1/4 数据量）都将以相同 FLOPs 换取显著更高的损失。

### 2.2 为什么标准参数化（SP）在 Adam 下随宽度 $n$ 爆炸？

设隐藏层权重 $W \in \mathbb{R}^{n \times n}$，输入激活 $x \in \mathbb{R}^n$ 各分量满足 $\Theta(1)$。执行一步 Adam 更新时，由于 Adam 逐元素做梯度归一化，权重步长近似为秩-1 相关符号矩阵：
$$\Delta W_{ij} \approx -\eta \cdot \text{sign}(g_i)\,\text{sign}(x_j)$$
因此单步更新引起的激活增量满足：
$$\Delta h_i = \sum_{j=1}^{n} \Delta W_{ij} x_j = -\eta\,\text{sign}(g_i)\sum_{j=1}^{n} |x_j| \approx -\eta\,\text{sign}(g_i)\sqrt{\frac{2}{\pi}}\,n = \Theta(\eta \cdot n)$$
- **SP（$\eta$ 不随宽度缩放）**：隐藏层与输出层更新量随宽度 $n$ **严格线性爆炸 $\Theta(n)$**，导致宽度放大 $m = n/n_0$ 倍后最优学习率被迫左移约 $m$ 倍，小模型调出的学习率直接失稳！
- **$\mu$P（Adam Table 3 规则）**：保持输入层 $\text{lr}=\eta$、将隐藏层与读出层学习率按 **`\eta / m`** 缩放、并将读出层初始化标准差按 **`1 / m`** 缩放，从而保证所有隐藏层与输出 Logit 的单步及累计更新严格维持在宽度无关的 **$\Theta(1)$** 不变流形上。

---

## 3. 代码复现与验证入口

- **核心库模块**：
  - [`src/principia/scaling.py`](../../../src/principia/scaling.py)（零外部依赖）：`chinchilla_loss`、`chinchilla_optimal_allocation`、`fit_isoflop_parabola`、`fit_power_law_log10`（已由 `principia` 顶层导出）。
  - [`src/principia/mup.py`](../../../src/principia/mup.py)：`MuPMLPConfig`、`MuPMLP`、`run_mup_coordinate_check`。
- **Tier 1 纯 Python 验算**：[`pure_python_labs.py`](./pure_python_labs.py)（Lab 1 拉格朗日最优解与 IsoFLOP 指数 0.00% 误差反演；Lab 2 32 次蒙特卡洛精确验证 SP `15.76×` 爆炸 vs $\mu$P `0.98×` 恒定）。
- **Tier 2 PyTorch 复现**：[`pytorch_replication.py`](./pytorch_replication.py)（Exp A 单遍流式 IsoFLOP 抛物线族；Exp B 16× 宽度 Coordinate Check；Exp C `32 -> 512` 16× 宽度零样本学习率迁移）。
- **自动化回归测试**：[`test_t03_001.py`](./test_t03_001.py)（`pytest` 4/4 通过，耗时仅 `24.93s`）。

```bash
# 运行 T03/001 两层实验并生成 artifacts/
principia run T03/001 --tier all

# 运行本单元回归测试
pytest tracks/T03_optimization/001_chinchilla_isoflop_and_mup/test_t03_001.py -v
```

---

## 4. 实测数据与可视化结果（严格对应 [`unit_001_metrics.json`](./artifacts/unit_001_metrics.json)）

### 4.1 Tier 1 精确解析与宽度缩放定理验证

- **Lab 1（Chinchilla Approach 3 解析验证）**：在 $C = 5.76 \times 10^{23}\text{ FLOPs}$ 下，Hoffmann et al. 公布的四舍五入参数（$E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$）给出精确最优 $N_{\text{opt}} = 32.2\text{B}, D_{\text{opt}} = 2982.3\text{B}$（`92.6 tok/param`，与 Besiroglu et al. 2024 的复核完全一致），$L_{\text{opt}} = 1.9307$；同算力 4× 过参数化模型损失恶化 **`+0.0218 nats`**（`1.9525`）。5 档 IsoFLOP 抛物线反演精确恢复 $a = 0.4516$（误差 `0.00%`）、$b = 0.5484$（误差 `0.00%`）。
- **Lab 2（16× 宽度相关 Adam 步长证明，`n = 32 -> 512`）**：SP 下 $|\Delta h|$ 从 `0.2588` 线性暴涨 **`15.76×`** 至 `4.0780`，而 $\mu$P 严格保持 **`0.98×`**（`0.2588 -> 0.2549`）。

### 4.2 Exp A：单遍流式真实神经网络 IsoFLOP 曲线与算力最优前沿

在单遍流式幂律谱教师数据（`d_in=48, d_out=16, noise_std=0.25`，无重复 Epoch、余弦衰减严格匹配 $C=6ND$ 步数）上扫描 4 档算力预算 × 7 档宽度（28 组模型）：

| 算力预算 $C = 6ND$ | 拟合最优参数量 $N_{\text{opt}}$ | 拟合最优样本量 $D_{\text{opt}}$ | 抛物线顶点验证 MSE |
| :---: | :---: | :---: | :---: |
| `1.50e+08` | `2.7K` | `9.3K` | `0.0680` |
| `4.50e+08` | `4.9K` | `15.3K` | `0.0656` |
| `1.35e+09` | `7.6K` | `29.5K` | `0.0648` |
| `4.05e+09` | `9.8K` | `69.1K` | `0.0642` |

实测拟合出清晰的单调 U 型 IsoFLOP 抛物线族与算力最优幂律指数：**`a = 0.3912`**（$N_{\text{opt}} \propto C^{0.39}$）、**`b = 0.6088`**（$D_{\text{opt}} \propto C^{0.61}$），严格满足 $a + b = 1.0000$。

![Exp A: Empirical Chinchilla IsoFLOP Curves and Compute-Optimal Frontier](./artifacts/fig1_chinchilla_isoflop_curves.png)

### 4.3 Exp B：16× 宽度 Coordinate Check（`width = 64 -> 1024`, Yang et al. Fig. 8）

在 5 步 Adam 更新后监测各层累计特征演化量 $|h_\ell(5) - h_\ell(0)|$ 跨 16 倍宽度的增长倍率：
- **SP（标准参数化）**：`Hidden 2` 增长 **`21.41×`**，**`Readout logits` 爆炸 `53.16×`**！
- **$\mu$P（最大更新参数化）**：`Hidden 2` 仅 **`1.15×`**，**`Readout logits` 稳定在 `1.05×`**（近乎完美水平直线）。

![Exp B: muP Coordinate Check Across 16x Width](./artifacts/fig2_mup_coordinate_check.png)

### 4.4 Exp C：16× 宽度零样本最优学习率迁移（`width = 32 -> 512`, Yang et al. Fig. 1）

| 参数化 | 各宽度最优 $\log_2(\eta)$（`32 / 64 / 128 / 256 / 512`） | 最优学习率漂移 | 零样本迁移 $\eta^*(32) \to w=512$ 损失 | `w=512` 理想最优损失 |
| :--- | :---: | :---: | :---: | :---: |
| **SP** | `-6 / -7 / -7 / -8 / -9` | **左移 3 档（`8×`）** | **`1.878`**（相对理想恶化 `+0.429`） | `1.449` |
| **$\mu$P** | **`-6 / -6 / -6 / -6 / -5`** | **前 4 档精确重合（`0` 档）** | **`1.621`**（距理想仅 `+0.019`，且优于 `w=32` 的 `1.894`） | `1.602` |

![Exp C: Zero-Shot Optimal Learning Rate Transfer SP vs muP](./artifacts/fig3_mup_lr_transfer.png)

---

## 5. 偏差记录与实践细节

本单元复现中遇到的三项重要细节（含过高测试学习率触发 ReLU 死亡掩盖 SP Coordinate Check 增长、Hoffmann Approach 3 四舍五入系数给出 `92.6 tok/param` 的文献经典偏差、以及有限宽度下 SP 与 $\mu$P 读出初始化尺度对收敛速度的影响）均已记录于 [`MISTAKES.md`](./MISTAKES.md)。
