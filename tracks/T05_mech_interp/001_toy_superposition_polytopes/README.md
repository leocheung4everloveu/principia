# Unit `T05/001` — 玩具叠加态相图、Thomson 多面体结晶与相关性组织几何

> **Track**: `T05_mech_interp`（机制可解释性 — 开篇单元）  
> **Primary Literature**:
> - Elhage, Hume, Olsson, Schiefer, Henighan, Kravec, Hatfield-Dodds, Lasenby, Drain, Chen, Grosse, McCandlish, Kaplan, Amodei, Wattenberg, & Olah (Anthropic, Sept 2022), *Toy Models of Superposition* (Transformer Circuits Thread)

---

## 1. 第一性原理推导（Zero-Skip Derivations）

### 1.1 捆绑权重 ReLU 瓶颈模型与 2-in-1 精确一阶相变边界

考虑 Elhage 等（2022）的捆绑自编码器 $h = W x \in \mathbb{R}^m$（$m \ll n$）、$\hat{x} = \text{ReLU}(W^\top h + b)$，稀疏输入满足 $x_i = 0$（概率 $S$）或 $x_i \sim U(0, 1)$（概率 $p = 1 - S$），加权重构损失为 $\mathcal{L} = \mathbb{E}_x\bigl[\sum_{i=1}^n I_i (x_i - \hat{x}_i)^2\bigr]$。

对最小解析系统 $n = 2$ 个特征压缩进 $m = 1$ 维隐空间（$I_1 = 1,\; I_2 = I \in (0, 1]$）：
1. **独占相（Dedicated Phase，$W = [1, 0]$，最优常偏置 $b_2^* = \frac{1-S}{2}$）**：特征 1 零误差，特征 2 退化为常数预测，精确期望损失为：
   $$\mathcal{L}_{\text{ded}}^* = I\left(\frac{1 - S}{3} - \frac{(1 - S)^2}{4}\right) = I \cdot \frac{(1 - S)(1 + 3S)}{12}$$
2. **对跖叠加相（Antipodal Superposition，$W = [1, -1],\; b = [0, 0]$）**：  
   仅当单一特征激活时，$\text{ReLU}(-x_i) = 0$ **完全截断负向串扰**，重构误差为零！干涉仅发生在两特征**同时激活**（概率 $(1 - S)^2$）时。利用单位正方形上的精确积分 $\iint_{[0,1]^2} \min(x_1, x_2)^2\, dx_1 dx_2 = 2 \int_0^1 \frac{x_1^3}{3}\, dx_1 = \frac{1}{6}$，得：
   $$\mathcal{L}_{\text{anti}} = (1 + I) \cdot \frac{(1 - S)^2}{6}$$
3. **精确一阶相变边界（$b = 0$ 闭式解）**：令 $\mathcal{L}_{\text{anti}} = \mathcal{L}_{\text{ded}}^*$，化简得
   $$S^*(I) = \frac{2 + I}{2 + 5I}, \qquad I^*(S) = \frac{2(1 - S)}{5S - 1} \quad (S > 0.2)$$
   等权重（$I = 1$）处临界稀疏度精确为 $S^*(1) = \frac{3}{7} \approx 0.4286$。若允许学习负偏置 $b_i < 0$，可额外裁剪部分重叠误差，使神经优化的实际相变线略向左移。
4. **ReLU 必要性定理（线性瓶颈 Break-It #1）**：去掉 ReLU 后，$\hat{x}_1 = x_1 - x_2,\; \hat{x}_2 = x_2 - x_1$ 无法消除单特征激活时的负向串扰，精确损失变为 $\mathcal{L}_{\text{anti}}^{\text{lin}} = (1 + I)\frac{1-S}{3} > \mathcal{L}_{\text{ded}}^*$ 对任意 $S \in [0, 1)$ 恒成立——**纯线性瓶颈永远退化为 Top-$m$ 正交 PCA，零叠加态**。

### 1.2 特征维度（Feature Dimensionality $D_i$）与紧框架守恒律

Elhage 等（2022）定义第 $i$ 个特征分摊到的有效隐空间维度为：
$$D_i = \frac{\|W_i\|_2^2}{\sum_{j=1}^{n} (W_i^\top W_j)^2}$$

- $D_i = 1$：独占单语义正交维度；$D_i = 1/2$：对跖配对或 2D 正方形/3D 正八面体；$D_i = 2/5$：2D 正五边形；$D_i = 3/4$：3D 正四面体。
- 对任意紧框架（Tight Frame / 正多面体），满足严格守恒律 $\sum_{i=1}^{n} D_i = m$。

---

## 2. 实验与复现结果（全量实测，零编造）

### 2.1 Tier 1 纯 Python 解析审计（`pure_python_labs.py`）

执行命令：`python3 -m principia.cli run T05/001 --tier 1`（输出固化于 [pure_python_summary.json](file:///home/zhanglin/SoloLab/principia/tracks/T05_mech_interp/001_toy_superposition_polytopes/artifacts/pure_python_summary.json)）：

| 审计项 | 核心实测结果 | 理论对照 |
| :--- | :--- | :--- |
| **Lab 1 — 2-in-1 相边界与 ReLU 必要性** | $S^*(I=1) = 0.4286$（$3/7$），相界最大残差 **`1.39e-17`**；线性瓶颈在全部 990 组 $(S, I)$ 上 `linear_ever_superposes = False` | 证明非线性截断是叠加态存在的数学充要条件 |
| **Lab 2 — 规范多面体维度守恒** | 全部 7 种 2D/3D 紧框架满足 $\sum D_i = m$（最大误差 **`4.44e-16`**）；3D 正四面体 $\cos = -0.3333$（$-1/3$），2D 正五边形 $D_i = 0.4000$（$2/5$） | 严格验证紧框架维度守恒 |
| **Lab 3 — 相关性干涉 Monte Carlo ($S=0.50$)** | 互斥特征对跖 MSE = **`0.0000`**（胜出）；独立特征 `0.0856`（胜出）；正相关特征 `0.3352`（败北） | 互斥零干涉，正相关产生最大抵消误差 |

### 2.2 Tier 2 批量 PyTorch 复现实验（`pytorch_replication.py`）

执行命令：`python3 -m principia.cli run T05/001 --tier 2`（结果固化于 [pytorch_summary.json](file:///home/zhanglin/SoloLab/principia/tracks/T05_mech_interp/001_toy_superposition_polytopes/artifacts/pytorch_summary.json)）。

#### Exp A：`15×15`（稀疏度 × 重要性）完整相图与线性瓶颈对照（Break-It #1）

![ReLU 2-in-1 完整相图 vs 线性瓶颈 Break-It #1](./artifacts/fig1_phase_diagram_2in1_and_linear_breakit.png)

并行训练 `15 × 15 × 8 = 1,800` 个模型实例（$S \in [0.05, 0.92],\; I_2/I_1 \in [0.10, 0.95]$）：
- **ReLU 自动编码器**：**`99 / 225`** 个相胞跃迁至对跖叠加态，相变边界紧密贴合解析曲线 $S^*(I) = (2+I)/(2+5I)$（边界上方召回率 **`98.7%`**、边界下方独占率 **`98.9%`**）；在 $I_2/I_1 = 0.95$ 切片处，实测跃迁点 $S = 0.361$ 略左偏于 $b=0$ 理论值 $0.437$（由学习到的负偏置 $b < 0$ 裁剪干涉引起）。
- **Break-It #1（线性瓶颈 `use_relu = False`）**：全相图 **`0 / 225`** 个相胞进入叠加态，100% 停留在正交 PCA 子空间。

#### Exp B：2D/3D 多面体自发结晶与特征维度阶梯（`n=20, m=5`）

![2D/3D 多面体自发结晶与特征维度阶梯](./artifacts/fig2_polytope_crystallization_2d_3d.png)

- **2D 自发结晶（$m = 2, S = 0.90$）**：
  - `n = 2`：正交对（$D_i = 1.000$）；
  - `n = 3`：自发形成 **T-Shape**（1 对对跖 + 1 条正交轴，$D_i = 0.663$），而非 120° 等边三角形——因 T-Shape 仅有 1 对干涉而非 3 对，严格为全局更低损失解（详见 [MISTAKES.md](./MISTAKES.md)）；
  - `n = 4`：**正四边形（Square）**，最大角度误差仅 **`0.33°`**（$D_i = 0.495$）；
  - `n = 5`：**正五边形（Pentagon）**，最大角度误差仅 **`0.47°`**。
- **3D 正八面体（$m = 3, n = 6, S = 0.90$）**：6 个特征自发组织为 3 组两两正交的对跖轴（`mean D_i = 0.494` vs 理论 `0.500`，`min cos = -1.000`，`max cos = +0.003`）。
- **高维维度阶梯（$n = 20, m = 5$）**：随稀疏度 $1/(1-S)$ 从 $1 \to 50$ 增大，活跃特征平均维度从 **`1.002`（独占相）** 依次跨越 **`0.50`（对跖/正方形平台）**，最终压缩至 **`0.203`**（20 特征全量装入 5 维隐空间）。

#### Exp C：特征相关性对几何组织的决定性影响（Break-It #2）

![互斥 vs 独立 vs 正相关特征组织几何](./artifacts/fig3_correlated_vs_anticorrelated_geometry.png)

在 $n = 6$（3 组特征对）、$m = 3$、$S = 0.50$ 下：

| 相关性体制 | 组内余弦 $\cos(W_{2k}, W_{2k+1})$ | 组间平均 $\|\cos\|$ | $m = 3$ 重构 MSE ↓ | 几何组织形态 |
| :--- | :---: | :---: | :---: | :--- |
| **Anti-Correlated（互斥对）** | **`-1.000`** | `0.000` | **`5.35e-16`**（近乎无损！） | 3 组正交对跖轴（$m = n/2$ 无损压缩） |
| **Independent（独立特征）** | `+0.000` | `0.253` | `0.03747` | 中度干涉平衡 |
| **Positively Correlated（Break-It #2）** | **`+1.000`** | `0.001` | `0.00033` | 拒绝反号叠加，共线对齐至共享 PCA 轴 |

---

## 3. 复现与验证命令

```bash
# 运行 Tier 1 纯 Python 审计与 Tier 2 PyTorch 论文复现
python3 -m principia.cli run T05/001 --tier all

# 运行本单元确定性回归测试
pytest tracks/T05_mech_interp/001_toy_superposition_polytopes/test_t05_001.py -v
```

复用核心库模块：[src/principia/interp.py](../../../src/principia/interp.py)（零依赖相边界与多面体规律度原语）与 [src/principia/superposition.py](../../../src/principia/superposition.py)（`BatchedToySuperposition` 批量 einsum 自动编码器与特征维度计算）。
