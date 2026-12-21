# `T01/001`：注意力 $1/\sqrt{d_k}$ 缩放稳恒、残差流路径展开与 QK/OV 复制电路解剖

> 导航：[仓库总纲](../../../README.md) · [路线图](../../../ROADMAP.md) · [复现协议](../../../CONTRIBUTING.md) · [偏差与局限日志](./MISTAKES.md)

---

## 一、一手论文白盒锚点

1. **Ashish Vaswani et al. (2017, NeurIPS)**, *Attention Is All You Need*, `arXiv:1706.03762`, Section 3.2.1（缩放点积注意力 $1/\sqrt{d_k}$ 的方差稳恒推导与 Softmax 梯度饱和分析）。
2. **Nelson Elhage et al. (2021, Anthropic)**, *A Mathematical Framework for Transformer Circuits*, Transformer Circuits Thread（残差流线性总线视角、逐头 QK/OV 双线性分解、1-Layer Attention-Only Transformer 精确路径展开与 Token-to-Logit OV 复制矩阵 $W_E W_{OV}^h W_U$ 的特征值诊断）。

---

## 二、数学推导

### 2.1 $1/\sqrt{d_k}$ 缩放与 Softmax 雅可比梯度饱和

设 $q, k \in \mathbb{R}^{d_k}$ 各分量独立同分布，满足零均值、单位方差（$\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0,\; \operatorname{Var}(q_r) = \operatorname{Var}(k_r) = 1$）。未缩放内积 $z = q^\top k = \sum_{r=1}^{d_k} q_r k_r$ 的方差严格线性随维度增长：
$$\mathbb{E}[z] = 0, \qquad \operatorname{Var}(z) = \sum_{r=1}^{d_k} \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] = d_k$$
记 Softmax 输出概率向量 $a = \operatorname{Softmax}(z)$，其雅可比矩阵元素为：
$$J_{ij} = \frac{\partial a_i}{\partial z_j} = a_i(\delta_{ij} - a_j)$$
当 $d_k$ 增大且不除以 $\sqrt{d_k}$ 时，logit 标准差 $\sqrt{d_k}$ 将 Softmax 推向近似独热脉冲（$a_{i^*} \to 1,\; a_{j \neq i^*} \to 0$），导致雅可比 Frobenius 范数 $\|J\|_F \to 0$，反向传播梯度趋于饱和。引入缩放因子 $1/\sqrt{d_k}$ 将 $\operatorname{Var}(z/\sqrt{d_k})$ 锁定在 `1.0`，使初始化阶段的注意力熵与雅可比范数对 $d_k$ 保持稳恒。

### 2.2 多头因果自注意力的 QK/OV 解耦与 1-Layer 精确路径展开

在行向量约定（$X \in \mathbb{R}^{S \times d_{\text{model}}}$）下，第 $h$ 个注意力头由四个参数矩阵 $W_Q^h, W_K^h, W_V^h \in \mathbb{R}^{d_{\text{model}} \times d_{\text{head}}}$ 与 $W_O^h \in \mathbb{R}^{d_{\text{head}} \times d_{\text{model}}}$ 定义。标准拼接实现与逐头残差增量求和严格等价：
$$\operatorname{MHA}(X) = \sum_{h=1}^{H} \operatorname{Softmax}_{\text{causal}}\!\left(\frac{X W_{QK}^h X^\top}{\sqrt{d_{\text{head}}}}\right) \bigl(X W_{OV}^h\bigr)$$
其中：
- **QK 寻址电路**：$W_{QK}^h = W_Q^h (W_K^h)^\top \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$，满足 $\operatorname{rank}(W_{QK}^h) \le d_{\text{head}}$；
- **OV 搬运电路**：$W_{OV}^h = W_V^h W_O^h \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$，满足 $\operatorname{rank}(W_{OV}^h) \le d_{\text{head}}$。

对于无 MLP、无 LayerNorm 的 1-Layer Attention-Only Transformer（输入嵌入 $x_0 = t W_E + W_{\text{pos}}$，解嵌入矩阵 $W_U \in \mathbb{R}^{d_{\text{model}} \times V}$），输出 Logits 可无近似展开为直连路径与各头路径的线性叠加：
$$T(t) = \underbrace{t W_E W_U}_{\text{Direct Token Bigram}} + \underbrace{W_{\text{pos}} W_U}_{\text{Direct Pos}} + \sum_{h=1}^{H} \underbrace{A^h(x_0)\,\bigl(x_0 W_{OV}^h W_U\bigr)}_{\text{Head } h \text{ OV Path}}$$
不依赖任何输入样本，即可直接检验权重矩阵乘积：
1. **直连 Bigram 矩阵** $M_{\text{direct}} = W_E W_U \in \mathbb{R}^{V \times V}$；
2. **第 $h$ 头 OV 复制矩阵** $M_{\text{OV}}^h = W_E W_{OV}^h W_U \in \mathbb{R}^{V \times V}$，若其功能为将源 Token 原样提升为输出 Logit，则 $M_{\text{OV}}^h$ 呈现显著主对角线且特征值 Copying Score $\sum_i \operatorname{Re}(\lambda_i) / \sum_i |\lambda_i| \to +1$。

---

## 三、双层实现与实测结果

核心可复用模块已沉淀至 [`src/principia/circuits.py`](../../../src/principia/circuits.py)（`AttentionOnlyTransformer`, `MultiHeadCausalAttention`, `ov_copying_score`）。运行命令（Python 3.8.10, PyTorch 2.4.1, `seed=42`）：

```bash
principia run T01/001 --tier all
principia verify T01/001
```

### 3.1 Tier 1 纯 Python 零依赖验证
- **Lab 1（$1/\sqrt{d_k}$ 方差与 Softmax 雅可比范数）**：当 $d_k$ 从 `8` 升至 `512`（16 个随机 Key）：
  - 缩放后内积方差始终稳恒于 `1.01–1.03`，最大权重 `24.4%–25.5%`，Softmax 雅可比范数 $\|J\|_F$ 恒定在 **`0.299–0.307`**；
  - 去掉缩放后，内积方差升至 **`525.79`**，最大权重坍塌至 **`94.35%`**，雅可比范数跌至 **`0.0740`**（衰减 `4.1×`）。
- **Lab 2（QK/OV 残差流分解恒等式）**：标准拼接多头实现与逐头 $(W_{QK}^h, W_{OV}^h)$ 求和在 $S=6, d=8, H=2$ 上的最大绝对误差为 **`1.22e-15`**（相对误差 `9.36e-17`）。

---

### 3.2 Tier 2 · Exp A：Scaled vs Unscaled 训练动力学（$d_{\text{head}} = 128, S = 16$）

在单位方差初始化下比较 `use_scaling=True/False` 在 Adam 与 SGD 下的检索任务训练：

| 配置 | 初始注意力熵 $H(A_0)$ | 第 20 步准确率 | 达到 90% 准确率步数 | 终局准确率 |
| :--- | :---: | :---: | :---: | :---: |
| **Scaled + Adam** | `2.387` | **`100.0%`** | **`6`** | `100.0%` |
| **Unscaled + Adam** | **`0.285`**（初始饱和） | **`5.5%`**（停滞） | **`42`**（慢 `7.0×`） | `100.0%` |
| **Scaled + SGD** | `2.387` | `100.0%` | **`7`** | `100.0%` |
| **Unscaled + SGD** | `0.285` | `100.0%` | `16`（慢 `2.3×`） | `100.0%` |

![Attention Scaling Saturation](./artifacts/fig1_attention_scaling_saturation.png)

---

### 3.3 Tier 2 · Exp B & C：1-Layer 4-Head 路径展开、因果消融与纯权重 OV 复制电路

在 24 内容词表双机制语料（位置 3、5 服从 `+1 mod 24` Bigram，位置 7 服从从位置 0 检索的 In-Context Copy）上训练 1-Layer 4-Head `AttentionOnlyTransformer`（$d_{\text{model}} = 64,\; d_{\text{head}} = 16 < V = 24$）：

1. **精确路径展开验证**：完整前向 Logits 与显式 `Direct + sum_h Head_h` 路径重构的最大绝对误差为 **`1.53e-05`**（float32 机器精度）。
2. **机制解耦因果消融**：
   - 完整模型：Bigram **`100.00%`**，Copy **`100.00%`**；
   - 仅保留 Direct Path（全部 4 头置零）：Bigram 保持 **`95.41%`**，Copy 坍塌至随机水平 **`3.52%`**；
   - 单头 Zero-Ablation：`Head 0` 掉 Copy `40.04%`、`Head 2` 掉 `45.31%`、`Head 3` 掉 `11.33%`、`Head 1` 虽贡献 `+5.38` 目标 Logit 但单头消融掉 `0.00%`（多头冗余裕量效应）。
3. **零测试输入纯权重读出（Weight-Only Readout）**：
   - 直连矩阵 $W_E W_U$ 在 `+1 mod 24` 偏移上的 Top-1 命中率达 **`100.00%`**；
   - 4 个头的低秩 OV 矩阵之和 $\sum_{h=0}^3 W_E W_{OV}^h W_U$ 在主对角线上的 Top-1 命中率达 **`100.00%`**，特征值 Copying Score 达 **`+0.997`**。由于单头秩受限于 $d_{\text{head}} = 16 < 24$，单头 Top-1 分别在 `54.2%–75.0%`，4 个头在残差流中自发拼出满秩 24 维单位复制算子。

![Path Expansion and Ablation](./artifacts/fig2_path_expansion_and_ablation.png)

![Weight-Only QK/OV Copying Circuits](./artifacts/fig3_qk_ov_copying_circuits.png)

---

## 四、实证偏差与局限记录

本单元复现过程中观察到的 1-Layer 多义 OV 双斜线叠加（Bigram 与 Copy 混叠）、低秩单头协作拼装满秩复制阵、以及 Adam/SGD 下未缩放注意力的实际收敛差异，均详录于 [**MISTAKES.md**](./MISTAKES.md)。
