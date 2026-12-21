# `T01/002`：归纳头相变（Induction Heads）、两层 K-Composition 因果链与绝对位置外推边界

> 导航：[仓库总纲](../../../README.md) · [路线图](../../../ROADMAP.md) · [上一单元 `T01/001`](../001_attention_scaling_and_qk_ov/README.md) · [偏差与局限日志](./MISTAKES.md)

---

## 一、一手论文白盒锚点

1. **Catherine Olsson, Nelson Elhage, Neel Nanda et al. (2022, Anthropic)**, *In-context Learning and Induction Heads*, `arXiv:2209.11895`, Sections 2–4（2-Layer 模型训练中期相变突跃、1-Layer 架构无法涌现动态归纳头的深度下界、Repeated Random Tokens 探针与归纳头归因消融）。
2. **Nelson Elhage et al. (2021, Anthropic)**, *A Mathematical Framework for Transformer Circuits*, Transformer Circuits Thread（Previous Token Head 与 Induction Head 的两层 K-Composition 代数结构及 Q/K/V 组合得分定义）。

---

## 二、数学推导

### 2.1 为什么动态 `[A][B] ... [A] -> [B]` 归纳需要至少 2 层注意力？

在 1-Layer 模型中，注意力打分仅由单步嵌入 $x_i^{(0)} W_{QK}^{(0)} (x_j^{(0)})^\top$ 决定：当序列后文再次出现 `[A]` 时，单层注意力可以匹配历史上出现 `[A]` 的位置 $t$，但无法根据动态未知的重复偏移 $\Delta$ 去把注意力精确落到 `[A]` 的后继位置 $t + 1$（即 `[B]`）。

在 2-Layer 模型中，残差流充当跨层通信总线，允许两层注意力串行执行 **K-Composition**：
1. **Layer 0（Previous Token Head, $h_0$）**：QK 电路按位置关系关注前驱位置 $j = i - 1$；OV 电路将前驱词元 `[A]` 的标识写入位置 `[B]` 的残差子空间：
   $$x_j^{(1)} = x_j^{(0)} + x_{j-1}^{(0)} W_{OV}^{(0, h_0)} + \dots$$
2. **Layer 1（Induction Head, $h_1$）**：当后文位置 $i$ 再次出现 `[A]` 时，L1 的 QK 寻址项展开包含 K-Composition 交叉项：
   $$s_{ij}^{(1)} \supset x_i^{(0)} \Bigl( W_{QK}^{(1, h_1)} \bigl(W_{OV}^{(0, h_0)}\bigr)^\top \Bigr) \bigl(x_{j-1}^{(0)}\bigr)^\top$$
   该项直接比较当前词 $x_i^{(0)}$（`[A]`）与历史位置 $j$ 的前驱词 $x_{j-1}^{(0)}$（也是 `[A]`），从而将注意力精准锁定到位置 $j$（`[B]`）；随后 L1 的 OV 复制电路 $W_E W_{OV}^{(1, h_1)} W_U$ 将 `[B]` 搬运至输出 Logit。

### 2.2 Q / K / V 组合得分与 Frobenius 归一化上界

在行向量约定下，定义上游头 $(0, h_0)$ 与下游头 $(1, h_1)$ 的三类组合得分（Elhage et al., 2021）：
$$\operatorname{Score}_Q = \frac{\|W_{OV}^{(0)} W_{QK}^{(1)}\|_F}{\|W_{OV}^{(0)}\|_F \|W_{QK}^{(1)}\|_F}, \qquad \operatorname{Score}_K = \frac{\|W_{QK}^{(1)} (W_{OV}^{(0)})^\top\|_F}{\|W_{QK}^{(1)}\|_F \|W_{OV}^{(0)}\|_F}, \qquad \operatorname{Score}_V = \frac{\|W_{OV}^{(0)} W_{OV}^{(1)}\|_F}{\|W_{OV}^{(0)}\|_F \|W_{OV}^{(1)}\|_F}$$
当两矩阵在 $r$ 维子空间完全对齐（均为秩-$r$ 等距投影）时，分子为 $\sqrt{r}$、分母为 $\sqrt{r}\cdot\sqrt{r} = r$，故 Frobenius 归一化组合得分的精确上界为 $1/\sqrt{r}$；两独立随机矩阵的基线期望为 $1/\sqrt{d_{\text{model}}}$。

---

## 三、双层实现与实测结果

可复用诊断原语已集成至 [`src/principia/circuits.py`](../../../src/principia/circuits.py)（`composition_scores`, `previous_token_attention_score`, `induction_attention_score`）。运行命令（Python 3.8.10, PyTorch 2.4.1, `seed=42`）：

```bash
principia run T01/002 --tier all
principia verify T01/002
```

### 3.1 Tier 1 纯 Python 零依赖构造验证
- **Lab 1（零训练手工 2-Layer 归纳机，$V = 8, S = 12$）**：在 $\mathbb{R}^{2V + S}$ 空间显式构造 L0 Previous Token Head 与 L1 Induction Head，保留位置 `0` 作为 `<BOS>` 哨兵避免位置 `0` 自注意污染后：
  - 组合得分精确满足 **`Q = 0.000`, `K = 0.354` ($= 1/\sqrt{8}$), `V = 0.000`**；
  - 动态随机插入偏移下 40 次评估达成 **`100.00%`** 准确率，L1 对目标词 `[B]` 平均注意力权重 **`1.0000`**。
- **Lab 2（1-Layer 固定偏移上界负对照）**：当重复偏移在 5 个离散值间均匀变化时，单层静态位置偏移实测上限仅 **`24.40%`**（理论 `23.33%`）。

---

### 3.2 Tier 2 · Exp A/B/C：2-Layer 相变突跃、K-Composition、因果消融与 OOD 偏移泛化

语料配置：$V = 24, S = 28$，重复子串长 `7`，训练偏移 `train_offsets = (7, 8, 9, 13, 14, 15)`（挖空内插偏移 `10, 11, 12` 与外推偏移 `16, 17, 18` 用于零样本 OOD 检验），比较 **2-Layer (2 heads/layer)** 与 **1-Layer (4 heads)**（$d_{\text{model}} = 48$，750 步）：

1. **相变突跃对比**：
   - 前 250 步 2-Layer 与 1-Layer 紧贴在 `~35%` 高原；第 `270–420` 步 2-Layer 爆发剧烈相变，终局重复段准确率达 **`91.54%`**（ICL Loss Drop **`2.497 nats`**），而 1-Layer 永久锁定在 **`34.83%`**（`0.856 nats`）。
   - 相变窗口内三项机制指标同步抬升：`L0H0` Previous Token Score 升至 **`0.660`**，`L1H1` Induction Score 升至 **`0.761`**，`(L0H0 -> L1H1)` 的 **K-Composition 升至 `0.226`**（随机基线 `0.144`，Q-Comp `0.073`，V-Comp `0.047`）。
2. **权重空间纯 OV 复制验证**：识别出的 `L1H1` 完整权重矩阵 $W_E W_{OV}^{(1,1)} W_U$ 在零测试输入下即给出 **`diag_top1 = 100.00%`**、特征值 Copying Score **`+0.999`**。
3. **双层因果消融与 L1 备份冗余**：

| 消融干预 | 重复段准确率 | 相对完整模型下降 | 因果解读 |
| :--- | :---: | :---: | :--- |
| **Full 2-Layer** | `91.54%` | `0.00 pp` | 基线 |
| **Ablate `L0H0` (Prev-Token Head)** | **`22.20%`** | **`-69.34 pp`** | 切断 L0 唯一主干前驱写入，L1 归纳链崩溃 |
| **Ablate `L0H1`** | `90.62%` | `-0.91 pp` | 非核心辅助头 |
| **Ablate `L1H0` / `L1H1`（单头）** | `89.84%` / `89.65%` | `-1.69 / -1.89 pp` | L1 两个头形成冗余备份归纳头（Backup Heads） |
| **Ablate `L1 (All)`** | **`4.56%`** | **`-86.98 pp`** | 联删 L1 后直接跌回随机水平（`1/24 = 4.17%`） |

4. **未见偏移 OOD 泛化（内插 vs 绝对位置外推）**：
   - 未见内插偏移 `10, 11, 12`：2-Layer 零样本准确率 **`39.06% / 37.76% / 36.59%`**（为 1-Layer `3.3%–5.9%` 的 **`7×–12×`**）；
   - 超长外推偏移 `16, 17, 18`：2-Layer 随距离平滑衰减（`20.70% -> 6.77% -> 3.65%`），直接暴露了可学习绝对位置编码 `W_pos` 的窗口外推局限（引出下一单元 `T01/003` RoPE 相对旋转编码）。

![Induction Head Phase Transition](./artifacts/fig1_induction_phase_transition.png)

![Attention Patterns and QKV Composition](./artifacts/fig2_attention_patterns_and_kcomp.png)

![Causal Zero-Ablation and OOD Generalization](./artifacts/fig3_causal_ablation_and_ood_gen.png)

---

## 四、实证偏差与局限记录

本单元复现过程中定位到的 4 项关键现象（缺少 `<BOS>` 导致的 `pos 0` 自注意污染、Frobenius 组合得分的 $1/\sqrt{r}$ 上界、仅奇偏移训练诱发的 `W_pos` 奇偶棋盘格捷径、以及绝对位置编码下内插 vs 外推的混合内容-位置归纳行为），全部详录于 [**MISTAKES.md**](./MISTAKES.md)。
