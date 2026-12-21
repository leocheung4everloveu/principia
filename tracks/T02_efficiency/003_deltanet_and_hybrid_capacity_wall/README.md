# `T02/003` — Gated DeltaNet、分块并行 WY 表达、固定状态容量墙与 3:1 混合注意力

> **单元定位**：`T02_efficiency` 终章。面对线性注意力（Linear Attention）无法擦除旧记忆的缺陷与 $O(1)$ 固定状态矩阵不可逾越的**联想记忆容量墙（Fixed-State Capacity Wall）**，从零推导并实现 **DeltaNet / Gated DeltaNet** 的 Householder 误差修正递推与**精确分块并行 WY 算法（Chunkwise WY）**，在严格受控实验中完整验证：L2 键归一化的谱稳定性必然性、Delta Rule 相对加性线性注意力的动态覆写碾压、以及 **3:1 混合注意力（3 层 Gated DeltaNet + 1 层全注意力）** 如何在节省 75% KV Cache 的同时同时击穿容量墙并超越纯 Transformer 的样本效率。

---

## 1. 一手文献锚点（Primary Sources）

1. **Katharopoulos et al. (ICML 2020)**, *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, arXiv:2006.16236（加性外积状态 $S_t = S_{t-1} + v_t k_t^\top$ 与 $O(1)$ 推理状态）。
2. **Schlag et al. (ICML 2021)**, *Linear Transformers Are Secretly Fast Weight Programmers*, arXiv:2102.11174（Delta Rule 秩-1 擦除-写入快权重记忆）。
3. **Yang et al. (NeurIPS 2024)**, *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*, arXiv:2406.06484（Sec. 3.1：DeltaNet 分块并行 UT/WY 表达与 `ShortConv1d` 局部绑定）。
4. **Yang et al. (ICLR 2025)**, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, arXiv:2412.06464（Eq. 10 & Sec. 3.2：引入数据依赖遗忘门 $\alpha_t$ 的 Gated DeltaNet 与 3:1 混合架构优势）。
5. **Jelassi et al. (ICML 2024)**, *Repeat After Me: Transformers are Better than State Space Models at Copying*, arXiv:2402.01032（固定大小循环状态在精确复制与联想召回上的信息论容量壁垒）。

---

## 2. 零跳步数学推导

### 2.1 从加性线性注意力到 Gated DeltaNet（误差修正擦除-写入）

在 $d_k \times d_v$ 固定大小循环状态矩阵 $S_t \in \mathbb{R}^{d_v \times d_k}$ 上：
1. **加性线性注意力（Additive Linear Attention）**：
   $$S_t = S_{t-1} + v_t k_t^\top, \qquad o_t = S_t q_t$$
   若对同一单位键 $k_0$ 先写入 $v_{\text{old}}$ 再覆写 $v_{\text{new}}$，检索结果为 $S k_0 = v_{\text{old}} + v_{\text{new}}$——**旧值永远无法擦除**。
2. **Gated DeltaNet（数据依赖衰减 $\alpha_t \in (0,1]$ + Delta Rule 步长 $\beta_t \in (0, 2)$）**：
   $$S_t = \alpha_t S_{t-1}\big(I - \beta_t \hat{k}_t \hat{k}_t^\top\big) + \beta_t v_t \hat{k}_t^\top = \alpha_t S_{t-1} + \beta_t \big(v_t - \alpha_t S_{t-1}\hat{k}_t\big)\hat{k}_t^\top$$
   当 $\alpha_t = 1, \beta_t = 1$ 且 $\|\hat{k}_t\|_2 = 1$ 时，对 $k_0$ 覆写 $v_{\text{new}}$ 会先计算旧预测 $S_{t-1} k_0 = v_{\text{old}}$，将其精准减去后再写入 $v_{\text{new}}$，检索误差严格为 **`0.00e+00`**。

### 2.2 L2 键归一化的谱收缩必然性（Break-It #1）

算子 $H_t = I - \beta_t k_t k_t^\top$ 沿 $k_t$ 方向的特征值为：
$$\lambda = 1 - \beta_t \|k_t\|_2^2$$
其余正交子空间特征值为 $1$。保持循环递推不发散的充要条件为 $|\lambda| \le 1 \iff 0 \le \beta_t \|k_t\|_2^2 \le 2$。若省略 $L_2$ 归一化令 $\|k_t\|_2 = 1.8$（$\beta_t = 1.0$），则 $\lambda = 1 - 3.24 = -2.24$，仅经 $T = 25$ 步状态范数即按 $|\lambda|^{25} \approx 5.6 \times 10^8$ 指数爆炸。因此，**$\hat{k}_t = k_t / \|k_t\|_2$ 是 DeltaNet 数值稳定的数学底线**。

### 2.3 精确分块并行 WY 表达（Chunkwise WY）

将序列划分为长度为 $C$ 的块，记块内累积对数衰减 $g_i = \sum_{j=0}^{i} \ln \alpha_j$ 及严格下三角耦合矩阵 $A_{ij} = \beta_i e^{g_i - g_j} \langle \hat{k}_i, \hat{k}_j \rangle \; (i > j)$。求解单位下三角线性系统 $(I + A) U = \text{diag}(\beta) V$ 与 $(I + A) W = \text{diag}(\beta e^{g}) K$ 后，在块入口状态 $S_0$ 下定义修正伪值 $\tilde{U} = U - W S_0^\top$，即可用纯并行矩阵乘法一次性完成块内输出与块末状态更新：
$$O_{\text{chunk}} = (Q \odot e^{g}) S_0^\top + \Big(\text{lower}(Q K^\top) \odot D\Big)\tilde{U}, \qquad S_{\text{next}} = e^{g_{\text{last}}} S_0 + \big(\tilde{U} \odot e^{g_{\text{last}} - g}\big)^\top K$$
该公式与逐步串行扫描**数学上逐位等价**（FP32 误差 $< 10^{-6}$），将训练期串行依赖深度缩短 $C$ 倍。

### 2.4 固定状态秩容量墙与 3:1 混合注意力

线性映射 $S \in \mathbb{R}^{d \times d}$ 最多拥有 $d$ 个线性无关的键方向。当上下文中独立键值偶数量 $M > d$ 时，第 $d+1$ 个键必落于前 $d$ 个键的张成空间内，写入新值必然破坏已有映射（容量墙）。将 **3 层 $O(1)$ Gated DeltaNet** 与 **1 层 $O(L)$ 全注意力** 交替堆叠（3:1 Hybrid），即可保留约 **75% KV Cache 压缩**，同时借助那 1 层全注意力的无界查找彻底击穿容量墙。

---

## 3. 代码复现与验证入口

- **核心库模块**：[`src/principia/linear_attn.py`](../../../src/principia/linear_attn.py)（`LinearAttnConfig`、`deltanet_recurrent_scan`、`deltanet_chunkwise_wy`、支持 `linear` / `deltanet` / `gated_deltanet` 与官方因果 `ShortConv1d` 的 `DeltaNetAttention`）。
- **Tier 1 纯 Python 验算**：[`pure_python_labs.py`](./pure_python_labs.py)（Lab 1 覆写对比与 $d=16$ 秩容量墙；Lab 2 未归一化谱爆炸与 64 层 128K 3:1 混合显存审计）。
- **Tier 2 PyTorch 复现**：[`pytorch_replication.py`](./pytorch_replication.py)（Exp A 分块 WY 等价性与未归一化爆炸；Exp B 单层动态覆写与 4 层容量墙 vs 3:1 混合；Exp C `L=128 -> 8192` 真实内存与单步解码延迟）。
- **自动化回归测试**：[`test_t02_003.py`](./test_t02_003.py)（`pytest` 4/4 通过）。

```bash
# 运行 T02/003 两层实验并生成 artifacts/
principia run T02/003 --tier all

# 运行本单元回归测试
pytest tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/test_t02_003.py -v
```

---

## 4. 实测数据与可视化结果（严格对应 [`unit_003_metrics.json`](./artifacts/unit_003_metrics.json)）

### 4.1 Tier 1 代数证明与 128K 显存审计

- **Lab 1（覆写与秩-16 容量墙）**：键覆写 $L_2$ 误差——加性线性注意力为 **`1.0000`**，DeltaNet 为 **`2.45e-16`**；向 $16 \times 16$ 状态写入 $M$ 对键时，$M \le 16$ 检索误差严格为 **`0.0000e+00`**（余弦 `1.0000`），而超过 $d=16$ 后余弦相似度急剧塌陷：`M=20 -> 0.8105`、`M=28 -> 0.5837`、`M=40 -> 0.4109`、`M=48 -> 0.2956`。
- **Lab 2（谱爆炸与 64 层 BF16 @ 128K 审计）**：未归一化 $\|k\|=1.8$（特征值 `-2.24`）25 步后 $\|S_{25}\|_F$ 爆炸至 **`3.169e+07`**（归一化态保持 `1.0000`）；64 层 128K 上下文下，`MHA = 128.00 GB`、`GQA-8 = 32.00 GB`、**`3:1 Hybrid = 8.05 GB`（较 GQA-8 再省 `74.9%`）**、**`Pure DeltaNet = 0.062 GB`（较 GQA-8 省 `512×`）**。

### 4.2 Exp A：分块并行 WY 精确等价性 & 未归一化键爆炸

- **WY vs 逐步扫描最大绝对误差（`L=64, C=16`）**：`DeltaNet = 7.15e-07`，`Gated DeltaNet = 2.98e-07`（FP32 机器精度内完全等价）。
- **Break-It #2（相关键未归一化 `||k||=1.80`）**：32 步后状态范数从归一化稳态 **`5.908`** 指数爆炸至 **`5.638e+09`**（放大近 10 亿倍）。

![Exp A: DeltaNet Chunkwise WY Equivalence and Unnormalized Explosion](./artifacts/fig1_deltanet_wy_equivalence.png)

### 4.3 Exp B：动态键覆写与固定状态容量墙（3:1 混合突破）

- **Sub-Exp B1（1 层动态键覆写：6 键各覆写 3 次共 18 次写入）**：
  - `Additive Linear`：**`41.21%`**（无法擦除旧值）
  - **`DeltaNet`**：**`100.00%`**（`+58.8 pp`）
  - **`Gated DeltaNet`**：**`99.87%`**（`+58.7 pp`）
- **Sub-Exp B2（4 层固定状态容量墙：`d_head_linear=4`，单层总状态秩 `2 × 4 = 8`，固定 320 步训练预算）**：

| 上下文键值偶数 $M$ | `Pure Gated DeltaNet (4:0)` | **`3:1 Hybrid (25% KV)`** | `Full Softmax Attn (0:4, 100% KV)` |
| :---: | :---: | :---: | :---: |
| `M = 4`（低于秩墙） | `69.14%` | **`99.80%`** | `100.00%` |
| `M = 8`（触及秩墙） | **`30.96%`**（崩塌） | **`99.90%`** | `23.73%`（320 步内未过归纳相变） |
| `M = 12`（突破秩墙） | **`18.07%`**（彻底饱和） | **`99.71%`**（领先 Pure DN **`+81.6 pp`**） | `21.48%` |

除击穿纯 DeltaNet 的固定状态容量墙外，在同等 320 步预算下 **`3:1 Hybrid` 甚至显著领先 4 层纯 Full Attention**——这正印证了前沿 3:1 混合模型（Gated DeltaNet-H2 / Qwen3-Next / Kimi-Linear）的核心协同机理：DeltaNet 层内置的因果 `ShortConv1d` 瞬间完成局部 `(key, val)` 绑定，而仅占 1/4 的全注意力层提供无界精确全局检索。

![Exp B: Dynamic Key Overwrite and Fixed-State Capacity Wall vs 3:1 Hybrid](./artifacts/fig2_deltanet_capacity_wall_and_hybrid.png)

### 4.4 Exp C：长上下文内存与单步解码延迟实测（`L = 128 -> 8192`, 4 层, `B=8`）

| 序列长度 $L$ | `Full Attn (0:4)` 内存 / 延迟 | **`3:1 Hybrid (3:1)`** 内存 / 延迟 | `Pure DeltaNet (4:0)` 内存 / 延迟 |
| :---: | :---: | :---: | :---: |
| `128` | `4.00 MB` / `5.55 ms` | `1.19 MB` / `2.97 ms` | `0.250 MB` / `2.11 ms` |
| `1024` | `32.00 MB` / `16.74 ms` | `8.19 MB` / `5.77 ms` | `0.250 MB` / `2.11 ms` |
| `2048` | `64.00 MB` / `51.81 ms` | `16.19 MB` / `14.54 ms` | `0.250 MB` / `2.11 ms` |
| `4096` | `128.00 MB` / `111.94 ms` | `32.19 MB` / `29.57 ms` | `0.250 MB` / `2.11 ms` |
| **`8192`** | `256.00 MB` / `180.39 ms` | **`64.19 MB` (`-74.93%`) / `46.68 ms` (`3.86×` 加速)** | **`0.250 MB` (`1024×` 压缩) / `2.11 ms` (`85.5×` 加速)** |

![Exp C: Long-Context Memory and Decode Latency Scaling](./artifacts/fig3_hybrid_memory_and_latency.png)

---

## 5. 偏差记录与 Track `T02` 总结

- 本单元复现中遇到的三项重要细节（缺少官方因果 `ShortConv1d` 时无 RoPE 线性层的局部绑定困境、2 层加性线性注意力利用范数单调递增规避覆写惩罚、以及固定训练预算下 3:1 混合反超纯 Full Attention 的机理）均已详录于 [`MISTAKES.md`](./MISTAKES.md)。
- 至此，**`T02_efficiency`（高效架构：KV 压缩、稀疏 MoE 与线性/混合注意力）三单元全部闭环**（`T02/001` MHA/GQA/MLA 矩阵吸收 → `T02/002` Sparse MoE Aux-Free 动态偏置与 Z-Loss → `T02/003` Gated DeltaNet WY 并行与 3:1 混合突破容量墙）。下一主线将进入 **`T03_optimization/001`**（Chinchilla IsoFLOP 缩放定律与 $\mu$P 跨宽度超参迁移）。
