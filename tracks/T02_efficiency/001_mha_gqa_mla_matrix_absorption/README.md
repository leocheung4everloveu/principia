# `T02/001` — MHA / GQA / MQA / MLA 与推理期矩阵吸收（Matrix Absorption）

> **单元定位**：`T02_efficiency` 开篇。直面自回归解码阶段的 **KV Cache 显存带宽墙**（衔接 [`T00/003`](../../T00_primitives/003_optimization_bf16_and_roofline/README.md) 的 Roofline 结论），从零实现标准多头注意力（MHA）、分组/多查询注意力（GQA/MQA）以及 DeepSeek-V2 风格的多头潜在注意力（MLA），从代数上严格证明 **Decoupled RoPE** 与 **推理期矩阵吸收（$W^{UK}$ 融入 $W^{UQ}$、$W^{UV}$ 融入 $W^O$）** 的必然性与逐位等价性，并在 8-Pair 多键联想召回（MQAR）与长上下文解码压测中验证质量–显存帕累托前沿及真实硬件 L3 缓存效应。

---

## 1. 一手文献锚点（Primary Sources）

1. **Vaswani et al. (2017)**, *Attention Is All You Need*, NeurIPS 2017（标准 Multi-Head Attention，MHA）。
2. **Shazeer (2019)**, *Fast Transformer Decoding: One Write-Head is All You Need*, arXiv:1911.02150（Multi-Query Attention，MQA）。
3. **Ainslie et al. (EMNLP 2023)**, *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, arXiv:2305.13245（Sec. 2.2：Grouped-Query Attention 与 KV 头均值池化 Uptraining 协议）。
4. **DeepSeek-AI (2024)**, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*, arXiv:2405.04434（Sec. 2.1.2，Eqs. 9–19：Multi-Head Latent Attention 低秩联合压缩、Decoupled RoPE 与推理期矩阵吸收）。

---

## 2. 零跳步数学推导

### 2.1 KV Cache 显存墙：MHA vs GQA vs MQA vs MLA

设层数为 $L$、查询头数为 $n_h$、每头维度为 $d_h$、单元素字节数为 $b$（BF16 为 $2\text{ B}$），每生成 1 个 Token 的 KV Cache 占用为：
- **MHA**：$2 L n_h d_h b$
- **GQA（$n_{kv}$ 个 KV 组）**：$2 L n_{kv} d_h b$（$n_{kv} = 1$ 退化为 MQA）
- **MLA（联合潜在维 $d_c$ + 共享解耦位置维 $d_R$）**：$L (d_c + d_R) b$

以 DeepSeek-V2 量级（$L = 60, n_h = 128, d_h = 128$，BF16）为例，标准 MHA 需 **`3,840 KB/tok`**（单条 32K 序列占 `120.0 GB`，40 GB KV 预算连 `batch=1` 都装不下）；GQA-8 需 `240 KB/tok`（可并发 `5` 条 32K 序列）；而 MLA（$d_c = 512, d_R = 64$）仅需 **`67.50 KB/tok`**（较 MHA 压缩 **`56.89×`** / 减少 **`98.24%`**，较 GQA-8 仍再省 `3.56×`），40 GB KV 预算可并发 **`18`** 条 32K 序列。

### 2.2 MLA 前向定义与推理期精确矩阵吸收（DeepSeek-V2 Eqs. 9–19）

给定隐藏状态 $x_t \in \mathbb{R}^{d_{\text{model}}}$，MLA 将键值联合压缩进低秩潜在空间 $c_t^{KV} \in \mathbb{R}^{d_c}$，同时额外分出一条**全头共享的解耦 RoPE 键** $k_t^R \in \mathbb{R}^{d_R}$：
$$c_t^{KV} = \text{RMSNorm}(x_t W^{DKV}), \qquad k_t^R = \text{RoPE}_t(x_t W^{KR})$$
查询侧（含可选低秩压缩 $c_t^Q = \text{RMSNorm}(x_t W^{DQ})$）对每个头 $h \in \{1,\dots,n_h\}$ 分别产生无位置旋转的内容查询 $q_{t,h}^C = c_t^Q W_h^{UQ} \in \mathbb{R}^{d_{\text{nope}}}$ 与旋转位置查询 $q_{t,h}^R = \text{RoPE}_t(c_t^Q W_h^{QR}) \in \mathbb{R}^{d_R}$。

1. **训练 / 预填充路径（显式解压，高算术强度）**：
   $$k_{j,h}^C = c_j^{KV} W_h^{UK}, \qquad v_{j,h}^C = c_j^{KV} W_h^{UV}$$
   $$S_{t,j,h} = \frac{\langle q_{t,h}^C, k_{j,h}^C \rangle + \langle q_{t,h}^R, k_j^R \rangle}{\sqrt{d_{\text{nope}} + d_R}}, \qquad o_t = \sum_{h=1}^{n_h} \left( \sum_{j \le t} \alpha_{t,j,h} v_{j,h}^C \right) W_h^O$$
2. **解码期矩阵吸收路径（零解压、仅缓存 $[c_j^{KV}, k_j^R]$）**：
   利用内积与矩阵乘法的结合律，将 $W_h^{UK}$ 离线吸收至 $W_h^{UQ}$，将 $W_h^{UV}$ 离线吸收至 $W_h^O$：
   $$W_{h}^{Q\text{-abs}} = W_h^{UQ} (W_h^{UK})^\top \in \mathbb{R}^{d_c' \times d_c}, \qquad W_{h}^{UVO} = W_h^{UV} W_h^O \in \mathbb{R}^{d_c \times d_{\text{model}}}$$
   于是每步解码直接对潜在缓存 $c_{1..t}^{KV}$ 做注意力：
   $$\langle q_{t,h}^C, \; c_j^{KV} W_h^{UK} \rangle = \langle c_t^Q W_h^{Q\text{-abs}}, \; c_j^{KV} \rangle, \qquad o_t = \sum_{h=1}^{n_h} \left( \sum_{j \le t} \alpha_{t,j,h} c_j^{KV} \right) W_h^{UVO}$$
   **数学上严格逐位等价**，且解码全程无需物化任何 $k_j^C$ 或 $v_j^C$ 张量。

### 2.3 为什么必须引入 Decoupled RoPE？非对易性定理（Break-It #1）

若取消 Decoupled RoPE、直接对解压后的键 $k_j = c_j^{KV} W_h^{UK}$ 施加旋转矩阵 $R_j$，则注意力打分变为：
$$(q_t R_t) (c_j^{KV} W_h^{UK} R_j)^\top = q_t R_t R_j^\top (W_h^{UK})^\top (c_j^{KV})^\top = q_t R_{t-j} (W_h^{UK})^\top (c_j^{KV})^\top$$
由于一般线性投影 $W_h^{UK}$ 与二维块旋转群 $SO(2)$ **不可交换**（$R_j (c_j^{KV} W_h^{UK}) \neq (R_j c_j^{KV}) W_h^{UK}$，对易子 $[R_j, W_h^{UK}] \neq 0$），相对位置旋转 $R_{t-j}$ 被永久夹在 $W_h^{UQ}$ 与 $(W_h^{UK})^\top$ 之间，无法离线合并。强行跨过 RoPE 做朴素吸收将引发灾难性数值发散。

---

## 3. 代码复现与验证入口

- **核心库原语**：
  - [`src/principia/numerics.py`](../../../src/principia/numerics.py)：`kv_cache_bytes_per_token`。
  - [`src/principia/attention.py`](../../../src/principia/attention.py)：从零实现 `RMSNorm`、`GroupedQueryAttention`（统一 MHA/GQA/MQA、支持增量 KV Cache 与 `from_mha_mean_pool` 转换）和 `MultiHeadLatentAttention`（预填充、解压解码、矩阵吸收解码三条严格等价路径）。
- **Tier 1 纯 Python 验算**：[`pure_python_labs.py`](./pure_python_labs.py)（Lab 1 前沿模型 KV 预算审计；Lab 2 RoPE × $W^{UK}$ 非对易性证明）。
- **Tier 2 PyTorch 复现**：[`pytorch_replication.py`](./pytorch_replication.py)（Exp A 三路径等价性与耦合 RoPE 崩塌对照；Exp B 8-Pair MQAR 帕累托前沿与 MHA→GQA-2 Uptraining；Exp C 长上下文实测 KV 张量内存与 CPU 解码延迟曲线）。
- **自动化回归测试**：[`test_t02_001.py`](./test_t02_001.py)（`pytest` 4/4 通过）。

```bash
# 运行 T02/001 两层实验并生成 artifacts/
principia run T02/001 --tier all

# 运行本单元回归测试
pytest tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/test_t02_001.py -v
```

---

## 4. 实测数据与可视化结果（严格对应 [`unit_001_metrics.json`](./artifacts/unit_001_metrics.json)）

### 4.1 Tier 1 审计与非对易性代数证明

- **Lab 1（60 层、128 头、$d_h=128$、BF16、40 GB KV 预算 @ 32K 上下文）**：

| 机制 | 单 Token KV (`KB/tok`) | 相对 MHA 压缩比 | 节省比例 | 单条 32K 序列占用 (`GB`) | 40 GB 预算最大并发 Batch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mha_128kv` | `3,840.00` | `1.00×` | `0.00%` | `120.000` | `0` |
| `gqa_8kv` | `240.00` | `16.00×` | `93.75%` | `7.500` | `5` |
| `mqa_1kv` | `30.00` | `128.00×` | `99.22%` | `0.938` | `42` |
| `mla_512_64` | **`67.50`** | **`56.89×`** | **`98.24%`** | **`2.109`** | **`18`** |

- **Lab 2（RoPE × $W^{UK}$ 非对易性）**：Decoupled RoPE 矩阵吸收与显式解压的绝对误差为 **`0.00e+00`**（双精度逐位一致）；Coupled RoPE 强行朴素吸收的绝对误差高达 **`1.2486`**（相对误差 **`90.4%`**，对易子范数 `||[R_n, W_UK]|| = 2.1270`）。

### 4.2 Exp A：64 步自回归三路径等价性 & Coupled-RoPE 崩塌对照

在 `d_model=64, n_heads=8, d_nope=12, d_rope=4, d_v=12, d_kv_lora=16, d_q_lora=32` 配置下执行 16 步预填充 + 48 步增量解码：
- `MLA Decompressed Decode` 最大绝对误差（对比 Full Prefill）：**`8.94e-07`**
- `MLA Absorbed Decode` 最大绝对误差（对比 Full Prefill）：**`7.75e-07`**（FP32 机器精度内完全等价），而每 Token KV 缓存由 `224` 标量压缩至 **`20`** 标量（较解压态再省 **`11.20×`**，较同宽 MHA `256` 省 **`12.80×`**）。
- **Break-It（Coupled-RoPE 朴素吸收）**：最大输出误差飙升至 **`3.325`**（均值 `1.148`，比正确吸收路径放大超过 **`4.2 × 10^6` 倍**）。

![Exp A: MLA Exact Matrix Absorption vs Coupled-RoPE Failure](./artifacts/fig1_mla_absorption_equivalence.png)

### 4.3 Exp B：8-Pair 多键联想召回帕累托前沿 & MHA → GQA-2 Uptraining

在 8-Pair MQAR 任务（`V=40, d_model=64, n_heads=4, d_head=16, 420 steps, lr=3e-3, seed=42`）上系统对比 6 组变体：

| 模型变体 | KV Cache (`scalars/tok/layer`) | 参数量 | 验证召回准确率 | 验证交叉熵损失 |
| :--- | :---: | :---: | :---: | :---: |
| `MHA (4 KV)` | `128` | `54,592` | `100.00%` | `0.001` |
| `GQA-2 (2 KV)` | `64` | `46,400` | `100.00%` | `0.001` |
| `MQA (1 KV)` | **`32`** | `42,304` | **`23.31%`**（容量瓶颈崩塌） | `1.931` |
| **`MLA-32 (c=24, r=8)`** | **`32`**（与 MQA 严格同预算） | `52,592` | **`100.00%`** | **`0.001`** |
| **`MLA-32 (c=28, r=4)`** | **`32`** | `51,576` | **`100.00%`** | `0.002` |
| `MLA-24 (c=16, r=8)` | `24`（低秩下限对照） | `49,504` | `23.18%`（秩壁触底） | `1.915` |

- **核心结论**：在**严格相同的 `32 scalars/tok` KV 预算**下（仅为 MHA 的 `1/4`），MQA 因强制 4 个查询头共享同一组 K/V 向量而崩塌至 `23.31%`；而 **MLA-32 凭借低秩潜在向量动态解压出 4 个独立的头级子空间，以 `100.00%` 追平完整 MHA**。但当潜在维度压缩过头（`d_c = 16`）时，同样出现陡峭的秩容量墙（`23.18%`）。
- **Ainslie et al. (2023) Uptraining 复现（MHA → GQA-2）**：从 `100.00%` 的 MHA 权重出发，KV 头均值池化在 Step 0 零样本即保留 **`33.27%`**（随机初始化仅 `3.97%`），10 步冲至 `91.08%`，20 步达 `99.02%`，40 步完全恢复 **`100.00%`**；同期随机 KV 初始化在 60 步后仅达 **`16.34%`**。

![Exp B: Quality vs KV-Cache Pareto Frontier and GQA Uptraining](./artifacts/fig2_mha_gqa_mla_pareto.png)

### 4.4 Exp C：长上下文实测 KV 张量占用与 CPU 解码延迟拐点

在 `d_model=128, n_heads=8, d_head=16, B=16` 下实测 FP32 实际分配 KV 张量大小与单步解码延迟（单线程 CPU）：

| 缓存长度 $L$ | `MHA` KV / 延迟 | `GQA-2` KV / 延迟 | `MLA Decomp` KV / 延迟 | **`MLA Absorbed`** KV / 延迟 | `MLA_Abs` 相对 `MHA` 加速 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `1,024 KB` / `0.51 ms` | `256 KB` / `0.42 ms` | `896 KB` / `0.72 ms` | `112 KB` / `0.55 ms` | `0.93×`（短序列投影开销主导） |
| `256` | `4,096 KB` / `1.16 ms` | `1,024 KB` / `0.56 ms` | `3,584 KB` / `1.44 ms` | `448 KB` / `0.66 ms` | `1.76×` |
| `512` | `8,192 KB` / `2.28 ms` | `2,048 KB` / `0.74 ms` | `7,168 KB` / `2.20 ms` | `896 KB` / `0.79 ms` | `2.88×` |
| `1024` | `16,384 KB` / `8.99 ms` | `4,096 KB` / `1.30 ms` | `14,336 KB` / `4.17 ms` | `1,792 KB` / `1.14 ms` | **`7.87×`**（MHA 跌出 L3 缓存墙） |
| `2048` | `32,768 KB` / `17.02 ms` | `8,192 KB` / `2.56 ms` | `28,672 KB` / `8.57 ms` | **`3,584 KB` / `2.21 ms`** | **`7.70×`**（较解压态快 `3.88×`） |

在 `L = 64` 时，`MLA Absorbed` 因多头吸收投影开销略慢于 `MHA`（`0.55 ms` vs `0.51 ms`）；但在 `L >= 1024` 时，`MHA`（`16–32 MB`）溢出 CPU L3 缓存跌入主存带宽墙，`MLA Absorbed`（`1.8–3.6 MB`）始终驻留片上缓存，延迟反超 `MHA` **`7.70×`**、反超 `MLA Decompressed` **`3.88×`**，甚至快于 `GQA-2`（`2.56 ms`）。

![Exp C: Actual KV-Cache Memory and CPU Decode Latency Scaling](./artifacts/fig3_kv_cache_and_decode_profile.png)

---

## 5. 偏差与实践教训

本单元复现过程中发现的四项关键工程与理论细节（含 `d_nope = d_head - d_rope` 误删内容维度导致 MLA 容量受损、无 QK-Norm 时 MHA 在 `lr >= 6e-3` 下的不稳定与 MLA 内部 `q_norm`/`kv_norm` 的隐式稳态作用、以及 Python 样本循环拖慢 5× 的向量化修复）均已记录于 [`MISTAKES.md`](./MISTAKES.md)。
