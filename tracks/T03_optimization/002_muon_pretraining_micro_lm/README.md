# `T03/002` — Hybrid Muon + AdamW 预训练、QK-Norm 稳态与 WSD 学习率调度

> **单元定位**：`T03_optimization` 终章。将 [`T00/001`](../../T00_primitives/001_high_dim_geometry_svd_ns/README.md) 与 [`T00/003`](../../T00_primitives/003_optimization_bf16_and_roofline/README.md) 中的 Newton–Schulz 谱正交化推进至真实因果语言模型（Micro-LM）预训练实战，从零实现 **Hybrid Muon + AdamW**（含 Moonlight 矩形更新 RMS 匹配与解耦权重衰减）、**逐头 QK-Norm** 以及 **MiniCPM 风格的 WSD（Warmup–Stable–Decay）无地平线调度**，在受控实验中定量验证 Muon 的满秩更新优势、无 QK-Norm 下的注意力 Logit 爆炸（`646.1` vs `16.3`）以及 WSD 末端陡降悬崖与中途随时分支退火能力。

---

## 1. 一手文献锚点（Primary Sources）

1. **Jordan et al. (2024)**, *Muon: An optimizer for hidden layers in neural networks*（2D 隐藏权重动量缓冲的 5 步五次 Newton–Schulz 极分解正交化，嵌入层与输出头保留在 AdamW）。
2. **Liu et al. / Moonshot AI (2025)**, *Muon is Scalable for LLM Training*（`Moonlight`, arXiv:2502.16982, Sec. 2.1–2.2：矩形权重更新 RMS 匹配因子 $0.2\sqrt{\max(A,B)}$ 与解耦权重衰减）。
3. **Dehghani et al. (ICML 2023)**, *Scaling Vision Transformers to 22 Billion Parameters* & **Henry et al. (2020)**（逐头 QK-Norm 抑制高学习率注意力 Logit 爆炸）。
4. **Hu et al. / MiniCPM (2024)**, *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*, arXiv:2404.06395（Sec. 2.1：WSD Warmup–Stable–Decay 调度、末端退火悬崖与无地平线断点续训）。

---

## 2. 零跳步数学推导

### 2.1 Moonlight 矩形更新 RMS 匹配（Update-RMS Matching）

设 2D 隐藏权重矩阵 $W \in \mathbb{R}^{A \times B}$，经 5 步 Newton–Schulz 正交化后得到近半正交矩阵 $O \approx U V^\top$，其 $\min(A, B)$ 个非零奇异值均近似为 $1$，因此：
$$\|O\|_F \approx \sqrt{\min(A, B)}, \qquad \text{RMS}(O) = \sqrt{\frac{\|O\|_F^2}{AB}} = \sqrt{\frac{\min(A, B)}{AB}} = \frac{1}{\sqrt{\max(A, B)}}$$
若不加校正，LLM 中不同形状的权重矩阵（如 `1024×1024` 与 `4096×14336`）的更新 RMS 跨度高达 **`3.74×`**。乘以 Moonlight 匹配系数（Liu et al., 2025, Sec. 2.1）：
$$\Delta W = -\eta \cdot \Big(0.2\sqrt{\max(A, B)}\Big) O - \eta \lambda W$$
即可令所有矩形隐藏层的更新 RMS 精确锁定在 **`0.2000`**（与大规模预训练下 AdamW 经验更新 RMS 一致）。

### 2.2 为何稀疏嵌入表不能直接套用极分解正交化（Break-It #1）

考虑词表嵌入梯度矩阵 $G = \text{diag}(1.0, \; 10^{-3})$（高频词行梯度 $1.0$，低频噪声词行梯度 $10^{-3}$）。极分解 $\text{Polar}(G) = U V^\top = \text{diag}(1.0, \; 1.0)$ 会将低频词噪声行**放大 `1,000×`**（5 步 Newton–Schulz 亦将其相对放大 **`675.6×`**）。因此在真实大词表 LLM 中，必须采用 **Hybrid Muon + AdamW**：2D 稠密隐藏层走 Muon，嵌入层、LM Head 与 1D RMSNorm 保留在 AdamW。

### 2.3 QK-Norm 与 WSD 无地平线调度

- **QK-Norm**：在点积注意力前对每头 $Q, K$ 施加 `RMSNorm`，将 $\langle \hat{q}_i, \hat{k}_j \rangle / \sqrt{d_h}$ 严格约束在可学习缩放尺度量级，从根源阻断高学习率下 $\|W_Q\|, \|W_K\|$ 协同漂移引发的 Logit 爆炸（否则 `softmax` 饱和、梯度归零）。
- **WSD（Warmup–Stable–Decay）**：预热后保持恒定学习率平台 $\eta(t) = \eta_{\max}$，仅在最后退火阶段按 $1 - \sqrt{p}$ 陡降。在平台期任意步 $t$，学习率完全不依赖预设总步数 $T$，因此任意平台检查点皆可按需分支退火，避免余弦调度必须重头训练的算力浪费。

---

## 3. 代码复现与验证入口

- **核心库模块**：
  - [`src/principia/scaling.py`](../../../src/principia/scaling.py)：`wsd_lr_multiplier`（已由 `principia` 顶层导出）。
  - [`src/principia/optim.py`](../../../src/principia/optim.py)：`newton_schulz_orthogonalize`、`HybridMuonAdamW`、`build_muon_param_groups`、`QKNormCausalAttention`、`MicroPretrainLM`。
- **Tier 1 纯 Python 验算**：[`pure_python_labs.py`](./pure_python_labs.py)（Lab 1 Moonlight RMS 匹配与 WSD 无地平线审计；Lab 2 稀疏嵌入行极分解噪声放大 `1000×` / `NS-5 675.6×`）。
- **Tier 2 PyTorch 预训练复现**：[`pytorch_replication.py`](./pytorch_replication.py)（Exp A AdamW vs Hybrid Muon vs Unscaled Muon 与更新奇异值谱；Exp B 高学习率无/有 QK-Norm 对比；Exp C WSD vs Cosine 与中途分支退火）。
- **自动化回归测试**：[`test_t03_002.py`](./test_t03_002.py)（`pytest` 4/4 通过）。

```bash
# 运行 T03/002 两层实验并生成 artifacts/
principia run T03/002 --tier all

# 运行本单元回归测试
pytest tracks/T03_optimization/002_muon_pretraining_micro_lm/test_t03_002.py -v
```

---

## 4. 实测数据与可视化结果（严格对应 [`unit_002_metrics.json`](./artifacts/unit_002_metrics.json)）

### 4.1 Tier 1 Moonlight RMS 匹配与 WSD 地平线审计

- **Lab 1**：在 5 类工业矩阵形状（`1024×1024` 至 `14336×4096`）上，未缩放正交矩阵 RMS 跨度 **`3.74×`**（`0.00835` 至 `0.03125`），经 Moonlight 系数缩放后全部精确锁定 **`0.2000`**（最大误差 `0.00e+00`）；第 500 步比较 `T=1000` vs `T=2000` 时，WSD 学习率差异为 **`0.0000`**（严格地平线无关），而 Cosine 差异高达 **`0.2924`**。
- **Lab 2**：稀疏行梯度比 `1e-3` 经精确极分解放大 **`1,000×`**，经 5 步 NS 相对放大 **`675.6×`**。

### 4.2 Exp A：Micro-LM 预训练（AdamW vs Hybrid Muon vs Unscaled Muon）

在 `V=128` 陡峭 Zipf + 2 阶语法 + 33% 上下文复制语料上训练同构 2 层 RoPE + SwiGLU + QK-Norm Micro-LM（240 步）：

| 优化器方案 | 终态验证损失 (`nats`) | Layer-0 `w_gate` 更新有效秩（满分 `64`） | 达到 AdamW 终态步数 |
| :--- | :---: | :---: | :---: |
| **`Hybrid Muon + Moonlight RMS`** | **`3.4681`** | **`63.0 / 64`**（近满秩平坦谱） | **第 200 步（`1.20×` 样本效率）** |
| `AdamW` | `3.5228` | `54.3 / 64`（长尾衰减谱） | 第 240 步（基线） |
| `Break-It: Unscaled Muon` | **`3.7323`**（恶化 `+0.264 nats`） | `63.0 / 64`（步幅未匹配导致爬行） | 未达标 |

![Exp A: Hybrid Muon vs AdamW vs Unscaled Muon Pretraining](./artifacts/fig1_muon_vs_adamw_pretraining.png)

### 4.3 Exp B：高学习率注意力 Logit 爆炸 vs QK-Norm 稳态（`lr_muon=6e-2, wd=0`）

| 架构配置 | 峰值注意力 Logit $\max|QK^\top/\sqrt{d_h}|$ | 终态验证损失 (`nats`) |
| :--- | :---: | :---: |
| **`No QK-Norm`** | **`646.14`**（爆炸 **`39.6×`**） | `3.6766` |
| **`With QK-Norm`** | **`16.31`**（全程稳态受控） | **`3.5330`**（低 **`-0.1436 nats`**） |

![Exp B: Attention Logit Explosion Without QK-Norm vs QK-Norm Stability](./artifacts/fig2_qknorm_stability.png)

### 4.4 Exp C：WSD 退火悬崖 vs 固定余弦调度 & 中途分支退火（280 步）

| 调度策略 | 终态验证损失 (`nats`) | 退火悬崖降幅 |
| :--- | :---: | :---: |
| `Constant Plateau (No Decay)` | `3.3305` | — |
| `Cosine (Fixed 280)` | `3.4444` | — |
| **`WSD Main (Decay 220 -> 280)`** | **`3.3191`**（击败 Cosine **`-0.1253 nats`**） | **`-0.1489 nats`** |
| **`WSD Early Branch (160 -> 220)`** | `3.4838`（任意平台点按需退火） | **`-0.1316 nats`** |

![Exp C: WSD vs Fixed Cosine and Mid-Run Branch Annealing](./artifacts/fig3_wsd_vs_cosine_schedule.png)

---

## 5. 偏差记录与 Track `T03` 总结

- 本单元复现中遇到的三项实测发现（低熵结构语料对隐藏层区分度的决定作用、小词表 `V=128` 稠密访问下 All-Muon 未触发稀疏崩塌的原因、以及小批量下 AdamW 步长 RMS 高于大规模 `0.2` 标定的规律）均已详录于 [`MISTAKES.md`](./MISTAKES.md)。
- 至此，**`T03_optimization`（缩放律、$\mu$P 与预训练优化稳态）双单元全部闭环**（`T03/001` Chinchilla IsoFLOP & $\mu$P 跨宽度迁移 → `T03/002` Hybrid Muon、QK-Norm 与 WSD 预训练）。下一主线将开启 **`T04_posttraining/001`**（字节级 BPE、MinHash LSH 去重与 BM25 + 稠密混合检索 RRF）。
