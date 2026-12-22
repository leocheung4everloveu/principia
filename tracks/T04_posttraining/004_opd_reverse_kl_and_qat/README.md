# Unit `T04/004` — 离线 SFT 暴露偏差 vs 在策略逆向 KL 蒸馏（OPD）与 4-bit/2-bit STE 量化感知训练（QAT）

> **Track**: `T04_posttraining`（数据引擎、偏好对齐与 RLVR — **Track T04 收官单元**）  
> **Primary Literature**:
> - Ross, Gordon, & Bagnell (AISTATS 2011, DAgger) & Bengio et al. (NeurIPS 2015) — 暴露偏差与 $O(\epsilon H^2)$ 二次累积误差
> - Agarwal et al. (ICLR 2024, GKD), *On-Policy Distillation of Language Models*
> - Gu et al. (ICLR 2024, MiniLLM), *Knowledge Distillation of Large Language Models*（前向 KL 覆盖山谷幻觉 vs 逆向 KL 寻峰精确）
> - Bengio et al. (2013, STE) & Jacob et al. (CVPR 2018, QAT) — 直通估计器与量化感知训练
> - Dettmers et al. (NeurIPS 2022) & Xiao et al. (ICML 2023, SmoothQuant) — LLM 离群通道放大效应与分组缩放隔离

---

## 1. 第一性原理推导（Zero-Skip Derivations）

### 1.1 暴露偏差（Exposure Bias）：离线 SFT $O(\epsilon H^2)$ vs 在策略蒸馏 $O(\epsilon H)$

设自回归生成视野为 $H$ 步。离线 SFT（教师强制 Behavioral Cloning）只在专家干净前缀 $y^*_{<t}$ 上最小化交叉熵，使学生在专家状态分布上的单步失误率为 $\epsilon$。但在推理期自由展开（autoregressive rollout）时，一旦第 $t$ 步以概率 $\epsilon$ 偏离进入学生从未见过的错误前缀，后续 $H - t$ 步全部缺乏纠错策略，吸收态累积误差满足（Ross et al., 2011）：
$$\mathbb{E}[\text{Errors}_{\text{offline}}] = \sum_{t=1}^{H} \bigl(1 - (1 - \epsilon)^t\bigr) \approx \frac{1}{2}\epsilon H^2 = O(\epsilon H^2)$$

**在策略蒸馏（On-Policy Distillation, OPD / GKD; Agarwal et al., 2024）**让**学生自己自回归采样轨迹** $\hat{y} \sim Q_\theta(\cdot \mid x)$，再沿学生实际访问到的每一个前缀 $\hat{y}_{<t}$（包含偏离态与失误态）向冻结教师查询稠密下一词分布 $P_{\text{teacher}}(\cdot \mid x, \hat{y}_{<t})$，并最小化逐 token 逆向 KL：
$$\mathcal{L}_{\text{OPD}}(\theta) = \mathbb{E}_{\hat{y} \sim Q_\theta}\!\left[\sum_{t=1}^{H} D_{\text{KL}}\!\Bigl(Q_\theta(\cdot \mid x, \hat{y}_{<t})\;\|\; P_{\text{teacher}}(\cdot \mid x, \hat{y}_{<t})\Bigr)\right]$$

学生在偏离态上直接习得教师的自我纠错策略，将累积误差由超线性 $O(\epsilon H^2)$ 压回线性 $O(\epsilon H)$。

### 1.2 容量受限蒸馏中的前向 KL（山谷幻觉）vs 逆向 KL（寻峰精确）

当小容量学生 $Q_\theta$ 蒸馏多模态大教师 $P$（例如 $P = \frac{1}{2}\mathcal{N}(-3, \sigma^2) + \frac{1}{2}\mathcal{N}(+3, \sigma^2)$）时：
- **前向 KL（$D_{\text{KL}}(P \| Q)$，离线 SFT / 标准 KD）**：要求只要 $P(x) > 0$ 就必须 $Q(x) > 0$（mode-covering / mean-seeking）。对单峰高斯学生，其精确解析最优解为矩匹配 $\mu^* = 0,\; \sigma^* = \sqrt{\Delta^2 + \sigma^2}$，把峰值直接落在教师概率几乎为零的**禁区山谷 $x = 0$**（生成大量无意义幻觉）。
- **逆向 KL（$D_{\text{KL}}(Q \| P)$，MiniLLM / OPD）**：当 $Q(x) > 0$ 而 $P(x) \approx 0$ 时惩罚项 $Q(x)\log(Q(x)/P(x)) \to +\infty$（mode-seeking），迫使学生放弃覆盖全部模态而精准锁定单一有效模态，大幅削减支集外幻觉质量。

### 1.3 对称低比特量化、离群值吞噬与 STE 直通估计器

对 $b$-bit 有符号对称均匀量化（$q_{\max} = 2^{b-1} - 1$，INT4 取 `7`、INT3 取 `3`、INT2 取 `1`）：
$$s = \frac{\max_i |w_i|}{q_{\max}}, \qquad \hat{w} = s \cdot \text{clamp}\!\left(\text{round}(w / s),\; -q_{\max},\; q_{\max}\right)$$

1. **离群通道吞噬与分组隔离**：单个 $14\sigma$ 离群权重会把全张量缩放因子 $s$ 抬高数倍，迫使 98%+ 正常权重塌缩到 $\{-1, 0, +1\}$ 三个码字；按 `group_size = 16` 分组缩放可将离群值严格局部化在单个分组内，释放其余分组的完整比特精度。
2. **为何 `round()` 杀死反向传播与 STE 绕行**：$\frac{\partial}{\partial w}\text{round}(w/s) = 0$ 几乎处处成立，直接反传会产生精确零梯度。**直通估计器（STE, Bengio et al., 2013）**写成 `w_q = w + (quant(w) - w).detach()`：前向严格走离散低比特网格 $\hat{w}$，反向令 $\frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial \hat{w}}$ 驱动 FP32 主权重自适应网格；再叠加 FP32 教师的逆向 KL 蒸馏（**QAT + RKL**），可在极端 INT3 / INT2 下近乎无损恢复 FP32 困惑度。

---

## 2. 实验与复现结果（全量实测，零编造）

### 2.1 Tier 1 纯 Python 数值与量化审计（`pure_python_labs.py`）

执行命令：`python3 -m principia.cli run T04/004 --tier 1`（输出固化于 [pure_python_summary.json](file:///home/zhanglin/SoloLab/principia/tracks/T04_posttraining/004_opd_reverse_kl_and_qat/artifacts/pure_python_summary.json)）：

| 审计项 | 核心实测结果 | 理论/基线对照 |
| :--- | :--- | :--- |
| **Lab 1 — 双峰山谷幻觉质量** | Forward-KL 矩匹配最优（$\mu=0, \sigma=3.06$）落入禁区山谷质量 **`37.9%`**；Reverse-KL 寻峰最优（$\mu=3.0, \sigma=0.60$）仅 **`0.66%`** | 逆向 KL 将山谷幻觉质量压降 **`57.6x`** |
| **Lab 2 — 暴露偏差视野指数** | 离线 SFT 累积误差幂律指数 **`1.68`**（超线性）vs 在策略 OPD **`1.01`**（严格线性） | $H = 20$ 时离线误差是在策略的 **`5.86x`** |
| **Lab 3 — INT4 离群值吞噬 (`14-σ`)** | 全张量 INT4 SQNR 暴跌至 **`7.57 dB`**（**`98.8%`** 权重被压进 `{-1,0,+1}`）；Group-16 恢复至 **`19.02 dB`**（`+11.45 dB`） | 其余 255 个正常旁观权重的 MSE 骤降 **`14.0x`** |

### 2.2 Tier 2 PyTorch 论文复现实验（`pytorch_replication.py`）

执行命令：`python3 -m principia.cli run T04/004 --tier 2`（结果固化于 [pytorch_summary.json](file:///home/zhanglin/SoloLab/principia/tracks/T04_posttraining/004_opd_reverse_kl_and_qat/artifacts/pytorch_summary.json)）。

#### Exp A：离线 SFT / 离线前向 KD 暴露偏差崩盘 vs 在策略逆向 KL 蒸馏（OPD）

![暴露偏差崩盘 vs 在策略逆向 KL 蒸馏](./artifacts/fig1_exposure_bias_sft_vs_opd.png)

在 10 步可自纠错马尔可夫轨迹上，用 2 层教师（单步滑移后纠错率 `100.0%`）蒸馏 1 层 `d=32` 紧凑学生（第 2 步注入单 token 偏离探针）：

| 蒸馏策略 | 第 2 步滑移后恢复准确率 ↑ | 滑移后平均逐步错误率 ($t=3\dots 10$) ↓ | 核心机理 |
| :--- | :---: | :---: | :--- |
| **Offline Teacher-Forced SFT（Break-It #1）** | **`11.8%`**（彻底失控） | `88.2%` | 从未见过偏离前缀，一步错步步错 |
| **Offline Forward-KL KD** | **`11.8%`**（同样失控） | `88.2%` | 仅在干净轨迹上用教师软标签仍无法解决暴露偏差 |
| **On-Policy Reverse-KL OPD（GKD）** | **`97.5%`**（**`+85.7 pp`**！） | **`2.5%`** | 在学生自身展开轨迹上获取教师稠密纠错反馈 |

#### Exp B：容量瓶颈学生的模式覆盖幻觉（Forward KL）vs 寻峰精确（Reverse KL）

![前向 KL vs 逆向 KL 幻觉质量对比](./artifacts/fig2_forward_vs_reverse_kl_modes.png)

- 左侧精确可视化 1D 双峰教师上 Forward-KL 跨越山谷（`37.9%`）与 Reverse-KL 锁峰（`0.66%`）。
- 右侧在 16 提示词 × 24 词表离散双峰教师上扫描学生瓶颈宽度 $d_{\text{bot}} \in \{2, 4, 8, 16\}$：在严重容量瓶颈 **$d_{\text{bot}} = 2$** 处，Forward KL 将 **`19.5%`** 概率质量泄漏到非法幻觉 token（Top-1 有效率跌至 `87.5%`），而 **Reverse KL 将幻觉质量压缩近 10 倍至 `2.0%`**（Top-1 有效率 **`100.0%`**）。

#### Exp C：4-bit / 3-bit / 2-bit 量化 — PTQ 崩塌、No-STE 死梯度（Break-It #2）与 STE QAT + 逆向 KL

![PTQ 崩塌 vs No-STE 死梯度 vs STE QAT + 逆向 KL](./artifacts/fig3_int4_ptq_vs_ste_qat.png)

对收敛的 2 层 FP32 `MicroPretrainLM`（验证 PPL = **`2.08`**）施加精确函数等价的 10× SwiGLU 通道缩放（`fp32_outlier_scale_invariance_err = 0.00e+00`），并严格隔离仅更新量化块权重 `QuantLinear`：

| 量化档位 | Naive PTQ PPL | No-STE QAT PPL（Break-It #2, `qgrad`） | STE QAT (Hard CE) PPL | **STE QAT + Teacher RKL PPL** ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **INT4 (Group-16)** | `2.08`（分组隔离离群值） | `2.08` (`0.00`) | `2.13` | **`2.06`** |
| **INT4 (Per-Tensor)** | **`2.70`**（离群值退化） | `2.70` (`0.00`，零恢复) | `2.11` | **`2.06`**（满额恢复 FP32） |
| **INT3 (Per-Tensor)** | **`4.96`**（严重崩塌） | `4.96` (`0.00`，零恢复) | `2.19` | **`2.08`**（由 `4.96` 满额拉回 `2.08`！） |
| **INT2 (Ternary Group-16)** | **`2.84`** | `2.84` (`0.00`，零恢复) | `2.13` | **`2.05`**（甚至略优于 FP32 `2.08`） |

- **双核心结论**：(1) 去掉 STE 后，`round()` 导数精确为零（`quant_grad_norm = 0.00e+00`），100 步微调带来 **0.000** 困惑度改善；(2) 在全部四个量化档位上，**STE QAT + 教师逆向 KL 蒸馏**均严格击败硬标签 STE QAT (CE)，验证了前沿低比特模型（Gemma-3 / Qwen-3 / Llama-4）采用 QAT + 稠密蒸馏组合的数学优势。

---

## 3. 复现与验证命令

```bash
# 运行 Tier 1 纯 Python 审计与 Tier 2 PyTorch 论文复现
python3 -m principia.cli run T04/004 --tier all

# 运行本单元确定性回归测试
pytest tracks/T04_posttraining/004_opd_reverse_kl_and_qat/test_t04_004.py -v
```

复用核心库模块：[src/principia/distill_quant.py](../../../src/principia/distill_quant.py)（零依赖暴露偏差、双峰 KL 与对称量化原语）与 [src/principia/quant.py](../../../src/principia/quant.py)（`QuantLinear`、STE 伪量化与逐 token KL 蒸馏损失）。
