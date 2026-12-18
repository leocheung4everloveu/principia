# `T00/003`：优化器旋转几何（AdamW vs Muon）、IEEE-754 `BF16` 浮点物理与本机硅片 Roofline 实测

> 导航：[仓库总纲](../../../README.md) · [路线图](../../../ROADMAP.md) · [上一单元 `T00/002`](../002_info_theory_kl_and_bayes/README.md) · [本单元错题本](./MISTAKES.md)

---

## 一、一手论文白盒锚点（Gate 1）

1. **Stephen Boyd & Lieven Vandenberghe (2004)**, *Convex Optimization*, Chapter 9 & **Boris T. Polyak (1964)**, *Some methods of speeding up the convergence of iteration methods*, USSR Computational Mathematics and Mathematical Physics（强凸二次型收敛界 $(\kappa - 1)/(\kappa + 1)$ 与 Polyak Heavy-Ball 动量 $O(\sqrt{\kappa})$）。
2. **Ilya Loshchilov & Frank Hutter (2019, ICLR)**, *Decoupled Weight Decay Regularization*, `arXiv:1711.05101`（AdamW 对角自适应预处理）；**Keller Jordan et al. (2024)**, *Muon: An optimizer for hidden layers in neural networks*（以 5 步 `bfloat16` Newton–Schulz 矩阵正交化实现旋转不变的谱最速下降）。
3. **David Goldberg (1991)**, *What Every Computer Scientist Should Know About Floating-Point Arithmetic*, ACM Computing Surveys & **Paulius Micikevicius et al. (2018, ICLR)**, *Mixed Precision Training*, `arXiv:1710.03740`（IEEE-754 尾数 ULP 阶梯、权重更新吞没 Swamping 与 `FP32` Master Weights 必要性）。
4. **Samuel Williams, Andrew Waterman & David Patterson (2009)**, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, Communications of the ACM（屋顶线拐点 $I^* = \Pi / \beta$ 与 Memory-Bound / Compute-Bound 物理相变）。

---

## 二、零跳步数学推导（Gate 2）

### 2.1 条件数、坐标轴预处理与旋转不变性

考虑强凸二次型 $f(\theta) = \frac{1}{2}\theta^\top H \theta$，其中正定黑塞矩阵 $H = Q^\top \operatorname{diag}(\lambda_1, \dots, \lambda_d) Q$，特征值满足 $L_{\max} = \lambda_1 \ge \dots \ge \lambda_d = \mu > 0$，条件数 $\kappa = L_{\max} / \mu$。

1. **标准梯度下降（GD）**：$\theta_{t+1} = (I - \eta H)\theta_t$。所有特征方向误差同时收缩要求 $|1 - \eta \lambda_i| < 1$，极值由 $\lambda_1 = L_{\max}$ 与 $\lambda_d = \mu$ 决定。令两端对称 $1 - \eta \mu = -(1 - \eta L_{\max})$，解得唯一最优步长与最坏收缩率：
   $$\eta^* = \frac{2}{L_{\max} + \mu}, \qquad \rho_{\text{GD}} = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$$
   迭代复杂度 $O(\kappa \ln(1/\varepsilon))$。
2. **Polyak Heavy-Ball 动量**：引入 $v_{t+1} = \beta v_t + \nabla f(\theta_t),\; \theta_{t+1} = \theta_t - \eta v_{t+1}$。在二次型上其理论最优参数与收缩率为：
   $$\eta^* = \left(\frac{2}{\sqrt{L_{\max}} + \sqrt{\mu}}\right)^2, \qquad \beta^* = \left(\frac{\sqrt{L_{\max}} - \sqrt{\mu}}{\sqrt{L_{\max}} + \sqrt{\mu}}\right)^2, \qquad \rho_{\text{Mom}} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}$$
   复杂度压缩至 $O(\sqrt{\kappa} \ln(1/\varepsilon))$。
3. **为什么正交旋转会击垮 AdamW 却伤不到 Muon？**
   - 对参数空间施加正交旋转 $\tilde{\theta} = Q \theta$ 后，梯度变换为 $\tilde{g} = Q g$，黑塞特征值与 $\kappa$ 严格不变；
   - **AdamW** 计算逐元素平方二阶矩 $v_t \approx \mathbb{E}[g \odot g]$，等价于用**对角矩阵** $D^{-1}$ 做预处理：当 $H$ 为对角阵（轴对齐）时，$D^{-1}$ 几乎精确抵消曲率差异；一旦经过非平凡旋转 $Q$，原本的 $100:1$ 特征值被混合进每个坐标轴的交叉项里，对角缩放彻底看不见倾斜的窄谷主轴，收敛速度骤降；
   - **Muon** 对二维梯度动量矩阵 $G = U \Sigma V^\top$ 施加极分解正交化 $\operatorname{orth}(G) = U V^\top$：若左右分别乘以正交阵 $Q_1 G Q_2^\top = (Q_1 U)\Sigma(Q_2 V)^\top$，则 $\operatorname{orth}(Q_1 G Q_2^\top) = Q_1 \operatorname{orth}(G) Q_2^\top$——**严格正交等变（Rotation-Invariant）**！

### 2.2 IEEE-754 `BF16` 编码、ULP 吞没与贪婪解码翻转

二进制浮点数编码为 $x = (-1)^s \cdot (1 + M / 2^m) \cdot 2^{e - b}$。在二进区间 $[2^k, 2^{k+1})$ 内，相邻可表示数间距为：
$$\operatorname{ULP}(x) = 2^{\lfloor \log_2 |x| \rfloor - m}$$
- **`FP32`（`1/8/23`）**：$m = 23$，在 $x = 12.0$（$k = 3$）处 $\operatorname{ULP} = 2^{-20} \approx 9.54 \times 10^{-7}$；
- **`BF16`（`1/8/7`）**：$m = 7$，动态范围与 `FP32` 相同，但尾数仅 7 位：
  - 在权重典型量级 $x = 1.0$（$k = 0$）处，$\operatorname{ULP}_{\text{BF16}}(1.0) = 2^{-7} = 0.0078125$。按 IEEE-754 Round-to-Nearest-Even 规则，任何满足 $|\Delta w| < \frac{1}{2}\operatorname{ULP}_{\text{BF16}}(1.0) = \mathbf{0.00390625}$ 的梯度步都会被直接舍入为 `0`，造成**纯 `BF16` 权重训练完全死锁（Swamping）**；
  - 在语言模型输出 Logit 典型量级 $x = 12.0$（$k = 3$）处，$\operatorname{ULP}_{\text{BF16}}(12.0) = 2^{-4} = \mathbf{0.0625}$。只要 Top-1 与 Top-2 的真实 Logit 间隔 $\Delta \lesssim 0.0625$，截断到 `BF16` 或由并行 GEMM 浮点非结合律引起的微小累加误差就会直接引发 **`temperature = 0` 贪婪解码下的 Top-1 候选词丢失或翻转**。

### 2.3 Roofline 模型与 LLM 推理 $I(B) \approx 2B/b$ 相变

给定芯片峰值算力 $\Pi$（`FLOP/s`）与片外访存带宽 $\beta$（`Byte/s`），算子算术强度 $I = W_{\text{FLOP}} / Q_{\text{Byte}}$，可达吞吐严格受限于：
$$P(I) = \min\bigl(\Pi,\; \beta \cdot I\bigr), \qquad I^* = \frac{\Pi}{\beta}$$
对 Transformer 线性层 $Y = X W$（$X \in \mathbb{R}^{B \times d},\; W \in \mathbb{R}^{d \times d}$，单元素占 $b$ 字节）：
$$I(B) = \frac{2 B d^2}{b(d^2 + 2 B d)} \xrightarrow{B \ll d} \frac{2 B}{b}$$
- 在 **H100 SXM5 `FP8`**（$\Pi = 1979\text{ TFLOPS},\; \beta = 3.35\text{ TB/s},\; I^* = 590.7\text{ F/B}$）上，单路 Decode（$B=1, b=1$）仅得 $I = 2.0\text{ F/B}$，算力利用率只有 **`0.34%`**（`99.66%` 空转）；而长 Prefill（$B = 2048$）达 $I = 2730.7\text{ F/B} \gg I^*$，100% 饱和算力。

---

## 三、双层实战与实测结果（Gate 3, 4, 5）

运行命令（Python 3.8.10, PyTorch 2.4.1, `seed=42`）：
```bash
python3 tracks/T00_primitives/003_optimization_bf16_and_roofline/pure_python_labs.py
python3 tracks/T00_primitives/003_optimization_bf16_and_roofline/pytorch_replication.py
pytest -v
```

### 3.1 Tier 1 纯 Python 零依赖实验摘要（0.13 秒）
- **Lab 1（Break-It #1：2D $\kappa=100$ 二次型旋转 $37^\circ$）**：
  - `angle = 0°`：GD `4.155e-01`，Momentum `2.915e-15`，Adam `1.536e-04`；
  - `angle = 37°`：GD `4.155e-01`（不变），Momentum `2.915e-15`（不变），**Adam 恶化 `865×` 至 `1.329e-01`**！
- **Lab 2（Break-It #2：位级 `BF16` RNE 舍入与吞没）**：
  - `12.020 -> 12.000`、`12.03125 -> 12.000`（偶数舍入）、`12.040 -> 12.0625`；
  - 将 `+0.001` 累加 `10,000` 次到 `w = 1.0`：Pure BF16 精确死锁在 **`1.0000`**，FP32 为 **`11.0000`**；
  - `FP64` 非结合律：`(1e16 + -1e16) + 1.0 = 1.0` vs `1e16 + (-1e16 + 1.0) = 0.0`。
- **Lab 3**：H100 `FP8` 与 `BF16` 在 $B=1$ 均仅 **`0.34%`** 算力利用率，跨过 $B \approx 300\text{–}512$ 后进入 Compute-Bound。

---

### 3.2 Tier 2 · Exp A：高维矩阵优化（$32 \times 32, \kappa = 200$）轴对齐 vs 正交旋转

目标函数 $L(W) = \frac{1}{2}\|A(W - W^*)\|_F^2$（初始 Loss `17,951.99`，训练 `180` 步）：

| 优化器 | 轴对齐终局 Loss（$A = \operatorname{diag}(s)$） | 正交旋转终局 Loss（$A = Q\operatorname{diag}(s)Q^\top$） | 旋转退化倍率 |
| :--- | :---: | :---: | :---: |
| **AdamW** | `3.450e-04` | **`1.282e+01`** | **恶化 `37,159×`！** |
| **Muon（5 步 BF16 NS）** | `1.500e-01` | **`8.651e-02`** | **~`1×`（严格旋转不变，反超旋转 AdamW `148×`）** |
| **SGD+Momentum（神谕已知 $\lambda_{\max}, \lambda_{\min}$）** | `1.435e-08` | `2.357e-10` | 严格旋转不变（但真实非凸网络无法预知全局特征值） |

![Optimizer Rotation Geometry](artifacts/fig1_optimizer_rotation_geometry.png)

---

### 3.3 Tier 2 · Exp B：PyTorch 真实 `bfloat16` 吞没死锁与贪婪解码 Top-1 翻转

1. **Swamping 死锁（$64 \times 64$ 回归，400 步 SGD，单步更新 $|\eta g| \approx 0.0016 < 0.5\operatorname{ULP}_{\text{BF16}}(1.5) = 0.0039$）**：
   - **Pure `BF16` 权重**：MSE Loss **`0.94898 → 0.94898`**（精确 0% 进展）；
   - **`FP32` Master 权重 + `BF16` 前/反向**：MSE Loss **`0.94898 → 0.02336`**（下降 **`97.5%`**）。
2. **贪婪解码（`temp = 0`）在 Logit $\approx 12.0$ 处的 Top-1 丢失/打平率（400 次受控试验）**：

| 真实 FP32 间隔 $\Delta$ | `BF16` GEMM + `BF16` Logits | `FP32` GEMM → `BF16` Cast | 外科锁定 `FP32` LM Head |
| :---: | :---: | :---: | :---: |
| **`0.005`**（$\ll \text{ULP}$） | **`75.8%`** | **`84.5%`** | `1.2%` |
| **`0.030`**（$\approx 0.5\,\text{ULP}$） | **`48.8%`** | **`38.0%`** | **`0.0%`** |
| **`0.080`**（$> \text{ULP} = 0.0625$） | **`7.0%`**（GEMM 累加误差仍致翻转!） | `0.0%` | **`0.0%`** |
| **`0.120`** | `0.0%` | `0.0%` | `0.0%` |

![BF16 Swamping and Top-1 Flip](artifacts/fig2_bf16_swamping_and_top1_flip.png)

---

### 3.4 Tier 2 · Exp C：本机真实 CPU 硅片 Roofline 实测（`d = 2048` FP32 GEMM）

在本机 CPU 上实测 $Y = X W$（$X \in \mathbb{R}^{B \times 2048}, W \in \mathbb{R}^{2048 \times 2048}$）的中位数延迟与吞吐：

| Batch Size $B$ | 算术强度 $I$ (`F/B`) | 单次总延迟 (`ms`) | 单 Token 延迟 (`ms/tok`) | 实测吞吐 (`GFLOP/s`) | 物理区段 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`1`** | `0.50` | `3.374` | **`3.3735`** | **`2.49`** | Memory-Bound（单路 Decode 严重饥饿） |
| **`4`** | `1.99` | `3.657` | `0.9142` | `9.18` | Memory-Bound（Batch 4×，耗时几乎不变） |
| **`16`** | `7.88` | `5.015` | `0.3135` | `26.76` | Memory-Bound 斜坡攀升 |
| **`32`** | `15.52` | `6.106` | `0.1908` | `43.96` | 跨过实测拐点 $I^* \approx 13.4\text{ F/B}$ |
| **`128`** | `56.89` | `18.541` | `0.1449` | `57.91` | 趋近 Compute-Bound 天花板 |
| **`512`** | `170.67` | `64.259` | **`0.1255`**（降 **`26.9×`**!） | **`66.84`** | Compute-Bound 饱和 |

![Empirical Hardware Roofline](artifacts/fig3_roofline_empirical_benchmark.png)

---

## 四、踩坑与认知修正

本单元实机运行过程里暴露出 **3 个极具价值的理论边界与系统微架构发现**（含：为何神谕 `SGD+Momentum` 在纯二次型上能赢 Muon、为什么 `Exp B` 第一版差点调错 `lr` 导致连 FP32 都没怎么动、以及实机 CPU 上 `B=1 (GEMV)` 与 `B=2 (GEMM)` 微内核切换导致的局部非单调），全部详录在 [**MISTAKES.md**](./MISTAKES.md)。
