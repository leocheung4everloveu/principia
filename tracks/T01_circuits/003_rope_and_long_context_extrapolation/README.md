# `T01/003` — 旋转位置编码（RoPE）、傅里叶谐波混叠与长上下文频段外推（PI / NTK / YaRN）

> **单元定位**：`T01_circuits` 终章。承接 [`T01/002`](../002_induction_heads_phase_transition/README.md) 中暴露的绝对位置嵌入 $W_{\text{pos}}$ 长度外推崩溃问题，从复平面正交旋转群 $SO(2)$ 第一性原理出发，推导旋转位置编码（RoPE）的相对位移不变性，并在两层归纳电路上直接捕获**朴素 RoPE 的低频相位溢出与高频傅里叶谐波劫持（`Delta=26` 幽灵峰）**，系统对比 **Naive RoPE、Linear PI、NTK-Aware 与 YaRN** 在 4× 上下文扩展中的零样本保真度与短退火恢复动力学。

---

## 1. 一手文献锚点（Primary Sources）

1. **Su et al. (2021)**, *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv:2104.09864（Sec. 3.2–3.4：复平面旋转定义、相对位移不变性与长程衰减上界）。
2. **Chen et al. (2023)**, *Extending Context Window of Large Language Models via Positional Interpolation*, arXiv:2306.15595（线性位置插值 PI 与低频越界消除）。
3. **bloc97 (2023)**, *NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+) context size without any fine-tuning and minimal perplexity degradation*（高频分辨率保护与基频重标定 $b' = b \cdot s^{d/(d-2)}$）。
4. **Peng et al. (ICLR 2024)**, *YaRN: Efficient Context Window Extension of Large Language Models*, arXiv:2309.00071（Eqs. 18–21：按训练周期数 $r_i$ 分段插值坡道 $\gamma(r_i)$ 与注意力温度补偿 $\sqrt{1/t} = 0.1 \ln s + 1$）。
5. **Barbero et al. (ICLR 2025 / arXiv:2410.06205)**, *Round and Round We Go! What makes Rotary Positional Encodings useful?*（高/低频通道分工与朴素 RoPE 长距离周期混叠机制）。

---

## 2. 零跳步数学推导

### 2.1 复平面旋转与严格相对位移不变性

将头维度 $d_{\text{head}}$（偶数）划分为 $d_{\text{head}}/2$ 个二维正交平面，第 $r \in \{0, \dots, d_{\text{head}}/2 - 1\}$ 个平面的角频率定义为几何级数：
$$\theta_r = b^{-2r / d_{\text{head}}}, \quad \lambda_r = \frac{2\pi}{\theta_r}$$
其中默认基频 $b = 10000$。位置 $m$ 的旋转矩阵为块对角正交矩阵 $R_{\Theta, m} \in SO(2)^{d_{\text{head}}/2}$，在每个二维平面上作用为：
$$R_r(m) = \begin{pmatrix} \cos(m\theta_r) & -\sin(m\theta_r) \\ \sin(m\theta_r) & \cos(m\theta_r) \end{pmatrix}$$
因为正交旋转群满足 $R_r(m)^\top R_r(n) = R_r(n - m)$，且 $\|R_{\Theta, m} x\|_2 = \|x\|_2$，旋转后的查询向量 $q_m$ 与键向量 $k_n$ 的注意力内积**严格仅依赖相对位移 $\Delta = n - m$**：
$$\langle R_{\Theta, m} q, \; R_{\Theta, n} k \rangle = q^\top R_{\Theta, m}^\top R_{\Theta, n} k = q^\top R_{\Theta, n-m} k$$
当 $q = k = \mathbf{1}$ 时，跨通道平均余弦对齐度 $\frac{2}{d_{\text{head}}} \sum_r \cos(\Delta \cdot \theta_r)$ 随 $|\Delta|$ 增大呈现振荡长程衰减（但并非严格单调，为后续傅里叶谐波混叠埋下伏笔）。

### 2.2 为什么朴素 RoPE 无法无限外推？两重频域失效机制

假设模型在训练长度 $L_{\text{train}}$ 内训练，推理时外推至 $L_{\text{ext}} = s \cdot L_{\text{train}}$（$s > 1$）：
1. **低频通道相位越界（OOD Phase Overflow）**：对波长 $\lambda_r > L_{\text{train}}$ 的低频通道，训练阶段仅见过相位区间 $[0, L_{\text{train}}\theta_r] \subsetneq [0, 2\pi)$。外推 $s$ 倍后，相位进入未见区间，余弦项可能跨越 $\pi/2$ 发生符号反转，直接破坏 L1 内容匹配电路。
2. **高频+中频谐波相长干涉（Fourier Harmonic Aliasing）**：对局域头（如 L0 Previous-Token Head，依赖 $\Delta = 1$），优化器只需保证打分函数 $f(\Delta) = q^\top R(-\Delta) k$ 在训练窗口 $\Delta \in [0, L_{\text{train}} - 1]$ 内于 $\Delta = 1$ 取得唯一峰值。但当序列超过 $L_{\text{train}}$ 后，高频与中频通道的周期倍数在某个未见距离 $\Delta^*$ 上重新同相（例如本实验中 $\Delta^* = 26 \approx 4\lambda_0 \approx 2\lambda_1 \approx 0.9\lambda_2$），叠加上低频通道越界增益，在 $\Delta^*$ 处形成**比真实 $\Delta = 1$ 更高的幽灵注意力峰**，直接劫持局部电路！

### 2.3 三代上下文扩展方法的频域代价对比

记训练窗口内第 $r$ 通道完成的完整旋转圈数为 $r_i = \frac{L_{\text{train}} \theta_i}{2\pi} = \frac{L_{\text{train}}}{\lambda_i}$：

| 方法 | 频率变换 $\theta_i'$ | 高频分辨率（$r_i \gg 1$） | 低频越界（$r_i < 1$） | 注意力熵温度补偿 |
| :--- | :--- | :--- | :--- | :--- |
| **Naive RoPE** | $\theta_i' = \theta_i$ | 保持 $1.0\times$ | 越界 $s\times$（相位溢出） | 无 |
| **Linear PI** | $\theta_i' = \theta_i / s$ | **被压缩 $s\times$**（$\Delta=1$ 模糊为 $\Delta=s$） | 完全消除（$\le 1.0\times$） | 无 |
| **NTK-Aware** | $b' = b \cdot s^{d/(d-2)},\; \theta_i' = (b')^{-2i/d}$ | 近似保持（$\approx 1.0\times$） | 中低频仍有部分越界 | 无 |
| **YaRN** | $\theta_i' = (1-\gamma_i)\frac{\theta_i}{s} + \gamma_i \theta_i$ | **精确保持 $1.0\times$**（$\gamma_i = 1$） | **完全消除**（$\gamma_i = 0$） | $\sqrt{1/t} = 0.1\ln s + 1$ |

其中 YaRN 的分段坡道函数为（Peng et al., 2024, Eq. 18）：
$$\gamma(r_i) = \text{clip}\!\left(\frac{r_i - \beta_{\text{slow}}}{\beta_{\text{fast}} - \beta_{\text{slow}}}, \; 0, \; 1\right)$$

---

## 3. 代码复现与验证入口

- **核心库实现**：[`src/principia/circuits.py`](../../../src/principia/circuits.py)（`build_rope_frequencies`、`build_rope_cos_sin`、`apply_rope`、支持热切换缩放策略的 `AttentionOnlyTransformer.update_rope_scaling`）。
- **Tier 1 纯 Python 数值验算**：[`pure_python_labs.py`](./pure_python_labs.py)（Lab 1 复平面旋转不变性与长程衰减；Lab 2 `d_head=64, 512 -> 2048` 4× 频域越界审计）。
- **Tier 2 PyTorch 电路实验**：[`pytorch_replication.py`](./pytorch_replication.py)（Exp A 绝对位置 vs RoPE 平移/谐波混叠诊断；Exp B 4× 扩展下 Naive / PI / NTK / YaRN 零样本与短退火对比；Exp C 64 维频谱可视化）。
- **自动化回归测试**：[`test_t01_003.py`](./test_t01_003.py)（`pytest` 4/4 通过，联合核心库共 42/42）。

```bash
# 运行 T01/003 两层实验并生成 artifacts/
principia run T01/003 --tier all

# 运行本单元回归测试
pytest tracks/T01_circuits/003_rope_and_long_context_extrapolation/test_t01_003.py -v
```

---

## 4. 实测数据与可视化结果（严格对应 [`unit_003_metrics.json`](./artifacts/unit_003_metrics.json)）

### 4.1 Tier 1 数学恒等式与 64 维 4× 频域审计

- **Lab 1（相对位移不变性与范数保持）**：在 4 组不同绝对起点 $(m, m+8)$ 下，内积恒为 `-1.4757637494`，最大相对位移误差 `6.17e-12`，最大 $L_2$ 范数误差 `2.22e-16`。均值余弦对齐度由 `delta=0 (+1.0000)` 衰减至 `delta=8 (+0.7004)`、`delta=128 (+0.2839)`、`delta=512 (+0.1854)`。
- **Lab 2（`d_head=64`, `512 -> 2048`, 4× 频域审计）**：

| 策略 | 高频压缩比（理想 `1.00x`） | 低频最大相位越界比（理想 `<=1.00x`） | 越界低频通道数（共 32 对） |
| :--- | :---: | :---: | :---: |
| `naive` | `1.00x` | `4.00x` | `16` |
| `linear_pi` | **`4.00x`**（局部模糊） | `1.00x` | `0` |
| `ntk` | `1.00x` | `1.96x` | `14` |
| `yarn` | **`1.00x`** | **`1.00x`** | **`0`** |

### 4.2 Exp A：绝对位置 $W_{\text{pos}}$ 崩溃 vs 朴素 RoPE 的 `Delta=26` 傅里叶幽灵峰

在 `L_train = 24`（重复跨度 `offsets ∈ {6..12}`）上训练两个同构两层 2-Head 模型（`d_model=48, d_head=24, base=10000, steps=550, seed=42`），零样本外推至 `L_eval = 56`：

- **分布内基准（`L=24`）**：`Learned Abs W_pos = 78.28%`（`L0 prev1 = 0.350`）；`RoPE = 87.97%`（`L0 prev1 = 0.676`）。
- **纯位置平移（将首段 `s1` 移至未训练区域 `s1 >= 26`，跨度仍为训练分布内的 `6..12`）**：
  - `Learned Abs W_pos` 骤降至 **`7.34%`**（`L0 prev1 = 0.024`，几乎等价于随机基线 `4.17%`），因 `W_pos[24..55]` 从未收到梯度更新。
  - **关键发现**：`Naive RoPE` 同样跌落至 **`14.06%`**（`L0 prev1 = 0.087`），并在跨度扫描上出现明显的**周期性谐波振荡**（`offset=16 -> 4.90%` 崩塌，`offset=22 -> 35.73%` 谐波回升，`offset=28 -> 3.65%` 再次崩塌）。
- **铁证定位（L0 Head 1 相对距离注意力谱）**：
  - 分布内查询位置 `i = 20`：`L0 H1` 在 `Delta = 1` 处形成尖锐峰值 **`0.540`**。
  - 外推查询位置 `i = 50`：`Delta = 1` 权重暴跌至 **`0.086`**，而在未见距离 **`Delta = 26`** 处爆发高达 **`0.556`** 的傅里叶幽灵峰（`Delta ∈ {25, 26, 27}` 合计吞噬 **`79.4%`** 的总注意力质量！）；同期 `Abs W_pos` 在 `i = 50` 退化为均匀白噪声（`Delta = 1` 仅 `0.016`）。

![Exp A: Learned W_pos vs Naive RoPE Fourier Aliasing](./artifacts/fig1_abs_pos_vs_rope_extrapolation.png)

### 4.3 Exp B：4× 上下文扩展（`L=24 -> L=96`）与 Linear PI 的 `Delta=4` 漂移实证

直接复用 Exp A 收敛的 `base=10000` RoPE 权重（分布内 `87.97%`，`L0 Delta=1 = 0.676`，`L0 Delta=4 = 0.0001`），热切换 4 种缩放方案至 `L_ext = 96`（4×），分别测试零样本推理与 80 步等信噪比短退火（`anneal_span=16`, `lr=1.5e-3`）：

| 扩展方案 | 零样本分布内 (`L=24`) | 零样本 `L0 Delta=1 / Delta=4` (`L=24`) | 零样本 4× (`L=96`) | 零样本 4× `L0 Delta=1` | 80 步退火 4× (`L=96`) | 80 步退火分布内 (`L=24`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive RoPE** | `87.97%` | `0.676 / 0.0001` | `11.56%` | `0.220` | `27.66%` | `76.25%` |
| **Linear PI (`1/4x`)** | **`5.39%`** | **`0.214 / 0.1701`**（`1740x` 漂移） | `8.91%` | `0.170` | `25.78%` | `31.25%` |
| **NTK-Aware** | `85.31%` | `0.714 / 0.0001` | `12.42%` | `0.284` | `35.39%` | `78.98%` |
| **YaRN（分段 + 温度）** | `58.44%` | **`0.799 / 0.0001`** | **`26.02%`** | **`0.563`** | **`46.72%`** | `75.23%` |

核心实证结论：
1. **Linear PI 破坏局部电路的直接证据**：将所有通道除以 4 后，原始 `Delta = 1` 的相位被映射到 `Delta = 4`，导致 `L0` 在分布内的 `Delta = 4` 注意力泄漏从 `0.0001` 暴增 **`1,740x`** 至 **`0.1701`**，分布内准确率瞬间从 `87.97%` 崩塌至 `5.39%`。
2. **YaRN 的双重结构优势**：高频不缩放守住了 `L0 Delta=1` 局部电路（`Delta=4` 泄漏保持 `0.0001` 零污染），低频 $1/4$ 插值消除了 `Delta=26` 幽灵峰，叠加温度因子 $\sqrt{1/t} = 0.1\ln(4)+1 \approx 1.139$ 抵消 4× 序列的 Softmax 熵稀释，使零样本 4× 准确率达到 **`26.02%`**（Naive 的 `2.25x`、Linear PI 的 `2.92x`），`L0 Delta=1` 达 **`0.563`**（Naive 的 `2.56x`），80 步退火后以 **`46.72%`** 显著领先所有基线（严格符合理论排序 `YaRN > NTK > Naive > Linear PI`）。

![Exp B: 4x Context Extension Naive vs PI vs NTK vs YaRN](./artifacts/fig2_rope_pi_ntk_yarn_extrapolation.png)

### 4.4 Exp C：工业级 64 维 RoPE 频谱与 YaRN 坡道可视化（`512 -> 2048`）

在标准 `d_head = 64`、`base = 10000`、`512 -> 2048`（4×）配置下，YaRN 精确地将高频通道（`r = 0..3`）维持在 `1.000`，中频过渡带（`r = 4..14`）平滑下降，低频通道（`r = 15..31`）完整落于 `0.250` 插值区；相比之下 Linear PI 全局压平至 `0.250`，而 NTK-Aware 在中低频段（`r = 10..28`）仍显著高于 `0.250`（解释了其 14 个通道残余越界的原因）。

![Exp C: 64-Dim RoPE Wavelength Spectrum and YaRN Ramp](./artifacts/fig3_rope_frequency_spectrum.png)

---

## 5. 偏差记录与 Track `T01` 总结

- 本单元在复现过程中遇到的三个关键反直觉现象（`Abs W_pos` 起点未越界时的部分泄漏、`base=32` 过度压缩导致语义低频通道耗竭、以及长序列退火中随机噪声 Token 稀释梯度 SNR）均已详录于 [`MISTAKES.md`](./MISTAKES.md)。
- 至此，**`T01_circuits`（Transformer 残差流电路与位置机制）三单元全部完成**（`T01/001` QK/OV 路径分解 → `T01/002` 两层归纳头相变 → `T01/003` RoPE 谐波混叠与 YaRN 4× 外推）。下一阶段将进入 **`T02_efficiency/001`**（MHA / GQA / MLA 与推理期矩阵吸收）。
