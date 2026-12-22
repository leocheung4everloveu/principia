# Unit `T04/002` — Bradley–Terry 标注噪声下的 Fisher 信息衰减与 DPO 隐式奖励漂移

> **Track**: `T04_posttraining`（数据引擎、偏好对齐与 RLVR）  
> **Primary Literature**:
> - Bradley & Terry (1952), *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons* (Biometrika)
> - Christiano et al. (NeurIPS 2017) / Ouyang et al. (NeurIPS 2022, InstructGPT) — RLHF 成对偏好奖励建模
> - Rafailov et al. (NeurIPS 2023), *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*
> - Mitchell (2023) / Chowdhury et al. (ICML 2024, cDPO), *Provably Robust DPO: Aligning Language Models with Noisy Feedback*
> - Pal et al. (2024, Smaug / DPOP) / Razin et al. (2024), *Fixing Failure Modes of Preference Optimization* / *Unintentional Unalignment*（似然位移与隐式奖励漂移）

---

## 1. 第一性原理推导（Zero-Skip Derivations）

### 1.1 对称翻转噪声下 Bradley–Terry 模型的 Fisher 信息衰减

在经典 Bradley–Terry（BT）成对偏好模型中，真实奖励差为 $\delta = r(y_w) - r(y_l)$，干净偏好胜率为 $P(y_w \succ y_l \mid \delta) = \sigma(\delta)$。当人类标注员存在对称随机翻转噪声 $\varepsilon \in [0, 0.5)$ 时，观测胜率变为：
$$q_\varepsilon(\delta) = (1 - \varepsilon)\sigma(\delta) + \varepsilon\bigl(1 - \sigma(\delta)\bigr) = \varepsilon + (1 - 2\varepsilon)\sigma(\delta)$$

对其求关于 $\delta$ 的导数得 $\frac{\partial q_\varepsilon}{\partial \delta} = (1 - 2\varepsilon)\sigma(\delta)\bigl(1 - \sigma(\delta)\bigr)$。代入单次伯努利观测的精确 Fisher 信息公式：
$$I_\varepsilon(\delta) = \frac{(\partial q_\varepsilon / \partial \delta)^2}{q_\varepsilon(\delta)\bigl(1 - q_\varepsilon(\delta)\bigr)} = \frac{(1 - 2\varepsilon)^2 \bigl[\sigma(\delta)(1 - \sigma(\delta))\bigr]^2}{q_\varepsilon(\delta)\bigl(1 - q_\varepsilon(\delta)\bigr)}$$

由此直接推出三条核心边界定律：
1. **决策边界处的精确二次坍缩（$\delta = 0$）**：此时 $q_\varepsilon(0) = \frac{1}{2}$，于是
   $$I_\varepsilon(0) = \frac{1}{4}(1 - 2\varepsilon)^2 = (1 - 2\varepsilon)^2\, I_0(0)$$
   由 Cramér–Rao 下界（CRLB），达到同等参数估计方差所需的标注样本倍率精确为 $M(\varepsilon) = (1 - 2\varepsilon)^{-2}$：开放式 RLHF 常见的 **25% 标注分歧**会使有效数据量骤降至 $1/4$（需 **4.00×** 标注量），**35% 分歧**则暴跌至 $9\%$（需 **11.11×** 标注量）。
2. **大间隔易样本衰减更快**：当 $|\delta| > 0$ 时，$q_\varepsilon(1 - q_\varepsilon)$ 被噪声地板 $\varepsilon(1-\varepsilon)$ 托高，而分子仍受 $\sigma(1-\sigma)$ 压制，故 $I_\varepsilon(\delta)/I_0(\delta) < (1 - 2\varepsilon)^2$。
3. **朴素 BT MLE 的系统性压缩偏置（Shrinkage Bias）**：若直接在 $\varepsilon$-噪声标签上最小化标准 $-\log\sigma(\delta)$，平稳点满足 $\sigma(\hat{\delta}_{\text{MLE}}) = q_\varepsilon(\delta^*)$，因此
   $$\hat{\delta}_{\text{MLE}} = \text{logit}\bigl(\varepsilon + (1 - 2\varepsilon)\sigma(\delta^*)\bigr) \in \bigl[\text{logit}(\varepsilon),\; \text{logit}(1 - \varepsilon)\bigr]$$
   即使真实奖励差趋于无穷大，在 $\varepsilon = 0.20$ 下朴素 BT 估计值也会被硬截断在 $\ln 4 \approx 1.386$ 以内；唯有最小化精确噪声信道负对数似然 $-\log q_\varepsilon(\delta)$ 才能无偏恢复真实斜率并逼近 CRLB。

### 1.2 DPO 闭式等价、似然位移（Likelihood Displacement）与 DPOP / cDPO

对 KL 约束 RL 目标 $\max_\pi \mathbb{E}_{y\sim\pi}[r(x,y)] - \beta D_{\text{KL}}(\pi \| \pi_{\text{ref}})$，闭式最优策略为 $\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\exp\bigl(r(x,y)/\beta\bigr)$。反解奖励函数得 $r(x,y) = \beta \log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x)$，代入 BT 差值后配分函数 $\log Z(x)$ 精确相消，得到 DPO 损失（Rafailov et al., 2023）：
$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\bigl(\beta(u_w - u_l)\bigr)\right], \qquad u_w = \log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)},\quad u_l = \log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}$$

- **为何发生似然位移（Likelihood Displacement / Implicit Reward Drift）？**  
  DPO 梯度 $-\beta\sigma(-\Delta)\bigl(\nabla\log\pi_\theta(y_w\mid x) - \nabla\log\pi_\theta(y_l\mid x)\bigr)$ **仅约束差值 $u_w - u_l$，不约束 $u_w$ 本身的符号**。在线性 Softmax 策略下，$\nabla_\theta(\log\pi(y_w) - \log\pi(y_l)) = \phi_w - \phi_l$（配分项 $\mathbb{E}_\pi[\phi]$ 恰好抵消）。若 $y_w$ 与 $y_l$ 共享高相似度前缀（低编辑距离），且存在未受惩罚的 OOD 响应满足 $\phi_{\text{ood}}^\top(\phi_w - \phi_l) > \phi_w^\top(\phi_w - \phi_l)$，则梯度上升会把概率质量大规模挤压到 $y_{\text{ood}}$ 上，导致 **$u_w$ 与 $u_l$ 同时暴跌为负**——成对偏好准确率逼近 100%，但模型实际生成好答案的贪心准确率却崩盘。
- **DPOP 修复（Pal et al., 2024）**：仅当 $u_w < 0$ 时激活非对称铰链惩罚，将有效间隔修正为 $\Delta_{\text{DPOP}} = \beta(u_w - u_l) - \lambda \max(0, -u_w)$，强行锚定 $\log\pi_\theta(y_w\mid x) \ge \log\pi_{\text{ref}}(y_w\mid x)$。
- **cDPO 噪声平滑（Mitchell, 2023; Chowdhury et al., 2024）**：将硬标签替换为软目标 $1 - \varepsilon$：
  $$\mathcal{L}_{\text{cDPO}} = -(1 - \varepsilon)\log\sigma(\Delta) - \varepsilon\log\sigma(-\Delta)$$
  其有限平稳点位于 $\Delta^* = \text{logit}(1 - \varepsilon)$，防止策略为背诵噪声翻转对而无界拉大 KL 散度。

---

## 2. 实验与复现结果（全量实测，零编造）

### 2.1 Tier 1 纯 Python 数值与几何审计（`pure_python_labs.py`）

执行命令：`python3 -m principia.cli run T04/002 --tier 1`（输出固化于 [pure_python_summary.json](file:///home/zhanglin/SoloLab/principia/tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/artifacts/pure_python_summary.json)）：

| 审计项 | 核心实测结果 | 理论对照 |
| :--- | :--- | :--- |
| **Lab 1 — Fisher 衰减恒等式** | $\delta = 0$ 相对 Fisher 与 $(1-2\varepsilon)^2$ 最大误差 **`0.00e+00`**；`eps=0.25` 样本倍率 **`4.00x`**，`eps=0.35` 样本倍率 **`11.11x`** | $\delta = 2.0$ 易样本衰减严格快于 $\delta = 0$；`eps=0.20` 朴素上限 $\ln 4 = 1.3863$ |
| **Lab 2 — 1D BT Monte Carlo (`true=1.50`, `eps=0.25`)** | 朴素 BT 均值 **`0.667`**（严重向下偏置 **`-0.833`**，逼近理论极限 `0.658`）；去卷积 MLE 均值 **`1.563`** | 去卷积 MLE 消除压缩偏置，有限样本方差与 CRLB 比值 `1.354` |
| **Lab 3 — RL=DPO 闭式恒等与 Softmax 位移几何** | 闭式最优策略反解奖励差误差 **`2.22e-16`**；标准 DPO 将 $u_w$ 打压至 **`-2.060`** 且把 **`93.0%`** 概率泄漏给 $y_{\text{ood}}$ | DPOP（$\lambda=1.5$）将 $u_w$ 稳在 **`+0.098`**，$P(y_w)$ 达 `46.6%`，OOD 泄漏压至 `29.4%` |

### 2.2 Tier 2 PyTorch 论文复现实验（`pytorch_replication.py`）

执行命令：`python3 -m principia.cli run T04/002 --tier 2`（结果固化于 [pytorch_summary.json](file:///home/zhanglin/SoloLab/principia/tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/artifacts/pytorch_summary.json)）。

#### Exp A：Bradley–Terry Fisher 衰减与奖励模型斜率崩溃（Break-It #1）

![BT Fisher 衰减与奖励模型噪声对比](./artifacts/fig1_bt_fisher_and_rm_noise.png)

在 12 维特征、1,600 对训练偏好上扫描 $\varepsilon \in \{0\%, 10\%, 20\%, 30\%, 40\%\}$：

| 标注翻转率 $\varepsilon$ | Standard BT 斜率 / RMSE | Noise-Channel Deconv MLE 斜率 / RMSE | cDPO Label-Smoothed 斜率 / RMSE |
| :---: | :---: | :---: | :---: |
| `0%` | `1.005` / `0.055` | `1.005` / `0.055` | `1.005` / `0.055` |
| `20%` | `0.287` / `0.516` | **`1.005` / `0.095`** | `0.151` / `0.613` |
| `30%` | `0.172` / `0.598` | **`0.841` / `0.153`**（RMSE 降 **3.9×**） | `0.064` / `0.675` |
| `40%` | `0.071` / `0.672` | **`1.102` / `0.427`** | `0.014` / `0.712` |

- 实验直观区分了两种常被混淆的噪声处理策略：**精确噪声信道去卷积（Noise-Channel MLE）**恢复无偏奖励尺度，而 **cDPO 标签平滑**主动压缩绝对间隔以抑制过拟合。

#### Exp B：微型因果 Transformer（`MicroPretrainLM`）上的 DPO 似然位移与 DPOP 修复（Break-It #2）

![Micro-LM DPO 似然位移与贪心生成崩溃](./artifacts/fig2_dpo_likelihood_displacement.png)

在共享 5/8 推理前缀的偏好对（基础 SFT 模型保留集贪心精确匹配率 `30.0%`）上运行 120 步 DPO（$\beta = 0.15$）：

| 对齐算法 | Chosen 漂移 $u_w$ (nats) | Rejected 漂移 $u_l$ (nats) | 成对偏好准确率 | **贪心解码精确匹配（EM）** ↑ | 最终策略 KL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard DPO ($\lambda=0$)** | **`-24.926`**（暴跌！） | `-56.675` | `97.5%` | **`0.0%`**（由 `30.0%` 崩盘！） | `4.397` |
| **DPOP ($\lambda=3.0$)** | **`-0.079`**（稳住参考基线） | `-5.890` | `85.0%` | **`52.5%`**（稳步抬升！） | **`0.390`**（降 **11.3×**） |

- **核心现象**：标准 DPO 呈现出 Pal et al. (2024) 报道的典型“高成对准确率（`97.5%`）伴随生成能力归零（`0.0%`）”悖论——因为 $u_w$ 被拖低了 `24.93 nats`，策略将概率质量泄放至无效 token；DPOP 仅通过非对称铰链保护 $u_w$，立刻将 KL 降低 `11.3×` 并让贪心生成准确率持续爬升。

#### Exp C：30% 标注噪声下的 Standard DPO vs cDPO 与 $\beta$ 帕累托前沿（Break-It #3）

![30% 噪声下 DPO vs cDPO 与 Beta 帕累托前沿](./artifacts/fig3_noisy_dpo_cdpo_and_beta.png)

在 30% 随机翻转噪声下扫描 RLHF 典型区间 $\beta \in \{0.05, 0.10, 0.25, 0.50\}$：

| $\beta$ | Standard DPO Clean Acc / KL | cDPO ($\varepsilon=0.30$) Clean Acc / KL | cDPO 带来的 KL 降幅 |
| :---: | :---: | :---: | :---: |
| `0.05` | `66.3%` / `5.924` | `63.7%` / **`3.257`** | **`-45.0%`** |
| `0.10` | `67.5%` / `5.271` | **`65.0%` / `1.611`** | **`-69.4%`** |
| `0.25` | `61.3%` / `2.946` | `58.8%` / **`1.110`** | **`-62.3%`** |
| `0.50` | `62.5%` / `1.590` | `61.3%` / **`0.753`** | **`-52.7%`** |

- **帕累托结论**：在所有 $\beta$ 设置下，cDPO 均将策略 KL 漂移削减 **45%–69%**；在匹配 KL 预算（`KL ≈ 1.60`）处，`cDPO (beta=0.10)` 以 `65.0%` 干净准确率严格优于 `Standard DPO (beta=0.50)` 的 `62.5%`。同时，在 30% 噪声下有效样本已被 Fisher 信息压缩至 `16%`（Lab 1），所有方法的绝对准确率均受限于信息论下界（详见 [MISTAKES.md](./MISTAKES.md)）。

---

## 3. 复现与验证命令

```bash
# 运行 Tier 1 纯 Python 审计与 Tier 2 PyTorch 论文复现
python3 -m principia.cli run T04/002 --tier all

# 运行本单元确定性回归测试
pytest tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/test_t04_002.py -v
```

复用核心库模块：[src/principia/preference.py](../../../src/principia/preference.py)（零依赖 BT/Fisher/DPO 原语）与 [src/principia/dpo.py](../../../src/principia/dpo.py)（PyTorch 序列对数概率与 DPO/cDPO/DPOP 损失）。
