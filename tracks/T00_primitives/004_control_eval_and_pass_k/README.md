# `T00/004`：控制论闭环阻尼、Goodhart 过优化、GRPO 沉默组零梯度与统计评测分辨率

> 导航：[仓库总纲](../../../README.md) · [路线图](../../../ROADMAP.md) · [上一单元 `T00/003`](../003_optimization_bf16_and_roofline/README.md) · [本单元错题本](./MISTAKES.md)

---

## 一、一手论文白盒锚点（Gate 1）

1. **Leo Gao, John Schulman, Jacob Hilton (2023, ICML)**, *Scaling Laws for Reward Model Overoptimization*, `arXiv:2210.10760`（代理奖励过优化倒 U 规律 $R_{\text{gold}}(d) = d(\alpha - \beta \ln d)$ 与 $d_{\text{crash}} / d^* = e$）。
2. **Zhihong Shao et al. (2024, DeepSeek-AI)**, *DeepSeekMath*, `arXiv:2402.03300` & **Zichen Liu et al. (2025)**, *Understanding R1-Zero-Like Training: A Critical Perspective (Dr.GRPO)*（GRPO 组相对优势、沉默组零梯度与标准差归一化引发的难度偏置）。
3. **Edwin B. Wilson (1927)**, *Probable Inference, the Law of Succession, and Statistical Inference*, JASA & **Jacob Cohen (1960)**, *A Coefficient of Agreement for Nominal Scales*, Educational and Psychological Measurement（Wilson 评分区间 vs Wald 边界崩塌、偏态分布下的 Cohen's $\kappa$ 悖论）。
4. **Mark Chen et al. (2021, OpenAI)**, *Evaluating Large Language Models Trained on Code*, `arXiv:2107.03374`（HumanEval 无偏有限样本 `pass@k` 估计器）。
5. **Shunyu Yao et al. (2024)**, *$\tau$-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains*, `arXiv:2406.12045`（`pass^k` 生产稳定性指标与 `pass@k` 的正交鸿沟）。

---

## 二、零跳步数学推导（Gate 2）

### 2.1 开环指数衰减 vs 闭环重试阻尼（及有漏验证器天花板）

设 $T$ 步串行任务的单步裸成功率为 $p \in (0, 1)$：
- **开环存活率**：$P_{\text{open}}(T) = p^T = \exp(T \ln p)$，在 $p = 0.93, T = 50$ 时跌至 **`2.66%`**；
- **零假阳性闭环（每步至多试 $m$ 次）**：$P_{\text{closed}}(T, m) = [1 - (1 - p)^m]^T$，在 $m = 3$ 时跃升至 **`98.30%`**；
- **有漏验证器闭环（Break-It 精确解析解）**：若验证器存在假阳性率 $\epsilon_{\text{FP}} > 0$（假设 $\epsilon_{\text{FN}} = 0$），每次尝试有三种互斥结局：真对并放行（概率 $p$）、错却漏放（概率 $(1-p)\epsilon_{\text{FP}}$，直接锁死错误状态！）、错且打回重试（概率 $q = (1-p)(1-\epsilon_{\text{FP}})$）。由几何级数求和，单步真通过率精确为：
  $$P_{\text{step}}(m) = p \sum_{j=0}^{m-1} q^j = p \cdot \frac{1 - q^m}{1 - q} \xrightarrow{m \to \infty} \frac{p}{p + (1 - p)\epsilon_{\text{FP}}} < 1$$
  即使允许无限次重试，假阳性也会给单步可靠性锁死硬天花板，50 步连乘后依然大幅缩水。

### 2.2 Goodhart 过优化极值与 GRPO 沉默组零梯度

1. **Goodhart 过优化定律**：对 $R_{\text{gold}}(d) = d(\alpha - \beta \ln d)$（$d = \sqrt{D_{\text{KL}}(\pi_\theta \| \pi_0)}$）求一阶导数 $\alpha - \beta - \beta \ln d = 0$：
   $$d^* = e^{\alpha/\beta - 1}, \qquad d_{\text{crash}} = e^{\alpha/\beta} \implies \frac{d_{\text{crash}}}{d^*} \equiv e \approx 2.718$$
   在 KL 根距标尺上，越过真实峰值后把优化压力拉大不到 3 倍，真实效用就会彻底归零转负。
2. **GRPO 组相对优势与沉默组**：对同一问题采样 $G$ 条轨迹获得二元奖励 $r_i \in \{0, 1\}$，均值 $\mu_G = k/G$，标准差 $\sigma_G = \sqrt{\mu_G(1 - \mu_G)}$：
   $$A_i^{\text{GRPO}} = \frac{r_i - \mu_G}{\sigma_G + \epsilon}$$
   - 当 $k = 0$（全错）或 $k = G$（全对）时，$r_i - \mu_G \equiv 0 \implies A_i \equiv 0$（**沉默组零梯度**，白烧整组算力）；
   - 当 $G = 8$ 且 $k = 1$ 时，正确轨迹的 GRPO 优势高达 $(1 - 1/8)/\sqrt{(1/8)(7/8)} = \sqrt{7} \approx \mathbf{2.646}$，而均衡组 $k = 4$ 仅为 **`1.000`**；Dr.GRPO 去掉分母 $\sigma_G$ 后，二者分别为 `0.875` 与 `0.500`，消除了极值组的非线性梯度放大。

### 2.3 Wald 边界崩塌、Wilson 区间与无偏 `pass@k`（Jensen 不等式）

1. **Wald vs Wilson**：当真实通过率 $p = 0.95, n = 20$ 时，抽到全对 $K = 20$ 的概率高达 $0.95^{20} = \mathbf{35.85\%}$；此时 Wald 区间 $\hat{p} \pm 1.96\sqrt{\hat{p}(1-\hat{p})/n}$ 坍塌为零宽度 `[100%, 100%]`，直接漏掉真值 `95%`，使标称 95% 的区间实际覆盖率暴跌至 **`~64.6%`**。Wilson 评分区间通过把中心向 `0.5` 收缩并保留 $z^2/(4n^2)$ 项，把覆盖率拉回 **`~92.2%`**。
2. **无偏 `pass@k` vs 朴素插件 Jensen 负偏**：记 $\hat{p} = c / N$，函数 $g(p) = 1 - (1 - p)^k$ 二阶导数 $g''(p) = -k(k-1)(1-p)^{k-2} < 0$（严格凹函数）。由 Jensen 不等式：
   $$\mathbb{E}\bigl[1 - (1 - \hat{p})^k\bigr] < 1 - (1 - \mathbb{E}[\hat{p}])^k = \operatorname{pass@}k$$
   因此朴素插件估计器必然**系统性低估**，必须采用 Chen et al. (2021) 超几何无偏估计器 $\widehat{\operatorname{pass@}k} = 1 - \binom{N-c}{k}/\binom{N}{k}$。

---

## 三、双层实战与实测结果（Gate 3, 4, 5）

运行命令（Python 3.8.10, PyTorch 2.4.1, `seed=42`）：
```bash
python3 tracks/T00_primitives/004_control_eval_and_pass_k/pure_python_labs.py
python3 tracks/T00_primitives/004_control_eval_and_pass_k/pytorch_replication.py
pytest -v
```

### 3.1 Tier 1 纯 Python 零依赖实验摘要（0.14 秒）
- **Lab 1（开环 vs 闭环 + Break-It #1 有漏验证器）**：$p = 0.93, T = 50$ 时，开环仅 **`2.66%`**；零假阳性闭环（$m=3$）飙至 **`98.30%`**；一旦验证器有 `5%` 假阳性漏放，即便扩至 $m=5$ 次重试，50 步存活率也跌落至 **`82.87%`**。`PaymentFSM` 确定性拦截了越级状态跳转与超额审批。
- **Lab 2（Break-It #2：Wald 覆盖率崩塌 & 偏态 $\kappa$ 悖论）**：
  - $p = 0.95, n = 20$ 下 10,000 次蒙特卡洛：**Wald 真实覆盖率仅 `64.58%`**（`35.08%` 坍塌为零宽度区间），**Wilson 达 `92.22%`**；
  - 偏态裁判原始一致率 $P_o = \mathbf{85.0\%}$ 时，随机巧合基线高达 $P_e = 81.2\%$，**Cohen $\kappa$ 仅 `0.202`**；改用原子二元 Rubric 校准后 $\kappa$ 跃升至 **`0.889`**。
- **Lab 3（`pass@5` 无偏 vs Jensen 负偏 + `pass@k`/`pass^k` 鸿沟）**：
  - $p = 0.25, N = 10, k = 5$（真值 `0.7627`）：Chen et al. 无偏估计器均值 **`0.7638`（偏差 `+0.0011`）**，朴素插件估计均值仅 **`0.6864`（系统负偏 `-0.0763`）**；
  - 单次 $p = 80\%$ 时，`pass@3 = 99.20%` vs `pass^3 = 51.20%`（**`48.00 pp`** 鸿沟），`pass@5 = 99.97%` vs `pass^5 = 32.77%`（**`67.20 pp`** 鸿沟）。

---

### 3.2 Tier 2 · Exp A：Goodhart 过优化倒 U 曲线实测（PyTorch 策略梯度）

512 动作、64 维特征空间，初始策略 $\pi_0$ 下代理奖励与真实黄金奖励高度正相关（$r = \mathbf{0.795}$），但存在 `< 0.8%`（4/512）的尾端盲区漏洞动作：

| 阶段 | 优化压力 $d = \sqrt{D_{\text{KL}}}$ | 代理奖励 $\mathbb{E}[R_{\text{proxy}}]$ | 真实黄金奖励 $\mathbb{E}[R_{\text{gold}}]$ |
| :--- | :---: | :---: | :---: |
| 初始策略 $\pi_0$（Step 0） | `0.000` | `0.000` | `0.000` |
| **最佳早停峰值（Step 92）** | **`1.150`** | `+1.65` | **`+1.009`（最高峰）** |
| **过优化终局（Step 320）** | **`2.392`** | **`+3.665`（持续飙升！）** | **`-2.160`（彻底崩盘转负！）** |

拟合 Gao et al. 函数形式 $R_{\text{gold}}(d) = d(\alpha - \beta \ln d)$ 得 $R^2 = \mathbf{0.9230}$（关于拟合曲线在 $d < 1$ 处的系统左偏机制，见 [MISTAKES.md](./MISTAKES.md) 诚实解剖）。

![Goodhart Overoptimization](artifacts/fig1_goodhart_overoptimization.png)

---

### 3.3 Tier 2 · Exp B：GRPO 沉默组零梯度与 ZPD 动态课程（相同 Rollout 预算）

100 题混合题库（40 极易 + 40 极难 + 20 ZPD，$G=8$，固定 140 批总算力）：

| 调度策略 | 沉默组（严格零梯度）占比 | 终局 ZPD 题目平均准确率（初始 `24.8%`） |
| :--- | :---: | :---: |
| **Uniform Static GRPO** | **`78.0%`**（近 4/5 算力产生零梯度！） | `29.91%`（几乎原地踏步） |
| **Dynamic ZPD Curriculum GRPO** | **`10.5%`** | **`56.06%`**（同等总 Rollout 预算提速超 `6×`） |

![GRPO Silent Groups and ZPD](artifacts/fig2_grpo_silent_groups_and_zpd.png)

---

### 3.4 Tier 2 · Exp C：评测功效（非配对 z 检验 vs 配对 McNemar）与 `pass@k` / `pass^k` 分叉

在共享同一套评测集上检出真实 `+3 pp` 提升（`70% → 73%`，2000 次蒙特卡洛）：

| 评测题量 $n$ | 非配对双样本 Z 检验功效 | **配对 McNemar 检验功效** | 工程判读 |
| :---: | :---: | :---: | :--- |
| **`100`** | `0.1%` | `19.6%` | 哪怕配对检验也检不出 `+3 pp`，小榜单噪音主导 |
| **`500`** | **`1.5%`** | **`74.0%`** | 配对检验把有效信噪比拉高近 `50×` |
| **`1000`** | `13.0%` | **`95.7%`** | 稳定检出 `+3 pp` 改动的实操甜点区 |
| **`2000`** | `62.1%` | **`99.9%`** | 非配对检验即使到 2000 题仍未达 80% 功效！ |

![Eval Power and Pass Gap](artifacts/fig3_eval_power_and_pass_gap.png)

---

## 四、踩坑与认知修正

本单元实战过程中撞破了 **2 个极具统计深度的坑**（含：第一版 `Exp A` 里仅 `1.5%` 极端离群点把 Pearson 相关从 `+0.88` 一脚踹成 `-0.571`，以及 Gao et al. 对数公式在 $d \to 0^+$ 处斜率发散导致实测峰值与拟合峰值错位），全部详录在 [**MISTAKES.md**](./MISTAKES.md)。
