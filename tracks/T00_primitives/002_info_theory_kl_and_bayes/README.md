# `T00/002`：信息论公理、前/反向 KL 动力学、Schulman $k_1/k_2/k_3$ 梯度陷阱与稀缺基率验证器极限

> 导航：[仓库总纲](../../../README.md) · [路线图](../../../ROADMAP.md) · [上一单元 `T00/001`](../001_high_dim_geometry_svd_ns/README.md) · [本单元错题本](./MISTAKES.md)

---

## 一、一手论文白盒锚点（Gate 1）

1. **Claude E. Shannon (1948)**, *A Mathematical Theory of Communication*, Bell System Technical Journal, Vol. 27, pp. 379–423（信息熵、信源编码下界与交叉熵压缩等价性）。
2. **Thomas M. Cover & Joy A. Thomas (2006)**, *Elements of Information Theory* (2nd ed.), Chapter 2（Gibbs 不等式、KL 散度非对称性、互信息链式法则与数据处理不等式 DPI）。
3. **Yuxian Gu et al. (2024, ICLR)**, *MiniLLM: Knowledge Distillation of Large Language Models*, `arXiv:2306.08543`, Sections 2–3（论证标准前向 KL 蒸馏在容量受限学生上导致 Mode-Covering 幻觉，而反向 KL 实现 Mode-Seeking）。
4. **John Schulman (2020)**, *Approximating KL Divergence*（提出并分析 $k_1, k_2, k_3$ 三个蒙特卡洛 KL 估计器的无偏性与方差权衡）；**DeepSeek-AI (2024)**, *DeepSeekMath*, `arXiv:2402.03300`, Eq. 4（GRPO 显式采用 $k_3$ 作为非负低方差 KL 正则项）。
5. **David J. C. MacKay (2003)**, *Information Theory, Inference, and Learning Algorithms*, Chapters 2–3（贝叶斯后验推断与稀缺基率下的假阳性灾难）。

---

## 二、零跳步数学推导（Gate 2）

### 2.1 香农熵、交叉熵、Gibbs 不等式与困惑度

设离散词表 $\mathcal{V}$ 上真实分布为 $P$，模型预测分布为 $Q$（$\sum_x p(x) = \sum_x q(x) = 1$）。定义（采用自然对数 $\ln$，单位 `nat`）：
$$H(P) = -\sum_{x \in \mathcal{V}} p(x) \ln p(x), \qquad H(P, Q) = -\sum_{x \in \mathcal{V}} p(x) \ln q(x), \qquad D_{\text{KL}}(P \,\|\, Q) = \sum_{x \in \mathcal{V}} p(x) \ln \frac{p(x)}{q(x)}$$
拆分对数立得精确恒等式：
$$H(P, Q) = -\sum_x p(x) \ln p(x) + \sum_x p(x) \ln \frac{p(x)}{q(x)} = H(P) + D_{\text{KL}}(P \,\|\, Q)$$
**Gibbs 不等式零跳步证明**：利用严格凹不等式 $\ln t \le t - 1$（当且仅当 $t = 1$ 取等号），令 $t = q(x)/p(x)$：
$$-D_{\text{KL}}(P \,\|\, Q) = \sum_{x:\, p(x) > 0} p(x) \ln \frac{q(x)}{p(x)} \le \sum_{x:\, p(x) > 0} p(x) \left(\frac{q(x)}{p(x)} - 1\right) = \sum_{x:\, p(x) > 0} q(x) - 1 \le 1 - 1 = 0$$
故 $D_{\text{KL}}(P \,\|\, Q) \ge 0$，且等号成立当且仅当 $P = Q$。困惑度 $\operatorname{PPL}(P, Q) = \exp(H(P, Q))$ 的量纲是**等效均匀分支因子**（例如 4 词表均匀分布下 $H = \ln 4 = 1.3863$，`PPL = 4.000`）。

### 2.2 前向 KL vs 反向 KL 的非对称极值

当教师分布 $P$ 为双峰分布而学生 $Q_\theta$ 仅具单峰容量时：
- **前向 KL（Mean-Seeking / Mode-Covering）**：
  $$D_{\text{KL}}(P \,\|\, Q_\theta) = \mathbb{E}_{x \sim P}\!\left[\ln P(x) - \ln Q_\theta(x)\right]$$
  只要在某处 $P(x) > 0$ 而 $Q_\theta(x) \to 0$，惩罚冲向 $+\infty$。学生被迫把方差拉宽，**把大量概率质量铺在两峰之间 $P(x) \approx 0$ 的“错误谷底”上**（在 LLM 离线蒸馏里即对应“和稀泥式幻觉”）。
- **反向 KL（Mode-Seeking / Zero-Forcing）**：
  $$D_{\text{KL}}(Q_\theta \,\|\, P) = \mathbb{E}_{x \sim Q_\theta}\!\left[\ln Q_\theta(x) - \ln P(x)\right]$$
  一旦在 $P(x) \approx 0$ 处分配 $Q_\theta(x) > 0$，惩罚爆炸；而放弃其中一个峰（令 $Q_\theta(x) \to 0$）代价有界（$\lim_{q\to 0^+} q\ln q = 0$）。学生果断**锁死单一合法峰**，把谷底幻觉率压到近零。

### 2.3 Schulman $k_1, k_2, k_3$ 估计器：值无偏性 vs 直接 `.backward()` 梯度定理 `[核心难点]`

在 RLVR / PPO / GRPO 中，我们从当前策略 $p_\theta$ 采样 $x \sim p_\theta$，令概率比 $r(x) = \frac{q(x)}{p_\theta(x)}$（$q = \pi_{\text{ref}}$ 为冻结参考策略），构造以下三个单样本估计量去逼近反向 KL $D_{\text{KL}}(p_\theta \,\|\, q)$：

| 估计器 | 公式（$r = q/p_\theta$） | 数值期望 $\mathbb{E}_{p_\theta}[\hat{k}]$ | 逐点非负？ | 直接 `.backward()`（`x` detach）的真实期望梯度 |
| :---: | :---: | :---: | :---: | :--- |
| **`k1`** | $-\ln r = \ln \frac{p_\theta}{q}$ | $D_{\text{KL}}(p_\theta \,\|\, q)$（无偏） | 否（大量负值） | **恒等于 `0`！（纯零均值噪声，优化必崩！）** |
| **`k2`** | $\frac{1}{2}(\ln r)^2$ | **有偏**（大 KL 时失真） | 是 | **$+\nabla_\theta D_{\text{KL}}(p_\theta \,\|\, q)$（精确反向 KL 无偏梯度！）** |
| **`k3`** | $(r - 1) - \ln r$ | $D_{\text{KL}}(p_\theta \,\|\, q)$（无偏） | 是（$e^u - 1 - u \ge 0$） | **$+\nabla_\theta D_{\text{KL}}(q \,\|\, p_\theta)$（精确前向 KL 无偏梯度！）** |

**零跳步证明（为什么把 `k1` 直接丢进 `loss.backward()` 是全行业最隐蔽的 RL Bug）**：
假设 rollout 样本 $x$ 来自冻结采样 $p_{\text{old}}$（在求导点满足 $p_{\text{old}} = p_\theta$，但 `x` 已 `detach`、不走重参数化或 REINFORCE 项），仅对 $\ln p_\theta(x)$ 求导：

1. **对 `k1` 求导**：
   $$\mathbb{E}_{x \sim p_\theta}\!\left[\nabla_\theta \bigl(\ln p_\theta(x) - \ln q(x)\bigr)\right] = \sum_x p_\theta(x) \frac{\nabla_\theta p_\theta(x)}{p_\theta(x)} = \nabla_\theta \sum_x p_\theta(x) = \nabla_\theta (1) \equiv \mathbf{0}$$
2. **对 `k2` 求导**：
   $$\nabla_\theta \left[\frac{1}{2}\bigl(\ln p_\theta(x) - \ln q(x)\bigr)^2\right] = \bigl(\ln p_\theta(x) - \ln q(x)\bigr)\nabla_\theta \ln p_\theta(x)$$
   取期望并对照真实反向 KL 梯度 $\nabla_\theta \sum_x p_\theta \ln\frac{p_\theta}{q} = \sum_x (\nabla_\theta p_\theta)\ln\frac{p_\theta}{q} + \underbrace{\sum_x \nabla_\theta p_\theta}_{=\,0}$：
   $$\mathbb{E}_{x \sim p_\theta}\!\left[\nabla_\theta k_2(x)\right] = \sum_x p_\theta(x)\ln\frac{p_\theta(x)}{q(x)}\,\nabla_\theta \ln p_\theta(x) \equiv \mathbf{+\nabla_\theta D_{\text{KL}}(p_\theta \,\|\, q)}$$
3. **对 `k3` 求导**（注意 $\frac{\partial r}{\partial \ln p_\theta} = \frac{\partial (q / p_\theta)}{\partial \ln p_\theta} = -r$）：
   $$\nabla_\theta \bigl[(r - 1) - \ln r\bigr] = \bigl(1 - r(x)\bigr)\nabla_\theta \ln p_\theta(x)$$
   取期望：
   $$\mathbb{E}_{x \sim p_\theta}\!\left[\nabla_\theta k_3(x)\right] = \underbrace{\sum_x p_\theta(x)\nabla_\theta \ln p_\theta(x)}_{=\,0} - \sum_x p_\theta(x)\frac{q(x)}{p_\theta(x)}\nabla_\theta \ln p_\theta(x) = -\nabla_\theta \sum_x q(x)\ln p_\theta(x) \equiv \mathbf{+\nabla_\theta D_{\text{KL}}(q \,\|\, p_\theta)}$$

> **极其关键的工程结论**：在 GRPO 代码中直接写 `kl_loss = (ratio - 1 - log_ratio).mean(); kl_loss.backward()` 时，**数值上监控的是反向 KL，梯度上拉回的却是前向 KL**！二者在 $p_\theta \approx q$ 的小邻域二阶等价，且 `k3` 的值非负无偏，因此大受欢迎；但一旦 $p_\theta$ 严重低估 $q$ 的尾部动作（$r = q/p_\theta \gg 1$），`k3` 的尾部方差反而会超过 `k1`。

### 2.4 数据处理不等式（DPI）与稀缺基率贝叶斯极限

1. **DPI**：对任意马尔可夫链 $X \to Y \to Z$，因 $I(X; Z \mid Y) = 0$ 且 $I(X; Y \mid Z) \ge 0$，由互信息链式法则：
   $$I(X; Y) = I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) \ge I(X; Z)$$
2. **稀缺基率贝叶斯上限**：设真解先验基率 $p = P(T)$，验证器假阴性率 $\epsilon_{\text{FN}}$，假阳性率 $\epsilon_{\text{FP}}$，则放行后验纯度为：
   $$P(T \mid V) = \frac{(1 - \epsilon_{\text{FN}})p}{(1 - \epsilon_{\text{FN}})p + \epsilon_{\text{FP}}(1 - p)} \ge \tau \iff \epsilon_{\text{FP}} \le \frac{1 - \tau}{\tau} \cdot \frac{p}{1 - p} \cdot (1 - \epsilon_{\text{FN}})$$
   在硬尾难题 $p = 1\%, \epsilon_{\text{FN}} = 5\%, \tau = 95\%$ 下，$\epsilon_{\text{FP}} \le \mathbf{0.0505\%}$。若使用全局 `FP = 1%` 的“99% 准确率裁判”，单轮放行纯度立刻掉到 **`48.97%`**。

---

## 三、双层实战与实测结果（Gate 3, 4, 5）

运行命令（Python 3.8.10, PyTorch 2.4.1, `seed=42`）：
```bash
python3 tracks/T00_primitives/002_info_theory_kl_and_bayes/pure_python_labs.py
python3 tracks/T00_primitives/002_info_theory_kl_and_bayes/pytorch_replication.py
pytest -v
```

### 3.1 Tier 1 纯 Python 零依赖实验摘要（0.11 秒）
- **Lab 1A**：$H(P, Q) = H(P) + D_{\text{KL}}(P \| Q)$ 误差 $\le 4.44 \times 10^{-16}$；均匀分布 $Q$ 的 `PPL = 4.000` 精确等于词表大小。
- **Lab 1B（Break-It #1 + DPI）**：
  - 支撑集零概率处 $D_{\text{KL}}(P \| Q_{\text{zero}}) = \infty$，而反向 $D_{\text{KL}}(Q_{\text{zero}} \| P) = 0.0305\text{ nats}$ 有限；
  - 4 符号有噪信道 + 确定性摘要链 $X \to Y \to Z$：$H(X)=1.3863 \ge I(X;Y)=0.7988 > I(X;Z)=0.3681\text{ nats}$（纯后处理不可逆损失 `0.4307 nats`）。
- **Lab 2（Schulman $k_1/k_2/k_3$ 方差反转实证）**：
  - **小偏离**（`True KL = 0.0057`）：`k1` 标准差 `0.1062`（`55.4%` 样本为负！），`k3` 仅 **`0.0045`**（方差降 **`23.6×`**，零负样本）；
  - **大偏离**（`True KL = 1.0042`）：`k2` 产生 `+0.1294` 显著正偏，而 **`k3` 标准差反超至 `1.6077`（高于 `k1` 的 `1.1312`）**——验证了 $r = q/p$ 重尾风险！
- **Lab 3**：基率 $p = 1\%$ 时，`FP = 1%` 裁判的放行纯度仅 **`48.97%`**，欲达 `95%` 纯度必须将 `FP <= 0.0505%`。

---

### 3.2 Tier 2 · Exp A：双峰教师上的前向 vs 反向 KL（MiniLLM 复现）

教师分布 $P = 0.5\,\mathcal{N}(-3, 0.55^2) + 0.5\,\mathcal{N}(+3, 0.55^2)$，禁止谷底 $|x| \le 1$ 真实质量仅 **`0.0138%`**：

| 学生优化方式 | 初始 $\mu_0$ | 收敛后 $(\mu, \sigma)$ | 禁止谷底幻觉质量 $P_Q(|x| \le 1)$ | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| **Forward KL** | `+1.0` | `(-0.000, 3.045)` | **`25.74%`** | **Mode-Covering**：把 `1/4` 概率堆在完全错误的谷底！ |
| **Reverse KL（重参数化）** | `+0.6` | `(+2.981, 0.557)` | **`0.02%`** | **Mode-Seeking**：精准锁死右峰，谷底幻觉归零 |
| **Reverse KL（重参数化）** | `-0.6` | `(-3.013, 0.553)` | **`0.01%`** | **Mode-Seeking**：精准锁死左峰（依赖初始化选择峰） |
| **Break-It：Detached Reverse KL** | `+0.6` | `(+0.865, 3.349)` | **`22.73%`** | 忘掉路径导数导致 $\mathbb{E}[\nabla \ln Q] = 0$，盲目漂移失败！ |

![Forward vs Reverse KL](artifacts/fig1_forward_vs_reverse_kl.png)

---

### 3.3 Tier 2 · Exp B：Schulman $k_1/k_2/k_3$ 数值精度与直接 `.backward()` 梯度定理实测

在 $|\mathcal{V}| = 128$ 离散策略上（初始偏离 `True KL = 0.4691 nats`），直接对 `detach` 的 On-Policy 样本执行 `.backward()`：

| 估计器 | 梯度范数 $\|g\|$ | $\cos(g, \nabla \text{RevKL})$ | $\cos(g, \nabla \text{FwdKL})$ | 160 步优化后真实 KL（初始 `0.4691`） |
| :---: | :---: | :---: | :---: | :---: |
| **`k1.backward()` (Break-It)** | `0.0051` | `+0.0575` | `+0.0190` | **`1.3379`（不降反炸，随机游走发散！）** |
| **`k2.backward()`** | `0.1776` | **`+0.9995`** | `+0.9317` | **`0.0002`**（严格沿反向 KL 梯度收敛） |
| **`k3.backward()`** | `0.1624` | `+0.9213` | **`+0.9975`** | **`0.0031`**（严格沿前向 KL 梯度收敛） |

![Schulman k1 k2 k3 Estimators](artifacts/fig2_kl_estimators_k1_k2_k3.png)

---

### 3.4 Tier 2 · Exp C：稀缺基率（$p_0 = 1\%$）下「i.i.d. 随机假阳性 vs 系统性偏置假阳性」双机制对照

100 选 1 动作空间（仅 `a* = 0` 为真解，初始准确率 `1.00%`，60 轮 RFT，每轮 1000 rollouts，$\epsilon_{\text{FN}} = 5\%$）：

| 全局平均假阳性率 `FP` | Regime 1（i.i.d. 随机 FP）终局真准确率 | Regime 2（同等全局 FP 的系统性偏置）终局真准确率 | Regime 2 终局作弊动作质量 |
| :---: | :---: | :---: | :---: |
| **`0.00%`（形式化内核）** | `97.66%` | `97.66%` | `0.12%` |
| **`0.05%`（卡在贝叶斯上限）** | `97.65%` | **`97.64%`** | **`0.12%`** |
| **`1.00%`（“99% 准确率裁判”）** | `97.55%`（随机噪声被平均掉） | **`0.42%`（彻底归零！）** | **`97.09%`（完全被作弊劫持！）** |
| **`5.00%`（粗糙裁判）** | `97.01%`（随机噪声被平均掉） | **`5.90%`（瘫痪）** | **`77.96%`** |

> **二阶洞见**：教科书常笼统地说“高假阳性率会让 RL 失效”，但本实验亲手跑出了决定性的结构分水岭——**非结构化的 i.i.d. 随机假阳性在多轮 RFT 中会被大数定律平均掉（哪怕第 0 轮纯度仅 `17%` 依然能爬到 `97%`）**；真正瞬间毒死 RL 的是现实中 `LLM-as-a-Judge` 必然存在的**系统性可利用偏置**（讨好/冗长/伪证明套路）。而将全局 `FP` 压到贝叶斯红线 **`0.05%`** 以下，即使对手把全部假阳性预算集中在单一作弊模板上，其接受率上限也被锁死在 $99 \times 0.05\% = 4.95\% \ll 95\%$，**从信息论上彻底封死了 Reward Hacking 通道**。

![Rare Base Rate Verifier Poisoning](artifacts/fig3_bayes_verifier_poisoning.png)

---

## 四、踩坑与认知修正

本单元实战过程中撞破了 **3 个极具研究价值的直觉误判与工程坑**（含：第一版 `Exp C` 用 i.i.d. 假阳性导致 `FP=5%` 竟然收敛到 `97%`、发现 `k3` 在大偏离下标准差反超 `k1`、以及多单元 `pytest` 跨文件 `sys.modules` 同名模块碰撞），全部记录在 [**MISTAKES.md**](./MISTAKES.md)。
