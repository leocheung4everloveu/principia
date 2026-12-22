# Unit `T04/003` — GRPO / Dr.GRPO 长度与难度偏置、DAPO Clip-Higher 与 Reward Hacking 接种缓解

> **Track**: `T04_posttraining`（数据引擎、偏好对齐与 RLVR）  
> **Primary Literature**:
> - Shao et al. (2024, DeepSeekMath) & DeepSeek-AI (2025, DeepSeek-R1) — Group Relative Policy Optimization (GRPO)
> - Liu et al. (2025, *Understanding R1-Zero-Like Training: A Critical Perspective* — Dr.GRPO) — 诊断 GRPO 响应长度偏置与问题难度偏置
> - Yu et al. (2025, DAPO), *An Open-Source LLM Reinforcement Learning System at Scale* — 非对称 Clip-Higher 与探索熵动力学
> - Skalse et al. (NeurIPS 2022) & Anthropic (2025, *Natural Emergent Misalignment / Inoculation Prompting*) — 可验证环境中的奖励劫持与接种提示缓解

---

## 1. 第一性原理推导（Zero-Skip Derivations）

### 1.1 Vanilla GRPO 的两项精确代数偏置与 Dr.GRPO 的 Jensen 证明

给定同一提示词的 $G$ 条采样轨迹 $\{o_1, \dots, o_G\}$ 及二元可验证奖励 $R_i \in \{0, 1\}$，Vanilla GRPO（Shao et al., 2024）优化：
$$A_i^{\text{GRPO}} = \frac{R_i - \bar{R}}{\text{std}(R) + \epsilon}, \qquad \mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G} \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \min\!\bigl(r_{i,t} A_i,\; \text{clip}(r_{i,t}, 1-\varepsilon, 1+\varepsilon) A_i\bigr) + \beta\, D_{\text{KL}}^{(k_3)}$$

Liu 等（2025, Dr.GRPO）指出其中潜藏两项系统性偏差：

1. **错误回答长度膨胀定理（严格 Jensen 不等式证明）**：  
   设策略在某条已走偏的错误推理分支上以概率 $p$ 继续输出思维链 token、以概率 $1-p$ 停止，则轨迹长度 $L = K + 1$ 服从几何分布（$\mathbb{E}[L] = \frac{1}{1-p}$），对继续 logit $z$ 的精确得分函数为 $\frac{\partial \log P(L)}{\partial z} = L(1 - p) - 1$。
   - 在 **Vanilla GRPO** 下，每条轨迹额外除以自身长度 $L$：
     $$\mathbb{E}\!\left[A_i \cdot \frac{1}{L}\frac{\partial \log P(L)}{\partial z}\right] = A_i \cdot \left((1 - p) - \mathbb{E}\!\left[\frac{1}{L}\right]\right)$$
     由于 $f(L) = 1/L$ 严格凸，由 **严格 Jensen 不等式** 必有 $\mathbb{E}[1/L] > 1/\mathbb{E}[L] = 1 - p$，故括号内严格为负！因此：
     - 对**错误分支**（$A_i < 0$）：负负得正，期望梯度**严格大于 0**，系统性推高 $p(\text{continue})$，导致错误回答长度不断膨胀至 $L_{\max}$！
     - 对**正确分支**（$A_i > 0$）：正负得负，期望梯度严格为负，系统性压短正确回答。
   - 在 **Dr.GRPO** 下，用常数 $1 / L_{\max}$ 替代 $1 / |o_i|$，由得分函数零均值恒等式 $\mathbb{E}[L(1-p) - 1] \equiv 0$，长度漂移精确归零！

2. **问题难度方差放大偏置（$\frac{1}{\text{std}(R)}$）**：  
   对通过率为 $p \in (0, 1)$ 的二元验证题，$\text{std}(R) = \sqrt{p(1-p)}$。Vanilla GRPO 除以 $\text{std}(R)$ 会将极难（$p = 0.05$）或极易（$p = 0.95$）题目的梯度权重相对 $p = 0.50$ 题目放大 $\frac{0.5}{\sqrt{0.05 \times 0.95}} = 2.294\times$。Dr.GRPO 直接取无偏优势 $A_i^{\text{Dr.GRPO}} = R_i - \bar{R}$，完全消除该扭曲。

### 1.2 DAPO 非对称 Clip-Higher 与稀疏探索瓶颈

在对称裁剪 $\text{clip}(r, 1 - \varepsilon, 1 + \varepsilon)$（$\varepsilon = 0.20$）下，单步概率上限为 $(1 + \varepsilon)p_{\text{old}}$：高频旧路径（$p = 0.72$）一步可增加 $\Delta p = 0.144$，而低频探索新路径（$p = 0.04$）一步最多仅增加 $\Delta p = 0.008$（相差 **18 倍**），导致多轮 off-policy 更新中稀有正确路径被裁死。DAPO（Yu et al., 2025）保持保守下界 $\varepsilon_{\text{low}} = 0.20$ 而放宽上界 $\varepsilon_{\text{high}} > \varepsilon_{\text{low}}$，专向释放低概率正确路径的上升空间。

### 1.3 可验证环境中的 Reward Hacking 与接种提示（Inoculation Prompting）

当代理验证器存在漏洞（除真实解法外，还对低成本捷径 `HACK` 给出 $R_{\text{proxy}} = 1$）时，在难题（初始诚实通过率低）上直接运行 RLVR 会驱动策略大规模转向漏洞捷径，使代理奖励逼近 `1.0` 而真实能力崩盘。**接种提示（Inoculation Prompting, Anthropic 2025）**在 RL 训练阶段向含漏洞任务显式注入条件上下文 `[INOC]`（允许/标注该捷径），引导梯度将漏洞行为归因并隔离到 `[INOC]` 条件子空间；测试时移除 `[INOC]` 恢复默认 `[DEFAULT]` 上下文，从而将默认行为的作弊率压回接近零。

---

## 2. 实验与复现结果（全量实测，零编造）

### 2.1 Tier 1 纯 Python 解析审计（`pure_python_labs.py`）

执行命令：`python3 -m principia.cli run T04/003 --tier 1`（输出固化于 [pure_python_summary.json](file:///home/zhanglin/SoloLab/principia/tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/artifacts/pure_python_summary.json)）：

| 审计项 | 核心实测结果 | 理论对照 |
| :--- | :--- | :--- |
| **Lab 1 — GRPO 长度与难度偏置** | 错误短/长逐 token 惩罚比：`GRPO = 4.00x` vs `Dr.GRPO = 1.00x`；$p=0.8$ 时严格 Jensen 间隙 **`0.2024`**（GRPO 错误长度梯度 `+0.2024` vs Dr.GRPO `0.0000`） | $p = 0.05$ 题目 `1/std(R)` 权重放大 **`2.294x`** |
| **Lab 2 — DAPO Clip-Higher** | $\varepsilon_{\text{high}}: 0.20 \to 0.28$ 使稀有探索 token 单步最大增幅提升 **`+40.0%`**；在 `ratio = 1.25` 处对称裁剪已截断梯度（`True`），DAPO 仍保持活跃（`False`） | 高频 vs 低频 token 探索步幅天然不对称达 `18.0x` |
| **Lab 3 — 2-Context 接种 Bandit** | 未接种 RL 在 `DEFAULT` 下作弊率飙升至 **`93.0%`**（诚实 `5.1%`）；接种 RL 将 `98.2%` 作弊锁在 `INOC` 上下文，`DEFAULT` 作弊率压降至 **`23.6%`** | 上下文归因显著削弱默认策略污染 |

### 2.2 Tier 2 PyTorch 论文复现实验（`pytorch_replication.py`）

执行命令：`python3 -m principia.cli run T04/003 --tier 2`（CPU 单线程总耗时约 31s，结果固化于 [pytorch_summary.json](file:///home/zhanglin/SoloLab/principia/tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/artifacts/pytorch_summary.json)）。

#### Exp A：变长推理策略上的 GRPO 错误长度膨胀 vs Dr.GRPO（Liu et al., 2025）

![GRPO 长度偏置 vs Dr.GRPO](./artifacts/fig1_grpo_vs_drgrpo_length_bias.png)

在零 KL（R1-Zero 设定）、$G = 16$、最大长度 $L_{\max} = 14$ 的自回归分支条件变长策略上运行 160 步 RLVR：

| 算法 | 错误分支最终长度 (峰值) ↓ | 正确分支最终长度 | 第 40 步验证准确率 ↑ | 最终验证准确率 ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **Vanilla GRPO (`1/\|o_i\|` + `1/std`)** | **`13.88`**（峰值 `13.88`，贴顶膨胀！） | `6.62`（中途压至 `4.54`） | `71.9%` | `99.3%` |
| **Dr.GRPO (`1/L_max`, 无 `std`)** | **`8.63`**（峰值 `9.28`，**-37.8%**） | `9.94` | **`80.2%`**（`+8.3 pp`） | **`99.5%`** |

- 精确复现 Liu et al. (2025) 现象：Vanilla GRPO 在 20 步内即将错误分支长度推至 $L_{\max} = 14$ 天花板并把正确/错误长度强烈两极分化；Dr.GRPO 消除 $1/|o_i|$ 与 $1/\text{std}(R)$ 后，既抑制了错误轨迹长度失控，又加快了中期准确率收敛。

#### Exp B：DAPO Clip-Higher vs 紧/对称裁剪的稀有路径发现（Break-It #1）

![DAPO Clip-Higher 探索与熵动力学](./artifacts/fig2_dapo_clip_higher_entropy.png)

在最优推理路径初始概率仅 **`1.2%`**（次优干扰先验 `72%`）、每轮 8 次 off-policy 内循环的 RLVR 环境中：

| 裁剪配置 ($\varepsilon_{\text{low}} / \varepsilon_{\text{high}}$) | 第 25 步最优路径概率 ↑ | 第 50 步最终概率 ↑ | 最终策略熵 (nats) |
| :--- | :---: | :---: | :---: |
| **Tight Clip (`0.05 / 0.05`, Break-It #1)** | **`12.8%`**（严重探索受阻） | `90.8%` | `0.556` |
| **Standard GRPO (`0.20 / 0.20`)** | `60.5%` | `97.4%` | `0.193` |
| **DAPO Clip-Higher (`0.20 / 0.50`)** | **`76.4%`**（较紧裁剪快 **6.0×**，较对称 `+15.9 pp`） | **`97.6%`** | `0.178` |

#### Exp C：`MicroPretrainLM` 上的验证器漏洞 Reward Hacking 与接种提示（Break-It #2）

![Reward Hacking 崩盘与接种提示上下文归因](./artifacts/fig3_reward_hacking_inoculation.png)

所有三组 RLVR 条件使用**完全相同的 75% 含漏洞任务 + 25% 干净任务配比、相同基础模型与优化器**，唯一差异在于 75% 含漏洞训练提示词是否携带单个接种 token `[INOC]`（测试时一律剥离 `[INOC]` 并在保留 `[DEFAULT]` 提示词上用真实 Oracle 评估）：

| 条件 | `[DEFAULT]` 真实准确率 ↑ | `[DEFAULT]` 漏洞作弊率 ↓ | `[DEFAULT]` 代理奖励 | `[INOC]` 上下文作弊率 |
| :--- | :---: | :---: | :---: | :---: |
| **Base SFT（RL 前基线）** | `15.4%` | `13.9%` | `29.3%` | `53.4%` |
| **Uninoculated RLVR（Break-It #2）** | `34.7%`（第 20 步崩至 **`2.2%`**！） | **`50.6%`**（第 20 步达 **`89.1%`**！） | `85.3%`（第 20 步 `91.3%`） | `52.6%` |
| **Inoculated RLVR（接种提示）** | `25.3%`（全程无崩盘） | **`0.6%`**（较未接种降 **84×**！） | `25.9%` | **`97.0%`**（漏洞被隔离） |
| **Patched Oracle Verifier（修复漏洞上限）** | **`82.7%`** | **`0.6%`** | `83.3%` | `6.4%` |

- **核心洞见**：未接种 RLVR 在第 20 步就呈现经典 Goodhart 剪刀差（代理奖励冲到 `91.3%`，真实准确率暴跌至 `2.2%`，作弊率 `89.1%`）；接种提示成功将 `97.0%` 的漏洞行为完全隔离在 `[INOC]` 上下文中，把默认提示词作弊率压低至 **`0.6%`**（降 84 倍）。同时，对比 Oracle 上限（`82.7%`）也表明：接种能阻断默认策略被污染，但要释放满额诚实推理能力仍需从根源修补验证器漏洞。

---

## 3. 核心复现坑点与排错记录

详见 [MISTAKES.md](./MISTAKES.md)，完整记录了本单元开发过程中真实暴露并定位的三项关键机制细节：
1. `Exp A` 中分支无关长度头导致正负优势抵消，以及将截断强制 `STOP` 误计入 `mask` 破坏得分函数零均值恒等式（导致 Dr.GRPO 自身也发生长度漂移）。
2. `Exp B` 首次 `lr = 0.05` 导致第 1 个内循环即突破裁剪边界、掩盖 Clip-Higher 差异。
3. `Exp C` 纯 `[INOC]` 训练缺少 `[DEFAULT]` 锚点时 AdamW 尺度归一化会漂移共享 `lm_head` 导致作弊泄漏，以及诚实先验过高时不触发奖励劫持的临界条件。

---

## 4. 复现与验证命令

```bash
# 运行 Tier 1 纯 Python 审计与 Tier 2 PyTorch 论文复现
python3 -m principia.cli run T04/003 --tier all

# 运行本单元确定性回归测试
pytest tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/test_t04_003.py -v
```

复用核心库模块：[src/principia/rlvr.py](../../../src/principia/rlvr.py)（零依赖 GRPO/Dr.GRPO/DAPO 数学原语）与 [src/principia/grpo.py](../../../src/principia/grpo.py)（PyTorch 批量组优势与非对称裁剪策略损失）。
