# `T02/002` — 稀疏 MoE 路由崩塌、无辅助损失动态偏置均衡与 Router Z-Loss

> **单元定位**：`T02_efficiency` 第二章。聚焦前沿大模型的**计算稀疏化（Sparse Mixture-of-Experts）**核心难题——“富者愈富”路由崩塌（Routing Collapse）、辅助均衡损失与主任务之间的梯度冲突，以及路由器 Logit 指数漂移引发的数值溢出。从零实现支持共享专家、Switch 辅助损失、DeepSeek-V3 无辅助损失动态偏置与 ST-MoE Router Z-Loss 的稀疏专家层，并在受控多域基准上完整复现 **Aux-Free 帕累托支配（Pareto Dominance）** 与 **Z-Loss 稳态边界**。

---

## 1. 一手文献锚点（Primary Sources）

1. **Shazeer et al. (ICLR 2017)**, *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*, arXiv:1701.06538（Top-$K$ 稀疏门控与专家负载均衡挑战）。
2. **Fedus et al. (JMLR 2022)**, *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*, arXiv:2101.03961（Eqs. 4–6：可微负载均衡辅助损失 $\mathcal{L}_{\text{aux}}$ 与容量因子 Token 丢弃）。
3. **Zoph et al. (2022)**, *ST-MoE: Designing Stable and Transferable Sparse Expert Models*, arXiv:2202.08906（Sec. 3.3，Eq. 5：Router Z-Loss $\mathcal{L}_z$ 抑制门控 Logit 漂移与 FP16/BF16 溢出）。
4. **Wang et al. / DeepSeek-AI (2024)**, *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*, arXiv:2408.15664 & *DeepSeek-V3 Technical Report*, arXiv:2412.19437（Sec. 2.1.2，Eqs. 12–16：Sigmoid 路由 + 仅参与 Top-$K$ 选择而不污染门控权重的动态偏置 $b_i$）。

---

## 2. 零跳步数学推导

### 2.1 Switch 辅助均衡损失与梯度干涉机制

设路由专家数为 $N$，批内共 $T$ 个 Token、每个 Token 路由至 Top-$K$ 专家。记专家 $i$ 接收到的实际派遣占比为 $f_i = \frac{1}{TK}\sum_t \mathbf{1}[i \in \text{TopK}(t)]$，平均路由概率为 $P_i = \frac{1}{T}\sum_t p_{t,i}$。Switch 辅助损失定义为（Fedus et al., 2022, Eq. 4）：
$$\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i P_i$$
由 Cauchy–Schwarz 不等式，在 $\sum_i f_i = \sum_i P_i = 1$ 下，当 $f_i = P_i = 1/N$ 时 $N\sum_i f_i P_i$ 取得精确下界 **`1.0`**；当全部流量塌缩至单一专家时达到上界 **`N`**。

**为何 $\mathcal{L}_{\text{aux}}$ 会损害主任务质量？**
考虑一个包含 $80\%$ 域 A、$20\%$ 域 B 的偏斜小批（$N=2$）：主任务梯度 $\nabla_z \mathcal{L}_{\text{task}}$ 要求提高 $z_0$ 以将域 A 正确路由给专家 0；但 $\mathcal{L}_{\text{aux}} = 2(f_0 P_0 + f_1 P_1)$ 对 $z_0$ 的梯度为：
$$\frac{\partial \mathcal{L}_{\text{aux}}}{\partial z_0} = 2(f_0 - f_1) P_0(1 - P_0) > 0$$
与 $\nabla_z \mathcal{L}_{\text{task}}$ 形成**精确反平行冲突（余弦相似度 `-1.0000`）**！增大 $\alpha$ 虽能消除负载不均，却必然以梯度干涉为代价推高验证损失。

### 2.2 DeepSeek-V3 无辅助损失动态偏置均衡（Auxiliary-Loss-Free）

为彻底切断均衡控制与任务梯度之间的耦合，DeepSeek-V3 将偏置项 $b_i$ 严格限定在**不可微的 Top-$K$ 选择阶段**，而**门控权重仍由无偏亲和度 $s_{t,i} = \sigma(z_{t,i})$ 计算**：
$$\mathcal{T}_t = \text{TopK}_i\!\big(s_{t,i} + b_i\big), \qquad g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}} \quad (i \in \mathcal{T}_t)$$
每步优化器更新完成后，在 `no_grad` 下按负载误差符号迭代更新 $b_i$：
$$e_i = \bar{c} - c_i, \qquad b_i \leftarrow b_i + \gamma \cdot \text{sign}(e_i)$$
由于 $\partial \mathcal{L}_{\text{aux}} / \partial W_{\text{router}} \equiv 0$，路由器参数只接收纯净的主任务梯度，而动态偏置通过负反馈闭环自动消除超载专家的越界负载。

### 2.3 ST-MoE Router Z-Loss 与指数溢出边界

Softmax 具有平移不变性 $z \mapsto z + c$，在长周期预训练或无权重衰减下，路由器 Logit 均值与幅值会持续漂移。由于 IEEE-754 FP16 最大有限数为 `65504`，当 $|z| > \ln(65504) \approx 11.09$ 时 `exp(z)` 直接上溢；即便在 BF16 中，过大 Logit 差值也会令次优概率下溢至机器零导致梯度消失。ST-MoE 引入二次对数配分惩罚（Zoph et al., 2022, Eq. 5）：
$$\mathcal{L}_z = \frac{\beta}{T}\sum_{t=1}^{T}\left(\log \sum_{j=1}^{N} e^{z_{t,j}}\right)^2, \qquad \frac{\partial \mathcal{L}_z}{\partial z_{t,j}} = \frac{2\beta}{T}\,\text{LSE}(z_t)\,p_{t,j}$$
形成指向原点的二次回复力，将 Logit 牢牢约束在安全数值域内。

---

## 3. 代码复现与验证入口

- **核心库模块**：[`src/principia/moe.py`](../../../src/principia/moe.py)（`MoeConfig`、`SwiGLUExpert`、`SparseMoELayer`、`compute_capacity_drop_rate`）。
- **Tier 1 纯 Python 验算**：[`pure_python_labs.py`](./pure_python_labs.py)（Lab 1 富者愈富崩塌仿真与 Switch 精确上下界；Lab 2 梯度冲突余弦 `-1.0` 与 FP16/BF16 Logit 漂移数值审计）。
- **Tier 2 PyTorch 复现**：[`pytorch_replication.py`](./pytorch_replication.py)（Exp A 4 路受控对比；Exp B Switch $\alpha$ 扫描 vs Aux-Free 帕累托前沿与专家直方图；Exp C Router Z-Loss 稳态实验）。
- **自动化回归测试**：[`test_t02_002.py`](./test_t02_002.py)（`pytest` 4/4 通过，耗时仅 `17.3s`）。

```bash
# 运行 T02/002 两层实验并生成 artifacts/
principia run T02/002 --tier all

# 运行本单元回归测试
pytest tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/test_t02_002.py -v
```

---

## 4. 实测数据与可视化结果（严格对应 [`unit_002_metrics.json`](./artifacts/unit_002_metrics.json)）

### 4.1 Tier 1 动力学与梯度冲突审计

- **Lab 1（8 专家正反馈崩塌）**：均匀负载下 Switch $\mathcal{L}_{\text{aux}} = 1.000000$，单专家塌缩极限 $= 8.000000$；仅 2% 初始微扰经 40 轮正反馈即完全崩塌至单一专家（`max_share = 100.00%`, `MaxVio = 7.00x`, `dead = 7/8`, `CF=1.25` 丢弃率 `84.38%`）。
- **Lab 2（梯度冲突与浮点溢出）**：偏斜小批下 Switch 辅助损失与主任务梯度余弦为 **`-1.0000`**（严格对抗），而 Aux-Free 梯度干涉严格为 **`0.0000`**；`FP16` 指数上溢阈值为 `|z| > 11.09`，BF16 下 Logit 漂移至 `(25, 5)` 后次优概率从 `0.2148` 下溢至 `2.07e-09`，而 $\beta=0.01$ 的 Z-Loss 在 $z=25$ 处提供高达 `0.5000` 的二次回复梯度。

### 4.2 Exp A：4 路同口径受控对比（8 路由专家，Top-2，Sigmoid，Zipf=0.55）

| 策略 | 验证 MSE 损失（越低越好） | `MaxVio`（越低越好） | 负载变异系数 `CV` | `CF=1.25` Token 丢弃率 |
| :--- | :---: | :---: | :---: | :---: |
| **Unbalanced (No Balance)** | `0.0127` | **`1.63`**（严重过载） | `0.65` | **`17.29%`** |
| **Switch Aux (`alpha=0.02`)** | `0.0148` | `0.15` | `0.10` | `0.00%` |
| **Switch Aux (`alpha=0.60`)** | **`0.0177`**（明显劣化） | `0.10` | `0.09` | `0.00%` |
| **DeepSeek Aux-Free (`gamma=0.02`)** | **`0.0137`** | **`0.14`** | `0.11` | **`0.00%`** |

在严格一致的 Sigmoid 架构下，Unbalanced 触发 `MaxVio = 1.63` 与 **`17.29%`** 的硬件容量丢弃；Switch Aux 在压低 `MaxVio` 的同时令 MSE 恶化至 `0.0148 -> 0.0177`；而 **DeepSeek Aux-Free 同时达成 `0.00%` 丢弃率与优于全部 Switch 变体的验证 MSE (`0.0137`)**。

![Exp A: Routing Collapse vs Switch Aux-Loss vs DeepSeek Aux-Free](./artifacts/fig1_moe_routing_collapse_vs_balancing.png)

### 4.3 Exp B：质量–均衡帕累托前沿与 8 专家负载分布

全量扫描 Switch $\alpha \in \{0.0, 0.005, 0.02, 0.10, 0.40, 1.00\}$ 与 Aux-Free $\gamma \in \{0.005, 0.01, 0.02\}$：
- 当 $\alpha$ 从 `0.005` 增至 `1.00`，Switch 的验证 MSE 沿帕累托权衡曲线持续攀升（`0.0142 -> 0.0159 -> 0.0150 -> 0.0168 -> 0.0237`，相对无约束基线恶化 **`+74.3%`**）。
- **Aux-Free 严格支配帕累托前沿**：`gamma = 0.005` 同时取得 **`MSE = 0.0142`** 与 **`MaxVio = 0.07`**（`0.00%` 丢弃），全面落于所有零丢弃 Switch 数据点的左下方。右图直方图直观展示 Unbalanced 下 `E7` 暴涨至 `~635` 次（超 `256` 均值 `2.48×`），而 Aux-Free 令全部 8 个专家紧密围绕 `256` 均衡线。

![Exp B: Switch Aux-Loss Pareto Frontier vs Aux-Free Dominance](./artifacts/fig2_aux_loss_pareto_vs_aux_free.png)

### 4.4 Exp C：ST-MoE Router Z-Loss 抑制 Logit 爆炸与 FP16 溢出

在无输入 LayerNorm 钳制的残差流增长场景（`input_scale=2.8, lr=3e-2, wd=0`）下运行 300 步：

| `z_loss_beta` | 终态 `max \|z\|` | 均值 $\text{LSE}(z)^2$ | FP16 溢出占比 (`\|z\| > 11.09`) | 验证 MSE 损失 |
| :---: | :---: | :---: | :---: | :---: |
| `0.0`（无 Z-Loss） | **`16.15`**（峰值 `18.3`） | **`54.55`** | **`0.73%`** | `0.1819` |
| `1e-3` | `13.16` | `5.94`（降 `9.2×`） | `0.09%` | **`0.1820`**（零精度损失） |
| **`1e-2`** | **`8.35`** | **`2.20`**（降 **`24.8×`**） | **`0.00%`** | `0.1918` |

![Exp C: ST-MoE Router Z-Loss Stability](./artifacts/fig3_router_zloss_stability.png)

---

## 5. 偏差记录与局限

本单元在复现中发现的三项关键细节（含 Softmax vs Sigmoid 混比造成的非同口径假象、Sigmoid 亲和度与加性动态偏置 $b_i$ 之间的几何协同、以及输入 LayerNorm 掩盖路由器 Logit 漂移的排查）均已记录于 [`MISTAKES.md`](./MISTAKES.md)。
