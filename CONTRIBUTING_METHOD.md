# The Principia Research Method（六条论文级复现硬门禁）

`principia` 不是速成教程，也不是二手概念搬运站。它是一套**不限篇数、绝不跳步、以真实实验与报错为核心驱动**的大模型底层原理长期研究记录。

本仓库内每一个**原子研究单元（Atomic Research Unit, ARU）**——无论多小，哪怕只研究一个归一化因子或一个 KL 估计器——在标记为 `[Done]` 前，都必须同时通过以下 **6 条硬门禁**：

---

## Gate 1 · Primary Paper Anchor（一手论文白盒锚定）
- 必须显式列出精确的一手文献：作者、年份、arXiv/DOI、具体章节与公式编号。
- 严格区分：
  - `[Paper-Verified]`：来自公开一手论文/开源实现且已亲手核验；
  - `[Empirical-Local]`：在本仓库当前硬件与微缩规模上亲手跑出的实测结论；
  - `[Hypothesis / Open]`：尚未被一手论文或实验证实的合理推演，禁止包装成既定事实。
- 涉及闭源模型（如 Claude）的设计思路时，只以 Anthropic 公开论文、系统卡与行业对应白盒论文为锚点，绝不臆造未公开参数。

## Gate 2 · Zero-Skip Mathematical Derivation（零跳步数学推导）
- 关键公式必须逐行展开，明确每一步的**变量维度、量纲、隐含独立性假设与边界条件**。
- 禁用“易得”“同理可证”“显然”跳过关键变形。

## Gate 3 · Dual-Layer From-Scratch Code（双层从零手写代码）
1. **Tier 1 (`pure_python_labs.py`)**：仅用 Python 标准库实现核心数学机制，彻底消除黑盒库遮挡，保证任何笔记本 1 秒可跑。
2. **Tier 2 (`pytorch_replication.py`)**：使用基础 PyTorch 张量与自动微分从零复现论文核心实验，**禁止用高层黑盒训练封装（如 `Trainer`、`trl`）掩盖底层梯度、数值与状态机细节**。

## Gate 4 · Intentional Failure / Break-It Lab（先搞崩，再修好）
- 每个单元必须至少设计并运行 **1 组主动破坏假设的失败实验**：
  - 例：去掉 Newton–Schulz 的 Frobenius 归一化看矩阵 3 步发散到 `NaN`；
  - 例：让高维特征相关联，看秩-1 方向消融如何引发主任务能力塌方；
  - 例：去掉 $1/\sqrt{d_k}$ 看 Softmax 梯度窒息；
  - 例：给 RLVR 验证器留漏洞，亲眼复现 Reward Hacking。
- **只有亲手复现了一个机制的死法，才算真正理解它为何存在。**

## Gate 5 · Controlled Ablation & Quantitative Artifacts（受控消融与实测落盘）
- 固定随机种子，给出 Baseline vs 论文机制的定量对比表。
- 实验脚本自动导出机器可读指标（`artifacts/*.json`）与实测曲线图（`artifacts/*.png`），文档中引用的每一个实测数字都必须来自真实运行输出，严禁拍脑袋编数。

## Gate 6 · Honest Mistake & Falsification Log（错题本与证伪日志）
- 每个单元必须配套独立的 `MISTAKES.md`，诚实记录：
  - 复刻过程中写错的数学公式、维度 Bug、精度坑；
  - 实测结果与直觉/教科书说法不一致的地方（例如 Muon 5 步迭代奇异值并不严格收敛到 `1.0`）；
  - 微缩实验的局限性与尚未验证的开放问题。
- **错了才是最值钱的信号。** 把每一次踩坑留下来，才是真正的复利。
