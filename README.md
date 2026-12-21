# principia

> **智能时代的《自然哲学的数学原理》：从第一性原理与一手论文出发，零跳步复刻前沿大模型的底层法则。**
> *Philosophiæ Naturalis Principia Machinarum — First-principles, zero-skip paper replications of frontier LLMs, complete with break-it failure labs and honest mistake logs.*

---

## 为什么建这个仓库？

市面上不缺“10 分钟看懂大模型”的科普，也不缺调两个高层 API 就能跑起来的 Demo。
缺的是**不跳步、敢把系统故意搞崩、把每一次踩坑和证伪都摊在阳光下的长期硬核实战日志**。

`principia` 是一个**不限篇数的长期第一性原理研究仓库**，目标是以 Anthropic（Claude 体系）公开的奠基论文及全球前沿白盒论文为坐标系，从最底层的线性代数、信息论、浮点物理与 Transformer 电路一路向上，亲手把现代大模型的每一条定律推导、从零手写、故意测崩并实验验真。

### 六条论文级复现铁律（详见 [CONTRIBUTING_METHOD.md](./CONTRIBUTING_METHOD.md)）
1. **一手论文白盒锚定**：每个单元精确锚定原论文章节/公式，绝不臆造闭源黑盒参数。
2. **零跳步数学推导**：写清维度、量纲、假设与失效边界，禁用“易得”“显然”。
3. **双层从零手写**：`pure_python_labs.py`（零依赖直觉验证）+ `pytorch_replication.py`（从零实现核心机制，禁用高层黑盒封装）。
4. **先搞崩，再修好（Break-It Lab）**：每个机制必配至少 1 组刻意破坏假设的失败实验。
5. **实测落盘**：所有数字与图表均由本仓库脚本固定种子实时生成，配套 `pytest` 自动化验证。
6. **错题本一等公民（`MISTAKES.md`）**：如实记录复刻中的 Bug、直觉误判与小规模复现的局限——**错了我们才能成长**。

---

## 当前已完成单元（持续生长，详见 [ROADMAP.md](./ROADMAP.md)）

| Track / Unit | 主题 | 核心一手论文锚点 | 双层代码 | 实测图 & 错题本 |
| :--- | :--- | :--- | :---: | :---: |
| [`T00/001`](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/README.md) | **高维空间几何、Toy Superposition、Newton–Schulz 正交化与秩-1 方向消融** | Vershynin (2018); Elhage et al. (2022, Anthropic); Jordan (2024, Muon); Arditi et al. (2024) | [Pure Py](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/pure_python_labs.py) · [PyTorch](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/MISTAKES.md) |
| [`T00/002`](./tracks/T00_primitives/002_info_theory_kl_and_bayes/README.md) | **信息论公理、前/反向 KL 动力学、Schulman $k_1/k_2/k_3$ 梯度陷阱与稀缺基率验证器极限** | Shannon (1948); Cover & Thomas (2006); Schulman (2020); Gu et al. (2024, MiniLLM); DeepSeekMath (2024) | [Pure Py](./tracks/T00_primitives/002_info_theory_kl_and_bayes/pure_python_labs.py) · [PyTorch](./tracks/T00_primitives/002_info_theory_kl_and_bayes/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/002_info_theory_kl_and_bayes/MISTAKES.md) |
| [`T00/003`](./tracks/T00_primitives/003_optimization_bf16_and_roofline/README.md) | **优化器旋转几何（AdamW vs Muon）、IEEE-754 `BF16` 浮点物理与本机硅片 Roofline 实测** | Boyd & Vandenberghe (2004); Loshchilov & Hutter (2019); Jordan (2024, Muon); Goldberg (1991); Williams et al. (2009) | [Pure Py](./tracks/T00_primitives/003_optimization_bf16_and_roofline/pure_python_labs.py) · [PyTorch](./tracks/T00_primitives/003_optimization_bf16_and_roofline/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/003_optimization_bf16_and_roofline/MISTAKES.md) |
| [`T00/004`](./tracks/T00_primitives/004_control_eval_and_pass_k/README.md) | **控制论闭环阻尼、Goodhart 过优化、GRPO 沉默组零梯度与统计评测分辨率** | Gao et al. (2023); Shao et al. (2024, GRPO); Liu et al. (2025, Dr.GRPO); Chen et al. (2021); Yao et al. (2024, $\tau$-bench) | [Pure Py](./tracks/T00_primitives/004_control_eval_and_pass_k/pure_python_labs.py) · [PyTorch](./tracks/T00_primitives/004_control_eval_and_pass_k/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/004_control_eval_and_pass_k/MISTAKES.md) |

---

## 快速上手（Quickstart）

```bash
# 1. 零依赖运行 Tier 1 纯 Python 实验室（任意 Python 3.8+ 环境，无需 GPU）
python3 tracks/T00_primitives/001_high_dim_geometry_svd_ns/pure_python_labs.py

# 2. 运行 Tier 2 PyTorch 论文级复现并生成实测曲线图（需要 torch / numpy / matplotlib）
python3 tracks/T00_primitives/001_high_dim_geometry_svd_ns/pytorch_replication.py

# 3. 运行全仓自动化验证测试
pytest
```

---

## 目录哲学

```text
principia/
├── CONTRIBUTING_METHOD.md   # 六条论文级复现门禁
├── ROADMAP.md               # 8 条开放研究主线（T00–T07，不限篇数）
├── research_logs/           # 跨单元实证档案与实验报告模板
└── tracks/
    └── T00_primitives/
        └── 001_high_dim_geometry_svd_ns/
            ├── README.md              # 零跳步推导 + 论文锚点 + 实测分析
            ├── pure_python_labs.py    # Tier 1：零依赖数理验证 + Break-It 实验
            ├── pytorch_replication.py # Tier 2：PyTorch 从零论文复现 + 自动绘图
            ├── MISTAKES.md            # 错题本与认知修正日志
            ├── test_unit_001.py       # 确定性 pytest 校验
            └── artifacts/             # 自动生成的实测 JSON 与 PNG 曲线
```
