# Principia

[English](./README.md) | 简体中文

**Principia** 是一个面向前沿大语言模型底层机制的开源数值工具库与可复现论文实验套件。

项目由两层耦合资产构成：
1. **可安装核心库（`src/principia/`）**：提供经过单元测试验证的通用数值与评测原语，覆盖谱正交化（Muon）、信息论与 Schulman `k1`/`k2`/`k3` 估计器、位级 `bfloat16` 舍入与 Roofline 计算器、零依赖数据引擎原语（字节级 BPE、MinHash LSH、BM25 与 RRF）、以及统计评测工具（Wilson 区间、Cohen $\kappa$、无偏 `pass@k`、配对 McNemar 检验）。
2. **模块化论文复现单元（`tracks/`）**：按 8 条开放研究主线（`T00`–`T07`，不限篇数）推进，严格锚定公开一手文献，覆盖优化几何、信息论、硬件浮点物理、Transformer 残差流电路、后训练 RLVR、机制可解释性、推理服务与对抗安全。每个单元均包含零依赖标准库验算、从零 PyTorch 复现、假设破坏对照实验、序列化实测数据与复现偏差记录。

---

## 安装与使用

核心包与 Tier 1 数值验算仅依赖 Python 标准库（`>= 3.8`）；PyTorch 与 Matplotlib 作为可选依赖支持 Tier 2 复现与绘图。

```bash
# 安装核心库与 CLI（零外部依赖）
pip install -e .

# 安装完整复现、绘图与测试依赖
pip install -e ".[all]"
```

### CLI 命令

```bash
# 查看所有已完成复现单元
principia list

# 运行指定单元（可选 Tier 1 / Tier 2 / 全部）
principia run T00/001 --tier 1
principia run T00/002 --tier all

# 运行全仓自动化验收测试（核心库 + 全部复现 Track）
principia verify
```

---

## 已完成单元（完整路线见 [ROADMAP.md](./ROADMAP.md)）

| 单元 | 主题 | 主要一手文献 | 代码 | 偏差与局限记录 |
| :--- | :--- | :--- | :--- | :--- |
| [`T00/001`](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/README.md) | 高维测度集中、玩具叠加态、Newton–Schulz 谱正交化与秩-1 消融 | Vershynin (2018); Elhage et al. (2022); Jordan (2024); Arditi et al. (2024) | [Tier 1](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/pure_python_labs.py) · [Tier 2](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/001_high_dim_geometry_svd_ns/MISTAKES.md) |
| [`T00/002`](./tracks/T00_primitives/002_info_theory_kl_and_bayes/README.md) | 前/反向 KL 动力学、Schulman `k1`/`k2`/`k3` 梯度定理与稀缺基率验证器边界 | Shannon (1948); Cover & Thomas (2006); Schulman (2020); Gu et al. (2024); Shao et al. (2024) | [Tier 1](./tracks/T00_primitives/002_info_theory_kl_and_bayes/pure_python_labs.py) · [Tier 2](./tracks/T00_primitives/002_info_theory_kl_and_bayes/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/002_info_theory_kl_and_bayes/MISTAKES.md) |
| [`T00/003`](./tracks/T00_primitives/003_optimization_bf16_and_roofline/README.md) | 优化器旋转几何（AdamW vs Muon）、`bfloat16` 浮点物理与本机 Roofline 实测 | Boyd & Vandenberghe (2004); Loshchilov & Hutter (2019); Jordan (2024); Goldberg (1991); Williams et al. (2009) | [Tier 1](./tracks/T00_primitives/003_optimization_bf16_and_roofline/pure_python_labs.py) · [Tier 2](./tracks/T00_primitives/003_optimization_bf16_and_roofline/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/003_optimization_bf16_and_roofline/MISTAKES.md) |
| [`T00/004`](./tracks/T00_primitives/004_control_eval_and_pass_k/README.md) | 闭环控制阻尼、Goodhart 过优化、GRPO 沉默组零梯度、Wilson 区间与 McNemar 功效 | Gao et al. (2023); Shao et al. (2024); Liu et al. (2025); Chen et al. (2021); Yao et al. (2024) | [Tier 1](./tracks/T00_primitives/004_control_eval_and_pass_k/pure_python_labs.py) · [Tier 2](./tracks/T00_primitives/004_control_eval_and_pass_k/pytorch_replication.py) | [MISTAKES.md](./tracks/T00_primitives/004_control_eval_and_pass_k/MISTAKES.md) |
| [`T01/001`](./tracks/T01_circuits/001_attention_scaling_and_qk_ov/README.md) | 注意力 $1/\sqrt{d_k}$ 缩放稳恒、1-Layer 残差流路径展开与纯权重 OV 复制电路 | Vaswani et al. (2017); Elhage et al. (2021) | [Tier 1](./tracks/T01_circuits/001_attention_scaling_and_qk_ov/pure_python_labs.py) · [Tier 2](./tracks/T01_circuits/001_attention_scaling_and_qk_ov/pytorch_replication.py) | [MISTAKES.md](./tracks/T01_circuits/001_attention_scaling_and_qk_ov/MISTAKES.md) |
| [`T01/002`](./tracks/T01_circuits/002_induction_heads_phase_transition/README.md) | 两层归纳头相变突跃、K-Composition 因果链、L1 冗余备份与绝对位置外推边界 | Olsson et al. (2022); Elhage et al. (2021) | [Tier 1](./tracks/T01_circuits/002_induction_heads_phase_transition/pure_python_labs.py) · [Tier 2](./tracks/T01_circuits/002_induction_heads_phase_transition/pytorch_replication.py) | [MISTAKES.md](./tracks/T01_circuits/002_induction_heads_phase_transition/MISTAKES.md) |
| [`T01/003`](./tracks/T01_circuits/003_rope_and_long_context_extrapolation/README.md) | 旋转位置编码（RoPE）、L0 傅里叶谐波幽灵混叠与 4× 频段外推（PI / NTK / YaRN） | Su et al. (2021); Chen et al. (2023); Peng et al. (2024); Barbero et al. (2024) | [Tier 1](./tracks/T01_circuits/003_rope_and_long_context_extrapolation/pure_python_labs.py) · [Tier 2](./tracks/T01_circuits/003_rope_and_long_context_extrapolation/pytorch_replication.py) | [MISTAKES.md](./tracks/T01_circuits/003_rope_and_long_context_extrapolation/MISTAKES.md) |
| [`T02/001`](./tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/README.md) | MHA / GQA / MQA / MLA 与解耦 RoPE 推理期矩阵吸收、MQAR 帕累托前沿及长上下文解码压测 | Vaswani et al. (2017); Shazeer (2019); Ainslie et al. (2023); DeepSeek-AI (2024) | [Tier 1](./tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/pure_python_labs.py) · [Tier 2](./tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/pytorch_replication.py) | [MISTAKES.md](./tracks/T02_efficiency/001_mha_gqa_mla_matrix_absorption/MISTAKES.md) |
| [`T02/002`](./tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/README.md) | 稀疏 MoE 路由崩塌、Switch 辅助损失梯度干涉 vs DeepSeek-V3 无辅助损失动态偏置与 Router Z-Loss | Shazeer et al. (2017); Fedus et al. (2022); Zoph et al. (2022); DeepSeek-AI (2024) | [Tier 1](./tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/pure_python_labs.py) · [Tier 2](./tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/pytorch_replication.py) | [MISTAKES.md](./tracks/T02_efficiency/002_moe_aux_free_routing_and_zloss/MISTAKES.md) |
| [`T02/003`](./tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/README.md) | Gated DeltaNet 分块并行 WY、动态键覆写、固定状态容量墙与 3:1 混合注意力 | Katharopoulos et al. (2020); Schlag et al. (2021); Yang et al. (2024, 2025); Jelassi et al. (2024) | [Tier 1](./tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/pure_python_labs.py) · [Tier 2](./tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/pytorch_replication.py) | [MISTAKES.md](./tracks/T02_efficiency/003_deltanet_and_hybrid_capacity_wall/MISTAKES.md) |
| [`T03/001`](./tracks/T03_optimization/001_chinchilla_isoflop_and_mup/README.md) | Chinchilla IsoFLOP 计算最优缩放律与 $\mu$P 跨宽度坐标检验及超参零样本迁移 | Kaplan et al. (2020); Hoffmann et al. (2022); Besiroglu et al. (2024); Yang et al. (2022) | [Tier 1](./tracks/T03_optimization/001_chinchilla_isoflop_and_mup/pure_python_labs.py) · [Tier 2](./tracks/T03_optimization/001_chinchilla_isoflop_and_mup/pytorch_replication.py) | [MISTAKES.md](./tracks/T03_optimization/001_chinchilla_isoflop_and_mup/MISTAKES.md) |
| [`T03/002`](./tracks/T03_optimization/002_muon_pretraining_micro_lm/README.md) | Hybrid Muon + AdamW 预训练（Moonlight RMS 匹配）、逐头 QK-Norm 稳态与 WSD 无地平线调度 | Jordan et al. (2024); Liu et al. (2025); Dehghani et al. (2023); Hu et al. (2024) | [Tier 1](./tracks/T03_optimization/002_muon_pretraining_micro_lm/pure_python_labs.py) · [Tier 2](./tracks/T03_optimization/002_muon_pretraining_micro_lm/pytorch_replication.py) | [MISTAKES.md](./tracks/T03_optimization/002_muon_pretraining_micro_lm/MISTAKES.md) |
| [`T04/001`](./tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/README.md) | 字节级 BPE 词元税与预分词边界、MinHash LSH 去重对微语言模型泛化/记忆化的影响、以及 BM25+Dense 倒数排名融合 | Sennrich et al. (2016); Radford et al. (2019); Broder (1997); Lee et al. (2022); Robertson & Zaragoza (2009); Cormack et al. (2009) | [Tier 1](./tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/pure_python_labs.py) · [Tier 2](./tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/pytorch_replication.py) | [MISTAKES.md](./tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/MISTAKES.md) |
| [`T04/002`](./tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/README.md) | Bradley–Terry 标注噪声下的 Fisher 信息衰减、DPO 似然位移与 DPOP 修复、以及 cDPO 噪声鲁棒帕累托前沿 | Bradley & Terry (1952); Rafailov et al. (2023); Mitchell (2023); Chowdhury et al. (2024); Pal et al. (2024) | [Tier 1](./tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/pure_python_labs.py) · [Tier 2](./tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/pytorch_replication.py) | [MISTAKES.md](./tracks/T04_posttraining/002_bradley_terry_noise_and_dpo/MISTAKES.md) |
| [`T04/003`](./tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/README.md) | GRPO vs Dr.GRPO 长度与难度偏置、DAPO Clip-Higher 稀疏探索、以及验证器漏洞 Reward Hacking 与接种提示缓解 | Shao et al. (2024); Liu et al. (2025); Yu et al. (2025); Skalse et al. (2022); Anthropic (2025) | [Tier 1](./tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/pure_python_labs.py) · [Tier 2](./tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/pytorch_replication.py) | [MISTAKES.md](./tracks/T04_posttraining/003_grpo_drgrpo_and_reward_hacking/MISTAKES.md) |
| [`T04/004`](./tracks/T04_posttraining/004_opd_reverse_kl_and_qat/README.md) | 离线 SFT 暴露偏差 vs 在策略逆向 KL 蒸馏（OPD/GKD）、前/逆向 KL 幻觉对比、以及 4-bit/2-bit STE 量化感知训练（QAT） | Ross et al. (2011); Agarwal et al. (2024); Gu et al. (2024); Bengio et al. (2013); Jacob et al. (2018); Xiao et al. (2023) | [Tier 1](./tracks/T04_posttraining/004_opd_reverse_kl_and_qat/pure_python_labs.py) · [Tier 2](./tracks/T04_posttraining/004_opd_reverse_kl_and_qat/pytorch_replication.py) | [MISTAKES.md](./tracks/T04_posttraining/004_opd_reverse_kl_and_qat/MISTAKES.md) |
| [`T05/001`](./tracks/T05_mech_interp/001_toy_superposition_polytopes/README.md) | 玩具叠加态完整相图（2-in-1 精确相变边界）、2D/3D 多面体自发结晶、特征维度阶梯与相关性组织几何 | Elhage et al. (Anthropic, 2022) | [Tier 1](./tracks/T05_mech_interp/001_toy_superposition_polytopes/pure_python_labs.py) · [Tier 2](./tracks/T05_mech_interp/001_toy_superposition_polytopes/pytorch_replication.py) | [MISTAKES.md](./tracks/T05_mech_interp/001_toy_superposition_polytopes/MISTAKES.md) |

---

## 工程规范与协议

- 复现验收标准与贡献流程见 [CONTRIBUTING.md](./CONTRIBUTING.md)。
- 安全响应策略见 [SECURITY.md](./SECURITY.md)。
- 版本变更记录见 [CHANGELOG.md](./CHANGELOG.md)。
- 开源协议：[MIT License](./LICENSE)。
