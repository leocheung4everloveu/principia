# Principia Roadmap（不限篇数 · 长期演进路线图）

> **原则**：不预设总篇数，不赶进度，啃透一个原子单元、跑通所有实验与测试、写完错题本后再推进下一个。

---

## Track Map（8 条自底向上的开放研究主线）

### `T00_primitives` — 数理、优化几何、浮点物理与评测地基
- [x] **`001_high_dim_geometry_svd_ns`**：高维球面测度集中、Toy Superposition、SVD 条件数、Cubic vs Muon Quintic Newton–Schulz、秩-1 正交消融与非正交误伤
- [x] **`002_info_theory_kl_and_bayes`**：熵/交叉熵/PPL、前向 KL vs 反向 KL（Mode-Covering vs Mode-Seeking）、$k_1/k_2/k_3$ KL 估计器方差与稀缺基率假阳性陷阱
- [x] **`003_optimization_bf16_and_roofline`**：病态二次型 SGD/Momentum/AdamW/Muon 对比、IEEE-754 `BF16` 舍入与非结合律实测、Roofline 算术强度拐点与实机 Benchmark
- [ ] **`004_control_eval_and_pass_k`**：开环 $p^T$ 衰减 vs 闭环重试、Wilson 置信区间、偏态 Cohen's $\kappa$ 陷阱、`pass@k` vs `pass^k`

### `T01_circuits` — Transformer 与残差流电路（Anthropic 奠基起点）
- [ ] **`001_attention_scaling_and_qk_ov`**：从零手写因果 Transformer、$1/\sqrt{d_k}$ 梯度窒息实验、残差流 QK/OV 路径分解
- [ ] **`002_induction_heads_phase_transition`**：复现 Olsson et al. (2022) 两层微型 Transformer 归纳头相变与 ICL 突现
- [ ] **`003_rope_and_long_context_extrapolation`**：复平面旋转不变性验证、高频/低频相位盲区与 NTK/YaRN 频带拉伸实测

### `T02_efficiency` — KV 压缩、MoE 与线性/混合注意力
- [ ] **`001_mha_gqa_mla_matrix_absorption`**：从零手写 MHA / GQA / MLA + 推理期矩阵吸收，实测显存与吞吐
- [ ] **`002_moe_aux_free_routing_and_zloss`**：复现 MoE 专家塌缩、无辅助损失动态偏置均衡与 Z-Loss 防 Logit 漂移
- [ ] **`003_deltanet_and_hybrid_capacity_wall`**：手写 Delta Rule 擦写注意力，测纯线性状态精确拷贝容量墙与 3:1 混合层

### `T03_optimization` — 缩放律、$\mu$P 与预训练稳定性
- [ ] **`001_chinchilla_isoflop_and_mup`**：IsoFLOP 抛物线拟合、宽网络初始化爆炸复现与 $\mu$P 跨宽度超参迁移
- [ ] **`002_muon_pretraining_micro_lm`**：在真实微型语言模型上对比 AdamW vs Muon（含 QK-Norm / WSD 退火）

### `T04_posttraining` — 数据引擎、偏好对齐与 RLVR 反作弊
- [ ] **`001_bpe_minhash_and_hybrid_rrf`**：从零实现字节级 BPE、MinHash LSH 去重、BM25 + Dense RRF 混合检索
- [ ] **`002_bradley_terry_noise_and_dpo`**：验证标签噪声对 Bradley-Terry 费雪信息的摧毁与 DPO 隐式奖励偏移
- [ ] **`003_grpo_drgrpo_and_reward_hacking`**：微型可验证环境手写 GRPO / Dr.GRPO，复现沉默组零梯度与 Reward Hacking，验证 Inoculation 接种修复
- [ ] **`004_opd_reverse_kl_and_qat`**：离线 SFT 曝光偏差 vs On-Policy 反向 KL 蒸馏 + 4-bit STE 量化感知训练

### `T05_mech_interp` — 机械可解释性（Anthropic 核心路线）
- [ ] **`001_toy_superposition_polytopes`**：深度复现 *Toy Models of Superposition* 相图（稀疏度 vs 特征重要性）
- [ ] **`002_sae_l1_vs_jumprelu`**：在微型模型激活上训练 $L_1$ vs JumpReLU 稀疏自编码器，实测收缩偏置与特征单义性
- [ ] **`003_persona_vectors_and_steering`**：激活方向提取、推理期 Activation Capping 限幅与副作用边界

### `T06_serving_agent` — 推理期解码、前缀缓存与 Agent 动力学
- [ ] **`001_sampling_xgrammar_and_specdec`**：Top-P vs Min-P、位掩码语法约束解码与 10 万步无损投机解码验证
- [ ] **`002_radix_prefix_cache_and_queueing`**：手写 RadixAttention 前缀树缓存、缓存击穿实验与 M/M/1 排队尾延迟爆炸
- [ ] **`003_context_rot_and_agent_damping`**：长上下文注意力淹没（REM 相变）复现与多步 Agent 校验点阻尼

### `T07_security_formal` — 对抗攻防、投毒动力学与形式化验证
- [ ] **`001_constant_sample_poisoning`**：小模型梯度动力学下验证低样本量触发器后门植入与正交子空间存活
- [ ] **`002_camel_taint_and_circuit_breakers`**：CaMeL 控制流/数据流污点隔离引擎原型与表征断路器损失实测
- [ ] **`003_tiny_type_checker_and_sorry_dag`**：极简 Curry–Howard 类型检查核与 `sorry`-DAG 模块化证明编排原型
