# Research Logs（实证实验志与负面结果档案）

这里收录每个单元在真实机器上跑出的**核心反直觉发现、消融对比与失败记录（Negative Results）**。

## 索引

| 日期 | 单元 | 核心发现 / 踩坑摘要 | 链接 |
| :--- | :--- | :--- | :--- |
| 2026-12-15 | `T00/001` | 高维叠加态相变实测、Muon 五次 Newton–Schulz 的“非精确 `1.0`”振荡谱特征、非正交特征下秩-1 消融误伤主任务 | [T00/001 README](../tracks/T00_primitives/001_high_dim_geometry_svd_ns/README.md) · [MISTAKES](../tracks/T00_primitives/001_high_dim_geometry_svd_ns/MISTAKES.md) |
| 2026-12-18 | `T00/002` | `k1.backward()` 期望梯度恒为零、`k2/k3` 直接求导分别对应反向/前向 KL、以及稀缺基率下 i.i.d. 随机 FP 可平均但系统性 1% 偏置瞬间劫持 RL | [T00/002 README](../tracks/T00_primitives/002_info_theory_kl_and_bayes/README.md) · [MISTAKES](../tracks/T00_primitives/002_info_theory_kl_and_bayes/MISTAKES.md) |
| 2026-12-18 | `T00/003` | 正交旋转致 AdamW 退化 `37,000×` 而 Muon 旋转不变、Pure BF16 权重更新精确死锁、Logit 近 ULP 处 `temp=0` 翻转率达 `75.8%`、本机硅片 Roofline 实测 `26.9×` 批摊销 | [T00/003 README](../tracks/T00_primitives/003_optimization_bf16_and_roofline/README.md) · [MISTAKES](../tracks/T00_primitives/003_optimization_bf16_and_roofline/MISTAKES.md) |
| 2026-12-21 | `T00/004` | Goodhart 倒 U 曲线实测（`r=0.795` 仍崩至 `-2.16`）、GRPO 静态采样 `78%` 沉默组浪费与 ZPD 提速、Wald 边界覆盖率跌至 `64.6%`、配对 McNemar 功效碾压非配对 `50×` | [T00/004 README](../tracks/T00_primitives/004_control_eval_and_pass_k/README.md) · [MISTAKES](../tracks/T00_primitives/004_control_eval_and_pass_k/MISTAKES.md) |
