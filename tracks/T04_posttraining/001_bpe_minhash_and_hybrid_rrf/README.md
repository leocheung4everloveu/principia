# Unit `T04/001` — 字节级 BPE、MinHash LSH 去重与 BM25+Dense 混合检索（RRF）

> **Track**: `T04_posttraining`（数据引擎、偏好对齐与 RLVR）  
> **Primary Literature**:
> - Sennrich, Haddow, & Birch (ACL 2016), *Neural Machine Translation of Rare Words with Subword Units*
> - Radford et al. (2019), *Language Models are Unsupervised Multitask Learners*（GPT-2 Byte-Level BPE 与预分词边界）
> - Broder (1997), *On the Resemblance and Containment of Documents*（MinHash 局部敏感哈希）
> - Lee et al. (ACL 2022), *Deduplicating Training Data Makes Language Models Better*（去重对记忆化与泛化的影响）
> - Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*
> - Cormack, Clarke, & Büttcher (SIGIR 2009), *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*

---

## 1. 第一性原理推导（Zero-Skip Derivations）

大语言模型的数据质量上限由三条上游管线决定：**无损子词切分（Tokenization）**、**近线性时间近似去重（Deduplication）**与**跨模态/跨尺度混合检索（Hybrid Retrieval）**。

### 1.1 字节级 BPE（Byte-Level BPE）与跨语种词元税

设原始文本经 UTF-8 编码映射为有限字节流 $x = (b_1, \dots, b_n) \in \{0, \dots, 255\}^n$。将基础词表固定为全部 256 个单字节符号 $\mathcal{V}_0 = \{0, \dots, 255\}$：
1. **零未登录词（0% `<UNK>`）与字节级无损可逆性**：任何合法 UTF-8 文本（英文、代码、中文、数学符号、4 字节 Emoji）都能完全分解为 $\mathcal{V}_0$ 中的元素，因此编码与解码满足严格恒等式 $\text{decode}(\text{encode}(s)) \equiv s$。
2. **迭代贪心合并与推理顺序**：在训练第 $t = 1, \dots, V - 256$ 步，统计当前语料中所有相邻符号对的加权频次，选择最高频对（字典序确定性破平）：
   $$(u_t, v_t) = \arg\max_{(u, v)} \text{count}(u, v), \qquad \text{id}_t = 256 + t - 1$$
   推理时必须按训练合并秩（`merge_rank`）从小到大依次合并，而非按当前局部频次，以保证切分确定性。
3. **预分词边界（Pre-tokenization Boundary）**：若不先按词类（字母/数字/CJK/标点/空白）切块，贪心合并会跨越标点与空格边界生成 `dog.`、`dog,`、`dog!` 等冗余词条，白白吞噬词表预算并破坏同一词干的嵌入共享。
4. **跨语种词元税（Fertility Tax）**：ASCII 字符占 1 字节，而常用汉字 UTF-8 占 3 字节。若 BPE 词表训练语料严重偏向英文，绝大多数合并预算会被分配给英文高频词根，导致中文退化为近似原始字节切分（$\text{tokens/char} \approx 3.0$），同等语义下上下文窗口容量与推理吞吐缩水 3–4 倍。

### 1.2 MinHash 无偏方差定律与 LSH S 曲线

对文档抽取 $k$-shingle 集合 $A, B \subseteq \mathcal{U}$，其精确 Jaccard 相似度为 $J(A, B) = \frac{|A \cap B|}{|A \cup B|}$。在全序随机置换 $\pi$ 下，集合最小哈希值碰撞的概率严格等于 Jaccard 相似度（Broder, 1997）：
$$\Pr_{\pi}\bigl[\min \pi(A) = \min \pi(B)\bigr] = J(A, B)$$

使用 $K$ 个独立通用哈希函数 $h_i(x) = (a_i x + b_i) \bmod P$（取梅森素数 $P = 2^{61} - 1$）构造签名 $\mathbf{s}_A, \mathbf{s}_B \in \mathbb{Z}_P^K$，则指示变量 $Z_i = \mathbf{1}[s_{A,i} = s_{B,i}] \sim \text{Bernoulli}(J)$，估计量 $\hat{J} = \frac{1}{K}\sum_{i=1}^K Z_i$ 满足：
$$\mathbb{E}[\hat{J}] = J, \qquad \text{RMSE}(\hat{J}) = \sqrt{\frac{J(1 - J)}{K}} = O\!\left(K^{-1/2}\right)$$

为避免 $O(N^2)$ 两两比对，LSH 将长度为 $K = b \cdot r$ 的签名切分为 $b$ 个频带（bands），每带含 $r$ 行（rows）。两篇文档在至少一个频带完全一致而被召回为候选对的概率服从阶跃 S 曲线：
$$P(\text{collide} \mid s) = 1 - (1 - s^r)^b, \qquad t_{\text{inflect}} \approx \left(\frac{1}{b}\right)^{1/r}$$

固定签名开销 $K = 128$ 时，增大 $b$、减小 $r$（如 `b=32, r=4`，阈值 $t \approx 0.420$）偏向高召回；减小 $b$、增大 $r$（如 `b=8, r=16`，阈值 $t \approx 0.878$）偏向高精确。

### 1.3 Okapi BM25 与尺度不变倒数排名融合（RRF）

给定文档库 $N$ 篇文档、平均长度 $\text{avgdl}$，平滑版 Okapi BM25（Robertson & Zaragoza, 2009）定义为：
$$\text{IDF}(q) = \ln\!\left(\frac{N - n(q) + 0.5}{n(q) + 0.5} + 1\right), \qquad \text{BM25}(D, Q) = \sum_{q \in Q} \text{IDF}(q) \cdot \frac{f(q, D)\,(k_1 + 1)}{f(q, D) + k_1\left(1 - b + b\,\frac{|D|}{\text{avgdl}}\right)}$$

BM25 对精确标识符、报错码、专有名词具有极高分辨率，但对同义改写盲区极大；稠密双塔检索（Bi-Encoder Cosine）擅长语义泛化，但对训练未见的不透明 ID 无能为力。二者原始分数量纲完全不可通约：BM25 无上界（常达 $6\text{–}25$），而余弦相似度被限制在 $[-1, 1]$。直接相加 $s_{\text{BM25}} + s_{\text{cos}}$ 会被 BM25 的数值尺度劫持。

Cormack 等（SIGIR 2009）提出的倒数排名融合（Reciprocal Rank Fusion）仅依赖各检索器返回的 1-indexed 排名 $r_m(d)$：
$$\text{RRF}(d) = \sum_{m=1}^{M} \frac{1}{k + r_m(d)} \qquad (k = 60)$$

由于只依赖序关系，$\text{RRF}$ 对任意检索器分数的严格单调正变换（如 $s \mapsto \alpha s, \alpha > 0$）**100% 尺度不变**；常数 $k = 60$ 压低了单一检索器 Rank-1 误报的绝对权重，使同时在多个通道排名前列的文档稳定胜出。

---

## 2. 实验与复现结果（全量实测，零编造）

### 2.1 Tier 1 纯 Python 数值与不变量审计（`pure_python_labs.py`）

执行命令：`python3 -m principia.cli run T04/001 --tier 1`（输出固化于 [pure_python_summary.json](file:///home/zhanglin/SoloLab/principia/tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/artifacts/pure_python_summary.json)）：

| 审计项 | 核心实测结果 | 理论/基线对照 |
| :--- | :--- | :--- |
| **Lab 1 — BPE 预分词边界审计 (`V=384`)** | 跨边界污染词条：`Pre-Tokenized = 0` vs `Unbounded Break-It = 12`（如 `'s, '`、`'s, and '`、`'(q'`、`'s.'`）；无损回环 `100%` | 英文偏置词表下中文词元税：`ZH 2.742` vs `EN 0.619 tok/char`（**4.43x**） |
| **Lab 2 — MinHash 方差收敛与 LSH S 曲线** | RMSE 对数斜率 **`-0.440`**（$K \in \{16, 64, 256, 512\}$）；LSH S 曲线最大绝对误差 **`0.0220`** | 理论斜率 `-0.500`；拐点阈值 `b32_r4=0.420`、`b16_r8=0.707`、`b8_r16=0.878` |
| **Lab 3 — RRF 尺度不变性审计** | BM25 缩放 `0.05x / 1x / 10x` 下 RRF 排序 **100% 不变**；Naive Raw-Sum **排序翻转** | 干扰项测试：RRF 命中真答案 `Doc 1`（`0.032522`），Naive Raw-Sum 被干扰项 `Doc 0` 劫持（`21.11` vs `7.44`） |

### 2.2 Tier 2 PyTorch 论文复现实验（`pytorch_replication.py`）

执行命令：`python3 -m principia.cli run T04/001 --tier 2`（CPU 单线程总耗时约 18s，结果固化于 [pytorch_summary.json](file:///home/zhanglin/SoloLab/principia/tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/artifacts/pytorch_summary.json)）。

#### Exp A：字节级 BPE 跨语种词元税与词级 `<UNK>` 崩溃（Break-It #1）

![BPE 词元税与词级 OOV 崩溃](./artifacts/fig1_bpe_compression_and_fertility.png)

- 在英文主导词表（`V=660`）下，英文测试集 fertility 降至 **`0.448 tok/char`**（`2.23 bytes/tok`），而中文测试集几乎卡死在原始 3 字节水平（**`2.962 tok/char`**）。
- 仅调整语料配比为均衡混合（同等 `V=660`），中文 fertility 立刻从 `2.962` 降至 **`1.962 tok/char`（-33.8% 词元税）**，同时所有测试语域保持 **`0.0%` OOV** 与 **`100%` 字节无损还原**。
- **Break-It #1（词级固定词表 `V=660`）**：在相同保留测试集上遭遇 **`42.8%` 综合 `<UNK>` 崩溃**（EN `71.4%`、Code `37.9%`、ZH `31.2%`），丢失大量新标识符与罕见词信息。

#### Exp B：LSH S 曲线验证与 Lee et al. (ACL 2022) 微型语言模型去重复现

![LSH S 曲线与 Lee et al. (2022) 微型 LM 去重复现](./artifacts/fig2_minhash_lsh_scurve_and_dedup.png)

构建 `1,200` 篇唯一结构化文档 + `12` 条高熵金丝雀（Canary）文档 × `80` 份带页脚微扰的近似副本 = `2,160` 篇原始语料，在完全相同的 `120` 步计算预算下训练同构 `MicroPretrainLM`：

| 语料处理方式 | 保留文档数 | 金丝雀副本剔除率 | 正常文档误删 | 保留验证集 NLL (PPL) ↓ | 金丝雀核心 NLL (PPL) ↑（防逐字记忆） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw 原始语料（未去重）** | `2,160` | `0 / 948 (0.0%)` | `0` | `1.8907` (`6.62`) | **`0.1622` (`1.18`)** — 严重逐字背诵 |
| **Break-It #2：Exact String Dedup** | `2,148` | `12 / 948 (1.3%)` | `0` | —（近乎失效） | — |
| **MinHash LSH (`word 4-shingle, b=16, r=8`)** | **`1,203`** | **`948 / 948 (100.0%)`** | `9 (0.75%)` | **`1.6640` (`5.28`, -20.2%)** | **`5.1096` (`165.6`)** — 零逐字记忆 |

- **结论**：精确字符串去重对 2–3 token 页脚微扰几乎完全失效（漏网 `98.7%`）；而 MinHash LSH 精准清理 `100%` 近似副本后，模型不再把近半算力浪费在背诵重复片段上，同等步数下验证集困惑度下降 **20.2%**，且彻底消除了金丝雀逐字抽取风险。

#### Exp C：从零对比学习 Bi-Encoder + BM25 + Hybrid RRF（与 Raw-Sum 尺度劫持 Break-It #3）

![BM25 vs Dense vs Naive Raw Sum vs Hybrid RRF](./artifacts/fig3_bm25_dense_hybrid_rrf.png)

在 96 篇跨 12 技术主题、包含精确不透明报错码（`ERR_*`）与跨主题词面干扰项（`legacy_hook_*`）的评测库（72 条查询）上，从零用对称 InfoNCE 训练稠密双塔编码器并与 BM25 融合（每路 `top_k=20`，BM25 过滤零分项）：

| 检索方法 | Exact Code IDs MRR | Semantic Paraphrase MRR | Mixed Queries MRR (R@5) | **Combined Overall MRR** ↑ | **Overall Recall@5** ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BM25 Only** | **`1.000`** | `0.287` | `0.332` (`0.625`) | `0.540` | `0.618` |
| **Dense Bi-Encoder Only** | `0.350` | **`1.000`** | `0.589` (`0.833`) | `0.646` | `0.694` |
| **Naive Raw Sum (`BM25 + Cos`, Break-It #3)** | `1.000` | **`0.486`**（被劫持） | `0.313` (`0.542`) | `0.600` | `0.674` |
| **Hybrid RRF (`k = 60`)** | **`1.000`** | **`1.000`** | `0.555` (**`0.875`**) | **`0.852`** | **`0.818`** |

- **尺度劫持根因**：BM25 Top-1 原始分高达 `8.25`（均值 `6.08`），而余弦相似度严格受限于 `1.00`，导致 `Naive Raw Sum` 在语义查询上被 BM25 词面干扰项劫持（`MRR` 从 `1.000` 暴跌至 `0.486`），整体甚至不如单独使用 Dense（`0.600 < 0.646`）。
- **RRF `k` 敏感性**：`k = 1` 时过度放大单路 Rank-1 尖峰（`Recall@5 = 0.764`）；在 `k ∈ [10, 120]` 区间内，`Hybrid RRF` 保持平坦高平台（`MRR = 0.852`、`Recall@5 = 0.818`），验证了 Cormack et al. (2009) 推荐 `k = 60` 的工程稳健性。

---

## 3. 核心复现坑点与排错记录

我们在首次运行中真实踩中并定位了两个高发生产级数据工程陷阱（详述见 [MISTAKES.md](./MISTAKES.md)）：
1. **MinHash Shingle 粒度过小引发模板坍缩**：首次对短 token 序列使用 `char 5-shingle` 导致 `282 / 360` 正常同主题文档被 Union-Find 误合并（验证 PPL 恶化至 `30.18`）；切换为 `word 4-shingle` 后误删率骤降至 `0.75%`。
2. **BM25 零分文档污染 RRF**：首次未过滤 `score == 0.0` 的 BM25 文档，导致零匹配文档按 `doc_id` 顺序获得虚假 Rank-1 权重 `1/(60+1)` 压倒 Dense 真答案；在 `BM25Index.search` 中强制 `require_positive=True` 并限制每路 `top_k=20` 后，Hybrid RRF 立刻全面领先。

---

## 4. 复现与验证命令

```bash
# 运行 Tier 1 纯 Python 审计与 Tier 2 PyTorch 论文复现
python3 -m principia.cli run T04/001 --tier all

# 运行本单元确定性回归测试
pytest tracks/T04_posttraining/001_bpe_minhash_and_hybrid_rrf/test_t04_001.py -v
```

复用核心库模块：[src/principia/data_engine.py](../../../src/principia/data_engine.py)（`ByteLevelBPE`、`MinHashLSH`、`deduplicate_corpus_minhash`、`BM25Index`、`reciprocal_rank_fusion`）。
