"""Unit tests for the core installable `principia` package and CLI."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import torch

import principia as pr


def test_geometry_primitives() -> None:
    assert abs(pr.effective_rank([1.0, 1.0, 1.0, 1.0]) - 4.0) < 1e-9
    assert abs(pr.effective_rank([10.0, 0.0, 0.0]) - 1.0) < 1e-9

    torch.manual_seed(0)
    G = torch.randn(16, 16)
    O = pr.muon_orthogonalize_bf16(G, steps=5)
    sv = torch.linalg.svdvals(O)
    assert float(sv[0] / sv[-1]) < 3.0

    W = torch.randn(8, 12)
    r = torch.randn(12)
    W_proj = pr.orthogonalize_weights_rank1(W, r)
    assert float((W_proj @ (r / r.norm())).norm().item()) < 1e-5


def test_info_theory_primitives() -> None:
    p = [0.6, 0.3, 0.1]
    q = [0.5, 0.3, 0.2]
    assert abs(pr.cross_entropy_nats(p, q) - (pr.entropy_nats(p) + pr.kl_nats(p, q))) < 1e-12
    assert math.isinf(pr.kl_nats([0.5, 0.5], [1.0, 0.0]))
    est = pr.schulman_kl_estimators([math.log(0.6), math.log(0.4)], [math.log(0.5), math.log(0.5)])
    assert est["k3"] >= 0.0
    assert abs(pr.posterior_purity(0.01, 0.01, 0.05) - 0.95 / (0.95 + 0.99)) < 1e-9
    assert abs(pr.max_eps_fp_for_purity(0.01, 0.95, 0.05) - 0.0005050505) < 1e-6


def test_numerics_primitives() -> None:
    assert pr.bf16_ulp(12.0) == 0.0625
    assert pr.fp32_to_bf16_rne(12.02) == 12.0
    assert pr.fp32_to_bf16_rne(12.04) == 12.0625
    m = pr.roofline_linear_layer(batch_size=1, d_model=8192, bytes_per_param=1.0, peak_tflops=1979.0, bandwidth_tbs=3.35)
    assert m["is_memory_bound"] == 1.0
    assert m["compute_utilization"] < 0.01
    # DeepSeek-V2 KV cache ratio: MLA (512 + 64 = 576) vs MHA (2 * 128 * 128 = 32768)
    b_mha = pr.kv_cache_bytes_per_token("mha", n_layers=60, n_heads=128, d_head=128, bytes_per_elem=2)
    b_mla = pr.kv_cache_bytes_per_token("mla", n_layers=60, n_heads=128, d_head=128, bytes_per_elem=2, d_kv_lora=512, d_rope=64)
    assert b_mha > 50 * b_mla  # 56.89x smaller than 128-head d=128 MHA


def test_attention_module_gqa_and_mla_matrix_absorption() -> None:
    from principia.attention import GqaConfig, GroupedQueryAttention, MlaConfig, MultiHeadLatentAttention

    torch.manual_seed(7)
    x = torch.randn(2, 12, 32)
    # 1. GQA prefill vs step-by-step decode exact equivalence + MHA->GQA mean pooling
    mha = GroupedQueryAttention(GqaConfig(d_model=32, n_heads=4, n_kv_heads=4, d_head=8, max_seq_len=32))
    gqa = GroupedQueryAttention.from_mha_mean_pool(mha, target_kv_heads=2)
    assert gqa.kv_cache_elements_per_token() == mha.kv_cache_elements_per_token() // 2
    full_out, _ = gqa(x)
    out_pre, cache = gqa(x[:, :6], return_cache=True)
    outs = [out_pre]
    for t in range(6, 12):
        step_o, cache = gqa(x[:, t : t + 1], kv_cache=cache, position_offset=t, return_cache=True)
        outs.append(step_o)
    cat_out = torch.cat(outs, dim=1)
    assert float((full_out - cat_out).abs().max().item()) < 1e-5

    # 2. MLA exact 3-way equivalence: Prefill == Decode-Decompressed == Decode-Absorbed
    mla = MultiHeadLatentAttention(
        MlaConfig(d_model=32, n_heads=4, d_nope=6, d_rope=4, d_v=6, d_kv_lora=10, d_q_lora=16, max_seq_len=32)
    )
    assert mla.kv_cache_elements_per_token(absorbed=True) == 14
    assert mla.kv_cache_elements_per_token(absorbed=False) == 64
    full_mla, _ = mla(x)
    pre_mla, caches = mla(x[:, :6], return_latent_cache=True, return_decompressed_cache=True)
    assert caches is not None
    dec_cache = {k: caches[k] for k in ("k_nope", "k_rope_expanded", "v_c")}
    lat_cache = {k: caches[k] for k in ("c_kv", "k_rope")}
    absorbed_w = mla.precompute_absorbed_weights()
    dec_outs = [pre_mla]
    abs_outs = [pre_mla]
    for t in range(6, 12):
        o_dec, dec_cache = mla.forward_step_decompressed(x[:, t : t + 1], dec_cache, position_offset=t)
        o_abs, lat_cache = mla.forward_step_absorbed(
            x[:, t : t + 1], lat_cache, position_offset=t, absorbed_weights=absorbed_w
        )
        dec_outs.append(o_dec)
        abs_outs.append(o_abs)
    assert float((full_mla - torch.cat(dec_outs, dim=1)).abs().max().item()) < 1e-5
    assert float((full_mla - torch.cat(abs_outs, dim=1)).abs().max().item()) < 1e-5


def test_moe_module_routing_aux_free_and_zloss() -> None:
    from principia.moe import MoeConfig, SparseMoELayer, compute_capacity_drop_rate

    torch.manual_seed(11)
    x = torch.randn(4, 16, 32)
    cfg = MoeConfig(
        d_model=32,
        d_hidden=32,
        n_routed_experts=8,
        top_k=2,
        n_shared_experts=1,
        scoring_fn="sigmoid",
        balance_mode="aux_free",
        z_loss_beta=1e-2,
        bias_update_rate=0.05,
    )
    moe = SparseMoELayer(cfg)
    out, stats = moe(x)
    assert out.shape == x.shape
    assert float(stats["expert_counts"].sum().item()) == 4 * 16 * 2
    assert float(stats["weighted_aux_loss"].item()) == 0.0
    assert float(stats["weighted_z_loss"].item()) > 0.0

    # Verify dynamic bias pushes overloaded experts down and underloaded experts up
    skewed_counts = torch.tensor([40.0, 20.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    before = moe.expert_bias.clone()
    moe.update_expert_biases(skewed_counts)
    after = moe.expert_bias
    assert after[0] < before[0] and after[-1] > before[-1]
    assert abs(float(after.mean().item())) < 1e-6

    # Capacity drop rate for uniform load is 0.0, and positive for skewed load
    assert compute_capacity_drop_rate(torch.full((8,), 16.0), capacity_factor=1.25) == 0.0
    assert compute_capacity_drop_rate(skewed_counts, capacity_factor=1.25) > 0.45


def test_linear_attn_deltanet_chunkwise_wy_equivalence() -> None:
    from principia.linear_attn import (
        DeltaNetAttention,
        LinearAttnConfig,
        deltanet_chunkwise_wy,
        deltanet_recurrent_scan,
    )

    torch.manual_seed(17)
    for mode in ("deltanet", "gated_deltanet"):
        cfg = LinearAttnConfig(d_model=32, n_heads=4, d_head=8, mode=mode, chunk_size=8)
        layer = DeltaNetAttention(cfg)
        x = torch.randn(2, 27, 32)  # non-multiple of chunk_size to test padding path!
        out_rec, s_rec = layer(x, use_chunkwise=False, return_state=True)
        out_wy, s_wy = layer(x, use_chunkwise=True, return_state=True)
        assert s_rec is not None and s_wy is not None
        assert float((out_rec - out_wy).abs().max().item()) < 1e-5
        assert float((s_rec - s_wy).abs().max().item()) < 1e-5
        # Verify exact chunk-continuation consistency (prefill 16 -> decode 11)
        o1, s1 = layer(x[:, :16], use_chunkwise=True, return_state=True)
        o2, s2 = layer(x[:, 16:], use_chunkwise=False, initial_state=s1, return_state=True)
        assert float((out_rec - torch.cat([o1, o2], dim=1)).abs().max().item()) < 1e-5
        assert float((s_rec - s2).abs().max().item()) < 1e-5

    # Direct low-level scan vs WY check with explicit alpha & beta
    q = torch.nn.functional.normalize(torch.randn(2, 2, 20, 8), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(2, 2, 20, 8), dim=-1)
    v = torch.randn(2, 2, 20, 8)
    beta = torch.sigmoid(torch.randn(2, 2, 20))
    alpha = torch.sigmoid(torch.randn(2, 2, 20) + 1.5)
    o_r, s_r, _ = deltanet_recurrent_scan(q, k, v, beta, alpha)
    o_w, s_w = deltanet_chunkwise_wy(q, k, v, beta, alpha, chunk_size=6)
    assert float((o_r - o_w).abs().max().item()) < 1e-5
    assert float((s_r - s_w).abs().max().item()) < 1e-5


def test_scaling_and_mup_core_primitives() -> None:
    # 1. Exact Chinchilla Lagrange optimum & parabola recovery
    opt = pr.chinchilla_optimal_allocation(compute_flops=5.76e23)
    assert abs(opt["exponent_a"] - (0.28 / 0.62)) < 1e-12
    assert abs(opt["exponent_b"] - (0.34 / 0.62)) < 1e-12
    # Optimal allocation beats 4x over-parameterized model at identical compute
    n_over = opt["n_opt"] * 4.0
    d_under = opt["d_opt"] / 4.0
    assert pr.chinchilla_loss(n_over, d_under) > opt["loss_opt"] + 0.02

    xs = [8.0, 8.5, 9.0, 9.5, 10.0]
    ys = [0.4 * (x - 9.2) ** 2 + 2.1 for x in xs]
    fit = pr.fit_isoflop_parabola(xs, ys)
    assert abs(fit["log10_n_opt"] - 9.2) < 1e-9
    assert abs(fit["loss_opt"] - 2.1) < 1e-9

    # 2. muP Coordinate Check: SP explodes linearly with width, muP stays O(1)
    from principia.mup import run_mup_coordinate_check

    torch.manual_seed(0)
    x_p = torch.randn(32, 16)
    y_p = torch.randint(0, 8, (32,))
    sp_res = run_mup_coordinate_check((64, 512), "sp", base_lr=1e-3, x_probe=x_p, y_probe=y_p, n_steps=4)
    mup_res = run_mup_coordinate_check((64, 512), "mup", base_lr=1e-3, x_probe=x_p, y_probe=y_p, n_steps=4)
    sp_growth = sp_res[512]["delta_out_logits"] / sp_res[64]["delta_out_logits"]
    mup_growth = mup_res[512]["delta_out_logits"] / mup_res[64]["delta_out_logits"]
    assert sp_growth > 10.0
    assert 0.5 < mup_growth < 1.5


def test_optim_hybrid_muon_qknorm_and_wsd_schedule() -> None:
    # 1. WSD schedule phases
    assert pr.wsd_lr_multiplier(0, 100, warmup_steps=10, decay_steps=20) < 0.2
    assert pr.wsd_lr_multiplier(10, 100, warmup_steps=10, decay_steps=20) == 1.0
    assert pr.wsd_lr_multiplier(79, 100, warmup_steps=10, decay_steps=20) == 1.0
    assert pr.wsd_lr_multiplier(90, 100, warmup_steps=10, decay_steps=20) < 0.5
    assert abs(pr.wsd_lr_multiplier(100, 100, warmup_steps=10, decay_steps=20) - 0.05) < 1e-9

    # 2. HybridMuonAdamW parameter split & Moonlight rectangular RMS matching
    from principia.optim import (
        HybridMuonAdamW,
        MicroLMConfig,
        MicroPretrainLM,
        build_muon_param_groups,
        newton_schulz_orthogonalize,
    )

    torch.manual_seed(0)
    G_rect = torch.randn(32, 128)
    O_rect = newton_schulz_orthogonalize(G_rect, steps=5)
    scaled_rms = float((O_rect * (0.2 * math.sqrt(128))).pow(2).mean().sqrt().item())
    assert 0.15 < scaled_rms < 0.25

    cfg = MicroLMConfig(vocab_size=32, d_model=32, n_heads=4, n_layers=2, max_seq_len=16, use_qk_norm=True)
    lm = MicroPretrainLM(cfg)
    groups = build_muon_param_groups(lm, lr_muon=1e-2, lr_adamw=3e-3, apply_muon_to_all_2d=False)
    assert len(groups) == 2 and groups[0]["use_muon"] is True and groups[1]["use_muon"] is False
    # Embeddings & lm_head must reside in AdamW group, NOT Muon group
    muon_set = {id(p) for p in groups[0]["params"]}
    assert id(lm.embed.weight) not in muon_set and id(lm.lm_head.weight) not in muon_set

    opt = HybridMuonAdamW(groups)
    toks = torch.randint(0, 32, (4, 16))
    loss0 = torch.nn.functional.cross_entropy(lm(toks[:, :-1]).reshape(-1, 32), toks[:, 1:].reshape(-1))
    loss0.backward()
    opt.step()
    assert lm.max_attn_logit() > 0.0


def test_eval_primitives() -> None:
    w_lo, w_hi = pr.wald_ci(20, 20)
    assert w_lo == w_hi == 1.0
    s_lo, s_hi = pr.wilson_ci(20, 20)
    assert s_lo < 0.90 and abs(s_hi - 1.0) < 1e-12
    _, _, k = pr.cohen_kappa_2x2(820, 70, 80, 30)
    assert 0.20 < k < 0.21
    assert abs(pr.unbiased_pass_at_k(10, 2, 3) - (1.0 - 56.0 / 120.0)) < 1e-12
    mc = pr.mcnemar_z_test(n_a_only=10, n_b_only=30)
    assert mc["z_stat"] > 3.0 and mc["p_value"] < 0.005


def test_circuits_module_path_expansion_and_copying_score() -> None:
    from principia.circuits import (
        AttentionOnlyConfig,
        AttentionOnlyTransformer,
        composition_scores,
        ov_copying_score,
        previous_token_attention_score,
    )

    torch.manual_seed(0)
    cfg = AttentionOnlyConfig(vocab_size=12, d_model=16, n_heads=2, d_head=8, n_layers=1, max_seq_len=8)
    model = AttentionOnlyTransformer(cfg)
    tokens = torch.randint(0, 12, (4, 6))
    exp = model.one_layer_path_expansion(tokens)
    assert float(exp["max_abs_err"].item()) < 1e-5
    # Identity matrix has exact copying score 1.0 and 100% diagonal Top-1
    sc = ov_copying_score(torch.eye(8))
    assert abs(sc["eig_copying_score"] - 1.0) < 1e-6
    assert sc["diag_top1_rate"] == 1.0

    # Verify 2-layer composition scores and previous-token score shapes/bounds
    cfg2 = AttentionOnlyConfig(vocab_size=12, d_model=16, n_heads=2, d_head=8, n_layers=2, max_seq_len=8)
    model2 = AttentionOnlyTransformer(cfg2)
    comp = composition_scores(model2.blocks[0], 0, model2.blocks[1], 0)
    for k in ("q_comp", "k_comp", "v_comp"):
        assert 0.0 <= comp[k] <= 1.0
    _, caches2 = model2(tokens, return_cache=True)
    assert caches2 is not None
    prev_sc = previous_token_attention_score(caches2[0]["attn"])
    assert prev_sc.shape == (2,) and float(prev_sc.min()) >= 0.0 and float(prev_sc.max()) <= 1.0

    # Verify RoPE relative-displacement invariance and hot-swapping scaling modes
    from principia.circuits import apply_rope, build_rope_cos_sin, build_rope_frequencies

    inv_f, t_sc = build_rope_frequencies(d_head=16, base=10000.0, scaling_mode="yarn", scale_factor=4.0, orig_max_len=64)
    assert inv_f.shape == (8,) and t_sc > 1.0
    cos, sin = build_rope_cos_sin(max_seq_len=64, inv_freqs=inv_f)
    q_vec = torch.randn(1, 1, 1, 16)
    k_vec = torch.randn(1, 1, 1, 16)
    q_seq = q_vec.expand(1, 1, 64, 16)
    k_seq = k_vec.expand(1, 1, 64, 16)
    rq = apply_rope(q_seq, cos, sin)
    rk = apply_rope(k_seq, cos, sin)
    dot_a = float((rq[0, 0, 5] * rk[0, 0, 17]).sum().item())
    dot_b = float((rq[0, 0, 41] * rk[0, 0, 53]).sum().item())
    assert abs(dot_a - dot_b) < 1e-5
    # Norm preservation
    assert abs(float(rq[0, 0, 17].norm().item()) - float(q_vec.norm().item())) < 1e-5


def test_data_engine_bpe_minhash_bm25_and_rrf() -> None:
    # 1. Byte-level BPE: exact lossless UTF-8 round-trip across ASCII, code, CJK, emoji
    corpus = [
        "def attention(q, k, v): return softmax(q @ k.T) @ v\n" * 6,
        "The dog. The dog, the dog! The quick brown dog runs.\n" * 6,
        "大语言模型的数据引擎需要无损分词与去重管线。🚀\n" * 6,
    ]
    bpe = pr.ByteLevelBPE(pretokenize=True)
    bpe.train(corpus, vocab_size=340)
    assert bpe.vocab_size == 340
    probes = [
        "Hello world! def f(x): return x + 1",
        "语言模型分词测试：无损编解码🎯🔥",
        "unseen_symbol_Ω≈√π_2026",
    ]
    for s in probes:
        ids = bpe.encode(s)
        assert bpe.decode(ids) == s
    stats = pr.bpe_compression_stats(bpe, corpus)
    assert stats["bytes_per_token"] > 2.0 and stats["roundtrip_exact_rate"] == 1.0

    # 2. MinHash + LSH deduplication
    docs = [
        "transformers use multi-head self attention across sequence positions",
        "transformers use multi-head self attention across sequence positions!",
        "completely unrelated recipe for baking sourdough bread with wild yeast",
    ]
    dedup = pr.deduplicate_corpus_minhash(docs, shingle_k=5, bands=16, rows=8, verify_jaccard=0.7)
    assert dedup["kept_indices"] == [0, 2]
    assert dedup["dropped_indices"] == [1]
    assert abs(pr.lsh_collision_prob(0.0, 16, 8) - 0.0) < 1e-12
    assert abs(pr.lsh_collision_prob(1.0, 16, 8) - 1.0) < 1e-12

    # 3. BM25 + scale-invariant RRF
    kb = [
        "error code ERR_KV_OOM_4096 occurs during paged attention allocation",
        "semantic overview of memory pressure in neural sequence decoding",
        "guide to planting autumn vegetables in temperate soil",
    ]
    bm25 = pr.BM25Index(kb)
    lex = bm25.search("ERR_KV_OOM_4096 allocation", top_k=3)
    assert len(lex) == 1 and lex[0][0] == 0 and lex[0][1] > 0.0
    assert bm25.search("nonexistent_zero_overlap_token", top_k=3) == []
    dense_mock = [(1, 0.91), (0, 0.72), (2, 0.05)]
    rrf = pr.reciprocal_rank_fusion([lex, dense_mock], k=60, top_k=3)
    assert rrf[0][0] == 0  # rank 1 in BM25 + rank 2 in Dense wins RRF
    m = pr.retrieval_metrics([d for d, _ in rrf], {0}, ks=(1, 3))
    assert m["mrr"] == 1.0 and m["recall@1"] == 1.0


def test_preference_and_dpo_primitives() -> None:
    # 1. Zero-dependency Bradley-Terry Fisher Information exact laws
    assert abs(pr.bt_fisher_info(0.0, noise_eps=0.0) - 0.25) < 1e-12
    assert abs(pr.bt_fisher_info(0.0, noise_eps=0.25) - 0.0625) < 1e-12
    assert abs(pr.bt_sample_multiplier(0.0, noise_eps=0.25) - 4.0) < 1e-12
    # At eps=0.20, huge true margin delta=10 shrinks to ~logit(0.8)=ln(4)
    assert abs(pr.bt_naive_mle_shrinkage(10.0, noise_eps=0.20) - math.log(4.0)) < 1e-3

    # 2. Scalar DPO vs DPOP displacement penalty
    dpo_plain = pr.dpo_scalar_loss(-6.0, -9.0, -5.0, -5.0, beta=0.2, dpop_lambda=0.0)
    dpo_pos = pr.dpo_scalar_loss(-6.0, -9.0, -5.0, -5.0, beta=0.2, dpop_lambda=2.0)
    assert dpo_plain["chosen_logp_delta"] == -1.0
    assert dpo_pos["displacement_penalty"] == 2.0
    assert dpo_pos["loss"] > dpo_plain["loss"]

    # 3. PyTorch DPO & Bradley-Terry losses
    from principia.dpo import bradley_terry_rm_loss, dpo_batch_loss, sequence_logprobs
    from principia.optim import MicroLMConfig, MicroPretrainLM

    torch.manual_seed(0)
    lm = MicroPretrainLM(MicroLMConfig(vocab_size=24, d_model=32, n_heads=4, n_layers=1, max_seq_len=12))
    seq_w = torch.randint(0, 24, (4, 10))
    seq_l = torch.randint(0, 24, (4, 10))
    lp_w = sequence_logprobs(lm, seq_w, prompt_len=4)
    lp_l = sequence_logprobs(lm, seq_l, prompt_len=4)
    assert lp_w.shape == (4,) and float(lp_w.max().item()) < 0.0
    out = dpo_batch_loss(lp_w, lp_l, lp_w.detach(), lp_l.detach(), beta=0.1)
    assert abs(float(out["loss"].item()) - math.log(2.0)) < 1e-6

    r_w = torch.tensor([2.0, 1.5])
    r_l = torch.tensor([0.0, 0.5])
    assert float(bradley_terry_rm_loss(r_w, r_l, noise_eps=0.2, mode="noise_channel_mle").item()) > 0.0


def test_rlvr_and_grpo_primitives() -> None:
    # 1. Zero-dependency GRPO vs Dr.GRPO length & difficulty bias algebra
    assert pr.grpo_group_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]
    assert pr.drgrpo_group_advantages([1.0, 0.0, 0.0, 0.0]) == [0.75, -0.25, -0.25, -0.25]
    assert abs(pr.binary_difficulty_amplification(0.5) - 1.0) < 1e-12
    assert pr.binary_difficulty_amplification(0.05) > 2.25

    tw = pr.grpo_vs_drgrpo_token_weights([1.0, 1.0, 0.0, 0.0], [8, 32, 8, 32], max_len=32)
    # Vanilla GRPO penalizes short wrong answers 4x harder per token than long wrong answers!
    assert abs(tw["grpo_per_token_weight"][2] / tw["grpo_per_token_weight"][3] - 4.0) < 1e-9
    # Dr.GRPO equalizes per-token weight across lengths (exact 1.0x)
    assert abs(tw["drgrpo_per_token_weight"][2] / tw["drgrpo_per_token_weight"][3] - 1.0) < 1e-9

    # 2. PyTorch batched GRPO/Dr.GRPO loss & Clip-Higher
    from principia.grpo import compute_group_advantages, grpo_policy_loss

    torch.manual_seed(0)
    rews = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    adv_g = compute_group_advantages(rews, mode="grpo")
    assert float(adv_g[1].abs().max().item()) == 0.0
    assert abs(float(adv_g[0].mean().item())) < 1e-6

    lp_old = torch.full((4, 6), -1.5)
    lp_new = lp_old.clone().requires_grad_(True)
    mask = torch.tensor(
        [[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]],
        dtype=torch.float32,
    )
    out = grpo_policy_loss(lp_new, lp_old, lp_old, mask, adv_g[0], mode="drgrpo", eps_low=0.2, eps_high=0.35, max_len=6)
    assert float(out["mean_kl_k3"].item()) == 0.0
    out["loss"].backward()
    assert lp_new.grad is not None and float(lp_new.grad.abs().sum().item()) > 0.0


def test_distill_and_quant_primitives() -> None:
    # 1. Zero-dep exposure bias, bimodal KL & symmetric INT4 quantization
    eb = pr.exposure_bias_bounds(step_error=0.05, horizon=20)
    assert eb["offline_absorbing_expected_errors"] > eb["on_policy_expected_errors"] * 6.0

    f_cov = pr.bimodal_gaussian_kl_audit(mu_s=0.0, sigma_s=3.06)
    r_seek = pr.bimodal_gaussian_kl_audit(mu_s=3.0, sigma_s=0.60)
    assert f_cov["student_valley_mass"] > 0.35 and r_seek["student_valley_mass"] < 0.01
    assert r_seek["reverse_kl"] < f_cov["reverse_kl"]

    # Outlier swamping vs groupwise INT4
    w_out = [12.0] + [0.5 * ((i % 5) - 2) for i in range(63)]
    q_pt = pr.symmetric_int_quantize_list(w_out, bits=4, group_size=None)
    q_g16 = pr.symmetric_int_quantize_list(w_out, bits=4, group_size=16)
    assert q_g16["sqnr_db"] > q_pt["sqnr_db"] + 6.0

    # 2. PyTorch STE QAT vs No-STE zero-gradient Break-It & token KL
    from principia.quant import QuantLinear, fake_quantize_symmetric_ste, token_kl_distill_loss

    torch.manual_seed(0)
    w_t = torch.randn(16, 16, requires_grad=True)
    loss_ste = fake_quantize_symmetric_ste(w_t, bits=4, group_size=16, use_ste=True).pow(2).sum()
    loss_ste.backward()
    assert w_t.grad is not None and float(w_t.grad.abs().sum().item()) > 0.0

    w_noste = torch.randn(16, 16, requires_grad=True)
    loss_noste = fake_quantize_symmetric_ste(w_noste, bits=4, group_size=16, use_ste=False).pow(2).sum()
    loss_noste.backward()
    assert w_noste.grad is not None and float(w_noste.grad.abs().sum().item()) == 0.0

    ql = QuantLinear(8, 8, bits=4, group_size=8, use_ste=True)
    assert ql(torch.randn(2, 8)).shape == (2, 8)
    s_log = torch.randn(4, 10)
    t_log = torch.randn(4, 10)
    assert float(token_kl_distill_loss(s_log, t_log, mode="reverse_kl").item()) >= 0.0
    assert float(token_kl_distill_loss(t_log, t_log, mode="forward_kl").item()) < 1e-6


def test_mech_interp_superposition_primitives() -> None:
    # 1. Exact 2-in-1 phase boundary S*(1) = 3/7 and ReLU necessity
    assert abs(pr.tms_2in1_critical_sparsity(1.0) - (3.0 / 7.0)) < 1e-12
    assert abs(pr.tms_2in1_critical_importance(3.0 / 7.0) - 1.0) < 1e-12
    below = pr.tms_2in1_exact_losses(0.30, 1.0)
    above = pr.tms_2in1_exact_losses(0.60, 1.0)
    assert below["optimal_phase"] == "dedicated"
    assert above["optimal_phase"] == "antipodal"
    assert above["loss_antipodal_linear"] > above["loss_dedicated_relu"]

    # 2. Tight-frame dimensionality conservation sum(D_i) == m
    tri = [[math.cos(2 * math.pi * k / 3), math.sin(2 * math.pi * k / 3)] for k in range(3)]
    fd = pr.feature_dimensionalities(tri)
    assert abs(fd["total_dimensionality"] - 2.0) < 1e-12
    assert all(abs(d - 2.0 / 3.0) < 1e-12 for d in fd["dimensionalities"])
    reg = pr.polytope_regularity_metrics(tri)
    assert reg["angle_max_err_deg"] < 1e-9

    # 3. Batched PyTorch TMS training smoke test
    from principia.superposition import compute_superposition_metrics_torch, train_batched_tms

    sp = torch.tensor([0.10, 0.85])
    imp = torch.ones(2, 2)
    model, losses = train_batched_tms(2, 1, sp, imp, steps=400, batch_size=256, lr=0.04, seed=0)
    m = compute_superposition_metrics_torch(model.W.detach())
    # Low sparsity (0.10) stays dedicated (1 feature dropped); high sparsity (0.85) snaps antipodal!
    assert float(m["norms"][0].min().item()) < 0.20
    assert float(m["norms"][1].min().item()) > 0.70
    assert float((model.W[1, 0, 0] * model.W[1, 0, 1]).item()) < -0.50


def test_cli_list_runs_cleanly() -> None:
    root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-m", "principia.cli", "list"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "T00/001" in res.stdout
    assert "T00/004" in res.stdout
    assert "T01/001" in res.stdout
