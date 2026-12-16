"""greater-than 数据构造、执行器与 attribution patching 单元测试。"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from wspb.greater_than import REFERENCE_SET
from wspb.greater_than.data import (
    CANDIDATE_NOUNS,
    EXPECTED_SEQ_LEN,
    GreaterThanPrompt,
    assert_paired_alignment,
    build_greater_than_splits,
    get_two_digit_tokens,
    valid_year_pairs,
)
from wspb.greater_than.runner import (
    GreaterThanRunner,
    compute_cutoff_sharpness,
    compute_pd,
)
from wspb.ioi.model import load_gpt2


@pytest.fixture(scope="module")
def gpt2_bundle():
    torch.set_num_threads(4)
    model, tokenizer = load_gpt2(device="cpu")

    def encode(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    return model, tokenizer, encode, int(tokenizer.bos_token_id)


def test_two_digit_tokens_are_single_token(gpt2_bundle) -> None:
    _, _, encode, _ = gpt2_bundle
    tokens = get_two_digit_tokens(encode)
    assert len(tokens) == 100
    assert len(set(tokens)) == 100
    for y in range(100):
        ids = encode(f"{y:02d}")
        assert len(ids) == 1
        assert ids[0] == tokens[y]


def test_valid_year_pairs_filtering(gpt2_bundle) -> None:
    _, _, encode, _ = gpt2_bundle
    pairs = valid_year_pairs(encode)
    pair_set = set(pairs)

    # 1280 和 1440 在 GPT-2 中为单 token，必须被排除
    assert (12, 80) not in pair_set
    assert (14, 40) not in pair_set
    # 1102/1302/1502 会被切为 [' 110', '2'] 而非 [' 11', '02']，必须被排除
    assert (11, 2) not in pair_set
    assert (13, 2) not in pair_set
    assert (15, 2) not in pair_set
    # 1602 与 1698 是 16 世纪分词合格的最小和最大年份，必须被排除；1603 和 1697 应保留
    assert (16, 2) not in pair_set
    assert (16, 98) not in pair_set
    assert (16, 3) in pair_set
    assert (16, 97) in pair_set

    # 每条保留的年份都满足 XX 和 YY 各一个 token
    for xx, yy in pairs:
        assert 11 <= xx <= 17
        assert 2 <= yy <= 98
        assert encode(f" {xx}{yy:02d}") == encode(f" {xx}") + encode(f"{yy:02d}")


def test_splits_disjoint_nouns_and_01_alignment(gpt2_bundle) -> None:
    _, _, encode, bos_id = gpt2_bundle
    assert len(CANDIDATE_NOUNS) == 30
    splits = build_greater_than_splits(
        encode,
        bos_id,
        seed=42,
        calib_n=400,
        query_n=200,
        eval_n=400,
    )
    assert set(splits.keys()) == {"calib", "query", "eval"}

    calib_nouns = set(splits["calib"]["nouns"])
    query_nouns = set(splits["query"]["nouns"])
    eval_nouns = set(splits["eval"]["nouns"])
    assert len(calib_nouns) == 10
    assert len(query_nouns) == 10
    assert len(eval_nouns) == 10
    assert calib_nouns.isdisjoint(query_nouns)
    assert calib_nouns.isdisjoint(eval_nouns)
    assert query_nouns.isdisjoint(eval_nouns)

    assert len(splits["calib"]["prompts"]) == 400
    assert len(splits["query"]["prompts"]) == 200
    assert len(splits["eval"]["prompts"]) == 400

    for name in ("calib", "query", "eval"):
        prompts = splits[name]["prompts"]
        refs = splits[name]["ref_prompts"]
        seq_len = assert_paired_alignment(prompts, refs)
        assert seq_len == EXPECTED_SEQ_LEN
        assert len({p.text for p in prompts}) == len(prompts)


def test_metric_formulas_synthetic() -> None:
    probs = np.zeros((2, 100), dtype=np.float64)
    # 提示 0：YY=30，总概率 0.8（不重归一化）：y<=30 合计 0.15，y>30 合计 0.65 -> PD = 0.50
    probs[0, 29] = 0.05
    probs[0, 30] = 0.10
    probs[0, 31] = 0.25
    probs[0, 50] = 0.40
    # 提示 1：YY=10，全部落在 y<=10（0.6）-> PD = -0.6，锐度 = 0.0 - 0.2 = -0.2
    probs[1, 9] = 0.20
    probs[1, 10] = 0.40

    pd = compute_pd(probs, [30, 10])
    sharp = compute_cutoff_sharpness(probs, [30, 10])
    assert np.allclose(pd, [0.50, -0.60], atol=1e-12)
    assert np.allclose(sharp, [0.20, -0.20], atol=1e-12)


def test_empty_ablation_matches_unhooked_forward(gpt2_bundle) -> None:
    model, _, encode, bos_id = gpt2_bundle
    splits = build_greater_than_splits(
        encode, bos_id, seed=7, calib_n=10, query_n=12, eval_n=10
    )
    prompts = splits["query"]["prompts"]
    refs = splits["query"]["ref_prompts"]
    two_digit = get_two_digit_tokens(encode)

    runner = GreaterThanRunner(model, prompts, refs, device="cpu", two_digit_tokens=two_digit)
    pd_runner = runner.run((), mode="mean")
    assert pd_runner.dtype == np.float64
    assert pd_runner.shape == (len(prompts),)

    # 不挂任何 hook 直接做完整前向
    toks = torch.tensor([p.token_ids for p in prompts], dtype=torch.long)
    with torch.inference_mode():
        logits = model(input_ids=toks, use_cache=False).logits[:, -1, :]
        probs = torch.softmax(logits, dim=-1)[:, list(two_digit)].numpy().astype(np.float64)
    pd_direct = compute_pd(probs, [p.year_yy for p in prompts])

    # 两条路径都是 float32 前向，执行器只取最后位置做词表投影，这里对所有位置做，矩阵乘的累加顺序不同。
    # 实测差值：本机 < 1e-6，远程 Windows PC 3.8e-6（12-03），所以容差取 1e-5。这条测试只核对两条前向一致。
    # 判据里的阈值比较用的是头集合的 δ（δ_G = 1.415，最贴近门槛的剖面前 7 名离 0.9·δ_G 还差 0.0056），
    # 这个量级的舍入差不会改变判定；单头 δ 小到 7e-5 的头只用于排序挑候选，不单独过阈值。
    assert np.max(np.abs(pd_runner - pd_direct)) < 1e-5


def test_mlp_layer_equals_all_neurons_and_caching(gpt2_bundle) -> None:
    model, _, encode, bos_id = gpt2_bundle
    splits = build_greater_than_splits(
        encode, bos_id, seed=11, calib_n=10, query_n=8, eval_n=10
    )
    prompts = splits["query"]["prompts"]
    refs = splits["query"]["ref_prompts"]
    two_digit = get_two_digit_tokens(encode)

    runner = GreaterThanRunner(model, prompts, refs, device="cpu", two_digit_tokens=two_digit)
    pd_layer = runner.run((), mode="mean", mlp_layers=(10,))
    all_neurons_l10 = [(10, i) for i in range(runner.d_mlp)]
    pd_neurons = runner.run((), mode="mean", mlp_neurons=all_neurons_l10)
    assert np.max(np.abs(pd_layer - pd_neurons)) < 1e-5

    # 验证缓存命中时不增加前向次数
    before = runner.n_forwards
    pd_cached = runner.run(REFERENCE_SET, mode="mean", use_cache=True)
    assert runner.n_forwards == before + 1
    pd_cached_again = runner.run(REFERENCE_SET, mode="mean", use_cache=True)
    assert runner.n_forwards == before + 1
    assert np.array_equal(pd_cached, pd_cached_again)
    _ = runner.run(REFERENCE_SET, mode="mean", use_cache=False)
    assert runner.n_forwards == before + 2


def test_attribution_patching_matches_directional_derivative() -> None:
    """在小型随机 GPT-2 上用有限差分核对 attribution patching 的符号与数值。"""
    torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=128,
        n_positions=16,
        n_embd=32,
        n_layer=2,
        n_head=4,
        n_inner=64,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    tiny = GPT2LMHeadModel(cfg).eval()
    two_digit = tuple(range(10, 110))

    prompts = [
        GreaterThanPrompt(
            text=f"p{i}",
            noun="war",
            century=17,
            year_yy=20 + i * 10,
            split="query",
            is_ref=False,
            token_ids=(0, 1, 2, 3, 4, 5, 6, 7, 10 + 20 + i * 10, 8),
            yy_pos=8,
        )
        for i in range(4)
    ]
    refs = [
        GreaterThanPrompt(
            text=f"r{i}",
            noun="war",
            century=17,
            year_yy=1,
            split="query",
            is_ref=True,
            token_ids=(0, 1, 2, 3, 4, 5, 6, 7, 11, 8),
            yy_pos=8,
        )
        for i in range(4)
    ]

    runner = GreaterThanRunner(tiny, prompts, refs, device="cpu", two_digit_tokens=two_digit)
    head_scores, mlp_scores = runner.attribution_patching()
    assert head_scores.shape == (2, 4)
    assert mlp_scores.shape == (2, 64)

    # 验证参数 requires_grad 已恢复
    assert all(p.requires_grad for p in tiny.parameters())

    # 抽检头 (1, 2) 和 MLP 神经元 (0, 5) 的中心差分方向导数
    eps = 1e-3
    assert runner.attn_means is not None and runner.mlp_means is not None

    def eval_scaled_head(layer_i: int, head_i: int, alpha: float) -> float:
        def hook(_module, args):
            x = args[0].clone().view(len(prompts), runner.seq_len, 4, 8)
            diff = runner.attn_means[layer_i, :, head_i, :] - x[:, :, head_i, :]
            x[:, :, head_i, :] = x[:, :, head_i, :] + alpha * diff
            return (x.view(args[0].shape),)

        h = tiny.transformer.h[layer_i].attn.c_proj.register_forward_pre_hook(hook)
        try:
            pd = runner.run((), use_cache=False)
        finally:
            h.remove()
        return float(pd.mean())

    # 方向导数：δ_hat = - d(mean PD)/d(alpha) |_{alpha=0}
    fd_head = -(eval_scaled_head(1, 2, eps) - eval_scaled_head(1, 2, -eps)) / (2.0 * eps)
    assert abs(head_scores[1, 2] - fd_head) < 1e-4

    def eval_scaled_neuron(layer_i: int, neuron_i: int, alpha: float) -> float:
        def hook(_module, args):
            x = args[0].clone()
            diff = runner.mlp_means[layer_i, :, neuron_i] - x[:, :, neuron_i]
            x[:, :, neuron_i] = x[:, :, neuron_i] + alpha * diff
            return (x,)

        h = tiny.transformer.h[layer_i].mlp.c_proj.register_forward_pre_hook(hook)
        try:
            pd = runner.run((), use_cache=False)
        finally:
            h.remove()
        return float(pd.mean())

    fd_neuron = -(eval_scaled_neuron(0, 5, eps) - eval_scaled_neuron(0, 5, -eps)) / (2.0 * eps)
    assert abs(mlp_scores[0, 5] - fd_neuron) < 1e-4
