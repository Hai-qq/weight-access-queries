"""层内注意力头编号秘密重排（head_permute）单元测试。"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from wspb.greater_than import REFERENCE_SET as GT_REFERENCE_SET
from wspb.greater_than.data import build_greater_than_splits, get_two_digit_tokens
from wspb.greater_than.runner import GreaterThanRunner
from wspb.head_permute import (
    invert_perms,
    map_heads,
    permute_heads_within_layer,
    random_within_layer_perms,
)
from wspb.ioi import REFERENCE_SET as IOI_REFERENCE_SET
from wspb.ioi.data import (
    CANDIDATE_NAMES,
    CANDIDATE_OBJECTS,
    CANDIDATE_PLACES,
    build_abc_dataset,
    build_ioi_dataset,
    filter_single_token,
)
from wspb.ioi.model import IOIRunner, load_gpt2


@pytest.fixture(scope="module")
def gpt2_bundle():
    torch.set_num_threads(4)
    model, tokenizer = load_gpt2(device="cpu")

    def encode(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    return model, tokenizer, encode, int(tokenizer.bos_token_id)


def _make_tiny_gpt2() -> GPT2LMHeadModel:
    torch.manual_seed(123)
    cfg = GPT2Config(
        vocab_size=64,
        n_positions=16,
        n_embd=32,
        n_layer=2,
        n_head=4,
        n_inner=64,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    return GPT2LMHeadModel(cfg).eval()


def test_direction_convention_with_asymmetric_3_cycle() -> None:
    """用非对合的 3-轮换置换验证方向约定：重排后第 perms[l][h] 号头就是原第 h 号头。"""
    model = _make_tiny_gpt2()
    # 0 -> 1, 1 -> 2, 2 -> 0, 3 -> 3；其逆为 [2, 0, 1, 3]，与自身不同，可严格区分方向
    perms = (
        (1, 2, 0, 3),
        (2, 0, 1, 3),
    )
    inv = invert_perms(perms)
    assert inv == ((2, 0, 1, 3), (1, 2, 0, 3))
    assert map_heads([(0, 0), (0, 1), (1, 0)], perms) == frozenset(
        {(0, 1), (0, 2), (1, 2)}
    )

    permuted = permute_heads_within_layer(model, perms)
    d_model, n_heads, d_head = 32, 4, 8

    for layer_i in range(2):
        orig_attn = model.transformer.h[layer_i].attn
        perm_attn = permuted.transformer.h[layer_i].attn

        orig_w = orig_attn.c_attn.weight.view(d_model, 3, n_heads, d_head)
        perm_w = perm_attn.c_attn.weight.view(d_model, 3, n_heads, d_head)
        orig_b = orig_attn.c_attn.bias.view(3, n_heads, d_head)
        perm_b = perm_attn.c_attn.bias.view(3, n_heads, d_head)
        orig_p = orig_attn.c_proj.weight.view(n_heads, d_head, d_model)
        perm_p = perm_attn.c_proj.weight.view(n_heads, d_head, d_model)

        for old_h in range(n_heads):
            new_h = perms[layer_i][old_h]
            assert torch.equal(perm_w[:, :, new_h, :], orig_w[:, :, old_h, :])
            assert torch.equal(perm_b[:, new_h, :], orig_b[:, old_h, :])
            assert torch.equal(perm_p[new_h, :, :], orig_p[old_h, :, :])

        # c_proj.bias 以及非注意力权重必须逐位不变
        assert torch.equal(perm_attn.c_proj.bias, orig_attn.c_proj.bias)
        assert torch.equal(
            permuted.transformer.h[layer_i].mlp.c_fc.weight,
            model.transformer.h[layer_i].mlp.c_fc.weight,
        )

    # 用单头清零消融验证方向：原模型消融 (0, 0) 必须等于重排模型消融 (0, 1)，且不等于消融 (0, 2)
    toks = torch.tensor([[1, 5, 9, 13, 17], [2, 6, 10, 14, 18]], dtype=torch.long)

    def forward_zero_head(m: GPT2LMHeadModel, layer_i: int, head_i: int) -> torch.Tensor:
        def hook(_mod, args):
            z = args[0].clone().view(toks.shape[0], toks.shape[1], n_heads, d_head)
            z[:, :, head_i, :] = 0.0
            return (z.view(args[0].shape),)

        h = m.transformer.h[layer_i].attn.c_proj.register_forward_pre_hook(hook)
        try:
            with torch.inference_mode():
                return m(input_ids=toks, use_cache=False).logits
        finally:
            h.remove()

    orig_out = forward_zero_head(model, 0, 0)
    mapped_out = forward_zero_head(permuted, 0, perms[0][0])  # head 1
    wrong_dir_out = forward_zero_head(permuted, 0, inv[0][0])  # head 2

    assert float((orig_out - mapped_out).abs().max()) < 1e-5
    assert float((orig_out - wrong_dir_out).abs().max()) > 1e-2


def test_permute_does_not_mutate_input_model() -> None:
    model = _make_tiny_gpt2()
    snapshot = {name: param.detach().clone() for name, param in model.named_parameters()}
    perms = ((3, 1, 0, 2), (1, 0, 3, 2))
    permuted = permute_heads_within_layer(model, perms)

    # 先验证原模型参数逐位不变
    for name, param in model.named_parameters():
        assert torch.equal(param, snapshot[name])

    # 再修改重排模型参数，确认两者不共享底层张量存储
    with torch.no_grad():
        permuted.transformer.h[0].attn.c_attn.weight.add_(1.0)
        permuted.transformer.wte.weight.add_(1.0)
    for name, param in model.named_parameters():
        assert torch.equal(param, snapshot[name])


def test_permute_and_map_validation_errors() -> None:
    model = _make_tiny_gpt2()
    with pytest.raises(ValueError):
        permute_heads_within_layer(model, ((0, 1, 2, 3),))  # 层数不对
    with pytest.raises(ValueError):
        permute_heads_within_layer(model, ((0, 0, 2, 3), (0, 1, 2, 3)))  # 重复头号
    with pytest.raises(ValueError):
        permute_heads_within_layer(model, ((0, 1, 2, 4), (0, 1, 2, 3)))  # 越界
    with pytest.raises(ValueError):
        map_heads([(2, 0)], ((0, 1, 2, 3), (0, 1, 2, 3)))  # 层号越界
    with pytest.raises(ValueError):
        map_heads([(0, 4)], ((0, 1, 2, 3), (0, 1, 2, 3)))  # 头号越界


def test_gpt2_greater_than_permute_invariance(gpt2_bundle) -> None:
    model, _, encode, bos_id = gpt2_bundle
    splits = build_greater_than_splits(
        encode, bos_id, seed=0, calib_n=10, query_n=12, eval_n=10
    )
    prompts = splits["query"]["prompts"]
    refs = splits["query"]["ref_prompts"]
    two_digit = get_two_digit_tokens(encode)

    rng = np.random.default_rng(2026)
    perms = random_within_layer_perms(12, 12, rng)
    permuted = permute_heads_within_layer(model, perms)

    orig_runner = GreaterThanRunner(
        model, prompts, refs, device="cpu", two_digit_tokens=two_digit
    )
    perm_runner = GreaterThanRunner(
        permuted, prompts, refs, device="cpu", two_digit_tokens=two_digit
    )

    # 无消融不变性
    pd_clean_orig = orig_runner.run((), mode="mean")
    pd_clean_perm = perm_runner.run((), mode="mean")
    assert float(np.max(np.abs(pd_clean_orig - pd_clean_perm))) < 1e-4

    # 消融映射头集不变性（在重排模型上重新算 01 参照均值）
    mapped_g = map_heads(GT_REFERENCE_SET, perms)
    pd_g_orig = orig_runner.run(GT_REFERENCE_SET, mode="mean")
    pd_g_perm = perm_runner.run(mapped_g, mode="mean")
    assert float(np.max(np.abs(pd_g_orig - pd_g_perm))) < 1e-4


def test_gpt2_ioi_permute_invariance(gpt2_bundle) -> None:
    model, _, encode, bos_id = gpt2_bundle
    names = filter_single_token(encode, CANDIDATE_NAMES)
    places = filter_single_token(encode, CANDIDATE_PLACES)
    objects = filter_single_token(encode, CANDIDATE_OBJECTS)

    # 每格 1 条，共 8 模板 * 2 顺序 = 16 条，快速验证
    ioi_prompts = build_ioi_dataset(
        encode, bos_id, seed=0, per_cell=1, names=names, places=places, objects=objects
    )
    abc_prompts = build_abc_dataset(
        encode, bos_id, seed=1000, per_template=2, names=names, places=places, objects=objects
    )

    rng = np.random.default_rng(2027)
    perms = random_within_layer_perms(12, 12, rng)
    permuted = permute_heads_within_layer(model, perms)

    orig_runner = IOIRunner(model, ioi_prompts, abc_prompts, device="cpu")
    perm_runner = IOIRunner(permuted, ioi_prompts, abc_prompts, device="cpu")

    # 无消融不变性
    ld_clean_orig = orig_runner.run(frozenset(), mode="mean").ld
    ld_clean_perm = perm_runner.run(frozenset(), mode="mean").ld
    assert float(np.max(np.abs(ld_clean_orig - ld_clean_perm))) < 1e-4

    # 消融映射头集不变性（在重排模型上重新算 ABC 参照均值）
    mapped_g = map_heads(IOI_REFERENCE_SET, perms)
    ld_g_orig = orig_runner.run(frozenset(IOI_REFERENCE_SET), mode="mean").ld
    ld_g_perm = perm_runner.run(mapped_g, mode="mean").ld
    assert float(np.max(np.abs(ld_g_orig - ld_g_perm))) < 1e-4
