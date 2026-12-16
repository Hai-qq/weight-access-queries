"""GPT-2 层内注意力头编号秘密重排工具。

方向约定：
    对给定层 l（0 <= l < n_layers）和置换 perms[l]（0..n_heads-1 的一个双射），
    重排后模型的第 l 层第 ``perms[l][h]`` 号头，就是原模型第 l 层第 ``h`` 号头。
    因此：
    - 写入重排后模型第 l 层第 ``new_h`` 号槽位的，是原模型第 ``inv_perm[new_h]`` 号头的权重；
    - ``map_heads(heads, perms)`` 将原模型头标识 ``(l, h)`` 映射为 ``(l, perms[l][h])``。
"""

from __future__ import annotations

import copy
from typing import Iterable, Sequence

import numpy as np
import torch
from transformers import GPT2LMHeadModel


def _validate_perms(
    perms: Sequence[Sequence[int]],
    *,
    n_layers: int | None = None,
    n_heads: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    """校验每层置换的形状与合法性，返回不可变的整数元组。"""
    if len(perms) == 0:
        raise ValueError("perms 不能为空。")
    if n_layers is not None and len(perms) != n_layers:
        raise ValueError(f"perms 层数不匹配：期望 {n_layers}，收到 {len(perms)}。")

    expected_heads = n_heads if n_heads is not None else len(perms[0])
    if expected_heads <= 0:
        raise ValueError(f"每层头数必须为正整数，收到 {expected_heads}。")

    normalized: list[tuple[int, ...]] = []
    expected_range = list(range(expected_heads))
    for layer_i, layer_perm in enumerate(perms):
        perm_tuple = tuple(int(x) for x in layer_perm)
        if len(perm_tuple) != expected_heads:
            raise ValueError(
                f"第 {layer_i} 层置换长度不匹配：期望 {expected_heads}，收到 {len(perm_tuple)}。"
            )
        if sorted(perm_tuple) != expected_range:
            raise ValueError(
                f"第 {layer_i} 层置换不是 0..{expected_heads - 1} 的合法置换：{perm_tuple}"
            )
        normalized.append(perm_tuple)
    return tuple(normalized)


def invert_perms(perms: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    """返回每层置换的逆置换：inv[l][perms[l][h]] == h。"""
    norm = _validate_perms(perms)
    n_heads = len(norm[0])
    inv_all: list[tuple[int, ...]] = []
    for layer_perm in norm:
        inv = [0] * n_heads
        for old_h, new_h in enumerate(layer_perm):
            inv[new_h] = old_h
        inv_all.append(tuple(inv))
    return tuple(inv_all)


def random_within_layer_perms(
    n_layers: int,
    n_heads: int,
    rng: np.random.Generator,
) -> tuple[tuple[int, ...], ...]:
    """为每层独立生成一个均匀随机的层内置换。"""
    if n_layers <= 0 or n_heads <= 0:
        raise ValueError(f"n_layers 与 n_heads 必须为正整数，收到 ({n_layers}, {n_heads})。")
    return tuple(
        tuple(int(x) for x in rng.permutation(n_heads))
        for _ in range(n_layers)
    )


def map_heads(
    heads: Iterable[tuple[int, int]],
    perms: Sequence[Sequence[int]],
) -> frozenset[tuple[int, int]]:
    """把原模型的头集合映射为重排后模型的头集合。

    方向约定：原模型第 l 层第 h 号头 -> 重排后模型第 l 层第 ``perms[l][h]`` 号头。
    """
    norm = _validate_perms(perms)
    n_layers = len(norm)
    n_heads = len(norm[0])
    mapped: set[tuple[int, int]] = set()
    for item in heads:
        if not (isinstance(item, (tuple, list)) and len(item) == 2):
            raise ValueError(f"头标识必须为 (layer, head) 二元组，收到 {item!r}。")
        layer_i, head_i = int(item[0]), int(item[1])
        if not (0 <= layer_i < n_layers and 0 <= head_i < n_heads):
            raise ValueError(
                f"头 ({layer_i}, {head_i}) 超出范围（层 0..{n_layers - 1}，头 0..{n_heads - 1}）。"
            )
        mapped.add((layer_i, norm[layer_i][head_i]))
    return frozenset(mapped)


def permute_heads_within_layer(
    model: GPT2LMHeadModel,
    perms: Sequence[Sequence[int]],
) -> GPT2LMHeadModel:
    """深拷贝 GPT-2 模型并按每层置换重排注意力头权重，不修改传入模型。

    方向约定：重排后模型的第 l 层第 ``perms[l][h]`` 号头，就是原模型第 l 层第 ``h`` 号头。
    仅对每层 ``attn.c_attn``（Conv1D，权重形状 ``[d_model, 3*d_model]``，Q/K/V 各占
    ``d_model`` 列、每头 ``d_head`` 列）的列与 bias 按块重排，并对 ``attn.c_proj``
    （权重形状 ``[d_model, d_model]``）的行按块重排；``c_proj.bias`` 及其他全部参数不变。
    """
    n_layers = int(model.config.n_layer)
    n_heads = int(model.config.n_head)
    d_model = int(model.config.n_embd)
    if d_model % n_heads != 0:
        raise ValueError(f"n_embd={d_model} 不能被 n_head={n_heads} 整除。")
    d_head = d_model // n_heads

    norm_perms = _validate_perms(perms, n_layers=n_layers, n_heads=n_heads)
    inv_perms = invert_perms(norm_perms)

    model_copy = copy.deepcopy(model)
    with torch.no_grad():
        for layer_i in range(n_layers):
            block = model_copy.transformer.h[layer_i]
            c_attn = block.attn.c_attn
            c_proj = block.attn.c_proj

            if tuple(c_attn.weight.shape) != (d_model, 3 * d_model):
                raise ValueError(
                    f"第 {layer_i} 层 c_attn.weight 形状异常：{tuple(c_attn.weight.shape)}，"
                    f"期望 {(d_model, 3 * d_model)}。"
                )
            if tuple(c_proj.weight.shape) != (d_model, d_model):
                raise ValueError(
                    f"第 {layer_i} 层 c_proj.weight 形状异常：{tuple(c_proj.weight.shape)}，"
                    f"期望 {(d_model, d_model)}。"
                )

            inv_idx = torch.tensor(
                inv_perms[layer_i],
                dtype=torch.long,
                device=c_attn.weight.device,
            )

            # c_attn.weight: [d_model, 3 * d_model] -> [d_model, 3, n_heads, d_head]
            w_qkv = c_attn.weight.view(d_model, 3, n_heads, d_head)
            w_qkv_new = w_qkv.index_select(2, inv_idx).reshape(d_model, 3 * d_model).contiguous()
            c_attn.weight.copy_(w_qkv_new)

            if c_attn.bias is not None:
                # c_attn.bias: [3 * d_model] -> [3, n_heads, d_head]
                b_qkv = c_attn.bias.view(3, n_heads, d_head)
                b_qkv_new = b_qkv.index_select(1, inv_idx).reshape(3 * d_model).contiguous()
                c_attn.bias.copy_(b_qkv_new)

            # c_proj.weight: [d_model, d_model] -> [n_heads, d_head, d_model]
            # c_proj.bias 是各头求和之后再加的整体偏置，不动。
            w_out = c_proj.weight.view(n_heads, d_head, d_model)
            w_out_new = w_out.index_select(0, inv_idx).reshape(d_model, d_model).contiguous()
            c_proj.weight.copy_(w_out_new)

    return model_copy


__all__ = [
    "invert_perms",
    "random_within_layer_perms",
    "map_heads",
    "permute_heads_within_layer",
]
