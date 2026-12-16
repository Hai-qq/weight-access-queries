"""补丁定义、JSON 序列化/校验与应用逻辑。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wspb.nets import MLP


def _normalize_indices(values: object, field_name: str) -> tuple[int, ...]:
    """校验下标序列为非负整数并规范化为升序去重元组。"""
    if isinstance(values, (str, bytes)) or not isinstance(values, (tuple, list)):
        raise ValueError(f"{field_name} must be a list or tuple of non-negative ints.")
    out: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{field_name} elements must be ints, got {item!r}.")
        idx = int(item)
        if idx < 0:
            raise ValueError(f"{field_name} indices must be >= 0, got {idx}.")
        out.append(idx)
    return tuple(sorted(set(out)))


@dataclass(frozen=True)
class Patch:
    """网络编辑补丁：清零一组第一隐藏层单元出边，或清零一组输入通道。"""

    zero_units: tuple[int, ...] = ()
    zero_inputs: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "zero_units", _normalize_indices(self.zero_units, "zero_units"))
        object.__setattr__(self, "zero_inputs", _normalize_indices(self.zero_inputs, "zero_inputs"))


def apply_patch(net: MLP, patch: Patch) -> MLP:
    """将补丁作用到网络副本上，不修改原网络。"""
    out = net.copy()

    if patch.zero_units:
        if len(out.weights) < 2:
            raise ValueError("Cannot zero hidden units on a network with no hidden layers.")
        n_hidden = out.weights[0].shape[0]
        for u in patch.zero_units:
            if not (0 <= u < n_hidden):
                raise ValueError(f"Hidden unit index {u} out of range [0, {n_hidden}).")
        # 清零第一隐藏层对应单元的出边权重，等价于移除这些单元的贡献
        out.weights[1][:, list(patch.zero_units)] = 0.0

    if patch.zero_inputs:
        n_inputs = out.weights[0].shape[1]
        for idx in patch.zero_inputs:
            if not (0 <= idx < n_inputs):
                raise ValueError(f"Input channel index {idx} out of range [0, {n_inputs}).")
        # 清零第一层对应输入通道的列权重，等价于屏蔽这些输入通道
        out.weights[0][:, list(patch.zero_inputs)] = 0.0

    return out


def patch_to_json(patch: Patch) -> dict:
    """将 Patch 序列化为标准 JSON 字典。"""
    return {
        "zero_units": list(patch.zero_units),
        "zero_inputs": list(patch.zero_inputs),
    }


def patch_from_json(d: dict) -> Patch:
    """从 JSON 字典解析并校验 Patch，不合法时抛出 ValueError。"""
    if not isinstance(d, dict):
        raise ValueError(f"Patch JSON must be a dict, got {type(d).__name__}.")

    allowed_keys = {"zero_units", "zero_inputs"}
    unknown = set(d.keys()) - allowed_keys
    if unknown:
        raise ValueError(f"Unknown patch keys: {sorted(unknown)}.")

    raw_units = d.get("zero_units", [])
    raw_inputs = d.get("zero_inputs", [])
    units = _normalize_indices(raw_units, "zero_units")
    inputs = _normalize_indices(raw_inputs, "zero_inputs")
    return Patch(zero_units=units, zero_inputs=inputs)
