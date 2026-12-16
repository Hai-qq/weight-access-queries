"""GPT-2 small 空集、单头和双头均值消融的固定排程。"""

from __future__ import annotations

from itertools import combinations
from typing import Sequence

from wspb.ioi import H

Item = tuple[tuple[int, int], ...]
HEADS_PER_LAYER = 12


def pair_items() -> list[Item]:
    """先列空集和单头，再按层号、头号的顺序列所有无序头对。"""
    heads = [divmod(index, HEADS_PER_LAYER) for index in range(H)]
    return [(), *((head,) for head in heads), *combinations(heads, 2)]


def shard_items(items: Sequence[Item], index: int, count: int) -> list[Item]:
    """取全局序号除以 count 后余数为 index 的项。"""
    if not 0 <= index < count:
        raise ValueError(f"分片必须满足 0 ≤ i < N，收到 {index}/{count}。")
    return list(items[index::count])
