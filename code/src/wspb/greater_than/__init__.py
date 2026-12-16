"""GPT-2 small greater-than 行为可行性检查子包。

参考：Hanna, Liu, Variengien (NeurIPS 2023, arXiv 2305.00586)
"How does GPT-2 compute greater-than?"
"""

from __future__ import annotations

from wspb.ioi import H, K, TARGET_FRACTION, head_str, parse_head

TEMPLATE = "The {noun} lasted from the year {xx}{yy:02d} to the year {xx}"
CENTURIES: tuple[int, ...] = (11, 12, 13, 14, 15, 16, 17)

# 原论文报告的 greater-than 电路：7 个注意力头（层.头，0 起计）+ MLP 8–11
REFERENCE_SET: list[tuple[int, int]] = [
    (5, 1),
    (5, 5),
    (6, 9),
    (7, 10),
    (8, 8),
    (8, 11),
    (9, 1),
]
REFERENCE_MLP_LAYERS: tuple[int, ...] = (8, 9, 10, 11)
K_GT = len(REFERENCE_SET)

__all__ = [
    "TEMPLATE",
    "CENTURIES",
    "REFERENCE_SET",
    "REFERENCE_MLP_LAYERS",
    "K_GT",
    "H",
    "K",
    "TARGET_FRACTION",
    "head_str",
    "parse_head",
]
