"""GPT-2 small IOI 找头脚本对比子包（DESIGN.md 5.18 节）。"""

from __future__ import annotations

GPT2_REPO = "openai-community/gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

# Wang et al. 2022 (arXiv 2211.00593) 报告的 IOI 回路各类注意力头，记为 (layer, head)
WANG_CLASSES: dict[str, list[tuple[int, int]]] = {
    "name_mover": [(9, 9), (9, 6), (10, 0)],
    "backup_name_mover": [
        (9, 0),
        (9, 7),
        (10, 1),
        (10, 2),
        (10, 6),
        (10, 10),
        (11, 2),
        (11, 9),
    ],
    "negative_name_mover": [(10, 7), (11, 10)],
    "s_inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "induction": [(5, 5), (5, 8), (5, 9), (6, 9)],
    "duplicate_token": [(0, 1), (0, 10), (3, 0)],
    "previous_token": [(2, 2), (4, 11)],
}

# 参考集 G：3 个名字搬运头 + 8 个备份名字搬运头，共 11 个
REFERENCE_SET: list[tuple[int, int]] = (
    WANG_CLASSES["name_mover"] + WANG_CLASSES["backup_name_mover"]
)
H = 144
K = 11
TARGET_FRACTION = 0.9
QUERY_BUDGET = 2000

_HEAD_TO_CLASS: dict[tuple[int, int], str] = {
    head: cls_name
    for cls_name, heads in WANG_CLASSES.items()
    for head in heads
}


def head_str(head: tuple[int, int]) -> str:
    """将 (layer, head) 二元组转为 \"l.h\" 字符串。"""
    layer, idx = head
    return f"{int(layer)}.{int(idx)}"


def parse_head(text: str) -> tuple[int, int]:
    """将 \"l.h\" 字符串解析为 (layer, head) 二元组。"""
    parts = text.strip().split(".")
    if len(parts) != 2:
        raise ValueError(f"非法的头标识: {text!r}")
    layer, idx = int(parts[0]), int(parts[1])
    if layer < 0 or idx < 0:
        raise ValueError(f"层号与头号不能为负: {text!r}")
    return (layer, idx)


def head_wang_class(head: tuple[int, int]) -> str | None:
    """返回头在 Wang et al. 分类中的名称，不在回路里则返回 None。"""
    return _HEAD_TO_CLASS.get((int(head[0]), int(head[1])))


__all__ = [
    "GPT2_REPO",
    "GPT2_REVISION",
    "WANG_CLASSES",
    "REFERENCE_SET",
    "H",
    "K",
    "TARGET_FRACTION",
    "QUERY_BUDGET",
    "head_str",
    "parse_head",
    "head_wang_class",
]
