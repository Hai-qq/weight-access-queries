"""greater-than 提示集、01 参照集与按名词三划分数据构造。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from wspb.greater_than import CENTURIES, TEMPLATE
from wspb.ioi.data import filter_single_token

# 30 个自拟的可有持续时间的名词（带前导空格在 GPT-2 下均为单个 token）。
# 注：原文使用 FrameNet 的 120 个名词，本项目无该清单，故自拟并在此固定。
CANDIDATE_NOUNS: tuple[str, ...] = (
    "war",
    "siege",
    "conflict",
    "dynasty",
    "treaty",
    "reign",
    "drought",
    "occupation",
    "crisis",
    "campaign",
    "rebellion",
    "empire",
    "battle",
    "strike",
    "famine",
    "plague",
    "revolt",
    "blockade",
    "truce",
    "rule",
    "era",
    "regime",
    "expedition",
    "protest",
    "alliance",
    "recession",
    "embargo",
    "feud",
    "conquest",
    "invasion",
)

# 含 BOS 时的固定位置：
# [0]=BOS, [1]='The', [2]=' <noun>', [3]=' lasted', [4]=' from', [5]=' the',
# [6]=' year', [7]=' <XX>', [8]='<YY>', [9]=' to', [10]=' the', [11]=' year', [12]=' <XX>'
EXPECTED_SEQ_LEN = 13
NOUN_POS = 2
FIRST_XX_POS = 7
YY_POS = 8
LAST_XX_POS = 12


@dataclass(frozen=True)
class GreaterThanPrompt:
    """单条 greater-than 提示或对应的 01 参照提示。"""

    text: str
    noun: str
    century: int
    year_yy: int
    split: str
    is_ref: bool
    token_ids: tuple[int, ...]
    yy_pos: int = YY_POS


def get_two_digit_tokens(encode: Callable[[str], list[int]]) -> tuple[int, ...]:
    """返回 '00'..'99' 这 100 个无前导空格两位数字符串对应的单 token ID。"""
    token_ids: list[int] = []
    for y in range(100):
        text = f"{y:02d}"
        ids = encode(text)
        if len(ids) != 1:
            raise ValueError(f"两位数 {text!r} 不是单个 token：{ids}")
        token_ids.append(int(ids[0]))
    if len(set(token_ids)) != 100:
        raise ValueError("00..99 对应的 token ID 存在重复。")
    return tuple(token_ids)


def valid_year_pairs(
    encode: Callable[[str], list[int]],
    centuries: Sequence[int] = CENTURIES,
) -> list[tuple[int, int]]:
    """按原文与分词对齐规则筛选合格的 (XX, YY) 年份对。

    规则：
    1. XX ∈ centuries（默认 11..17），YY ∈ {02..98}；
    2. 排除 ' XXYY' 被分成单个 token 的年份（如 1280、1440），也排除 ' XXYY' 未按
       [' XX', 'YY'] 两段切分的年份（如 1102 -> [' 110', '2']），确保 XX 和 YY 各占
       一个固定位置 token 且与 01 参照集逐位置对齐；
    3. 每个世纪里再排除分词合格的最大与最小年份。
    """
    yy_tokens = get_two_digit_tokens(encode)
    tok_01 = yy_tokens[1]
    pairs: list[tuple[int, int]] = []

    for xx in centuries:
        xx_int = int(xx)
        xx_ids = encode(f" {xx_int}")
        if len(xx_ids) != 1:
            raise ValueError(f"世纪 ' {xx_int}' 不是单个 token：{xx_ids}")
        xx_tok = int(xx_ids[0])

        ref_year_ids = encode(f" {xx_int}01")
        if ref_year_ids != [xx_tok, tok_01]:
            raise ValueError(
                f"参照年份 ' {xx_int}01' 未分成 [' {xx_int}', '01']：{ref_year_ids}"
            )

        century_yys: list[int] = []
        for yy in range(2, 99):
            year_ids = encode(f" {xx_int}{yy:02d}")
            # 既排除单 token 年份，也排除非 [' XX', 'YY'] 的错位双 token 年份
            if len(year_ids) == 2 and year_ids[0] == xx_tok and year_ids[1] == yy_tokens[yy]:
                century_yys.append(yy)

        if len(century_yys) <= 2:
            raise ValueError(f"世纪 {xx_int} 合格年份不足 3 个，无法排除最大最小年份。")
        # 排除每个世纪里分词合格的最小和最大年份
        for yy in century_yys[1:-1]:
            pairs.append((xx_int, yy))

    return pairs


def build_prompt(
    encode: Callable[[str], list[int]],
    bos_id: int,
    noun: str,
    xx: int,
    yy: int,
    *,
    split: str,
    is_ref: bool = False,
) -> GreaterThanPrompt:
    """构造单条提示并严格断言整句长度与各关键槽位单 token 对齐。"""
    text = TEMPLATE.format(noun=noun, xx=int(xx), yy=int(yy))
    token_ids = (int(bos_id), *(int(t) for t in encode(text)))

    noun_ids = encode(" " + noun)
    xx_ids = encode(f" {int(xx)}")
    yy_ids = encode(f"{int(yy):02d}")
    if len(noun_ids) != 1:
        raise ValueError(f"名词 {noun!r} 带前导空格不是单 token：{noun_ids}")
    if len(xx_ids) != 1 or len(yy_ids) != 1:
        raise ValueError(f"年份 {xx}{yy:02d} 的 XX 或 YY 不是单 token。")

    if len(token_ids) != EXPECTED_SEQ_LEN:
        raise AssertionError(
            f"提示 token 长度不等于 {EXPECTED_SEQ_LEN}（实际 {len(token_ids)}）：{text!r}"
        )
    if token_ids[NOUN_POS] != int(noun_ids[0]):
        raise AssertionError(f"名词槽位未对齐：{text!r}")
    if token_ids[FIRST_XX_POS] != int(xx_ids[0]) or token_ids[LAST_XX_POS] != int(xx_ids[0]):
        raise AssertionError(f"XX 槽位未对齐：{text!r}")
    if token_ids[YY_POS] != int(yy_ids[0]):
        raise AssertionError(f"YY 槽位未对齐：{text!r}")

    return GreaterThanPrompt(
        text=text,
        noun=noun,
        century=int(xx),
        year_yy=int(yy),
        split=split,
        is_ref=bool(is_ref),
        token_ids=token_ids,
        yy_pos=YY_POS,
    )


def build_ref_prompts(
    encode: Callable[[str], list[int]],
    bos_id: int,
    prompts: Sequence[GreaterThanPrompt],
) -> list[GreaterThanPrompt]:
    """为一组提示构造一一对应的 01 参照集（把 YY 换成 01、其余不变）。"""
    refs: list[GreaterThanPrompt] = []
    for prompt in prompts:
        ref = build_prompt(
            encode,
            bos_id,
            prompt.noun,
            prompt.century,
            1,
            split=prompt.split,
            is_ref=True,
        )
        refs.append(ref)
    assert_paired_alignment(prompts, refs)
    return refs


def assert_aligned_prompts(
    prompts: Sequence[GreaterThanPrompt],
    ref_prompts: Sequence[GreaterThanPrompt] | None = None,
) -> int:
    """断言提示集（及可选参照集）全部具有一致的 token 长度与 yy_pos，返回序列长度。"""
    if not prompts:
        raise ValueError("提示集不能为空。")
    seq_len = len(prompts[0].token_ids)
    yy_pos = prompts[0].yy_pos
    for p in prompts:
        if len(p.token_ids) != seq_len:
            raise AssertionError(
                f"提示长度不一致：期望 {seq_len}，实际 {len(p.token_ids)}（{p.text!r}）"
            )
        if p.yy_pos != yy_pos:
            raise AssertionError(
                f"yy_pos 不一致：期望 {yy_pos}，实际 {p.yy_pos}（{p.text!r}）"
            )
    if ref_prompts is not None:
        if not ref_prompts:
            raise ValueError("参照集不能为空。")
        for r in ref_prompts:
            if len(r.token_ids) != seq_len:
                raise AssertionError(
                    f"参照提示长度不一致：期望 {seq_len}，实际 {len(r.token_ids)}（{r.text!r}）"
                )
            if r.yy_pos != yy_pos:
                raise AssertionError(
                    f"参照提示 yy_pos 不一致：期望 {yy_pos}，实际 {r.yy_pos}（{r.text!r}）"
                )
    return seq_len


def assert_paired_alignment(
    prompts: Sequence[GreaterThanPrompt],
    ref_prompts: Sequence[GreaterThanPrompt],
) -> int:
    """断言 prompts 与 01 参照集逐条等长，且仅在 yy_pos 一个位置上不同。"""
    seq_len = assert_aligned_prompts(prompts, ref_prompts)
    if len(prompts) != len(ref_prompts):
        raise AssertionError(
            f"主提示集与 01 参照集条数不同：{len(prompts)} vs {len(ref_prompts)}"
        )
    for idx, (p, r) in enumerate(zip(prompts, ref_prompts)):
        if r.year_yy != 1 or not r.is_ref:
            raise AssertionError(f"第 {idx} 条参照提示不是 01 参照：{r!r}")
        if p.noun != r.noun or p.century != r.century:
            raise AssertionError(f"第 {idx} 条主/参照提示的名词或世纪不匹配：{p!r} vs {r!r}")
        diff_positions = [
            pos for pos in range(seq_len) if p.token_ids[pos] != r.token_ids[pos]
        ]
        if diff_positions != [p.yy_pos]:
            raise AssertionError(
                f"第 {idx} 条主/参照提示的差异位置不是 [{p.yy_pos}]，实际为 {diff_positions}："
                f"{p.text!r} vs {r.text!r}"
            )
    return seq_len


def _allocate_counts(total: int, n_buckets: int) -> list[int]:
    """将 total 尽量均匀地分配给 n_buckets 个桶。"""
    base, rem = divmod(total, n_buckets)
    return [base + (1 if i < rem else 0) for i in range(n_buckets)]


def build_greater_than_splits(
    encode: Callable[[str], list[int]],
    bos_id: int,
    *,
    seed: int = 0,
    nouns: Sequence[str] | None = None,
    calib_n: int = 400,
    query_n: int = 200,
    eval_n: int = 400,
    noun_split_counts: tuple[int, int, int] = (10, 10, 10),
    centuries: Sequence[int] = CENTURIES,
) -> dict[str, dict[str, object]]:
    """按名词互不相交地构造 calib / query / eval 三份提示集及其对应的 01 参照集。

    返回字典，键为 'calib'、'query'、'eval'，每项包含：
    - 'nouns': list[str]
    - 'prompts': list[GreaterThanPrompt]
    - 'ref_prompts': list[GreaterThanPrompt]
    """
    raw_nouns = CANDIDATE_NOUNS if nouns is None else nouns
    single_nouns = filter_single_token(encode, raw_nouns)
    # 去重但保留原有顺序
    dedup_nouns = list(dict.fromkeys(single_nouns))
    need_nouns = sum(noun_split_counts)
    if len(dedup_nouns) < need_nouns:
        raise ValueError(
            f"单 token 名词不足：需要 {need_nouns} 个，实际只有 {len(dedup_nouns)} 个。"
        )

    year_pairs = valid_year_pairs(encode, centuries=centuries)
    rng = np.random.default_rng(seed)
    perm_idx = rng.permutation(len(dedup_nouns))
    shuffled_nouns = [dedup_nouns[int(i)] for i in perm_idx[:need_nouns]]

    n_c, n_q, n_e = noun_split_counts
    split_specs = (
        ("calib", shuffled_nouns[:n_c], int(calib_n)),
        ("query", shuffled_nouns[n_c : n_c + n_q], int(query_n)),
        ("eval", shuffled_nouns[n_c + n_q : n_c + n_q + n_e], int(eval_n)),
    )

    out: dict[str, dict[str, object]] = {}
    for split_name, split_nouns, target_n in split_specs:
        if target_n < 1:
            raise ValueError(f"{split_name} 条数必须为正整数，收到 {target_n}。")
        counts = _allocate_counts(target_n, len(split_nouns))
        if max(counts) > len(year_pairs):
            raise ValueError(
                f"{split_name} 单个名词需要 {max(counts)} 条，超过合格年份总数 {len(year_pairs)}。"
            )
        prompts: list[GreaterThanPrompt] = []
        for noun, k_per_noun in zip(split_nouns, counts):
            chosen_indices = rng.choice(len(year_pairs), size=k_per_noun, replace=False)
            for idx in chosen_indices:
                xx, yy = year_pairs[int(idx)]
                prompts.append(
                    build_prompt(
                        encode,
                        bos_id,
                        noun,
                        xx,
                        yy,
                        split=split_name,
                        is_ref=False,
                    )
                )
        ref_prompts = build_ref_prompts(encode, bos_id, prompts)
        out[split_name] = {
            "nouns": list(split_nouns),
            "prompts": prompts,
            "ref_prompts": ref_prompts,
        }

    return out


__all__ = [
    "CANDIDATE_NOUNS",
    "EXPECTED_SEQ_LEN",
    "NOUN_POS",
    "FIRST_XX_POS",
    "YY_POS",
    "LAST_XX_POS",
    "GreaterThanPrompt",
    "get_two_digit_tokens",
    "valid_year_pairs",
    "build_prompt",
    "build_ref_prompts",
    "assert_aligned_prompts",
    "assert_paired_alignment",
    "build_greater_than_splits",
]
