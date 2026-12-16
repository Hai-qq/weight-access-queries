"""IOI 主提示集、留出提示集与 ABC 参照集构造（DESIGN.md 5.18、5.19 节）。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

# 8 个 IOI 模板；ABBA: N1=A(IO), N2=B(S), N3=B；BABA: N1=B, N2=A, N3=B；ABC: N1=A, N2=B, N3=C
TEMPLATES: tuple[str, ...] = (
    "When {N1} and {N2} went to the {PLACE}, {N3} gave a {OBJECT} to",
    "When {N1} and {N2} were at the {PLACE}, {N3} handed a {OBJECT} to",
    "Then, {N1} and {N2} went to the {PLACE}. {N3} gave a {OBJECT} to",
    "Then, {N1} and {N2} had a long day at the {PLACE}. {N3} gave a {OBJECT} to",
    "After {N1} and {N2} arrived at the {PLACE}, {N3} gave a {OBJECT} to",
    "While {N1} and {N2} were working at the {PLACE}, {N3} gave a {OBJECT} to",
    "Afterwards, {N1} and {N2} went to the {PLACE}. {N3} handed a {OBJECT} to",
    "Friends {N1} and {N2} found a {OBJECT} at the {PLACE}. {N3} gave it to",
)

# 候选词清单（按固定顺序；正式使用前必须经 filter_single_token 筛选）
CANDIDATE_NAMES: tuple[str, ...] = (
    "Mary", "John", "Tom", "James", "Dan", "Sid", "Martin", "Amy", "Lisa", "Kate",
    "Paul", "Mark", "Michael", "David", "Sarah", "Laura", "Anna", "Emma", "Jessica", "Alice",
    "Bob", "Steve", "Jack", "Ben", "Sam", "Max", "Leo", "Rose", "Grace", "Ryan",
    "Kevin", "Jason", "Eric", "Brian", "Adam", "Chris", "Joe", "Peter", "Andrew", "George",
    "Henry", "Lucy", "Jane", "Helen", "Ruth", "Carl", "Frank", "Joseph", "Thomas", "William",
    "Robert", "Richard", "Charles", "Daniel", "Matthew", "Anthony", "Steven", "Nicole", "Rachel", "Emily",
    "Hannah", "Julia", "Victoria", "Edward", "Patrick", "Scott", "Tim", "Greg", "Jeff", "Josh",
    "Kyle", "Nathan", "Aaron", "Sean", "Ian", "Alex", "Jim", "Bill", "Sophie", "Claire",
    "Ellen", "Jennifer", "Elizabeth", "Megan", "Linda", "Susan", "Karen", "Nancy", "Lauren", "Rebecca",
)

CANDIDATE_PLACES: tuple[str, ...] = (
    "store", "garden", "restaurant", "school", "hospital", "office", "house", "station",
    "park", "market", "library", "beach", "museum", "church", "hotel", "cafe",
    "bank", "gym", "mall", "airport", "lake", "farm",
)

# 物品全部为辅音开头，配合模板里的 "a {OBJECT}"
CANDIDATE_OBJECTS: tuple[str, ...] = (
    "ring", "book", "bone", "drink", "snack", "basketball", "computer", "necklace",
    "kiss", "letter", "gift", "cake", "bottle", "pen", "phone", "bag",
    "hat", "card", "toy", "ball", "flower", "watch",
)

HELDOUT_TEMPLATES: tuple[str, ...] = (
    "Yesterday, {N1} and {N2} walked to the {PLACE}, and {N3} passed a {OBJECT} to",
    "As {N1} and {N2} sat in the {PLACE}, {N3} offered a {OBJECT} to",
    "Later, {N1} and {N2} met at the {PLACE}. {N3} brought a {OBJECT} to",
    "Once {N1} and {N2} reached the {PLACE}, {N3} showed a {OBJECT} to",
)
HELDOUT_NAMES: tuple[str, ...] = (
    "Oliver", "Harry", "Charlie", "Jacob", "Noah", "Ethan", "Liam", "Lucas", "Owen", "Luke",
    "Isaac", "Simon", "Victor", "Oscar", "Hugo", "Felix", "Ivan", "Dean", "Neil", "Roy",
    "Ray", "Ted", "Fred", "Olivia", "Ava", "Mia", "Chloe", "Ella", "Zoe", "Lily",
    "Ruby", "Amber", "Diana", "Maria", "Nina", "Tina", "Jill", "Beth", "Joan", "Eva",
    "Iris", "Wendy", "Holly", "Molly", "Kelly", "Paula", "Ann", "Jenny", "Gary", "Larry",
    "Bruce", "Harold", "Arthur", "Louis", "Philip", "Russell", "Wayne", "Alan", "Roger", "Keith",
)
HELDOUT_PLACES: tuple[str, ...] = (
    "kitchen", "forest", "river", "theater", "bakery", "clinic", "stadium", "harbor", "bar", "zoo",
    "castle", "temple", "pool", "bridge", "village", "camp", "hall", "court", "field", "shop",
)
HELDOUT_OBJECTS: tuple[str, ...] = (
    "cup", "knife", "box", "coin", "map", "key", "shirt", "lamp", "towel", "note",
    "picture", "plate", "sword", "guitar", "doll", "ticket", "basket", "jacket", "candle", "chair",
)


@dataclass(frozen=True)
class IOIPrompt:
    """单条 IOI 或 ABC 参照提示。"""

    text: str
    template_idx: int
    order: str
    io_name: str
    s_name: str
    c_name: str | None
    io_token: int
    s_token: int
    token_ids: tuple[int, ...]


def filter_single_token(
    encode: Callable[[str], list[int]],
    words: Sequence[str],
) -> list[str]:
    """保留前面带空格时编码为单个 token 的词，保持原有顺序。"""
    kept: list[str] = []
    for word in words:
        if len(encode(" " + word)) == 1:
            kept.append(word)
    return kept


def _validate_word_lists(
    encode: Callable[[str], list[int]],
    names: Sequence[str] | None,
    places: Sequence[str] | None,
    objects: Sequence[str] | None,
    *,
    min_names: int,
) -> tuple[list[str], list[str], list[str], dict[str, int]]:
    """校验筛选后的候选清单非空且每个词带前导空格均为单 token。"""
    if names is None or places is None or objects is None:
        raise ValueError(
            "必须先用 filter_single_token 筛选 names、places、objects 并显式传入。"
        )
    name_list = list(names)
    place_list = list(places)
    object_list = list(objects)
    if len(name_list) < min_names:
        raise ValueError(f"筛选后的名字至少需要 {min_names} 个，当前只有 {len(name_list)} 个。")
    if not place_list:
        raise ValueError("筛选后的地点清单不能为空。")
    if not object_list:
        raise ValueError("筛选后的物品清单不能为空。")

    name_tokens: dict[str, int] = {}
    for w in name_list:
        ids = encode(" " + w)
        if len(ids) != 1:
            raise ValueError(f"名字 {w!r} 带空格后不是单 token: {ids}")
        name_tokens[w] = int(ids[0])
    for w in place_list:
        ids = encode(" " + w)
        if len(ids) != 1:
            raise ValueError(f"地点 {w!r} 带空格后不是单 token: {ids}")
    for w in object_list:
        ids = encode(" " + w)
        if len(ids) != 1:
            raise ValueError(f"物品 {w!r} 带空格后不是单 token: {ids}")
    return name_list, place_list, object_list, name_tokens


def _assert_same_template_length(prompts: Sequence[IOIPrompt]) -> dict[int, int]:
    """断言同一模板下全部提示的 token 长度相同，并返回 {模板号: 长度}。"""
    lengths: dict[int, int] = {}
    for p in prompts:
        t_len = len(p.token_ids)
        if p.template_idx not in lengths:
            lengths[p.template_idx] = t_len
        elif lengths[p.template_idx] != t_len:
            raise AssertionError(
                f"模板 {p.template_idx} 出现不一致的 token 长度："
                f"期望 {lengths[p.template_idx]}，实际 {t_len}（提示：{p.text!r}）"
            )
    return lengths


def assert_aligned_templates(
    ioi_prompts: Sequence[IOIPrompt],
    abc_prompts: Sequence[IOIPrompt],
) -> dict[int, int]:
    """断言主提示集（ABBA/BABA）与参照集（ABC）在同一模板下长度一致。"""
    ioi_lens = _assert_same_template_length(ioi_prompts)
    abc_lens = _assert_same_template_length(abc_prompts)
    for t_idx, t_len in ioi_lens.items():
        if t_idx not in abc_lens:
            raise AssertionError(f"参照集缺少模板 {t_idx} 的提示。")
        if abc_lens[t_idx] != t_len:
            raise AssertionError(
                f"模板 {t_idx} 在主提示集与参照集的长度不一致："
                f"IOI={t_len}，ABC={abc_lens[t_idx]}"
            )
    return ioi_lens


def build_ioi_dataset(
    encode: Callable[[str], list[int]],
    bos_id: int,
    seed: int,
    per_cell: int = 32,
    names: Sequence[str] | None = None,
    places: Sequence[str] | None = None,
    objects: Sequence[str] | None = None,
    *,
    templates: Sequence[str] | None = None,
) -> list[IOIPrompt]:
    """构造 IOI 提示集：每模板各生成 per_cell 条 ABBA 和 BABA（默认共 512 条）。"""
    name_list, place_list, object_list, name_tokens = _validate_word_lists(
        encode, names, places, objects, min_names=2
    )
    rng = np.random.default_rng(seed)
    prompts: list[IOIPrompt] = []
    for template_idx, template in enumerate(TEMPLATES if templates is None else templates):
        for order in ("ABBA", "BABA"):
            for _ in range(per_cell):
                chosen = rng.choice(name_list, size=2, replace=False)
                io_name, s_name = str(chosen[0]), str(chosen[1])
                place = str(rng.choice(place_list))
                obj = str(rng.choice(object_list))
                if order == "ABBA":
                    n1, n2, n3 = io_name, s_name, s_name
                else:
                    n1, n2, n3 = s_name, io_name, s_name
                text = template.format(N1=n1, N2=n2, N3=n3, PLACE=place, OBJECT=obj)
                token_ids = (int(bos_id), *(int(t) for t in encode(text)))
                prompts.append(
                    IOIPrompt(
                        text=text,
                        template_idx=template_idx,
                        order=order,
                        io_name=io_name,
                        s_name=s_name,
                        c_name=None,
                        io_token=name_tokens[io_name],
                        s_token=name_tokens[s_name],
                        token_ids=token_ids,
                    )
                )
    _assert_same_template_length(prompts)
    return prompts


def build_abc_dataset(
    encode: Callable[[str], list[int]],
    bos_id: int,
    seed: int,
    per_template: int = 64,
    names: Sequence[str] | None = None,
    places: Sequence[str] | None = None,
    objects: Sequence[str] | None = None,
    *,
    templates: Sequence[str] | None = None,
) -> list[IOIPrompt]:
    """构造 ABC 参照集：每模板生成 per_template 条（默认共 512 条），名字互异。"""
    name_list, place_list, object_list, name_tokens = _validate_word_lists(
        encode, names, places, objects, min_names=3
    )
    rng = np.random.default_rng(seed)
    prompts: list[IOIPrompt] = []
    for template_idx, template in enumerate(TEMPLATES if templates is None else templates):
        for _ in range(per_template):
            chosen = rng.choice(name_list, size=3, replace=False)
            a_name, b_name, c_name = str(chosen[0]), str(chosen[1]), str(chosen[2])
            place = str(rng.choice(place_list))
            obj = str(rng.choice(object_list))
            text = template.format(N1=a_name, N2=b_name, N3=c_name, PLACE=place, OBJECT=obj)
            token_ids = (int(bos_id), *(int(t) for t in encode(text)))
            prompts.append(
                IOIPrompt(
                    text=text,
                    template_idx=template_idx,
                    order="ABC",
                    io_name=a_name,
                    s_name=b_name,
                    c_name=c_name,
                    io_token=name_tokens[a_name],
                    s_token=name_tokens[b_name],
                    token_ids=token_ids,
                )
            )
    _assert_same_template_length(prompts)
    return prompts


def build_ioi_dataset_excluding(
    encode: Callable[[str], list[int]],
    bos_id: int,
    seed: int,
    exclude_texts: Iterable[str],
    per_cell: int = 32,
    names: Sequence[str] | None = None,
    places: Sequence[str] | None = None,
    objects: Sequence[str] | None = None,
    *,
    templates: Sequence[str] | None = None,
    max_rejections: int = 100_000,
) -> tuple[list[IOIPrompt], int]:
    """构造 IOI 提示集；若提示与 exclude_texts 逐字相同则剔除并重抽，返回 (提示列表, 剔除条数)。"""
    name_list, place_list, object_list, name_tokens = _validate_word_lists(
        encode, names, places, objects, min_names=2
    )
    excluded = frozenset(exclude_texts)
    rng = np.random.default_rng(seed)
    prompts: list[IOIPrompt] = []
    n_rejected = 0
    for template_idx, template in enumerate(TEMPLATES if templates is None else templates):
        for order in ("ABBA", "BABA"):
            for _ in range(per_cell):
                while True:
                    chosen = rng.choice(name_list, size=2, replace=False)
                    io_name, s_name = str(chosen[0]), str(chosen[1])
                    place = str(rng.choice(place_list))
                    obj = str(rng.choice(object_list))
                    if order == "ABBA":
                        n1, n2, n3 = io_name, s_name, s_name
                    else:
                        n1, n2, n3 = s_name, io_name, s_name
                    text = template.format(N1=n1, N2=n2, N3=n3, PLACE=place, OBJECT=obj)
                    if text not in excluded:
                        break
                    n_rejected += 1
                    if n_rejected > max_rejections:
                        raise RuntimeError(
                            f"剔除重抽次数超过上限 {max_rejections}，候选提示空间可能已耗尽。"
                        )
                token_ids = (int(bos_id), *(int(t) for t in encode(text)))
                prompts.append(
                    IOIPrompt(
                        text=text,
                        template_idx=template_idx,
                        order=order,
                        io_name=io_name,
                        s_name=s_name,
                        c_name=None,
                        io_token=name_tokens[io_name],
                        s_token=name_tokens[s_name],
                        token_ids=token_ids,
                    )
                )
    _assert_same_template_length(prompts)
    return prompts, n_rejected


def group_by_template(prompts: Sequence[IOIPrompt]) -> dict[int, list[int]]:
    """按模板号分组，返回 {模板号: [数据集下标, ...]}。"""
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, p in enumerate(prompts):
        groups[p.template_idx].append(idx)
    return dict(sorted(groups.items()))


__all__ = [
    "TEMPLATES",
    "CANDIDATE_NAMES",
    "CANDIDATE_PLACES",
    "CANDIDATE_OBJECTS",
    "HELDOUT_TEMPLATES",
    "HELDOUT_NAMES",
    "HELDOUT_PLACES",
    "HELDOUT_OBJECTS",
    "IOIPrompt",
    "filter_single_token",
    "assert_aligned_templates",
    "build_ioi_dataset",
    "build_ioi_dataset_excluding",
    "build_abc_dataset",
    "group_by_template",
]
