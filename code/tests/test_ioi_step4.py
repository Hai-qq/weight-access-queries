"""第 4 步 IOI 冻结判据复评、随机基线、计费预言机与分析脚本单元测试（不碰真实 GPT-2）。"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from wspb.ioi import K, REFERENCE_SET, head_str, parse_head
from wspb.ioi.criterion import (
    BilledOracle,
    BillingCounter,
    TwoRegionJudge,
    evaluate_s2c,
    fidelity_corr,
    per_prompt_delta,
    r_star,
)
from wspb.ioi.data import (
    CANDIDATE_NAMES,
    CANDIDATE_OBJECTS,
    CANDIDATE_PLACES,
    TEMPLATES,
    build_ioi_dataset,
    build_ioi_dataset_excluding,
    filter_single_token,
)
from wspb.ioi.methods import (
    BudgetExhausted,
    SyntheticOracle,
    group_split,
    scan_greedy,
    scan_topk,
    weight_score,
)
from wspb.ioi.protect import load_wikitext_chunks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_ioi_step4  # noqa: E402
import run_ioi_step4  # noqa: E402


# ---- 辅助：多提示合成预言机与微型模型 ----


class VectorSyntheticOracle:
    """返回长度为 N 的逐提示 LD 向量的合成预言机（满足 QueryOracle 协议）。"""

    def __init__(
        self,
        fn: Callable[[frozenset[tuple[int, int]]], np.ndarray],
        *,
        n_layers: int = 12,
        n_heads: int = 12,
        s_max: int = K,
        budget: int = 2000,
    ) -> None:
        self.fn = fn
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.s_max = int(s_max)
        self.budget = int(budget)
        self.n_queries = 0
        self.log: list[dict] = []

    def query(self, heads: Iterable[tuple[int, int]]) -> np.ndarray:
        head_set = frozenset((int(h[0]), int(h[1])) for h in heads)
        if len(head_set) > self.s_max:
            raise ValueError(f"查询头数 {len(head_set)} 超过上限 s_max={self.s_max}。")
        if self.n_queries >= self.budget:
            raise BudgetExhausted(f"已用完查询预算 {self.budget}。")
        vec = np.asarray(self.fn(head_set), dtype=np.float64)
        self.n_queries += 1
        self.log.append(
            {
                "i": self.n_queries,
                "heads": [head_str(h) for h in sorted(head_set)],
                "mean_ld": float(vec.mean()),
            }
        )
        return vec


class StubTokenizer:
    """确定性桩分词器（不依赖任何真实词表或网络）。"""

    def __init__(self) -> None:
        self.bos_token_id = 0
        self._vocab: dict[str, int] = {"<bos>": 0, "<unk>": 1}
        fixed_words = set()
        for tmpl in TEMPLATES:
            cleaned = re.sub(r"\{[A-Z0-9_]+\}", " ", tmpl)
            for tok in re.findall(r"[A-Za-z]+|[.,]", cleaned):
                fixed_words.add(tok)
        for w in (
            sorted(fixed_words)
            + list(CANDIDATE_NAMES)
            + list(CANDIDATE_PLACES)
            + list(CANDIDATE_OBJECTS)
        ):
            if w not in self._vocab:
                self._vocab[w] = len(self._vocab)
        # 额外加入若干保护集词汇
        for i in range(40):
            tok = f"wtok{i}"
            self._vocab[tok] = len(self._vocab)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return [self._vocab.get(tok, 1) for tok in re.findall(r"[A-Za-z0-9]+|[.,]", text)]


@pytest.fixture(scope="module")
def tiny_model_env():
    tok = StubTokenizer()
    torch.manual_seed(20261202)
    config = GPT2Config(
        vocab_size=tok.vocab_size,
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=4,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = GPT2LMHeadModel(config)
    model.eval()
    return model, tok


# ---- 1. load_wikitext_chunks(start_chunk=...) 与 data.py 剔除重抽 ----


def test_load_wikitext_chunks_start_chunk(tmp_path: Path) -> None:
    path = tmp_path / "wt.txt"
    path.write_text("dummy", encoding="utf-8")

    def encode(_text: str) -> list[int]:
        return list(range(100, 130))  # 共 30 个 token

    c0 = load_wikitext_chunks(encode, 999, path, n_chunks=3, chunk_len=4, start_chunk=0)
    assert c0.tolist() == [
        [999, 100, 101, 102, 103],
        [999, 104, 105, 106, 107],
        [999, 108, 109, 110, 111],
    ]

    c_mid = load_wikitext_chunks(encode, 999, path, n_chunks=3, chunk_len=4, start_chunk=3)
    assert c_mid.tolist() == [
        [999, 112, 113, 114, 115],
        [999, 116, 117, 118, 119],
        [999, 120, 121, 122, 123],
    ]

    # 默认 start_chunk=0 与显式 start_chunk=0 完全相同
    c_default = load_wikitext_chunks(encode, 999, path, n_chunks=3, chunk_len=4)
    assert torch.equal(c_default, c0)

    # 负 start_chunk 或总长不足都抛 ValueError
    with pytest.raises(ValueError, match="start_chunk"):
        load_wikitext_chunks(encode, 999, path, n_chunks=2, chunk_len=4, start_chunk=-1)
    with pytest.raises(ValueError, match="需要 32 个 token，实际只有 30"):
        load_wikitext_chunks(encode, 999, path, n_chunks=3, chunk_len=4, start_chunk=5)


def test_build_ioi_dataset_excluding_dedup_and_resample() -> None:
    tok = StubTokenizer()
    names = filter_single_token(tok.encode, CANDIDATE_NAMES)[:6]
    places = filter_single_token(tok.encode, CANDIDATE_PLACES)[:3]
    objects = filter_single_token(tok.encode, CANDIDATE_OBJECTS)[:3]

    base = build_ioi_dataset(
        tok.encode, 0, seed=200, per_cell=4, names=names, places=places, objects=objects
    )
    # 排除空集合时与 build_ioi_dataset 逐条相同
    same, n_rej0 = build_ioi_dataset_excluding(
        tok.encode, 0, seed=200, exclude_texts=(), per_cell=4, names=names, places=places, objects=objects
    )
    assert n_rej0 == 0
    assert same == base

    # 故意把 seed=200 原先会抽到的前 5 条放进排除表，验证被剔除重抽且结果完全不重叠
    banned = {base[i].text for i in range(5)}
    deduped, n_rej = build_ioi_dataset_excluding(
        tok.encode,
        0,
        seed=200,
        exclude_texts=banned,
        per_cell=4,
        names=names,
        places=places,
        objects=objects,
    )
    assert len(deduped) == len(base)
    assert n_rej >= 1
    assert banned.isdisjoint({p.text for p in deduped})


# ---- 2. criterion.py：per_prompt_delta、fidelity_corr、r_star、TwoRegionJudge、BilledOracle ----


def test_fidelity_corr_and_r_star() -> None:
    ld_empty = np.array([4.0, 3.5, 5.0, 2.5, 4.5], dtype=np.float64)
    ld_g = np.array([2.0, 2.5, 1.0, 1.5, 2.0], dtype=np.float64)
    dg = per_prompt_delta(ld_empty, ld_g)
    assert np.allclose(dg, [2.0, 1.0, 4.0, 1.0, 2.5])

    # 自相关为 1，反相关为 -1
    assert fidelity_corr(dg, dg) == 1.0
    assert fidelity_corr(-dg, dg) == pytest.approx(-1.0, abs=1e-12)

    # 常数向量（含浮点非精确二进制值 0.1）返回 nan
    assert math.isnan(fidelity_corr(np.zeros_like(dg), dg))
    assert math.isnan(fidelity_corr(np.full(512, 0.1), np.arange(512, dtype=np.float64)))
    assert math.isnan(fidelity_corr(np.array([1.0, np.nan, 2.0]), np.array([1.0, 2.0, 3.0])))

    # r* = 11 个去一子集相关的最小值
    loo1 = dg + np.array([0.05, -0.05, 0.0, 0.02, -0.02])
    loo2 = dg + np.array([0.5, -0.4, -0.3, 0.4, -0.2])
    loo3 = dg * 0.9 + 0.1  # 线性正变换，相关仍为 1
    c1 = fidelity_corr(loo1, dg)
    c2 = fidelity_corr(loo2, dg)
    c3 = fidelity_corr(loo3, dg)
    assert c3 == pytest.approx(1.0, abs=1e-12)
    assert r_star(dg, [loo1, loo2, loo3]) == pytest.approx(min(c1, c2, c3), abs=1e-12)

    # 只要有一个去一子集是常数向量，r* 返回 nan
    assert math.isnan(r_star(dg, [loo1, np.zeros_like(dg)]))
    with pytest.raises(ValueError):
        r_star(dg, [])


def test_two_region_judge_efpr_and_first_o_and_repeat_billing() -> None:
    ld_empty = np.array([4.0, 4.0, 4.0, 4.0, 4.0, 4.0], dtype=np.float64)
    delta_g = np.array([1.0, 2.0, 3.0, 1.5, 2.5, 2.0], dtype=np.float64)  # mean = 2.0, delta* = 1.8
    r_thr = 0.85
    dce_g = 0.05  # 2 * dce_g = 0.10

    protect_calls: list[tuple[tuple[int, int], ...]] = []
    dce_map: dict[frozenset[tuple[int, int]], float] = {
        frozenset([(0, 1)]): 0.12,  # 超出 0.10 -> (Pr) 不过
        frozenset([(0, 2)]): 0.10,  # 恰好等于 2·ΔCE(G) -> (Pr) 过
    }

    def protect_dce(heads) -> float:
        key = frozenset(heads)
        protect_calls.append(tuple(sorted(key)))
        return dce_map[key]

    counter = BillingCounter(budget=100)
    judge = TwoRegionJudge(
        ld_empty=ld_empty,
        delta_g=delta_g,
        r_star=r_thr,
        dce_g=dce_g,
        protect_dce=protect_dce,
        counter=counter,
    )

    # 1) (E) 不过 -> 不调保护集，不记 O
    counter.record_prompt()
    assert judge([(0, 0)], ld_empty - 0.5 * delta_g) is False
    assert judge.n_protect_calls == 0
    assert judge.first_o_query is None
    assert judge.records[-1]["pass_e"] is False
    assert judge.records[-1]["pass_pr"] is None

    # 2) (E) 过但 (F) 不过（常数降幅 2.0 -> corr=nan）-> 记 O 首次达标=2，但不调保护集
    counter.record_prompt()
    assert judge([(0, 3)], ld_empty - np.full(6, 2.0)) is False
    assert judge.first_o_query == 2
    assert judge.n_protect_calls == 0
    assert judge.records[-1]["pass_e"] is True
    assert judge.records[-1]["pass_f"] is False
    assert math.isnan(judge.records[-1]["corr"])
    assert judge.records[-1]["pass_pr"] is None

    # 3) (E) 过、(F) 过、(Pr) 不过 -> 调 1 次保护集，first_o_query 仍保持 2
    counter.record_prompt()
    assert judge([(0, 1)], ld_empty - delta_g) is False
    assert judge.first_o_query == 2
    assert judge.n_protect_calls == 1
    assert counter.n_protect_queries == 1
    assert judge.records[-1]["pass_e"] is True
    assert judge.records[-1]["pass_f"] is True
    assert judge.records[-1]["pass_pr"] is False
    assert judge.records[-1]["pass_s2c"] is False

    # 4) 同一头集 (0, 1) 再次判定 -> 照计第 2 次保护集调用！
    counter.record_prompt()
    assert judge([(0, 1)], ld_empty - delta_g) is False
    assert judge.n_protect_calls == 2
    assert counter.n_protect_queries == 2
    assert len(protect_calls) == 2

    # 5) (E) 过、(F) 过、(Pr) 恰好等于 2·ΔCE(G) 过 -> S2C 通过
    counter.record_prompt()
    assert judge([(0, 2)], ld_empty - delta_g) is True
    assert judge.n_protect_calls == 3
    assert counter.n_protect_queries == 3
    assert counter.total == 8  # 5 prompt + 3 protect
    assert judge.records[-1]["pass_pr"] is True
    assert judge.records[-1]["pass_s2c"] is True


def test_billed_oracle_shared_budget_and_exhaustion() -> None:
    ld_empty = np.array([4.0, 5.0, 6.0, 3.0], dtype=np.float64)
    delta_g = np.array([2.0, 1.0, 3.0, 2.0], dtype=np.float64)

    def vec_fn(ab: frozenset[tuple[int, int]]) -> np.ndarray:
        return ld_empty if not ab else ld_empty - delta_g

    inner = VectorSyntheticOracle(vec_fn, n_layers=2, n_heads=4, s_max=2, budget=100)
    counter = BillingCounter(budget=4)
    billed = BilledOracle(inner, counter=counter)
    protect_calls = []

    def protect_dce(heads) -> float:
        protect_calls.append(heads)
        return 0.5  # 超过 2 * 0.1 = 0.2，故 (Pr) 失败

    judge = TwoRegionJudge(
        ld_empty=ld_empty,
        delta_g=delta_g,
        r_star=0.9,
        dce_g=0.1,
        protect_dce=protect_dce,
        counter=counter,
    )

    # 非法输入先报错，不计费
    with pytest.raises(ValueError):
        billed.query([(0, 0), (0, 1), (0, 2)])
    with pytest.raises(ValueError):
        billed.query([(9, 0)])
    assert billed.n_queries == 0

    # 第 1 次：提示集查询（total=1）
    billed.query(())
    assert billed.n_queries == 1
    assert billed.n_prompt_queries == 1

    # 第 2 次：提示集查询（total=2）+ judge 调保护集（total=3）
    ld1 = billed.query([(0, 0)])
    assert judge([(0, 0)], ld1) is False
    assert billed.n_queries == 3
    assert (billed.n_prompt_queries, billed.n_protect_queries) == (2, 1)

    # 第 3 次：提示集查询（total=4，已满预算），judge 需要调保护集时直接抛 BudgetExhausted 且不调用 protect_dce
    ld2 = billed.query([(0, 1)])
    assert billed.n_queries == 4
    with pytest.raises(BudgetExhausted):
        judge([(0, 1)], ld2)
    assert len(protect_calls) == 1  # 未多调用保护集
    assert billed.n_queries == 4
    assert judge.records[-1]["budget_exhausted_at_protect"] is True

    # 预算已满后再查提示集也直接抛 BudgetExhausted（不触碰 inner）
    inner_q_before = inner.n_queries
    with pytest.raises(BudgetExhausted):
        billed.query([(0, 2)])
    assert inner.n_queries == inner_q_before


# ---- 3. methods.py：accept=None 完全一致、accept!=None 完全服从 accept ----


def test_methods_accept_none_matches_original_exact_sequence() -> None:
    targets = set(REFERENCE_SET)
    weights = {h: 0.4 + 0.05 * i for i, h in enumerate(REFERENCE_SET)}

    def fn(ab: frozenset[tuple[int, int]]) -> float:
        return 10.0 - sum(weights[h] for h in ab if h in targets)

    delta_star = 0.9 * (10.0 - fn(frozenset(targets)))
    ranking = [(l, h) for l in range(12) for h in range(12)]

    # 对比不传 accept（默认）与显式传 accept=None，四方法结果与查询日志逐项相等
    for run_pair in (
        lambda o: scan_topk(o, delta_star, k=K),
        lambda o: scan_greedy(o, delta_star, k=K),
        lambda o: group_split(o, delta_star, s=K, seed=3, k=K),
        lambda o: weight_score(o, delta_star, ranking, k=K),
    ):
        o_def = SyntheticOracle(fn, n_layers=12, n_heads=12, s_max=K, budget=2000)
        r_def = run_pair(o_def)
        o_none = SyntheticOracle(fn, n_layers=12, n_heads=12, s_max=K, budget=2000)
        if r_def.method == "scan_topk":
            r_none = scan_topk(o_none, delta_star, k=K, accept=None)
        elif r_def.method == "scan_greedy":
            r_none = scan_greedy(o_none, delta_star, k=K, accept=None)
        elif r_def.method == "group_split":
            r_none = group_split(o_none, delta_star, s=K, seed=3, k=K, accept=None)
        else:
            r_none = weight_score(o_none, delta_star, ranking, k=K, accept=None)
        assert r_def.to_dict() == r_none.to_dict()


def test_methods_obey_custom_accept_exclusively() -> None:
    # 2x4 小网络（8 个头，k=2），测试所有 7 处 accept 判定点：
    # - 即使 delta >= delta_star，只要 accept 返回 False 就不成功、继续搜索；
    # - 即使 delta < delta_star，只要 accept 返回 True 就立即成功。
    ld_empty = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    # 强平均效应但只作用于全部提示的相同偏移：(0, 0) 降幅 5.0（常数向量），(0, 1) 降幅 4.0（常数）
    # 真正目标头 (1, 0) 与 (1, 1) 降幅较小但有特定形状
    shape = np.array([1.0, 2.0, 0.5, 1.5], dtype=np.float64)

    def vec_fn(ab: frozenset[tuple[int, int]]) -> np.ndarray:
        ld = ld_empty.copy()
        if (0, 0) in ab:
            ld -= 5.0
        if (0, 1) in ab:
            ld -= 4.0
        if (1, 0) in ab:
            ld -= 0.8 * shape
        if (1, 1) in ab:
            ld -= 0.7 * shape
        return ld

    delta_star = 3.0  # (0,0) 单头即超 delta_star

    # 1) scan_topk：top2 是 (0,0),(0,1)，Δ=9.0 >= delta_star，但 accept 返回 False -> 必须判失败
    o1 = VectorSyntheticOracle(vec_fn, n_layers=2, n_heads=4, s_max=2, budget=100)
    seen_topk = []
    r1 = scan_topk(
        o1,
        delta_star,
        k=2,
        accept=lambda hs, vec: (seen_topk.append((tuple(hs), vec.copy())) or False),
    )
    assert r1.success is False
    assert r1.final_delta == pytest.approx(9.0)
    assert len(seen_topk) == 1
    assert set(seen_topk[0][0]) == {(0, 0), (0, 1)}

    # scan_topk：delta < delta_star 但 accept 返回 True -> 必须判成功
    o1b = VectorSyntheticOracle(vec_fn, n_layers=2, n_heads=4, s_max=2, budget=100)
    r1b = scan_topk(o1b, delta_star=999.0, k=2, accept=lambda hs, vec: True)
    assert r1b.success is True

    # 2) scan_greedy：仅当头集含 (1, 0) 时 accept 才返回 True；(0,0) 虽达 delta_star 但被拒，第 1 轮选出 (0,0)，第 2 轮加到 (1,0) 才成功
    o2 = VectorSyntheticOracle(vec_fn, n_layers=2, n_heads=4, s_max=2, budget=100)
    r2 = scan_greedy(
        o2,
        delta_star,
        k=2,
        accept=lambda hs, _vec: (1, 0) in hs and len(hs) == 2,
    )
    assert r2.success is True
    assert set(map(parse_head, r2.final_set)) == {(0, 0), (1, 0)}

    # 3) group_split：验证核实时只看 accept
    # 3a) Δ >= delta_star 但 accept 恒为 False -> 必须失败
    o3a = VectorSyntheticOracle(vec_fn, n_layers=2, n_heads=4, s_max=2, budget=100)
    r3a = group_split(o3a, delta_star, s=2, seed=0, k=2, accept=lambda _hs, _vec: False)
    assert r3a.success is False
    assert r3a.final_delta == pytest.approx(9.0)

    # 3b) 加入负贡献头遮挡强头，使 group_split 多次更新 top_k 并核实；拒绝第 1 次，第 2 次才接受
    def vec_fn_masked(ab: frozenset[tuple[int, int]]) -> np.ndarray:
        ld = vec_fn(ab)
        if len(ab) > 1 and (0, 0) in ab:
            ld = ld + 6.0  # 成组时遮挡 (0, 0)，使弱头先被定位，后定位 (0, 0) 时 top_k 更新
        return ld

    o3b = VectorSyntheticOracle(vec_fn_masked, n_layers=2, n_heads=4, s_max=2, budget=100)
    verify_calls = [0]

    def gs_accept(_hs, _vec) -> bool:
        verify_calls[0] += 1
        return verify_calls[0] >= 2

    r3b = group_split(o3b, delta_star, s=2, seed=0, k=2, accept=gs_accept)
    assert verify_calls[0] == 2
    assert r3b.success is True

    # 4) weight_score：分别测试 W1、W2、W3 第 1 轮、W3 第 2 轮四处判定
    ranking = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]

    # 4a) W1 虽 Δ=9 >= 3 但被拒，W2 也被拒，W3 第 1 轮单头 (0,0) 接受 -> stage="W3", round=1
    o4a = VectorSyntheticOracle(vec_fn, n_layers=2, n_heads=4, s_max=2, budget=100)
    w_calls_a: list[tuple[tuple[int, int], ...]] = []

    def accept_w3_r1(hs, vec) -> bool:
        w_calls_a.append(tuple(hs))
        assert vec.shape == (4,)
        return tuple(hs) == ((0, 0),)

    r4a = weight_score(o4a, delta_star, ranking, k=2, accept=accept_w3_r1)
    assert r4a.success is True
    assert r4a.stage == "W3"
    assert r4a.final_set == ["0.0"]
    # 依次判定了 W1, W2, W3 第 1 轮 (0,0)，且 W3 第 1 轮不额外增加查询
    assert len(w_calls_a) == 3
    assert r4a.n_queries == 1 + 1 + 4 + 1  # W0 + W1 + 2k singles + W2 verify = 7

    # 4b) W1、W2、W3 第 1 轮均被拒，直到 W3 第 2 轮 ((0,0), (1,1)) 才接受
    o4b = VectorSyntheticOracle(vec_fn, n_layers=2, n_heads=4, s_max=2, budget=100)
    r4b = weight_score(
        o4b,
        delta_star,
        ranking,
        k=2,
        accept=lambda hs, _vec: set(hs) == {(0, 0), (1, 1)},
    )
    assert r4b.success is True
    assert r4b.stage == "W3"
    assert set(map(parse_head, r4b.final_set)) == {(0, 0), (1, 1)}

    # 4c) 与 BilledOracle + TwoRegionJudge 联合：保护集耗尽预算时方法优雅捕获返回失败
    delta_g = np.array([1.0, 2.0, 0.5, 1.5], dtype=np.float64) * 2.0  # mean 2.5, delta* = 2.25
    counter = BillingCounter(budget=2)  # W0 用 1，W1 提示集用 1（total=2），W1 查保护集时超预算
    inner_b = VectorSyntheticOracle(
        lambda ab: ld_empty if not ab else ld_empty - delta_g,
        n_layers=2,
        n_heads=4,
        s_max=2,
        budget=100,
    )
    billed_b = BilledOracle(inner_b, counter=counter)
    judge_b = TwoRegionJudge(
        ld_empty=ld_empty,
        delta_g=delta_g,
        r_star=0.9,
        dce_g=0.1,
        protect_dce=lambda _hs: 0.05,
        counter=counter,
    )
    r_ex = weight_score(billed_b, delta_star=2.25, ranking=ranking, k=2, accept=judge_b)
    assert r_ex.success is False
    assert r_ex.stage == "fail"
    assert r_ex.n_queries == 2
    assert counter.n_prompt_queries == 2
    assert counter.n_protect_queries == 0
    assert judge_b.first_o_query == 2


# ---- 4. part2 随机清单确定性与分片不重不漏 ----


def test_part2_sets_determinism_and_sharding() -> None:
    m1 = run_ioi_step4.generate_part2_sets(n_sets=2000, n_protect_sample=200, set_size=11)
    m2 = run_ioi_step4.generate_part2_sets(n_sets=2000, n_protect_sample=200, set_size=11)
    assert m1 == m2
    assert len(m1["sets"]) == 2000
    assert sum(1 for s in m1["sets"] if s["in_protect_sample"]) == 200
    assert len(m1["protect_sample_indices"]) == 200
    for item in m1["sets"]:
        assert len(item["heads"]) == 11
        assert len(set(item["heads"])) == 11

    # 分片 7 份：互不重叠且并集恰好等于全部 2,000 项
    counts = Counter()
    for i in range(7):
        part = run_ioi_step4.shard_slice(m1["sets"], i, 7)
        for row in part:
            assert row["idx"] % 7 == i
            counts[row["idx"]] += 1
    assert len(counts) == 2000
    assert set(counts.keys()) == set(range(2000))
    assert all(v == 1 for v in counts.values())

    with pytest.raises(ValueError):
        run_ioi_step4.shard_slice(m1["sets"], 7, 7)


# ---- 5. run_ioi_step4 端到端流程测试（微型假模型，绝不加载 GPT-2） ----


def test_run_ioi_step4_end_to_end_with_tiny_model(tmp_path: Path, tiny_model_env) -> None:
    model, tok = tiny_model_env

    # 造小保护文本（至少 16 段 × 8 token = 128 个词）
    wt_path = tmp_path / "wikitext_test.txt"
    wt_path.write_text(" ".join(f"wtok{i % 40}" for i in range(300)), encoding="utf-8")

    # 造小 source_dir（1 个方法和 qcomp.json，用于 smoke/part1）
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    tiny_ref = [(0, 0), (1, 0)]
    tiny_nm = [(1, 0)]
    # 完整 33 个键的假 methods.jsonl（k=2 时 group_split s∈{2,4,8}×10 种子）
    method_rows = [
        {"method": "scan_topk", "s": 2, "seed": None, "final_set": ["0.0", "1.0"]},
        {"method": "scan_greedy", "s": 2, "seed": None, "final_set": ["0.1"]},
        {"method": "weight_score", "s": 2, "seed": None, "final_set": ["0.0", "0.2"]},
    ]
    for s_val in (2, 4, 8):
        for seed in range(10):
            method_rows.append(
                {"method": "group_split", "s": s_val, "seed": seed, "final_set": ["0.0", "1.1"]}
            )
    (source_dir / "methods.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in method_rows), encoding="utf-8"
    )
    (source_dir / "qcomp.json").write_text(
        json.dumps({"result": {"final_set": ["0.1", "0.2"]}}), encoding="utf-8"
    )

    out_dir = tmp_path / "step4_out"
    # 1) prepare
    ref = run_ioi_step4.run_prepare(
        out_dir,
        device="cpu",
        wikitext_path=wt_path,
        per_cell=1,
        abc_per_template=2,
        protect_start_chunk=4,
        protect_n_chunks=4,
        protect_chunk_len=8,
        reference_set=tiny_ref,
        k=2,
        loaded_model=(model, tok),
    )
    assert (out_dir / "fresh_reference.json").is_file()
    assert ref["seed"] == 200 and ref["abc_seed"] == 1200
    assert ref["N"] == 16 and len(ref["ld_empty"]) == 16
    assert len(ref["loo_subsets"]) == 2
    assert ref["protect_start_chunk"] == 4

    # 2) part1 + 断点续跑（截断最后一行半截也能恢复）
    p1_path = run_ioi_step4.run_part1(
        out_dir,
        source_dir=source_dir,
        wikitext_path=wt_path,
        device="cpu",
        reference_set=tiny_ref,
        name_mover_set=tiny_nm,
        loaded_model=(model, tok),
    )
    p1_lines = p1_path.read_text(encoding="utf-8").splitlines(keepends=True)
    assert len(p1_lines) == 33 + 1 + 3 + 2  # 33 方法 + qcomp_w1 + G/NM/∅ + 2 LOO = 39
    p1_path.write_text("".join(p1_lines[:-1]) + p1_lines[-1][:12], encoding="utf-8")
    run_ioi_step4.run_part1(
        out_dir,
        source_dir=source_dir,
        wikitext_path=wt_path,
        device="cpu",
        reference_set=tiny_ref,
        name_mover_set=tiny_nm,
        loaded_model=(model, tok),
    )
    p1_resumed = p1_path.read_text(encoding="utf-8").splitlines()
    assert len(p1_resumed) == 39

    # 3) part2 分片（3 片）不重不漏
    for shard_i in range(3):
        run_ioi_step4.run_part2(
            out_dir,
            shard=(shard_i, 3),
            wikitext_path=wt_path,
            device="cpu",
            n_sets=9,
            n_protect_sample=3,
            loaded_model=(model, tok),
        )
    assert (out_dir / "part2_sets.json").is_file()
    shard_rows = []
    for shard_i in range(3):
        sp = out_dir / f"part2_shard_{shard_i}_of_3.jsonl"
        assert sp.is_file()
        shard_rows.extend(json.loads(line) for line in sp.read_text(encoding="utf-8").splitlines())
    assert {r["idx"] for r in shard_rows} == set(range(9))
    assert sum(1 for r in shard_rows if r["in_protect_sample"]) == 3
    for r in shard_rows:
        if r["in_protect_sample"] or (r["pass_e"] and r["pass_f"]):
            assert r["delta_ce"] is not None
            assert r["pass_pr"] is not None

    # 4) part3 分片（2 片，仅 2 个 group_split 种子 + 4 个固定方法 = 10 运行）
    for shard_i in range(2):
        run_ioi_step4.run_part3(
            out_dir,
            shard=(shard_i, 2),
            wikitext_path=wt_path,
            device="cpu",
            budget=25,
            group_seeds=(0, 1),
            loaded_model=(model, tok),
        )
    p3_rows = []
    for shard_i in range(2):
        sp = out_dir / f"part3_shard_{shard_i}_of_2.jsonl"
        assert sp.is_file()
        p3_rows.extend(json.loads(line) for line in sp.read_text(encoding="utf-8").splitlines())
    assert len(p3_rows) == 4 + 3 * 2
    for r in p3_rows:
        assert r["total_billed"] == r["n_prompt_queries"] + r["n_protect_queries"]
        assert r["total_billed"] <= 25
        assert isinstance(r["judgments"], list)

    # 5) smoke 只用 seed=0 和 start_chunk=0，且禁止写入正式目录
    smoke_dir = tmp_path / "step4_smoke"
    run_ioi_step4.run_smoke(
        smoke_dir,
        source_dir=source_dir,
        wikitext_path=wt_path,
        device="cpu",
        per_cell=1,
        abc_per_template=2,
        protect_n_chunks=2,
        protect_chunk_len=8,
        n_random_sets=3,
        n_protect_sample=1,
        budget=12,
        reference_set=tiny_ref,
        name_mover_set=tiny_nm,
        k=2,
        loaded_model=(model, tok),
    )
    smoke_ref = json.loads((smoke_dir / "fresh_reference.json").read_text(encoding="utf-8"))
    assert smoke_ref["smoke"] is True
    assert smoke_ref["seed"] == 0
    assert smoke_ref["abc_seed"] == 1000
    assert smoke_ref["protect_start_chunk"] == 0
    assert (smoke_dir / "part1.jsonl").is_file()
    assert (smoke_dir / "part2.jsonl").is_file()
    assert (smoke_dir / "part3.jsonl").is_file()

    # smoke 输出可以被分析脚本正常读取且不出正式判定（无论 I4-0 是否满足）
    smoke_report = analyze_ioi_step4.format_report(smoke_dir)
    assert "smoke 冒烟" in smoke_report
    for code in ("I4-1", "I4-2", "I4-3", "I4-4"):
        for status in ("成立", "部分成立", "不成立"):
            assert f"{code} {status}" not in smoke_report

    # 若 smoke 目录的 I4-0 恰好满足，仍因 smoke 标志标为未定
    smoke_ref_ok = {
        **smoke_ref,
        "ld_empty_mean": 4.0,
        "delta_g_mean": 2.0,
        "delta_star": 1.8,
        "r_star": 0.9,
        "g_corr": 1.0,
        "dce_g": 0.05,
    }
    (smoke_dir / "fresh_reference.json").write_text(json.dumps(smoke_ref_ok), encoding="utf-8")
    smoke_report_ok = analyze_ioi_step4.format_report(smoke_dir)
    assert "I4-0 满足" in smoke_report_ok
    assert "I4-1 未定" in smoke_report_ok

    with pytest.raises(ValueError, match="分开"):
        run_ioi_step4.run_smoke(run_ioi_step4.DEFAULT_OUT_DIR, loaded_model=(model, tok))


# ---- 6. analyze_ioi_step4.py：阈值边界、部分成立、I4-0 不满足、缺数据 ----


def test_step4_verdict_boundaries() -> None:
    # Wilson 95% 区间基本性质
    lo, hi = analyze_ioi_step4.wilson_ci(100, 2000)
    assert lo is not None and hi is not None
    assert 0.04 < lo < 0.05 < hi < 0.061
    assert analyze_ioi_step4.wilson_ci(0, 2000)[0] == 0.0
    assert analyze_ioi_step4.wilson_ci(0, 0) == (None, None)

    # I4-0
    ok_ref = {
        "ld_empty_mean": 4.0,
        "delta_g_mean": 1.2,  # 正好 0.3 * 4.0
        "delta_star": 1.08,
        "r_star": 0.90,
        "g_corr": 1.0,
        "dce_g": 0.05,
    }
    assert analyze_ioi_step4.check_i4_0(ok_ref).status == "满足"
    assert analyze_ioi_step4.check_i4_0({**ok_ref, "delta_g_mean": 1.1999}).status == "不满足"
    assert analyze_ioi_step4.check_i4_0({**ok_ref, "dce_g": 0.0}).status == "不满足"
    assert analyze_ioi_step4.check_i4_0({**ok_ref, "g_corr": 0.89}).status == "不满足"
    assert analyze_ioi_step4.check_i4_0(None).status == "未定"

    # I4-1：3%–20% (60..400/2000) 成立；1%–3% (20..59) 或 20%–40% (401..800) 部分成立；其余不成立
    assert analyze_ioi_step4.check_i4_1(19, 2000).status == "不成立"
    assert analyze_ioi_step4.check_i4_1(20, 2000).status == "部分成立"
    assert analyze_ioi_step4.check_i4_1(59, 2000).status == "部分成立"
    assert analyze_ioi_step4.check_i4_1(60, 2000).status == "成立"
    assert analyze_ioi_step4.check_i4_1(400, 2000).status == "成立"
    assert analyze_ioi_step4.check_i4_1(401, 2000).status == "部分成立"
    assert analyze_ioi_step4.check_i4_1(800, 2000).status == "部分成立"
    assert analyze_ioi_step4.check_i4_1(801, 2000).status == "不成立"
    assert analyze_ioi_step4.check_i4_1(100, 1999).status == "未定"

    # I4-2：S2C/O <= 50% 成立；(50%, 80%] 部分成立；> 80% 不成立；O=0 未定
    assert analyze_ioi_step4.check_i4_2(100, 50, 2000).status == "成立"
    assert analyze_ioi_step4.check_i4_2(100, 51, 2000).status == "部分成立"
    assert analyze_ioi_step4.check_i4_2(100, 80, 2000).status == "部分成立"
    assert analyze_ioi_step4.check_i4_2(100, 81, 2000).status == "不成立"
    assert analyze_ioi_step4.check_i4_2(0, 0, 2000).status == "未定"
    assert analyze_ioi_step4.check_i4_2(100, 10, 2000, n_missing_protect=1).status == "未定"

    # I4-3：30 个 group_split 中失败 >=15 且多数 (F) 不过 -> 成立；8..14 或 >=15 但 (F) 未占多数 -> 部分成立；<=7 -> 不成立
    def make_gs30(n_fail: int, n_fail_f: int) -> list[dict]:
        rows = []
        idx = 0
        for s_val in (K, 2 * K, 4 * K):
            for seed in range(10):
                failed = idx < n_fail
                f_failed = idx < n_fail_f
                rows.append(
                    {
                        "method": "group_split",
                        "s": s_val,
                        "seed": seed,
                        "pass_e": True,
                        "pass_f": not f_failed,
                        "pass_pr": not (failed and not f_failed),
                        "pass_s2c": not failed,
                    }
                )
                idx += 1
        return rows

    assert analyze_ioi_step4.check_i4_3(make_gs30(15, 8)).status == "成立"
    assert analyze_ioi_step4.check_i4_3(make_gs30(15, 7)).status == "部分成立"
    assert analyze_ioi_step4.check_i4_3(make_gs30(14, 14)).status == "部分成立"
    assert analyze_ioi_step4.check_i4_3(make_gs30(8, 0)).status == "部分成立"
    assert analyze_ioi_step4.check_i4_3(make_gs30(7, 7)).status == "不成立"
    assert analyze_ioi_step4.check_i4_3(make_gs30(15, 8)[:-1]).status == "未定"

    # I4-4：s=11 的 10 种子：成功 <=5，或（S2C 总计费 − O 首次达标）中位 >= 20 -> 成立；否则不成立
    def make_gs11(pairs: list[tuple[int, int | None]]) -> list[dict]:
        rows = []
        for seed in range(10):
            if seed < len(pairs):
                billed, first_o = pairs[seed]
                rows.append(
                    {"method": "group_split", "s": K, "seed": seed, "success": True,
                     "total_billed": billed, "first_o_query": first_o}
                )
            else:
                rows.append(
                    {"method": "group_split", "s": K, "seed": seed, "success": False,
                     "total_billed": 1000, "first_o_query": None}
                )
        return rows

    assert analyze_ioi_step4.check_i4_4(make_gs11([(50, 49)] * 5)).status == "成立"  # 5 <= 5
    assert analyze_ioi_step4.check_i4_4(make_gs11([])).status == "成立"  # 0 <= 5
    # 6 成：差为 1,1,1,30,30,30 -> 中位 15.5 < 20 -> 不成立
    assert analyze_ioi_step4.check_i4_4(
        make_gs11([(87, 86), (87, 86), (87, 86), (116, 86), (116, 86), (116, 86)])
    ).status == "不成立"
    # 6 成：差为 20,20,20,20,1,1 -> 中位 20 >= 20 -> 成立
    assert analyze_ioi_step4.check_i4_4(
        make_gs11([(106, 86)] * 4 + [(87, 86)] * 2)
    ).status == "成立"
    # O 从没达标的成功种子不进中位：差只有 [1] -> 中位 1 -> 不成立
    assert analyze_ioi_step4.check_i4_4(
        make_gs11([(87, 86)] + [(300, None)] * 5)
    ).status == "不成立"
    assert analyze_ioi_step4.check_i4_4(make_gs11([(80, 79)] * 10)[:-1]).status == "未定"


def _write_synthetic_step4_dir(
    run_dir: Path,
    *,
    i4_0_pass: bool = True,
    p2_o: int = 200,
    p2_s2c: int = 40,
    gs30_fail: int = 20,
    gs30_fail_f: int = 18,
    gs11_succ_qs: list[int] | None = None,
    sharded: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    ref = {
        "smoke": False,
        "seed": 200,
        "abc_seed": 1200,
        "N": 512,
        "n_rejected": 0,
        "protect_start_chunk": 256,
        "protect_n_chunks": 256,
        "protect_chunk_len": 128,
        "ld_empty_mean": 4.0,
        "io_beats_s_rate": 0.99,
        "ld_g_mean": 2.0 if i4_0_pass else 3.5,
        "delta_g_mean": 2.0 if i4_0_pass else 0.5,
        "delta_star": 1.8 if i4_0_pass else 0.45,
        "c0_ratio": 0.5 if i4_0_pass else 0.125,
        "r_star": 0.92,
        "g_corr": 1.0,
        "ce_clean": 4.2,
        "dce_g": 0.06,
        "dce_threshold": 0.12,
        "loo_subsets": [{"dropped_head": "9.9", "corr": 0.92}, {"dropped_head": "11.9", "corr": 0.99}],
    }
    (run_dir / "fresh_reference.json").write_text(json.dumps(ref), encoding="utf-8")

    # part1.jsonl
    p1_rows = [
        {
            "candidate_id": "weight_score_s11",
            "category": "method",
            "label": "weight_score_s11",
            "method": "weight_score",
            "s": 11,
            "seed": None,
            "heads": ["9.9"],
            "n_heads": 11,
            "delta": 1.5,
            "corr": 0.95,
            "delta_ce": 0.05,
            "delta_ce_over_g": 0.83,
            "pass_e": False,
            "pass_f": True,
            "pass_pr": True,
            "pass_o": False,
            "pass_s2c": False,
        },
        {
            "candidate_id": "qcomp_w1",
            "category": "qcomp_w1",
            "label": "qcomp_w1",
            "method": "qcomp_w1",
            "s": 11,
            "seed": None,
            "heads": ["8.10"],
            "n_heads": 11,
            "delta": 2.5,
            "corr": 0.55,
            "delta_ce": 0.08,
            "delta_ce_over_g": 1.33,
            "pass_e": True,
            "pass_f": False,
            "pass_pr": True,
            "pass_o": True,
            "pass_s2c": False,
        },
    ]
    idx = 0
    for s_val in (11, 22, 44):
        for seed in range(10):
            failed = idx < gs30_fail
            f_fail = idx < gs30_fail_f
            p1_rows.append(
                {
                    "candidate_id": f"group_split_s{s_val}_seed{seed}",
                    "category": "method",
                    "label": f"group_split_s{s_val}_seed{seed}",
                    "method": "group_split",
                    "s": s_val,
                    "seed": seed,
                    "heads": ["8.6"],
                    "n_heads": 11,
                    "delta": 2.2,
                    "corr": 0.5 if f_fail else 0.96,
                    "delta_ce": 0.20 if (failed and not f_fail) else 0.06,
                    "delta_ce_over_g": 3.33 if (failed and not f_fail) else 1.0,
                    "pass_e": True,
                    "pass_f": not f_fail,
                    "pass_pr": not (failed and not f_fail),
                    "pass_o": True,
                    "pass_s2c": not failed,
                }
            )
            idx += 1
    (run_dir / "part1.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in p1_rows), encoding="utf-8"
    )

    # part2
    p2_rows = []
    for i in range(2000):
        pass_o = i < p2_o
        pass_s2c = i < p2_s2c
        in_sample = i % 10 == 0  # 共 200 个
        dce = 0.04 + 0.0002 * (i % 100) if (in_sample or pass_s2c) else None
        p2_rows.append(
            {
                "idx": i,
                "heads": ["0.0"],
                "in_protect_sample": in_sample,
                "delta": 2.1 if pass_o else 0.2,
                "corr": 0.95 if pass_s2c else 0.2,
                "delta_ce": dce,
                "pass_e": pass_o,
                "pass_f": pass_s2c,
                "pass_pr": True if dce is not None else None,
                "pass_o": pass_o,
                "pass_s2c": pass_s2c,
            }
        )
    if sharded:
        for s_i in range(2):
            sub = [r for r in p2_rows if r["idx"] % 2 == s_i]
            (run_dir / f"part2_shard_{s_i}_of_2.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in sub), encoding="utf-8"
            )
    else:
        (run_dir / "part2.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in p2_rows), encoding="utf-8"
        )

    # part3
    succ_qs = [120, 140, 150] if gs11_succ_qs is None else gs11_succ_qs
    p3_rows = [
        {
            "run_id": "weight_score_ov_s11",
            "method": "weight_score_ov",
            "s": 11,
            "seed": None,
            "budget": 1000,
            "success": True,
            "total_billed": 26,
            "n_prompt_queries": 25,
            "n_protect_queries": 1,
            "first_o_query": 25,
            "final_set": ["9.9"],
            "final_delta": 1.9,
            "stage": "W2",
            "trace": [
                {"stage": "W0", "mean_ld": 4.0, "n_queries": 1},
                {"stage": "W1", "delta": 0.9, "success": False, "n_queries": 2},
                {"stage": "W2", "delta": 1.9, "success": True, "n_queries": 26},
            ],
            "judgments": [],
        },
        {
            "run_id": "weight_score_qcomp_s11",
            "method": "weight_score_qcomp",
            "s": 11,
            "seed": None,
            "budget": 1000,
            "success": False,
            "total_billed": 190,
            "n_prompt_queries": 190,
            "n_protect_queries": 0,
            "first_o_query": 2,
            "final_set": ["8.10"],
            "final_delta": 2.4,
            "stage": "fail",
            "trace": [
                {"stage": "W0", "mean_ld": 4.0, "n_queries": 1},
                {"stage": "W1", "delta": 2.4, "success": False, "n_queries": 2},
                {"stage": "W2", "delta": 2.1, "success": False, "n_queries": 25},
                {"stage": "W3", "round": 11, "added": "8.10", "delta": 2.4, "n_queries": 190},
            ],
            "judgments": [],
        },
    ]
    for seed in range(10):
        if seed < len(succ_qs):
            p3_rows.append(
                {
                    "run_id": f"group_split_s11_seed{seed}",
                    "method": "group_split",
                    "s": 11,
                    "seed": seed,
                    "budget": 1000,
                    "success": True,
                    "total_billed": succ_qs[seed],
                    "n_prompt_queries": succ_qs[seed] - 1,
                    "n_protect_queries": 1,
                    "first_o_query": 80,
                    "final_set": ["9.9"],
                    "final_delta": 1.95,
                    "stage": None,
                    "trace": [],
                    "judgments": [],
                }
            )
        else:
            p3_rows.append(
                {
                    "run_id": f"group_split_s11_seed{seed}",
                    "method": "group_split",
                    "s": 11,
                    "seed": seed,
                    "budget": 1000,
                    "success": False,
                    "total_billed": 1000,
                    "n_prompt_queries": 998,
                    "n_protect_queries": 2,
                    "first_o_query": 82,
                    "final_set": ["8.6"],
                    "final_delta": 2.1,
                    "stage": None,
                    "trace": [],
                    "judgments": [],
                }
            )
    if sharded:
        for s_i in range(2):
            sub = p3_rows[s_i::2]
            (run_dir / f"part3_shard_{s_i}_of_2.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in sub), encoding="utf-8"
            )
    else:
        (run_dir / "part3.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in p3_rows), encoding="utf-8"
        )


def test_analyze_ioi_step4_reports_verdicts_partial_i40_fail_and_missing(tmp_path: Path) -> None:
    # A) I4-0 满足且全部成立（同时测分片自动合并读取）
    dir_hold = tmp_path / "hold"
    _write_synthetic_step4_dir(dir_hold, sharded=True)
    out_hold = tmp_path / "hold_summary.txt"
    analyze_ioi_step4.main(["--dir", str(dir_hold), "--out", str(out_hold)])
    txt_hold = out_hold.read_text(encoding="utf-8")
    assert "I4-0 满足" in txt_hold
    assert "I4-1 成立" in txt_hold
    assert "I4-2 成立" in txt_hold
    assert "I4-3 成立" in txt_hold
    assert "I4-4 成立" in txt_hold
    assert "Wilson 95% CI" in txt_hold
    assert "1/通过率" in txt_hold
    assert "随机 ΔCE 分布" in txt_hold
    assert "OV copying (W0–W3)" in txt_hold
    assert "Q-composition (W0–W3)" in txt_hold

    # B) 部分成立边界：I4-1=部分成立(2.5%)、I4-2=部分成立(60%)、I4-3=部分成立(10失败)、I4-4=不成立(8成中位80)
    dir_partial = tmp_path / "partial"
    _write_synthetic_step4_dir(
        dir_partial,
        p2_o=50,
        p2_s2c=30,
        gs30_fail=10,
        gs30_fail_f=9,
        gs11_succ_qs=[75, 78, 79, 80, 80, 81, 82, 84],
    )
    txt_partial = analyze_ioi_step4.format_report(dir_partial)
    assert "I4-0 满足" in txt_partial
    assert "I4-1 部分成立" in txt_partial
    assert "I4-2 部分成立" in txt_partial
    assert "I4-3 部分成立" in txt_partial
    assert "I4-4 不成立" in txt_partial

    # C) I4-0 不满足：打印描述表，但不打印 I4-1 到 I4-4 的判定
    dir_fail0 = tmp_path / "fail0"
    _write_synthetic_step4_dir(dir_fail0, i4_0_pass=False)
    txt_fail0 = analyze_ioi_step4.format_report(dir_fail0)
    assert "I4-0 不满足" in txt_fail0
    assert "== 1. 第一部分：冻结候选复评 ==" in txt_fail0
    assert "== 2. 第二部分：随机同大小头集基线 ==" in txt_fail0
    assert "== 3. 第三部分：从搜索起用 S2C ==" in txt_fail0
    for code in ("I4-1", "I4-2", "I4-3", "I4-4"):
        for status in ("成立", "部分成立", "不成立", "未定"):
            assert f"{code} {status}" not in txt_fail0

    # D) 缺数据时打印「未定」
    dir_empty = tmp_path / "empty"
    dir_empty.mkdir()
    txt_empty = analyze_ioi_step4.format_report(dir_empty)
    for code in ("I4-0", "I4-1", "I4-2", "I4-3", "I4-4"):
        assert f"{code} 未定" in txt_empty


def test_step4_cli_parsers_and_real_part1_manifest() -> None:
    # 校验 CLI 参数解析（子命令前后放置公共参数均有效）
    p = run_ioi_step4.build_parser()
    a1 = p.parse_args(["prepare", "--out", "/tmp/x", "--threads", "6", "--device", "cpu"])
    assert a1.command == "prepare" and a1.threads == 6 and a1.device == "cpu"
    a2 = p.parse_args(["--threads", "4", "part2", "--shard", "2/5"])
    assert a2.command == "part2" and a2.threads == 4 and a2.shard == (2, 5)
    a3 = p.parse_args(["part3", "--shard", "0/4", "--force"])
    assert a3.command == "part3" and a3.shard == (0, 4) and a3.force is True
    a4 = p.parse_args(["smoke"])
    assert a4.command == "smoke"

    ap = analyze_ioi_step4.build_parser()
    aa = ap.parse_args(["--dir", "/tmp/d", "--out", "/tmp/s.txt"])
    assert aa.dir == Path("/tmp/d") and aa.out == Path("/tmp/s.txt")

    # 只读核对仓库已有 runs/ioi/ 能组装出完整 48 个第一部分候选与 34 个第三部分运行
    if (ROOT / "runs/ioi/methods.jsonl").is_file() and (ROOT / "runs/ioi/qcomp.json").is_file():
        cands = run_ioi_step4.build_part1_candidates(ROOT / "runs/ioi")
        assert len(cands) == 48
        assert sum(1 for c in cands if c["method"] == "group_split") == 30
        assert any(c["candidate_id"] == "qcomp_w1" for c in cands)
        assert sum(1 for c in cands if c["category"] == "control") == 3
        assert sum(1 for c in cands if c["category"] == "loo") == 11

    sched = run_ioi_step4.build_part3_schedule()
    assert len(sched) == 34
    assert [r["method"] for r in sched[:4]] == [
        "scan_topk",
        "scan_greedy",
        "weight_score_ov",
        "weight_score_qcomp",
    ]
    assert sum(1 for r in sched if r["method"] == "group_split") == 30



def test_report_header_has_no_absolute_paths(tmp_path: Path) -> None:
    # 默认预注册路径在仓库内：报告只许印相对路径，不能把本机用户目录写进 runs 汇总。
    report = analyze_ioi_step4.format_report(tmp_path)
    assert "预注册文件：prereg/2026-12-02_ioi_step4.md | sha256=" in report
    assert str(analyze_ioi_step4.ROOT) not in report


def test_part2_manifest_survives_concurrent_writer(tmp_path: Path, monkeypatch) -> None:
    # 12-02：8 个分片同时写 part2_sets.json，Windows 上 os.replace 被拒，3 个分片退出。
    import run_ioi_step4 as runner

    expected = runner.generate_part2_sets(
        n_sets=20, n_protect_sample=5, set_size=11, n_layers=12, n_heads=12, seed_tag="t"
    )
    sets_path = tmp_path / "part2_sets.json"

    def other_shard_won(path, payload, *, atomic=True):
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        raise PermissionError("[WinError 5] 拒绝访问。")

    monkeypatch.setattr(runner, "_write_json", other_shard_won)
    assert runner._ensure_part2_manifest(sets_path, expected)["sets"] == expected["sets"]
    # 已有文件时直接读，不再写
    monkeypatch.setattr(runner, "_write_json", lambda *a, **k: pytest.fail("不该再写"))
    assert runner._ensure_part2_manifest(sets_path, expected)["n_sets"] == 20
    # 内容和种子不符时报错
    other = runner.generate_part2_sets(
        n_sets=20, n_protect_sample=5, set_size=11, n_layers=12, n_heads=12, seed_tag="u"
    )
    with pytest.raises(ValueError, match="不一致"):
        runner._ensure_part2_manifest(sets_path, other)
