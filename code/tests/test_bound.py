"""wspb.bound 单元测试：toy_sum4 精确上限、暴力枚举自适应策略对照与辅助指标。"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from wspb.bound import blind_bound, blind_curve, oracle_rate, query_equivalent
from wspb.families.toy_sum4 import make_toy_sum4


def _brute_force_adaptive_bound_bitmask(
    success_sets: list[frozenset[int]],
    n_candidates: int,
    q: int,
) -> float:
    """暴力枚举全部 n_candidates^(2^(q+1)-1) 棵确定性自适应决策树（无剪枝、无 DP）。"""
    m = len(success_sets)
    if n_candidates == 0:
        return 0.0

    # 每个动作成功覆盖的版本位掩码（长度 m 位）
    full_mask = (1 << m) - 1
    action_masks = np.zeros(n_candidates, dtype=np.int64)
    for a in range(n_candidates):
        mask = 0
        for i, s_i in enumerate(success_sets):
            if a in s_i:
                mask |= 1 << i
        action_masks[a] = mask

    # depth=0 的全部策略：每个动作直接提交
    outcomes = action_masks.copy()
    for _ in range(q):
        # 枚举所有 (试改动作 a, 成功分支子策略 y, 失败分支子策略 n) 三元组
        a_m = action_masks[:, None, None]
        y_m = outcomes[None, :, None]
        n_m = outcomes[None, None, :]
        outcomes = ((a_m & y_m) | ((full_mask ^ a_m) & n_m)).reshape(-1)

    best_hits = max(int(mask).bit_count() for mask in outcomes.tolist())
    return best_hits / m


def _enumerate_explicit_trees(n_candidates: int, q: int):
    """显式生成所有深度为 q 的确定性决策树（叶子为提交动作 int，内部节点为 (trial_a, yes_tree, no_tree)）。"""
    if q == 0:
        yield from range(n_candidates)
        return
    subtrees = list(_enumerate_explicit_trees(n_candidates, q - 1))
    for a in range(n_candidates):
        for yes_t, no_t in itertools.product(subtrees, subtrees):
            yield (a, yes_t, no_t)


def _simulate_tree_on_version(tree, success_set: frozenset[int]) -> bool:
    """从根节点出发在单个版本上逐步模拟一次会话，返回最终提交是否成功。"""
    node = tree
    while isinstance(node, tuple):
        trial_a, yes_t, no_t = node
        node = yes_t if trial_a in success_set else no_t
    return node in success_set


def _brute_force_explicit_simulation(
    success_sets: list[frozenset[int]],
    n_candidates: int,
    q: int,
) -> float:
    """最直观的逐树逐版本模拟参考实现（适用于较小 n_candidates、q）。"""
    m = len(success_sets)
    best = 0
    for tree in _enumerate_explicit_trees(n_candidates, q):
        hits = sum(1 for s_i in success_sets if _simulate_tree_on_version(tree, s_i))
        if hits > best:
            best = hits
    return best / m


def test_toy_sum4_blind_curve_exact() -> None:
    task = make_toy_sum4(allow_zero_inputs=False)
    s_sets = task.success_sets()
    curve = blind_curve(s_sets, len(task.candidates), q_max=5)
    assert curve == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
    assert oracle_rate(s_sets) == 1.0


def test_toy_sum4_allow_zero_inputs_curve_all_ones() -> None:
    task = make_toy_sum4(allow_zero_inputs=True)
    s_sets = task.success_sets()
    curve = blind_curve(s_sets, len(task.candidates), q_max=5)
    assert curve == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert oracle_rate(s_sets) == 1.0


def test_blind_bound_matches_bruteforce_random_instances() -> None:
    rng = np.random.default_rng(2026)

    # 1. m <= 5, 候选 <= 5, q <= 2：与全量位掩码暴力枚举所有自适应策略逐一比对
    for trial in range(50):
        m = int(rng.integers(1, 6))
        n_cand = int(rng.integers(1, 6))
        prob = float(rng.uniform(0.0, 0.85))
        s_sets = [
            frozenset(a for a in range(n_cand) if rng.random() < prob)
            for _ in range(m)
        ]
        curve = blind_curve(s_sets, n_cand, q_max=2)
        for q in range(3):
            dp_val = blind_bound(s_sets, n_cand, q)
            bf_val = _brute_force_adaptive_bound_bitmask(s_sets, n_cand, q)
            assert dp_val == pytest.approx(bf_val, abs=1e-12), (
                f"Mismatch on trial={trial}, m={m}, n_cand={n_cand}, q={q}: dp={dp_val} vs bf={bf_val}"
            )
            assert curve[q] == pytest.approx(dp_val, abs=1e-12)

        # 单调性与 oracle 上界约束
        assert curve[0] <= curve[1] <= curve[2] <= oracle_rate(s_sets) + 1e-12

    # 2. 更小实例上再对照纯 Python 显式决策树模拟器（n_cand <= 3, q <= 2）
    for trial in range(15):
        m = int(rng.integers(1, 6))
        n_cand = int(rng.integers(1, 4))
        s_sets = [
            frozenset(a for a in range(n_cand) if rng.random() < 0.45)
            for _ in range(m)
        ]
        for q in range(3):
            dp_val = blind_bound(s_sets, n_cand, q)
            sim_val = _brute_force_explicit_simulation(s_sets, n_cand, q)
            assert dp_val == pytest.approx(sim_val, abs=1e-12)


def test_edge_cases_and_helpers() -> None:
    # 全部版本无解
    empty_sets = [frozenset(), frozenset(), frozenset()]
    assert blind_curve(empty_sets, 4, q_max=3) == [0.0, 0.0, 0.0, 0.0]
    assert oracle_rate(empty_sets) == 0.0

    # 部分版本无解
    partial = [frozenset({0}), frozenset(), frozenset({1, 2}), frozenset({1})]
    assert oracle_rate(partial) == 0.75
    assert blind_curve(partial, 3, q_max=2) == [0.5, 0.75, 0.75]

    # query_equivalent 边界测试
    curve = [0.25, 0.5, 0.75, 1.0, 1.0]
    assert query_equivalent(0.0, curve) == 0
    assert query_equivalent(0.25, curve) == 0
    assert query_equivalent(0.26, curve) == 1
    assert query_equivalent(0.75, curve) == 2
    assert query_equivalent(1.0, curve) == 3
    assert query_equivalent(1.01, curve) is None

    # 非法输入报错
    with pytest.raises(ValueError):
        blind_bound([], 3, 0)
    with pytest.raises(ValueError):
        blind_bound([frozenset({0})], 2, -1)
    with pytest.raises(ValueError):
        blind_bound([frozenset({3})], 3, 0)
    with pytest.raises(ValueError):
        oracle_rate([])
