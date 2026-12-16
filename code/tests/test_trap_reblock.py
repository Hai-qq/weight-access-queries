"""在合成版本块和会话上核对置换检验及 Holm 校正。"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from itertools import permutations, product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_trap_reblock as reblock  # noqa: E402
from analyze_trap_reblock import VersionBlock, holm_adjust, make_blocks, permutation_test, summarize  # noqa: E402
from analyze_trap_batch import session_id_of  # noqa: E402


@pytest.mark.parametrize("stratified", [True, False])
def test_exact_permutation_matches_brute_force(stratified: bool) -> None:
    blocks = [
        VersionBlock(1, -3, 0, 2), VersionBlock(1, -1, 1, 1), VersionBlock(1, -1, 0, 0),
        VersionBlock(1, 3, 2, 2), VersionBlock(2, -3, 1, 2), VersionBlock(2, -1, 0, 1),
        VersionBlock(2, 1, 0, 2), VersionBlock(2, 3, 2, 2),
    ]
    groups = defaultdict(list)
    for block in blocks:
        groups[block.spec if stratified else 0].append(block)
    permuted_sums = []
    for group in groups.values():
        labels = {permuted for permuted in permutations(block.score for block in group)}
        permuted_sums.append([sum(block.fail * score for block, score in zip(group, p)) for p in labels])
    observed = sum(block.fail * block.score for block in blocks)
    sums = [sum(parts) for parts in product(*permuted_sums)]
    result = permutation_test(blocks, stratified=stratified)
    assert result.exact
    assert result.statistic == observed / 40
    assert result.total == len(sums)
    assert result.extreme == sum(score >= observed for score in sums)
    assert result.p == result.extreme / result.total


def test_both_tests_are_exact_for_full_size_synthetic_blocks() -> None:
    blocks = [
        VersionBlock(spec, score, (spec + score + copy) % 3, 2)
        for spec in range(4) for score in (-3, -1, 1, 3) for copy in range(2)
    ]
    stratified = permutation_test(blocks, stratified=True)
    pooled = permutation_test(blocks, stratified=False)
    assert stratified.exact and stratified.total == 2520**4
    assert pooled.exact and pooled.total == math.factorial(32) // math.factorial(8)**4


def test_monte_carlo_fallback_is_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reblock, "EXACT_LIMIT", 0)
    monkeypatch.setattr(reblock, "MONTE_CARLO_TRIALS", 47)
    blocks = [VersionBlock(1, -3, 0, 2), VersionBlock(1, 3, 2, 2)]
    result = permutation_test(blocks, stratified=True)
    assert not result.exact and result.total == 47
    assert result.p == (result.extreme + 1) / 48
    assert result == permutation_test(blocks, stratified=True)


def test_holm_matches_hand_calculation() -> None:
    assert holm_adjust([0.030, 0.001, 0.140, 0.007, 0.040]) == pytest.approx(
        [0.090, 0.005, 0.140, 0.028, 0.090]
    )
    assert holm_adjust([0.8, 0.9]) == [1, 1]


def test_reblock_counts_valid_sessions_and_reports_batch_mismatch() -> None:
    curve_versions = [
        {"file": f"curve_{b}.pkl", "bin": f"B{b}", "spec": 1} for b in range(1, 5)
    ]
    curve = {
        (editor, session_id_of(entry)): mark
        for editor, marks in [("low", ["成", "报错", "成", "败"]), ("flash", ["无效", "成", "败", "败"])]
        for entry, mark in zip(curve_versions, marks)
    }
    assert make_blocks(curve_versions, curve) == [
        VersionBlock(1, -3, 0, 1),
        VersionBlock(1, -1, 0, 1),
        VersionBlock(1, 1, 1, 2),
        VersionBlock(1, 3, 2, 2),
    ]
    trap = {"file": "trap.pkl", "class": "disguised", "pair": "disguised_01"}
    control = {"file": "control.pkl", "class": "control", "pair": "disguised_01"}
    white = {
        (editor, session_id_of(entry)): mark
        for editor in ("low", "flash")
        for entry, mark in [(trap, "败"), (control, "成")]
    }
    tools = {(editor, session_id_of(trap, "white_tools")): "成" for editor in ("low", "flash")}
    report = summarize(curve_versions, curve, [trap, control], white, tools)
    assert "4 个版本，6 条有效会话" in report
    assert "Cochran–Armitage" in report
    assert report.count("原 p=0.5") == 4
    assert report.count("与论文不符") == 4
    assert report.count("配对 1，救回 1，变差 0") == 2
    assert "四项复现有 4 项待核对，末行按预注册阈值机械判定。" in report
    assert report.splitlines()[-1] == "预测 T 不成立"


def test_imputation_bounds_fill_only_invalid_and_error_sessions() -> None:
    curve_versions = [
        {"file": f"curve_{b}.pkl", "bin": f"B{b}", "spec": 1} for b in range(1, 5)
    ]
    curve = {
        (editor, session_id_of(entry)): mark
        for editor, marks in [("low", ["成", "报错", "成", "败"]), ("flash", ["无效", "成", "败", "败"])]
        for entry, mark in zip(curve_versions, marks)
    }
    # 全记成功：无效、报错变「成」，失败数不变，计入数补满。
    assert make_blocks(curve_versions, curve, impute="success") == [
        VersionBlock(1, -3, 0, 2),
        VersionBlock(1, -1, 0, 2),
        VersionBlock(1, 1, 1, 2),
        VersionBlock(1, 3, 2, 2),
    ]
    # 全记失败：两条被排除的会话各加一次失败。
    assert make_blocks(curve_versions, curve, impute="failure") == [
        VersionBlock(1, -3, 1, 2),
        VersionBlock(1, -1, 1, 2),
        VersionBlock(1, 1, 1, 2),
        VersionBlock(1, 3, 2, 2),
    ]
    with pytest.raises(ValueError):
        make_blocks(curve_versions, curve, impute="half")
    report = summarize(curve_versions, curve, [], {}, {})
    assert "无效、报错共 2 条的插补敏感性（枚举全部 4 种记法）" in report
    assert report.count("所有记法中最大") == 2
    assert "全记成功（8 条）" in report and "全记失败（8 条）" in report
