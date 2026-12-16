"""核对 MILP 的唯一性结论、取整边界和预注册判定。"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wspb.nets import MLP
from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask, all_binary_inputs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_uniqueness as uniqueness  # noqa: E402


def make_task(net: MLP, reference: tuple[int, ...], k: int) -> EditTask:
    inputs = all_binary_inputs(net.n_inputs)
    orig = np.rint(net.forward(inputs).ravel()).astype(np.int64)
    target = np.rint(apply_patch(net, Patch(zero_units=reference)).forward(inputs).ravel()).astype(np.int64)
    return EditTask(
        task_id="sweep_S3_L25_d0_test",
        family="test",
        n_inputs=net.n_inputs,
        inputs=inputs,
        orig_fn=orig,
        target_fn=target,
        target_mask=orig != target,
        versions=[net],
        version_kind=["test"],
        goal_text="",
        rule_text="",
        allowed={"zero_units_max": k},
        candidates=[],
        solutions=[reference],
    )


def replicate_input(weights: list[float]) -> MLP:
    return MLP([np.ones((len(weights), 1)), np.array([weights])], [np.zeros(len(weights)), np.zeros(1)])


def test_unique() -> None:
    task = make_task(replicate_input([2, 1]), (0,), 1)
    result = uniqueness.check_version(task, 0)
    assert result["status"] == "unique"
    assert result["n_extra_solutions"] == 0


def test_multiple_identical_units() -> None:
    task = make_task(replicate_input([1, 1]), (0,), 1)
    result = uniqueness.check_version(task, 0)
    assert result["status"] == "multiple"
    assert result["n_extra_solutions"] == 1
    assert result["extra_solutions"] == [[1]]


def test_exact_cut_preserves_superset() -> None:
    task = make_task(replicate_input([2, 0]), (0,), 2)
    result = uniqueness.check_version(task, 0)
    assert result["status"] == "multiple"
    assert result["extra_solutions"] == [[0, 1]]


def test_rounding_boundary_is_counted_and_excluded() -> None:
    # 清 1 后输出 1.5，恰好落在容差内，但 np.rint(1.5) 为 2，目标是 1。
    task = make_task(replicate_input([1.5, 1]), (0,), 1)
    assert not task.evaluate(0, Patch(zero_units=(1,)))["success"]
    result = uniqueness.check_version(task, 0)
    assert result["status"] == "unique"
    assert result["extra_solutions"] == []
    assert result["n_false_candidates"] == 1


@pytest.mark.parametrize(("hidden_width", "reference"), [(8, ()), (12, (0, 2))])
def test_matches_exhaustive_search(hidden_width: int, reference: tuple[int, ...]) -> None:
    rng = np.random.default_rng(42)
    net = MLP(
        [rng.integers(-2, 3, size=(hidden_width, 3)), rng.integers(-3, 4, size=(1, hidden_width)) / 2],
        [rng.integers(-1, 2, size=hidden_width), np.zeros(1)],
    )
    k = 3
    task = make_task(net, reference, k)
    expected = {
        units
        for size in range(k + 1)
        for units in combinations(range(hidden_width), size)
        if units != reference and task.evaluate(0, Patch(zero_units=units))["success"]
    }
    result = uniqueness.check_version(task, 0, max_solutions=400)
    assert result["status"] == ("multiple" if expected else "unique")
    assert result["n_extra_solutions"] == len(expected)
    assert {tuple(units) for units in result["extra_solutions"]} == expected


def test_skips_inexact_threshold() -> None:
    task = make_task(replicate_input([2, 1]), (0,), 1)
    task.protect_acc = 0.99
    task.solutions = None
    assert uniqueness.check_version(task, 0)["status"] == "skipped"


def test_timeout_witness_still_refutes_u1(monkeypatch, capsys) -> None:
    task = make_task(replicate_input([1, 1]), (0,), 1)
    monkeypatch.setattr(uniqueness, "milp", lambda *args, **kwargs: SimpleNamespace(status=1, x=np.array([0, 1])))
    result = uniqueness.check_version(task, 0)
    assert result["status"] == "timeout"
    assert result["extra_solutions"] == [[1]]
    uniqueness.report([result])
    last_line = capsys.readouterr().out.splitlines()[-1]
    assert "不成立" in last_line
    assert "已证多解 1 个版本" in last_line


def test_incomplete_report_cannot_confirm_u1(capsys) -> None:
    task = make_task(replicate_input([2, 1]), (0,), 1)
    uniqueness.report([uniqueness.check_version(task, 0)])
    last_line = capsys.readouterr().out.splitlines()[-1]
    assert "有未判完" in last_line
    assert "缺行 63" in last_line
