"""用现场构造的双隐层任务核验平台证书与窗口 MILP。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wspb.families.patterns import PatternTaskSpec, PatternTerm
from wspb.families.redundant import make_redundant_task_with_meta
from wspb.nets import MLP
from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask, all_binary_inputs
from wspb.window_cert import plateau_certificate, window_layout, window_milp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_window_assumption import summarize  # noqa: E402


def _constructed(level: str) -> EditTask:
    spec = PatternTaskSpec(91, 4, (PatternTerm("count_1", -2), PatternTerm("adj_11", 3)), 1)
    seeds = {"R0": 20_261_202_101, "R1": 20_261_202_102, "D1": 20_261_202_103}
    task, _ = make_redundant_task_with_meta("S2", level, 2, spec, m=1, seed=seeds[level])
    return task


@pytest.mark.parametrize("level", ["R0", "R1", "D1"])
def test_constructed_plateau_and_no_counterexample(level: str) -> None:
    task = _constructed(level)
    assert len(window_layout(task, 0).count) == 1
    assert plateau_certificate(task, 0) == {
        "pass": True, "max_dev": 0.0, "failures": [],
        "checked_groups": 7 if level == "D1" else 4,
    }
    result = window_milp(task, 0)
    assert result["status"] == "infeasible"
    assert result["counterexamples"] == []


def test_certificate_detects_replica_that_cannot_saturate() -> None:
    task = _constructed("R0")
    unit = window_layout(task, 0).windows[0][0]
    w1 = task.versions[0].weights[0]
    column = np.flatnonzero(w1[unit])[0]
    w1[unit, column] = 1.125
    result = plateau_certificate(task, 0)
    assert not result["pass"]
    assert result["max_dev"] == 0.75
    assert any(f"h{unit}" in reason and "未饱和" in reason for reason in result["failures"])


def test_certificate_detects_cross_window_edge() -> None:
    task = _constructed("R1")
    layout = window_layout(task, 0)
    w2 = task.versions[0].weights[1]
    unit = layout.windows[0][0]
    row = np.flatnonzero(w2[:, unit])[0]
    w2[row, layout.count[0]] = 0.125
    result = plateau_certificate(task, 0)
    assert not result["pass"]
    assert any("跨窗口" in reason for reason in result["failures"])


def test_certificate_checks_shared_decoy_pair() -> None:
    task = _constructed("D1")
    unit = window_layout(task, 0).decoys[0][0]
    _, w2, w3 = task.versions[0].weights
    row = np.flatnonzero(w2[:, unit])[0]
    w3[0, row] *= 2
    result = plateau_certificate(task, 0)
    assert not result["pass"]
    assert result["max_dev"] > 0
    assert any("共用诱饵" in reason and "斜率" in reason for reason in result["failures"])


def _manual_task(
    coefficients: tuple[float, ...],
    removed_count: int,
    *,
    count_coeff: float | None = None,
    decoy_coeff: float | None = None,
) -> EditTask:
    # 每组的副本都只在 x=1 激活。不同组可实现相同的效应，便于构造反例。
    groups = [(2 * index, 2 * index + 1) for index in range(len(coefficients))]
    n_regular = len(groups)
    decoys = []
    supports = groups.copy()
    gains = list(coefficients)
    if decoy_coeff is not None:
        decoys = [(2 * index, 2 * index + 1) for index in range(n_regular, n_regular + removed_count)]
        groups.extend(decoys)
        supports.append(tuple(unit for group in decoys for unit in group))
        gains.append(decoy_coeff)
    h = 2 * len(groups)
    w2 = np.zeros((2 * len(supports) + (count_coeff is not None), h + (count_coeff is not None)))
    b2 = np.zeros(len(w2))
    w3 = np.zeros((1, len(w2)))
    for index, (support, gain) in enumerate(zip(supports, gains)):
        a, b = 2 * index, 2 * index + 1
        w2[a, support] = w2[b, support] = 2
        b2[b] = -1
        w3[0, a], w3[0, b] = gain, -gain
    if count_coeff is not None:
        groups.append((h,))
        w2[-1, h] = 1
        w3[0, -1] = count_coeff
    net = MLP([np.ones((w2.shape[1], 1)), w2, w3], [np.zeros(w2.shape[1]), b2, np.zeros(1)])
    inputs = all_binary_inputs(1)
    solution = tuple(range(2 * removed_count))
    orig = np.rint(net.forward(inputs).ravel())
    target = np.rint(apply_patch(net, Patch(zero_units=solution)).forward(inputs).ravel())
    level = "D1" if decoys else "R0"
    task = EditTask(
        f"red_S2_{level}_r2_99", "synthetic", 1, inputs, orig, target, target != orig,
        [net], ["identity"], "", "", {"zero_units_max": len(solution)}, [], solutions=[solution],
    )
    task.window_groups = [groups]
    task.decoy_groups = [decoys]
    return task


def test_window_milp_finds_and_verifies_alternative() -> None:
    task = _manual_task((1, 1, 2), 2)
    result = window_milp(task, 0)
    assert result["status"] == "counterexample"
    assert {
        "windows": [2], "decoy_windows": [], "count_unit": False, "units": [4, 5],
    } in result["counterexamples"]
    for example in result["counterexamples"]:
        assert task.evaluate(0, Patch(zero_units=example["units"]))["success"]


def test_window_milp_cuts_relaxed_half_integer() -> None:
    task = _manual_task((1.5, 1.0), 1)
    assert not task.evaluate(0, Patch(zero_units=(2, 3)))["success"]
    without_cuts = window_milp(task, 0, max_cuts=0)
    assert without_cuts["status"] == "timeout"
    result = window_milp(task, 0)
    assert result["status"] == "infeasible"
    assert result["counterexamples"] == []
    assert result["n_cuts"] == 1


def test_window_milp_count_singleton_has_cost_one() -> None:
    task = _manual_task((2,), 1, count_coeff=2)
    result = window_milp(task, 0)
    assert result["status"] == "counterexample"
    assert result["counterexamples"] == [{
        "windows": [], "decoy_windows": [], "count_unit": True, "units": [2],
    }]


def test_window_milp_decoy_overlap_requires_both_windows() -> None:
    task = _manual_task((1, 1), 2, decoy_coeff=2)
    assert plateau_certificate(task, 0)["pass"]
    for units in ((4, 5), (6, 7)):
        assert not task.evaluate(0, Patch(zero_units=units))["success"]
    result = window_milp(task, 0)
    assert result["status"] == "counterexample"
    assert {
        "windows": [], "decoy_windows": [0, 1], "count_unit": False, "units": [4, 5, 6, 7],
    } in result["counterexamples"]


@pytest.mark.parametrize("task_id", ["red_S2_R1_r1_99", "red_S2_RT_r2_99"])
def test_window_checks_reject_unsupported_tasks(task_id: str) -> None:
    task = _manual_task((2,), 1)
    task.task_id = task_id
    for check in (plateau_certificate, window_milp):
        with pytest.raises(ValueError, match="R0、R1 或 D1"):
            check(task, 0)


def test_window_cli_parallel_and_resume(tmp_path: Path) -> None:
    task = _constructed("R0")
    task.versions.append(task.versions[0].copy())
    task.solutions.append(task.solutions[0])
    data = tmp_path / "data"
    task.save(data / f"{task.task_id}.pkl")
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_window_assumption.py"
    output, summary = tmp_path / "out.jsonl", tmp_path / "summary.txt"
    command = [
        sys.executable, str(script), "--data-dirs", str(data), "--jobs", "2",
        "--out", str(output), "--summary", str(summary),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
    content = output.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in content.splitlines()]
    assert sorted(row["version_idx"] for row in rows) == [0, 1]
    assert all(row["a1_pass"] and row["a2_status"] == "infeasible" for row in rows)
    assert all((row["U"], row["d"], row["k"]) == (3, 3, 6) for row in rows)
    assert summary.read_text(encoding="utf-8").splitlines()[-1] == "A 成立"
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
    assert output.read_text(encoding="utf-8") == content


def test_a1_failure_counts_as_undetermined(tmp_path: Path) -> None:
    records = [{
        "task_id": "synthetic", "version_idx": 0, "level": "R0", "r": 2,
        "a1_pass": False, "a1_max_dev": 0.1, "a1_failures": ["副本未饱和"],
        "a2_status": "infeasible",
    }]
    summary = summarize(records, {"synthetic": tmp_path})
    assert "两项均通过 0" in summary
    assert "synthetic v0　副本未饱和，(A) 未证" in summary
    assert "A1 未通过的版本按预注册和 A2 超时同档，记为未定。" in summary
    # 预注册：A2 以 A1 为前提，A1 不过就算未定，整体判「部分成立」
    assert summary.splitlines()[-1] == "A 部分成立"


def test_summary_prints_repo_relative_directory() -> None:
    # 汇总在远程 PC 上生成过带 Windows 用户目录的绝对路径；只许写仓库内相对路径。
    from check_window_assumption import ROOT

    records = [{
        "task_id": "synthetic", "version_idx": 0, "level": "R0", "r": 2,
        "a1_pass": True, "a1_max_dev": 0.0, "a1_failures": [], "a2_status": "infeasible",
    }]
    summary = summarize(records, {"synthetic": ROOT / "data" / "redundant"})
    assert "\ndata/redundant　1 个版本" in summary
    assert str(ROOT) not in summary
