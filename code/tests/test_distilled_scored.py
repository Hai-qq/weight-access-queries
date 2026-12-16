"""只在版本 0 或假数据上验收 lean 预注册的运行和判定入口。"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import inf
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_distilled_scored import analyze, quartiles  # noqa: E402
from run_distilled_scored import (  # noqa: E402
    BUDGET,
    EXTRA_BUDGET,
    METHODS,
    SEEDS,
    JobSpec,
    TaskInfo,
    _open_run_log,
    _read_run_log,
    build_jobs,
    discover_tasks,
    read_records,
    run_job,
    validate_task_grid,
)


@pytest.fixture(scope="module")
def tasks() -> list[TaskInfo]:
    return discover_tasks(ROOT)


def test_scored_lock_writes_nothing(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    runner = scripts / "run_distilled_scored.py"
    shutil.copyfile(ROOT / "scripts" / runner.name, runner)
    result = subprocess.run(
        [sys.executable, str(runner)], cwd=tmp_path,
        capture_output=True, encoding="utf-8", check=False, timeout=20,
    )
    assert result.returncode == 2
    assert "--allow-scored" in result.stderr
    assert not (tmp_path / "runs").exists()


def test_version_zero_runs_all_methods(tasks: list[TaskInfo]) -> None:
    task = next(task for task in tasks if task.task_id == "red_S2_R1_r2_01")
    jobs = [JobSpec(task, 0, method, 0, BUDGET) for method in METHODS]
    with ProcessPoolExecutor(max_workers=1) as pool:
        rows = list(pool.map(run_job, jobs))
    for row, job in zip(rows, jobs, strict=True):
        assert set(row) == {
            "task_id", "version_idx", "S", "r", "method", "seed", "budget", "success",
            "queries", "note", "wall_sec", "max_query_units", "evaluate_ok",
        }
        assert (row["task_id"], row["version_idx"], row["method"], row["seed"], row["budget"]) == job.key
        assert (row["S"], row["r"]) == ("S2", 2)
        assert row["success"] is True, row["note"]
        assert row["evaluate_ok"] is True
        assert 0 < row["queries"] <= BUDGET
        if job.method == "lean":
            assert 0 < row["max_query_units"] <= task.k
            assert "ambiguous=0" in row["note"]
        else:
            assert row["max_query_units"] is None

    exhausted = run_job(replace(jobs[0], budget=1))
    assert exhausted["success"] is False and exhausted["evaluate_ok"] is None
    assert exhausted["queries"] == 1 and exhausted["max_query_units"] == 0
    with pytest.raises(ValueError, match="只允许版本 0、1"):
        run_job(replace(jobs[0], version_idx=2))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_job_matrix_and_resume_key(tasks: list[TaskInfo], tmp_path: Path) -> None:
    validate_task_grid(tasks)
    with pytest.raises(ValueError, match="S4 r=5 找到 7/8 项"):
        validate_task_grid([task for task in tasks if task.task_id != "red_S4_R1_r5_08"])
    with pytest.raises(ValueError, match="S4 r=5 规格与预注册不符"):
        validate_task_grid([
            replace(task, task_id="red_S4_R1_r5_09") if task.task_id == "red_S4_R1_r5_08" else task
            for task in tasks
        ])
    jobs = build_jobs(tasks, SEEDS)
    assert {job.version_idx for job in jobs} == {2, 3}
    assert {job.task.r for job in jobs} == {1, 2, 3, 4, 5}
    assert len(jobs) == len({job.key for job in jobs}) == 2160
    heavy_jobs = [job for job in jobs if (job.task.scale, job.task.r) == ("S4", 5)]
    assert jobs[:len(heavy_jobs)] == heavy_jobs
    assert sum(job.budget == EXTRA_BUDGET for job in heavy_jobs) == 240
    assert {job.budget for job in jobs[len(heavy_jobs):]} == {BUDGET}

    path = tmp_path / "keys.jsonl"
    _write_jsonl(path, [
        {"task_id": "example", "version_idx": 2, "method": "lean", "seed": 0, "budget": BUDGET},
        {"task_id": "example", "version_idx": 2, "method": "lean", "seed": 1, "budget": BUDGET},
        {"task_id": "example", "version_idx": 2, "method": "lean", "seed": 0, "budget": EXTRA_BUDGET},
    ])
    assert set(read_records(path)) == {
        ("example", 2, "lean", 0, BUDGET), ("example", 2, "lean", 1, BUDGET),
        ("example", 2, "lean", 0, EXTRA_BUDGET),
    }


@pytest.mark.parametrize("tail", [b'{"task_id":', b""])
def test_resume_preserves_complete_rows(tmp_path: Path, tail: bytes) -> None:
    path = tmp_path / "resume.jsonl"
    first = {"task_id": "example", "version_idx": 2, "method": "lean", "seed": 0, "budget": BUDGET}
    first_line = json.dumps(first).encode("utf-8")
    path.write_bytes(first_line + (b"\n" + tail if tail else b""))
    second = dict(first, seed=1)
    with _open_run_log(path) as stream:
        assert list(_read_run_log(stream, path, resume=True).values()) == [first]
        stream.write((json.dumps(second) + "\n").encode("utf-8"))
    assert list(read_records(path).values()) == [first, second]


def test_resume_allows_only_one_writer(tmp_path: Path) -> None:
    path = tmp_path / "resume.jsonl"
    script = (
        "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
        "from run_distilled_scored import _open_run_log\n"
        "with _open_run_log(Path(sys.argv[2])): pass"
    )
    with _open_run_log(path):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", script, str(ROOT / "scripts"), str(path)],
            capture_output=True, encoding="utf-8", check=False, timeout=20,
        )
    assert result.returncode != 0
    assert "无法锁定" in result.stderr
    assert path.read_bytes() == b""


def _fake_rows(tasks: list[TaskInfo]) -> list[dict]:
    rows = []
    for task in tasks:
        for version in (2, 3):
            for seed in (0, 1, 2, 3, 4):
                for method, queries in (("lean", 100), ("raw_group_shrink", 200), ("raw_group_test", 300)):
                    if (task.scale, task.r) == ("S4", 4):
                        queries = (710 if version == 2 else 720) if method == "lean" else 1_000
                    rows.append({
                        "task_id": task.task_id, "version_idx": version, "S": task.scale, "r": task.r,
                        "method": method, "seed": seed, "budget": 20_000, "success": True, "queries": queries,
                        "note": "ambiguous=0", "wall_sec": 0.1,
                        "max_query_units": task.k if method == "lean" else None, "evaluate_ok": True,
                    })
    return rows


def _select(rows: list[dict], scale: str, r: int, method: str = "lean") -> list[dict]:
    return [row for row in rows if (row["S"], row["r"], row["method"]) == (scale, r, method)]


def _fail(row: dict) -> None:
    row.update(success=False, evaluate_ok=None, queries=row["budget"], note="ambiguous=0;budget_exhausted")


def _report(tmp_path: Path, rows: list[dict], tasks: list[TaskInfo], bounds: list[dict] | None = None) -> str:
    path = tmp_path / "fake.jsonl"
    _write_jsonl(path, rows)
    return analyze(read_records(path), tasks, bounds or [])


@pytest.mark.parametrize(
    "scenario, expected",
    [
        ("成立", ("成立", "成立", "成立", "成立", "成立")),
        ("不成立", ("不成立", "不成立", "不成立", "不成立", "不成立")),
        ("部分成立", ("成立", "成立", "成立", "不成立", "部分成立")),
        ("数据未齐", ("数据未齐", "数据未齐", "数据未齐", "数据未齐", "数据未齐")),
        ("仅 D3 不成立", ("成立", "成立", "不成立", "成立", "成立")),
    ],
)
def test_predict_and_decide(scenario: str, expected: tuple[str, ...], tasks: list[TaskInfo], tmp_path: Path) -> None:
    rows = _fake_rows(tasks)
    failed = _select(rows, "S2", 3)[0]
    if scenario in ("部分成立", "不成立"):
        _fail(failed)
    if scenario == "不成立":
        for row in _select(rows, "S2", 2) + _select(rows, "S4", 5)[:25]:
            row["queries"] = 200
    if scenario in ("不成立", "仅 D3 不成立"):
        for row in _select(rows, "S4", 4):
            row["queries"] = 716
    if scenario == "数据未齐":
        rows.remove(_select(rows, "S4", 4)[0])
        rows.remove(_select(rows, "S4", 5, "raw_group_shrink")[0])

    report = _report(tmp_path, rows, tasks)
    for label, verdict in zip(("D1", "D2", "D3", "D4", "总判定"), expected, strict=True):
        assert f"\n{label} {verdict}" in report
    if scenario in ("部分成立", "不成立"):
        assert f"{failed['task_id']} v{failed['version_idx']} seed={failed['seed']} q=20000" in report


def test_pair_thresholds_are_inclusive(tasks: list[TaskInfo], tmp_path: Path) -> None:
    rows = _fake_rows(tasks)
    for row in _select(rows, "S2", 2)[:14] + _select(rows, "S2", 3)[:14] + _select(rows, "S4", 5)[:24]:
        row["queries"] = 200
    report = _report(tmp_path, rows, tasks)
    assert "\nD2 成立" in report
    assert "已配对 520/520，更少 468（90.00%），更多 0（0.00%），相同 52（10.00%）" in report
    assert "已配对 80/80，更少 56（70.00%）" in report

    _select(rows, "S2", 2)[0]["queries"] = 100
    _select(rows, "S4", 5)[24]["queries"] = 200
    report = _report(tmp_path, rows, tasks)
    assert "\nD2 不成立" in report
    assert "已配对 520/520，更少 468（90.00%）" in report
    assert "已配对 80/80，更少 55（68.75%）" in report
    assert "\n总判定 部分成立" in report


def test_infinity_is_sorted_and_paired(tasks: list[TaskInfo], tmp_path: Path) -> None:
    assert quartiles([4, inf, 2, 1, 3]) == (2, 4)
    assert quartiles([inf, 10, 20, 30]) == (17.5, inf)
    assert quartiles([inf, inf]) == (inf, inf)
    rows = _fake_rows(tasks)
    for row in _select(rows, "S2", 2)[:21]:
        _fail(row)
    _fail(_select(rows, "S2", 2, "raw_group_shrink")[0])
    report = _report(tmp_path, rows, tasks)
    assert "D1 S2 r=2 lean 无穷，shrink 200，不成立" in report
    assert "更少 499（95.96%），更多 20（3.85%），相同 1（0.19%）" in report
    assert "lean 中位 无穷，Q1 100，Q3 无穷，最大 无穷，解出 19/40" in report
    assert "lean ÷ shrink Q1 0.5，Q3 无穷，未定义 1 对" in report


@pytest.mark.parametrize(
    "check, change",
    [
        ("K1", {"note": "ambiguous=2"}),
        ("K1", {"note": "verify_failed"}),
        ("K1", {"note": "ambiguous=0;evaluate_failed"}),
        ("K1", {"evaluate_ok": False}),
        ("K2", {"max_query_units": 10_000}),
        ("K2", {"max_query_units": None}),
    ],
)
def test_failed_check_suppresses_decisions(check: str, change: dict, tasks: list[TaskInfo], tmp_path: Path) -> None:
    rows = _fake_rows(tasks)
    _select(rows, "S2", 1)[0].update(change)
    report = _report(tmp_path, rows, tasks)
    assert f"\n{check} 未通过" in report
    assert "K 未通过，不报判定" in report
    assert "\n总判定 " not in report and "\nD3 " not in report
    assert "描述（20,000 次预算）" in report


def test_descriptions_follow_20k_failures_and_r1_bounds(tasks: list[TaskInfo], tmp_path: Path) -> None:
    rows = _fake_rows(tasks)
    _fail(_select(rows, "S2", 1)[0])
    baseline_rows = _select(rows, "S4", 5, "raw_group_test")
    _fail(baseline_rows[0])
    rows.append(dict(baseline_rows[0], budget=100_000, queries=30_000, success=True, evaluate_ok=True, note=""))
    rows.append(dict(baseline_rows[1], budget=100_000, queries=400))
    bound_tasks = [task for task in tasks if (task.scale, task.r) == ("S2", 1)]
    bounds = [
        {"task_id": bound_tasks[0].task_id, "R": "R1", "lb_expected": 10, "ub_total": 30, "theorem_u_ok": True},
        {"task_id": bound_tasks[1].task_id, "R": "R1", "lb_expected": 20, "ub_total": 90, "theorem_u_ok": False},
        {"task_id": bound_tasks[0].task_id, "R": "R0", "lb_expected": 80, "ub_total": 90, "theorem_u_ok": True},
    ]
    report = _report(tmp_path, rows, tasks, bounds)
    assert "\nD4 成立" in report
    assert "版本 2 lean 中位 710" in report and "版本 3 lean 中位 720" in report
    assert "定理 L 期望下界中位 15（2 个任务），定理 U 期望上界中位 30（1 个任务）" in report
    extra = report.split("100,000 次预算结果", 1)[1]
    assert "raw_group_test 加跑已读 2/80，其中 20,000 次未解出者 中位 30000，Q1 30000，Q3 30000，最大 30000，解出 1/1" in extra
    assert "q=400" not in extra

    rows[-1]["queries"] = 100_001
    report = _report(tmp_path, rows, tasks, bounds)
    assert "K2 未通过" in report and "查询数越界 1 条" in report


def test_empty_input_cli(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.touch()
    output = tmp_path / "summary.txt"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "analyze_distilled_scored.py"),
         "--input", str(empty), "--out", str(output)],
        capture_output=True, encoding="utf-8", check=False, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == output.read_text(encoding="utf-8")
    for label in ("D1", "D2", "D3", "D4", "总判定"):
        assert f"\n{label} 数据未齐" in result.stdout
