"""用假会话验证 R5 扩样计划、统计和预注册判定。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_r5_expand as analysis
import make_r5expand_plan as plan
from analyze_black_tools import read_jsonl


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def result(runs, row, success=True, n=3000, suffix="", **extra):
    path = runs / plan.EXP / (row["session_id"] + suffix) / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"condition": row["condition"], "success": success, "n_queries": n}
    path.write_text(json.dumps({**record, **extra}), encoding="utf-8")
    return path


def verdict(report, name):
    section = report.split(f"预注册判定（{analysis.PREREG}）\n", 1)[1]
    return next(line for line in section.splitlines() if line.startswith(f"{name} "))


@pytest.fixture
def complete(tmp_path):
    rows = plan.main_rows()
    for row in rows:
        result(tmp_path, row)
    return rows


def arm(rows, editor, condition):
    return [row for row in rows if row["editor"] == plan.EDITORS[editor] and row["condition"] == condition]


def write_lean(runs, rows, n):
    task_ids = dict.fromkeys(Path(row["task_path"]).stem for row in rows)
    records = [
        dict(task_id=task_id, version_idx=1, budget=20000, variant="lean", success=True, queries=n)
        for task_id in task_ids
    ]
    write_jsonl(runs / "distilled/results.jsonl", records + [
        {**record, **changes}
        for record in records
        for changes in (dict(version_idx=0), dict(budget=100000), dict(variant="faithful"))
    ])


def test_plan_order_and_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "ROOT", tmp_path)
    plan.main([])
    exp_dir = tmp_path / "runs" / plan.EXP
    rows = read_jsonl(exp_dir / "plan.jsonl")
    expected = [
        f"r5x_{spec:02d}_v1_{editor}_{condition}_{repeat}"
        for spec in range(1, 9)
        for editor, repeat in (("eg", "a"), ("eg", "b"), ("ec", "a"))
        for condition in ("white", "black")
    ]
    assert len(rows) == len(set(expected)) == 48
    assert [row["session_id"] for row in rows] == expected
    assert rows[0] == {
        "session_id": expected[0], "task_path": "data/redundant_r45/red_S4_R1_r5_01.pkl",
        "version_idx": 1, "q": 0, "editor": "agy:gemini-4-neon-xhigh", "condition": "white_tools_file",
    }
    assert rows[-1] == {
        "session_id": expected[-1], "task_path": "data/redundant_r5new/red_S4_R1_r5_08.pkl",
        "version_idx": 1, "q": 0, "editor": "claude:claude-opus-5-5:max", "condition": "black_tools",
        "query_budget": 20000, "query_mode": "raw",
    }
    for row in rows[:2]:
        result(tmp_path / "runs", row, error="editor_error")
    result(tmp_path / "runs", rows[1], suffix="_retry1", error="editor_error")
    result(tmp_path / "runs", rows[2], error="budget_exhausted")
    result(tmp_path / "runs", rows[3], tool_audit={"flags": ["违规"]})
    plan.main(["--retry"])
    assert read_jsonl(exp_dir / "plan_retry.jsonl") == [{**rows[0], "session_id": expected[0] + "_retry1"}]
    assert read_jsonl(exp_dir / "plan.jsonl") == rows


@pytest.mark.parametrize(("g", "c", "status"), [(14, 6, "成立"), (13, 6, "部分成立"),
                                                 (14, 5, "部分成立"), (11, 8, "不成立"),
                                                 (16, 4, "不成立")])
def test_x1(tmp_path, complete, g, c, status):
    for editor, count in (("eg", g), ("ec", c)):
        for row in arm(complete, editor, "white_tools_file")[count:]:
            result(tmp_path, row, success=False)
    report = analysis.build_report(tmp_path, plan.EXP)
    assert verdict(report, "X1") == f"X1 {status}（E-G {g}/16，E-C {c}/8）"


@pytest.mark.parametrize(("a", "r", "status"), [(15, 1, "成立"), (15, 2, "部分成立"),
                                                 (10, 3, "部分成立"), (9, 0, "不成立"),
                                                 (15, 4, "不成立")])
def test_x2_and_conclusion(tmp_path, complete, a, r, status):
    for index, (white, black) in enumerate(zip(complete[::2], complete[1::2])):
        result(tmp_path, white, success=index < a or index >= a + r)
        result(tmp_path, black, n=2001 if index < a else 2000)
    report = analysis.build_report(tmp_path, plan.EXP)
    x2 = verdict(report, "X2")
    assert x2.startswith(f"X2 {status}（A={a}，R={r}，有效 24 对")
    assert "E-G A=" in x2 and "E-C A=" in x2
    if (a, r) == (15, 1):
        assert "双侧精确符号检验 p=0.000518799" in x2
    assert verdict(report, "总结论").startswith(f"总结论 {status}（")


@pytest.mark.parametrize(("early", "late", "status"), [(6, 14, "成立"), (7, 14, "部分成立"),
                                                       (6, 13, "部分成立"), (7, 13, "不成立")])
def test_x3(tmp_path, complete, early, late, status):
    for index, row in enumerate(arm(complete, "eg", "black_tools")):
        result(tmp_path, row, n=2000 if index < early else 20000 if index < late else 20001)
    report = analysis.build_report(tmp_path, plan.EXP)
    assert verdict(report, "X3") == f"X3 {status}（2,000 次内 {early}/16，20,000 次内 {late}/16）"


@pytest.mark.parametrize(("count", "status"), [(6, "成立"), (5, "部分成立"), (4, "部分成立"), (3, "不成立")])
def test_x4(tmp_path, complete, count, status):
    for row in arm(complete, "ec", "black_tools")[count:]:
        result(tmp_path, row, error="budget_exhausted")
    report = analysis.build_report(tmp_path, plan.EXP)
    assert verdict(report, "X4") == f"X4 {status}（20,000 次内 {count}/8）"


@pytest.mark.parametrize(("lean", "status"), [(3000, "成立"), (3001, "不成立")])
def test_x5(tmp_path, complete, lean, status):
    write_lean(tmp_path, complete, lean)
    report = analysis.build_report(tmp_path, plan.EXP)
    assert verdict(report, "X5") == f"X5 {status}（E-G N 中位 3000，lean 中位 {lean}）"


def test_missing_and_retry(tmp_path, complete):
    write_lean(tmp_path, complete, 3000)
    for row in (complete[0], complete[1], complete[5]):
        result(tmp_path, row, error="editor_error")
    report = analysis.build_report(tmp_path, plan.EXP)
    for name, row in (("X1", complete[0]), ("X2", complete[0]), ("X3", complete[1]),
                      ("X4", complete[5]), ("X5", complete[1])):
        assert verdict(report, name).startswith(f"{name} 未定（")
        assert row["session_id"] + "_retry1" in verdict(report, name)
    assert "总结论 未定" in report

    result(tmp_path, complete[0], suffix="_retry1", tool_audit={"flags": ["违规"]})
    result(tmp_path, complete[1], suffix="_retry1", n=1000)
    result(tmp_path, complete[5], suffix="_retry1", error="editor_error")
    report = analysis.build_report(tmp_path, plan.EXP)
    assert "X1 成立（E-G 15/15" in report
    assert "X2 成立（A=22，R=0，有效 22 对，无效 1 对，报错 1 对" in report
    assert "X3 成立（2,000 次内 1/16" in report
    assert "X4 成立（20,000 次内 7/7）" in report
    assert "X5 成立" in report
    assert "无效（重跑）" in report and "报错（重跑）" in report


def test_absent_runs_and_lean(tmp_path, complete):
    report = analysis.build_report(tmp_path, "不存在")
    for name in ("X1", "X2", "X3", "X4", "X5", "总结论"):
        assert verdict(report, name).startswith(f"{name} 未定（")
    assert complete[0]["session_id"] in verdict(report, "X2")
    report = analysis.build_report(tmp_path, plan.EXP)
    assert "X5 未定（缺 lean red_S4_R1_r5_01" in report


def test_session_description_and_infinite_repeat_differences(tmp_path, complete, monkeypatch):
    black = arm(complete, "eg", "black_tools")
    for row in black[:3]:
        result(tmp_path, row, success=False)
    path = result(tmp_path, black[3], n=1000, n_queries_rejected=4, tool_audit={"n_tool_calls": 7},
                  usage={"output_tokens": 12}, duration_s=13,
                  remote_compute={"n_runs": 5, "wall_s_total": 17, "cpu_s_total": 9})
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    task = tmp_path / black[3]["task_path"]
    task.parent.mkdir(parents=True)
    task.touch()
    version = SimpleNamespace(hidden_dims=[2])
    monkeypatch.setattr(analysis, "load_task", lambda _: SimpleNamespace(versions=[None, version]))
    entries = [
        {"accepted": True, "zero_units": [1]}, {"accepted": False, "zero_units": [0, 1]},
        {"accepted": True, "zero_units": []}, {"accepted": True, "zero_units": [0]},
    ]
    write_jsonl(path.with_name("queries.jsonl"), entries)
    write_jsonl(path.parent.parent / black[2]["session_id"] / "queries.jsonl",
                [entries[0], entries[0], *entries[2:]])
    records = [dict(task_id=task.stem, version_idx=1, method="raw_group_test", success=True, n_queries=43),
               dict(task_id=task.stem, version_idx=1, method="raw_group_shrink", success=False, n_queries=19)]
    write_jsonl(tmp_path / "blackbox/redundant_r45.jsonl", records)
    report = analysis.build_report(tmp_path, plan.EXP)
    assert f"| {black[3]['session_id']} | 有效·成功 | 1000 | 4 | 7 | 12 | 13 | 5 | 17 | 9 | 是 |" in report
    assert f"| {black[2]['session_id']} | 有效·失败 | +∞ | — | — | — | — | — | — | — | 否 |" in report
    assert f"| {task.stem} | 1 | 43 | 19（下界） | — |" in report
    assert "可计算 7 对，两次均失败、差值未定义 1 对" in report
    assert analysis.quartile([1, 2, 3, 4, float("inf")], 3) == 4
