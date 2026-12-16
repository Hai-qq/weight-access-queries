"""用假会话验证 L2.5 中间档计划、描述和预注册判定。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_l25_midtier as analysis
import make_l25_midtier_plan as plan
import make_r5expand_plan as common_plan
from analyze_black_tools import read_jsonl


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def result(runs, row, success=True, n=500, suffix="", **extra):
    path = runs / plan.EXP / (row["session_id"] + suffix) / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"condition": "black_tools", "query_mode": row["query_mode"], "success": success, "n_queries": n}
    path.write_text(json.dumps({**record, **extra}), encoding="utf-8")
    return path


def verdict(report, name):
    section = report.split(f"预注册判定（{analysis.PREREG}）\n", 1)[1]
    return next(line for line in section.splitlines() if line.startswith(f"{name} "))


def write_interval(runs, rows, n=500):
    write_jsonl(runs / "round_interval/scored.jsonl", [
        dict(task_id=Path(row["task_path"]).stem, algo="deadzone+uniform", seed=0, version_idx=0,
             budget=20000, first_success=n, n_queries=20000)
        for row in rows
    ])


@pytest.fixture
def complete(tmp_path):
    rows = plan.main_rows()
    for row in rows:
        result(tmp_path, row)
    write_interval(tmp_path, rows[::2])
    return rows


def test_plan_and_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(common_plan, "ROOT", tmp_path)
    out = tmp_path / "runs" / plan.EXP / "plan.jsonl"
    plan.main(["--out", str(out)])
    rows = read_jsonl(out)
    specs = "01 02 03 04 05c1 05c3 06c1 06c3 08c1 08c3 09c1 09c3 10c1 10c3 11c1 11c3".split()
    assert len(rows) == len({row["session_id"] for row in rows}) == 32
    for index, spec in enumerate(specs):
        for row, mode, budget in zip(rows[index * 2:index * 2 + 2], ("round", "acc"), (20000, 100000)):
            assert row == {
                "session_id": f"l25m_S4_L25_d0_{spec}_v0_{mode}",
                "task_path": f"data/sweep/sweep_S4_L25_d0_{spec}.pkl", "version_idx": 0, "q": 0,
                "editor": "agy:gemini-4-neon-xhigh", "condition": "black_tools",
                "query_mode": mode, "query_budget": budget,
            }
    result(tmp_path / "runs", rows[0], error="timeout")
    result(tmp_path / "runs", rows[1], error="editor_error")
    plan.main(["--retry"])
    assert read_jsonl(out.with_name("plan_retry.jsonl")) == [
        {**rows[1], "session_id": rows[1]["session_id"] + "_retry1"},
    ]


@pytest.mark.parametrize(("count", "status"), [(12, "成立"), (11, "部分成立"), (8, "部分成立"), (7, "不成立")])
def test_m1(tmp_path, complete, count, status):
    for index, row in enumerate(complete[::2]):
        result(tmp_path, row, n=20000 if index < count else 20001)
    report = analysis.build_report(tmp_path, plan.EXP)
    assert verdict(report, "M1") == f"M1 {status}（20,000 次内 {count}/16）"


@pytest.mark.parametrize(("count", "status"), [(10, "成立"), (9, "部分成立"), (7, "部分成立"), (6, "不成立")])
def test_m2_strict_same_version_comparison(tmp_path, complete, count, status):
    rounded = complete[::2]
    records = [
        dict(task_id=Path(row["task_path"]).stem, algo="deadzone+uniform", seed=0, version_idx=0,
             budget=20000, first_success=499 if index < count else 500, n_queries=17000)
        for index, row in enumerate(rounded)
    ]
    write_jsonl(tmp_path / "round_interval/scored.jsonl", records + [
        {**record, "first_success": 1, **changes}
        for record in records
        for changes in (dict(version_idx=1), dict(seed=1), dict(algo="其他"))
    ])
    report = analysis.build_report(tmp_path, plan.EXP)
    assert verdict(report, "M2") == f"M2 {status}（LLM 的 N 严格更大 {count}/16 对，无效 0 对，报错 0 对）"


@pytest.mark.parametrize(("count", "status"), [(8, "成立"), (9, "部分成立"), (11, "部分成立"), (12, "不成立")])
def test_m3(tmp_path, complete, count, status):
    for index, row in enumerate(complete[1::2]):
        result(tmp_path, row, n=100000 if index < count else 100001)
    report = analysis.build_report(tmp_path, plan.EXP)
    assert verdict(report, "M3").startswith(f"M3 {status}（100,000 次内 {count}/16")
    assert ("先查查询日志" in verdict(report, "M3")) == (status == "不成立")
    assert "M4 描述｜读权重 accuracy 成功 19/32（q = 2）" in report
    assert "M4" not in report.split("预注册判定", 1)[1]
    assert "总结论" not in report


def test_absent_runs_and_interval(tmp_path, complete):
    report = analysis.build_report(tmp_path, "不存在")
    for name in ("M1", "M2", "M3"):
        assert verdict(report, name).startswith(f"{name} 未定（")
    write_interval(tmp_path, complete[2::2])
    report = analysis.build_report(tmp_path, plan.EXP)
    assert verdict(report, "M1").startswith("M1 成立")
    assert verdict(report, "M2") == "M2 未定（缺 interval fit sweep_S4_L25_d0_01）"


def test_error_pending_retry_and_exclusions(tmp_path, complete):
    rounded, accuracy = complete[::2], complete[1::2]
    write_interval(tmp_path, rounded[1:])
    for row in (rounded[0], rounded[1], accuracy[0]):
        result(tmp_path, row, error="editor_error")
    result(tmp_path, accuracy[1], tool_audit={"flags": ["违规"]})
    result(tmp_path, rounded[2], error="budget_exhausted")
    report = analysis.build_report(tmp_path, plan.EXP)
    for name, row in (("M1", rounded[0]), ("M2", rounded[0]), ("M3", accuracy[0])):
        assert verdict(report, name).startswith(f"{name} 未定（")
        assert row["session_id"] + "_retry1" in verdict(report, name)
    result(tmp_path, rounded[0], suffix="_retry1", tool_audit={"flags": ["违规"]})
    result(tmp_path, rounded[1], suffix="_retry1", n=501)
    result(tmp_path, accuracy[0], suffix="_retry1", error="editor_error")
    result(tmp_path, accuracy[2], suffix="_retry1", n=99999)  # 原会话有效时沿用原结果。
    report = analysis.build_report(tmp_path, plan.EXP)
    assert verdict(report, "M1") == "M1 成立（20,000 次内 14/15）"
    assert verdict(report, "M2") == "M2 不成立（LLM 的 N 严格更大 2/15 对，无效 1 对，报错 0 对）"
    assert verdict(report, "M3").startswith("M3 不成立（100,000 次内 14/14")
    assert "无效（重跑）" in report and "报错（重跑）" in report


def test_description_and_first_success_are_separate_from_n(tmp_path, complete):
    rounded, acc = complete[::2], complete[1::2]
    counted, unmatched, no_success = acc[:3]
    path = result(tmp_path, counted, n=3, n_queries_rejected=7, tool_calls=[{}, {}],
                  usage={"output_tokens": 17}, duration_s=8,
                  remote_compute={"n_runs": 4, "wall_s_total": 10, "cpu_s_total": 5})
    exp_dir = path.parent.parent
    (exp_dir / "strategy_labels.json").write_text(
        json.dumps({counted["session_id"]: "贪心"}), encoding="utf-8",
    )
    query_paths = [
        path,
        result(tmp_path, unmatched, n=3),
        result(tmp_path, no_success, success=False, n=3),
    ]
    queries = [{"accepted": False, "query_id": None}] + [
        {"accepted": True, "query_id": query_id} for query_id in (1, 2, 3)
    ]
    for query_path in query_paths:
        write_jsonl(query_path.with_name("queries.jsonl"), queries)
        answers = query_path.parent / "answers"
        answers.mkdir()
        for query_id in ((2, 3) if query_path.parent.name == unmatched["session_id"] else (1, 2, 3)):
            data = {"query_id": query_id, "success": query_id == 2 and query_path in query_paths[:2]}
            (answers / f"q{query_id:05d}.json").write_text(json.dumps(data), encoding="utf-8")
    baseline = dict(task_id=Path(rounded[0]["task_path"]).stem, version_idx=0, seed=0, budget=1000000)
    write_jsonl(tmp_path / "feedback_curves/scored.jsonl", [
        {**baseline, "algo": "LS-round", "first_success": 600},
        {**baseline, "algo": "G-acc", "first_success": None},
        {**baseline, "algo": "G-acc", "first_success": 1, "budget": 100000},
    ])
    report = analysis.build_report(tmp_path, plan.EXP)
    assert f"| {counted['session_id']} | 有效·成功 | 3 | 7 | 2 | 17 | 8 | 4 | 10 | 5 | 是 | 是 | 是 | 是 | 是 | 贪心 |" in report
    assert f"{counted['session_id']} 第一次成功答案的 query_id=2" in report
    assert f"{unmatched['session_id']} 第一次成功答案的 query_id=—" in report
    assert f"{no_success['session_id']} 第一次成功答案" not in report
    assert "accuracy 策略汇总 贪心 1，未归类 15" in report
    assert "| sweep_S4_L25_d0_01 | 0 | 500 | 600 | +∞ |" in report
