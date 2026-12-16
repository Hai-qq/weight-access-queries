"""守卫测试：各分析脚本对无效、报错、耗尽会话的口径一致（11-23 审查发现 analyze_l25_q 把无效/报错算进分母）。

新写分析脚本时，读结果一律经 analyze_sweep.classify_result 归类：无效、报错不进分母，耗尽算失败。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_l25_q  # noqa: E402
import analyze_lower_bound  # noqa: E402
import analyze_pilot  # noqa: E402
import analyze_redundant_llm  # noqa: E402
from analyze_sweep import classify_result  # noqa: E402


@pytest.fixture()
def lower_bound_results(tmp_path: Path) -> tuple[Path, list[dict]]:
    summaries = {"redundant": {}, "redundant_r45": {}}
    baselines = {"redundant": [], "redundant_r45": [], "redundant_r45_budget100k": []}
    shrink = []
    shrink_queries = {
        ("S2", 2): 7000, ("S3", 2): 13000, ("S4", 3): 13001,
        ("S3", 5): 6700, ("S4", 4): 6701, ("S4", 5): 6000,
    }
    for scale in ("S2", "S3", "S4"):
        for r in range(2, 6):
            cell = (scale, r)
            directory = "redundant" if r < 4 else "redundant_r45"
            n_tasks = 4 if cell == ("S4", 5) else 1
            for idx in range(n_tasks):
                task_id = f"red_{scale}_R1_r{r}_{idx + 1:02d}"
                summaries[directory][task_id] = {
                    # 4 个模式窗口各 r 个副本，加 1 个 count_1 单元；summary 的 n_windows 含 count_1 行
                    "S": scale, "R": "R1", "r": r, "H": 4 * r + 1, "k": r,
                    "n_windows": 5, "n_removed_windows": 1,
                }
                for version in (0, 1):
                    row = {"task_id": task_id, "version_idx": version, "success": True}
                    baseline_row = {**row, "method": "raw_group_test", "n_queries": 10000}
                    if cell == ("S4", 5):
                        baselines["redundant_r45_budget100k"].append(baseline_row)
                        baselines[directory].append({**baseline_row, "n_queries": 5})
                    else:
                        baselines[directory].append(baseline_row)
                    shrink.append({
                        **row, "method": "raw_group_shrink", "n_queries": shrink_queries.get(cell, 10000),
                    })

    for name, tasks in summaries.items():
        path = tmp_path / "data" / name / "summary.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    directory = tmp_path / "runs" / "blackbox"
    directory.mkdir(parents=True)
    for name, rows in baselines.items():
        _write_blackbox_rows(directory / f"{name}.jsonl", rows)
    return directory / "redundant_shrink.jsonl", shrink


def test_lower_bound_task_metrics_separate_count1_rows() -> None:
    # 11-27 验收：n_windows 含 count_1 行，直接当窗口组数会把 c1 算成负数
    entry = {"task_id": "t", "H": 25, "k": 6, "r": 2, "n_windows": 13, "n_removed_windows": 3}
    h, k, u, d, c1, grouped, *_ = analyze_lower_bound._task_metrics(entry)
    assert (h, k, u, d, c1, grouped) == (25, 6, 12, 3, 1, 24)
    with pytest.raises(ValueError, match="对不上"):
        analyze_lower_bound._task_metrics({**entry, "H": 30})


def _write_blackbox_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_lower_bound_reports_formulas_and_preregistered_thresholds(
    tmp_path: Path, lower_bound_results: tuple[Path, list[dict]], monkeypatch, capsys,
) -> None:
    path, rows = lower_bound_results
    _write_blackbox_rows(path, [*rows, {**rows[0], "version_idx": 2, "n_queries": 1}])
    monkeypatch.setattr(analyze_lower_bound, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_lower_bound.py"])
    analyze_lower_bound.main()
    report = capsys.readouterr().out
    assert "S2 r2 | 9 2 4 1 1 8 | 2.5 | 16 | 2/2 10000 10000 | 2/2 7000 7000 | 0.7" in report
    assert "S4 r5 | 21 5 4 1 1 20 | 1937 | 5004 | 8/8 10000 10000 | 8/8 6000 6000 | 0.6" in report
    assert "P5 成立 | S4 r5 成功 8/8，已跑 8/8，q50=6000" in report
    assert "P6 部分成立 | ≤ 0.67，满足 2/3 格" in report
    assert "P7 成立 | 0.7–1.3，满足 5/6 格" in report
    assert "P8 成立" in report

    rows[0]["n_queries"] = 2
    rows[1].update(success=False, n_queries=100000)
    for row in rows:
        if row["task_id"].startswith("red_S4_R1_r5_"):
            row["n_queries"] = 6001
    _write_blackbox_rows(path, rows)
    report = analyze_lower_bound.format_report(tmp_path, path)
    assert "P5 部分成立" in report
    assert "P7 不成立 | 0.7–1.3，满足 4/6 格" in report
    assert "P8 不成立" in report
    assert "S2 r2 | 下界=2.5，test=10000，shrink=2" in report


def test_lower_bound_handles_missing_results_and_writes_report(
    tmp_path: Path, lower_bound_results: tuple[Path, list[dict]], monkeypatch, capsys,
) -> None:
    _, rows = lower_bound_results
    missing = tmp_path / "missing.jsonl"
    monkeypatch.setattr(analyze_lower_bound, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_lower_bound.py", "--shrink-results", str(missing)])
    analyze_lower_bound.main()
    report = capsys.readouterr().out
    assert all(f"P{index} 缺数据" in report for index in range(5, 9))

    partial = tmp_path / "partial.jsonl"
    _write_blackbox_rows(partial, rows[:1])
    (tmp_path / "runs/blackbox/redundant_r45.jsonl").unlink()
    out = tmp_path / "report" / "bound.txt"
    monkeypatch.setattr(sys, "argv", [
        "analyze_lower_bound.py", "--shrink-results", str(partial), "--out", str(out),
    ])
    analyze_lower_bound.main()
    assert capsys.readouterr().out == ""
    report = out.read_text(encoding="utf-8")
    assert "1/1 7000 7000（已跑 1/2，缺数据）" in report
    assert all(f"P{index} 缺数据" in report for index in range(5, 9))


def _write(runs: Path, exp: str, session_id: str, **fields) -> None:
    base = {
        "session_id": session_id,
        "task_id": "sweep_S4_L25_d0_01",
        "family": "fam",
        "version_idx": 0,
        "condition": "white",
        "q": 0,
        "success": False,
        "submitted_patch": None,
        "trials": [],
        "tool_calls": [],
        "error": None,
        "usage": None,
        "n_turns": 1,
        "duration_s": 1.0,
    }
    base.update(fields)
    path = runs / exp / session_id / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(base), encoding="utf-8")


@pytest.fixture()
def runs(tmp_path: Path) -> Path:
    patch = {"zero_units": [1], "zero_inputs": []}
    _write(tmp_path, "e", "ok", version_idx=0, success=True, submitted_patch=patch)
    _write(tmp_path, "e", "exhausted", version_idx=1, error="budget_exhausted: cap")
    _write(tmp_path, "e", "invalid", version_idx=2, submitted_patch=patch, tool_calls=[{"step_type": "run_command"}])
    _write(tmp_path, "e", "errored", version_idx=3, error="editor_error: boom")
    # 旧结果里的 error_message 步不算工具调用
    _write(tmp_path, "e", "old_err_msg", version_idx=4, success=True, submitted_patch=patch,
           tool_calls=[{"step_type": "error_message"}])
    return tmp_path


def test_l25_q_excludes_invalid_and_error_keeps_exhausted(runs: Path) -> None:
    results, excluded = analyze_l25_q.load_results(["e"], "sweep_S4_L25_d0_", runs)
    assert sorted(v for _, v, _, _, _ in results) == [0, 1, 4]
    assert sorted(excluded) == ["e/errored", "e/invalid"]
    assert analyze_l25_q.outcome(results[("sweep_S4_L25_d0_01", 1, 0, "white", "bin")]) == "耗尽"


def test_l25_q_rejects_duplicate_key_within_experiment(runs: Path) -> None:
    _write(runs, "e", "dup", version_idx=0, success=False)
    with pytest.raises(ValueError):
        analyze_l25_q.load_results(["e"], "sweep_S4_L25_d0_", runs)


def test_l25_q_later_experiment_unusable_drops_earlier(runs: Path) -> None:
    _write(runs, "later", "bad", version_idx=0, error="editor_error: boom")
    results, excluded = analyze_l25_q.load_results(["e", "later"], "sweep_S4_L25_d0_", runs)
    assert ("sweep_S4_L25_d0_01", 0, 0, "white", "bin") not in results
    assert "later/bad" in excluded


@pytest.mark.parametrize(
    ("condition", "audit", "expected"),
    [
        ("white_tools", {"n_tool_calls": 1, "flags": []}, "valid"),
        ("white_tools", {"n_tool_calls": 1, "flags": ["outside path"]}, "invalid"),
        ("white_tools", None, "valid"),
        ("white", {"n_tool_calls": 1, "flags": []}, "invalid"),
        ("black", None, "invalid"),
    ],
)
def test_tool_call_classification_depends_on_condition(condition, audit, expected) -> None:
    result = {"condition": condition, "tool_calls": [{"step_type": "tool"}]}
    if audit is not None:
        result["tool_audit"] = audit
    assert classify_result(result) == expected


def test_plan_only_tool_does_not_invalidate_white_session() -> None:
    plan_only = {"step_type": "tool", "tool_name": "update_steps"}
    command = {"step_type": "tool", "tool_name": "run_command"}
    assert classify_result({"condition": "white", "tool_calls": [plan_only]}) == "valid"
    assert classify_result({"condition": "white", "tool_calls": [plan_only, command]}) == "invalid"


def test_l25_q_pairs_tools_q0_with_white_q0_and_reports_tool_median(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    runs = tmp_path / "runs"
    summary_path = tmp_path / "data/sweep/summary.json"
    summary_path.parent.mkdir(parents=True)
    tid = "sweep_S4_L25_d0_01"
    summary_path.write_text(json.dumps({"tasks": {tid: {"removed_term": ["x", 1]}}}))
    _write(runs, "e", "white", success=False)
    _write(runs, "e", "tools", condition="white_tools", success=True,
           tool_audit={"n_tool_calls": 4, "flags": []})
    _write(runs, "e", "flagged", condition="white_tools", version_idx=1, success=True,
           tool_audit={"n_tool_calls": 1, "flags": ["outside path"]})
    monkeypatch.setattr(analyze_l25_q, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_l25_q", "--exps", "e", "--conditions", "white", "white_tools"])
    analyze_l25_q.main()
    output = capsys.readouterr().out
    assert "计入会话 2，排除（无效/报错）1" in output
    assert "配对：white q=0 对 white_tools q=0" in output
    assert "只有 white_tools q=0 成  1" in output
    assert "工具调用中位" in output
    assert next(line for line in output.splitlines() if line.startswith("white_tools")).split()[-1] == "4"


def test_pilot_cells_use_same_classification(runs: Path) -> None:
    cells, invalid, errored = analyze_pilot.load_cells(runs / "e")
    kept = cells[("fam", "white", 0)]
    assert sorted(r["session_id"] for r in kept) == ["exhausted", "ok", "old_err_msg"]
    assert invalid == ["invalid"]
    assert [sid for sid, _ in errored] == ["errored"]


def test_redundant_llm_cells_and_decoy_coverage(tmp_path: Path, monkeypatch, capsys) -> None:
    summary_path = tmp_path / "data/redundant/summary.json"
    summary_path.parent.mkdir(parents=True)
    tasks = {}
    task_objects = {}
    for level, success in (("R1", True), ("RT", False), ("D1", False), ("DT", False)):
        task_id = f"red_S2_{level}_r2_01"
        if level in ("D1", "DT"):
            decoys = [(4, 5), (6, 7)]
            task_objects[task_id] = SimpleNamespace(
                solutions=[(0, 1, 2, 3)], window_groups=[[(0, 1), (2, 3), (8,), *decoys]], decoy_groups=[decoys],
            )
            h, k, patch = 9, 4, [0, 4, 5, 6]
        else:
            task_objects[task_id] = SimpleNamespace(solutions=[(0, 1)], window_groups=[[(0, 1), (2, 3)]])
            h, k, patch = 4, 2, [0, 2]
        tasks[task_id] = {"S": "S2", "R": level, "r": 2, "H": h, "k": k, "white_prompt_chars": 100}
        _write(tmp_path / "runs", "exp", level, task_id=task_id, success=success,
               submitted_patch={"zero_units": patch})
    summary_path.write_text(json.dumps({"tasks": tasks}))
    monkeypatch.setattr(analyze_redundant_llm, "ROOT", tmp_path)
    monkeypatch.setattr(analyze_redundant_llm, "load_task", lambda path: task_objects[path.stem])
    monkeypatch.setattr(sys, "argv", ["analyze_redundant_llm.py", "--exps", "exp"])
    analyze_redundant_llm.main()
    output = capsys.readouterr().out
    rows = [line.split() for line in output.splitlines() if line.lstrip().startswith("white ")]
    assert [row[:4] for row in rows] == [["white", "S2", level, "2"] for level in ("D1", "DT", "R1", "RT")]
    assert [row[8] for row in rows] == ["0/1", "0/1", "1/1", "0/1"]
    assert "完整覆盖被删窗口 0/1" in output
    assert output.count("诱饵单元 3，完整覆盖诱饵窗口 1/2") == 2


def _redundant_llm_setup(tmp_path: Path, monkeypatch) -> Path:
    """一个 R1 任务的最小汇总，供 analyze_redundant_llm 的守卫测试用。"""
    summary_path = tmp_path / "data/redundant/summary.json"
    summary_path.parent.mkdir(parents=True)
    task_id = "red_S2_R1_r2_01"
    summary_path.write_text(json.dumps({"tasks": {task_id: {
        "S": "S2", "R": "R1", "r": 2, "H": 4, "k": 2, "white_prompt_chars": 100, "white_tools_prompt_chars": 120,
    }}}))
    task = SimpleNamespace(solutions=[(0, 1), (0, 1)], window_groups=[[(0, 1), (2, 3)], [(0, 1), (2, 3)]])
    monkeypatch.setattr(analyze_redundant_llm, "ROOT", tmp_path)
    monkeypatch.setattr(analyze_redundant_llm, "load_task", lambda path: task)
    return tmp_path / "runs"


def test_redundant_llm_rejects_mixed_editors(tmp_path: Path, monkeypatch) -> None:
    # 11-25 审查：混用编辑者时 white/white_tools 配对会把换编辑者算成换条件
    runs = _redundant_llm_setup(tmp_path, monkeypatch)
    patch = {"zero_units": [0, 1]}
    _write(runs, "a", "w", task_id="red_S2_R1_r2_01", editor="agy", model="m1", success=True, submitted_patch=patch)
    _write(runs, "b", "t", task_id="red_S2_R1_r2_01", editor="agy", model="m2", condition="white_tools",
           success=True, submitted_patch=patch, tool_audit={"n_tool_calls": 1, "flags": []})
    monkeypatch.setattr(sys, "argv", ["analyze_redundant_llm.py", "--exps", "a", "b"])
    with pytest.raises(SystemExit, match="混了多个编辑者"):
        analyze_redundant_llm.main()


def test_redundant_llm_marker_denominator_excludes_invalid(tmp_path: Path, monkeypatch, capsys) -> None:
    # 11-25 审查：写法标记的分母曾把无效、报错会话算进去
    runs = _redundant_llm_setup(tmp_path, monkeypatch)
    patch = {"zero_units": [0, 1]}
    _write(runs, "e", "ok", task_id="red_S2_R1_r2_01", condition="white_tools", success=True,
           submitted_patch=patch, tool_audit={"n_tool_calls": 1, "flags": []})
    _write(runs, "e", "bad", task_id="red_S2_R1_r2_01", version_idx=1, condition="white_tools",
           submitted_patch=patch, tool_audit={"n_tool_calls": 1, "flags": ["outside path"]})
    monkeypatch.setattr(sys, "argv", ["analyze_redundant_llm.py", "--exps", "e"])
    analyze_redundant_llm.main()
    line = next(l for l in capsys.readouterr().out.splitlines() if "milp" in l)
    assert "milp 0/1" in line


def test_trap_outcomes_only_white_q0_and_reject_duplicates(tmp_path: Path, monkeypatch) -> None:
    # 11-25 审查：陷阱表只认不用工具、q=0 的会话，别的条件不能覆盖同版本结果；同一版本重复要报错
    import analyze_redundant_traps as traps

    runs = tmp_path / "runs"
    _write(runs, "w", "white", task_id="red_S2_RT_r1_01", success=False)
    _write(runs, "t", "tools", task_id="red_S2_RT_r1_01", condition="white_tools", success=True,
           tool_audit={"n_tool_calls": 1, "flags": []})
    _write(runs, "q", "q2", task_id="red_S2_RT_r1_01", q=2, success=True)
    _write(runs, "trap_probe_x", "probe", task_id="red_S2_RT_r1_01", version_idx=3, success=True)
    monkeypatch.setattr(traps, "ROOT", tmp_path)
    monkeypatch.setattr(traps, "EDITOR_EXPS", {"ed": ["w", "t", "q", "trap_probe_x"]})
    outcomes, probe_keys = traps.load_outcomes()
    assert outcomes == {("ed", "red_S2_RT_r1_01", 0): "败", ("ed", "red_S2_RT_r1_01", 3): "成"}
    assert probe_keys == {("ed", "red_S2_RT_r1_01", 3)}
    _write(runs, "w", "dup", task_id="red_S2_RT_r1_01", success=True)
    with pytest.raises(SystemExit, match="重复会话"):
        traps.load_outcomes()


def test_l25_q_legacy_output_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """无 feedback 字段的旧数据上，analyze_l25_q 的输出与改动前逐字完全相同。"""
    summary_path = tmp_path / "data/sweep/summary.json"
    summary_path.parent.mkdir(parents=True)
    t1 = "sweep_S4_L25_d0_01"
    t2 = "sweep_S4_L25_d0_02"
    summary_path.write_text(
        json.dumps(
            {
                "tasks": {
                    t1: {"removed_term": ["adj_11", 1]},
                    t2: {"removed_term": ["pat_101", -3]},
                }
            }
        ),
        encoding="utf-8",
    )
    runs = tmp_path / "runs"
    patch = {"zero_units": [0]}
    _write(runs, "q0", "s1", task_id=t1, version_idx=0, q=0, success=False, submitted_patch=patch, usage={"output_tokens": 120}, duration_s=10.0)
    _write(runs, "q0", "s2", task_id=t1, version_idx=1, q=0, success=True, submitted_patch=patch, usage={"output_tokens": 80}, duration_s=10.0)
    _write(runs, "q0", "s3", task_id=t2, version_idx=0, q=0, error="budget_exhausted: cap", submitted_patch=None, usage={"output_tokens": 200}, duration_s=10.0)
    _write(runs, "q0", "s4", task_id=t2, version_idx=1, q=0, error="editor_error: boom", submitted_patch=None, duration_s=10.0)

    _write(
        runs, "q2", "q1", task_id=t1, version_idx=0, q=2, success=True, submitted_patch=patch, n_turns=2, duration_s=15.4,
        trials=[{"turn": 1, "patch": {}, "success": True, "target_acc": 1.0, "protect_acc": 1.0}],
        usage={"output_tokens": 150},
    )
    _write(
        runs, "q2", "q2", task_id=t1, version_idx=1, q=2, success=False, submitted_patch=patch, n_turns=3, duration_s=22.1,
        trials=[
            {"turn": 1, "patch": {}, "success": False, "target_acc": 0.5, "protect_acc": 0.9},
            {"turn": 2, "patch": {}, "success": False, "target_acc": 0.75, "protect_acc": 0.95},
        ],
        usage={"output_tokens": 300},
    )
    _write(
        runs, "q2", "q3", task_id=t2, version_idx=0, q=2, success=True, submitted_patch=patch, n_turns=2, duration_s=18.0,
        trials=[{"turn": 1, "patch": {}, "success": True, "target_acc": 1.0, "protect_acc": 1.0}],
        usage={"output_tokens": 180},
    )
    _write(runs, "q2", "q4", task_id=t2, version_idx=1, q=2, tool_calls=[{"step_type": "run_command"}], duration_s=10.0)

    monkeypatch.setattr(analyze_l25_q, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_l25_q.py", "--exps", "q0", "q2"])
    analyze_l25_q.main()
    output = capsys.readouterr().out

    expected = (
        "前缀 sweep_S4_L25_d0_，实验 ['q0', 'q2']，计入会话 6，排除（无效/报错）2，q 取值 [0, 2]\n"
        "  排除：q0/s4\n"
        "  排除：q2/q4\n"
        "\n"
        "按条件、q 和被删项系数（|系数| 0 = 全部）\n"
        "条件           q  |系数|    n   成功   耗尽   答错     用了试改     试中次数      输出tok中位     轮数中位   工具调用中位\n"
        "white        0     0    3    1    1    1        0        0          120      1.0        0\n"
        "white        0     1    2    1    0    1        0        0          100      1.0        0\n"
        "white        0     3    1    0    1    0        0        0          200      1.0        0\n"
        "white        2     0    3    2    0    1        3        2          180      2.0        0\n"
        "white        2     1    2    1    0    1        2        1          225      2.5        0\n"
        "white        2     3    1    1    0    0        1        1          180      2.0        0\n"
        "\n"
        "配对：white q=0 对 white q=2（同一任务同一版本，两边都可计入才算）\n"
        "  全部       n=  3  两边都成  0  只有 white q=2 成  2  只有 white q=0 成  1  都失败  0\n"
        "  |系数|=1   n=  2  两边都成  0  只有 white q=2 成  1  只有 white q=0 成  1  都失败  0\n"
        "  |系数|≥2   n=  1  两边都成  0  只有 white q=2 成  1  只有 white q=0 成  0  都失败  0\n"
        "\n"
        "q>0 逐会话（试改列是 S/F 加目标区正确率；编辑者只看到 S/F）\n"
        "任务             v 条件           q |c|   基准   结局 试改                            轮    输出tok     秒\n"
        "01             0 white        2   1   答错   成功 S(1.00)                       2      150    15\n"
        "01             1 white        2   1   成功   答错 F(0.50) F(0.75)               3      300    22\n"
        "02             0 white        2   3   耗尽   成功 S(1.00)                       2      180    18\n"
    )
    assert output == expected


def test_l25_q_acc_grouping_and_bin_vs_acc_paired_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """验证 acc 分组标签、q=0 对各 feedback 配对表、同 q 下 bin 对 acc 配对表与 McNemar 精确双侧 p。"""
    # 先核对 McNemar 精确双侧 p 值公式
    assert analyze_l25_q.mcnemar_exact_p(0, 0) == pytest.approx(1.0)
    assert analyze_l25_q.mcnemar_exact_p(6, 0) == pytest.approx(0.03125)
    assert analyze_l25_q.mcnemar_exact_p(0, 6) == pytest.approx(0.03125)
    assert analyze_l25_q.mcnemar_exact_p(5, 1) == pytest.approx(0.21875)
    assert analyze_l25_q.mcnemar_exact_p(2, 2) == pytest.approx(1.0)

    summary_path = tmp_path / "data/sweep/summary.json"
    summary_path.parent.mkdir(parents=True)
    tasks = {}
    for idx, c in [(1, 1), (2, 1), (3, 1), (4, 3), (5, 3)]:
        tid = f"sweep_S4_L25_d0_{idx:02d}"
        tasks[tid] = {"removed_term": ["adj_11", c]}
    summary_path.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")

    runs = tmp_path / "runs"
    patch = {"zero_units": [0]}

    # 8 个 (任务, 版本) 的设计（全部 q=2；另写对应 q=0 基准）：
    # (01,0) c=1: q0=F, bin=F(缺省feedback), acc=T  -> 只 acc 成
    # (01,1) c=1: q0=T, bin=T(显式bin),      acc=T  -> 两边都成
    # (02,0) c=1: q0=F, bin=F(耗尽),          acc=T  -> 只 acc 成
    # (02,1) c=1: q0=F, bin=F,               acc=T  -> 只 acc 成
    # (03,0) c=1: q0=F, bin=F,               acc=T  -> 只 acc 成
    # (03,1) c=1: q0=F, bin=F,               acc=T  -> 只 acc 成
    # (04,0) c=3: q0=F, bin=F,               acc=T  -> 只 acc 成（总计 6 个只 acc 成、0 个只 bin 成 -> p=0.03125）
    # (04,1) c=3: q0=T, bin=F,               acc=F  -> 都失败
    # (05,0) c=3: bin 无效（调用工具），acc 成功 -> 不参与 bin vs acc 配对
    # (05,1) c=3: bin 成功，acc 报错           -> 不参与 bin vs acc 配对
    cases = [
        ("01", 0, False, False, True, None, None),
        ("01", 1, True, True, True, None, "bin"),
        ("02", 0, False, False, True, "exhausted", None),
        ("02", 1, False, False, True, None, "bin"),
        ("03", 0, False, False, True, None, "bin"),
        ("03", 1, False, False, True, None, "bin"),
        ("04", 0, False, False, True, None, "bin"),
        ("04", 1, True, False, False, None, "bin"),
    ]
    for suf, v, q0_ok, bin_ok, acc_ok, bin_special, bin_fb in cases:
        tid = f"sweep_S4_L25_d0_{suf}"
        _write(runs, "q0", f"q0_{suf}_v{v}", task_id=tid, version_idx=v, q=0, success=q0_ok, submitted_patch=patch)
        bin_kwargs: dict = dict(task_id=tid, version_idx=v, q=2, success=bin_ok, submitted_patch=patch, n_turns=2)
        if bin_special == "exhausted":
            bin_kwargs.update(error="budget_exhausted: cap", submitted_patch=None)
        if bin_fb is not None:
            bin_kwargs["feedback"] = bin_fb
        _write(runs, "q2_bin", f"bin_{suf}_v{v}", **bin_kwargs)
        _write(
            runs, "q2_acc", f"acc_{suf}_v{v}",
            task_id=tid, version_idx=v, q=2, feedback="acc", success=acc_ok, submitted_patch=patch, n_turns=2,
        )

    # 无效与报错会话必须被排除，不进入 bin 对 acc 配对
    _write(runs, "q2_bin", "bin_05_v0", task_id="sweep_S4_L25_d0_05", version_idx=0, q=2, tool_calls=[{"step_type": "run_command"}])
    _write(runs, "q2_acc", "acc_05_v0", task_id="sweep_S4_L25_d0_05", version_idx=0, q=2, feedback="acc", success=True, submitted_patch=patch)
    _write(runs, "q2_bin", "bin_05_v1", task_id="sweep_S4_L25_d0_05", version_idx=1, q=2, feedback="bin", success=True, submitted_patch=patch)
    _write(runs, "q2_acc", "acc_05_v1", task_id="sweep_S4_L25_d0_05", version_idx=1, q=2, feedback="acc", error="editor_error: boom")

    monkeypatch.setattr(analyze_l25_q, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_l25_q.py", "--exps", "q0", "q2_bin", "q2_acc"])
    analyze_l25_q.main()
    output = capsys.readouterr().out

    # 排除两条（无效 + 报错）
    assert "排除（无效/报错）2" in output
    assert "排除：q2_bin/bin_05_v0" in output
    assert "排除：q2_acc/acc_05_v1" in output

    # 汇总表按 feedback 分组，q=2(acc) 与 bin 分开
    summary_rows = [line.split() for line in output.splitlines() if line.startswith("white")]
    q_labels = {row[1] for row in summary_rows}
    assert q_labels == {"0", "2", "q=2(acc)"}
    # q=2 bin 全部：n=9 (8 个配对 + (05,1))，成功 2，耗尽 1，答错 6
    bin_all = next(row for row in summary_rows if row[1] == "2" and row[2] == "0")
    assert bin_all[3:7] == ["9", "2", "1", "6"]
    # q=2(acc) 全部：n=9 (8 个配对 + (05,0))，成功 8，耗尽 0，答错 1
    acc_all = next(row for row in summary_rows if row[1] == "q=2(acc)" and row[2] == "0")
    assert acc_all[3:7] == ["9", "8", "0", "1"]

    # q=0 对 q>0 配对表对两种 feedback 各出一张
    assert "配对：white q=0 对 white q=2（同一任务同一版本，两边都可计入才算）" in output
    assert "配对：white q=0 对 white q=2(acc)（同一任务同一版本，两边都可计入才算）" in output

    # 同 q 下 bin 对 acc 配对表：n=8，两边都成 1，只 acc 成 6，只 bin 成 0，都失败 1，McNemar p=0.03125
    assert "配对（同 q 下 bin 对 acc）：white q=2 bin 对 q=2(acc)" in output
    bin_acc_section = output.split("配对（同 q 下 bin 对 acc）")[1].split("\nq>0 逐会话")[0]
    assert "全部       n=  8  两边都成  1  只 acc 成  6  只 bin 成  0  都失败  1  McNemar p=0.03125" in bin_acc_section
    assert "|系数|=1   n=  6  两边都成  1  只 acc 成  5  只 bin 成  0  都失败  0  McNemar p=0.0625" in bin_acc_section
    assert "|系数|≥2   n=  2  两边都成  0  只 acc 成  1  只 bin 成  0  都失败  1  McNemar p=1" in bin_acc_section
