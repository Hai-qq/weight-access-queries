"""R4/R5 两臂配对的提示词、会话、计划和机械判定。"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from wspb.families.sweep import generate_sweep_specs
from wspb.families.toy_sum4 import make_toy_sum4
from wspb.harness import runner, session
from wspb.harness.editors import QuotaExceededError, Turn
from wspb.nets import to_text
from wspb.tasks import PROMPT_WEIGHT_DECIMALS, load_task

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_r45_pair as analysis
import make_r45pair_plan as plans
from analyze_sweep import classify_result


def test_s4_specs_keep_original_prefix():
    original = generate_sweep_specs("S4")
    extended = generate_sweep_specs("S4", n_tasks=8)
    assert len(original) == 4
    assert [spec.index for spec in extended] == list(range(1, 9))
    assert extended[:4] == original


def test_white_tools_file_changes_only_two_passages():
    task = load_task(ROOT / "data/redundant_r45/red_S4_R1_r5_02.pkl")
    full = task.render_prompt("white_tools", 1, 0)
    file_only = task.render_prompt("white_tools_file", 1, 0)
    listing = to_text(task.versions[1], unit_prefix="h", decimals=PROMPT_WEIGHT_DECIMALS)
    file_notice = (
        "The weights are not listed here. They are in the file `net.json` in your working directory, "
        f"rounded to {PROMPT_WEIGHT_DECIMALS} decimals (the same values a full listing would show)."
    )
    assert len(file_only) < 10000
    assert "## Network Weights" in file_only
    assert not re.search(r"^[hg]\d+: w_in=", file_only, re.MULTILINE)
    assert file_only == full.replace(listing, file_notice, 1).replace(
        "The file `net.json` there contains exactly the network shown above (same rounded values).",
        "The file `net.json` there contains the full network (the weights described above).",
        1,
    )
    with pytest.raises(ValueError, match="white_tools_file requires q=0"):
        task.render_prompt("white_tools_file", 1, 1)


@pytest.fixture
def work_dir(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(session, "tempfile", SimpleNamespace(mkdtemp=lambda **_: str(work)))
    return work


SUBMIT = '```submit\n{"zero_units": [0]}\n```'


def test_white_tools_file_session(tmp_path, work_dir):
    task = make_toy_sum4()

    class Editor:
        def start(self, prompt, cwd):
            assert json.loads((cwd / "net.json").read_text()) == task.net_json(0)
            assert not (cwd / "query.py").exists()
            return Turn(text=SUBMIT, tool_calls=[{"tool_name": "read_file", "parameters": {"path": "net.json"}}])

    options = dict(
        session_id="fake", task=task, version_idx=0, condition="white_tools_file",
        editor=Editor(), session_dir=tmp_path / "session",
    )
    with pytest.raises(ValueError, match="white_tools_file requires q=0"):
        session.run_session(**options, q=1)
    result = session.run_session(**options, q=0)
    assert "query_budget" not in result
    assert classify_result(result) == "valid"
    assert classify_result({**result, "tool_audit": {"flags": ["outside"]}}) == "invalid"


BASE_ROW = {
    "session_id": "fake", "task_path": "toy.pkl", "version_idx": 0,
    "condition": "black_tools", "q": 0, "editor": plans.EDITOR,
}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("budget", [0, -1, 1.5, True, "5", None])
def test_bad_query_budgets_have_line_numbers(tmp_path, budget):
    plan = write_jsonl(tmp_path / "plan.jsonl", [BASE_ROW, {**BASE_ROW, "session_id": "bad", "query_budget": budget}])
    with pytest.raises(ValueError, match=r"positive integer at .*plan\.jsonl:2"):
        runner.load_plan(plan)


@pytest.mark.parametrize("condition", ["white", "black", "white_tools", "white_tools_file"])
def test_query_budget_is_only_for_black_tools(tmp_path, condition):
    plan = write_jsonl(tmp_path / "plan.jsonl", [{**BASE_ROW, "condition": condition, "query_budget": 5}])
    with pytest.raises(ValueError, match=r"only allowed for black_tools at .*plan\.jsonl:1"):
        runner.load_plan(plan)


def send_query(cwd, index):
    return subprocess.run(
        [sys.executable, "query.py", str(index)], cwd=cwd, capture_output=True, text=True, timeout=10,
    )


def test_runner_propagates_budget_and_cleans_answers(tmp_path, work_dir, monkeypatch):
    plan = write_jsonl(tmp_path / "plan.jsonl", [BASE_ROW])
    assert runner.load_plan(plan)[0].query_budget == 2000
    write_jsonl(plan, [{**BASE_ROW, "query_budget": 3}])
    monkeypatch.setattr(runner, "check_tools_python", lambda *_: None)

    class QueryingEditor:
        def start(self, prompt, cwd):
            assert "at most 3 queries in total" in prompt
            (cwd / "scratch.py").write_text("# 编辑者文件")
            for index in range(3):
                response = send_query(cwd, index)
                assert response.returncode == 0, response.stderr
            rejected = send_query(cwd, 0)
            assert rejected.returncode == 1 and "query budget exhausted" in rejected.stdout
            assert len(list((cwd / "answers").glob("*.json"))) == 3
            return Turn(text=SUBMIT)

    runs = tmp_path / "runs"
    session_dir = runs / "experiment" / "fake"
    rmtree = session.shutil.rmtree

    def after_persist(*args, **kwargs):
        assert (session_dir / "result.json").is_file()
        return rmtree(*args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(session.shutil, "rmtree", after_persist)
        summary = runner.run_plan(
            plan, exp="experiment", runs_dir=runs, task_loader=lambda _: make_toy_sum4(),
            editor_factory=lambda *_: QueryingEditor(),
        )
    assert summary.completed == 1
    result = json.loads((session_dir / "result.json").read_text())
    assert (result["query_budget"], result["n_queries"], result["n_queries_rejected"]) == (3, 3, 1)
    assert not (work_dir / "answers").exists()
    assert (work_dir / "scratch.py").is_file()
    assert len((session_dir / "queries.jsonl").read_text().splitlines()) == 4


def test_quota_interrupt_still_cleans_answers(tmp_path, work_dir):
    class Editor:
        def start(self, prompt, cwd):
            assert send_query(cwd, 0).returncode == 0
            raise QuotaExceededError("quota hit", matched_keyword="quota", raw_error_text="quota hit")

    location = tmp_path / "session"
    with pytest.raises(QuotaExceededError):
        session.run_session(
            session_id="fake", task=make_toy_sum4(), version_idx=0, condition="black_tools", q=0,
            editor=Editor(), session_dir=location,
        )
    assert not (location / "result.json").exists()
    assert (location / "queries.jsonl").is_file()
    assert not (work_dir / "answers").exists()


def test_cleanup_preserves_substituted_directory(tmp_path, work_dir, caplog):
    outside = tmp_path / "outside"
    outside.mkdir()
    answers = work_dir / "answers"
    answers.mkdir()
    original = answers.lstat()
    answers.rename(tmp_path / "original")
    answers.symlink_to(outside, target_is_directory=True)
    (outside / "keep").touch()
    session._remove_query_answers(work_dir, original)
    assert (outside / "keep").is_file()
    assert sum(record.levelname == "WARNING" for record in caplog.records) == 1


def test_cleanup_failure_warns_once(work_dir, monkeypatch, caplog):
    answers = work_dir / "answers"
    answers.mkdir()

    def denied(*args, **kwargs):
        raise PermissionError("fake removal failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(session.shutil, "rmtree", denied)
        session._remove_query_answers(work_dir, answers.lstat())
    assert answers.is_dir()
    assert sum(record.levelname == "WARNING" for record in caplog.records) == 1


@pytest.fixture(scope="module")
def main_rows():
    return plans.main_rows(ROOT / "data")


def fake_result(exp, row, *, suffix="", **overrides):
    record = {
        "condition": row["condition"], "session_id": row["session_id"] + suffix,
        "success": False, "n_queries": 0, "n_queries_rejected": 0, **overrides,
    }
    result = exp / record["session_id"] / "result.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(record), encoding="utf-8")
    return result


def test_main_plan_and_dry_run(main_rows, tmp_path):
    expected = {
        f"red_{scale}_R1_r{r}_{i:02d}"
        for scale, r, n in [("S4", 5, 8), ("S4", 4, 4), ("S3", 4, 4), ("S3", 5, 4)]
        for i in range(1, n + 1)
    }
    assert len(main_rows) == len({row["session_id"] for row in main_rows}) == 40
    assert {Path(row["task_path"]).stem for row in main_rows} == expected
    for white, black in zip(main_rows[::2], main_rows[1::2], strict=True):
        path = Path(white["task_path"])
        assert path.is_absolute() and path.is_file()
        assert black["task_path"] == str(path)
        assert black["query_budget"] == 2000 and "query_budget" not in white
        assert white["condition"] == ("white_tools_file" if path.stem.startswith("red_S4_") else "white_tools")
        assert black["condition"] == "black_tools"
        for row in (white, black):
            assert (row["version_idx"], row["q"], row["editor"]) == (0, 0, plans.EDITOR)
            assert row["session_id"] == f"{path.stem}_v0_{row['condition']}_q0"
    plan = write_jsonl(tmp_path / "main.jsonl", main_rows)
    lines = runner.format_dry_run_lines(runner.load_plan(plan), exp="r45pair", runs_dir=tmp_path)
    assert len(lines) == 40 and all(line.startswith("[RUN]") for line in lines)
    assert sum("cond=white_tools_file" in line and "net.json" in line for line in lines) == 12
    bad = write_jsonl(tmp_path / "bad.jsonl", [{**main_rows[0], "q": 1}])
    with pytest.raises(ValueError, match=r"white_tools_file requires q=0 at .*:1"):
        runner.load_plan(bad)


def test_retry_and_followup_cli(main_rows, tmp_path, capsys):
    runs = tmp_path / "runs"
    exp = runs / "r45pair"
    recovered, retry_failed, unused_retry, invalid, missing, recovered_success = main_rows[1:12:2]
    expired = "editor_error: fake"
    fake_result(exp, recovered, error=expired)
    fake_result(exp, recovered, suffix="_retry1", error="timeout: fake", n_queries=100)
    fake_result(exp, retry_failed, error=expired)
    fake_result(exp, retry_failed, suffix="_retry1", error=expired)
    fake_result(exp, unused_retry, success=True)
    fake_result(exp, unused_retry, suffix="_retry1")
    fake_result(exp, invalid, tool_audit={"flags": ["test"]})
    fake_result(exp, recovered_success, error=expired)
    fake_result(exp, recovered_success, suffix="_retry1", success=True)
    assert plans.effective_result(exp, recovered["session_id"]).category == "exhausted"
    assert plans.effective_result(exp, retry_failed["session_id"]).category == "error"
    assert plans.effective_result(exp, unused_retry["session_id"]).success
    # 报错了还没重跑：当没跑完，不能直接剔掉后给出定论。
    assert plans.effective_result(exp, missing["session_id"]) is None
    fake_result(exp, missing, error=expired)
    assert plans.effective_result(exp, missing["session_id"]) is None
    plans.main(["followup", "--exp", exp.name, "--runs-dir", str(runs), "--out", str(tmp_path / "pending.jsonl")])
    pending_ids = [json.loads(line)["session_id"] for line in (tmp_path / "pending.jsonl").read_text().splitlines()]
    assert missing["session_id"] + "_b20k" not in pending_ids
    (exp / missing["session_id"] / "result.json").unlink()

    original = write_jsonl(tmp_path / "sample.jsonl", [
        {**recovered, "extra": "preserved"}, {**retry_failed, "session_id": retry_failed["session_id"] + "_retry1"},
        invalid, missing, unused_retry,
    ])
    out = tmp_path / "retry.jsonl"
    plans.main(["retry", "--plan", str(original), "--exp", exp.name, "--runs-dir", str(runs), "--out", str(out)])
    assert plans.read_result(exp, missing["session_id"]) is None
    assert f"未跑完，跳过 {missing['session_id']}" in capsys.readouterr().out
    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        {**recovered, "extra": "preserved", "session_id": recovered["session_id"] + "_retry1"},
    ]
    plans.main(["followup", "--exp", exp.name, "--runs-dir", str(runs), "--out", str(out)])
    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        {**recovered, "query_budget": 20000, "session_id": recovered["session_id"] + "_b20k"},
    ]


def score_result(*, success=False, category="valid", **fields):
    return plans.SessionResult(Path("result.json"), {"success": success, **fields}, category)


def make_pair(spec, *, white=True, black=True, r=5, n_queries=1800, width=60, baseline=100):
    return analysis.Pair(
        f"red_S4_R1_r{r}_{spec:02d}", "S4", r, spec, width, analysis.Baseline(baseline, True), None,
        score_result(success=white), score_result(success=black, n_queries=n_queries), None,
    )


@pytest.mark.parametrize(("a", "r", "status"), [
    (6, 0, "成立"), (5, 0, "部分成立"), (6, 1, "部分成立"), (3, 0, "不成立"),
])
def test_b4_boundaries(a, r, status):
    pairs = [make_pair(i, white=i > r, black=not (r < i <= r + a)) for i in range(1, 9)]
    lines = analysis.pair_judgment("B4", pairs)
    assert lines[0] == f"B4 {status}｜A={a}，R={r}"
    assert ["01–04" in lines[1], "05–08" in lines[2], "01–08（另列）" in lines[3]] == [True, True, True]
    assert all("双侧精确符号检验" in line for line in lines[1:])
    assert analysis.sign_p(6, 0) == 0.03125
    assert analysis.sign_p(0, 0) == 1


def test_other_black_failure_is_neither_a_nor_r():
    # 预注册第一节：不读权重没成功但查询不到预算 90%，单列，不算只读权重成，也不算反向。
    pair = make_pair(1, white=True, black=False, n_queries=500)
    assert analysis.pair_outcome(pair) == "读权重成、不读权重其他失败"
    assert analysis.directional_counts([pair]) == (0, 0)
    assert analysis.pair_outcome(make_pair(2, white=False, black=False, n_queries=500)) == "都败"


@pytest.mark.parametrize(("queries", "expected"), [
    ([[], [0], [1], [2], [0, 1]], "是"),  # 先查原网络再逐个清零：B2 会话的做法
    ([[0], [2], [1]], "是"),
    ([[], [0], [0, 1], [2], [1]], "否"),
    ([[0], [1]], "否"),
])
def test_singleton_scan_skips_original_network(tmp_path, queries, expected):
    log = tmp_path / "queries.jsonl"
    log.write_text("".join(
        json.dumps({"zero_units": units, "accepted": True, "query_id": i}) + "\n"
        for i, units in enumerate(queries)
    ), encoding="utf-8")
    session = plans.SessionResult(tmp_path / "result.json", {"query_log": "queries.jsonl"}, "valid")
    assert analysis.starts_with_singletons(session, 3) == expected


def test_b5_partial_at_two():
    pairs = [make_pair(i, r=4, black=i > 2) for i in range(1, 5)]
    assert analysis.pair_judgment("B5", pairs) == ["B5 部分成立｜A=2，R=0"]


@pytest.mark.parametrize(("name", "matched", "status"), [
    ("B6", 18, "成立"), ("B6", 17, "部分成立"), ("B6", 15, "部分成立"), ("B6", 14, "不成立"),
    ("B7", 16, "成立"), ("B7", 15, "部分成立"), ("B7", 12, "部分成立"), ("B7", 11, "不成立"),
])
def test_accuracy_judgment_boundaries(name, matched, status):
    budget, full, partial = (2000, 90, 75) if name == "B6" else (20000, 80, 60)
    pair = make_pair(1, width=budget - 69)
    assert pair.predicted_hundredths == 100 * budget
    sessions = [
        (pair, score_result(success=i < matched, category="valid" if i < matched else "exhausted"))
        for i in range(20)
    ]
    sessions += [(pair, score_result(category=category)) for category in ("invalid", "error")]
    line = analysis.accuracy_judgment(name, sessions, budget=budget, full=full, partial=partial)
    assert line.startswith(f"{name} {status}｜命中 {matched}/20")


@pytest.mark.parametrize(("queries", "rejected", "budget", "expected"), [
    (1800, 0, None, True), (1799, 0, None, False),
    # 参数错误被拒（越界、超过 k 个）不算查询受限；预算拒绝只在查询数已到预算时发生。
    (4, 1, None, False), (2000, 3, None, True),
    (17999, 0, 20000, False), (18000, 0, 20000, True),
])
def test_query_limit_triggers(queries, rejected, budget, expected):
    fields = {"n_queries": queries, "n_queries_rejected": rejected}
    if budget is not None:
        fields["query_budget"] = budget
    assert analysis.query_limited(score_result(**fields)) is expected
    assert not analysis.query_limited(score_result(success=True, **fields))


def baseline_row(row, queries, *, success=True, method="raw_group_test"):
    return dict(task_id=Path(row["task_path"]).stem, version_idx=0, method=method, success=success, n_queries=queries)


def test_baseline_precedence_bounds_and_conflicts(tmp_path, main_rows):
    first, second = main_rows[1:4:2]
    blackbox = tmp_path / "blackbox"
    write_jsonl(blackbox / "redundant_r45.jsonl", [
        baseline_row(first, 20000, success=False), baseline_row(second, 1000, success=False),
    ])
    extended = blackbox / "redundant_r45_budget100k.jsonl"
    write_jsonl(extended, [baseline_row(first, 22000), baseline_row(second, 2000, success=False)])
    write_jsonl(blackbox / "redundant_shrink.jsonl", [baseline_row(first, 5000, method="raw_group_shrink")])
    records = analysis.load_baselines(tmp_path)
    first_task, second_task = (Path(row["task_path"]).stem for row in (first, second))
    assert records[first_task, 0, "raw_group_test"].display() == "22000"
    assert records[second_task, 0, "raw_group_test"].display() == "2000（下界）"
    assert records[first_task, 0, "raw_group_shrink"].queries == 5000
    write_jsonl(blackbox / "redundant_r5new.jsonl", [baseline_row(first, 22001)])
    with pytest.raises(ValueError, match="成功基线查询数不一致"):
        analysis.load_baselines(tmp_path)


def test_report_missing_then_complete_with_retries_and_followups(tmp_path, main_rows):
    exp, followup = "r45pair", "r45pair_b20k"
    blackbox = tmp_path / "blackbox"
    black_rows = main_rows[1::2]
    write_jsonl(blackbox / "redundant_r45.jsonl", [
        baseline_row(row, 4000 if i < 2 else 100) for i, row in enumerate(black_rows)
    ])
    for row in main_rows:
        fake_result(tmp_path / "r45pair_smoke", row, success=True)
    report = analysis.build_report(tmp_path, exp, followup)
    for name, count in [("B4", 16), ("B5", 8), ("B6", 20), ("B7", 20)]:
        assert f"{name} 未定（缺 {count} 个会话）" in report
    assert report.count("| red_") == 20

    for row in main_rows[::2]:
        fake_result(tmp_path / exp, row, success="red_S3_R1_r4_01" not in row["session_id"])
    for i, row in enumerate(black_rows):
        if i < 2:
            fake_result(tmp_path / exp, row, error="editor_error: fake")
            fake_result(tmp_path / exp, row, suffix="_retry1", n_queries=1800)
        else:
            result = fake_result(tmp_path / exp, row, success=True, n_queries=600)
            if i == 2:
                width = load_task(row["task_path"]).versions[0].hidden_dims[0]
                entries = [{"accepted": True, "zero_units": [unit]} for unit in reversed(range(width))]
                write_jsonl(result.with_name("queries.jsonl"), [{"accepted": False, "zero_units": []}, *entries])
    fake_result(tmp_path / followup, black_rows[0], suffix="_b20k", success=True, n_queries=2501)
    # 报错会话还没重跑时，B4、B6 报未定，不先把它剔掉给定论。
    pending = tmp_path / exp / (black_rows[1]["session_id"] + "_retry1") / "result.json"
    saved = pending.read_text()
    pending.unlink()
    report = analysis.build_report(tmp_path, exp, followup)
    assert "B4 未定（缺 1 个会话）" in report and "B6 未定（缺 1 个会话）" in report
    pending.write_text(saved)
    report = analysis.build_report(tmp_path, exp, followup)
    assert "B4 不成立｜A=2，R=0" in report
    assert "B6 成立｜命中 20/20（100.0%）" in report
    assert "查询数 ÷ raw_group_test=6，开头逐个清零 H 个单元=是" in report
    assert "B7 未定（缺 1 个会话）" in report
    assert "S3 读权重臂成功率 7/8" in report
    assert "先抽读会话找原因再报 B4–B7" in report

    fake_result(tmp_path / followup, black_rows[1], suffix="_b20k", success=True, n_queries=3500)
    output = tmp_path / "report.txt"
    analysis.main(["--exp", exp, "--followup-exp", followup, "--runs-dir", str(tmp_path), "--out", str(output)])
    report = output.read_text()
    assert "B7 成立｜命中 2/2（100.0%）" in report
    assert "B7 成功会话查询数｜中位 3000.5，最大 3500" in report
