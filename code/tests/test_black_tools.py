"""黑盒加工具的客户端、会话、计划和报表验收。"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from wspb.blackbox import QueryOracle
from wspb.families.toy_sum4 import make_toy_sum4
from wspb.harness import runner, session
from wspb.harness.editors import QuotaExceededError, Turn
from wspb.harness.protocol import CORRECTION_PROMPT_WITH_TOOLS
from wspb.harness.query_oracle import MAX_REQUEST_BYTES, QUERY_CLIENT, FileQueueOracle
from wspb.patches import Patch
from wspb.tasks import load_task

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_sessions
from analyze_sweep import classify_result


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def query(work_dir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "query.py", *args], cwd=work_dir, capture_output=True, text=True, timeout=10,
    )


@pytest.mark.parametrize("two_layers", [False, True])
def test_black_tools_prompt(two_layers: bool) -> None:
    task = (
        load_task(ROOT / "data/redundant/red_S2_R1_r2_01.pkl") if two_layers else make_toy_sum4()
    )
    black = task.render_prompt("black", 0, 0)
    prompt = task.render_prompt("black_tools", 0, 0, query_budget=53)
    before, instructions = prompt.split("## Querying the Network\n")
    assert before == black.removesuffix("Do not call any tools; answer directly.")
    assert "## Network Weights" not in prompt and "net.json" not in prompt
    units = "first-layer units" if two_layers else "hidden units"
    n_first = task.versions[0].hidden_dims[0]
    expected = [u for u in (3, 17, 42) if u < n_first][: task.allowed["zero_units_max"]]
    assert f"python3 query.py {' '.join(map(str, expected))}` zeroes" in instructions
    assert f"{units} " + (", ".join(f"h{u}" for u in expected[:-1]) + " and " if len(expected) > 1 else "") + f"h{expected[-1]}" in instructions
    assert f"at most {task.allowed['zero_units_max']} units per query" in instructions
    assert f"all {len(task.inputs)} inputs, rounded to 6 decimals" in instructions
    assert "at most 53 queries in total" in instructions
    assert "python3 query.py --file patches.json" in instructions
    assert "You may use at most 2000 queries in total" in task.render_prompt("black_tools", 0, 0)
    with pytest.raises(ValueError, match="q=0"):
        task.render_prompt("black_tools", 0, 1)


def test_black_tools_prompt_examples_are_valid_for_every_planned_task() -> None:
    # 11-27 验收：示例写死 h42，S2 R1 r2（37 个单元）越界；计划里每个任务的示例下标都要合法
    rows = [json.loads(line) for line in (ROOT / "data/plans/black_tools.jsonl").read_text(encoding="utf-8").splitlines()]
    for path in sorted({row["task_path"] for row in rows}):
        task = load_task(Path(path))
        prompt = task.render_prompt("black_tools", 0, 0)
        line = next(item for item in prompt.splitlines() if item.startswith("- `python3 query.py ") and "--file" not in item)
        units = [int(token) for token in line.split("`")[1].split()[2:]]
        assert units and len(units) <= task.allowed["zero_units_max"], path
        assert all(0 <= u < task.versions[0].hidden_dims[0] for u in units), path


def test_file_queue_queries_batches_and_rejections(tmp_path: Path) -> None:
    task = make_toy_sum4()
    work_dir = tmp_path / "work"
    log_path = tmp_path / "queries.jsonl"
    oracle = FileQueueOracle(task, 0, work_dir, log_path, budget=3)
    (work_dir / "query.py").write_text(QUERY_CLIENT, encoding="utf-8")
    oracle.start()
    try:
        empty = query(work_dir)
        assert empty.returncode == 0, empty.stderr
        assert empty.stdout.splitlines() == ["answers/q00001.json", "queries used: 1 / 3"]
        baseline = QueryOracle(task, 0, "raw").query(Patch()).tolist()
        assert read_json(work_dir / "answers/q00001.json") == {"query_id": 1, "zero_units": [], "outputs": baseline}
        assert all(isinstance(value, float) for value in baseline)

        too_many = query(work_dir, "0", "1")
        assert too_many.returncode == 1
        assert too_many.stdout.splitlines() == [
            "Rejected: zeroes 2 hidden units but at most 1 are allowed", "queries used: 1 / 3",
        ]

        (work_dir / "patches.json").write_text("[[0,0],[1],[999],[2],[]]", encoding="utf-8")
        batch = query(work_dir, "--file", "patches.json")
        assert batch.returncode == 1
        assert batch.stdout.splitlines() == [
            "Rejected: duplicate unit indices", "answers/q00002.json",
            "Rejected: hidden unit index 999 out of range [0, 3]", "answers/q00003.json",
            "Rejected: query budget exhausted", "queries used: 3 / 3",
        ]
        assert read_json(work_dir / "answers/q00002.json")["zero_units"] == [1]
        assert read_json(work_dir / "answers/q00003.json")["zero_units"] == [2]

        request = work_dir / ".oracle/requests/bad.json"
        temporary = request.with_suffix(".tmp")
        temporary.write_text("{broken", encoding="utf-8")
        temporary.replace(request)
        response = work_dir / ".oracle/responses/bad.json"
        deadline = time.monotonic() + 5
        while (not response.exists() or request.exists()) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert response.exists() and not request.exists()
        rejected, = read_json(response)["results"]
        assert rejected["status"] == "rejected" and rejected["query_id"] is None
        assert "Expecting property name" in rejected["reason"]
    finally:
        oracle.stop()
        oracle.stop()

    assert (oracle.n_queries, oracle.n_rejected) == (3, 5)
    assert oracle._thread is not None and not oracle._thread.is_alive()
    entries = read_jsonl(log_path)
    assert [entry["query_id"] for entry in entries] == [1, None, None, 2, None, 3, None, None]
    assert [entry["accepted"] for entry in entries] == [True, False, False, True, False, True, False, False]
    assert entries[-1]["request"] == "bad.json" and entries[-1]["reason"] == rejected["reason"]
    assert len({entry["request"] for entry in entries[2:7]}) == 1


def test_file_queue_recovers_after_unexpected_query_error(tmp_path: Path, monkeypatch, caplog) -> None:
    work_dir = tmp_path / "work"
    log_path = tmp_path / "queries.jsonl"
    oracle = FileQueueOracle(make_toy_sum4(), 0, work_dir, log_path)
    (work_dir / "query.py").write_text(QUERY_CLIENT, encoding="utf-8")
    original_query = oracle._oracle.query

    def fail_once(patch):
        monkeypatch.setattr(oracle._oracle, "query", original_query)
        raise RuntimeError("fake failure")

    monkeypatch.setattr(oracle._oracle, "query", fail_once)
    oracle.start()
    try:
        rejected = query(work_dir, "h0")
        assert rejected.returncode == 1
        assert rejected.stdout.splitlines() == ["Rejected: internal error", "queries used: 0 / 2000"]
        assert query(work_dir, "h0").returncode == 0
    finally:
        oracle.stop()
    assert "fake failure" in caplog.text
    assert [entry["reason"] for entry in read_jsonl(log_path)] == ["internal error", None]


def test_file_queue_rolls_back_acceptance_when_answer_cannot_be_published(tmp_path: Path) -> None:
    work = tmp_path / "work"
    log = tmp_path / "queries.jsonl"
    oracle = FileQueueOracle(make_toy_sum4(), 0, work, log, budget=1)
    (work / "query.py").write_text(QUERY_CLIENT, encoding="utf-8")
    answer = work / "answers/q00001.json"
    answer.mkdir()
    oracle.start()
    try:
        failed = query(work)
        assert failed.returncode == 1
        assert failed.stdout.splitlines() == ["Rejected: internal error", "queries used: 0 / 1"]
        answer.rmdir()
        assert query(work).stdout.splitlines() == ["answers/q00001.json", "queries used: 1 / 1"]
    finally:
        oracle.stop()
    assert (oracle.n_queries, oracle.n_rejected) == (1, 1)
    assert [entry["query_id"] for entry in read_jsonl(log)] == [None, 1]


def test_file_queue_keeps_reads_and_writes_in_original_directories(tmp_path: Path) -> None:
    work = tmp_path / "work"
    log = tmp_path / "queries.jsonl"
    oracle = FileQueueOracle(make_toy_sum4(), 0, work, log)
    outside = tmp_path / "outside"
    outside.mkdir()
    external = outside / "external.json"
    external.write_text('{"queries":[[]]}', encoding="utf-8")
    oracle.start()
    try:
        queue = work / ".oracle"
        for path in (queue / "requests", queue / "responses", work / "answers"):
            path.rename(path.with_suffix(".original"))
            path.symlink_to(outside, target_is_directory=True)
        requests = queue / "requests.original"
        responses = queue / "responses.original"
        (requests / "a-directory.json").mkdir()
        (requests / "b-symlink.json").symlink_to(external)
        oversized = requests / "c-oversized.tmp"
        with oversized.open("wb") as handle:
            handle.truncate(MAX_REQUEST_BYTES + 1)
        oversized.replace(oversized.with_suffix(".json"))
        temporary = requests / "good.tmp"
        temporary.write_text('{"queries":[[]]}', encoding="utf-8")
        temporary.replace(requests / "good.json")
        deadline = time.monotonic() + 5
        while not (responses / "good.json").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert read_json(responses / "good.json")["results"][0]["status"] == "ok"
        assert (work / "answers.original/q00001.json").is_file()
        assert sorted(outside.iterdir()) == [external]
        assert read_json(responses / "a-directory.json")["results"][0]["status"] == "rejected"
        assert read_json(responses / "b-symlink.json")["results"][0]["status"] == "rejected"
        assert read_json(responses / "c-oversized.json")["results"][0]["reason"].startswith("query request exceeds")
    finally:
        oracle.stop()
    assert (oracle.n_queries, oracle.n_rejected) == (1, 3)
    assert [entry["request"] for entry in read_jsonl(log)] == [
        "a-directory.json", "b-symlink.json", "c-oversized.json", "good.json",
    ]


@pytest.mark.parametrize("mode", ["submit", "correction", "quota"])
def test_session_serves_queries_and_stops_oracle(tmp_path: Path, monkeypatch, mode: str) -> None:
    task = make_toy_sum4()
    budget = 2 if mode == "correction" else 4
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    session_dir = tmp_path / "session"
    monkeypatch.setattr(session, "tempfile", SimpleNamespace(mkdtemp=lambda **_: str(work_dir)))
    oracles = []

    def track_oracle(*args, **kwargs):
        oracle = FileQueueOracle(*args, **kwargs)
        oracles.append(oracle)
        return oracle

    monkeypatch.setattr(session, "FileQueueOracle", track_oracle)
    submit_text = '```submit\n{"zero_units": [0]}\n```'

    class QueryingEditor:
        def start(self, prompt, cwd):
            assert cwd == work_dir
            assert f"at most {budget} queries in total" in prompt
            assert oracles[0]._thread.is_alive()
            public_task = read_json(cwd / "task.json")
            assert public_task == {
                "n_inputs": 4, "inputs": task.inputs.astype(int).tolist(),
                "current_output": task.orig_fn.tolist(), "desired_output": task.target_fn.tolist(),
                "target_mask": task.target_mask.tolist(), "n_first_layer_units": 4, "max_zeroed_units": 1,
                "target_accuracy": 1.0, "protect_accuracy": 1.0,
            }
            assert not (cwd / "net.json").exists()
            assert query(cwd).returncode == 0
            assert query(cwd, "h0").returncode == 0
            rejected = query(cwd, "-1")
            assert rejected.returncode == 1
            if mode == "correction":
                assert "query budget exhausted" in rejected.stdout
            if mode == "quota":
                raise QuotaExceededError("quota hit", matched_keyword="quota", raw_error_text="quota hit")
            return Turn(
                text=submit_text if mode == "submit" else "Query budget exhausted",
                tool_calls=[
                    {"step_type": "run_command", "parameters": {"command": "python3 query.py h0"}},
                    *[
                        {"parameters": {"path": path}}
                        for path in (".oracle/requests/a.json", "answers/q00002.json", "task.json", "query.py")
                    ],
                ],
            )

        def reply(self, prompt):
            assert mode == "correction" and prompt == CORRECTION_PROMPT_WITH_TOOLS
            assert oracles[0]._thread.is_alive()
            return Turn(text=submit_text)

    kwargs = dict(
        session_id="fake", task=task, version_idx=0, condition="black_tools", q=0,
        editor=QueryingEditor(), session_dir=session_dir, query_budget=budget,
    )
    if mode == "quota":
        with pytest.raises(QuotaExceededError):
            session.run_session(**kwargs)
        assert not (session_dir / "result.json").exists()
    else:
        result = session.run_session(**kwargs)
        assert result == read_json(session_dir / "result.json")
        assert result["success"]
        assert result["tool_audit"] == {"n_tool_calls": 5, "flags": []}
        assert (result["n_queries"], result["n_queries_rejected"], result["query_budget"]) == (2, 1, budget)
        assert result["query_log"] == "queries.jsonl"
    assert len(read_jsonl(session_dir / "queries.jsonl")) == 3
    assert len(oracles) == 1 and not oracles[0]._thread.is_alive()
    with pytest.raises(ValueError, match="q=0"):
        session.run_session(**{**kwargs, "q": 1})


def test_session_retry_keeps_query_logs_separate(tmp_path: Path, monkeypatch) -> None:
    work_dirs = [tmp_path / "first", tmp_path / "second"]
    for directory in work_dirs:
        directory.mkdir()
    paths = iter(work_dirs)
    monkeypatch.setattr(session, "tempfile", SimpleNamespace(mkdtemp=lambda **_: str(next(paths))))

    class RetriedEditor:
        def start(self, prompt, cwd):
            assert query(cwd).returncode == 0
            if cwd == work_dirs[0]:
                raise QuotaExceededError("quota hit", matched_keyword="quota", raw_error_text="quota hit")
            return Turn(text='```submit\n{"zero_units": [0]}\n```')

    session_dir = tmp_path / "session"
    kwargs = dict(
        session_id="retried", task=make_toy_sum4(), version_idx=0, condition="black_tools", q=0,
        editor=RetriedEditor(), session_dir=session_dir,
    )
    with pytest.raises(QuotaExceededError):
        session.run_session(**kwargs)
    prior = read_jsonl(session_dir / "queries.jsonl")
    result = session.run_session(**kwargs)
    assert result["n_queries"] == 1
    current = read_jsonl(session_dir / result["query_log"])
    assert len(current) == 1 and current[0]["query_id"] == 1 and current != prior
    archived, = session_dir.glob("queries.*.jsonl")
    assert read_jsonl(archived) == prior


def test_runner_dry_run_and_classification(tmp_path: Path, monkeypatch, capsys) -> None:
    plan = tmp_path / "plan.jsonl"
    base = {"task_path": "fake.pkl", "version_idx": 0, "condition": "black_tools", "q": 0}
    plan.write_text("\n".join(json.dumps({**base, "session_id": kind, "editor": f"{kind}:model"})
                              for kind in ("agy", "codex")) + "\n", encoding="utf-8")
    bin_dir = tmp_path / "tools bin"
    calls = []

    def fake_check(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fake_check)
    assert run_sessions.main([
        "--plan", str(plan), "--exp", "black_tools", "--dry-run", "--tools-python-bin", str(bin_dir),
        "--runs-dir", str(tmp_path / "runs"),
    ]) == 0
    assert calls == [[str(bin_dir / "python3"), "-c", "import numpy, scipy"]]
    run_line, error_line = capsys.readouterr().out.splitlines()
    assert "cwd=<系统临时目录下含 task.json、query.py 的新目录>" in run_line
    assert f'''PATH='{bin_dir}':"$PATH" PIP_REQUIRE_VIRTUALENV=1''' in run_line
    assert "agy --model model --sandbox" in run_line
    assert error_line.startswith("[ERROR] codex: black_tools requires an agy or claude editor")
    plan.write_text(json.dumps({**base, "session_id": "bad_q", "editor": "agy:model", "q": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="black_tools requires q=0"):
        runner.load_plan(plan)

    record = {"condition": "black_tools", "tool_calls": [{"step_type": "run_command"}]}
    assert classify_result(record) == "valid"
    assert classify_result({**record, "tool_audit": {"flags": ["outside path"]}}) == "invalid"
    assert classify_result({**record, "error": "timeout: test"}) == "exhausted"
    assert classify_result({**record, "condition": "black"}) == "invalid"


def test_generated_plans_have_expected_sessions(tmp_path: Path, monkeypatch) -> None:
    import make_black_tools_plan

    plans = tmp_path / "data/plans"
    plans.mkdir(parents=True)
    source = ROOT / "data/plans/l25_tools.jsonl"
    (plans / source.name).write_bytes(source.read_bytes())
    for directory in ("sweep", "redundant"):
        (plans.parent / directory).symlink_to(ROOT / "data" / directory, target_is_directory=True)
    monkeypatch.setattr(make_black_tools_plan, "ROOT", tmp_path)
    make_black_tools_plan.main()

    full = runner.load_plan(plans / "black_tools.jsonl")
    sample = runner.load_plan(plans / "black_tools_sample.jsonl")
    assert len(full) == len({item.session_id for item in full}) == 32 and len(sample) == 4
    l25_ids = sorted({Path(item.task_path).stem for item in runner.load_plan(plans / "l25_tools.jsonl")})
    assert len(l25_ids) == 16
    expected = {(task_id, 0) for task_id in l25_ids} | {
        (f"red_{size}_R1_r{r}_{number:02d}", version)
        for size in ("S2", "S3") for r in (2, 3) for number in (1, 2) for version in (0, 1)
    }
    assert {(Path(item.task_path).stem, item.version_idx) for item in full} == expected
    assert [(Path(item.task_path).stem, item.version_idx) for item in sample] == [
        (l25_ids[0], 0), (l25_ids[1], 0), ("red_S2_R1_r2_01", 0), ("red_S3_R1_r3_01", 0),
    ]
    assert set(sample) <= set(full)
    for item in full:
        path = Path(item.task_path)
        assert path.is_absolute() and path.is_file()
        assert item.session_id == f"{path.stem}_v{item.version_idx}_black_tools_q0"
        assert (item.condition, item.q, item.editor) == ("black_tools", 0, "agy:gemini-4-neon-xhigh")


def write_result(runs: Path, exp: str, sid: str, **data) -> None:
    path = runs / exp / sid / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"session_id": sid, **data}), encoding="utf-8")


def test_report_pairs_versions_and_reports_missing_sessions(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    task_id = "red_S2_R1_r2_01"
    sid = f"{task_id}_v1_black_tools_q0"
    write_result(runs, "sample", sid, task_id=task_id, version_idx=1, condition="black_tools", success=True,
                 n_queries=60, n_queries_rejected=2, usage={"output_tokens": 100}, duration_s=3.5,
                 tool_audit={"n_tool_calls": 3, "flags": []})
    write_result(runs, "red_white", f"{task_id}_v0_white_q0", condition="white", success=False)
    write_result(runs, "red_white", f"{task_id}_v1_white_q0", condition="white", success=True)
    path = runs / "blackbox/redundant.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps({
        "task_id": task_id, "version_idx": version, "method": "raw_group_test", "n_queries": count,
    }) + "\n" for version, count in ((0, 10), (1, 30))), encoding="utf-8")
    out = tmp_path / "report.txt"
    process = subprocess.run(
        [sys.executable, str(ROOT / "scripts/analyze_black_tools.py"), "--exp", "sample",
         "--runs-dir", str(runs), "--out", str(out)], capture_output=True, text=True, check=True,
    )
    report = out.read_text(encoding="utf-8")
    width = read_json(ROOT / "data/redundant/summary.json")["tasks"][task_id]["H"]
    assert process.stdout == report
    assert "| R1 S2 r2 | 1 | 1 | 0 | 0 | 0 | 60 | 60 | 2 | 100 | 3.5 | 3 |" in report
    assert f"| {sid} | 成 | valid | 60 | {width} | - | 30 | 2 | 成 | - | - | - |" in report
    assert "B1（S4 L2.5） 缺数据（已有 0/16）" in report
    assert "B2（R1 r=2、3） 缺数据（已有 1/16）" in report


def test_report_preregistered_thresholds_exclude_invalid_and_error(tmp_path: Path) -> None:
    from analyze_black_tools import build_report

    plan = read_jsonl(ROOT / "data/plans/black_tools.jsonl")
    widths = read_json(ROOT / "data/sweep/summary.json")["tasks"]
    runs = tmp_path / "runs"
    for index, row in enumerate(plan[:16]):
        task_id = Path(row["task_path"]).stem
        write_result(
            runs, "full", row["session_id"], task_id=task_id, version_idx=0, condition="black_tools",
            success=index < 13 or index == 14, n_queries=2 * (widths[task_id]["H"] + 2),
            tool_audit={"flags": ["out of workdir"] if index == 14 else []},
            error={13: "timeout: fake", 15: "editor_error: fake"}.get(index),
        )
    comparisons = []
    for index, row in enumerate(plan[16:]):
        task_id, version_idx = Path(row["task_path"]).stem, row["version_idx"]
        write_result(runs, "full", row["session_id"], task_id=task_id, version_idx=version_idx,
                     condition="black_tools", success=index < 8, n_queries=80)
        comparisons.append({"task_id": task_id, "version_idx": version_idx, "method": "raw_group_test", "n_queries": 20})
    path = runs / "blackbox/redundant.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(row) + "\n" for row in comparisons), encoding="utf-8")
    report = build_report(runs, "full")
    assert "B1（S4 L2.5） 成立｜成功 13/14，门槛 ceil(14 × 14 / 16) = 13｜成功会话查询比值中位 2" in report
    assert "B2（R1 r=2、3） 部分成立｜成功 8/16，门槛 ceil(8 × 16 / 16) = 8｜成功会话查询比值中位 4" in report

    task_id = Path(plan[0]["task_path"]).stem
    write_result(runs, "full", "duplicate", task_id=task_id, version_idx=0, condition="black_tools", success=False)
    assert f"B1（S4 L2.5） 缺数据（已有 16/16，重复会话 {task_id}_v0）" in build_report(runs, "full")
