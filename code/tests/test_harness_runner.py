"""runner.py 与 scripts/run_sessions.py 的单元测试（续跑、并发、额度熔断、usage.csv、dry-run）。"""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wspb.harness import runner
from wspb.harness.editors import CLAUDE_TOOLS, ClaudeEditor, QuotaExceededError, Turn
from wspb.harness.runner import USAGE_CSV_HEADER, load_plan, run_plan


@dataclass(frozen=True)
class FakePatch:
    zero_units: tuple[int, ...] = ()
    zero_inputs: tuple[int, ...] = ()


def fake_patch_from_json(d: dict[str, Any]) -> FakePatch:
    zu = tuple(sorted(set(int(x) for x in d.get("zero_units", []))))
    zi = tuple(sorted(set(int(x) for x in d.get("zero_inputs", []))))
    return FakePatch(zero_units=zu, zero_inputs=zi)


def fake_patch_to_json(patch: FakePatch) -> dict[str, Any]:
    return {"zero_units": list(patch.zero_units), "zero_inputs": list(patch.zero_inputs)}


class FakeTask:
    task_id = "toy_task"
    family = "toy_sum4"
    target_mask = np.array([True, True, True, True, False, False, False, False], dtype=bool)

    def render_prompt(self, condition: str, version_idx: int, q: int, feedback: str = "bin") -> str:
        return f"prompt:{condition}:{version_idx}:{q}:{feedback}"

    def evaluate(self, version_idx: int, patch: FakePatch) -> dict[str, Any]:
        ok = patch.zero_units == (version_idx,)
        return {"success": ok, "target_acc": 1.0 if ok else 0.5, "protect_acc": 1.0}


def _write_plan(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _load_cli_module(name: str):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_analyze_sweep_classifies_session_results() -> None:
    classify_result = _load_cli_module("analyze_sweep").classify_result
    old_error_step = {"step_type": "error_message"}
    assert classify_result({"tool_calls": [old_error_step]}) == "valid"
    assert classify_result({"tool_calls": [old_error_step, {"step_type": "run_command"}]}) == "invalid"
    assert classify_result({"error": "timeout: agy timed out", "tool_calls": [old_error_step]}) == "exhausted"
    assert classify_result({"error": "budget_exhausted: agy token cap", "submitted_patch": None}) == "exhausted"
    assert classify_result({"error": "response_error: agy failed"}) == "error"
    assert classify_result({"error": "timeout: agy timed out", "submitted_patch": {"zero_units": [0]}}) == "valid"


def test_analyze_sweep_pairs_only_valid_matching_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    cli = _load_cli_module("analyze_sweep")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_sweep.py", "--exp", "sweep_test"])
    sweep_dir = tmp_path / "data" / "sweep"
    sweep_dir.mkdir(parents=True)
    tasks = {}
    sessions = [
        ("05c1", 0, True, None),
        ("05c3", 0, True, None),
        ("05c1", 1, True, None),
        ("05c3", 1, False, "budget_exhausted: agy token cap"),
        ("06c1", 0, False, None),
        ("06c3", 0, True, None),
        ("06c1", 1, False, None),
        ("06c3", 1, False, None),
        ("07c1", 0, True, None),
        ("07c3", 0, False, "response_error: agy failed"),
        ("07c3", 1, True, None),
    ]
    for suffix, version, success, error in sessions:
        task_id = f"sweep_S4_L25_d0_{suffix}"
        tasks[task_id] = {"task_id": task_id, "H": 4, "k": 1, "removed_term": ["term", -int(suffix[-1])]}
        session_id = f"{task_id}_v{version}"
        session_dir = tmp_path / "runs" / "sweep_test" / session_id
        session_dir.mkdir(parents=True)
        result = {
            "session_id": session_id, "task_id": task_id, "version_idx": version,
            "success": success, "target_acc": int(success), "protect_acc": 1,
            "submitted_patch": None if error else {"zero_units": [0]}, "error": error,
        }
        (session_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (sweep_dir / "summary.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")

    cli.main()

    output = capsys.readouterr().out
    assert "报错 1" in output
    pairs = output.split("\n配对\n")[1].splitlines()
    assert pairs[0] == "配对数 4"
    assert pairs[2].split() == ["c1", "成功", "1", "1"]
    assert pairs[3].split() == ["c1", "失败", "1", "1"]


def test_load_plan_validation(tmp_path: Path) -> None:
    p = _write_plan(
        tmp_path / "dup.jsonl",
        [
            {"session_id": "s1", "task_path": "t.pkl", "version_idx": 0, "condition": "white", "q": 0, "editor": "agy:m"},
            {"session_id": "s1", "task_path": "t.pkl", "version_idx": 1, "condition": "white", "q": 0, "editor": "agy:m"},
        ],
    )
    with pytest.raises(ValueError, match="Duplicate session_id"):
        load_plan(p)

    p2 = _write_plan(tmp_path / "missing.jsonl", [{"session_id": "s1"}])
    with pytest.raises(ValueError, match="Missing keys"):
        load_plan(p2)

    # feedback 字段：缺省为 bin，显式 bin / acc 均合法
    p3 = _write_plan(
        tmp_path / "feedback_ok.jsonl",
        [
            {"session_id": "s_default", "task_path": "t.pkl", "version_idx": 0, "condition": "white", "q": 2, "editor": "agy:m"},
            {"session_id": "s_bin", "task_path": "t.pkl", "version_idx": 0, "condition": "white", "q": 2, "editor": "agy:m", "feedback": "bin"},
            {"session_id": "s_acc", "task_path": "t.pkl", "version_idx": 0, "condition": "white", "q": 2, "editor": "agy:m", "feedback": "acc"},
        ],
    )
    items = load_plan(p3)
    assert [it.feedback for it in items] == ["bin", "bin", "acc"]

    # 非法 feedback（错误字符串或非字符串）必须报错并指出行号
    for bad_val in ("raw", None, 1):
        p_bad = _write_plan(
            tmp_path / f"feedback_bad_{bad_val}.jsonl",
            [
                {"session_id": "s_ok", "task_path": "t.pkl", "version_idx": 0, "condition": "white", "q": 2, "editor": "agy:m"},
                {"session_id": "s_bad", "task_path": "t.pkl", "version_idx": 0, "condition": "white", "q": 2, "editor": "agy:m", "feedback": bad_val},
            ],
        )
        with pytest.raises(ValueError, match=r":2\b"):
            load_plan(p_bad)


def test_runner_resume_skips_completed_and_records_usage_csv(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    exp = "exp_resume"
    # 预先构造 s1 的已完成 result.json
    s1_dir = runs_dir / exp / "s1"
    s1_dir.mkdir(parents=True)
    (s1_dir / "result.json").write_text(json.dumps({"session_id": "s1", "success": True}), encoding="utf-8")

    plan = _write_plan(
        tmp_path / "plan.jsonl",
        [
            {
                "session_id": "s1",
                "task_path": "fake.pkl",
                "version_idx": 0,
                "condition": "white",
                "q": 0,
                "editor": "agy:gemini-4-neon-xhigh",
            },
            {
                "session_id": "s2",
                "task_path": "fake.pkl",
                "version_idx": 1,
                "condition": "white",
                "q": 0,
                "editor": "codex:gpt-6.2-astra:high",
            },
            {
                "session_id": "s3",
                "task_path": "fake.pkl",
                "version_idx": 2,
                "condition": "black",
                "q": 0,
                "editor": "claude:claude-opus-5-5:high",
            },
        ],
    )

    started_sessions: list[str] = []
    lock = threading.Lock()

    class ScriptedEditor:
        def __init__(self, spec: str, turns_dir: Path) -> None:
            self.spec = spec
            self.sid = turns_dir.parent.name

        def start(self, prompt: str, workdir: str | Path) -> Turn:
            with lock:
                started_sessions.append(self.sid)
            # s2 提交正确单元 1，s3 提交错误单元 0
            unit = 1 if self.sid == "s2" else 0
            usage = {"input_tokens": 200, "output_tokens": 50} if self.sid == "s2" else None
            return Turn(text=f'```submit\n{{"zero_units": [{unit}]}}\n```', usage=usage)

        def reply(self, text: str) -> Turn:
            raise AssertionError("unexpected reply")

    summary = run_plan(
        plan,
        exp=exp,
        concurrency=2,
        runs_dir=runs_dir,
        task_loader=lambda _p: FakeTask(),
        editor_factory=lambda spec, _timeout, turns_dir: ScriptedEditor(spec, turns_dir),
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )

    assert summary.total == 3
    assert summary.skipped == 1
    assert summary.completed == 2
    assert summary.succeeded == 1
    assert summary.failed == 1
    assert summary.stopped_quota is False
    assert sorted(started_sessions) == ["s2", "s3"]
    assert (runs_dir / exp / "s2" / "result.json").is_file()
    assert (runs_dir / exp / "s3" / "result.json").is_file()

    # 检查 runs/usage.csv
    usage_csv = runs_dir / "usage.csv"
    assert usage_csv.is_file()
    with open(usage_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert tuple(rows[0]) == USAGE_CSV_HEADER
    assert len(rows) == 3  # 表头 + s2 + s3
    by_editor = {r[1]: r for r in rows[1:]}
    assert by_editor["codex"][2] == "gpt-6.2-astra"
    assert by_editor["codex"][3] == "200"
    assert by_editor["codex"][4] == "50"
    assert by_editor["codex"][6] == "true"
    assert by_editor["claude"][2] == "claude-opus-5-5"
    assert by_editor["claude"][3] == ""
    assert by_editor["claude"][4] == ""
    assert by_editor["claude"][6] == "false"

    # 再次续跑：全部 3 个均已有 result.json，应当全部跳过
    started_sessions.clear()
    summary2 = run_plan(
        plan,
        exp=exp,
        concurrency=2,
        runs_dir=runs_dir,
        task_loader=lambda _p: FakeTask(),
        editor_factory=lambda spec, _timeout, turns_dir: ScriptedEditor(spec, turns_dir),
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )
    assert summary2.skipped == 3
    assert summary2.completed == 0
    assert started_sessions == []


def test_runner_quota_stops_queue_waits_inflight_and_writes_file(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    exp = "exp_quota"
    plan = _write_plan(
        tmp_path / "plan_quota.jsonl",
        [
            {"session_id": f"s{i}", "task_path": "fake.pkl", "version_idx": 0, "condition": "white", "q": 0, "editor": "codex:gpt-6.2-astra:high"}
            for i in range(1, 5)
        ],
    )

    both_started = threading.Barrier(2, timeout=5)
    s1_triggered = threading.Event()
    started_ids: list[str] = []
    lock = threading.Lock()

    class QuotaEditor:
        def __init__(self, turns_dir: Path) -> None:
            self.sid = turns_dir.parent.name

        def start(self, prompt: str, workdir: str | Path) -> Turn:
            with lock:
                started_ids.append(self.sid)
            if self.sid == "s1":
                both_started.wait()
                s1_triggered.set()
                raise QuotaExceededError(
                    "codex hit rate limit",
                    matched_keyword="429",
                    raw_error_text="HTTP 429: Rate Limit Exceeded on codex",
                )
            if self.sid == "s2":
                both_started.wait()
                # 等待 s1 抛出额度异常后，仍在途的 s2 应被允许正常结束
                s1_triggered.wait(timeout=5)
                time.sleep(0.05)
                return Turn(text='```submit\n{"zero_units": [0]}\n```', usage={"input_tokens": 10, "output_tokens": 5})
            raise AssertionError(f"Queued session {self.sid} should never have been started after quota hit")

        def reply(self, text: str) -> Turn:
            raise AssertionError("unexpected reply")

    summary = run_plan(
        plan,
        exp=exp,
        concurrency=2,
        runs_dir=runs_dir,
        task_loader=lambda _p: FakeTask(),
        editor_factory=lambda _spec, _timeout, turns_dir: QuotaEditor(turns_dir),
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )

    assert summary.stopped_quota is True
    assert summary.completed == 1  # s2 完成
    assert summary.succeeded == 1
    assert summary.not_started_due_to_quota == 2  # s3, s4 从未启动
    assert sorted(started_ids) == ["s1", "s2"]

    # s2 正常落盘 result.json，s1 不写 result.json（便于后续续跑）
    assert (runs_dir / exp / "s2" / "result.json").is_file()
    assert not (runs_dir / exp / "s1" / "result.json").exists()
    assert not (runs_dir / exp / "s3").exists()
    assert not (runs_dir / exp / "s4").exists()

    # STOPPED_QUOTA.txt 必须包含报错原文
    quota_file = runs_dir / exp / "STOPPED_QUOTA.txt"
    assert quota_file.is_file()
    quota_text = quota_file.read_text(encoding="utf-8")
    assert "HTTP 429: Rate Limit Exceeded on codex" in quota_text
    assert "s1" in quota_text


def test_cli_exits_nonzero_on_quota_and_dry_run_spawns_no_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = _load_cli_module("run_sessions")
    runs_dir = tmp_path / "runs"
    exp = "exp_dry"

    # 预先标记 s_done 已完成，验证 dry-run 显示 [SKIP]
    done_dir = runs_dir / exp / "s_done"
    done_dir.mkdir(parents=True)
    (done_dir / "result.json").write_text("{}", encoding="utf-8")

    plan = _write_plan(
        tmp_path / "plan_dry.jsonl",
        [
            {"session_id": "s_done", "task_path": "nonexistent.pkl", "version_idx": 0, "condition": "white", "q": 0, "editor": "agy:gemini-4-neon-xhigh"},
            {"session_id": "s_agy", "task_path": "nonexistent.pkl", "version_idx": 0, "condition": "white", "q": 2, "editor": "agy:gemini-4-neon-xhigh"},
            {"session_id": "s_codex", "task_path": "nonexistent.pkl", "version_idx": 1, "condition": "black", "q": 2, "editor": "codex:gpt-6.2-astra:high", "feedback": "acc"},
            {"session_id": "s_claude", "task_path": "nonexistent.pkl", "version_idx": 2, "condition": "white", "q": 0, "editor": "claude:claude-opus-5-5:high"},
        ],
    )

    def _forbid_subprocess(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("dry-run must not launch any subprocess!")

    monkeypatch.setattr(subprocess, "Popen", _forbid_subprocess)
    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    rc = cli.main(
        [
            "--plan",
            str(plan),
            "--exp",
            exp,
            "--concurrency",
            "2",
            "--runs-dir",
            str(runs_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[SKIP] s_done" in out
    assert "[RUN]  s_agy" in out and "fb=bin" in out and "LOCALTOOL_WORKER=wspb-editor agy " in out
    assert "[RUN]  s_codex" in out and "fb=acc" in out and "LOCALTOOL_WORKER=wspb-editor codex exec " in out
    assert "[RUN]  s_claude" in out and "LOCALTOOL_WORKER=wspb-editor claude -p " in out
    assert not (runs_dir / "usage.csv").exists()
    assert not (runs_dir / exp / "s_agy").exists()

    # 验证 CLI 在 run_plan 报告 stopped_quota=True 时返回非零退出码
    fake_summary = type(
        "S",
        (),
        {
            "total": 1,
            "skipped": 0,
            "completed": 0,
            "succeeded": 0,
            "failed": 0,
            "not_started_due_to_quota": 0,
            "stopped_quota": True,
            "quota_file": runs_dir / exp / "STOPPED_QUOTA.txt",
        },
    )()
    monkeypatch.setattr(cli, "run_plan", lambda *a, **kw: fake_summary)
    rc_quota = cli.main(["--plan", str(plan), "--exp", exp, "--runs-dir", str(runs_dir)])
    assert rc_quota != 0


def test_runner_runs_claude_and_skips_codex_in_white_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    plan = _write_plan(tmp_path / "plan.jsonl", [
        {"session_id": "bad_codex", "task_path": "absent.pkl", "version_idx": 0,
         "condition": "white_tools", "q": 0, "editor": "codex:m:high"},
        {"session_id": "claude_tools", "task_path": "fake.pkl", "version_idx": 0,
         "condition": "white_tools", "q": 0, "editor": "claude:m:high"},
    ])
    runs_dir = tmp_path / "runs"
    bin_dir = tmp_path / "tools bin"
    seen_sessions = []
    monkeypatch.setattr(runner, "check_tools_python", lambda items, bin_dir: None)

    def load_fake_task(path: Path) -> FakeTask:
        assert path.name == "fake.pkl"
        return FakeTask()

    def fake_run_session(**kwargs: Any) -> dict[str, Any]:
        seen_sessions.append(kwargs["session_id"])
        assert kwargs["condition"] == "white_tools"
        editor = kwargs["editor"]
        assert isinstance(editor, ClaudeEditor)
        assert editor.allow_tools is True
        assert editor.model == "m" and editor.effort == "high"
        assert editor.timeout == 45
        assert editor.log_dir == runs_dir / "test" / "claude_tools" / "turns"
        assert editor.path_prepend == str(bin_dir)
        assert editor.extra_env == runner.TOOLS_EXTRA_ENV
        return {"ended": "2026-11-27T00:00:00Z", "editor": "claude", "model": "m", "usage": None, "success": True}

    monkeypatch.setattr(runner, "run_session", fake_run_session)
    summary = run_plan(
        plan, exp="test", runs_dir=runs_dir, task_loader=load_fake_task,
        editor_factory=None, timeout=45, tools_python_bin=bin_dir,
    )
    assert seen_sessions == ["claude_tools"]
    assert summary.total == 2 and summary.skipped == 1
    assert summary.completed == summary.succeeded == 1
    assert summary.failed == summary.not_started_due_to_quota == 0
    assert "bad_codex: white_tools requires an agy or claude editor" in caplog.text
    assert "claude_tools:" not in caplog.text

    codex_line, claude_line = runner.format_dry_run_lines(load_plan(plan), exp="test", tools_python_bin=bin_dir)
    assert codex_line.startswith("[ERROR] bad_codex:")
    assert claude_line.startswith("[RUN]  claude_tools")
    assert f'''PATH='{bin_dir}':"$PATH" PIP_REQUIRE_VIRTUALENV=1''' in claude_line
    assert f"--tools {CLAUDE_TOOLS}" in claude_line
    assert "--permission-mode bypassPermissions" in claude_line


@pytest.mark.parametrize("available", [True, False])
def test_white_tools_dry_run_checks_and_prints_configured_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], available: bool,
) -> None:
    cli = _load_cli_module("run_sessions")
    plan = _write_plan(tmp_path / "plan.jsonl", [
        {"session_id": "tools", "task_path": "absent.pkl", "version_idx": 0,
         "condition": "white_tools", "q": 0, "editor": "agy:m"},
    ])
    bin_dir = tmp_path / "custom bin"
    checks = []

    def check_python(argv, **kwargs):
        checks.append(argv)
        if not available:
            raise subprocess.CalledProcessError(1, argv, stderr="ModuleNotFoundError: scipy")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", check_python)
    code = cli.main(["--plan", str(plan), "--exp", "test", "--runs-dir", str(tmp_path / "runs"),
                     "--dry-run", "--tools-python-bin", str(bin_dir)])
    assert checks == [[str(bin_dir / "python3"), "-c", "import numpy, scipy"]]
    out, err = capsys.readouterr()
    if available:
        assert code == 0
        assert f'''PATH='{bin_dir}':"$PATH" PIP_REQUIRE_VIRTUALENV=1''' in out
    else:
        assert code == 1 and not out
        assert "ModuleNotFoundError: scipy" in err
        assert runner.TOOLS_PYTHON_REBUILD in err


def test_runner_passes_feedback_to_session(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    plan = _write_plan(
        tmp_path / "plan_fb.jsonl",
        [
            {
                "session_id": "s_acc",
                "task_path": "fake.pkl",
                "version_idx": 1,
                "condition": "white",
                "q": 1,
                "feedback": "acc",
                "editor": "agy:m",
            },
        ],
    )
    seen_prompts: list[str] = []

    class TrialThenSubmitEditor:
        def start(self, prompt: str, workdir: str | Path) -> Turn:
            seen_prompts.append(prompt)
            return Turn(text='```trial\n{"zero_units": [0]}\n```')

        def reply(self, text: str) -> Turn:
            seen_prompts.append(text)
            return Turn(text='```submit\n{"zero_units": [1]}\n```')

    summary = run_plan(
        plan,
        exp="exp_fb",
        concurrency=1,
        runs_dir=runs_dir,
        task_loader=lambda _p: FakeTask(),
        editor_factory=lambda _spec, _timeout, _turns_dir: TrialThenSubmitEditor(),
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )
    assert summary.succeeded == 1
    assert seen_prompts[0] == "prompt:white:1:1:acc"
    assert "Target region: 2/4 correct; protected region: 4/4 correct." in seen_prompts[1]
    saved = json.loads((runs_dir / "exp_fb" / "s_acc" / "result.json").read_text(encoding="utf-8"))
    assert saved["feedback"] == "acc"


def test_tools_python_read_paths_opens_only_home_interpreter_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    install = home / ".local" / "uv" / "cpython-3.12.12" / "bin"
    install.mkdir(parents=True)
    (install / "python3.12").write_text("", encoding="utf-8")
    alias = home / ".local" / "uv" / "cpython-3.12"
    alias.symlink_to(install.parent)
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python3").symlink_to(install / "python3.12")
    (venv_bin.parent / "pyvenv.cfg").write_text(f"home = {alias / 'bin'}\nversion_info = 3.12.12\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))

    paths = runner._tools_python_read_paths(venv_bin)
    assert paths == [str(install.parent.resolve()), str(alias)]

    # 解释器不在 home 下时什么都不放开
    monkeypatch.setenv("HOME", str(tmp_path / "elsewhere"))
    assert runner._tools_python_read_paths(venv_bin) == []

    # 守卫（11-27 审查）：解释器在 ~/bin、~/.local/bin 这类浅目录时，放开上一层等于放开 home 或大半个 home，直接报错
    for shallow in (home / "bin", home / ".local" / "bin"):
        shallow.mkdir(parents=True, exist_ok=True)
        (shallow / "python3").write_text("", encoding="utf-8")
        monkeypatch.setenv("HOME", str(home))
        with pytest.raises(ValueError, match="too close to home"):
            runner._tools_python_read_paths(shallow)


def test_runner_records_unexpected_session_crash_and_continues(tmp_path: Path) -> None:
    """一个会话里 harness 抛出意外异常时，记一份报错的 result.json，其余会话照跑（12-05 r=5 正式运行崩过一次）。"""
    runs_dir = tmp_path / "runs"
    plan = _write_plan(
        tmp_path / "plan_crash.jsonl",
        [
            {"session_id": sid, "task_path": "fake.pkl", "version_idx": 0, "condition": "white", "q": 0,
             "editor": "codex:gpt-6.2-astra:high"}
            for sid in ("s1", "s2")
        ],
    )

    class CrashEditor:
        def __init__(self, turns_dir: Path) -> None:
            self.sid = turns_dir.parent.name

        def start(self, prompt: str, workdir: str | Path) -> Turn:
            if self.sid == "s1":
                raise RuntimeError("PC worker connection is closed")
            return Turn(text='```submit\n{"zero_units": [0]}\n```')

        def reply(self, text: str) -> Turn:
            raise AssertionError("unexpected reply")

    summary = run_plan(
        plan, exp="exp_crash", concurrency=1, runs_dir=runs_dir,
        task_loader=lambda _p: FakeTask(),
        editor_factory=lambda _spec, _timeout, turns_dir: CrashEditor(turns_dir),
        patch_from_json=fake_patch_from_json, patch_to_json=fake_patch_to_json,
    )
    assert summary.completed == 2 and summary.succeeded == 1 and summary.failed == 1
    crashed = json.loads((runs_dir / "exp_crash" / "s1" / "result.json").read_text(encoding="utf-8"))
    assert crashed["error"] == "harness_error: RuntimeError: PC worker connection is closed"
    assert crashed["submitted_patch"] is None and crashed["success"] is False
    assert _load_cli_module("analyze_sweep").classify_result(crashed) == "error"
    # 已有 result.json 时不覆盖
    again = runner.write_crash_result(
        runs_dir / "exp_crash" / "s2", load_plan(plan)[1], editor="codex", model="m",
        exc=RuntimeError("late"), duration_s=0.0,
    )
    assert again["success"] is True and again["error"] is None
