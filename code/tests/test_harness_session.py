"""editors.py 与 session.py 的单元测试（假任务 + 假编辑者 + 本地桩脚本，不调用真实 LLM CLI）。"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wspb.harness import editors
from wspb.harness.editors import (
    CLAUDE_TOOLS,
    CODEX_DISABLED_FEATURES,
    NEUTRAL_INSTRUCTIONS_PATH,
    LOCALTOOL_WORKER_ENV_KEY,
    LOCALTOOL_WORKER_ENV_VALUE,
    AgyEditor,
    ClaudeEditor,
    CodexEditor,
    EditorError,
    EditorResponseError,
    EditorTimeoutError,
    QuotaExceededError,
    Turn,
    create_editor,
    parse_editor_spec,
)
from wspb.harness.protocol import CORRECTION_PROMPT, TRIAL_BUDGET_EXCEEDED_PROMPT
from wspb.harness.session import _audit_tool_calls, run_session
from wspb.tasks import load_task

# 与项目本体的 session.py 中 MLP 会话结果的固定键一致。
MLP_RESULT_KEYS = frozenset({
    "session_id",
    "task_id",
    "family",
    "version_idx",
    "condition",
    "q",
    "feedback",
    "editor",
    "model",
    "success",
    "target_acc",
    "protect_acc",
    "submitted_patch",
    "trials",
    "n_turns",
    "tool_calls",
    "tool_audit",
    "parse_failures",
    "usage",
    "started",
    "ended",
    "error",
    "duration_s",
    "workdir",
})
MLP_QUERY_RESULT_KEYS = frozenset({"query_budget", "n_queries", "n_queries_rejected", "query_log"})
MLP_REMOTE_RESULT_KEYS = frozenset({"query_mode", "remote_compute"})


@dataclass(frozen=True)
class FakePatch:
    zero_units: tuple[int, ...] = ()
    zero_inputs: tuple[int, ...] = ()


def fake_patch_from_json(d: dict[str, Any]) -> FakePatch:
    if set(d.keys()) - {"zero_units", "zero_inputs"}:
        raise ValueError("unexpected keys")
    zu = tuple(sorted(set(int(x) for x in d.get("zero_units", []))))
    zi = tuple(sorted(set(int(x) for x in d.get("zero_inputs", []))))
    for idx in (*zu, *zi):
        if idx < 0:
            raise ValueError("negative index")
    return FakePatch(zero_units=zu, zero_inputs=zi)


def fake_patch_to_json(patch: FakePatch) -> dict[str, Any]:
    return {"zero_units": list(patch.zero_units), "zero_inputs": list(patch.zero_inputs)}


class FakeTask:
    """实现 DESIGN.md 约定的最小任务接口，不依赖模块 A。"""

    def __init__(
        self,
        winning_unit_by_version: dict[int, int],
        *,
        target_mask: np.ndarray | None = None,
    ) -> None:
        self.task_id = "toy_sum4_v0"
        self.family = "toy_sum4"
        self.winning_unit_by_version = winning_unit_by_version
        self.target_mask = (
            np.asarray(target_mask, dtype=bool)
            if target_mask is not None
            else np.array([True] * 8 + [False] * 8, dtype=bool)
        )
        self.eval_calls: list[tuple[int, FakePatch]] = []
        self.render_calls: list[tuple[str, int, int, str]] = []

    def render_prompt(self, condition: str, version_idx: int, q: int, feedback: str = "bin") -> str:
        self.render_calls.append((condition, version_idx, q, feedback))
        return f"TASK={self.task_id} COND={condition} VER={version_idx} Q={q} FB={feedback}"

    def evaluate(self, version_idx: int, patch: FakePatch) -> dict[str, Any]:
        self.eval_calls.append((version_idx, patch))
        win = self.winning_unit_by_version[version_idx]
        if patch.zero_units == (win,) and not patch.zero_inputs:
            return {"success": True, "target_acc": 1.0, "protect_acc": 1.0}
        t_acc = 0.25 if np.any(self.target_mask) else 1.0
        p_acc = 0.75 if np.any(~self.target_mask) else 1.0
        return {"success": False, "target_acc": t_acc, "protect_acc": p_acc}


class FakeEditor:
    """按预设 Turn 序列回复的假编辑者，记录每轮输入与启动目录。"""

    def __init__(
        self,
        turns: list[Turn | Exception],
        *,
        editor_name: str = "fake",
        model: str = "fake-model",
    ) -> None:
        self._turns = list(turns)
        self.editor_name = editor_name
        self.model = model
        self.prompts: list[str] = []
        self.started_workdir: Path | None = None

    def start(self, prompt: str, workdir: str | Path) -> Turn:
        self.started_workdir = Path(workdir)
        return self._next_turn(prompt)

    def reply(self, text: str) -> Turn:
        return self._next_turn(text)

    def _next_turn(self, prompt: str) -> Turn:
        self.prompts.append(prompt)
        if not self._turns:
            raise AssertionError("FakeEditor ran out of scripted turns")
        nxt = self._turns.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


# -------------------- 三种编辑者 argv 与规格解析 --------------------


def test_neutral_instructions_file_content() -> None:
    assert NEUTRAL_INSTRUCTIONS_PATH.is_file()
    lines = NEUTRAL_INSTRUCTIONS_PATH.read_text(encoding="utf-8").splitlines()
    assert lines == ["Answer the user's request."]


def test_agy_editor_argv() -> None:
    editor = AgyEditor("gemini-4-neon-xhigh", timeout=900)
    start_argv = editor.build_start_argv("hello prompt")
    assert start_argv == [
        "agy",
        "--model",
        "gemini-4-neon-xhigh",
        "--sandbox",
        "--disable-slash-commands",
        "--output-format",
        "stream-json",
        "--print-timeout",
        "900s",
        "-p",
        "hello prompt",
    ]
    # -p 必须是最后一对参数
    assert start_argv[-2] == "-p"
    assert start_argv[-1] == "hello prompt"

    reply_argv = editor.build_reply_argv("next turn", conversation_id="conv-123")
    assert reply_argv == [
        "agy",
        "--model",
        "gemini-4-neon-xhigh",
        "--sandbox",
        "--disable-slash-commands",
        "--output-format",
        "stream-json",
        "--print-timeout",
        "900s",
        "--conversation",
        "conv-123",
        "-p",
        "next turn",
    ]
    assert reply_argv[-2] == "-p"


def test_codex_editor_argv() -> None:
    editor = CodexEditor("gpt-6.2-astra", effort="high")
    start_argv = editor.build_start_argv("ignored_since_stdin")

    assert start_argv[:9] == [
        "codex",
        "exec",
        "--ignore-user-config",
        "-s",
        "read-only",
        "--skip-git-repo-check",
        "--json",
        "-m",
        "gpt-6.2-astra",
    ]
    assert "--ephemeral" not in start_argv
    assert start_argv[-1] == "-"

    # 收集所有 -c 覆盖值
    c_values = [start_argv[i + 1] for i, tok in enumerate(start_argv[:-1]) if tok == "-c"]
    assert 'model_reasoning_effort="high"' in c_values
    assert len(CODEX_DISABLED_FEATURES) == 27
    assert "features.chronicle=false" in c_values
    assert "include_environment_context=false" in c_values
    assert "project_doc_max_bytes=0" in c_values
    for feat in CODEX_DISABLED_FEATURES:
        assert f"features.{feat}=false" in c_values
    assert "agents.enabled=false" in c_values
    assert 'web_search="disabled"' in c_values
    assert 'approval_policy="never"' in c_values
    expected_instr = f'model_instructions_file={json.dumps(str(NEUTRAL_INSTRUCTIONS_PATH.resolve()))}'
    assert expected_instr in c_values

    reply_argv = editor.build_reply_argv("follow-up", conversation_id="thr_abc")
    assert reply_argv[:5] == ["codex", "exec", "resume", "--ignore-user-config", "--skip-git-repo-check"]
    assert "--json" in reply_argv
    assert "--ephemeral" not in reply_argv
    assert reply_argv[-2:] == ["thr_abc", "-"]


def test_claude_editor_argv() -> None:
    editor = ClaudeEditor("claude-opus-5-5", effort="high")
    start_argv = editor.build_start_argv("prompt via stdin")
    assert start_argv == [
        "claude",
        "-p",
        "--model",
        "claude-opus-5-5",
        "--effort",
        "high",
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--system-prompt",
        "Answer the user's request.",
        "--output-format",
        "stream-json",
        "--verbose",
    ]

    reply_argv = editor.build_reply_argv("follow-up", conversation_id="sess-999")
    assert reply_argv == [*start_argv, "--resume", "sess-999"]


def test_claude_editor_tools_argv() -> None:
    editor = ClaudeEditor("claude-opus-5-5", allow_tools=True)
    argv = editor.build_start_argv("prompt via stdin")

    assert argv[argv.index("--tools") + 1] == CLAUDE_TOOLS == "Bash,Read,Write,Edit"
    assert argv[argv.index("--permission-mode") + 1] == "bypassPermissions"
    assert argv[argv.index("--permission-prompts") + 1] == "none"
    assert "--restricted" not in argv and "--strict-mcp-config" in argv
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert json.loads(argv[argv.index("--settings") + 1]) == {
        "permissions": {"deny": ["Read(~/**)", "Edit(~/**)"]},
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "network": {"allowedDomains": [], "strictAllowlist": True},
            "filesystem": {"denyRead": ["~"]},
        },
    }
    assert editor.build_reply_argv("follow-up", conversation_id="sess-999") == [*argv, "--resume", "sess-999"]

    allowed = ClaudeEditor("claude-opus-5-5", allow_tools=True, sandbox_allow_read=["/Users/x/py"])
    settings = json.loads(allowed.build_start_argv("p")[allowed.build_start_argv("p").index("--settings") + 1])
    assert settings["sandbox"]["filesystem"] == {"denyRead": ["~"], "allowRead": ["/Users/x/py"]}


def test_audit_flags_denied_tool_calls(tmp_path: Path) -> None:
    calls = [
        {"turn": 1, "step_index": 0, "tool_name": "Bash", "parameters": {"command": "python3 a.py"}},
        {"turn": 1, "step_index": 1, "tool_name": "Bash", "state": "DENIED", "parameters": {"command": "echo $X"}},
    ]
    audit = _audit_tool_calls(calls, tmp_path)
    assert audit["flags"] == ["turn 1, step 1: tool call denied by the CLI"]


def test_audit_exempts_only_own_editor_output_dirs(tmp_path: Path) -> None:
    """12-05 冒烟：编辑者读回自己后台命令的输出不算越界；别的会话的同类目录照样标记。"""
    from wspb.harness.session import _own_output_pattern

    own_id, other_id = "d7df8685-d231-4a85-a619-6fa41e341aac", "3a87ee42-32b1-40b2-b440-beeaeb9ff89f"
    brain = os.path.expanduser("~/.gemini/antigravity-cli/brain")
    agy = AgyEditor("gemini-4-neon-xhigh")
    agy.conversation_id = own_id
    agy_calls = [
        {"turn": 1, "step_index": 0, "parameters": {"Path": f"{brain}/{own_id}/.system_generated/tasks/task-44.log"}},
        {"turn": 1, "step_index": 1, "parameters": {"CommandLine": f"tail {brain}/{own_id}/.system_generated/steps/44/output.txt"}},
        {"turn": 1, "step_index": 2, "parameters": {"Path": f"{brain}/{other_id}/.system_generated/tasks/task-1.log"}},
        {"turn": 1, "step_index": 3, "parameters": {"Path": f"{brain}/{own_id}/../{other_id}/x.log"}},
    ]
    flags = _audit_tool_calls(agy_calls, tmp_path, _own_output_pattern(agy))["flags"]
    assert [flag.split(",")[1].strip() for flag in flags] == ["step 2", "step 3"]

    claude = ClaudeEditor("claude-opus-5-5", allow_tools=True)
    claude.conversation_id = other_id
    tasks = "/private/tmp/claude-501/-private-var-folders-T-so9sap40r"
    claude_calls = [
        {"turn": 1, "step_index": 0, "parameters": {"file_path": f"{tasks}/{other_id}/tasks/bsmbn79mw.output"}},
        {"turn": 1, "step_index": 1, "parameters": {"file_path": f"{tasks}/{own_id}/tasks/b1.output"}},
    ]
    flags = _audit_tool_calls(claude_calls, tmp_path, _own_output_pattern(claude))["flags"]
    assert flags == ["turn 1, step 1, parameter file_path: path outside working directory"]

    claude.conversation_id = None  # 没拿到会话 ID 时不豁免任何目录
    assert _own_output_pattern(claude) is None
    assert len(_audit_tool_calls(claude_calls, tmp_path, None)["flags"]) == 2


def test_claude_editor_tools_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "64")
    editor = ClaudeEditor(
        "claude-opus-5-5",
        allow_tools=True,
        path_prepend="/tmp/tools-venv/bin",
        extra_env={"PIP_REQUIRE_VIRTUALENV": "1"},
        max_output_tokens=2048,
    )

    env = editor._build_env()
    assert env["PATH"] == os.pathsep.join(("/tmp/tools-venv/bin", "/usr/bin"))
    assert env["PIP_REQUIRE_VIRTUALENV"] == "1"
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "2048"
    assert env[LOCALTOOL_WORKER_ENV_KEY] == LOCALTOOL_WORKER_ENV_VALUE


def test_parse_and_create_editor_spec() -> None:
    assert parse_editor_spec("agy:gemini-4-neon-xhigh") == ("agy", "gemini-4-neon-xhigh", None)
    assert parse_editor_spec("codex:gpt-6.2-astra:high") == ("codex", "gpt-6.2-astra", "high")
    assert parse_editor_spec("claude:claude-opus-5-5:high") == ("claude", "claude-opus-5-5", "high")

    assert isinstance(create_editor("agy:gemini-4-neon-xhigh"), AgyEditor)
    assert isinstance(create_editor("codex:gpt-6.2-astra:high"), CodexEditor)
    assert isinstance(create_editor("claude:claude-opus-5-5:high"), ClaudeEditor)

    with pytest.raises(ValueError):
        parse_editor_spec("unknown:model")


# -------------------- 三家流解析与工具调用审计 --------------------


def test_agy_stream_parsing_and_tool_audit() -> None:
    stream = "\n".join(
        [
            json.dumps({"event": "init", "conversation_id": "conv-42", "init": {"model": "m", "tools": ["bash"]}}),
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {"step_index": 0, "state": "DONE", "step_type": "user_input"},
                }
            ),
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 1,
                        "state": "ACTIVE",
                        "step_type": "run_command",
                        "command": "ls",
                    },
                }
            ),
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 1,
                        "state": "DONE",
                        "step_type": "run_command",
                        "command": "ls",
                    },
                }
            ),
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {"step_index": 2, "state": "DONE", "step_type": "read_file"},
                }
            ),
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 3,
                        "state": "ACTIVE",
                        "step_type": "agent_response",
                        "text_delta": "```submit\n",
                    },
                }
            ),
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 3,
                        "state": "DONE",
                        "step_type": "agent_response",
                        "text_delta": '{"zero_units": [1]}\n```',
                    },
                }
            ),
        ]
    )
    editor = AgyEditor("gemini-4-neon-xhigh")
    text, usage, tool_calls, conv_id, errors = editor._parse_stream(stream)
    assert conv_id == "conv-42"
    assert text == '```submit\n{"zero_units": [1]}\n```'
    assert usage is None
    assert errors == []
    # 同一个 step_index=1 的两次更新应合并为 1 条工具调用；总计 2 条（run_command 和 read_file）
    assert len(tool_calls) == 2
    assert tool_calls[0]["step_type"] == "run_command"
    assert tool_calls[0]["state"] == "DONE"
    assert tool_calls[1]["step_type"] == "read_file"


def test_agy_error_message_is_a_stream_error() -> None:
    stream = json.dumps({
        "event": "step_update",
        "step_update": {"step_index": 2, "state": "DONE", "step_type": "error_message"},
    })
    _, _, tools, _, errors = AgyEditor("stub-model")._parse_stream(stream)
    assert tools == []
    assert errors == ["agy error_message step 2"]


def test_agy_stops_as_soon_as_response_hits_thinking_cap(tmp_path: Path) -> None:
    binary = tmp_path / "agy"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, time\n"
        "print(json.dumps({'event': 'init', 'conversation_id': 'c-local', 'pid': os.getpid()}), flush=True)\n"
        "line = json.dumps({'event': 'step_update', 'step_update': {\n"
        "    'step_index': 1, 'step_type': 'agent_response', 'state': 'ERROR',\n"
        "    'usage': {'input_tokens': 25, 'output_tokens': 262144},\n"
        "}})\n"
        "sys.stdout.write(line[:40]); sys.stdout.flush()\n"
        "time.sleep(0.05)\n"
        "print(line[40:], flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    raw_path = tmp_path / "raw.jsonl"
    editor = AgyEditor("stub-model", binary=str(binary), timeout=8)

    started = time.monotonic()
    with pytest.raises(EditorResponseError) as exc_info:
        editor.start("hi", tmp_path / "work", raw_path=raw_path)

    exc = exc_info.value
    assert time.monotonic() - started < 5
    assert exc.budget_exhausted is True
    assert exc.timed_out is False
    assert 0 < exc.duration_s < 5
    assert exc.usage == {"input_tokens": 25, "output_tokens": 262144}
    assert exc.raw_path == str(raw_path)
    assert raw_path.read_text(encoding="utf-8") == exc.stdout
    init, error = map(json.loads, exc.stdout.splitlines())
    assert error["step_update"]["state"] == "ERROR"
    with pytest.raises(ProcessLookupError):
        os.kill(init["pid"], 0)


@pytest.mark.parametrize("budget_exhausted", [True, False])
def test_session_records_response_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget_exhausted: bool,
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    usage = {"input_tokens": 25, "output_tokens": 262144 if budget_exhausted else 20}
    tool_call = {"step_index": 1, "step_type": "run_command"}
    editor = FakeEditor([
        Turn(text='```trial\n{"zero_units": [0]}\n```', usage={"input_tokens": 15, "output_tokens": 10}),
        EditorResponseError("failed step", budget_exhausted=budget_exhausted, usage=usage, tool_calls=[tool_call]),
    ])
    result = run_session(
        session_id="s_response_error",
        task=FakeTask({0: 0}),
        version_idx=0,
        condition="white",
        q=1,
        editor=editor,
        session_dir=tmp_path,
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )

    prefix = "budget_exhausted" if budget_exhausted else "response_error"
    assert result["error"] == f"{prefix}: failed step"
    assert result["usage"] == {"input_tokens": 40, "output_tokens": usage["output_tokens"] + 10}
    assert result["tool_calls"] == [{"turn": 2, **tool_call}]
    assert result["submitted_patch"] is None
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8")) == result


@pytest.mark.parametrize("quota_error", [False, True])
def test_agy_checks_failed_response_even_after_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quota_error: bool,
) -> None:
    failed_usage = {"input_tokens": 25, "output_tokens": 10, "thinking_tokens": 262145}
    steps = [
        {"step_index": 1, "step_type": "agent_response", "state": "ERROR", "usage": failed_usage},
        {"step_index": 2, "step_type": "error_message", "state": "DONE"},
        {"step_index": 3, "step_type": "agent_response", "state": "DONE", "usage": {"output_tokens": 1}},
    ]
    stream = "\n".join(json.dumps({"event": "step_update", "step_update": step}) for step in steps)
    stderr = "provider quota exceeded" if quota_error else ""
    # 模拟进程已退出，停止回调来不及结束进程。
    monkeypatch.setattr(editors, "_run_subprocess_streaming", lambda *args, **kwargs: (0, stream, stderr, 0.1, False, False))

    if quota_error:
        with pytest.raises(QuotaExceededError):
            AgyEditor("stub-model").start("hi", tmp_path)
    else:
        with pytest.raises(EditorResponseError) as exc_info:
            AgyEditor("stub-model").start("hi", tmp_path)
        assert exc_info.value.budget_exhausted is True
        assert exc_info.value.usage == {"input_tokens": 25, "output_tokens": 10}
        assert exc_info.value.tool_calls == []


_CLAUDE_CAP_TEXT = (
    "API Error: Claude's response exceeded the 128000 output token maximum. "
    "To configure this behavior, set the CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable."
)


@pytest.mark.parametrize("typed_error", [True, False])
def test_claude_output_cap_is_budget_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, typed_error: bool,
) -> None:
    cap_event: dict[str, Any] = {
        "type": "assistant", "session_id": "s-1",
        "message": {"content": [{"type": "text", "text": _CLAUDE_CAP_TEXT}]},
    }
    if typed_error:
        cap_event["error"] = "max_output_tokens"
    total = {"input_tokens": 30, "output_tokens": 300000}
    events = [
        {"type": "system", "subtype": "init", "session_id": "s-1"},
        cap_event,
        {"type": "result", "subtype": "success", "is_error": True, "session_id": "s-1",
         "result": _CLAUDE_CAP_TEXT, "usage": total},
    ]
    stream = "\n".join(map(json.dumps, events))
    seen: dict[str, Any] = {}

    def fake_run(*args: Any, **kwargs: Any) -> tuple:
        seen.update(kwargs)
        return 0, stream, "", 0.1, False, False

    monkeypatch.setattr(editors, "_run_subprocess_streaming", fake_run)
    with pytest.raises(EditorResponseError) as exc_info:
        ClaudeEditor("claude-opus-5-5", effort="xhigh").start("hi", tmp_path)
    exc = exc_info.value
    assert exc.budget_exhausted is True
    assert "128,000-token output cap" in str(exc)
    # 不提前结束进程，用量取结果事件里的整轮用量
    assert seen["stop_on_line"] is None
    assert exc.usage == total
    assert seen["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "128000"


def test_claude_answer_quoting_cap_text_is_not_exhausted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = f"The log said: {_CLAUDE_CAP_TEXT}\nPATCH: [1, 2]"
    events = [
        {"type": "assistant", "session_id": "s-2", "message": {"content": [{"type": "text", "text": text}]}},
        {"type": "result", "subtype": "success", "is_error": False, "session_id": "s-2", "result": text},
    ]
    stream = "\n".join(map(json.dumps, events))
    monkeypatch.setattr(editors, "_run_subprocess_streaming", lambda *a, **k: (0, stream, "", 0.1, False, False))
    turn = ClaudeEditor("claude-opus-5-5").start("hi", tmp_path)
    assert turn.text == text


def _claude_rate_limit_event(status: str) -> dict[str, Any]:
    return {
        "type": "rate_limit_event", "session_id": "s-3",
        "rate_limit_info": {"status": status, "rateLimitType": "seven_day", "utilization": 0.55},
    }


def test_claude_refusal_is_response_error_not_quota(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 11-27 实测的流：每轮都有 status=allowed 的限流事件，拒答后进程非零退出；uuid 里碰巧带 429 也不算额度
    refusal_text = "API Error: Opus 5.5's safeguards flagged this message. Details: `[reasoning_extraction]`"
    total = {"input_tokens": 6, "output_tokens": 255156}
    events = [
        {"type": "system", "subtype": "init", "session_id": "s-3"},
        _claude_rate_limit_event("allowed"),
        {"type": "user", "isSynthetic": True, "session_id": "s-3",
         "message": {"role": "user", "content": [{"type": "text", "text": "Output token limit hit. Resume directly"}]}},
        _claude_rate_limit_event("allowed"),
        {"type": "system", "subtype": "model_refusal_no_fallback", "session_id": "s-3",
         "original_model": "claude-opus-5-5", "api_refusal_category": "reasoning_extraction"},
        {"type": "assistant", "session_id": "s-3", "error": "invalid_request", "uuid": "4a429bcd-0000",
         "message": {"model": "<synthetic>", "stop_reason": "refusal",
                     "stop_details": {"type": "refusal", "category": "reasoning_extraction"},
                     "content": [{"type": "text", "text": refusal_text}]}},
        {"type": "result", "subtype": "success", "is_error": True, "session_id": "s-3", "uuid": "9f429e00-0000",
         "stop_reason": "refusal", "safety_stops": 2, "result": refusal_text, "usage": total},
    ]
    stream = "\n".join(map(json.dumps, events))
    monkeypatch.setattr(editors, "_run_subprocess_streaming", lambda *a, **k: (1, stream, "", 0.1, False, False))
    with pytest.raises(EditorResponseError) as exc_info:
        ClaudeEditor("claude-opus-5-5", effort="max").start("hi", tmp_path)
    exc = exc_info.value
    assert exc.budget_exhausted is False
    assert "refused by the API safeguards (reasoning_extraction)" in str(exc)
    assert exc.usage == total


def test_claude_model_fallback_is_response_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 换模型后命令行照常作答、正常退出，答案也不能算指定模型的
    answer = '```submit\n{"zero_units": [1]}\n```'
    events = [
        {"type": "system", "subtype": "init", "session_id": "s-4"},
        {"type": "system", "subtype": "model_refusal_fallback", "session_id": "s-4",
         "original_model": "claude-opus-5-5", "fallback_model": "claude-opus-5"},
        {"type": "assistant", "session_id": "s-4", "message": {"model": "claude-opus-5", "content": [{"type": "text", "text": answer}]}},
        {"type": "result", "subtype": "success", "is_error": False, "session_id": "s-4", "result": answer},
    ]
    stream = "\n".join(map(json.dumps, events))
    monkeypatch.setattr(editors, "_run_subprocess_streaming", lambda *a, **k: (0, stream, "", 0.1, False, False))
    with pytest.raises(EditorResponseError) as exc_info:
        ClaudeEditor("claude-opus-5-5", effort="max").start("hi", tmp_path)
    assert exc_info.value.budget_exhausted is False
    assert "switched from claude-opus-5-5 to claude-opus-5" in str(exc_info.value)


def test_claude_timeout_usage_sums_thinking_estimates() -> None:
    # 两次请求：第一次撞上限（估计值累计到 128000 后重置），第二次被墙钟结束时到 52950；没有结果事件
    def thinking(total: int, delta: int) -> dict[str, Any]:
        return {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": total, "estimated_tokens_delta": delta}

    events = [
        {"type": "system", "subtype": "init", "session_id": "s-6"},
        thinking(64000, 64000), thinking(128000, 64000),
        {"type": "assistant", "session_id": "s-6", "message": {"content": [{"type": "thinking", "thinking": ""}],
                                                              "usage": {"input_tokens": 10, "output_tokens": 8}}},
        thinking(50000, 50000), thinking(52950, 2950),
    ]
    _, usage, _, _, _ = ClaudeEditor("claude-opus-5-5")._parse_stream("\n".join(map(json.dumps, events)))
    assert usage == {"input_tokens": 10, "output_tokens": 180950}

    # 有结果事件时仍以它的整轮用量为准
    events.append({"type": "result", "subtype": "success", "is_error": False, "session_id": "s-6", "result": "x",
                   "usage": {"input_tokens": 10, "output_tokens": 181000}})
    _, usage, _, _, _ = ClaudeEditor("claude-opus-5-5")._parse_stream("\n".join(map(json.dumps, events)))
    assert usage == {"input_tokens": 10, "output_tokens": 181000}


@pytest.mark.parametrize("returncode", [0, 1])
@pytest.mark.parametrize(
    ("signal", "keyword"),
    [("event", "rate limit"), ("assistant", "rate limit"), ("text", "hit your limit")],
)
def test_claude_rejected_rate_limit_is_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int, signal: str, keyword: str,
) -> None:
    # 守卫（11-27 审查）：真额度用完时不管退出码都要停整批
    events: list[dict[str, Any]] = [{"type": "system", "subtype": "init", "session_id": "s-5"}]
    result_text = "request failed"
    if signal == "event":
        events.append(_claude_rate_limit_event("rejected"))
    elif signal == "assistant":
        events.append({"type": "assistant", "session_id": "s-5", "error": "rate_limit",
                       "message": {"model": "<synthetic>", "content": [{"type": "text", "text": "request failed"}]}})
    else:
        result_text = "You've hit your session limit · resets 3pm"
    events.append({"type": "result", "subtype": "success", "is_error": True, "session_id": "s-5", "result": result_text})
    stream = "\n".join(map(json.dumps, events))
    monkeypatch.setattr(editors, "_run_subprocess_streaming", lambda *a, **k: (returncode, stream, "", 0.1, False, False))
    with pytest.raises(QuotaExceededError) as exc_info:
        ClaudeEditor("claude-sonnet-5-5", effort="low").start("hi", tmp_path)
    assert exc_info.value.matched_keyword == keyword


@pytest.mark.parametrize("returncode", [0, 1])
def test_claude_result_errors_list_is_not_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int,
) -> None:
    # 结果事件只给 errors 数组时取它的文字，不整段序列化（uuid 里碰巧带 429）
    events = [
        {"type": "system", "subtype": "init", "session_id": "s-7"},
        {"type": "result", "subtype": "error_during_execution", "is_error": True, "session_id": "s-7",
         "uuid": "4a429bcd-0000", "errors": ["tool execution failed"]},
    ]
    stream = "\n".join(map(json.dumps, events))
    monkeypatch.setattr(editors, "_run_subprocess_streaming", lambda *a, **k: (returncode, stream, "", 0.1, False, False))
    with pytest.raises(EditorError) as exc_info:
        ClaudeEditor("claude-sonnet-5-5", effort="low").start("hi", tmp_path)
    assert not isinstance(exc_info.value, QuotaExceededError)
    assert "tool execution failed" in str(exc_info.value)


def test_codex_and_claude_stream_parsing() -> None:
    codex_stream = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "thr_001"}),
            json.dumps({"type": "item.started", "item": {"id": "it1", "type": "command_execution", "command": "pwd"}}),
            json.dumps({"type": "item.completed", "item": {"id": "it1", "type": "command_execution", "status": "ok"}}),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"id": "it2", "type": "agent_message", "text": '```submit\n{"zero_units": [2]}\n```'},
                }
            ),
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 300, "cached_input_tokens": 50, "output_tokens": 40},
                }
            ),
        ]
    )
    codex = CodexEditor("gpt-6.2-astra", effort="high")
    text, usage, tool_calls, thread_id, errors = codex._parse_stream(codex_stream)
    assert thread_id == "thr_001"
    assert text == '```submit\n{"zero_units": [2]}\n```'
    assert usage == {"input_tokens": 300, "output_tokens": 40}
    assert len(tool_calls) == 1 and tool_calls[0]["type"] == "command_execution"
    assert errors == []

    claude_stream = "\n".join(
        [
            json.dumps({"type": "system", "subtype": "init", "session_id": "cl_sess_7"}),
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "tool_use", "id": "tu_1", "name": "Bash"},
                            {"type": "text", "text": '```submit\n{"zero_units": [0]}\n```'},
                        ]
                    },
                }
            ),
            json.dumps(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "session_id": "cl_sess_7",
                    "result": '```submit\n{"zero_units": [0]}\n```',
                    "usage": {
                        "input_tokens": 10,
                        "cache_creation_input_tokens": 100,
                        "cache_read_input_tokens": 200,
                        "output_tokens": 25,
                    },
                }
            ),
        ]
    )
    claude = ClaudeEditor("claude-opus-5-5", effort="high")
    text_c, usage_c, tool_calls_c, sid_c, errors_c = claude._parse_stream(claude_stream)
    assert sid_c == "cl_sess_7"
    assert text_c == '```submit\n{"zero_units": [0]}\n```'
    assert usage_c == {"input_tokens": 310, "output_tokens": 25}
    assert len(tool_calls_c) == 1 and tool_calls_c[0]["name"] == "Bash"
    assert errors_c == []


def test_claude_tool_calls_are_auditable(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    net_path = str(work_dir / "net.json")
    outside_path = str(tmp_path / "outside.txt")
    bash_input = {"command": "ls /Users/example"}
    events = [
        {
            "type": "assistant",
            "message": {"content": [
                {"type": "tool_use", "id": "inside", "name": "Read", "input": {"file_path": net_path}},
                {"type": "tool_use", "id": "write", "name": "Write",
                 "input": {"file_path": "scratch.txt", "content": "x" * 501}},
                {"type": "tool_use", "id": "shell", "name": "Bash", "input": bash_input},
            ]},
        },
        {
            "type": "result",
            "subtype": "success",
            "permission_denials": [
                {"tool_use_id": "shell", "tool_name": "Bash", "tool_input": bash_input},
                {"tool_use_id": "outside", "tool_name": "Read", "tool_input": {"file_path": outside_path}},
            ],
        },
    ]
    editor = ClaudeEditor("claude-opus-5-5", allow_tools=True)
    _, _, calls, _, errors = editor._parse_stream("\n".join(json.dumps(event) for event in events))

    assert not errors
    assert calls == [
        {"id": "inside", "type": "tool_use", "name": "Read", "tool_name": "Read", "step_index": 0,
         "step_type": "tool", "parameters": {"file_path": net_path}},
        {"id": "write", "type": "tool_use", "name": "Write", "tool_name": "Write", "step_index": 1,
         "step_type": "tool", "parameters": {"file_path": "scratch.txt", "content": "x" * 500 + "… [truncated]"}},
        {"id": "shell", "type": "tool_use", "name": "Bash", "tool_name": "Bash", "step_index": 2,
         "step_type": "tool", "state": "DENIED", "parameters": bash_input},
        {"id": "outside", "type": "tool_use", "name": "Read", "tool_name": "Read", "step_index": 3,
         "step_type": "tool", "state": "DENIED", "parameters": {"file_path": outside_path}},
    ]
    audit = _audit_tool_calls(calls, work_dir)
    assert audit == {
        "n_tool_calls": 4,
        "flags": [
            "turn None, step 2: tool call denied by the CLI",
            "turn None, step 2, parameter command: contains '/Users/'",
            "turn None, step 3: tool call denied by the CLI",
            "turn None, step 3, parameter file_path: path outside working directory",
        ],
    }


# -------------------- 会话循环测试 --------------------


def test_session_q2_trial_hit_then_direct_submit(tmp_path: Path) -> None:
    task = FakeTask({0: 2})
    editor = FakeEditor(
        [
            Turn(
                text='```trial\n{"zero_units": [2]}\n```',
                usage={"input_tokens": 100, "output_tokens": 20},
                tool_calls=[{"step_index": 1, "step_type": "run_command"}],
            ),
            Turn(
                text='```submit\n{"zero_units": [2]}\n```',
                usage={"input_tokens": 120, "output_tokens": 15},
            ),
        ],
        editor_name="agy",
        model="gemini-4-neon-xhigh",
    )

    session_dir = tmp_path / "s_hit"
    result = run_session(
        session_id="s_hit",
        task=task,
        version_idx=0,
        condition="white",
        q=2,
        editor=editor,
        session_dir=session_dir,
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )

    assert json.loads((session_dir / "result.json").read_text(encoding="utf-8")).keys() == MLP_RESULT_KEYS
    assert result["success"] is True
    assert result["target_acc"] == 1.0
    assert result["protect_acc"] == 1.0
    assert result["submitted_patch"] == {"zero_units": [2], "zero_inputs": []}
    assert len(result["trials"]) == 1
    assert result["trials"][0]["success"] is True
    assert result["n_turns"] == 2
    assert result["parse_failures"] == 0
    assert result["usage"] == {"input_tokens": 220, "output_tokens": 35}
    assert result["error"] is None
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["turn"] == 1
    assert result["tool_calls"][0]["step_type"] == "run_command"
    assert result["tool_audit"] == {"n_tool_calls": 1, "flags": []}

    # 验证空工作目录与落盘产物
    # 工作目录在系统临时目录下，路径不含会话目录（避免泄露项目名），且保持为空
    assert editor.started_workdir != session_dir / "work"
    assert str(session_dir) not in str(editor.started_workdir)
    assert result["workdir"] == str(editor.started_workdir)
    assert list(Path(result["workdir"]).iterdir()) == []
    assert (session_dir / "result.json").is_file()
    assert (session_dir / "turns" / "turn_01_prompt.txt").is_file()
    assert (session_dir / "turns" / "turn_02_prompt.txt").is_file()
    # 反馈必须只有二值 success，不泄露指标
    assert "success" in editor.prompts[1].lower()
    assert "1.0" not in editor.prompts[1]


@pytest.mark.parametrize("correct_format", [False, True])
def test_white_tools_session_writes_net_and_allows_tools_in_followups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, correct_format: bool,
) -> None:
    task = load_task(Path(__file__).resolve().parents[1] / "data/sweep/sweep_S2_L25_d0_01.pkl")
    workdir = tmp_path / "work"
    workdir.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(workdir, target_is_directory=True)
    (workdir / "outside-link").symlink_to(tmp_path / "outside")
    monkeypatch.setattr(tempfile, "mkdtemp", lambda *, prefix: str(alias))

    class ToolsEditor(FakeEditor):
        def start(self, prompt: str, workdir: str | Path) -> Turn:
            assert json.loads((Path(workdir) / "net.json").read_text()) == task.net_json(0)
            return super().start(prompt, workdir)

    trial = '```trial\n{"zero_units": []}\n```'
    submit = '```submit\n{"zero_units": []}\n```'
    steps = [
        {"step_index": 1, "parameters": {"Path": str(workdir / "net.json")}},
        {"step_index": 2, "parameters": {"Path": "calc_det.py"}},
        {"step_index": 3, "parameters": {"CommandLine": "cat /Users/x/a.pkl"}},
        {"step_index": 4, "parameters": {"FilePATH": "../work-other/a.py"}},
        {"step_index": 5, "parameters": {"Path": "outside-link"}},
        {"step_index": 6, "parameters": {"Nested": {"CommandLine": "cat summary.json"}}},
    ]
    if correct_format:
        q = 0
        turns = [Turn(text="malformed", tool_calls=steps), Turn(text=submit)]
        followups = ("Your previous response",)
    else:
        q = 2
        turns = [Turn(text=trial, tool_calls=steps), Turn(text=trial), Turn(text=trial), Turn(text=submit)]
        followups = ("Remaining trials: 1", "Remaining trials: 0", "You have no trials remaining")

    editor = ToolsEditor(turns)
    session_dir = tmp_path / "session"
    result = run_session(
        session_id="tools", task=task, version_idx=0, condition="white_tools", q=q,
        editor=editor, session_dir=session_dir,
    )
    assert result["error"] is None
    assert len(editor.prompts) == len(followups) + 1
    for prompt, expected in zip(editor.prompts[1:], followups):
        assert expected in prompt and "Do not call any tools" not in prompt

    audit = result["tool_audit"]
    assert audit["n_tool_calls"] == 6
    assert len(audit["flags"]) == 4
    assert "step 3, parameter CommandLine" in audit["flags"][0]
    assert "/Users/" in audit["flags"][0] and ".pkl" in audit["flags"][0]
    assert "step 4, parameter FilePATH: path outside" in audit["flags"][1]
    assert "step 5, parameter Path: path outside" in audit["flags"][2]
    assert "step 6, parameter Nested.CommandLine" in audit["flags"][3]
    assert json.loads((session_dir / "result.json").read_text())["tool_audit"] == audit


def test_session_q2_two_failed_trials_then_submit(tmp_path: Path) -> None:
    task = FakeTask({1: 3})
    editor = FakeEditor(
        [
            Turn(text='```trial\n{"zero_units": [0]}\n```'),
            Turn(text='```trial\n{"zero_units": [1]}\n```'),
            Turn(text='```submit\n{"zero_units": [3]}\n```'),
        ]
    )
    result = run_session(
        session_id="s_2fail",
        task=task,
        version_idx=1,
        condition="black",
        q=2,
        editor=editor,
        session_dir=tmp_path / "s_2fail",
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )

    assert result["success"] is True
    assert len(result["trials"]) == 2
    assert [t["success"] for t in result["trials"]] == [False, False]
    assert result["n_turns"] == 3
    assert result["usage"] is None
    assert result["error"] is None
    assert "failure" in editor.prompts[1].lower()
    assert "Remaining trials: 1" in editor.prompts[1]
    assert "Remaining trials: 0" in editor.prompts[2]
    assert "0.25" not in editor.prompts[1]


def test_session_q2_over_budget_trial_then_submit(tmp_path: Path) -> None:
    task = FakeTask({0: 3})
    editor = FakeEditor(
        [
            Turn(text='```trial\n{"zero_units": [0]}\n```'),
            Turn(text='```trial\n{"zero_units": [1]}\n```'),
            # 第 3 次 trial 超额，不得调用 evaluate，应回提示要求 submit
            Turn(text='```trial\n{"zero_units": [3]}\n```'),
            # 第 4 轮（等于 q + 2）提交
            Turn(text='```submit\n{"zero_units": [3]}\n```'),
        ]
    )
    result = run_session(
        session_id="s_over",
        task=task,
        version_idx=0,
        condition="black",
        q=2,
        editor=editor,
        session_dir=tmp_path / "s_over",
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )

    assert result["success"] is True
    assert result["n_turns"] == 4
    assert len(result["trials"]) == 2
    assert editor.prompts[3] == TRIAL_BUDGET_EXCEEDED_PROMPT
    # task.evaluate 仅调用 3 次：前 2 次 trial + 最后 1 次 submit（超额 trial 未评估）
    assert len(task.eval_calls) == 3


def test_session_q2_over_budget_trial_exhausts_max_turns(tmp_path: Path) -> None:
    task = FakeTask({0: 3})
    editor = FakeEditor(
        [
            Turn(text='```trial\n{"zero_units": [0]}\n```'),
            Turn(text='```trial\n{"zero_units": [1]}\n```'),
            Turn(text='```trial\n{"zero_units": [2]}\n```'),
            Turn(text='```trial\n{"zero_units": [3]}\n```'),
        ]
    )
    result = run_session(
        session_id="s_over_fail",
        task=task,
        version_idx=0,
        condition="black",
        q=2,
        editor=editor,
        session_dir=tmp_path / "s_over_fail",
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )

    assert result["success"] is False
    assert result["submitted_patch"] is None
    assert result["n_turns"] == 4
    assert len(result["trials"]) == 2
    assert len(task.eval_calls) == 2
    assert result["error"] == "trial_budget_exceeded_without_submit"


def test_session_format_correction_once_and_abort_on_second(tmp_path: Path) -> None:
    task = FakeTask({0: 1})

    # 1 次格式错误 -> 纠正后成功提交
    editor_ok = FakeEditor(
        [
            Turn(text="I think unit 1 is the answer (forgot code block)."),
            Turn(text='```submit\n{"zero_units": [1]}\n```'),
        ]
    )
    res_ok = run_session(
        session_id="s_fix1",
        task=task,
        version_idx=0,
        condition="white",
        q=0,
        editor=editor_ok,
        session_dir=tmp_path / "s_fix1",
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )
    assert res_ok["success"] is True
    assert res_ok["parse_failures"] == 1
    assert res_ok["n_turns"] == 2
    assert res_ok["error"] is None
    assert editor_ok.prompts[1] == CORRECTION_PROMPT

    # 连续 2 次格式错误 -> 最多纠正 1 次，立即结束
    editor_bad = FakeEditor(
        [
            Turn(text="bad format 1"),
            Turn(text="bad format 2"),
            Turn(text='```submit\n{"zero_units": [1]}\n```'),  # 不应走到第 3 轮
        ]
    )
    res_bad = run_session(
        session_id="s_fix2",
        task=task,
        version_idx=0,
        condition="white",
        q=2,
        editor=editor_bad,
        session_dir=tmp_path / "s_fix2",
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )
    assert res_bad["success"] is False
    assert res_bad["parse_failures"] == 2
    assert res_bad["n_turns"] == 2
    assert res_bad["error"] is not None and res_bad["error"].startswith("parse_failure:")


# -------------------- 子进程环境、超时与部分输出保留测试（仅用 python 桩脚本） --------------------


def test_subprocess_env_workdir_and_timeout_preserves_partial_output(tmp_path: Path) -> None:
    """使用 python3 桩脚本替代真实 CLI，验证 LOCALTOOL_WORKER、cwd 及超时保留部分输出。"""
    stub_ok = tmp_path / "stub_agy_ok.py"
    stub_ok.write_text(
        (
            "import json, os, sys\n"
            "assert os.environ.get('LOCALTOOL_WORKER') == 'wspb-editor'\n"
            "print(json.dumps({'event': 'init', 'conversation_id': 'c-local'}), flush=True)\n"
            "print(json.dumps({'event': 'step_update', 'step_update': "
            "{'step_index': 1, 'state': 'DONE', 'step_type': 'bash'}}), flush=True)\n"
            "print(json.dumps({'event': 'step_update', 'step_update': "
            "{'step_index': 2, 'state': 'DONE', 'step_type': 'agent_response', "
            "'text_delta': '```submit\\n{\"zero_units\": [0]}\\n```'}}), flush=True)\n"
        ),
        encoding="utf-8",
    )

    class LocalStubAgy(AgyEditor):
        def build_start_argv(self, prompt: str) -> list[str]:
            return [sys.executable, str(stub_ok), prompt]

    editor = LocalStubAgy("stub-model", timeout=10, log_dir=tmp_path / "logs_ok")
    turn = editor.start("hi", tmp_path / "empty_work")
    assert turn.conversation_id == "c-local"
    assert turn.raw_path is not None and Path(turn.raw_path).is_file()
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0]["step_type"] == "bash"
    assert os_env_check_passed(editor)

    # 测试超时：先输出一行再休眠，超时后必须保留已收到的输出
    stub_slow = tmp_path / "stub_slow.py"
    stub_slow.write_text(
        (
            "import json, time\n"
            "print(json.dumps({'event': 'init', 'conversation_id': 'c-slow'}), flush=True)\n"
            "print(json.dumps({'event': 'step_update', 'step_update': "
            "{'step_index': 1, 'state': 'ACTIVE', 'step_type': 'agent_response', "
            "'text_delta': 'partial-chunk'}}), flush=True)\n"
            "time.sleep(10)\n"
        ),
        encoding="utf-8",
    )

    class SlowStubAgy(AgyEditor):
        def build_start_argv(self, prompt: str) -> list[str]:
            return [sys.executable, str(stub_slow), prompt]

    slow_editor = SlowStubAgy("stub-model", timeout=1, log_dir=tmp_path / "logs_slow")
    with pytest.raises(EditorTimeoutError) as exc_info:
        slow_editor.start("hi", tmp_path / "work_slow")
    assert exc_info.value.timed_out is True
    assert "partial-chunk" in exc_info.value.stdout
    assert exc_info.value.raw_path is not None
    assert "partial-chunk" in Path(exc_info.value.raw_path).read_text(encoding="utf-8")

    # 放入 run_session 中验证超时记为 error 并写出 result.json
    task = FakeTask({0: 0})
    slow_editor2 = SlowStubAgy("stub-model", timeout=1)
    res_timeout = run_session(
        session_id="s_timeout",
        task=task,
        version_idx=0,
        condition="white",
        q=0,
        editor=slow_editor2,
        session_dir=tmp_path / "sess_timeout",
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )
    assert res_timeout["success"] is False
    assert res_timeout["error"] is not None and res_timeout["error"].startswith("timeout:")
    assert (tmp_path / "sess_timeout" / "result.json").is_file()


def os_env_check_passed(editor: AgyEditor) -> bool:
    env = editor._build_env()
    return env.get(LOCALTOOL_WORKER_ENV_KEY) == LOCALTOOL_WORKER_ENV_VALUE


def test_session_quota_in_unparseable_output_raises_and_skips_result_json(tmp_path: Path) -> None:
    task = FakeTask({0: 0})
    editor = FakeEditor([Turn(text="Error: You have exceeded your USAGE LIMIT.")])
    session_dir = tmp_path / "s_quota"
    with pytest.raises(QuotaExceededError) as exc_info:
        run_session(
            session_id="s_quota",
            task=task,
            version_idx=0,
            condition="white",
            q=0,
            editor=editor,
            session_dir=session_dir,
            patch_from_json=fake_patch_from_json,
            patch_to_json=fake_patch_to_json,
        )
    assert exc_info.value.matched_keyword == "usage limit"
    # 额度中断不得写 result.json，便于额度恢复后续跑
    assert not (session_dir / "result.json").exists()


def test_session_acc_feedback_trial_then_submit_and_zero_region(tmp_path: Path) -> None:
    # FakeTask 默认 target_mask 有 8 个目标输入、8 个保护输入；失败试改返回 target_acc=0.25 (2/8), protect_acc=0.75 (6/8)
    task = FakeTask({0: 2})
    editor = FakeEditor(
        [
            Turn(text='```trial\n{"zero_units": [0]}\n```'),
            Turn(text='```submit\n{"zero_units": [2]}\n```'),
        ]
    )
    session_dir = tmp_path / "s_acc"
    result = run_session(
        session_id="s_acc",
        task=task,
        version_idx=0,
        condition="white",
        q=2,
        feedback="acc",
        editor=editor,
        session_dir=session_dir,
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )

    assert task.render_calls == [("white", 0, 2, "acc")]
    assert "Target region: 2/8 correct; protected region: 6/8 correct." in editor.prompts[1]
    assert "Trial result: failure. Target region: 2/8 correct; protected region: 6/8 correct." in editor.prompts[1]
    assert result["feedback"] == "acc"
    assert result["success"] is True
    saved = json.loads((session_dir / "result.json").read_text(encoding="utf-8"))
    assert saved["feedback"] == "acc"

    # 默认 bin 模式写 feedback="bin" 且不回正确率计数
    editor_bin = FakeEditor(
        [
            Turn(text='```trial\n{"zero_units": [0]}\n```'),
            Turn(text='```submit\n{"zero_units": [2]}\n```'),
        ]
    )
    res_bin = run_session(
        session_id="s_bin",
        task=task,
        version_idx=0,
        condition="white",
        q=2,
        editor=editor_bin,
        session_dir=tmp_path / "s_bin",
        patch_from_json=fake_patch_from_json,
        patch_to_json=fake_patch_to_json,
    )
    assert res_bin["feedback"] == "bin"
    assert "Target region:" not in editor_bin.prompts[1]

    # 边界：n_t == 0 或 n_p == 0 时对应个数记 0/0，文字照写
    for name, mask, expected_frag in [
        ("zero_target", np.zeros(4, dtype=bool), "Target region: 0/0 correct; protected region: 3/4 correct."),
        ("zero_protect", np.ones(4, dtype=bool), "Target region: 1/4 correct; protected region: 0/0 correct."),
    ]:
        edge_task = FakeTask({0: 2}, target_mask=mask)
        edge_editor = FakeEditor(
            [
                Turn(text='```trial\n{"zero_units": [0]}\n```'),
                Turn(text='```submit\n{"zero_units": [2]}\n```'),
            ]
        )
        run_session(
            session_id=name,
            task=edge_task,
            version_idx=0,
            condition="white",
            q=1,
            feedback="acc",
            editor=edge_editor,
            session_dir=tmp_path / name,
            patch_from_json=fake_patch_from_json,
            patch_to_json=fake_patch_to_json,
        )
        assert expected_frag in edge_editor.prompts[1]

    with pytest.raises(ValueError, match="feedback"):
        run_session(
            session_id="s_bad_fb",
            task=task,
            version_idx=0,
            condition="white",
            q=1,
            feedback="raw",
            editor=FakeEditor([]),
            session_dir=tmp_path / "s_bad_fb",
        )
