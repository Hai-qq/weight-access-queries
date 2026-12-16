"""验证 agy 单轮用量提取与历史结果补正。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wspb.harness.editors import AgyEditor, agy_turn_usage


def _step_update(step_index: int, **fields: object) -> dict:
    return {"event": "step_update", "step_update": {"step_index": step_index, **fields}}


def _turn_stream(step_index: int, step_usage: dict, cumulative_usage: dict) -> str:
    events = [
        _step_update(step_index, step_type="agent_response", state="DONE", usage=step_usage),
        {"event": "result", "result": {"usage": cumulative_usage}},
    ]
    return "\n".join(json.dumps(event) for event in events) + "\n"


def test_agy_turn_usage_sums_distinct_response_steps() -> None:
    events = [
        _step_update(0, step_type="user_input", usage={"input_tokens": 900}),
        _step_update(1, step_type="agent_response", state="ACTIVE", text_delta="reply"),
        _step_update(1, step_type="agent_response", state="DONE", usage={"input_tokens": 10, "output_tokens": 100}),
        _step_update(2, step_type="system_message", usage={"output_tokens": 900}),
        _step_update(3, step_type="agent_response", state="ACTIVE", usage={"input_tokens": 7, "output_tokens": 1}),
        _step_update(3, step_type="agent_response", state="ERROR", usage={"input_tokens": 50, "output_tokens": 5}),
    ]
    assert agy_turn_usage(events) == {"input_tokens": 60, "output_tokens": 105}


def test_agy_turn_usage_ignores_non_response_usage() -> None:
    events = [
        _step_update(0, step_type="user_input", usage={"input_tokens": 10}),
        _step_update(1, step_type="agent_response", state="ACTIVE", text_delta="reply"),
        {"event": "result", "result": {"usage": {"output_tokens": 100}}},
    ]
    assert agy_turn_usage(events) is None


def test_agy_parse_stream_uses_only_current_turn_usage() -> None:
    first = {"input_tokens": 10, "output_tokens": 100}
    second = {"input_tokens": 50, "output_tokens": 5}
    cumulative = {"input_tokens": 60, "output_tokens": 105}
    editor = AgyEditor("stub")
    _, first_usage, _, _, first_errors = editor._parse_stream(_turn_stream(1, first, first))
    _, second_usage, _, _, second_errors = editor._parse_stream(_turn_stream(4, second, cumulative))
    assert first_usage == first
    assert second_usage == second
    assert first_errors == second_errors == []


def test_agy_parse_stream_reports_result_usage_fallback() -> None:
    expected = {"input_tokens": 60, "output_tokens": 105}
    raw = json.dumps({"event": "result", "result": {"usage": expected}})
    _, usage, _, _, errors = AgyEditor("stub")._parse_stream(raw)
    assert usage == expected
    assert errors == ["agy usage fallback to result event"]


def test_agy_parse_stream_merges_tool_parameters_and_truncates_strings() -> None:
    events = [
        _step_update(3, step_type="tool", state="ACTIVE", tool_info={
            "name": "run_command", "parameters": {"CommandLine": "x" * 501, "Timeout": 60},
        }),
        _step_update(3, step_type="tool", state="DONE", tool_info={
            "parameters": {"Timeout": 30}, "output": "done",
        }),
        _step_update(5, step_type="tool", state="DONE", tool_name="read_file", tool_info={
            "parameters": {"Path": "net.json"},
        }),
    ]
    _, _, calls, _, _ = AgyEditor("stub")._parse_stream("\n".join(map(json.dumps, events)))
    assert calls == [
        {"step_index": 3, "step_type": "tool", "state": "DONE", "tool_name": "run_command",
         "parameters": {"CommandLine": "x" * 500 + "… [truncated]", "Timeout": 30}},
        {"step_index": 5, "step_type": "tool", "state": "DONE", "tool_name": "read_file",
         "parameters": {"Path": "net.json"}},
    ]


def test_agy_build_env_prepends_path_and_merges_extra_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.delenv("PIP_REQUIRE_VIRTUALENV", raising=False)
    configured = AgyEditor("stub", path_prepend="/some/bin", extra_env={"PIP_REQUIRE_VIRTUALENV": "1"})
    env = configured._build_env()
    assert env["PATH"] == "/some/bin:/usr/bin:/bin"
    assert env["PIP_REQUIRE_VIRTUALENV"] == "1"
    assert env["LOCALTOOL_WORKER"] == "wspb-editor"
    assert AgyEditor("stub")._build_env()["PATH"] == "/usr/bin:/bin"
    assert "PIP_REQUIRE_VIRTUALENV" not in AgyEditor("stub")._build_env()


def test_fix_agy_usage_previews_writes_and_skips_on_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from fix_agy_usage import fix_agy_usage

    runs_dir = tmp_path / "runs"
    session_dir = runs_dir / "experiment" / "session"
    turns_dir = session_dir / "turns"
    turns_dir.mkdir(parents=True)
    first = {"input_tokens": 10, "output_tokens": 100}
    second = {"input_tokens": 50, "output_tokens": 5}
    cumulative = {"input_tokens": 60, "output_tokens": 105}
    (turns_dir / "turn_01_raw.jsonl").write_text(_turn_stream(1, first, first), encoding="utf-8")
    (turns_dir / "turn_02_raw.jsonl").write_text(_turn_stream(4, second, cumulative), encoding="utf-8")
    old_usage = {"input_tokens": 70, "output_tokens": 205}
    original = {"editor": "agy", "n_turns": 2, "usage": old_usage, "trials": [{"turn": 1}]}
    result_path = session_dir / "result.json"
    result_path.write_text(json.dumps(original), encoding="utf-8")
    before = result_path.read_bytes()

    fix_agy_usage(runs_dir)
    assert result_path.read_bytes() == before
    assert "处理 1，跳过 0，旧 output 合计 205，新 output 合计 105" in capsys.readouterr().out

    fix_agy_usage(runs_dir, write=True)
    corrected = result_path.read_bytes()
    assert json.loads(corrected) == {**original, "usage": cumulative, "usage_before_1123fix": old_usage}
    capsys.readouterr()

    fix_agy_usage(runs_dir, write=True)
    assert result_path.read_bytes() == corrected
    assert "处理 0，跳过 1" in capsys.readouterr().out


def _claude_thinking(total: int, delta: int) -> dict:
    return {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": total, "estimated_tokens_delta": delta}


def test_fix_claude_timeout_usage_fills_only_missing_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from fix_claude_timeout_usage import fix_claude_timeout_usage

    runs_dir = tmp_path / "runs"
    stream = "\n".join(json.dumps(e) for e in [
        {"type": "assistant", "message": {"content": [], "usage": {"input_tokens": 10, "output_tokens": 8}}},
        _claude_thinking(128000, 128000), _claude_thinking(5000, 5000),
    ])

    def make(name: str, n_turns: int, old_output: int, raws: list[str]) -> Path:
        turns = runs_dir / "exp" / name / "turns"
        turns.mkdir(parents=True)
        for i, raw in enumerate(raws, start=1):
            (turns / f"turn_{i:02d}_raw.jsonl").write_text(raw, encoding="utf-8")
        path = turns.parent / "result.json"
        path.write_text(json.dumps({"editor": "claude", "error": "timeout: x", "n_turns": n_turns,
                                    "usage": {"input_tokens": 10, "output_tokens": old_output}}), encoding="utf-8")
        return path

    good = make("good", 1, 8, [stream])
    # 守卫（11-27 审查）：某轮原始流为空（没有用量证据）、或重算的值更小时都不写
    empty_turn = make("empty_turn", 2, 1900, [stream, ""])
    smaller = make("smaller", 1, 999999, [stream])
    untouched = {p: p.read_bytes() for p in (empty_turn, smaller)}

    fix_claude_timeout_usage(runs_dir, write=True)
    out = capsys.readouterr().out
    assert json.loads(good.read_text())["usage"] == {"input_tokens": 10, "output_tokens": 133000}
    assert json.loads(good.read_text())["usage_before_1127fix"] == {"input_tokens": 10, "output_tokens": 8}
    assert all(p.read_bytes() == before for p, before in untouched.items())
    assert "已写回 1 个会话，跳过 2 个" in out
    fix_claude_timeout_usage(runs_dir, write=True)
    assert "已写回 0 个会话，跳过 3 个" in capsys.readouterr().out
