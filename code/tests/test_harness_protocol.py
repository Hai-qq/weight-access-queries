"""protocol.py 与额度关键字检测的单元测试（不依赖模块 A）。"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from wspb.harness.editors import detect_quota_error, detect_service_unreachable
from wspb.harness.protocol import (
    CORRECTION_PROMPT,
    TRIAL_BUDGET_EXCEEDED_PROMPT,
    ProtocolParseError,
    format_trial_feedback,
    parse_reply,
)


@dataclass(frozen=True)
class DummyPatch:
    zero_units: tuple[int, ...] = ()
    zero_inputs: tuple[int, ...] = ()


def dummy_patch_from_json(d: dict) -> DummyPatch:
    allowed_keys = {"zero_units", "zero_inputs"}
    unknown = set(d.keys()) - allowed_keys
    if unknown:
        raise ValueError(f"Unknown keys: {sorted(unknown)}")

    def _parse_indices(val: object, name: str) -> tuple[int, ...]:
        if not isinstance(val, list):
            raise ValueError(f"{name} must be a list")
        out: list[int] = []
        for item in val:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError(f"Invalid index in {name}: {item!r}")
            out.append(item)
        return tuple(sorted(set(out)))

    zu = _parse_indices(d.get("zero_units", []), "zero_units")
    zi = _parse_indices(d.get("zero_inputs", []), "zero_inputs")
    return DummyPatch(zero_units=zu, zero_inputs=zi)


def test_parse_trial_and_submit_basic() -> None:
    trial_text = (
        "Let me inspect the weights.\n"
        "```python\n"
        "# unrelated reasoning code block should be ignored\n"
        "x = 1\n"
        "```\n"
        "```trial\n"
        '{"zero_units": [5, 2, 2]}\n'
        "```\n"
    )
    action = parse_reply(trial_text, patch_from_json=dummy_patch_from_json)
    assert action.kind == "trial"
    assert action.patch == DummyPatch(zero_units=(2, 5))
    assert action.raw_json == {"zero_units": [5, 2, 2]}

    submit_text = 'Final answer:\n```SUBMIT json\n{"zero_inputs": [0]}\n```\n'
    action2 = parse_reply(submit_text, patch_from_json=dummy_patch_from_json)
    assert action2.kind == "submit"
    assert action2.patch == DummyPatch(zero_inputs=(0,))


def test_parse_four_backtick_fence() -> None:
    text = '````submit\n{"zero_units": []}\n````\n'
    action = parse_reply(text, patch_from_json=dummy_patch_from_json)
    assert action.kind == "submit"
    assert action.patch == DummyPatch()


@pytest.mark.parametrize(
    ("text", "expected_reason"),
    [
        ("", "empty_reply"),
        ("   \n\t ", "empty_reply"),
        ("I think unit 2 should be zeroed.", "missing_block"),
        ('```json\n{"zero_units": [1]}\n```', "missing_block"),
        ('```trial\n{"zero_units": [1]}\n```\n```submit\n{"zero_units": [2]}\n```', "multiple_blocks"),
        ('```trial\n{"zero_units": [1]}\n```\n```trial\n{"zero_units": [2]}\n```', "multiple_blocks"),
        ("```submit\n{not valid json}\n```", "invalid_json"),
        ("```submit\n[1, 2, 3]\n```", "non_object_json"),
        ('```submit\n{"zero_units": ["h2"]}\n```', "invalid_patch"),
        ('```trial\n{"zero_units": [-1]}\n```', "invalid_patch"),
        ('```submit\n{"unknown": [0]}\n```', "invalid_patch"),
    ],
)
def test_parse_reply_errors(text: str, expected_reason: str) -> None:
    with pytest.raises(ProtocolParseError) as exc_info:
        parse_reply(text, patch_from_json=dummy_patch_from_json)
    assert exc_info.value.reason == expected_reason


def test_trial_feedback_is_binary_and_safe() -> None:
    msg_ok = format_trial_feedback(True, remaining_trials=1)
    assert msg_ok == (
        "Trial result: success. Remaining trials: 1. "
        "Reply with a single `trial` or `submit` fenced code block. Do not call any tools."
    )
    assert "target_acc" not in msg_ok
    assert "protect_acc" not in msg_ok
    assert "Target region:" not in msg_ok

    msg_fail = format_trial_feedback(False, remaining_trials=0)
    assert msg_fail == (
        "Trial result: failure. Remaining trials: 0. "
        "You must now reply with a single `submit` fenced code block containing your final JSON patch. "
        "Do not call any tools."
    )
    assert format_trial_feedback(True, remaining_trials=1, allow_tools=True) == (
        "Trial result: success. Remaining trials: 1. "
        "Reply with a single `trial` or `submit` fenced code block."
    )
    # 确保我们自己发出的提示不会意外包含会触发额度熔断的词
    assert detect_quota_error(msg_ok) is None
    assert detect_quota_error(msg_fail) is None
    assert detect_quota_error(CORRECTION_PROMPT) is None
    assert detect_quota_error(TRIAL_BUDGET_EXCEEDED_PROMPT) is None


def test_trial_feedback_acc_mode() -> None:
    msg_rem = format_trial_feedback(False, remaining_trials=1, accuracy=(5, 8, 7, 8))
    assert msg_rem == (
        "Trial result: failure. Target region: 5/8 correct; protected region: 7/8 correct. "
        "Remaining trials: 1. Reply with a single `trial` or `submit` fenced code block. "
        "Do not call any tools."
    )

    msg_zero_tools = format_trial_feedback(
        True, remaining_trials=0, allow_tools=True, accuracy=(0, 0, 12, 12)
    )
    assert msg_zero_tools == (
        "Trial result: success. Target region: 0/0 correct; protected region: 12/12 correct. "
        "Remaining trials: 0. "
        "You must now reply with a single `submit` fenced code block containing your final JSON patch."
    )

    assert detect_quota_error(msg_rem) is None
    assert detect_quota_error(msg_zero_tools) is None

    with pytest.raises(TypeError):
        format_trial_feedback(False, remaining_trials=1, accuracy=(0.5, 8, 7, 8))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        format_trial_feedback(False, remaining_trials=1, accuracy=(True, 8, 7, 8))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "should_match"),
    [
        ("Error: Usage Limit reached for your plan", True),
        ("HTTP 429 Too Many Requests", True),
        ("status=429", True),
        ("RATE_LIMIT_EXCEEDED", True),
        ("Rate limit exceeded, try again later", True),
        ("Insufficient Quota on account", True),
        ("RESOURCE_EXHAUSTED: retry later", True),
        ("weight h0 = 0.429, bias = -1.429", False),
        ("timestamp=1763784290", False),
        ("normal model reasoning with no errors", False),
    ],
)
def test_detect_quota_error(text: str, should_match: bool) -> None:
    matched = detect_quota_error(text)
    assert (matched is not None) is should_match


def test_codex_error_items_are_warnings_not_tool_calls() -> None:
    """Codex 把配置警告作为 type=error 的 item 发出：不能算工具调用（11-22 真实流）。"""
    import json as _json

    from wspb.harness.editors import CodexEditor

    lines = [
        {"type": "thread.started", "thread_id": "t1"},
        {"type": "item.completed", "item": {"id": "item_0", "type": "error", "message": "Code Mode is unavailable"}},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"id": "item_1", "type": "agent_message", "text": "OK-1"}},
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}},
    ]
    raw = "\n".join(_json.dumps(x) for x in lines)
    text, usage, tool_calls, cid, errors = CodexEditor("m", "low")._parse_stream(raw)
    assert text == "OK-1"
    assert cid == "t1"
    assert tool_calls == []
    assert errors == ["Code Mode is unavailable"]


def test_service_unreachable_errors_from_12_05_outage() -> None:
    """12-05 中断时三种报错原文都要命中；正常提示词和反馈不能命中。"""
    for text in (
        "API Error: Connection dropped (ECONNRESET). Check the proxy set in https_proxy, then try again.",
        'error: Eligibility check failed: Post "https://example.invalid/v1": EOF',
        "Authentication required. Please visit the URL to log in:",
    ):
        assert detect_service_unreachable(text) == "service unreachable"
        assert detect_quota_error(text) is None  # 只在非零退出时另查，不进通用额度关键字
    for text in (CORRECTION_PROMPT, TRIAL_BUDGET_EXCEEDED_PROMPT, "", "Trial result: success."):
        assert detect_service_unreachable(text) is None


@pytest.mark.parametrize("editor_name", ["agy", "claude"])
def test_editor_nonzero_exit_on_unreachable_service_stops_like_quota(tmp_path, editor_name) -> None:
    """编辑者命令连不上服务、非零退出时抛 QuotaExceededError（runner 停止派发、不写 result.json）。"""
    import os

    from wspb.harness.editors import AgyEditor, ClaudeEditor, QuotaExceededError

    message = "API Error: Connection dropped (ECONNRESET). Check the proxy, then try again."
    if os.name == "nt":
        fake = tmp_path / "fake.cmd"
        fake.write_text(f"@echo off\r\necho {message} 1>&2\r\nexit /b 1\r\n", encoding="utf-8")
    else:
        fake = tmp_path / "fake"
        fake.write_text(f"#!/bin/sh\necho '{message}' >&2\nexit 1\n", encoding="utf-8")
        fake.chmod(0o755)
    cls = AgyEditor if editor_name == "agy" else ClaudeEditor
    editor = cls("test-model", binary=str(fake), timeout=60, log_dir=tmp_path / "logs")
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(QuotaExceededError) as caught:
        editor.start("hello", work)
    assert caught.value.matched_keyword == "service unreachable"
