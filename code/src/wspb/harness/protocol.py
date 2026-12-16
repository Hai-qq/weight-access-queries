"""编辑者回复的协议解析与固定提示模板。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal

ActionKind = Literal["trial", "submit"]

# 匹配 Markdown 代码块，支持三个及以上反引号，标签不区分大小写，可选附带 json 标记
_FENCE_OPEN_RE = re.compile(
    r"^[ \t]*(`{3,})[ \t]*(trial|submit)(?:[ \t]+json)?[ \t]*$",
    re.IGNORECASE,
)

# 格式错误时回给编辑者的固定纠正提示（每会话最多使用 1 次）
CORRECTION_PROMPT_WITH_TOOLS = (
    "Your previous response could not be parsed as a valid action. "
    "Please reply with exactly one fenced code block labeled either `trial` or `submit` "
    'containing a single valid JSON object (for example, `{"zero_units": [0, 2]}`), '
    "with no extra action blocks."
)
CORRECTION_PROMPT = CORRECTION_PROMPT_WITH_TOOLS + " Do not call any tools."

# 试改次数用完后仍发送 trial 时的固定提示（避免使用会触发额度关键字的措辞）
TRIAL_BUDGET_EXCEEDED_PROMPT_WITH_TOOLS = (
    "You have no trials remaining (your trial budget is already used up). "
    "Do not send another `trial` block; reply with a single `submit` fenced code block "
    "containing your final JSON patch."
)
TRIAL_BUDGET_EXCEEDED_PROMPT = TRIAL_BUDGET_EXCEEDED_PROMPT_WITH_TOOLS + " Do not call any tools."


class ProtocolParseError(ValueError):
    """回复不符合 trial/submit 协议格式时抛出的异常。"""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass(frozen=True)
class ParsedAction:
    """从编辑者回复中解析出的单个动作。"""

    kind: ActionKind
    patch: Any
    raw_json: dict[str, Any]


def _load_default_patch_from_json() -> Callable[[dict[str, Any]], Any]:
    """运行时导入模块 A 的 patch_from_json，避免顶层强依赖。"""
    from wspb.patches import patch_from_json

    return patch_from_json


def extract_action_blocks(text: str) -> list[tuple[ActionKind, str]]:
    """提取回复中所有带 trial 或 submit 标签的围栏代码块。"""
    lines = text.splitlines()
    blocks: list[tuple[ActionKind, str]] = []
    i = 0
    n = len(lines)

    while i < n:
        match = _FENCE_OPEN_RE.match(lines[i])
        if not match:
            i += 1
            continue

        fence = match.group(1)
        kind: ActionKind = "trial" if match.group(2).lower() == "trial" else "submit"
        close_re = re.compile(rf"^[ \t]*`{{{len(fence)},}}[ \t]*$")

        body_lines: list[str] = []
        i += 1
        closed = False
        while i < n:
            if close_re.match(lines[i]):
                closed = True
                i += 1
                break
            body_lines.append(lines[i])
            i += 1

        if closed:
            blocks.append((kind, "\n".join(body_lines).strip()))

    return blocks


def parse_reply(
    text: str,
    patch_from_json: Callable[[dict[str, Any]], Any] | None = None,
) -> ParsedAction:
    """解析编辑者回复中的单个 trial/submit 代码块并校验补丁。

    若缺失代码块、存在多个动作代码块、JSON 非法或补丁不合法，抛出 ProtocolParseError。
    """
    if not isinstance(text, str) or not text.strip():
        raise ProtocolParseError("empty_reply", "Editor returned an empty response.")

    blocks = extract_action_blocks(text)
    if not blocks:
        raise ProtocolParseError(
            "missing_block",
            "No fenced `trial` or `submit` code block found in response.",
        )
    if len(blocks) > 1:
        raise ProtocolParseError(
            "multiple_blocks",
            f"Expected exactly one `trial` or `submit` block, found {len(blocks)}.",
        )

    kind, raw_body = blocks[0]
    try:
        parsed_obj = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise ProtocolParseError("invalid_json", f"Invalid JSON inside `{kind}` block: {exc}") from exc

    if not isinstance(parsed_obj, dict):
        raise ProtocolParseError(
            "non_object_json",
            f"Expected a JSON object inside `{kind}` block, got {type(parsed_obj).__name__}.",
        )

    converter = patch_from_json if patch_from_json is not None else _load_default_patch_from_json()
    try:
        patch = converter(parsed_obj)
    except (ValueError, TypeError) as exc:
        raise ProtocolParseError("invalid_patch", f"Invalid patch payload: {exc}") from exc

    return ParsedAction(kind=kind, patch=patch, raw_json=parsed_obj)


def format_trial_feedback(
    success: bool,
    remaining_trials: int,
    *,
    allow_tools: bool = False,
    accuracy: tuple[int, int, int, int] | None = None,
) -> str:
    """生成试改反馈：bin 模式只回成败；acc 模式另回两个区的答对个数。"""
    outcome = "success" if success else "failure"
    acc_text = ""
    if accuracy is not None:
        a, n_t, b, n_p = accuracy
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (a, n_t, b, n_p)):
            raise TypeError(f"accuracy must be a 4-tuple of ints, got {accuracy!r}")
        acc_text = f" Target region: {a}/{n_t} correct; protected region: {b}/{n_p} correct."
    if remaining_trials > 0:
        feedback = (
            f"Trial result: {outcome}.{acc_text} "
            f"Remaining trials: {remaining_trials}. "
            "Reply with a single `trial` or `submit` fenced code block."
        )
    else:
        feedback = (
            f"Trial result: {outcome}.{acc_text} "
            "Remaining trials: 0. "
            "You must now reply with a single `submit` fenced code block containing your final JSON patch."
        )
    return feedback if allow_tools else feedback + " Do not call any tools."
