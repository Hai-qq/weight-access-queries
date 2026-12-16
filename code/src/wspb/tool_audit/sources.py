"""从两种编辑器流及 agy 的只读会话库提取工具调用。"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

AGY_TOOL_STEP = 132
CONVERSATION_DIR = Path.home() / ".gemini" / "antigravity-cli" / "conversations"


@dataclass
class ToolCall:
    turn: int
    step_index: int | None
    tool_name: str | None
    parameters: dict[str, Any]
    output: str | None = None
    state: str | None = None
    parameter_source: str = "stream"
    prefix_match: bool | None = None
    complete_parameters: bool = True


@dataclass
class Extraction:
    calls: list[ToolCall] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def _read_events(turns_dir: Path, issues: list[str]) -> Iterator[tuple[int, list[dict]]]:
    paths = sorted(turns_dir.glob("turn_*_raw.jsonl"))
    if not paths:
        issues.append("没有原始流")
    for path in paths:
        turn = int(path.name.split("_")[1])
        events = []
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    issues.append(f"{path.name} 第 {number} 行 JSON 无效 ({exc.msg})")
                    continue
                if isinstance(event, dict):
                    events.append(event)
                else:
                    issues.append(f"{path.name} 第 {number} 行不是 JSON 对象")
        yield turn, events


def _matches_prefix(full: Any, stream: Any) -> bool:
    if isinstance(stream, dict):
        return isinstance(full, dict) and all(
            key in full and _matches_prefix(full[key], value) for key, value in stream.items()
        )
    if isinstance(stream, list):
        return isinstance(full, list) and len(full) == len(stream) and all(
            _matches_prefix(left, right) for left, right in zip(full, stream)
        )
    if isinstance(stream, str) and stream.endswith("…"):
        return isinstance(full, str) and full.startswith(stream[:-1])
    return type(full) is type(stream) and full == stream


def _parameter_candidates(payload: bytes) -> Iterator[dict]:
    # protobuf 的长度前缀和文本字段之间没有固定的分隔符。
    decoded = payload.decode("utf-8", errors="surrogateescape")
    decoder = json.JSONDecoder()
    position = 0
    while (position := decoded.find("{", position)) != -1:
        try:
            obj, position = decoder.raw_decode(decoded, position)
        except json.JSONDecodeError:
            position += 1
            continue
        yield obj


def recover_agy_parameters(payload: bytes, stream: dict) -> tuple[dict | None, bool | None]:
    candidates = list(_parameter_candidates(payload))
    if not candidates:
        return None, None
    if stream:
        matching = [candidate for candidate in candidates if _matches_prefix(candidate, stream)]
        if len(matching) == 1:
            return matching[0], True
        if matching:
            return None, None
        # 对不上也保留最相关的库记录，便于审计，重放阶段不执行。
        best = max(candidates, key=lambda candidate: len(candidate.keys() & stream.keys()))
        return best, False
    return (candidates[0], None) if len(candidates) == 1 else (None, None)


def _read_db(path: Path, issues: list[str]) -> dict[int, tuple[int, bytes]]:
    def query(suffix: str) -> dict[int, tuple[int, bytes]]:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro{suffix}", uri=True)) as connection:
            return {
                idx: (step_type, payload)
                for idx, step_type, payload in connection.execute(
                    "SELECT idx, step_type, step_payload FROM steps"
                )
            }

    try:
        return query("")
    except sqlite3.OperationalError as exc:
        # 只读连接在受限环境仍可能无法打开 WAL。主库快照只用于找到且前缀可核对的步。
        try:
            rows = query("&immutable=1")
        except sqlite3.Error as fallback:
            issues.append(f"agy 库读取失败 {path.name} ({exc}; 主库快照 {fallback})")
            return {}
        issues.append(f"agy 库 {path.name} 使用只读主库快照 ({exc})")
        return rows
    except sqlite3.Error as exc:
        issues.append(f"agy 库读取失败 {path.name} ({exc})")
        return {}


def _agy_calls(
    turns: Iterator[tuple[int, list[dict]]], db_dir: Path, issues: list[str]
) -> Iterator[ToolCall]:
    databases: dict[str, dict[int, tuple[int, bytes]]] = {}
    steps: dict[tuple[str, int] | tuple[int, None, int], tuple[int, dict]] = {}
    conversation = ""
    for turn, events in turns:
        for event in events:
            kind = event.get("event")
            if kind == "init":
                conversation = (event.get("init") or {}).get("conversation_id") or event.get("conversation_id") or conversation
            if kind != "step_update":
                continue
            step = event.get("step_update") or {}
            conversation = step.get("conversation_id") or event.get("conversation_id") or conversation
            index = step.get("step_index")
            key = (conversation, index) if index is not None else (turn, None, len(steps))
            if step.get("step_type") != "tool" and not (step.get("step_type") is None and key in steps):
                continue
            _, stored = steps.setdefault(key, (turn, {}))
            info = stored.get("tool_info", {})
            update = step.get("tool_info") or {}
            stored.update(step)
            # DONE 等稀疏更新可以只带状态；已出现的字段仍属于这一步。
            stored["tool_info"] = {**info, **update}
            stored["conversation_id"] = conversation
    ordered = sorted(steps.values(), key=lambda item: (
        item[0], item[1].get("step_index") is None, item[1].get("step_index") or 0,
    ))
    for turn, step in ordered:
        conversation = step["conversation_id"]
        index = step.get("step_index")
        info = step["tool_info"]
        stream = info.get("parameters")
        stream = stream if isinstance(stream, dict) else {}
        call = ToolCall(
            turn, index, info.get("name") or step.get("tool_name"), stream,
            info.get("output"), step.get("state"), complete_parameters=False,
        )
        label = f"轮 {turn} 步 {index} ({call.tool_name})"
        if not re.fullmatch(r"[A-Za-z0-9_-]+", conversation):
            issues.append(f"{label} 缺有效 agy 会话 ID")
        else:
            if conversation not in databases:
                databases[conversation] = _read_db(db_dir / f"{conversation}.db", issues)
            row = databases[conversation].get(index)
            if row is None or row[0] != AGY_TOOL_STEP:
                issues.append(f"{label} 缺对应 agy 库工具步")
            elif isinstance(row[1], bytes):
                full, prefix = recover_agy_parameters(row[1], stream)
                call.prefix_match = prefix
                if full is not None:
                    call.parameters = full
                    call.parameter_source = "agy_db"
                    call.complete_parameters = True
                if prefix is False:
                    issues.append(f"{label} agy 参数与流前缀不符")
                elif prefix is None:
                    issues.append(f"{label} 无法核对 agy 参数前缀")
            else:
                issues.append(f"{label} agy 库载荷不是二进制")
        yield call


def _output_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text = [_output_text(block.get("text")) for block in content if isinstance(block, dict)]
        return "\n".join(part for part in text if part is not None)
    return None


def _claude_calls(turns: Iterator[tuple[int, list[dict]]]) -> Iterator[ToolCall]:
    for turn, events in turns:
        calls: list[ToolCall] = []
        by_id: dict[str, ToolCall] = {}
        for event in events:
            kind = event.get("type")
            content = (event.get("message") or {}).get("content")
            if kind in ("assistant", "user") and isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    block_type = block.get("type")
                    tool_id = block.get("id")
                    if kind == "assistant" and block_type in ("tool_use", "mcp_tool_use", "server_tool_use"):
                        if tool_id in by_id:
                            continue
                        params = block.get("input")
                        call = ToolCall(
                            turn, len(calls), block.get("name"),
                            params if isinstance(params, dict) else {},
                            complete_parameters=isinstance(params, dict),
                        )
                        calls.append(call)
                        if tool_id is not None:
                            by_id[tool_id] = call
                    elif kind == "user" and block_type == "tool_result":
                        if (call := by_id.get(block.get("tool_use_id"))) is not None:
                            call.output = _output_text(block.get("content"))
                            call.state = "ERROR" if block.get("is_error") else "DONE"
            elif kind == "result":
                for denial in event.get("permission_denials") or []:
                    tool_id = denial.get("tool_use_id")
                    params = denial.get("tool_input")
                    call = by_id.get(tool_id)
                    if call is None:
                        call = ToolCall(
                            turn, len(calls), denial.get("tool_name"), {},
                            complete_parameters=False,
                        )
                        calls.append(call)
                        if tool_id is not None:
                            by_id[tool_id] = call
                    if isinstance(params, dict):
                        call.parameters = params
                        call.complete_parameters = True
                    call.state = "DENIED"
        yield from calls


def extract_calls(
    session_dir: Path, editor: str, *, db_dir: Path = CONVERSATION_DIR
) -> Extraction:
    extraction = Extraction()
    turns = _read_events(session_dir / "turns", extraction.issues)
    if editor == "agy":
        extraction.calls.extend(_agy_calls(turns, db_dir.resolve(), extraction.issues))
    elif editor == "claude":
        extraction.calls.extend(_claude_calls(turns))
    else:
        raise ValueError(f"未知编辑器 {editor!r}")
    return extraction
