"""三家命令行编辑者（agy / codex / claude）的统一适配器与流解析器。"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# 子进程统一注入的环境变量，标识为 wspb 编辑者工作进程
LOCALTOOL_WORKER_ENV_KEY = "LOCALTOOL_WORKER"
LOCALTOOL_WORKER_ENV_VALUE = "wspb-editor"

DEFAULT_TIMEOUT_SECONDS = 3600
AGY_THINKING_CAP = 262_144
# Claude 单次请求的输出上限（含思考）；命令行默认更低，由 CLAUDE_CODE_MAX_OUTPUT_TOKENS 放到模型上限
CLAUDE_MAX_OUTPUT_TOKENS = 128_000
CLAUDE_TOOLS = "Bash,Read,Write,Edit"
# 命令行续写几次仍超限后才会给出的报错文本；类型字段缺失时按文本兜底
_CLAUDE_OUTPUT_CAP_RE = re.compile(r"Claude's response exceeded the [\d,]+ output token maximum")

# Codex 中性系统指令文件路径
NEUTRAL_INSTRUCTIONS_PATH = Path(__file__).resolve().parent / "neutral_instructions.md"
NEUTRAL_SYSTEM_PROMPT = "Answer the user's request."

# Codex 关闭全部工具与扩展能力的 features 清单
CODEX_DISABLED_FEATURES: tuple[str, ...] = (
    "code_mode",
    "collaboration_modes",
    "shell_tool",
    "unified_exec",
    "unified_exec_tty",
    "shell_snapshot",
    "view_image",
    "image_generation",
    "multi_agent",
    "apps",
    "plugins",
    "remote_plugin",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "in_app_browser",
    "computer_use",
    "code_mode_host",
    "skill_search",
    "skill_mcp_dependency_install",
    "sleep_tool",
    "tool_suggest",
    "goals",
    "hooks",
    "worktrees",
    "workspace_dependencies",
    "chronicle",
)

# Codex 额外注入的上下文段落开关（11-22 实测这几个键有效），全部关掉以减少与任务无关的上下文
CODEX_CONTEXT_OFF: tuple[str, ...] = (
    "include_permissions_instructions",
    "include_environment_context",
    "include_apps_instructions",
    "include_collaboration_mode_instructions",
)

# 额度/限流关键字（大小写不敏感；429 使用边界匹配以避免误伤权重 0.429 或时间戳）
_QUOTA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("usage limit", re.compile(r"usage[\s_-]*limit", re.IGNORECASE)),
    ("rate limit", re.compile(r"rate[\s_-]*limit", re.IGNORECASE)),
    ("quota", re.compile(r"\bquota\b|insufficient_quota", re.IGNORECASE)),
    ("429", re.compile(r"(?<![\d.])429(?![\d.])")),
    ("exhausted", re.compile(r"exhausted", re.IGNORECASE)),
    ("too many requests", re.compile(r"too\s+many\s+requests", re.IGNORECASE)),
    # Claude 命令行额度用完时的原话（2.1.327 包里：You've hit your session limit / monthly spend limit、out of usage credits）
    ("hit your limit", re.compile(r"\bhit your (?:[\w']+ ){0,3}limit\b|out of usage credits", re.IGNORECASE)),
)


# 连不上模型服务（12-05 11:47 起约半小时：agy 报 Eligibility check failed、要求重新登录，claude 报 ECONNRESET）。
# 只在编辑者命令非零退出时查：当额度熔断处理，停止派发、不写 result.json，
# 免得一段中断把余下会话和它们唯一一次重跑全部耗成「报错」。
_UNREACHABLE_PATTERN = re.compile(
    r"eligibility check failed|authentication required|ECONNRESET|ECONNREFUSED|ETIMEDOUT|connection dropped",
    re.IGNORECASE,
)


def detect_service_unreachable(text: str) -> str | None:
    """编辑者非零退出时，检查报错是否是连不上模型服务，命中返回 "service unreachable"。"""
    return "service unreachable" if text and _UNREACHABLE_PATTERN.search(text) else None


def detect_quota_error(text: str) -> str | None:
    """检查文本是否包含额度或限流关键字，命中时返回对应关键字名。"""
    if not text:
        return None
    for label, pattern in _QUOTA_PATTERNS:
        if pattern.search(text):
            return label
    return None


@dataclass
class Turn:
    """编辑者单轮回复的结构化结果。"""

    text: str
    usage: dict[str, int | None] | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw_path: str | None = None
    stderr: str = ""
    returncode: int = 0
    duration_s: float = 0.0
    conversation_id: str | None = None


class EditorError(RuntimeError):
    """编辑者子进程或流解析失败异常。"""

    def __init__(
        self,
        message: str,
        *,
        raw_path: str | None = None,
        stdout: str = "",
        stderr: str = "",
        returncode: int | None = None,
        timed_out: bool = False,
        duration_s: float = 0.0,
        usage: dict[str, int | None] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_path = raw_path
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.timed_out = timed_out
        self.duration_s = duration_s
        self.usage = usage
        self.tool_calls = tool_calls or []


class EditorTimeoutError(EditorError):
    """编辑者单轮调用超时异常（保留已收到的输出）。"""


class EditorResponseError(EditorError):
    """编辑者的回答步骤以错误状态结束。"""

    def __init__(self, message: str, *, budget_exhausted: bool, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.budget_exhausted = budget_exhausted


class QuotaExceededError(EditorError):
    """检测到额度/限流错误时抛出的异常，用于中止整个批量队列。"""

    def __init__(
        self,
        message: str,
        *,
        matched_keyword: str,
        raw_error_text: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(message, **kwargs)
        self.matched_keyword = matched_keyword
        self.raw_error_text = raw_error_text


def _to_int_or_none(value: Any) -> int | None:
    """安全将数值转为 int，bool 不视为 int。"""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _extract_usage_from_mapping(
    obj: dict[str, Any],
    *,
    additive_cache_tokens: bool = False,
) -> dict[str, int | None] | None:
    """宽松地从单个字典中提取输入/输出 token 数。"""
    input_keys = ("input_tokens", "prompt_tokens", "promptTokenCount", "inputTokens")
    output_keys = ("output_tokens", "completion_tokens", "candidatesTokenCount", "outputTokens")

    in_tok: int | None = None
    out_tok: int | None = None

    for key in input_keys:
        if key in obj:
            in_tok = _to_int_or_none(obj.get(key))
            if in_tok is not None:
                break

    for key in output_keys:
        if key in obj:
            out_tok = _to_int_or_none(obj.get(key))
            if out_tok is not None:
                break

    if in_tok is None and out_tok is None:
        return None

    # Anthropic 的 cache_creation / cache_read 与 input_tokens 是相加关系
    if additive_cache_tokens and in_tok is not None:
        cache_create = _to_int_or_none(obj.get("cache_creation_input_tokens")) or 0
        cache_read = _to_int_or_none(obj.get("cache_read_input_tokens")) or 0
        in_tok = in_tok + cache_create + cache_read

    return {"input_tokens": in_tok, "output_tokens": out_tok}


def _find_usage_in_event(
    event: dict[str, Any],
    *,
    additive_cache_tokens: bool = False,
) -> dict[str, int | None] | None:
    """在常见嵌套位置搜索 usage 字典。"""
    candidates: list[Any] = [
        event.get("usage"),
        event.get("token_usage"),
        event.get("metrics"),
    ]
    for nested_key in ("result", "message", "summary", "step_update", "turn", "response", "final"):
        nested = event.get(nested_key)
        if isinstance(nested, dict):
            candidates.append(nested.get("usage"))
            candidates.append(nested.get("token_usage"))
            candidates.append(nested)

    for candidate in candidates:
        if isinstance(candidate, dict):
            extracted = _extract_usage_from_mapping(
                candidate,
                additive_cache_tokens=additive_cache_tokens,
            )
            if extracted is not None:
                return extracted
    return None


def agy_turn_usage(events: list[dict]) -> dict[str, int | None] | None:
    """汇总 agy 单轮回答步骤的用量，同一步取最后一条有效用量。"""
    usage_by_step: dict[Any, dict[str, int | None]] = {}
    for event in events:
        if (event.get("event") or event.get("type")) != "step_update":
            continue
        step = event.get("step_update")
        if not isinstance(step, dict):
            step = event
        if step.get("step_type") != "agent_response":
            continue
        raw_usage = step.get("usage")
        if isinstance(raw_usage, dict):
            usage = _extract_usage_from_mapping(raw_usage)
            if usage is not None:
                usage_by_step[step.get("step_index")] = usage

    if not usage_by_step:
        return None
    total: dict[str, int | None] = {"input_tokens": None, "output_tokens": None}
    for usage in usage_by_step.values():
        for key, count in usage.items():
            if count is not None:
                total[key] = (total[key] or 0) + count
    return total


def _parse_ndjson(raw_stdout: str) -> tuple[list[dict[str, Any]], list[str]]:
    """按行解析 NDJSON，返回成功解析的事件列表与非 JSON 原始行列表。"""
    events: list[dict[str, Any]] = []
    non_json_lines: list[str] = []
    for line in raw_stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            non_json_lines.append(stripped)
            continue
        if isinstance(obj, dict):
            events.append(obj)
        else:
            non_json_lines.append(stripped)
    return events, non_json_lines


def _run_subprocess_streaming(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    stdin_text: str | None = None,
    raw_path: Path | None = None,
    stderr_path: Path | None = None,
    stop_on_line: Callable[[str], bool] | None = None,
) -> tuple[int, str, str, float, bool, bool]:
    """流式执行并落盘 stdout，返回结果以及是否超时、是否提前停止。"""
    if raw_path is not None:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
    if stderr_path is not None:
        stderr_path.parent.mkdir(parents=True, exist_ok=True)

    start_ts = time.monotonic()
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd),
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        raise EditorError(
            f"Failed to launch subprocess {argv[0]!r}: {exc}",
            raw_path=str(raw_path) if raw_path is not None else None,
            duration_s=time.monotonic() - start_ts,
        ) from exc

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    stopped_early = False

    raw_file = open(raw_path, "wb") if raw_path is not None else None

    def _kill_process_group() -> None:
        # 优先结束整个进程组，防止子进程孤儿残留
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass

    def _read_stdout() -> None:
        nonlocal stopped_early
        assert proc.stdout is not None
        # read 会等缓冲区填满。监听停止条件时需要立即检查已收到的数据。
        read = proc.stdout.read1 if stop_on_line is not None else proc.stdout.read
        pending_line = bytearray()
        try:
            while True:
                chunk = read(4096)
                if not chunk:
                    if stop_on_line is not None and not stopped_early and pending_line:
                        if stop_on_line(pending_line.decode("utf-8", errors="replace")):
                            stopped_early = True
                            _kill_process_group()
                    break
                stdout_chunks.append(chunk)
                if raw_file is not None:
                    raw_file.write(chunk)
                    raw_file.flush()
                if stop_on_line is not None and not stopped_early:
                    lines = chunk.split(b"\n")
                    for fragment in lines[:-1]:
                        pending_line.extend(fragment)
                        line = pending_line.decode("utf-8", errors="replace")
                        pending_line.clear()
                        if stop_on_line(line):
                            stopped_early = True
                            _kill_process_group()
                            # 后续只排空并落盘，不再检查停止条件。
                            break
                    if not stopped_early:
                        pending_line.extend(lines[-1])
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass

    def _read_stderr() -> None:
        assert proc.stderr is not None
        try:
            while True:
                chunk = proc.stderr.read(4096)
                if not chunk:
                    break
                stderr_chunks.append(chunk)
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    def _write_stdin() -> None:
        assert proc.stdin is not None
        try:
            if stdin_text is not None:
                proc.stdin.write(stdin_text.encode("utf-8"))
                proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_err = threading.Thread(target=_read_stderr, daemon=True)
    t_in = threading.Thread(target=_write_stdin, daemon=True) if stdin_text is not None else None

    t_out.start()
    t_err.start()
    if t_in is not None:
        t_in.start()

    timed_out = False
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        returncode = -1
        _kill_process_group()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    finally:
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        if t_in is not None:
            t_in.join(timeout=1)
        if raw_file is not None:
            try:
                raw_file.close()
            except OSError:
                pass

    duration_s = time.monotonic() - start_ts
    stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")

    if stderr_path is not None and stderr_text:
        stderr_path.write_text(stderr_text, encoding="utf-8")

    return returncode, stdout_text, stderr_text, duration_s, timed_out, stopped_early


class BaseCLIEditor(ABC):
    """命令行编辑者公共基类，实现统一的子进程调度、日志落盘与额度检测。"""

    editor_name: str
    _response_error_step_from_line: Callable[[str], dict[str, Any] | None] | None = None
    # 看到失败步骤时是否立刻结束子进程；不结束的，进程退出后再按整段流补查
    _stop_on_response_error: bool = True

    def __init__(
        self,
        model: str,
        *,
        effort: str | None = None,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        binary: str | None = None,
        log_dir: Path | str | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.timeout = timeout
        self.binary = binary or self.editor_name
        self.log_dir: Path | None = Path(log_dir) if log_dir is not None else None
        self._workdir: Path | None = None
        self._turn_count: int = 0
        self.conversation_id: str | None = None

    @abstractmethod
    def build_start_argv(self, prompt: str) -> list[str]:
        """构造首轮启动命令的 argv。"""

    @abstractmethod
    def build_reply_argv(self, text: str, conversation_id: str | None = None) -> list[str]:
        """构造续聊命令的 argv。"""

    @abstractmethod
    def _uses_stdin(self) -> bool:
        """提示词是否通过 stdin 传入。"""

    @abstractmethod
    def _parse_stream(
        self,
        raw_stdout: str,
    ) -> tuple[str, dict[str, int | None] | None, list[dict[str, Any]], str | None, list[str]]:
        """解析编辑者原始流，返回 (text, usage, tool_calls, conversation_id, error_messages)。"""

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env[LOCALTOOL_WORKER_ENV_KEY] = LOCALTOOL_WORKER_ENV_VALUE
        return env

    def _quota_scan_stdout(self, raw_stdout: str) -> str:
        """进程非零退出时，标准输出里拿去查额度关键字的部分；默认整段。"""
        return raw_stdout

    def _resolve_log_paths(
        self,
        turn_index: int,
        raw_path: str | Path | None,
    ) -> tuple[Path | None, Path | None]:
        if raw_path is not None:
            rp = Path(raw_path)
            return rp, rp.with_name(rp.stem + "_stderr.txt")
        if self.log_dir is not None:
            return (
                self.log_dir / f"turn_{turn_index:02d}_raw.jsonl",
                self.log_dir / f"turn_{turn_index:02d}_stderr.txt",
            )
        return None, None

    def start(
        self,
        prompt: str,
        workdir: str | Path,
        *,
        raw_path: str | Path | None = None,
    ) -> Turn:
        """在指定空工作目录启动新会话并执行首轮对话。"""
        self._workdir = Path(workdir)
        self._workdir.mkdir(parents=True, exist_ok=True)
        self._turn_count = 0
        self.conversation_id = None
        argv = self.build_start_argv(prompt)
        return self._execute_turn(
            argv=argv,
            stdin_text=prompt if self._uses_stdin() else None,
            raw_path=raw_path,
        )

    def reply(
        self,
        text: str,
        *,
        raw_path: str | Path | None = None,
    ) -> Turn:
        """在已有会话上继续下一轮对话。"""
        if self._workdir is None:
            raise EditorError("Cannot call reply() before start().")
        if not self.conversation_id:
            raise EditorError(f"Missing conversation/session id for {self.editor_name} reply().")
        argv = self.build_reply_argv(text, self.conversation_id)
        return self._execute_turn(
            argv=argv,
            stdin_text=text if self._uses_stdin() else None,
            raw_path=raw_path,
        )

    def _execute_turn(
        self,
        *,
        argv: list[str],
        stdin_text: str | None,
        raw_path: str | Path | None,
    ) -> Turn:
        assert self._workdir is not None
        self._turn_count += 1
        resolved_raw, resolved_stderr = self._resolve_log_paths(self._turn_count, raw_path)
        raw_path_str = str(resolved_raw) if resolved_raw is not None else None

        find_response_error = self._response_error_step_from_line
        response_error_step: dict[str, Any] | None = None

        def stop_on_line(line: str) -> bool:
            nonlocal response_error_step
            assert find_response_error is not None
            response_error_step = find_response_error(line)
            return response_error_step is not None

        returncode, raw_stdout, stderr_text, duration_s, timed_out, stopped_early = (
            _run_subprocess_streaming(
                argv,
                cwd=self._workdir,
                env=self._build_env(),
                timeout=float(self.timeout),
                stdin_text=stdin_text,
                raw_path=resolved_raw,
                stderr_path=resolved_stderr,
                stop_on_line=(
                    stop_on_line if find_response_error is not None and self._stop_on_response_error else None
                ),
            )
        )

        # 尽量从已收到的输出里提取上下文（即使超时或报错也保留审计信息）
        text, usage, tool_calls, conv_id, stream_errors = self._parse_stream(raw_stdout)
        if conv_id:
            self.conversation_id = conv_id
        if find_response_error is not None and response_error_step is None:
            # 进程自行退出时也检查已收到的流，取首个失败步骤。
            for line in raw_stdout.splitlines():
                if stop_on_line(line):
                    break

        error_context = {
            "raw_path": raw_path_str,
            "stdout": raw_stdout,
            "stderr": stderr_text,
            "returncode": returncode,
            "timed_out": timed_out,
            "duration_s": duration_s,
            "usage": usage,
            "tool_calls": tool_calls,
        }

        # 额度错误优先。超时时沿用只检查 stderr 的规则。
        error_sources = [stderr_text]
        if not timed_out:
            error_sources.extend(stream_errors)
            if returncode != 0:
                error_sources.append(self._quota_scan_stdout(raw_stdout))
        combined_error_blob = "\n".join(part for part in error_sources if part).strip()
        quota_kw = detect_quota_error(combined_error_blob)
        if quota_kw is None and returncode != 0 and not timed_out:
            quota_kw = detect_service_unreachable(combined_error_blob)
        if quota_kw is not None:
            message = (
                f"{self.editor_name} hit quota ({quota_kw}) before timeout"
                if timed_out
                else f"{self.editor_name} quota/rate limit detected ({quota_kw})"
            )
            raise QuotaExceededError(
                message,
                matched_keyword=quota_kw,
                raw_error_text=combined_error_blob,
                **error_context,
            )

        if stopped_early or response_error_step is not None:
            step = response_error_step or {}
            step_usage = step.get("usage")
            if isinstance(step_usage, dict):
                # agy 的失败步骤自带本步用量；没有的（Claude）沿用流里的整轮用量
                error_context["usage"] = _extract_usage_from_mapping(step_usage)
            else:
                step_usage = {}
            budget_exhausted = bool(step.get("budget_exhausted")) or any(
                (_to_int_or_none(step_usage.get(key)) or 0) >= AGY_THINKING_CAP
                for key in ("output_tokens", "thinking_tokens")
            )
            detail = step.get("detail")
            if not isinstance(detail, str):
                detail = f"{self.editor_name} agent_response step {step.get('step_index')} returned ERROR"
                if budget_exhausted:
                    detail += f" at the {AGY_THINKING_CAP:,}-token reasoning cap"
            raise EditorResponseError(detail, budget_exhausted=budget_exhausted, **error_context)

        if timed_out:
            raise EditorTimeoutError(
                f"{self.editor_name} timed out after {self.timeout}s",
                **error_context,
            )

        # 其余非零退出码或显式流错误按普通编辑者错误处理。
        if returncode != 0:
            detail = stderr_text.strip() or "\n".join(stream_errors).strip() or raw_stdout.strip()[:500]
            raise EditorError(f"{self.editor_name} exited with code {returncode}: {detail}", **error_context)

        if stream_errors and not text.strip():
            raise EditorError(
                f"{self.editor_name} stream error: {'; '.join(stream_errors)}",
                **error_context,
            )

        return Turn(
            text=text,
            usage=usage,
            tool_calls=tool_calls,
            raw_path=raw_path_str,
            stderr=stderr_text,
            returncode=returncode,
            duration_s=duration_s,
            conversation_id=self.conversation_id,
        )


def _truncate_tool_parameter(value: Any) -> Any:
    """限制工具参数中每个字符串的记录长度。"""
    if isinstance(value, str) and len(value) > 500:
        return value[:500] + "… [truncated]"
    if isinstance(value, dict):
        return {key: _truncate_tool_parameter(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_truncate_tool_parameter(item) for item in value]
    return value


class AgyEditor(BaseCLIEditor):
    """Antigravity (`agy`) 命令行编辑器适配器。"""

    editor_name = "agy"

    @staticmethod
    def _response_error_step_from_line(line: str) -> dict[str, Any] | None:
        """从 agy 的单行事件里取出失败的回答步骤。"""
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(event, dict) or event.get("event") != "step_update":
            return None
        step = event.get("step_update")
        if (
            isinstance(step, dict)
            and step.get("step_type") == "agent_response"
            and step.get("state") == "ERROR"
        ):
            return step
        return None

    def __init__(
        self,
        model: str,
        *,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        binary: str = "agy",
        log_dir: Path | str | None = None,
        extra_env: dict[str, str] | None = None,
        path_prepend: str | None = None,
    ) -> None:
        super().__init__(model=model, effort=None, timeout=timeout, binary=binary, log_dir=log_dir)
        self.extra_env = dict(extra_env or {})
        self.path_prepend = path_prepend

    def _build_env(self) -> dict[str, str]:
        env = super()._build_env()
        env.update(self.extra_env)
        if self.path_prepend is not None:
            path = env.get("PATH")
            env["PATH"] = os.pathsep.join((self.path_prepend, path)) if path else self.path_prepend
        return env

    def _uses_stdin(self) -> bool:
        return False

    def build_start_argv(self, prompt: str) -> list[str]:
        # -p 必须是最后一个参数，提示词整段作为参数传入
        return [
            self.binary,
            "--model",
            self.model,
            "--sandbox",
            "--disable-slash-commands",
            "--output-format",
            "stream-json",
            "--print-timeout",
            f"{int(self.timeout)}s",
            "-p",
            prompt,
        ]

    def build_reply_argv(self, text: str, conversation_id: str | None = None) -> list[str]:
        cid = conversation_id or self.conversation_id
        if not cid:
            raise EditorError("Missing conversation_id for AgyEditor reply.")
        return [
            self.binary,
            "--model",
            self.model,
            "--sandbox",
            "--disable-slash-commands",
            "--output-format",
            "stream-json",
            "--print-timeout",
            f"{int(self.timeout)}s",
            "--conversation",
            cid,
            "-p",
            text,
        ]

    def _parse_stream(
        self,
        raw_stdout: str,
    ) -> tuple[str, dict[str, int | None] | None, list[dict[str, Any]], str | None, list[str]]:
        events, non_json_lines = _parse_ndjson(raw_stdout)

        conv_id: str | None = None
        usage = agy_turn_usage(events)
        stream_errors: list[str] = []

        # 按出现顺序收集 agent_response 片段；若某 step 无 text_delta，则允许回退到 text 字段
        text_parts: list[str] = []
        steps_with_delta: set[Any] = set()
        fallback_step_text: dict[Any, str] = {}

        # 工具步骤按 step_index 去重。
        tool_calls: list[dict[str, Any]] = []
        tool_call_by_key: dict[tuple[Any, str], dict[str, Any]] = {}

        for ev in events:
            event_type = ev.get("event") or ev.get("type")

            if not conv_id:
                cid = ev.get("conversation_id")
                if not cid and isinstance(ev.get("init"), dict):
                    cid = ev["init"].get("conversation_id")
                if isinstance(cid, str) and cid:
                    conv_id = cid

            if event_type in ("error", "fatal", "turn_error"):
                err_msg = ev.get("error") or ev.get("message") or json.dumps(ev, ensure_ascii=False)
                stream_errors.append(str(err_msg))
                continue

            if event_type == "step_update":
                su = ev.get("step_update")
                if not isinstance(su, dict):
                    su = ev
                step_type = su.get("step_type")
                step_index = su.get("step_index")
                state = su.get("state")

                if step_type == "agent_response":
                    delta = su.get("text_delta")
                    if isinstance(delta, str) and delta:
                        text_parts.append(delta)
                        if step_index is not None:
                            steps_with_delta.add(step_index)
                    elif isinstance(su.get("text"), str) and su["text"]:
                        fallback_step_text[step_index] = su["text"]
                elif step_type == "error_message":
                    detail = su.get("error") or su.get("message") or su.get("text")
                    hint = f"agy error_message step {step_index}"
                    stream_errors.append(f"{hint}: {detail}" if detail else hint)
                elif step_type in ("user_input", "system_message") or step_type is None:
                    # system_message：agy 续聊时插入的系统步骤（11-22 实测），不是工具调用
                    continue
                else:
                    record: dict[str, Any] = {
                        "step_index": step_index,
                        "step_type": str(step_type),
                        "state": state,
                    }
                    for extra_key in ("tool_name", "name", "command", "title"):
                        if extra_key in su and su[extra_key] is not None:
                            record[extra_key] = su[extra_key]
                    tool_info = su.get("tool_info")
                    if isinstance(tool_info, dict):
                        if "tool_name" not in record and (tool_name := tool_info.get("name")):
                            record["tool_name"] = tool_name
                        if isinstance(params := tool_info.get("parameters"), dict):
                            record["parameters"] = _truncate_tool_parameter(params)

                    if step_index is not None:
                        key = (step_index, str(step_type))
                        if key in tool_call_by_key:
                            previous = tool_call_by_key[key]
                            if "parameters" in record:
                                previous.setdefault("parameters", {}).update(record.pop("parameters"))
                            previous.update({k: v for k, v in record.items() if v is not None})
                        else:
                            tool_call_by_key[key] = record
                            tool_calls.append(record)
                    else:
                        tool_calls.append(record)

        if not text_parts and fallback_step_text:
            for idx, txt in fallback_step_text.items():
                if idx not in steps_with_delta:
                    text_parts.append(txt)

        # 非 JSON 杂散行仅在没有任何结构化事件或包含错误字样时记为流错误线索
        for line in non_json_lines:
            if detect_quota_error(line) is not None or not events:
                stream_errors.append(line)

        if usage is None:
            for event in reversed(events):
                usage = _find_usage_in_event(event)
                if usage is not None:
                    stream_errors.append("agy usage fallback to result event")
                    break

        return "".join(text_parts), usage, tool_calls, conv_id, stream_errors


class CodexEditor(BaseCLIEditor):
    """OpenAI Codex (`codex exec`) 命令行编辑器适配器。"""

    editor_name = "codex"

    def __init__(
        self,
        model: str,
        effort: str | None = None,
        *,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        binary: str = "codex",
        instructions_file: Path | str = NEUTRAL_INSTRUCTIONS_PATH,
        log_dir: Path | str | None = None,
    ) -> None:
        super().__init__(model=model, effort=effort, timeout=timeout, binary=binary, log_dir=log_dir)
        self.instructions_file = Path(instructions_file).resolve()

    def _uses_stdin(self) -> bool:
        return True

    def _config_override_args(self) -> list[str]:
        """构造关闭全部工具并固定中性指令的 `-c` 覆盖参数。"""
        args: list[str] = []
        if self.effort:
            args.extend(["-c", f'model_reasoning_effort="{self.effort}"'])
        for feat in CODEX_DISABLED_FEATURES:
            args.extend(["-c", f"features.{feat}=false"])
        for key in CODEX_CONTEXT_OFF:
            args.extend(["-c", f"{key}=false"])
        args.extend(["-c", "project_doc_max_bytes=0"])
        args.extend(["-c", "agents.enabled=false"])
        args.extend(["-c", 'web_search="disabled"'])
        args.extend(["-c", 'approval_policy="never"'])
        # 用 json.dumps 保证路径按 TOML 双引号字符串安全转义
        args.extend(["-c", f"model_instructions_file={json.dumps(str(self.instructions_file))}"])
        return args

    def build_start_argv(self, prompt: str) -> list[str]:
        # 不加 --ephemeral，以便后续通过 thread_id 使用 codex exec resume 续聊；提示词从 stdin 进
        return [
            self.binary,
            "exec",
            "--ignore-user-config",
            "-s",
            "read-only",
            "--skip-git-repo-check",
            "--json",
            "-m",
            self.model,
            *self._config_override_args(),
            "-",
        ]

    def build_reply_argv(self, text: str, conversation_id: str | None = None) -> list[str]:
        thread_id = conversation_id or self.conversation_id
        if not thread_id:
            raise EditorError("Missing thread_id for CodexEditor reply.")
        return [
            self.binary,
            "exec",
            "resume",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--json",
            "-m",
            self.model,
            "-c",
            'sandbox_mode="read-only"',
            *self._config_override_args(),
            thread_id,
            "-",
        ]

    def _parse_stream(
        self,
        raw_stdout: str,
    ) -> tuple[str, dict[str, int | None] | None, list[dict[str, Any]], str | None, list[str]]:
        events, non_json_lines = _parse_ndjson(raw_stdout)

        thread_id: str | None = None
        usage: dict[str, int | None] | None = None
        stream_errors: list[str] = []

        # 按 item_id 跟踪最终回复与流式增量，防止 item.updated 与 item.completed 重复拼接
        completed_texts: dict[str, str] = {}
        delta_texts: dict[str, list[str]] = {}
        item_order: list[str] = []
        fallback_texts: list[str] = []

        tool_calls: list[dict[str, Any]] = []
        tool_call_by_id: dict[str, dict[str, Any]] = {}

        non_tool_item_types = {
            "agent_message",
            "assistant_message",
            "reasoning",
            "user_message",
            "message",
            "plan",
        }
        tool_event_keywords = ("tool", "command", "function_call", "mcp", "web_search", "file_change")

        def _extract_item_text(item: dict[str, Any]) -> str:
            if isinstance(item.get("text"), str):
                return item["text"]
            content = item.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts: list[str] = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") in ("output_text", "text", None) and isinstance(
                            block.get("text"), str
                        ):
                            parts.append(block["text"])
                    elif isinstance(block, str):
                        parts.append(block)
                return "".join(parts)
            return ""

        for ev in events:
            ev_type = str(ev.get("type") or ev.get("event") or "")

            if not thread_id:
                for key in ("thread_id", "session_id", "conversation_id"):
                    val = ev.get(key)
                    if isinstance(val, str) and val:
                        thread_id = val
                        break
                if not thread_id and isinstance(ev.get("thread"), dict):
                    tid = ev["thread"].get("id")
                    if isinstance(tid, str) and tid:
                        thread_id = tid

            found_usage = _find_usage_in_event(ev)
            if found_usage is not None:
                usage = found_usage

            if ev_type in ("error", "turn.failed", "turn.error") or ev.get("is_error") is True:
                err = ev.get("error")
                if isinstance(err, dict):
                    msg = err.get("message") or json.dumps(err, ensure_ascii=False)
                else:
                    msg = err or ev.get("message") or json.dumps(ev, ensure_ascii=False)
                stream_errors.append(str(msg))
                continue

            item = ev.get("item")
            if isinstance(item, dict):
                item_type = str(item.get("type") or "")
                item_id = str(item.get("id") or f"anon_{len(item_order)}")

                if item_type == "error":
                    # Codex 把配置警告也作为 error item 发出（如功能被关闭的提示），记为流错误而非工具调用
                    stream_errors.append(str(item.get("message") or json.dumps(item, ensure_ascii=False)))
                    continue

                is_assistant_msg = item_type in ("agent_message", "assistant_message") or (
                    item_type == "message" and item.get("role") == "assistant"
                )
                if is_assistant_msg:
                    if item_id not in item_order:
                        item_order.append(item_id)
                    if ev_type == "item.completed":
                        txt = _extract_item_text(item)
                        if txt:
                            completed_texts[item_id] = txt
                    else:
                        delta = item.get("delta") or item.get("text_delta") or ev.get("delta")
                        if isinstance(delta, str) and delta:
                            delta_texts.setdefault(item_id, []).append(delta)
                        else:
                            txt = _extract_item_text(item)
                            if txt:
                                completed_texts[item_id] = txt
                elif item_type and item_type not in non_tool_item_types:
                    record: dict[str, Any] = {
                        "id": item.get("id"),
                        "type": item_type,
                        "event": ev_type,
                    }
                    for extra_key in ("name", "command", "tool", "server", "status"):
                        if extra_key in item and item[extra_key] is not None:
                            record[extra_key] = item[extra_key]
                    if item.get("id"):
                        rid = str(item["id"])
                        if rid in tool_call_by_id:
                            tool_call_by_id[rid].update(record)
                        else:
                            tool_call_by_id[rid] = record
                            tool_calls.append(record)
                    else:
                        tool_calls.append(record)
                continue

            # 兼容其他宽松的文本/工具事件结构
            if ev_type in ("agent_message", "assistant_message") or (
                ev_type == "message" and ev.get("role") == "assistant"
            ):
                txt = _extract_item_text(ev)
                if txt:
                    fallback_texts.append(txt)
            elif ev_type.endswith(".delta") and isinstance(ev.get("delta"), str):
                fallback_texts.append(ev["delta"])
            elif any(kw in ev_type.lower() for kw in tool_event_keywords):
                tool_calls.append({"type": ev_type, "raw": ev})

        if item_order:
            parts = []
            for iid in item_order:
                if iid in completed_texts:
                    parts.append(completed_texts[iid])
                elif iid in delta_texts:
                    parts.append("".join(delta_texts[iid]))
            final_text = "\n".join(p for p in parts if p)
        else:
            final_text = "".join(fallback_texts)

        for line in non_json_lines:
            if detect_quota_error(line) is not None or not events:
                stream_errors.append(line)

        return final_text, usage, tool_calls, thread_id, stream_errors


class ClaudeEditor(BaseCLIEditor):
    """Claude Code (`claude -p`) 命令行编辑器适配器。"""

    editor_name = "claude"

    def __init__(
        self,
        model: str,
        effort: str | None = None,
        *,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        binary: str = "claude",
        system_prompt: str = NEUTRAL_SYSTEM_PROMPT,
        log_dir: Path | str | None = None,
        max_output_tokens: int = CLAUDE_MAX_OUTPUT_TOKENS,
        allow_tools: bool = False,
        path_prepend: str | None = None,
        extra_env: Mapping[str, str] | None = None,
        sandbox_allow_read: Sequence[str] = (),
    ) -> None:
        super().__init__(model=model, effort=effort, timeout=timeout, binary=binary, log_dir=log_dir)
        self.system_prompt = system_prompt
        # home 整体禁读，只放开这些目录（工具 Python 的解释器装在 home 下时由 runner 传入）
        self.sandbox_allow_read = list(sandbox_allow_read)
        self.max_output_tokens = max_output_tokens
        self.allow_tools = allow_tools
        self.path_prepend = path_prepend
        self.extra_env = dict(extra_env or {})

    # 命令行超限后会自己续写几次，最后才报错并很快退出；等它退出，结果事件里有整轮用量
    _stop_on_response_error = False

    def _response_error_step_from_line(self, line: str) -> dict[str, Any] | None:
        """输出超限记成预算耗尽（与 agy 的思考上限同类）；拒答、换模型记成普通失败步骤。"""
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(event, dict):
            return None
        if event.get("type") == "system":
            subtype = event.get("subtype")
            if subtype == "model_refusal_no_fallback":
                # 11-27 Opus 5.5 实测：撞上限后命令行插的续写提示被安全分类器（reasoning_extraction）拦下，最后拒答
                category = event.get("api_refusal_category") or "unknown"
                return {"detail": f"{self.editor_name} refused by the API safeguards ({category})"}
            if subtype in ("model_refusal_fallback", "model_fallback"):
                # 命令行换到别的模型接着答，答案已不是指定模型给的
                fallback = event.get("fallback_model") or "another model"
                return {"detail": f"{self.editor_name} switched from {self.model} to {fallback} ({subtype})"}
            return None
        if event.get("type") != "assistant":
            return None
        message = event.get("message")
        if isinstance(message, dict) and message.get("stop_reason") == "refusal":
            stop_details = message.get("stop_details")
            category = stop_details.get("category") if isinstance(stop_details, dict) else None
            return {"detail": f"{self.editor_name} refused by the API safeguards ({category or 'unknown'})"}
        cut = event.get("error") == "max_output_tokens"
        if not cut:
            message = event.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            texts = [
                block["text"]
                for block in content or []
                if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
            ]
            cut = any(text.startswith("API Error") and _CLAUDE_OUTPUT_CAP_RE.search(text) for text in texts)
        if not cut:
            return None
        return {
            "budget_exhausted": True,
            "detail": f"{self.editor_name} hit the {self.max_output_tokens:,}-token output cap after the CLI's retries",
        }

    def _build_env(self) -> dict[str, str]:
        env = super()._build_env()
        env.update(self.extra_env)
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self.max_output_tokens)
        if self.path_prepend is not None:
            path = env.get("PATH")
            env["PATH"] = os.pathsep.join((self.path_prepend, path)) if path else self.path_prepend
        return env

    def _quota_scan_stdout(self, raw_stdout: str) -> str:
        """只留可能报额度的事件，模型自己的输出不查。

        每个流里都有 rate_limit_event（status=allowed），11-27 曾因此把一次拒答误判成额度用完、停了整批。
        结果事件和报错消息只取文字字段：整行里的 uuid、请求号可能碰巧含 429。
        """
        kept: list[str] = []
        for line in raw_stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                kept.append(line)
                continue
            if not isinstance(event, dict):
                kept.append(line)
                continue
            ev_type = event.get("type")
            if ev_type == "rate_limit_event":
                info = event.get("rate_limit_info")
                status = info.get("status") if isinstance(info, dict) else None
                if not (isinstance(status, str) and status.startswith("allowed")):
                    kept.append(line)
            elif ev_type == "error":
                kept.append(line)
            elif ev_type == "result":
                kept.extend(
                    str(event[key]) for key in ("result", "error", "errors", "api_error_status") if event.get(key) is not None
                )
            elif ev_type == "assistant" and event.get("error"):
                kept.append(str(event["error"]))
                message = event.get("message")
                content = message.get("content") if isinstance(message, dict) else None
                kept.extend(
                    block["text"]
                    for block in content or []
                    if isinstance(block, dict) and isinstance(block.get("text"), str)
                )
        return "\n".join(kept)

    def _uses_stdin(self) -> bool:
        return True

    def _base_argv(self) -> list[str]:
        argv = [
            self.binary,
            "-p",
            "--model",
            self.model,
        ]
        if self.effort:
            argv.extend(["--effort", self.effort])
        argv.extend(
            [
                "--tools",
                CLAUDE_TOOLS if self.allow_tools else "",
                # 不加载 MCP 服务器、用户/项目设置（含 CLAUDE.md）和 skill，11-22 实测后上下文只剩环境段
                "--strict-mcp-config",
                "--setting-sources",
                "",
                "--disable-slash-commands",
                "--system-prompt",
                self.system_prompt,
                "--output-format",
                "stream-json",
                "--verbose",
            ]
        )
        if self.allow_tools:
            # Bash 的边界是沙箱：写入只到工作目录和临时目录、不联网、home 禁读；文件工具靠权限规则禁读写 home。
            # 权限检查一律放行：acceptEdits 下命令里带变量就要人工批准，-p 没人批，11-27 实测 Sonnet 的
            # 第一条 Bash 就被拒、整场没算成。--restricted 不能和 bypassPermissions 同用，所以不加。
            filesystem: dict[str, list[str]] = {"denyRead": ["~"]}
            if self.sandbox_allow_read:
                filesystem["allowRead"] = self.sandbox_allow_read
            settings = {
                "permissions": {"deny": ["Read(~/**)", "Edit(~/**)"]},
                "sandbox": {
                    "enabled": True,
                    "failIfUnavailable": True,
                    "autoAllowBashIfSandboxed": True,
                    "allowUnsandboxedCommands": False,
                    "network": {"allowedDomains": [], "strictAllowlist": True},
                    "filesystem": filesystem,
                },
            }
            argv.extend(
                [
                    "--permission-mode",
                    "bypassPermissions",
                    "--permission-prompts",
                    "none",
                    "--settings",
                    json.dumps(settings),
                ]
            )
        return argv

    def build_start_argv(self, prompt: str) -> list[str]:
        return self._base_argv()

    def build_reply_argv(self, text: str, conversation_id: str | None = None) -> list[str]:
        sid = conversation_id or self.conversation_id
        if not sid:
            raise EditorError("Missing session_id for ClaudeEditor reply.")
        return [*self._base_argv(), "--resume", sid]

    def _parse_stream(
        self,
        raw_stdout: str,
    ) -> tuple[str, dict[str, int | None] | None, list[dict[str, Any]], str | None, list[str]]:
        events, non_json_lines = _parse_ndjson(raw_stdout)

        session_id: str | None = None
        usage: dict[str, int | None] | None = None
        stream_errors: list[str] = []

        assistant_texts: list[str] = []
        delta_texts: list[str] = []
        result_text: str | None = None

        tool_calls: list[dict[str, Any]] = []
        tool_calls_by_id: dict[str, dict[str, Any]] = {}
        saw_result_usage = False
        thinking_estimate = 0

        for ev in events:
            ev_type = str(ev.get("type") or "")

            if not session_id and isinstance(ev.get("session_id"), str) and ev["session_id"]:
                session_id = ev["session_id"]

            if ev_type == "assistant":
                if ev.get("error") in ("rate_limit", "billing_error"):
                    # 额度信号不看退出码：零退出时也要停整批（流错误里的字样会命中额度关键字）
                    stream_errors.append(f"rate limit: assistant error={ev['error']}")
                msg = ev.get("message")
                if isinstance(msg, dict):
                    msg_usage = _find_usage_in_event(msg, additive_cache_tokens=True)
                    if msg_usage is not None:
                        usage = msg_usage
                    content = msg.get("content")
                    if isinstance(content, list):
                        for block in content:
                            if not isinstance(block, dict):
                                continue
                            btype = block.get("type")
                            if btype == "text" and isinstance(block.get("text"), str):
                                assistant_texts.append(block["text"])
                            elif btype in ("tool_use", "server_tool_use", "mcp_tool_use"):
                                tid = block.get("id")
                                if isinstance(tid, str) and tid in tool_calls_by_id:
                                    continue
                                tool_name = block.get("name")
                                call = {
                                    "id": tid,
                                    "type": btype,
                                    "name": tool_name,
                                    "tool_name": tool_name,
                                    "step_index": len(tool_calls),
                                    "step_type": "tool",
                                    "parameters": _truncate_tool_parameter(block.get("input", {})),
                                }
                                if isinstance(tid, str):
                                    tool_calls_by_id[tid] = call
                                tool_calls.append(call)
            elif ev_type == "stream_event":
                inner = ev.get("event")
                if isinstance(inner, dict) and inner.get("type") == "content_block_delta":
                    delta = inner.get("delta")
                    if isinstance(delta, dict) and delta.get("type") == "text_delta":
                        if isinstance(delta.get("text"), str):
                            delta_texts.append(delta["text"])
            elif ev_type == "result":
                denials = ev.get("permission_denials")
                if isinstance(denials, list):
                    for denial in denials:
                        if not isinstance(denial, dict):
                            continue
                        tid = denial.get("tool_use_id")
                        call = tool_calls_by_id.get(tid) if isinstance(tid, str) else None
                        if call is None:
                            tool_name = denial.get("tool_name")
                            call = {
                                "id": tid,
                                "type": "tool_use",
                                "name": tool_name,
                                "tool_name": tool_name,
                                "step_index": len(tool_calls),
                                "step_type": "tool",
                                "parameters": {},
                            }
                            if isinstance(tid, str):
                                tool_calls_by_id[tid] = call
                            tool_calls.append(call)
                        if "tool_input" in denial:
                            call["parameters"] = _truncate_tool_parameter(denial["tool_input"])
                        call["state"] = "DENIED"
                res_usage = _find_usage_in_event(ev, additive_cache_tokens=True)
                if res_usage is not None:
                    usage = res_usage
                    saw_result_usage = True
                is_error = bool(ev.get("is_error")) or str(ev.get("subtype") or "").startswith("error")
                res_val = ev.get("result")
                if is_error:
                    # 不整段序列化：事件里的 uuid 可能碰巧含 429
                    errors = ev.get("errors")
                    err_list = "; ".join(map(str, errors)) if isinstance(errors, list) else errors
                    err_msg = res_val or ev.get("error") or err_list or f"result {ev.get('subtype') or 'error'}"
                    stream_errors.append(str(err_msg))
                elif isinstance(res_val, str):
                    result_text = res_val
            elif ev_type == "error":
                err_msg = ev.get("error") or ev.get("message") or json.dumps(ev, ensure_ascii=False)
                stream_errors.append(str(err_msg))
            elif ev_type == "rate_limit_event":
                info = ev.get("rate_limit_info")
                status = info.get("status") if isinstance(info, dict) else None
                if not (isinstance(status, str) and status.startswith("allowed")):
                    stream_errors.append(f"rate_limit_event status={status}")
            elif ev_type == "system" and ev.get("subtype") == "thinking_tokens":
                thinking_estimate += _to_int_or_none(ev.get("estimated_tokens_delta")) or 0

        # 被墙钟结束的进程没有结果事件，assistant 消息里只有最后一小段的用量；
        # 改用命令行每次请求的思考 token 估计值之和（11-27 实测和撞上限的次数对得上）
        if not saw_result_usage and thinking_estimate > ((usage or {}).get("output_tokens") or 0):
            usage = {**(usage or {}), "output_tokens": thinking_estimate}

        if assistant_texts:
            final_text = "\n".join(assistant_texts)
        elif result_text is not None:
            final_text = result_text
        else:
            final_text = "".join(delta_texts)

        for line in non_json_lines:
            if detect_quota_error(line) is not None or not events:
                stream_errors.append(line)

        return final_text, usage, tool_calls, session_id, stream_errors


def parse_editor_spec(spec: str) -> tuple[str, str, str | None]:
    """解析编辑器规格字符串，如 agy:gemini-4-neon-xhigh 或 codex:gpt-6.2-astra:high。"""
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(f"Invalid editor spec (expected '<kind>:<model>[:<effort>]'): {spec!r}")

    parts = spec.split(":")
    kind = parts[0].strip().lower()

    if kind == "agy":
        model = spec.split(":", 1)[1].strip()
        if not model:
            raise ValueError(f"Missing model in agy editor spec: {spec!r}")
        return kind, model, None

    if kind in ("codex", "claude"):
        if len(parts) == 2:
            model = parts[1].strip()
            effort = None
        elif len(parts) == 3:
            model = parts[1].strip()
            effort = parts[2].strip() or None
        else:
            raise ValueError(f"Invalid {kind} editor spec: {spec!r}")
        if not model:
            raise ValueError(f"Missing model in {kind} editor spec: {spec!r}")
        return kind, model, effort

    raise ValueError(f"Unsupported editor kind {kind!r} in spec {spec!r}")


def create_editor(
    spec: str,
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    log_dir: Path | str | None = None,
) -> BaseCLIEditor:
    """根据规格字符串实例化对应的命令行编辑器适配器。"""
    kind, model, effort = parse_editor_spec(spec)
    if kind == "agy":
        return AgyEditor(model=model, timeout=timeout, log_dir=log_dir)
    if kind == "codex":
        return CodexEditor(model=model, effort=effort, timeout=timeout, log_dir=log_dir)
    if kind == "claude":
        return ClaudeEditor(model=model, effort=effort, timeout=timeout, log_dir=log_dir)
    raise ValueError(f"Unsupported editor kind: {kind!r}")
