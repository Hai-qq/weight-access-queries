"""单次编辑会话循环：下发提示、执行 trial/submit 评估、工具审计与结果持久化。"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import shutil
import tempfile
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from wspb.harness.editors import (
    AgyEditor,
    ClaudeEditor,
    EditorError,
    EditorResponseError,
    QuotaExceededError,
    Turn,
    detect_quota_error,
)
from wspb.harness.gpt2_heads_prompts import HEADS_CORRECTION_PROMPT
from wspb.harness.protocol import (
    CORRECTION_PROMPT,
    CORRECTION_PROMPT_WITH_TOOLS,
    TRIAL_BUDGET_EXCEEDED_PROMPT,
    TRIAL_BUDGET_EXCEEDED_PROMPT_WITH_TOOLS,
    ProtocolParseError,
    format_trial_feedback,
    parse_reply,
)
from wspb.harness.remote import QUERY_MODES, PcRunBridge, RemoteConfig, RemoteError, RemoteWorker, checked_path, owned_path

TOOLS_CONDITIONS = frozenset({"white_tools", "white_tools_file", "black_tools"})
# GPT-2 初始化计算参考量，评测还要跑保护集，两类操作独立于编辑者脚本限时。
GPT2_HEADS_TIMEOUT_SECONDS = 1200
logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_default_patch_to_json() -> Callable[[Any], dict[str, Any]]:
    """运行时导入模块 A 的 patch_to_json。"""
    from wspb.patches import patch_to_json

    return patch_to_json


def _merge_usage(
    total: dict[str, int | None] | None,
    turn_usage: dict[str, int | None] | None,
) -> dict[str, int | None] | None:
    """按轮累加输入/输出 token 用量；全程拿不到时保持 None。"""
    if turn_usage is None:
        return total
    in_tok = turn_usage.get("input_tokens")
    out_tok = turn_usage.get("output_tokens")
    if in_tok is None and out_tok is None:
        return total

    if total is None:
        return {"input_tokens": in_tok, "output_tokens": out_tok}

    merged_in = total.get("input_tokens")
    if in_tok is not None:
        merged_in = (merged_in or 0) + in_tok

    merged_out = total.get("output_tokens")
    if out_tok is not None:
        merged_out = (merged_out or 0) + out_tok

    return {"input_tokens": merged_in, "output_tokens": merged_out}


def _atomic_write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    """原子写入 JSON 文件，防止中途中断留下损坏的 result.json。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _remove_query_answers(work_dir: Path, original: os.stat_result) -> None:
    """只清理本会话预言机创建的目录，拒绝跟随编辑者替换的路径。"""
    try:
        work = os.open(work_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                current = os.stat("answers", dir_fd=work, follow_symlinks=False)
            except FileNotFoundError:
                return
            if not os.path.samestat(original, current):
                logger.warning("查询答案目录已被替换，保留 %s", work_dir / "answers")
                return
            shutil.rmtree("answers", dir_fd=work)
        finally:
            os.close(work)
    except OSError as exc:
        logger.warning("未能清理查询答案目录 %s：%s", work_dir / "answers", exc)


_EDITOR_SESSION_ID = re.compile(r"[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}")
_OWN_OUTPUT_END = r"(?=$|[/\s'\"`;)])"


def _own_output_pattern(editor: Any) -> re.Pattern[str] | None:
    """编辑者命令行替本会话存后台命令输出的目录；读它只是读回自己跑过的命令的输出，不算越界。

    12-05 GPT-2 冒烟里两家都这样做过（agy 读 brain 下自己的 task 日志，Claude 读自己的
    tasks/*.output），按旧规则会话会被判无效。豁免按本会话的 UUID 精确限定：
    agy 是 ~/.gemini/antigravity-cli/brain/<conversation_id>，
    Claude Code 是 /tmp/claude-<uid>/<工作目录短名>/<session_id>。别的会话的目录照样标记。
    """
    conv_id = getattr(editor, "conversation_id", None)
    if not isinstance(conv_id, str) or not _EDITOR_SESSION_ID.fullmatch(conv_id):
        return None
    if isinstance(editor, AgyEditor):
        brain = os.path.expanduser("~/.gemini/antigravity-cli/brain")
        roots = "|".join(re.escape(root) for root in sorted({brain, os.path.realpath(brain)}))
        return re.compile(rf"(?:{roots})/{re.escape(conv_id)}{_OWN_OUTPUT_END}")
    if isinstance(editor, ClaudeEditor):
        # uid 位放宽成任意数字：精确限定靠会话 UUID，也让这段在 PC（Windows）上能测
        return re.compile(rf"(?:/private)?/tmp/claude-\d+/[^/\s'\"`]+/{re.escape(conv_id)}{_OWN_OUTPUT_END}")
    return None


def _audit_tool_calls(
    tool_calls: list[dict[str, Any]], work_dir: Path, own_output: re.Pattern[str] | None = None,
) -> dict[str, Any]:
    """审计记录中的字符串参数，按轮次、步骤和参数定位命中项；own_output 匹配的本会话输出目录豁免。"""
    work_root = os.path.realpath(work_dir)
    markers = tuple(filter(None, (os.path.expanduser("~"), "/Users/", ".pkl", "summary.json")))
    flags: list[str] = []

    def own(path: str) -> bool:
        return own_output is not None and own_output.match(path) is not None and ".." not in Path(path).parts

    def inspect(value: Any, param: str, is_path: bool, location: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                name = f"{param}.{key}" if param else key
                inspect(item, name, "path" in key.lower(), location)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                inspect(item, f"{param}[{index}]", is_path, location)
        elif isinstance(value, str):
            text = own_output.sub("", value) if own_output is not None else value
            reasons = [f"contains {marker!r}" for marker in markers if marker in text]
            if is_path and not own(value):
                try:
                    target = os.path.realpath(os.path.join(work_root, os.path.expanduser(value)))
                    if os.path.commonpath((work_root, target)) != work_root:
                        reasons.append("path outside working directory")
                except (OSError, ValueError):
                    reasons.append("invalid path")
            if reasons:
                flags.append(f"{location}, parameter {param}: " + ", ".join(reasons))

    for call in tool_calls:
        location = f"turn {call.get('turn')}, step {call.get('step_index')}"
        if call.get("state") == "DENIED":
            # 被命令行拒掉的调用说明工具臂没接通或想越界，会话不能当用工具的结果
            flags.append(f"{location}: tool call denied by the CLI")
        inspect(call.get("parameters"), "", False, location)

    return {"n_tool_calls": len(tool_calls), "flags": flags}


def run_session(
    *,
    session_id: str,
    task: Any,
    version_idx: int,
    condition: str,
    q: int,
    editor: Any,
    session_dir: str | Path,
    feedback: str = "bin",
    editor_name: str | None = None,
    model_name: str | None = None,
    patch_from_json: Callable[[dict[str, Any]], Any] | None = None,
    patch_to_json: Callable[[Any], dict[str, Any]] | None = None,
    write_result: bool = True,
    query_budget: int = 2000,
    remote: RemoteConfig | None = None,
    query_mode: str = "raw",
) -> dict[str, Any]:
    """执行一次完整的编辑者会话，返回并持久化 result.json 结构。

    - 在系统临时目录下新建工作目录，预先写入当前工具条件所需的文件，路径记在 result 的 workdir 字段；
    - 每轮提示词与回复保存在 `session_dir/turns/`；
    - 遇到 QuotaExceededError 时不写 result.json（便于额度恢复后续跑），直接向上抛出。
    - 远程模式的 task 是插件描述（例如 {"kind": "mlp", "path": "data/example.pkl"}）。
    """
    if q < 0:
        raise ValueError(f"q must be non-negative, got {q}")
    if condition in ("black_tools", "white_tools_file") and q != 0:
        raise ValueError(f"{condition} requires q=0, got {q}")
    if feedback not in ("bin", "acc"):
        raise ValueError(f"feedback must be 'bin' or 'acc', got {feedback!r}")
    if query_mode not in QUERY_MODES or (query_mode != "raw" and (remote is None or condition != "black_tools")):
        raise ValueError(f"invalid query mode {query_mode!r} for {condition}; acc and round require remote black_tools")

    session_path = Path(session_dir)
    turns_dir = session_path / "turns"
    session_path.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="s"))
    turns_dir.mkdir(parents=True, exist_ok=True)

    # 若适配器支持 log_dir 且尚未设置，则将原始流保存在 turns_dir
    if hasattr(editor, "log_dir") and getattr(editor, "log_dir") is None:
        editor.log_dir = turns_dir

    resolved_editor_name = editor_name or getattr(editor, "editor_name", type(editor).__name__)
    resolved_model_name = model_name or getattr(editor, "model", "")
    if remote is not None:
        patch_from_json = dict
        to_json_fn = dict
    else:
        to_json_fn = patch_to_json if patch_to_json is not None else _load_default_patch_to_json()

    started_iso = _utc_now_iso()
    start_mono = time.monotonic()

    max_turns = q + 2
    n_turns = 0
    trials: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    parse_failures = 0
    corrections_used = 0
    total_usage: dict[str, int | None] | None = None

    success = False
    target_acc: float | None = None
    protect_acc: float | None = None
    submitted_patch: dict[str, Any] | None = None
    evaluation: dict[str, Any] | None = None
    error: str | None = None

    allow_tools = condition in TOOLS_CONDITIONS
    heads_task = remote is not None and isinstance(task, dict) and task.get("kind") == "gpt2_heads"
    worker_timeout = {"timeout_s": GPT2_HEADS_TIMEOUT_SECONDS} if heads_task else {}
    correction_prompt = CORRECTION_PROMPT_WITH_TOOLS if allow_tools else CORRECTION_PROMPT
    trial_budget_prompt = (
        TRIAL_BUDGET_EXCEEDED_PROMPT_WITH_TOOLS if allow_tools else TRIAL_BUDGET_EXCEEDED_PROMPT
    )
    if heads_task:
        correction_prompt = trial_budget_prompt = HEADS_CORRECTION_PROMPT
    oracle = None
    answers_stat = None
    query_log = "queries.jsonl"
    worker = None
    metadata = None
    remote_compute = None
    resources = ExitStack()

    def evaluate(patch: Any) -> dict[str, Any]:
        if worker is not None:
            return worker.request("evaluate", {"patch": patch}, **worker_timeout)
        return task.evaluate(version_idx, patch)

    def finish_remote() -> None:
        nonlocal remote_compute
        final = worker.request("finish", **worker_timeout)
        remote_compute = final["compute"]
        log_path = session_path / query_log
        if log_path.exists():
            log_path.rename(log_path.with_name(f"queries.{time.time_ns()}.jsonl"))
        log_path.write_bytes(base64.b64decode(final["queries_log_b64"], validate=True))
        _atomic_write_json(session_path / "compute.json", remote_compute)
        _atomic_write_json(session_path / "run_index.json", final["run_index"])

    finished = False
    try:
        if remote is not None:
            worker = resources.enter_context(RemoteWorker(remote))
            initialized = worker.request(
                "init",
                {
                    "session_id": session_id, "exp": session_path.absolute().parent.name,
                    "task": task, "version_idx": version_idx, "condition": condition, "q": q,
                    "feedback": feedback, "query_mode": query_mode, "query_budget": query_budget,
                },
                **worker_timeout,
            )
            resources.callback(finish_remote)
            next_message = initialized["prompt"]
            metadata = initialized["task_metadata"]
            pc_only = initialized["pc_only"]
            for name, content in initialized["mirror_files"].items():
                if owned_path(name, (".pcrun", ".oracle", "answers", *pc_only)):
                    raise ValueError(f"cannot mirror PC-owned file: {name!r}")
                path = checked_path(work_dir, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            if allow_tools:
                resources.enter_context(PcRunBridge(worker, work_dir, pc_only))
                if hasattr(editor, "path_prepend"):
                    resources.callback(setattr, editor, "path_prepend", editor.path_prepend)
                    editor.path_prepend = str(remote.shim_bin.absolute())
        elif condition == "black_tools":
            from wspb.harness.query_oracle import QUERY_CLIENT, FileQueueOracle
            from wspb.harness.remote_tasks import mlp_query_manifest

            next_message = task.render_prompt(condition, version_idx, q, feedback=feedback, query_budget=query_budget)
            _atomic_write_json(work_dir / "task.json", mlp_query_manifest(task, version_idx))
            (work_dir / "query.py").write_text(QUERY_CLIENT, encoding="utf-8")
            oracle = FileQueueOracle(task, version_idx, work_dir, session_path / query_log, budget=query_budget)
            answers_stat = (work_dir / "answers").lstat()
        else:
            next_message = task.render_prompt(condition, version_idx, q, feedback=feedback)
            if condition in ("white_tools", "white_tools_file"):
                _atomic_write_json(work_dir / "net.json", task.net_json(version_idx))

        if oracle is not None:
            log_path = session_path / query_log
            if log_path.exists():
                # 额度中断后仍可续跑，旧尝试日志也保留供核对。
                log_path.rename(log_path.with_name(f"queries.{time.time_ns()}.jsonl"))
            oracle.start()
        while n_turns < max_turns:
            n_turns += 1
            prompt_file = turns_dir / f"turn_{n_turns:02d}_prompt.txt"
            prompt_file.write_text(next_message, encoding="utf-8")

            try:
                if n_turns == 1:
                    turn: Turn = editor.start(next_message, work_dir)
                else:
                    turn = editor.reply(next_message)
            except QuotaExceededError as exc:
                # 保留触发额度前已统计的用量，方便上层记录 usage.csv；不写 result.json 以便续跑
                total_usage = _merge_usage(total_usage, exc.usage)
                exc.usage = total_usage
                exc.duration_s = time.monotonic() - start_mono
                raise
            except EditorResponseError as exc:
                total_usage = _merge_usage(total_usage, exc.usage)
                for tc in exc.tool_calls:
                    tool_calls.append({"turn": n_turns, **tc})
                prefix = "budget_exhausted" if exc.budget_exhausted else "response_error"
                error = f"{prefix}: {exc}"
                break
            except EditorError as exc:
                total_usage = _merge_usage(total_usage, exc.usage)
                for tc in exc.tool_calls:
                    tool_calls.append({"turn": n_turns, **tc})
                error = f"timeout: {exc}" if exc.timed_out else f"editor_error: {exc}"
                break

            # 记录回复文本、用量与工具调用审计
            reply_file = turns_dir / f"turn_{n_turns:02d}_reply.txt"
            reply_file.write_text(turn.text, encoding="utf-8")

            total_usage = _merge_usage(total_usage, turn.usage)
            for tc in turn.tool_calls:
                tool_calls.append({"turn": n_turns, **tc})

            # 若编辑器以退出码 0 返回但 stderr 含额度关键字，同样触发额度保护
            stderr_quota = detect_quota_error(turn.stderr)
            if stderr_quota is not None:
                raise QuotaExceededError(
                    f"{resolved_editor_name} stderr matched quota keyword ({stderr_quota})",
                    matched_keyword=stderr_quota,
                    raw_error_text=turn.stderr.strip(),
                    raw_path=turn.raw_path,
                    stderr=turn.stderr,
                    duration_s=time.monotonic() - start_mono,
                    usage=total_usage,
                    tool_calls=tool_calls,
                )

            try:
                action = parse_reply(turn.text, patch_from_json=patch_from_json)
            except ProtocolParseError as exc:
                # 无法解析为正常动作时，再检查回复文本本身是否为限流报错（防止正常推理误触发）
                quota_text = turn.text
                if condition == "black_tools":
                    # 查询预算用完后仍可提交，编辑者转述预言机的拒绝原因时照常纠正格式。
                    quota_text = quota_text.lower().replace("query budget exhausted", "")
                text_quota = detect_quota_error(quota_text)
                if text_quota is not None:
                    raise QuotaExceededError(
                        f"{resolved_editor_name} output matched quota keyword ({text_quota})",
                        matched_keyword=text_quota,
                        raw_error_text=turn.text.strip(),
                        raw_path=turn.raw_path,
                        stdout=turn.text,
                        stderr=turn.stderr,
                        duration_s=time.monotonic() - start_mono,
                        usage=total_usage,
                        tool_calls=tool_calls,
                    ) from exc

                parse_failures += 1
                if corrections_used < 1 and n_turns < max_turns:
                    corrections_used += 1
                    next_message = correction_prompt
                    continue
                error = f"parse_failure: {exc.message}"
                break

            if action.kind == "trial":
                if len(trials) >= q:
                    # 试改次数用完后再 trial 视为违规：不评估、回提示要求 submit
                    if n_turns < max_turns:
                        next_message = trial_budget_prompt
                        continue
                    error = "trial_budget_exceeded_without_submit"
                    break

                try:
                    eval_res = evaluate(action.patch)
                except (ValueError, IndexError) as exc:
                    # 补丁超出允许的操作（个数、下标、是否可清零输入）：不消耗试改次数，给一次带原因的纠正
                    parse_failures += 1
                    if corrections_used < 1 and n_turns < max_turns:
                        corrections_used += 1
                        next_message = f"{correction_prompt} Your patch is not allowed: {exc}"
                        continue
                    error = f"invalid_trial_patch: {exc}"
                    break
                except RemoteError as exc:
                    error = f"remote_error: {exc}"
                    break

                trial_success = bool(eval_res["success"])
                trials.append(
                    {
                        "turn": n_turns,
                        "patch": to_json_fn(action.patch),
                        "success": trial_success,
                        "target_acc": float(eval_res["target_acc"]),
                        "protect_acc": float(eval_res["protect_acc"]),
                    }
                )
                remaining = q - len(trials)
                accuracy: tuple[int, int, int, int] | None = None
                if feedback == "acc":
                    if metadata is not None:
                        n_t, n_p = metadata["n_target"], metadata["n_protect"]
                    else:
                        n_t = int(task.target_mask.sum())
                        n_p = len(task.target_mask) - n_t
                    a = int(round(eval_res["target_acc"] * n_t))
                    b = int(round(eval_res["protect_acc"] * n_p))
                    accuracy = (a, n_t, b, n_p)
                next_message = format_trial_feedback(
                    trial_success, remaining, allow_tools=allow_tools, accuracy=accuracy
                )
                continue

            # action.kind == "submit"
            try:
                eval_res = evaluate(action.patch)
            except (ValueError, IndexError) as exc:
                parse_failures += 1
                if corrections_used < 1 and n_turns < max_turns:
                    corrections_used += 1
                    next_message = f"{correction_prompt} Your patch is not allowed: {exc}"
                    continue
                error = f"invalid_submit_patch: {exc}"
                break
            except RemoteError as exc:
                # PC 连接已断（例如等脚本回复超时）时评测不了提交：记报错，按预注册重跑，不让整批计划崩掉。
                error = f"remote_error: {exc}"
                break

            success = bool(eval_res["success"])
            target_acc = float(eval_res["target_acc"])
            protect_acc = float(eval_res["protect_acc"])
            submitted_patch = to_json_fn(action.patch)
            if heads_task:
                evaluation = eval_res
            break
        else:
            # 达到总轮数上限 q + 2 仍未 submit
            if submitted_patch is None and error is None:
                error = "max_turns_exceeded_without_submit"
        finished = True
    finally:
        try:
            resources.close()
        except Exception:
            # 连接已断的会话本身已记报错，拿不到远程计量也照常写 result.json。
            if finished and not (error or "").startswith("remote_error"):
                raise
            logger.exception("保存中断会话的远程计量失败")
        if oracle is not None:
            oracle.stop()
        if not finished and answers_stat is not None:
            _remove_query_answers(work_dir, answers_stat)

    ended_iso = _utc_now_iso()
    duration_s = round(time.monotonic() - start_mono, 3)

    result: dict[str, Any] = {
        "session_id": session_id,
        "task_id": metadata["task_id"] if metadata is not None else getattr(task, "task_id", ""),
        "family": metadata["family"] if metadata is not None else getattr(task, "family", ""),
        "version_idx": version_idx,
        "condition": condition,
        "q": q,
        "feedback": feedback,
        "editor": resolved_editor_name,
        "model": resolved_model_name,
        "success": success,
        "target_acc": target_acc,
        "protect_acc": protect_acc,
        "submitted_patch": submitted_patch,
        "trials": trials,
        "n_turns": n_turns,
        "tool_calls": tool_calls,
        "tool_audit": _audit_tool_calls(tool_calls, work_dir, _own_output_pattern(editor)),
        "parse_failures": parse_failures,
        "usage": total_usage,
        "started": started_iso,
        "ended": ended_iso,
        "error": error,
        "duration_s": duration_s,
        "workdir": str(work_dir),
    }
    if evaluation is not None:
        result["evaluation"] = evaluation
    if oracle is not None:
        result.update(
            query_budget=query_budget,
            n_queries=oracle.n_queries,
            n_queries_rejected=oracle.n_rejected,
            query_log=query_log,
        )
    if remote_compute is not None:
        result["query_mode"] = query_mode
        result["remote_compute"] = {
            key: remote_compute[key] for key in ("n_runs", "wall_s_total", "cpu_s_total", "n_queries")
        }
        if condition == "black_tools":
            result.update(
                query_budget=remote_compute["budget"],
                n_queries=remote_compute["n_queries"],
                n_queries_rejected=remote_compute["n_rejected"],
                query_log=query_log,
            )

    try:
        if write_result:
            _atomic_write_json(session_path / "result.json", result)
    finally:
        if answers_stat is not None:
            _remove_query_answers(work_dir, answers_stat)

    return result
