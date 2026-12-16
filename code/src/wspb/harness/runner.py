"""批量会话运行器：JSONL 计划解析、并发调度、断点续跑、额度熔断与用量记账。"""

from __future__ import annotations

import csv
import json
import logging
import os
import shlex
import subprocess
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from wspb.harness.editors import (
    AgyEditor,
    DEFAULT_TIMEOUT_SECONDS,
    LOCALTOOL_WORKER_ENV_KEY,
    LOCALTOOL_WORKER_ENV_VALUE,
    ClaudeEditor,
    QuotaExceededError,
    create_editor,
    parse_editor_spec,
)
from wspb.harness.remote import QUERY_MODES, RemoteConfig, RemoteError, RemoteWorker, relative_parts
from wspb.harness.session import TOOLS_CONDITIONS, _atomic_write_json, run_session

DEFAULT_TOOLS_PYTHON_BIN = Path("/private/tmp/pyenv-sci/bin")
TOOLS_EXTRA_ENV = {"PIP_REQUIRE_VIRTUALENV": "1"}
TOOLS_PYTHON_REBUILD = (
    "UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv venv /private/tmp/pyenv-sci --python 3.12 && "
    "UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv pip install --python /private/tmp/pyenv-sci/bin/python numpy scipy"
)
logger = logging.getLogger(__name__)

REQUIRED_PLAN_KEYS = ("session_id", "task_path", "version_idx", "condition", "q", "editor")
USAGE_CSV_HEADER = (
    "timestamp",
    "editor",
    "model",
    "input_tokens",
    "output_tokens",
    "duration_s",
    "success",
)


@dataclass(frozen=True)
class SessionPlanItem:
    """计划文件（JSONL）中的单条会话配置。"""

    session_id: str
    task_path: str
    version_idx: int
    condition: str
    q: int
    editor: str
    feedback: str = "bin"
    query_budget: int = 2000
    query_mode: str = "raw"


@dataclass
class RunSummary:
    """批量运行结束后的汇总统计。"""

    total: int = 0
    skipped: int = 0
    completed: int = 0
    succeeded: int = 0
    failed: int = 0
    not_started_due_to_quota: int = 0
    stopped_quota: bool = False
    quota_file: Path | None = None
    results: list[dict[str, Any]] = field(default_factory=list)


class ToolsPythonError(RuntimeError):
    """工具条件的 Python 环境不可用。"""


def check_tools_python(
    items: list[SessionPlanItem], tools_python_bin: str | Path, *,
    remote: RemoteConfig | None = None, dry_run: bool = False, plan_path: Path | None = None,
) -> None:
    """计划包含工具条件时，检查指定 Python 能导入所需的包。"""
    conditions = TOOLS_CONDITIONS.intersection(item.condition for item in items)
    if remote is not None:
        _check_remote_python(items, remote, bool(conditions), dry_run, plan_path)
        return
    if any(_remote_task_kind(item.task_path) == "gpt2_heads" for item in items):
        raise ValueError("gpt2_heads tasks require --remote")
    if not conditions:
        return
    python = Path(tools_python_bin).absolute() / "python3"
    try:
        subprocess.run(
            [str(python), "-c", "import numpy, scipy"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else None
        label = "/".join(sorted(conditions))
        raise ToolsPythonError(
            f"{label} Python check failed for {python}: {detail.strip() if detail else exc}\n"
            f"To rebuild the default environment:\n{TOOLS_PYTHON_REBUILD}"
        ) from exc


def _check_remote_python(
    items: list[SessionPlanItem], remote: RemoteConfig, needs_shim: bool, dry_run: bool, plan_path: Path | None,
) -> None:
    if needs_shim and remote.transport == "ssh":
        try:
            for program in (remote.shim_bin / "python", remote.shim_bin / "python3"):
                if not program.is_file() or not os.access(program, os.X_OK):
                    raise FileNotFoundError(program)
            subprocess.run(
                [
                    str(remote.shim_python), "-I", "-B", "-c",
                    "import importlib.util, sys; sys.exit(importlib.util.find_spec('numpy') is not None)",
                ],
                check=True, capture_output=True, text=True, timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ToolsPythonError(
                f"PC shim Python check failed for {remote.shim_python}: {exc}\n"
                "Build the empty shim environment with sh scripts/make_pcshim.sh."
            ) from exc
    if items and not dry_run:
        item = items[0]
        try:
            spec = _remote_task_spec(item.task_path, plan_path, remote)
            heads_task = spec["kind"] == "gpt2_heads"
            with RemoteWorker(remote) as worker:
                worker.request("init", {
                    "session_id": uuid4().hex, "exp": "_preflight",
                    "task": spec, "version_idx": item.version_idx,
                    "condition": item.condition if heads_task else "black", "query_mode": "raw",
                    **({"preflight": True} if heads_task else {}),
                })
                worker.request("finish")
        except (OSError, ValueError, IndexError, RemoteError) as exc:
            raise ToolsPythonError(f"PC worker preflight failed: {exc}") from exc


def _tools_editor_error(item: SessionPlanItem) -> str | None:
    """工具条件只允许 agy 和 claude，返回可写入日志的错误。"""
    kind = item.editor.partition(":")[0].strip().lower()
    if item.condition in TOOLS_CONDITIONS and kind not in ("agy", "claude"):
        return f"{item.session_id}: {item.condition} requires an agy or claude editor, got {item.editor!r}"
    return None


def _tools_python_read_paths(tools_python_bin: str | Path) -> list[str]:
    """工具 Python 的解释器装在 home 下时，返回 Claude 沙箱里要放开读取的目录。"""
    bin_dir = Path(tools_python_bin).absolute()
    home = Path.home().resolve()
    candidates = [Path(os.path.realpath(bin_dir / "python3")).parent.parent]
    # venv 启动时还会按 pyvenv.cfg 的 home 去找解释器，这个路径可能是另一个别名
    cfg = bin_dir.parent / "pyvenv.cfg"
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "home" and value.strip():
                candidates.append(Path(value.strip()).parent)
    paths: list[str] = []
    for candidate in candidates:
        if not candidate.is_relative_to(home) or str(candidate) in paths:
            continue
        if len(candidate.relative_to(home).parts) < 2:
            # 比如解释器在 ~/bin 或 ~/.local/bin：放开它的上一层就放开了 home 或大半个 home
            raise ValueError(
                f"tools Python interpreter dir {candidate} is too close to home to open in the Claude sandbox; "
                "use an interpreter installed deeper under home (e.g. uv's python dir) or outside home"
            )
        paths.append(str(candidate))
    return paths


def _create_tools_editor(
    kind: str,
    model: str,
    effort: str | None,
    *,
    timeout: int,
    tools_python_bin: str | Path,
    log_dir: Path | None = None,
    remote: RemoteConfig | None = None,
) -> AgyEditor | ClaudeEditor:
    path_prepend = str(Path(tools_python_bin if remote is None else remote.shim_bin).absolute())
    if kind == "claude":
        return ClaudeEditor(
            model,
            effort,
            allow_tools=True,
            timeout=timeout,
            log_dir=log_dir,
            path_prepend=path_prepend,
            extra_env=TOOLS_EXTRA_ENV,
            sandbox_allow_read=_tools_python_read_paths(
                tools_python_bin if remote is None else remote.shim_python.parent,
            ),
        )
    return AgyEditor(
        model,
        timeout=timeout,
        log_dir=log_dir,
        path_prepend=path_prepend,
        extra_env=TOOLS_EXTRA_ENV,
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_crash_result(
    session_dir: Path, item: SessionPlanItem, *, editor: str, model: str, exc: BaseException, duration_s: float,
    plan_path: Path | None = None,
) -> dict[str, Any]:
    """会话里 harness 自己抛出意外异常时，写一份报错的 result.json，让计划接着跑、按「报错重跑一次」处理。

    已有 result.json（会话写完结果后才出错）时不覆盖，原样读回。
    """
    path = Path(session_dir) / "result.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    query_budget = item.query_budget
    if _remote_task_kind(item.task_path) == "gpt2_heads":
        try:
            query_budget = _gpt2_heads_query_budget(item.task_path, plan_path)
        except (OSError, ValueError):
            # 任务文件被移走或改坏时，仍用加载计划时已核对的预算记录原始异常。
            logger.exception("读取 GPT-2 报错会话的任务预算失败：%s", item.task_path)
    result: dict[str, Any] = {
        "session_id": item.session_id, "task_id": "", "family": "", "version_idx": item.version_idx,
        "condition": item.condition, "q": item.q, "feedback": item.feedback, "editor": editor, "model": model,
        "success": False, "target_acc": None, "protect_acc": None, "submitted_patch": None, "trials": [],
        "n_turns": None, "tool_calls": [], "tool_audit": None, "parse_failures": 0, "usage": None,
        "started": None, "ended": _utc_now_iso(),
        "error": f"harness_error: {type(exc).__name__}: {exc}",
        "duration_s": round(duration_s, 3), "workdir": None,
        "query_budget": query_budget, "query_mode": item.query_mode, "n_queries": None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(path, result)
    return result


def load_plan(plan_path: str | Path) -> list[SessionPlanItem]:
    """读取并校验 JSONL 计划文件。"""
    path = Path(plan_path)
    items: list[SessionPlanItem] = []
    seen_ids: set[str] = set()

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_no}")

        missing = [k for k in REQUIRED_PLAN_KEYS if k not in obj]
        if missing:
            raise ValueError(f"Missing keys {missing} at {path}:{line_no}")

        sid = str(obj["session_id"]).strip()
        if not sid:
            raise ValueError(f"Empty session_id at {path}:{line_no}")
        if sid in seen_ids:
            raise ValueError(f"Duplicate session_id {sid!r} at {path}:{line_no}")
        seen_ids.add(sid)

        raw_feedback = obj.get("feedback", "bin")
        if not isinstance(raw_feedback, str) or raw_feedback not in ("bin", "acc"):
            raise ValueError(
                f"Invalid feedback {raw_feedback!r} at {path}:{line_no} (expected 'bin' or 'acc')"
            )

        condition = str(obj["condition"])
        q = int(obj["q"])
        task_path = str(obj["task_path"])
        heads_task = _remote_task_kind(task_path) == "gpt2_heads"
        if heads_task:
            version = obj["version_idx"]
            if type(version) is not int or version < 0:
                raise ValueError(f"gpt2_heads requires a non-negative integer version_idx at {path}:{line_no}")
            if condition not in ("black_tools", "white_tools") or type(obj["q"]) is not int or q != 0:
                raise ValueError(f"gpt2_heads requires black_tools or white_tools and q=0 at {path}:{line_no}")
            if obj.get("query_mode", "raw") != "raw":
                raise ValueError(f"gpt2_heads requires query_mode=raw at {path}:{line_no}")
        if condition in ("black_tools", "white_tools_file") and q != 0:
            raise ValueError(f"{condition} requires q=0 at {path}:{line_no}, got {q}")
        query_budget = obj.get("query_budget", 2000)
        if "query_budget" in obj and not heads_task and condition != "black_tools":
            raise ValueError(f"query_budget is only allowed for black_tools at {path}:{line_no}")
        if type(query_budget) is not int or query_budget < 1:
            raise ValueError(f"query_budget must be a positive integer at {path}:{line_no}, got {query_budget!r}")
        if heads_task:
            task_budget = _gpt2_heads_query_budget(task_path, path)
            if "query_budget" in obj and query_budget != task_budget:
                raise ValueError(f"query_budget at {path}:{line_no} must match the task JSON ({task_budget})")
            query_budget = task_budget
        query_mode = obj.get("query_mode", "raw")
        if query_mode not in QUERY_MODES or (condition != "black_tools" and query_mode != "raw"):
            raise ValueError(f"Invalid query_mode {query_mode!r} for {condition} at {path}:{line_no}")

        items.append(
            SessionPlanItem(
                session_id=sid,
                task_path=task_path,
                version_idx=int(obj["version_idx"]),
                condition=condition,
                q=q,
                editor=str(obj["editor"]),
                feedback=raw_feedback,
                query_budget=query_budget,
                query_mode=query_mode,
            )
        )

    return items


def _load_default_task_loader() -> Callable[[str | Path], Any]:
    """运行时导入模块 A 的 load_task。"""
    from wspb.tasks import load_task

    return load_task


def _resolve_task_path(task_path: str, plan_path: Path | None) -> Path:
    candidate = Path(task_path)
    if candidate.is_absolute() or candidate.exists() or plan_path is None:
        return candidate
    alt = plan_path.parent / candidate
    return alt if alt.exists() else candidate


def _remote_task_kind(path: str) -> str:
    candidate = Path(path)
    if (
        candidate.suffix.casefold() == ".json"
        and candidate.parent.name.casefold() == "gpt2_heads"
        and candidate.parent.parent.name.casefold() == "data"
    ):
        return "gpt2_heads"
    return "mlp"


def _gpt2_heads_query_budget(task_path: str, plan_path: Path | None) -> int:
    path = _resolve_task_path(task_path, plan_path)
    if not path.is_absolute() and not path.is_file():
        path = Path(__file__).resolve().parents[3] / path
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("kind") != "gpt2_heads":
        raise ValueError(f"expected a task JSON with kind=gpt2_heads at {path}")
    budget = spec.get("query_budget")
    if type(budget) is not int or budget < 1:
        raise ValueError(f"query_budget must be a positive integer in the task JSON at {path}")
    return budget


def _remote_task_spec(raw_path: str, plan_path: Path | None, remote: RemoteConfig) -> dict[str, str]:
    candidate = _resolve_task_path(raw_path, plan_path)
    if candidate.is_absolute() or candidate != Path(raw_path):
        project_root = Path(remote.project_root) if remote.transport == "local" else Path(__file__).resolve().parents[3]
        candidate = candidate.resolve().relative_to(project_root.resolve())
    path = candidate.as_posix()
    relative_parts(path)
    return {"kind": _remote_task_kind(path), "path": path}


def append_usage_csv(
    csv_path: Path,
    *,
    timestamp: str,
    editor: str,
    model: str,
    usage: dict[str, int | None] | None,
    duration_s: float,
    success: bool,
    lock: threading.Lock,
) -> None:
    """线程安全地向 runs/usage.csv 追加一条会话用量记录。"""
    in_tok = "" if (usage is None or usage.get("input_tokens") is None) else str(usage["input_tokens"])
    out_tok = "" if (usage is None or usage.get("output_tokens") is None) else str(usage["output_tokens"])

    with lock:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        need_header = (not csv_path.exists()) or csv_path.stat().st_size == 0
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if need_header:
                writer.writerow(USAGE_CSV_HEADER)
            writer.writerow(
                [
                    timestamp,
                    editor,
                    model,
                    in_tok,
                    out_tok,
                    f"{duration_s:.3f}",
                    "true" if success else "false",
                ]
            )


def _write_stopped_quota(
    quota_file: Path,
    *,
    session_id: str,
    editor_spec: str,
    matched_keyword: str,
    raw_error_text: str,
) -> None:
    """写出 STOPPED_QUOTA.txt，包含触发会话、命中关键字与原始报错文本。"""
    quota_file.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f"timestamp: {_utc_now_iso()}\n"
        f"session_id: {session_id}\n"
        f"editor: {editor_spec}\n"
        f"matched_keyword: {matched_keyword}\n"
        "\n--- raw_error ---\n"
        f"{raw_error_text}\n"
    )
    quota_file.write_text(content, encoding="utf-8")


def format_dry_run_lines(
    items: list[SessionPlanItem],
    *,
    exp: str,
    runs_dir: str | Path = "runs",
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    tools_python_bin: str | Path = DEFAULT_TOOLS_PYTHON_BIN,
    remote: RemoteConfig | None = None,
) -> list[str]:
    """生成 dry-run 输出行：列出每个待执行会话及对应命令行，不启动任何子进程。"""
    exp_dir = Path(runs_dir) / exp
    lines: list[str] = []

    for item in items:
        heads_task = _remote_task_kind(item.task_path) == "gpt2_heads"
        if heads_task and remote is None:
            raise ValueError(f"{item.session_id}: gpt2_heads tasks require --remote")
        if remote is None and item.query_mode != "raw":
            raise ValueError(f"{item.session_id}: {item.query_mode} queries require --remote")
        if error := _tools_editor_error(item):
            lines.append(f"[ERROR] {error}; skipped")
            continue
        session_dir = exp_dir / item.session_id
        result_file = session_dir / "result.json"
        if result_file.is_file():
            lines.append(f"[SKIP] {item.session_id} (already exists: {result_file})")
            continue

        if item.condition in TOOLS_CONDITIONS:
            kind, model, effort = parse_editor_spec(item.editor)
            editor = _create_tools_editor(
                kind, model, effort, timeout=timeout, tools_python_bin=tools_python_bin, remote=remote,
            )
        else:
            editor = create_editor(item.editor, timeout=timeout)
        argv = editor.build_start_argv("<PROMPT>")
        cmd_str = f"{LOCALTOOL_WORKER_ENV_KEY}={LOCALTOOL_WORKER_ENV_VALUE} " + shlex.join(argv)
        cwd = "<系统临时目录下的新空目录>"
        if item.condition in TOOLS_CONDITIONS:
            path_prefix = shlex.quote(str(Path(tools_python_bin if remote is None else remote.shim_bin).absolute()))
            extra_env = " ".join(f"{key}={shlex.quote(value)}" for key, value in TOOLS_EXTRA_ENV.items())
            cmd_str = f'PATH={path_prefix}:"$PATH" {extra_env} {cmd_str}'
            files = "task.json、query.py" if item.condition == "black_tools" else "net.json"
            if heads_task and item.condition == "white_tools":
                files = "task.json、protect_chunks.json"
            if remote is None or item.condition == "black_tools" or heads_task:
                cwd = f"<系统临时目录下含 {files} 的新目录>"
        remote_details = (
            f" | query_mode={item.query_mode} | worker={shlex.join(remote.worker_argv())}" if remote is not None else ""
        )
        lines.append(
            f"[RUN]  {item.session_id} | task={item.task_path} v={item.version_idx} "
            f"cond={item.condition} q={item.q} fb={item.feedback} | cwd={cwd} | cmd={cmd_str}{remote_details}"
        )

    return lines


def run_plan(
    plan_path: str | Path,
    *,
    exp: str,
    concurrency: int = 2,
    runs_dir: str | Path = "runs",
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    tools_python_bin: str | Path = DEFAULT_TOOLS_PYTHON_BIN,
    task_loader: Callable[[str | Path], Any] | None = None,
    editor_factory: Callable[[str, int, Path], Any] | None = None,
    patch_from_json: Callable[[dict[str, Any]], Any] | None = None,
    patch_to_json: Callable[[Any], dict[str, Any]] | None = None,
    remote: RemoteConfig | None = None,
) -> RunSummary:
    """按 JSONL 计划并发执行会话，支持断点续跑与额度熔断。"""
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

    plan_file = Path(plan_path)
    items = load_plan(plan_file)
    if remote is None:
        if any(item.query_mode != "raw" for item in items):
            raise ValueError("acc and round queries require --remote")
        check_tools_python(items, tools_python_bin)

    runs_root = Path(runs_dir)
    exp_dir = runs_root / exp
    exp_dir.mkdir(parents=True, exist_ok=True)
    usage_csv_path = runs_root / "usage.csv"
    quota_file_path = exp_dir / "STOPPED_QUOTA.txt"

    summary = RunSummary(total=len(items))
    pending: list[SessionPlanItem] = []

    # 跳过配置不兼容或已有 result.json 的条目
    for item in items:
        if error := _tools_editor_error(item):
            logger.error("%s", error)
            summary.skipped += 1
        elif (exp_dir / item.session_id / "result.json").is_file():
            summary.skipped += 1
        else:
            pending.append(item)

    if not pending:
        return summary

    if remote is not None:
        # 预检和正式会话使用相同的 PC 相对路径，本机无需打开权重任务文件。
        task_specs = {item.session_id: _remote_task_spec(item.task_path, plan_file, remote) for item in pending}
        check_tools_python(pending, tools_python_bin, remote=remote, plan_path=plan_file)
    else:
        load_task_fn = task_loader if task_loader is not None else _load_default_task_loader()
    task_cache: dict[Path, Any] = {}
    task_cache_lock = threading.Lock()
    usage_csv_lock = threading.Lock()
    quota_lock = threading.Lock()
    quota_event = threading.Event()

    def _get_task(raw_task_path: str) -> Any:
        resolved = _resolve_task_path(raw_task_path, plan_file)
        with task_cache_lock:
            if resolved not in task_cache:
                task_cache[resolved] = load_task_fn(resolved)
            return task_cache[resolved]

    def _run_one(item: SessionPlanItem) -> tuple[SessionPlanItem, dict[str, Any] | None, QuotaExceededError | None]:
        # 二次防护：若额度熔断已触发则直接放弃启动
        if quota_event.is_set():
            return item, None, None

        session_dir = exp_dir / item.session_id
        turns_dir = session_dir / "turns"
        task = task_specs[item.session_id] if remote is not None else _get_task(item.task_path)

        kind, model, effort = parse_editor_spec(item.editor)
        if editor_factory is not None:
            editor = editor_factory(item.editor, timeout, turns_dir)
        elif item.condition in TOOLS_CONDITIONS:
            editor = _create_tools_editor(
                kind,
                model,
                effort,
                timeout=timeout,
                tools_python_bin=tools_python_bin,
                log_dir=turns_dir,
                remote=remote,
            )
        else:
            editor = create_editor(item.editor, timeout=timeout, log_dir=turns_dir)

        t0 = time.monotonic()
        try:
            result = run_session(
                session_id=item.session_id,
                task=task,
                version_idx=item.version_idx,
                condition=item.condition,
                q=item.q,
                feedback=item.feedback,
                editor=editor,
                session_dir=session_dir,
                editor_name=kind,
                model_name=model,
                patch_from_json=patch_from_json,
                patch_to_json=patch_to_json,
                write_result=True,
                query_budget=item.query_budget,
                query_mode=item.query_mode,
                remote=remote,
            )
        except QuotaExceededError as exc:
            duration_s = exc.duration_s if exc.duration_s > 0 else (time.monotonic() - t0)
            # 触发熔断并立即写 STOPPED_QUOTA.txt（仅写首次触发的原文）
            with quota_lock:
                first_trigger = not quota_event.is_set()
                quota_event.set()
                if first_trigger:
                    _write_stopped_quota(
                        quota_file_path,
                        session_id=item.session_id,
                        editor_spec=item.editor,
                        matched_keyword=exc.matched_keyword,
                        raw_error_text=exc.raw_error_text,
                    )
            append_usage_csv(
                usage_csv_path,
                timestamp=_utc_now_iso(),
                editor=kind,
                model=model,
                usage=exc.usage,
                duration_s=duration_s,
                success=False,
                lock=usage_csv_lock,
            )
            return item, None, exc
        except Exception as exc:
            # 一个会话的意外异常不能拖垮整批计划（12-05 r=5 正式运行因此停过一次）。
            logger.exception("会话 %s 意外出错，记为报错", item.session_id)
            result = write_crash_result(
                session_dir, item, editor=kind, model=model, exc=exc, duration_s=time.monotonic() - t0,
                plan_path=plan_file,
            )

        append_usage_csv(
            usage_csv_path,
            timestamp=result["ended"],
            editor=result["editor"],
            model=result["model"],
            usage=result["usage"],
            duration_s=float(result.get("duration_s", time.monotonic() - t0)),
            success=bool(result["success"]),
            lock=usage_csv_lock,
        )
        return item, result, None

    # 采用受控派发：最多 concurrency 个在途任务，触发 quota_event 后不再派发新任务，等待在途任务自然结束或超时
    pending_iter = iter(pending)
    in_flight: dict[Future[tuple[SessionPlanItem, dict[str, Any] | None, QuotaExceededError | None]], SessionPlanItem] = {}
    dispatched_count = 0

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while True:
            while len(in_flight) < concurrency and not quota_event.is_set():
                try:
                    next_item = next(pending_iter)
                except StopIteration:
                    break
                fut = pool.submit(_run_one, next_item)
                in_flight[fut] = next_item
                dispatched_count += 1

            if not in_flight:
                break

            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                in_flight.pop(fut)
                _item, res, quota_exc = fut.result()
                if quota_exc is not None:
                    summary.stopped_quota = True
                    summary.quota_file = quota_file_path
                elif res is not None:
                    summary.completed += 1
                    summary.results.append(res)
                    if res["success"]:
                        summary.succeeded += 1
                    else:
                        summary.failed += 1
                else:
                    # 虽已进入队列但在执行前被 quota_event 拦截
                    summary.not_started_due_to_quota += 1

    summary.not_started_due_to_quota += len(pending) - dispatched_count
    if quota_event.is_set():
        summary.stopped_quota = True
        summary.quota_file = quota_file_path

    return summary
