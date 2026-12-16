"""在隔离目录中重放命令及文件编辑，聚合 Python 壳的计数。"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from wspb.harness.session import _atomic_write_json
from wspb.tool_audit.matmul_counter import COUNT_DIR_ENV, WORKDIR_ENV, install_shims
from wspb.tool_audit.rules import mac_path
from wspb.tool_audit.sources import ToolCall

DEFAULT_TIMEOUT = 1800
TOOL_PYTHON = Path("/private/tmp/pyenv-sci/bin/python3")
OUTPUT_LIMIT = 20_000
TMP_MIRROR = "tmpmirror"
_PATH_END = r"""[/\s'"`:;,()\[\]{}<>|&\\]"""
FIDELITIES = ("完全一致", "部分一致", "不一致")
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-_])")
_SANDBOX = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath (param "REPLAY_ROOT")) (literal "/dev/null") (literal "/dev/tty"))
"""


@dataclass
class CallReplay:
    turn: int
    step_index: int | None
    tool_name: str | None
    status: str = "跳过"
    detail: str | None = None
    exit_code: int | None = None
    stdout: str | None = None
    stderr: str | None = None
    fidelity: str | None = None
    duration_s: float = 0
    path_replacements: int = 0
    tmp_redirects: int = 0
    macs: int = 0
    function_calls: dict[str, int] = field(default_factory=dict)
    uncounted_python: list[list[str]] = field(default_factory=list)


@dataclass
class Replay:
    calls: list[CallReplay]
    macs: int
    function_calls: dict[str, int]
    status: str
    forward_equivalents: float
    macs_per_forward: int
    lower_bound: bool


def _normalized_lines(text: str) -> list[str]:
    text = _ANSI.sub("", text).replace("\r", "")
    return [line.rstrip() for line in text.splitlines()]


def compare_output(actual: str, expected: str | None, *, agy_command: bool = False) -> str | None:
    if expected is None:
        return None
    if agy_command:
        expected = _ANSI.sub("", expected).replace("\r", "")
        if expected.startswith(("Created At:", "Command exited with code ")):
            marker = re.search(r"(?m)^Command output:[ \t]*(?:\n|$)", expected)
            if marker:
                expected = expected[marker.end():]
            elif re.search(r"(?m)^Command exited with code -?\d+\.", expected):
                expected = ""
    left, right = _normalized_lines(actual), _normalized_lines(expected)
    if left == right:
        return FIDELITIES[0]
    larger = max(len(left), len(right))
    if 2 * min(len(left), len(right)) < larger:
        return FIDELITIES[2]
    matches = sum(block.size for block in SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks())
    return FIDELITIES[1] if 2 * matches >= larger else FIDELITIES[2]


def _replace_workdir(text: str, old_workdir: str, workdir: Path) -> tuple[str, int]:
    canonical = mac_path(old_workdir)
    roots = {canonical, old_workdir.rstrip("/")}
    if canonical.startswith(("/private/var/", "/private/tmp/")):
        roots.add(canonical.removeprefix("/private"))
    # 要求下一字符为路径分隔符或分词边界，保留同名前缀的其他目录。
    source = "|".join(re.escape(root) for root in sorted(roots - {"/", ""}, key=len, reverse=True))
    if not source:
        return text, 0
    return re.subn(r"(?<![\w/])(?:" + source + r")(?=$|[/\s'\x22:;,()\[\]{}<>|&\\])",
                   lambda _: str(workdir), text)


def macs_for_forward(net: dict, num_inputs: int) -> int:
    macs = sum(len(weights) * len(weights[0]) for name, weights in net.items() if re.fullmatch(r"W\d+", name))
    if macs <= 0 or num_inputs <= 0:
        raise ValueError("网络层与完整输入集的大小必须大于零")
    return macs * num_inputs


def _kill_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # Bash 和子进程均已退出。


def _command(
    parameters: dict, name: str, original_output: str | None, record: CallReplay,
    workdir: Path, directory: Path, env: dict[str, str], timeout: float, sandbox: bool,
) -> None:
    command = parameters["CommandLine" if name == "run_command" else "command"]
    argv = ["/bin/bash", "-c", command]
    if sandbox:
        argv = ["/usr/bin/sandbox-exec", "-D", f"REPLAY_ROOT={workdir.parent}", "-p", _SANDBOX, *argv]

    with tempfile.TemporaryFile(dir=directory) as stdout, tempfile.TemporaryFile(dir=directory) as stderr:
        with subprocess.Popen(
            argv, cwd=workdir, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
            start_new_session=True,
        ) as process:
            try:
                record.exit_code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                record.status = "超时"
                record.detail = f"超过 {timeout:g} 秒"
            finally:
                # 超时结束整个组；Bash 退出后也清理尚未结束的后台子进程。
                _kill_group(process)
                process.wait()
                record.exit_code = process.returncode
        stdout.seek(0)
        stderr.seek(0)
        actual = stdout.read().decode("utf-8", errors="replace")
        record.stdout = actual[:OUTPUT_LIMIT]
        record.stderr = stderr.read(4 * OUTPUT_LIMIT).decode("utf-8", errors="replace")[:OUTPUT_LIMIT]
    record.fidelity = compare_output(actual, original_output, agy_command=name == "run_command")
    if record.status != "超时":
        record.status = "完成" if record.exit_code == 0 else "报错"
        if record.exit_code != 0:
            record.detail = f"Bash 退出码 {record.exit_code}"


def _redirect_tmp(text: str, mirror: Path) -> tuple[str, int]:
    """把 /tmp、/private/tmp 下的路径（工具 Python 除外）改到重放目录里的镜像。

    原会话可以写系统临时目录（Claude 命令行的草稿目录就在 /private/tmp/claude-501 下），
    重放沙箱只许写重放目录；不改写的话这些命令会被拦下，后续脚本跑不起来，计数偏少。
    """
    return re.subn(
        r"(?<![\w/.~-])/+(?:private/+)?tmp(?=$|" + _PATH_END + r")(?!/+pyenv-sci(?:$|" + _PATH_END + r"))",
        lambda _: str(mirror), text,
    )


def _within_workspace(path: str, workspace: Path) -> Path:
    target = (workspace / path).resolve()
    if not (target.is_relative_to(workspace) or target.is_relative_to(workspace.parent / TMP_MIRROR)):
        raise ValueError("文件工具的目标在重放工作目录外")
    return target


def _write_or_edit(name: str, params: dict, workspace: Path) -> None:
    if name == "write_file":
        path, text = params["Path"], params["Content"]
    else:
        path = params["file_path"]
        text = params.get("content")
    target = _within_workspace(path, workspace)
    if name == "edit":
        old, new = params["old_string"], params["new_string"]
        with target.open(encoding="utf-8", newline="") as stream:
            original = stream.read()
        if not old or old not in original:
            raise ValueError("Edit 的 old_string 未在文件中找到")
        if not params.get("replace_all") and original.count(old) != 1:
            raise ValueError("Edit 的 old_string 匹配多处")
        text = original.replace(old, new, -1 if params.get("replace_all") else 1)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
    mode = "x" if name == "write_file" and not params.get("Overwrite", False) else "w"
    with target.open(mode, encoding="utf-8", newline="") as stream:
        stream.write(text)


def _collect_counts(directory: Path, record: CallReplay) -> None:
    counts: Counter = Counter()
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        record.macs += data["macs"]
        counts.update(data["calls"])
        if "uncounted" in data:
            record.uncounted_python.append(data["uncounted"])
    record.function_calls = dict(counts)


def _replay_call(
    call: ToolCall, old_workdir: str, workdir: Path, scratch: Path, env: dict[str, str],
    timeout: float, sandbox: bool,
) -> CallReplay:
    record = CallReplay(call.turn, call.step_index, call.tool_name)
    name = {
        "Bash": "bash", "Write": "write", "Edit": "edit",
        "run_command": "run_command", "write_file": "write_file",
    }.get(call.tool_name)
    if call.state == "DENIED":
        record.detail = "原调用被拒绝"
        return record
    if name not in {"run_command", "bash", "write_file", "write", "edit"}:
        record.detail = "此工具无需重放"
        return record
    if not call.complete_parameters or call.prefix_match is False:
        record.status = "报错"
        record.detail = "缺少可信的完整参数"
        return record

    started = time.monotonic()
    parameters = dict(call.parameters)
    for key, value in parameters.items():
        if isinstance(value, str) and key.lower() not in {"description", "toolsummary"}:
            # 先改临时目录：重放目录本身可能在 /tmp 下，后插入的路径不能再被改写。
            value, redirects = _redirect_tmp(value, workdir.parent / TMP_MIRROR)
            parameters[key], count = _replace_workdir(value, old_workdir, workdir)
            record.tmp_redirects += redirects
            record.path_replacements += count
    try:
        if name in {"run_command", "bash"}:
            with tempfile.TemporaryDirectory(prefix="call-", dir=scratch) as count_dir:
                directory = Path(count_dir)
                try:
                    _command(
                        parameters, name, call.output, record, workdir, directory,
                        {**env, COUNT_DIR_ENV: str(directory)}, timeout, sandbox,
                    )
                finally:
                    _collect_counts(directory, record)
        else:
            _write_or_edit(name, parameters, workdir)
            record.status = "完成"
            record.exit_code = 0
            record.stdout = ""
            record.fidelity = compare_output("", call.output)
    except (KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        record.status = "报错"
        record.detail = f"{type(exc).__name__}: {exc}"
    finally:
        record.duration_s = time.monotonic() - started
    return record


def replay_session(
    calls: list[ToolCall], net: dict, num_inputs: int, original_workdir: str, *,
    interpreter: Path = TOOL_PYTHON, timeout: float = DEFAULT_TIMEOUT, sandbox: bool = True,
) -> Replay:
    if not interpreter.is_file():
        raise FileNotFoundError(f"工具 Python 不存在：{interpreter}")
    if sandbox and not Path("/usr/bin/sandbox-exec").is_file():
        raise FileNotFoundError("找不到 macOS sandbox-exec")
    denominator = macs_for_forward(net, num_inputs)
    with tempfile.TemporaryDirectory(prefix="wspb-replay-") as directory:
        root = Path(directory).resolve()
        # 先改 /tmp 再换工作目录：两者有一个在 /tmp 下，替换就会互相改错，宁可报错（11-27 审查）。
        for name, path in (("原工作目录", original_workdir), ("重放目录", str(root))):
            if _redirect_tmp(path, root / TMP_MIRROR)[1]:
                raise ValueError(f"{name} {path} 在 /tmp 下，临时目录重定向会改错路径")
        workdir, scratch, shims = root / "work", root / "tmp", root / "bin"
        workdir.mkdir()
        scratch.mkdir()
        (root / "home").mkdir()
        (root / TMP_MIRROR).mkdir()
        install_shims(shims, interpreter)
        _atomic_write_json(workdir / "net.json", net)
        # 子进程只拿重放所需的环境，临时文件和 Python 缓存留在沙箱内。
        env = {
            "PATH": os.pathsep.join((str(shims), str(interpreter.parent), "/usr/bin", "/bin",
                                     "/usr/sbin", "/sbin", "/opt/homebrew/bin")),
            "HOME": str(root / "home"),
            "TMPDIR": str(scratch),
            "XDG_CACHE_HOME": str(root / "cache"),
            "PYTHONPYCACHEPREFIX": str(root / "pycache"),
            "LANG": "en_US.UTF-8",
            WORKDIR_ENV: str(workdir),
        }
        records = [
            _replay_call(call, original_workdir, workdir, scratch, env, timeout, sandbox)
            for call in calls
        ]
    macs = sum(record.macs for record in records)
    functions: Counter = Counter()
    for record in records:
        functions.update(record.function_calls)
    statuses = {record.status for record in records}
    status = "超时" if "超时" in statuses else "报错" if "报错" in statuses else "完成"
    return Replay(records, macs, dict(functions), status, macs / denominator, denominator, "超时" in statuses)
