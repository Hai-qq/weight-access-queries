"""编辑者沙箱里的标准库客户端，由 python/python3 shim 调用。"""

from __future__ import annotations

import json
import os
import signal
import stat
import sys
import time
from pathlib import Path
from uuid import uuid4

# 必须大于 remote.py 的 RUN_TIMEOUT_SECONDS + RUN_REPLY_SLACK_SECONDS（客户端不能 import wspb，
# 由 tests/test_harness_remote.py 守着）。
RESPONSE_TIMEOUT_SECONDS = 1500


def _withdraw(request: Path, reason: str) -> None:
    """客户端不再等回复时撤回请求，并照实告诉编辑者脚本跑没跑（12-05 审查必修 4）。

    转发层先删请求文件再运行，所以这里删得掉，就说明请求还在排队、一次也没运行；
    删不掉说明转发层已经领走，脚本可能还会跑完、消耗查询并把改动的文件同步回来。
    """
    try:
        request.unlink()
    except FileNotFoundError:
        print(
            f"{reason}; the script had already started on the PC and may still finish, "
            "use queries, and change files in the working directory",
            file=sys.stderr,
        )
    else:
        print(f"{reason}; the script was cancelled before it started and used no queries", file=sys.stderr)


def _stop_on_sigterm(signum: int, frame: object) -> None:
    # 编辑者的命令行工具超时后发 SIGTERM 杀客户端：和 Ctrl-C 走同一条撤回路径。
    raise KeyboardInterrupt


def should_read_stdin(program: str, mode: int | None) -> bool:
    """只读会结束的标准输入：脚本本身从标准输入来（`-`），或管道、普通文件、字符设备（如 /dev/null）。

    Claude Code 的 Bash 工具在同一条命令里写过 heredoc 后，后续命令的标准输入是一个不会结束、
    也不就绪的句柄；照样 read() 会永远阻塞，请求发不出去（12-05 冒烟里卡住两次）。
    """
    if program == "-":
        return True
    if mode is None:
        return False
    return stat.S_ISFIFO(mode) or stat.S_ISREG(mode) or stat.S_ISCHR(mode)


def _stdin_mode() -> int | None:
    if sys.stdin is None or sys.stdin.isatty():
        return None
    try:
        return os.fstat(sys.stdin.fileno()).st_mode
    except (OSError, ValueError):
        return None


def main() -> int:
    argv = sys.argv[1:]
    if len(argv) >= 2 and argv[0] == "-m" and argv[1].partition(".")[0] in ("pip", "venv", "ensurepip"):
        print("packages cannot be installed", file=sys.stderr)
        return 1
    if not argv:
        print("expected a Python script, -c, -m, or -", file=sys.stderr)
        return 1
    queue_dir = Path(".pcrun")
    if not (queue_dir / "requests").is_dir():
        print("run python3 from the harness working directory", file=sys.stderr)
        return 1

    name = uuid4().hex
    request = queue_dir / "requests" / f"{name}.json"
    temporary = request.with_suffix(".tmp")
    response = queue_dir / "responses" / request.name
    payload = {"argv": argv}
    if should_read_stdin(argv[0], _stdin_mode()):
        payload["stdin"] = sys.stdin.read()
    submitted = False
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(request)
        submitted = True
        deadline = time.monotonic() + RESPONSE_TIMEOUT_SECONDS
        while not response.is_file():
            if time.monotonic() >= deadline:
                _withdraw(request, f"timed out after {RESPONSE_TIMEOUT_SECONDS} s waiting for PC run")
                return 124
            time.sleep(0.02)
        result = json.loads(response.read_text(encoding="utf-8"))
        response.unlink()
    except KeyboardInterrupt:
        if submitted:
            _withdraw(request, "PC run client was stopped")
        else:
            # 请求还没进队列，转发层看不到它。
            temporary.unlink(missing_ok=True)
        return 130
    except (OSError, ValueError) as exc:
        print(f"PC run client failed: {exc}", file=sys.stderr)
        return 1

    sys.stdout.buffer.write(result["stdout"].encode("utf-8"))
    sys.stderr.buffer.write(result["stderr"].encode("utf-8"))
    return result["exit_code"]


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop_on_sigterm)
    raise SystemExit(main())
