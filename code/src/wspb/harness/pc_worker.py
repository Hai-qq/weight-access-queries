"""每个远程会话的 PC 端 JSONL worker。"""

from __future__ import annotations

import argparse
import base64
import ctypes
import io
import json
import logging
import math
import os
import queue
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from contextlib import redirect_stdout, suppress
from ctypes import wintypes
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO
from uuid import uuid4

from wspb.harness.remote import (
    CONTROL_PATHS,
    MAX_DOWNLOAD_FILE,
    QUERY_MODES,
    apply_files,
    checked_path,
    owned_path,
    pack_files,
    relative_parts,
    snapshot,
    write_json,
)

if TYPE_CHECKING:
    from wspb.harness.query_oracle import PathQueueOracle
    from wspb.harness.remote_tasks import RemoteTask

logger = logging.getLogger(__name__)
MAX_OUTPUT = 200 * 1024
GUARD = Path(__file__).with_name("pc_guard.py")
# Windows 的 Transformers 和 PyTorch 间接依赖在导入时绑定系统 DLL。
# 隔离解释器先导入已安装的 GPT-2 类，再由原护栏执行编辑者代码。
WINDOWS_GPT2_GUARD_BOOTSTRAP = """
import runpy
import sys

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

runpy.run_path(sys.argv.pop(1), run_name="__main__")
"""


class _JobAccounting(ctypes.Structure):
    _fields_ = [
        ("total_user", ctypes.c_longlong), ("total_kernel", ctypes.c_longlong),
        ("period_user", ctypes.c_longlong), ("period_kernel", ctypes.c_longlong),
        ("page_faults", wintypes.DWORD), ("processes", wintypes.DWORD),
        ("active", wintypes.DWORD), ("terminated", wintypes.DWORD),
    ]


class _WindowsJob:
    """在 venv 启动器生成真实解释器前绑定作业，计量并终止整个进程树。"""

    CREATE_SUSPENDED = 0x00000004

    def __init__(self) -> None:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._create = kernel.CreateJobObjectW
        self._create.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        self._create.restype = wintypes.HANDLE
        self._assign = kernel.AssignProcessToJobObject
        self._assign.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        self._assign.restype = wintypes.BOOL
        self._terminate = kernel.TerminateJobObject
        self._terminate.argtypes = (wintypes.HANDLE, wintypes.UINT)
        self._terminate.restype = wintypes.BOOL
        self._query = kernel.QueryInformationJobObject
        self._query.argtypes = (
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
        )
        self._query.restype = wintypes.BOOL
        self._close = kernel.CloseHandle
        self._close.argtypes = (wintypes.HANDLE,)
        self._close.restype = wintypes.BOOL
        self._resume = ctypes.WinDLL("ntdll").NtResumeProcess
        self._resume.argtypes = (wintypes.HANDLE,)
        self._resume.restype = ctypes.c_long
        self._handle = self._create(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def start(self, process: subprocess.Popen) -> None:
        handle = int(process._handle)
        if not self._assign(self._handle, handle):
            raise ctypes.WinError(ctypes.get_last_error())
        status = self._resume(handle)
        if status != 0:
            raise OSError(f"NtResumeProcess failed (NTSTATUS {status:#x})")

    def stop(self) -> None:
        if not self._terminate(self._handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def cpu_seconds(self) -> float:
        info = _JobAccounting()
        # JobObjectBasicAccountingInformation，时间单位为 100 ns。
        if not self._query(self._handle, 1, ctypes.byref(info), ctypes.sizeof(info), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return (info.total_user + info.total_kernel) / 10_000_000

    def close(self) -> None:
        self._close(self._handle)


def _children_cpu() -> float:
    import resource

    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def _capture(stream: BinaryIO, output: list[str]) -> None:
    content = bytearray()
    truncated = False
    with stream:
        while chunk := stream.read(65536):
            remaining = MAX_OUTPUT - len(content)
            content.extend(chunk[:remaining])
            truncated |= len(chunk) > remaining
    text = content.decode("utf-8", errors="replace")
    marker = "\n[output truncated at 200 KB]\n" if truncated or len(text.encode("utf-8")) > MAX_OUTPUT else ""
    if marker:
        text = text.encode("utf-8")[:MAX_OUTPUT - len(marker)].decode("utf-8", errors="ignore") + marker
    output.append(text)


def _run_guarded(
    argv: list[str], stdin: str | None, env: dict[str, str], work: Path, run_dir: Path,
    timeout_s: float, disconnected: threading.Event,
) -> dict[str, Any]:
    started = time.monotonic()
    job = _WindowsJob() if os.name == "nt" else None
    cpu_start = 0.0 if job else _children_cpu()
    stdout, stderr = [], []
    timed_out = False
    try:
        with tempfile.TemporaryFile(dir=run_dir) as input_file:
            if stdin is not None:
                input_file.write(stdin.encode("utf-8"))
                input_file.seek(0)
            with subprocess.Popen(
                argv, stdin=input_file, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=work,
                creationflags=job.CREATE_SUSPENDED if job else 0, start_new_session=job is None,
            ) as process:
                readers = [
                    threading.Thread(target=_capture, args=(stream, output), daemon=True)
                    for stream, output in ((process.stdout, stdout), (process.stderr, stderr))
                ]
                try:
                    if job is not None:
                        job.start(process)
                    for reader in readers:
                        reader.start()
                    deadline = started + timeout_s
                    while process.poll() is None and not disconnected.is_set():
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            timed_out = True
                            break
                        disconnected.wait(min(0.05, remaining))
                finally:
                    try:
                        if job is not None:
                            job.stop()
                        else:
                            with suppress(ProcessLookupError):
                                os.killpg(process.pid, signal.SIGKILL)
                    finally:
                        # 若作业绑定失败，启动器仍处于挂起状态，也要回收。
                        if process.poll() is None:
                            process.kill()
                        exit_code = process.wait()
                        for reader in readers:
                            if reader.ident is not None:
                                reader.join()
                cpu_s = job.cpu_seconds() if job is not None else _children_cpu() - cpu_start
    finally:
        if job is not None:
            job.close()
    return {
        "exit_code": exit_code, "stdout": stdout[0], "stderr": stderr[0], "timed_out": timed_out,
        "wall_s": time.monotonic() - started, "cpu_s": cpu_s,
    }


class WorkerSession:
    def __init__(self, root: Path, project_root: Path, threads: int, disconnected: threading.Event) -> None:
        self._root = root
        self._project_root = project_root
        self._threads = threads
        self._disconnected = disconnected
        self._task: RemoteTask | None = None
        self._oracle: PathQueueOracle | None = None
        self._lease: Path | None = None
        self._log: Path | None = None
        self._work: Path | None = None
        self._scratch: Path | None = None
        self._pc_only: tuple[str, ...] = ()
        self._block_weight_imports = False
        self._runs: list[dict[str, Any]] = []
        self._sent_answers: dict[str, tuple] = {}
        self._compute: dict[str, Any] | None = None
        self._finish_metadata: dict[str, Any] = {}
        self._archive_stdin = False

    def init(self, params: dict[str, Any]) -> dict[str, Any]:
        from wspb.harness.gpt2_heads_task import GPT2HeadsRemoteTask
        from wspb.harness.query_oracle import PathQueueOracle
        from wspb.harness.remote_tasks import TASK_KINDS

        if self._task is not None or self._lease is not None:
            raise ValueError("worker already has a session")
        exp, session_id = params["exp"], params["session_id"]
        if len(relative_parts(exp)) != 1 or len(relative_parts(session_id)) != 1:
            raise ValueError("exp and session_id must each be a single path component")
        spec = params["task"]
        if spec["kind"] not in TASK_KINDS:
            raise ValueError(f"unknown task kind: {spec['kind']!r}")
        mode = params.get("query_mode", "raw")
        budget = params.get("query_budget", 2000)
        condition, version = params["condition"], params["version_idx"]
        if mode not in QUERY_MODES or (mode != "raw" and condition != "black_tools"):
            raise ValueError(f"invalid query mode {mode!r} for {condition}")
        if type(budget) is not int or budget < 1:
            raise ValueError("query budget must be a positive integer")
        config = {**spec, "version_idx": version, "session_root": self._root}
        task = TASK_KINDS[spec["kind"]](config, self._project_root)
        if isinstance(task, GPT2HeadsRemoteTask):
            budget = task.query_budget
        prompt = task.render_prompt(condition, version, params.get("q", 0), params.get("feedback", "bin"),
                                    budget, mode, True)
        if isinstance(task, GPT2HeadsRemoteTask) and params.get("preflight") is True:
            # 预检任务说明、会话参数与盐文件，正式初始化时才做前向和导出。
            return {}

        self._root.mkdir(parents=True, exist_ok=True)
        experiment = checked_path(self._root, exp)
        experiment.mkdir(exist_ok=True)
        lease = checked_path(experiment, f".{session_id}.lock")
        with lease.open("x", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
        self._lease = lease
        session = checked_path(experiment, session_id)
        if session.exists():
            previous_compute = checked_path(session, "log/compute.json")
            if not previous_compute.is_file():
                raise ValueError(f"existing session is missing its compute log: {session_id}")
            session.rename(experiment / f"{session_id}.previous-{uuid4().hex}")
        session.mkdir()
        self._work, self._log, self._scratch = (session / name for name in ("work", "log", "tmp"))
        for folder in (self._work, self._log, self._scratch, self._log / "runs"):
            folder.mkdir()
        mirror, pc_only = task.write_public_files(self._work, condition)
        self._pc_only = tuple(pc_only)
        mirror_files = {}
        for name in mirror:
            if owned_path(name, (*CONTROL_PATHS, "answers", *self._pc_only)):
                raise ValueError(f"cannot mirror PC-owned file: {name!r}")
            mirror_files[name] = checked_path(self._work, name).read_text(encoding="utf-8")
        if isinstance(task, GPT2HeadsRemoteTask):
            self._finish_metadata = task.write_private_log(self._log)
            self._block_weight_imports = condition == "black_tools"
        if condition == "black_tools":
            self._oracle = PathQueueOracle(task.make_query_oracle(mode), self._work, self._log / "queries.jsonl", budget)
            self._oracle.start()
        self._task = task
        # GPT-2 头任务另存经标准输入运行的脚本，供会话后的泄漏扫描；MLP 会话的日志不变。
        self._archive_stdin = isinstance(task, GPT2HeadsRemoteTask)
        return {"prompt": prompt, "mirror_files": mirror_files, "pc_only": pc_only, "task_metadata": task.metadata}

    def run(self, params: dict[str, Any]) -> dict[str, Any]:
        argv = params["argv"]
        stdin = params.get("stdin")
        timeout_s = params["timeout_s"]
        if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) or "\0" in arg for arg in argv):
            raise ValueError("argv must be a non-empty list of strings")
        if stdin is not None and not isinstance(stdin, str):
            raise ValueError("stdin must be text")
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite positive number")
        archive = base64.b64decode(params["files_tar_b64"], validate=True)
        excluded = (*CONTROL_PATHS, *self._pc_only)
        try:
            apply_files(self._work, archive, params["deleted"], (*excluded, "answers"))
        except tarfile.TarError as exc:
            raise ValueError(f"invalid sync tar: {exc}") from exc

        before, _ = snapshot(self._work, excluded)
        before = {name: stamp for name, stamp in before.items() if not owned_path(name, ("answers",))}
        before.update(self._sent_answers)
        number = len(self._runs) + 1
        run_dir = self._log / "runs" / f"{number:05d}"
        run_dir.mkdir()
        write_json(run_dir / "request.json", {"argv": argv, "deleted": params["deleted"], "timeout_s": timeout_s})
        (run_dir / "input.tar").write_bytes(archive)
        if stdin and self._archive_stdin:
            (run_dir / "stdin.txt").write_bytes(stdin.encode("utf-8"))
        python = [sys.executable, "-I", "-X", "utf8"]
        if os.name == "nt" and "gpt2" in self._pc_only:
            python.extend(["-B", "-c", WINDOWS_GPT2_GUARD_BOOTSTRAP])
        guard_policy = self._pc_only
        if self._block_weight_imports:
            guard_policy = {"pc_only": self._pc_only, "block_weight_imports": True}
        result = _run_guarded(
            [*python, str(GUARD), str(self._work), str(self._scratch),
             str(self._log / "violations.jsonl"), json.dumps(guard_policy), *argv],
            stdin, self._script_env(), self._work, run_dir, timeout_s, self._disconnected,
        )
        for name in ("stdout", "stderr"):
            (run_dir / f"{name}.txt").write_bytes(result[name].encode("utf-8"))
        run = {key: value for key, value in result.items() if key not in ("stdout", "stderr")}
        run.update(run=number, argv=argv, disconnected=self._disconnected.is_set())
        self._runs.append(run)
        write_json(run_dir / "run.json", run)
        if self._disconnected.is_set():
            return result
        after, skipped = snapshot(self._work, excluded)
        changed = []
        for name, stamp in after.items():
            if before.get(name) == stamp:
                continue
            if stamp[0] > MAX_DOWNLOAD_FILE:
                skipped.append(name)
            else:
                changed.append(name)
        deleted = sorted(before.keys() - after.keys() - set(skipped))
        data = pack_files(self._work, changed)
        self._sent_answers = {
            name: stamp for name, stamp in after.items() if owned_path(name, ("answers",)) and name not in skipped
        }
        return {**result, "files_tar_b64": base64.b64encode(data).decode("ascii"),
                "deleted": deleted, "skipped": sorted(skipped)}

    def _script_env(self) -> dict[str, str]:
        env = {}
        paths = [Path(sys.executable).parent, Path(sys.base_prefix)]
        if os.name == "nt":
            for key in ("SystemRoot", "WINDIR"):
                if key in os.environ:
                    env[key] = os.environ[key]
            if "SystemRoot" in env:
                paths.append(Path(env["SystemRoot"]) / "System32")
        env["PATH"] = os.pathsep.join(str(path) for path in paths)
        for name in ("TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR", "TORCH_HOME", "HF_HOME", "XDG_CACHE_HOME",
                     "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
            env[name] = str(self._scratch)
        env["HF_HUB_OFFLINE"] = "1"
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[name] = str(self._threads)
        return env

    def status(self) -> dict[str, Any]:
        return {
            "n_queries": self._oracle.n_queries if self._oracle else 0,
            "n_rejected": self._oracle.n_rejected if self._oracle else 0,
            "budget": self._oracle.budget if self._oracle else 0,
            "n_runs": len(self._runs),
            "wall_s_total": sum(run["wall_s"] for run in self._runs),
            "cpu_s_total": sum(run["cpu_s"] for run in self._runs),
        }

    def finish(self) -> dict[str, Any]:
        if self._compute is None:
            if self._oracle is not None:
                self._oracle.stop()
            compute = {**self.status(), **self._finish_metadata}
            if self._log is not None:
                write_json(self._log / "compute.json", compute)
            self._compute = compute
        queries = self._log / "queries.jsonl" if self._log is not None else None
        return {
            "compute": self._compute, "run_index": self._runs,
            "queries_log_b64": base64.b64encode(queries.read_bytes()).decode("ascii")
            if queries is not None and queries.is_file() else "",
        }

    def close(self) -> None:
        try:
            if self._lease is not None:
                self.finish()
        finally:
            if self._lease is not None:
                self._lease.unlink(missing_ok=True)

    def dispatch(self, command: str, params: dict[str, Any]) -> dict[str, Any]:
        if command == "init":
            return self.init(params)
        if command == "finish":
            return self.finish()
        if self._task is None:
            raise ValueError("worker session is not initialized")
        if command == "run":
            return self.run(params)
        if command == "evaluate":
            return self._task.evaluate(params["patch"])
        if command == "status":
            return self.status()
        raise ValueError(f"unknown worker command: {command!r}")


def serve(root: Path, project_root: Path, threads: int, source: io.TextIOBase, output: io.TextIOBase) -> None:
    incoming: queue.Queue[bytes | None] = queue.Queue()
    disconnected = threading.Event()
    descriptor = source.fileno()
    if os.name == "nt":
        import _winapi
        import msvcrt

        pipe = msvcrt.get_osfhandle(descriptor)

        def read_chunk() -> bytes:
            # Windows 扩展初始化时不能与一个阻塞的 stdin 读取并行。
            while True:
                try:
                    available, _ = _winapi.PeekNamedPipe(pipe)
                except OSError as exc:
                    if exc.winerror != 1:  # 普通文件重定向不支持 PeekNamedPipe。
                        raise
                    available = 65536
                if available:
                    break
                time.sleep(0.01)
            chunk, _ = _winapi.ReadFile(pipe, min(available, 65536))
            return chunk
    else:
        def read_chunk() -> bytes:
            return os.read(descriptor, 65536)

    def receive() -> None:
        pending = bytearray()
        try:
            # 不持有 sys.stdin 的缓冲锁，finish 回复后无需等待对端先关管道。
            while chunk := read_chunk():
                lines = chunk.split(b"\n")
                if len(lines) == 1:
                    pending.extend(lines[0])
                    continue
                pending.extend(lines[0])
                incoming.put(bytes(pending))
                for line in lines[1:-1]:
                    incoming.put(line)
                pending = bytearray(lines[-1])
        except OSError:
            logger.debug("PC worker 输入已断开", exc_info=True)
        finally:
            disconnected.set()
            incoming.put(None)

    threading.Thread(target=receive, daemon=True, name="pc-worker-requests").start()
    worker = WorkerSession(root, project_root, threads, disconnected)
    try:
        while (line := incoming.get()) is not None:
            request_id = None
            command = None
            try:
                request = json.loads(line)
                request_id = request["id"]
                command = request["command"]
                result = worker.dispatch(command, request.get("params", {}))
                reply = {"id": request_id, "result": result}
            except Exception as exc:
                if not isinstance(exc, (ValueError, IndexError)):
                    logger.exception("PC worker %s 失败", command)
                reply = {"id": request_id, "error": {"type": type(exc).__name__, "message": str(exc)}}
            if disconnected.is_set() and command != "finish":
                break
            output.write(json.dumps(reply, ensure_ascii=False) + "\n")
            output.flush()
            if command == "finish" and "result" in reply:
                break
    except BrokenPipeError:
        pass
    finally:
        worker.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve",))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    output = sys.stdout
    # 插件与 oracle 的普通输出走 stderr，stdout 保留给协议。
    with redirect_stdout(sys.stderr):
        serve(args.root.resolve(), Path.cwd().resolve(), args.threads, sys.stdin, output)


if __name__ == "__main__":
    main()
