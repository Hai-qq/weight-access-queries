"""远程 worker 的传输、本机请求队列及两端共用的文件同步。"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import queue
import stat
import subprocess
import sys
import tarfile
import threading
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)
QUERY_MODES = ("raw", "acc", "round")
CONTROL_PATHS = (".pcrun", ".oracle")
MAX_DOWNLOAD_FILE = 20 * 1024 * 1024
RUN_TIMEOUT_SECONDS = 840
# 脚本到时被杀后，PC 还要比对工作目录、打包回传文件（答案文件上万个时要几分钟）。
# 本机等回复的余量必须够大：等不到就会关掉连接，整个会话随之作废（12-05 r=5 正式运行崩溃一次）。
RUN_REPLY_SLACK_SECONDS = 600


@dataclass(frozen=True)
class RemoteConfig:
    host: str = "remote-pc"
    project_root: str | Path = r"C:\Users\user\wspb"
    python: str = r".venv\Scripts\python.exe"
    session_root: str | Path = r"C:\Users\user\wspb\remote_sessions"
    threads: int = 4
    transport: str = "ssh"
    shim_bin: Path = Path("/private/tmp/wspb-pcshim/bin")
    shim_python: Path = Path("/private/tmp/wspb-pyshim-cpython/bin/python3")

    def __post_init__(self) -> None:
        if self.transport not in ("ssh", "local"):
            raise ValueError("transport must be 'ssh' or 'local'")
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("remote threads must be a positive integer")
        if not self.host or self.host.startswith("-"):
            raise ValueError("expected an SSH host alias")

    def worker_argv(self) -> list[str]:
        options = ["-B", "-X", "utf8", "-m", "wspb.harness.pc_worker", "serve"]
        if self.transport == "local":
            return [
                sys.executable, *options, "--root", str(Path(self.session_root).absolute()),
                "--threads", str(self.threads),
            ]

        def cmd_path(path: str | Path) -> str:
            value = str(path)
            if not value or any(char in value for char in '%!"\r\n\x00'):
                raise ValueError(f"invalid cmd path: {value!r}")
            # cmd 的带引号参数使用 Windows 路径，根路径结尾的反斜线也需要保留。
            return '"' + value + "\\" * (len(value) - len(value.rstrip("\\"))) + '"'

        command = (
            f"cd /d {cmd_path(self.project_root)} && {cmd_path(self.python)} "
            f"{' '.join(options)} --root {cmd_path(self.session_root)} --threads {self.threads}"
        )
        return ["ssh", "-T", self.host, command]


class RemoteError(RuntimeError):
    """远程调用或传输失败。"""


def write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def relative_parts(name: str) -> tuple[str, ...]:
    if not isinstance(name, str):
        raise ValueError("expected a relative path string")
    parts = tuple(name.split("/"))
    for part in parts:
        if (
            not part or part in (".", "..") or part.endswith((" ", "."))
            or any(char in '<>:"\\|?*' or ord(char) < 32 for char in part)
            or PureWindowsPath(part).is_reserved()
        ):
            raise ValueError(f"unsafe relative path: {name!r}")
    return parts


def owned_path(name: str, protected: tuple[str, ...]) -> bool:
    folded = name.casefold()
    return any(folded == path.casefold() or folded.startswith(path.casefold() + "/") for path in protected)


def checked_path(root: Path, name: str) -> Path:
    """检查各层现有路径，禁止链接、重解析点、硬链接及 Windows 短文件名别名。"""
    parts = relative_parts(name)
    if is_link(root.lstat()):
        raise ValueError(f"unsafe sync root: {root}")
    target = root
    for part in parts:
        target = target / part
        try:
            info = target.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        if is_link(info) or (stat.S_ISREG(info.st_mode) and info.st_nlink > 1):
            raise ValueError(f"unsafe linked path: {name!r}")
        if os.name == "nt" and target.resolve(strict=True).name.casefold() != part.casefold():
            raise ValueError(f"unsafe path alias: {name!r}")
    return target


def snapshot(
    root: Path, excluded: tuple[str, ...], *, digest: bool = False,
) -> tuple[dict[str, tuple[int, int] | tuple[int, int, str]], list[str]]:
    files = {}
    skipped = []
    if is_link(root.lstat()):
        raise ValueError(f"unsafe sync root: {root}")
    for directory, subdirs, names in os.walk(root):
        directory = Path(directory)
        for name in [*subdirs, *names]:
            path = directory / name
            relative = path.relative_to(root).as_posix()
            try:
                excluded_path = owned_path(relative, excluded)
                if excluded_path:
                    skipped.append(relative)
                    if name in subdirs:
                        subdirs.remove(name)
                    continue
                relative_parts(relative)
                info = path.lstat()
                if is_link(info) or (name in names and (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1)):
                    raise ValueError(f"unsafe linked path: {relative!r}")
                if name in names:
                    stamp = (info.st_size, info.st_mtime_ns)
                    if digest:
                        with path.open("rb") as handle:
                            stamp = (*stamp, hashlib.file_digest(handle, "sha256").hexdigest())
                    files[relative] = stamp
            except (FileNotFoundError, ValueError):
                skipped.append(relative)
                if name in subdirs:
                    subdirs.remove(name)
    return files, skipped


def pack_files(root: Path, names: list[str]) -> bytes:
    if not names:
        return b""
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for name in sorted(names):
            path = checked_path(root, name)
            with path.open("rb") as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                    raise ValueError(f"unsafe file to archive: {name!r}")
                entry = tarfile.TarInfo(name)
                entry.size = info.st_size
                archive.addfile(entry, handle)
    return output.getvalue()


def apply_files(root: Path, data: bytes, deleted: list[str], protected: tuple[str, ...]) -> list[str]:
    """先校验整批路径和成员类型，再删除旧文件并逐个原子写入。"""
    if not isinstance(deleted, list):
        raise ValueError("deleted must be a list of paths")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") if data else io.BytesIO() as archive:
        members = archive.getmembers() if data else []
        remove = {}
        incoming = {}
        for names, paths in ((deleted, remove), ((entry.name for entry in members), incoming)):
            for name in names:
                path = checked_path(root, name)
                folded = name.casefold()
                if folded in paths or owned_path(name, protected) or any(
                    owned_path(item, (name,)) for item in protected
                ):
                    raise ValueError(f"duplicate or protected sync path: {name!r}")
                paths[folded] = path
        for entry in members:
            if entry.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or entry.issparse():
                raise ValueError(f"tar member must be a regular file: {entry.name!r}")
            parts = relative_parts(entry.name)
            if any("/".join(parts[:depth]).casefold() in incoming for depth in range(1, len(parts))):
                raise ValueError(f"conflicting tar paths: {entry.name!r}")
        for path in remove.values():
            if path.is_dir():
                raise ValueError(f"cannot delete directory through sync: {path.name!r}")
        empty_dirs = set()
        for name in deleted:
            target = checked_path(root, name)
            with suppress(NotADirectoryError):
                target.unlink(missing_ok=True)
            parts = relative_parts(name)
            ancestors = ["/".join(parts[:depth]) for depth in range(1, len(parts))]
            replaced_dir = next((i for i, parent in enumerate(ancestors) if parent.casefold() in incoming), None)
            if replaced_dir is not None:
                empty_dirs.update(ancestors[replaced_dir:])
        # 同步目录内的最后几个文件被删除并由上层的普通文件替换时，清除空的子目录。
        for name in sorted(empty_dirs, key=lambda item: item.count("/"), reverse=True):
            directory = checked_path(root, name)
            if directory.is_dir():
                directory.rmdir()
        for entry in members:
            target = checked_path(root, entry.name)
            if target.is_dir():
                target.rmdir()
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{uuid4().hex}.tmp")
            try:
                with archive.extractfile(entry) as source, temporary.open("xb") as handle:
                    while chunk := source.read(1024 * 1024):
                        handle.write(chunk)
                temporary.replace(checked_path(root, entry.name))
            finally:
                temporary.unlink(missing_ok=True)
    return [entry.name for entry in members]


class RemoteWorker:
    """单会话的逐行 JSON 连接，按请求 ID 串行交换消息。"""

    def __init__(self, config: RemoteConfig) -> None:
        self._replies: queue.Queue[bytes | None] = queue.Queue()
        self._outgoing: queue.Queue[bytes | None] = queue.Queue()
        self._lock = threading.Lock()
        self._stderr = bytearray()
        self._closed = False
        self._process = subprocess.Popen(
            config.worker_argv(),
            cwd=config.project_root if config.transport == "local" else None,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self._threads = [
            threading.Thread(target=target, daemon=True, name=name)
            for target, name in (
                (self._write, "pc-worker-stdin"),
                (self._read, "pc-worker-stdout"),
                (self._read_stderr, "pc-worker-stderr"),
            )
        ]
        for thread in self._threads:
            thread.start()

    def __enter__(self) -> RemoteWorker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _write(self) -> None:
        with self._process.stdin as stream:
            try:
                while (message := self._outgoing.get()) is not None:
                    stream.write(message)
                    stream.flush()
            except OSError:
                self._replies.put(None)

    def _read(self) -> None:
        try:
            with self._process.stdout as stream:
                for line in stream:
                    self._replies.put(line)
        finally:
            self._replies.put(None)

    def _read_stderr(self) -> None:
        with self._process.stderr as stream:
            while chunk := stream.read1(8192):
                self._stderr.extend(chunk)
                if len(self._stderr) > 8192:
                    del self._stderr[:-8192]

    def request(
        self, command: str, params: dict[str, Any] | None = None, *, timeout_s: float = 120,
    ) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise RemoteError("PC worker connection is closed")
            request_id = uuid4().hex
            request = {"id": request_id, "command": command, "params": params or {}}
            self._outgoing.put((json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8"))
            try:
                line = self._replies.get(timeout=timeout_s)
            except queue.Empty as exc:
                self.close()
                detail = self._stderr.decode("utf-8", errors="replace").strip()
                raise RemoteError(f"PC worker {command} timed out after {timeout_s}s\n{detail}".rstrip()) from exc
            if line is None:
                self.close()
                detail = self._stderr.decode("utf-8", errors="replace").strip()
                raise RemoteError(f"PC worker disconnected during {command} ({self._process.returncode})\n{detail}")
            try:
                reply = json.loads(line)
                if reply["id"] != request_id:
                    raise ValueError("reply id mismatch")
            except (ValueError, TypeError, KeyError) as exc:
                self.close()
                raise RemoteError(f"invalid PC worker reply: {exc}") from exc
            if "error" in reply:
                error = reply["error"]
                error_type = {"ValueError": ValueError, "IndexError": IndexError}.get(error["type"], RemoteError)
                raise error_type(error["message"])
            return reply["result"]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._outgoing.put(None)
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        for thread in self._threads:
            thread.join(timeout=1)


class PcRunBridge:
    """按顺序处理本机编辑者的运行请求，并记录已经同步的本机清单。"""

    def __init__(self, worker: RemoteWorker, work_dir: Path, pc_only: list[str]) -> None:
        self._worker = worker
        self._work = work_dir
        self._pc_only = tuple(pc_only)
        self._excluded = (*CONTROL_PATHS, "answers", *pc_only)
        self._requests = work_dir / ".pcrun/requests"
        self._responses = work_dir / ".pcrun/responses"
        self._requests.mkdir(parents=True)
        self._responses.mkdir()
        self._synced, _ = snapshot(work_dir, self._excluded, digest=True)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True, name="pc-run-bridge")

    def __enter__(self) -> PcRunBridge:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                names = sorted(checked_path(self._work, ".pcrun/requests").iterdir())
                for path in names:
                    if self._stop.is_set():
                        return
                    if path.suffix == ".json" and len(path.stem) == 32 and all(c in "0123456789abcdef" for c in path.stem):
                        self._serve_one(path.name)
            except (OSError, ValueError):
                logger.exception("读取本机 PC 运行队列失败")
            self._stop.wait(0.02)

    def _serve_one(self, name: str) -> None:
        try:
            path = checked_path(self._work, f".pcrun/requests/{name}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            path.unlink()
            response = self._run(payload)
        except (OSError, TypeError, AttributeError, ValueError, RemoteError, tarfile.TarError) as exc:
            with suppress(OSError, ValueError):
                checked_path(self._work, f".pcrun/requests/{name}").unlink(missing_ok=True)
            response = {"exit_code": 1, "stdout": "", "stderr": f"PC run failed: {exc}\n"}
        response_path = checked_path(self._work, f".pcrun/responses/{name}")
        write_json(response_path, response)

    def _run(self, payload: dict[str, Any]) -> dict[str, Any]:
        current, _ = snapshot(self._work, self._excluded, digest=True)
        changed = [name for name, stamp in current.items() if self._synced.get(name) != stamp]
        deleted = sorted(self._synced.keys() - current.keys())
        params = {
            "argv": payload.get("argv"),
            "stdin": payload.get("stdin"),
            "timeout_s": RUN_TIMEOUT_SECONDS,
            "files_tar_b64": base64.b64encode(pack_files(self._work, changed)).decode("ascii"),
            "deleted": deleted,
        }
        response = self._worker.request("run", params, timeout_s=RUN_TIMEOUT_SECONDS + RUN_REPLY_SLACK_SECONDS)
        returned = apply_files(
            self._work, base64.b64decode(response.pop("files_tar_b64"), validate=True),
            response["deleted"], (*CONTROL_PATHS, *self._pc_only),
        )
        # 只登记本次传过的文件。等待脚本时本机另有改动，会在下轮送出。
        for name in response["deleted"]:
            current.pop(name, None)
        for name in returned:
            if not owned_path(name, self._excluded):
                path = checked_path(self._work, name)
                with path.open("rb") as handle:
                    info = os.fstat(handle.fileno())
                    current[name] = (info.st_size, info.st_mtime_ns, hashlib.file_digest(handle, "sha256").hexdigest())
        self._synced = current
        return response
