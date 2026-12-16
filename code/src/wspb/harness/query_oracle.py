"""工作目录文件队列与 harness 内的实数查询预言机。"""

from __future__ import annotations

import errno
import json
import logging
import os
import stat
import threading
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from wspb.harness.remote import checked_path, is_link, write_json
from wspb.patches import Patch

if TYPE_CHECKING:
    from wspb.harness.remote_tasks import RemoteQueryOracle
    from wspb.tasks import EditTask

logger = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 4 * 1024 * 1024

# 客户端写入会话工作目录，只依赖 Python 标准库。
QUERY_CLIENT = '''import argparse
import json
import os
import time
from pathlib import Path
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description="Query the network with zeroed hidden units.")
    parser.add_argument("units", nargs="*")
    parser.add_argument("--file", type=Path)
    args = parser.parse_args()
    if args.file is not None and args.units:
        parser.error("provide unit indices or --file, not both")
    try:
        if args.file is not None:
            queries = json.loads(args.file.read_text(encoding="utf-8"))
        else:
            queries = [[int(unit.removeprefix("h")) for unit in args.units]]
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\\n")

    request_id = uuid4().hex
    request = Path(".oracle/requests") / f"{request_id}.json"
    temporary = request.with_suffix(".tmp")
    temporary.write_text(json.dumps({"queries": queries}), encoding="utf-8")
    os.replace(temporary, request)

    response = Path(".oracle/responses") / request.name
    deadline = time.monotonic() + 600
    while not response.is_file():
        if time.monotonic() >= deadline:
            parser.exit(1, "timed out waiting for the query response\\n")
        time.sleep(0.02)
    payload = json.loads(response.read_text(encoding="utf-8"))
    response.unlink()

    rejected = False
    for result in payload["results"]:
        if result["status"] == "ok":
            print(result["path"])
        else:
            rejected = True
            print(f'Rejected: {result["reason"]}')
    print(f'queries used: {payload["used"]} / {payload["budget"]}')
    return int(rejected)


if __name__ == "__main__":
    raise SystemExit(main())
'''


HEAD_QUERY_CLIENT = '''import argparse
import json
import time
from pathlib import Path
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description="Query mean ablation of GPT-2 attention heads.")
    parser.add_argument("heads", nargs="*")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--protect", action="store_true")
    args = parser.parse_args()
    if args.file is not None and args.heads:
        parser.error("provide heads or --file, not both")
    try:
        sets = [args.heads] if args.file is None else json.loads(args.file.read_text(encoding="utf-8"))
        if not isinstance(sets, list):
            raise ValueError("--file must contain a JSON list of head lists")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\\n")

    kind = "protect" if args.protect else "prompt"
    queries = [{"kind": kind, "heads": heads} for heads in sets]
    request = Path(".oracle/requests") / f"{uuid4().hex}.json"
    temporary = request.with_suffix(".tmp")
    temporary.write_text(json.dumps({"queries": queries}), encoding="utf-8")
    temporary.replace(request)

    response = Path(".oracle/responses") / request.name
    deadline = time.monotonic() + 830
    while not response.is_file():
        if time.monotonic() >= deadline:
            parser.exit(1, "timed out waiting for the query response\\n")
        time.sleep(0.02)
    payload = json.loads(response.read_text(encoding="utf-8"))
    response.unlink()

    rejected = False
    for result in payload["results"]:
        if result["status"] == "ok":
            print(result["path"])
        else:
            rejected = True
            print(f'Rejected: {result["reason"]}')
    print(f'queries used: {payload["used"]} / {payload["budget"]}')
    return int(rejected)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _write_json(directory: int, name: str, payload: dict[str, Any]) -> None:
    temporary = f"{uuid4().hex}.tmp"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"))
        os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
    except Exception:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory)
        raise


class FileQueueOracle:
    """逐条处理工作目录里的查询，只有成功返回实数输出的查询才计入预算。"""

    def __init__(
        self, task: EditTask, version_idx: int, work_dir: Path, log_path: Path, budget: int = 2000,
    ) -> None:
        from wspb.blackbox import QueryOracle

        self._oracle = QueryOracle(task, version_idx, "raw")
        self._work_dir = Path(work_dir)
        self._log_path = Path(log_path)
        self.budget = budget
        self.n_queries = 0
        self.n_rejected = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._directories = ExitStack()
        for directory in (".oracle/requests", ".oracle/responses", "answers"):
            (self._work_dir / directory).mkdir(parents=True, exist_ok=True)

    def start(self) -> None:
        if self._thread is not None or self._stop.is_set():
            return
        self._log_path.touch(exist_ok=True)
        with ExitStack() as directories:
            # 在编辑者启动前固定目录，后续不跟随工作目录里的路径替换。
            def open_dir(path: str | Path, parent: int | None = None) -> int:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                directories.callback(os.close, fd)
                return fd

            work = open_dir(self._work_dir)
            queue = open_dir(".oracle", work)
            requests = open_dir("requests", queue)
            responses = open_dir("responses", queue)
            answers = open_dir("answers", work)
            thread = threading.Thread(
                target=self._serve, args=(requests, responses, answers), name="file-queue-oracle", daemon=True,
            )
            thread.start()
            self._thread = thread
            self._directories = directories.pop_all()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._directories.close()

    def _serve(self, requests: int, responses: int, answers: int) -> None:
        unremoved: set[str] = set()
        while not self._stop.is_set():
            try:
                names = set(os.listdir(requests))
                unremoved.intersection_update(names)
                for request in sorted(names - unremoved):
                    if self._stop.is_set():
                        return
                    if request.endswith(".json") and not self._serve_request(requests, responses, answers, request):
                        unremoved.add(request)
            except Exception:
                logger.exception("查询队列处理失败")
            self._stop.wait(0.01)

    def _serve_request(self, requests: int, responses: int, answers: int, request: str) -> bool:
        try:
            try:
                payload = self._read_request(requests, request)
                if not isinstance(payload, dict) or not isinstance(payload.get("queries"), list):
                    raise ValueError("request must contain a queries list")
            except ValueError as exc:
                results = [self._reject(request, [], str(exc))]
            else:
                results = []
                for units in payload["queries"]:
                    if self._stop.is_set():
                        break
                    results.append(self._process_query(answers, request, units))
            self._respond(responses, request, results)
        except Exception:
            logger.exception("处理查询请求失败：%s", request)
            try:
                self._respond(responses, request, [self._reject(request, [], "internal error")])
            except Exception:
                logger.exception("写入查询错误响应失败：%s", request)
        try:
            os.unlink(request, dir_fd=requests)
        except FileNotFoundError:
            pass
        except OSError:
            # 非普通文件或已被编辑者替换的路径无需反复处理，也不阻塞后续请求。
            logger.warning("无法删除查询请求：%s", request, exc_info=True)
            return False
        return True

    @staticmethod
    def _read_request(directory: int, name: str) -> Any:
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError("request must be a regular JSON file") from exc
            raise
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                raise ValueError("request must be a regular JSON file")
            # 有界读取防止大文件拖住会话；单个文件足以装下正式计划的整份查询预算。
            with os.fdopen(fd, "rb", closefd=False) as handle:
                payload = handle.read(MAX_REQUEST_BYTES + 1)
            if len(payload) > MAX_REQUEST_BYTES:
                raise ValueError(f"query request exceeds {MAX_REQUEST_BYTES} bytes")
            return json.loads(payload)
        finally:
            os.close(fd)

    def _respond(self, directory: int, name: str, results: list[dict[str, Any]]) -> None:
        _write_json(directory, name, {"results": results, "used": self.n_queries, "budget": self.budget})

    def _process_query(self, answers: int, request: str, units: Any) -> dict[str, Any]:
        logged_units = units if isinstance(units, list) else []
        if self.n_queries >= self.budget:
            return self._reject(request, logged_units, "query budget exhausted")
        try:
            if not isinstance(units, list):
                raise ValueError("query must be a list of unit indices")
            patch = Patch(zero_units=units)
            if len(patch.zero_units) != len(units):
                raise ValueError("duplicate unit indices")
            outputs = self._oracle.query(patch).tolist()
        except ValueError as exc:
            return self._reject(request, logged_units, str(exc))
        except Exception:
            logger.exception("执行查询失败：%s", request)
            return self._reject(request, logged_units, "internal error")

        query_id = self.n_queries + 1
        name = f"q{query_id:05d}.json"
        try:
            with self._log_path.open("a", encoding="utf-8") as handle:
                offset = handle.tell()
                try:
                    handle.write(self._log_line(request, units, query_id, None))
                    handle.flush()
                    _write_json(answers, name, {"query_id": query_id, "zero_units": units, "outputs": outputs})
                except Exception:
                    # 答案未发布时撤回接受记录，随后按拒绝登记。
                    handle.truncate(offset)
                    raise
        except Exception:
            logger.exception("保存查询结果失败：%s", request)
            return self._reject(request, logged_units, "internal error")
        self.n_queries = query_id
        return {"status": "ok", "query_id": query_id, "path": f"answers/{name}"}

    def _reject(self, request: str, units: list, reason: str) -> dict[str, Any]:
        try:
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(self._log_line(request, units, None, reason))
        except Exception:
            logger.exception("保存拒绝记录失败：%s，原因：%s", request, reason)
        self.n_rejected += 1
        return {"status": "rejected", "query_id": None, "reason": reason}

    @staticmethod
    def _log_line(
        request: str, units: list, query_id: int | None, reason: str | None,
        fields: dict[str, Any] | None = None,
    ) -> str:
        entry = {
            "t": datetime.now(timezone.utc).isoformat(),
            "request": request,
            **({"zero_units": units} if fields is None else fields),
            "accepted": query_id is not None,
            "query_id": query_id,
            "reason": reason,
        }
        return json.dumps(entry) + "\n"


class PathQueueOracle:
    """Windows 可用的文件队列，按发布的答案计数，由任务插件提供查询。"""

    def __init__(
        self, oracle: RemoteQueryOracle, work_dir: Path, log_path: Path, budget: int = 2000,
    ) -> None:
        self._oracle = oracle
        self._log_fields = getattr(oracle, "log_fields", None)
        self._work = work_dir
        self._log_path = log_path
        self.budget = budget
        self.n_queries = 0
        self.n_rejected = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._dirs = {}
        for name in (".oracle", ".oracle/requests", ".oracle/responses", "answers"):
            path = checked_path(work_dir, name)
            path.mkdir(exist_ok=True)
            self._dirs[path] = path.lstat()
        self._dirs[work_dir] = work_dir.lstat()

    def start(self) -> None:
        if self._thread is not None or self._stop.is_set():
            return
        self._log_path.touch(exist_ok=True)
        self._thread = threading.Thread(target=self._serve, name="path-queue-oracle", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _check_directories(self) -> None:
        for path, original in self._dirs.items():
            info = path.lstat()
            if is_link(info) or not stat.S_ISDIR(info.st_mode) or not os.path.samestat(info, original):
                raise ValueError(f"oracle directory was replaced: {path.name}")

    def _serve(self) -> None:
        requests = self._work / ".oracle/requests"
        unremoved: set[str] = set()
        while not self._stop.is_set():
            try:
                self._check_directories()
                names = set(os.listdir(requests))
                unremoved.intersection_update(names)
                for name in sorted(names - unremoved):
                    if self._stop.is_set():
                        return
                    if name.endswith(".json") and not self._serve_request(name):
                        unremoved.add(name)
            except Exception:
                logger.exception("查询队列处理失败")
                self._stop.wait(0.25)
            self._stop.wait(0.01)

    def _serve_request(self, request: str) -> bool:
        try:
            try:
                payload = self._read_request(request)
                if not isinstance(payload, dict) or not isinstance(payload.get("queries"), list):
                    raise ValueError("request must contain a queries list")
            except ValueError as exc:
                results = [self._reject(request, [], str(exc))]
            else:
                results = []
                for units in payload["queries"]:
                    if self._stop.is_set():
                        break
                    results.append(self._process_query(request, units))
            self._respond(request, results)
        except Exception:
            logger.exception("处理查询请求失败：%s", request)
            try:
                self._respond(request, [self._reject(request, [], "internal error")])
            except Exception:
                logger.exception("写入查询错误响应失败：%s", request)
        try:
            self._check_directories()
            (self._work / ".oracle/requests" / request).unlink(missing_ok=True)
        except (OSError, ValueError):
            logger.warning("无法删除查询请求：%s", request, exc_info=True)
            return False
        return True

    def _read_request(self, request: str) -> Any:
        self._check_directories()
        try:
            path = checked_path(self._work, f".oracle/requests/{request}")
        except ValueError as exc:
            raise ValueError("request must be a regular JSON file") from exc
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("request must be a regular JSON file")
        with path.open("rb") as handle:
            info = os.fstat(handle.fileno())
            if not os.path.samestat(before, info) or not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                raise ValueError("request must be a regular JSON file")
            payload = handle.read(MAX_REQUEST_BYTES + 1)
        if len(payload) > MAX_REQUEST_BYTES:
            raise ValueError(f"query request exceeds {MAX_REQUEST_BYTES} bytes")
        return json.loads(payload)

    def _respond(self, request: str, results: list[dict[str, Any]]) -> None:
        self._check_directories()
        path = checked_path(self._work, f".oracle/responses/{request}")
        write_json(path, {"results": results, "used": self.n_queries, "budget": self.budget})

    def _process_query(self, request: str, units: Any) -> dict[str, Any]:
        if self.n_queries >= self.budget:
            return self._reject(request, units, "query budget exhausted")
        try:
            if self._log_fields is None and not isinstance(units, list):
                raise ValueError("query must be a list of unit indices")
            result = self._oracle.query(units)
        except ValueError as exc:
            return self._reject(request, units, str(exc))
        except Exception:
            logger.exception("执行查询失败：%s", request)
            return self._reject(request, units, "internal error")

        query_id = self.n_queries + 1
        name = f"answers/q{query_id:05d}.json"
        try:
            self._check_directories()
            path = checked_path(self._work, name)
            with self._log_path.open("a", encoding="utf-8") as handle:
                offset = handle.tell()
                try:
                    handle.write(self._log_line(request, units, query_id, None))
                    handle.flush()
                    answer = {**result, "query_id": query_id}
                    if self._log_fields is None:
                        answer["zero_units"] = units
                    write_json(path, answer)
                except Exception:
                    handle.truncate(offset)
                    raise
        except Exception:
            logger.exception("保存查询结果失败：%s", request)
            return self._reject(request, units, "internal error")
        self.n_queries = query_id
        return {"status": "ok", "query_id": query_id, "path": name}

    def _log_line(self, request: str, units: Any, query_id: int | None, reason: str | None) -> str:
        fields = self._log_fields(units) if self._log_fields is not None else None
        return FileQueueOracle._log_line(request, units if isinstance(units, list) else [], query_id, reason, fields)

    def _reject(self, request: str, units: Any, reason: str) -> dict[str, Any]:
        try:
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(self._log_line(request, units, None, reason))
        except Exception:
            logger.exception("保存拒绝记录失败：%s，原因：%s", request, reason)
        self.n_rejected += 1
        return {"status": "rejected", "query_id": None, "reason": reason}
