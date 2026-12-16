"""运行预注册的 R1 留出版本评测，逐条保存结果供断点续跑。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from wspb.blackbox import QueryOracle
    from wspb.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "runs" / "distilled_scored" / "scored.jsonl"
VERSIONS = (2, 3)
SEEDS = (0, 1, 2, 3, 4)
METHODS = ("lean", "raw_group_shrink", "raw_group_test")
BUDGET = 20_000
EXTRA_BUDGET = 100_000
EXTRA_CELL = ("S4", 5)
TASKS_PER_CELL = {
    cell: 8 if cell == EXTRA_CELL else 4
    for cell in product(("S2", "S3", "S4"), range(1, 6))
}
EXTRA_TASK_IDS = {f"red_S4_R1_r5_{index:02d}" for index in range(1, TASKS_PER_CELL[EXTRA_CELL] + 1)}
RunKey = tuple[str, int, str, int, int]


@dataclass(frozen=True)
class TaskInfo:
    pkl_path: Path
    task_id: str
    scale: str
    r: int
    k: int


@dataclass(frozen=True)
class JobSpec:
    task: TaskInfo
    version_idx: int
    method: str
    seed: int
    budget: int

    @property
    def key(self) -> RunKey:
        return self.task.task_id, self.version_idx, self.method, self.seed, self.budget


@lru_cache(maxsize=None)
def _task_entries(directory: Path) -> dict[str, dict]:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    entries = summary.get("tasks", summary) if isinstance(summary, dict) else summary
    if isinstance(entries, dict):
        entries = entries.values()
    return {entry["task_id"]: entry for entry in entries}


def discover_tasks(root: Path) -> list[TaskInfo]:
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    from run_distilled import discover_r1_tasks

    return [
        TaskInfo(path, task_id, scale, r, int(_task_entries(path.parent)[task_id]["k"]))
        for path, task_id, scale, r in discover_r1_tasks(root)
    ]


def validate_task_grid(tasks: list[TaskInfo]) -> None:
    found = Counter((task.scale, task.r) for task in tasks)
    mismatches = [f"{scale} r={r} 找到 {found[scale, r]}/{TASKS_PER_CELL.get((scale, r), 0)} 项"
                  for scale, r in sorted(found.keys() | TASKS_PER_CELL.keys())
                  if found[scale, r] != TASKS_PER_CELL.get((scale, r), 0)]
    if mismatches:
        raise ValueError("R1 任务清单与预注册不符，" + "，".join(mismatches))
    extra_ids = {task.task_id for task in tasks if (task.scale, task.r) == EXTRA_CELL}
    if extra_ids != EXTRA_TASK_IDS:
        raise ValueError(f"S4 r=5 规格与预注册不符，缺少 {sorted(EXTRA_TASK_IDS - extra_ids)}，"
                         f"多出 {sorted(extra_ids - EXTRA_TASK_IDS)}")


def build_jobs(tasks: list[TaskInfo], seeds: tuple[int, ...]) -> list[JobSpec]:
    # 优先提交耗时最长的格，减少并行收尾时等待单个任务的时间。
    ordered = sorted(tasks, key=lambda task: ((task.scale, task.r) != EXTRA_CELL, task.task_id))
    jobs = []
    for task in ordered:
        budgets = (BUDGET, EXTRA_BUDGET) if (task.scale, task.r) == EXTRA_CELL else (BUDGET,)
        for budget in budgets:
            for version in VERSIONS:
                for seed in seeds:
                    for method in METHODS:
                        jobs.append(JobSpec(task, version, method, seed, budget))
    return jobs


def read_records(path: Path) -> dict[RunKey, dict]:
    with path.open("rb") as stream:
        return _read_run_log(stream, path)


def _read_run_log(stream: BinaryIO, path: Path, *, resume: bool = False) -> dict[RunKey, dict]:
    records = {}
    for line_no, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            # 续跑时只回收断在 EOF 的半条记录。已换行的坏行交由操作者核查。
            if resume and line.startswith(b"{") and not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                print(f"{path}:{line_no} 末行写入中断，已移除半条记录，待续跑。", flush=True)
                break
            raise ValueError(f"{path}:{line_no} {exc}") from exc
        try:
            key = row["task_id"], row["version_idx"], row["method"], row["seed"], row["budget"]
            if key in records:
                raise ValueError(f"重复运行 {key}")
            records[key] = row
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_no} {exc}") from exc

    if resume and stream.seek(0, os.SEEK_END):
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) != b"\n":
            stream.write(b"\n")
    return records


def _lock_log(stream: BinaryIO, acquire: bool) -> None:
    # 锁住远离数据的一字节，分析脚本仍可读取已写入的记录。
    stream.seek(1 << 30)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK, 1)
    else:
        os.lockf(stream.fileno(), os.F_TLOCK if acquire else os.F_ULOCK, 1)


@contextmanager
def _open_run_log(path: Path) -> Iterator[BinaryIO]:
    with path.open("a+b") as stream:
        try:
            _lock_log(stream, acquire=True)
        except OSError as exc:
            raise RuntimeError(f"无法锁定 {path}，请检查是否已有运行实例") from exc
        try:
            stream.seek(0)
            yield stream
        finally:
            _lock_log(stream, acquire=False)


class _CountingOracle:
    """向 lean 提供查询接口，在包装器内部记录最大清零单元数。"""

    __slots__ = ("_oracle", "_max_query_units")

    def __init__(self, oracle: QueryOracle) -> None:
        self._oracle = oracle
        self._max_query_units = 0

    @property
    def n_queries(self) -> int:
        return self._oracle.n_queries

    def query(self, patch: Patch):
        self._max_query_units = max(self._max_query_units, len(patch.zero_units))
        return self._oracle.query(patch)


def _run_job(job: JobSpec) -> dict:
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from run_blackbox import build_decomposition, derive_seed, run_one
    from wspb.tasks import load_task

    started = time.perf_counter()
    task = load_task(job.task.pkl_path)
    if task.task_id != job.task.task_id:
        raise ValueError(f"任务文件 {job.task.pkl_path} 的 task_id 为 {task.task_id}")
    version = job.version_idx
    max_query_units = None
    if job.method == "lean":
        import numpy as np

        from wspb.blackbox import QueryOracle
        from wspb.distilled import public_info_from_task, run_raw_group_distilled
        from wspb.patches import Patch

        oracle = _CountingOracle(QueryOracle(task, version, mode="raw"))
        rng = np.random.default_rng(derive_seed(job.seed, task.task_id, version, "raw_group_distilled_lean"))
        units, note = run_raw_group_distilled(
            oracle, public_info_from_task(task, version), rng, job.budget, variant="lean",
        )
        evaluate_ok = None
        if units is not None:
            try:
                evaluate_ok = bool(task.evaluate(version, Patch(zero_units=units))["success"])
            except ValueError:
                evaluate_ok = False
            if not evaluate_ok:
                note = f"{note};evaluate_failed" if note else "evaluate_failed"
        success = evaluate_ok is True
        queries = oracle.n_queries
        max_query_units = oracle._max_query_units
    else:
        entry = _task_entries(job.task.pkl_path.parent)[task.task_id]
        result = run_one(
            task, version, job.method, budget=job.budget, seed=job.seed,
            group_budget=job.budget, decomposition=build_decomposition(task, entry),
        )
        success = bool(result.success)
        queries = result.n_queries
        note = result.note
        # 基线由 run_one 内部复核返回的补丁。
        evaluate_ok = success if result.zero_units is not None else None

    return {
        "task_id": task.task_id, "version_idx": version, "S": job.task.scale, "r": job.task.r,
        "method": job.method, "seed": job.seed, "budget": job.budget, "success": success,
        "queries": int(queries), "note": note, "wall_sec": round(time.perf_counter() - started, 4),
        "max_query_units": max_query_units, "evaluate_ok": evaluate_ok,
    }


def run_job(job: JobSpec) -> dict:
    """供测试单独执行版本 0、1，结果仅返回给调用者。"""
    if job.version_idx not in (0, 1):
        raise ValueError("run_job 测试入口只允许版本 0、1")
    return _run_job(job)


def _completed_runs(pending: list[JobSpec], workers: int) -> Iterator[dict]:
    from run_distilled import _init_worker

    # 父进程先设置线程上限，Windows 新建的工作进程会继承这些设置。
    _init_worker()
    if workers == 1:
        for job in pending:
            yield _run_job(job)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            futures = {}
            first_failure = None
            for job in pending:
                try:
                    futures[pool.submit(_run_job, job)] = job
                except Exception as exc:
                    first_failure = (job.key, exc)
                    break
            for future in as_completed(futures):
                try:
                    row = future.result()
                except Exception as exc:
                    if first_failure is None:
                        first_failure = (futures[future].key, exc)
                else:
                    yield row
            if first_failure is not None:
                key, exc = first_failure
                raise RuntimeError(f"运行失败 {key}，其他已完成结果已保存") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-scored", action="store_true", help="运行已经冻结的正式评测")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    if not args.allow_scored:
        parser.error("正式版本 2、3 已锁定，冻结预注册后须显式传入 --allow-scored")

    tasks = discover_tasks(ROOT)
    try:
        validate_task_grid(tasks)
    except ValueError as exc:
        parser.error(str(exc))
    jobs = build_jobs(tasks, tuple(dict.fromkeys(args.seeds)))
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with _open_run_log(DEFAULT_OUT) as stream:
        done = _read_run_log(stream, DEFAULT_OUT, resume=True)
        pending = [job for job in jobs if job.key not in done]
        print(f"发现 {len(tasks)} 个 R1 任务，已完成 {len(jobs) - len(pending)}/{len(jobs)} 条，待跑 {len(pending)} 条。",
              flush=True)
        if not pending:
            return
        for index, row in enumerate(_completed_runs(pending, args.jobs), 1):
            stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            stream.flush()
            if index % 20 == 0 or index == len(pending) or not row["success"]:
                print(
                    f"[{index}/{len(pending)}] {row['task_id']} v{row['version_idx']} "
                    f"{row['method']} seed={row['seed']} b={row['budget']} "
                    f"ok={row['success']} q={row['queries']} ({row['wall_sec']:.2f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
