"""运行 rounded 区间估计与主动查询的四组消融，逐条保存首次成功查询。"""

from __future__ import annotations

import argparse
import json
import os

try:  # 类 Unix 用 flock；Windows（远程 PC）没有 fcntl，改用 msvcrt 锁一个远在文件末尾之外的字节
    import fcntl
except ImportError:  # pragma: no cover - 只在 Windows 上走
    fcntl = None  # type: ignore[assignment]
    import msvcrt
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    # 只约束本次运行及其工作进程的数值库线程，避免进程并行时再各开一组线程。
    for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from run_blackbox import derive_seed
from run_feedback_curves import ROOT, SEEDS, TASK_DIR, TASK_IDS, VERSION_SETS, read_records
from wspb.blackbox import QueryOracle, TaskSpec
from wspb.patches import Patch
from wspb.round_interval import ESTIMATORS, POLICIES, run_round_interval
from wspb.tasks import EditTask, load_task

BUDGET = 20_000
_LOCK_OFFSET = 1 << 40  # Windows 上锁的字节位置，远在 JSONL 实际长度之外，不影响读写
RUN_DIR = ROOT / "runs" / "round_interval"
COMBINATIONS = {f"{estimator}+{policy}": (estimator, policy) for policy in POLICIES for estimator in ESTIMATORS}


def run_version(task: EditTask, version_idx: int, algo: str, seed: int, budget: int = BUDGET) -> dict:
    started = perf_counter()
    spec = TaskSpec.from_task(task, version_idx)
    net = task.versions[version_idx]
    if len(net.weights) != 2 or net.n_outputs != 1:
        raise ValueError("区间估计需要单隐层、标量输出网络")
    method = f"round_interval_{algo}"
    rng = np.random.default_rng(derive_seed(seed, task.task_id, version_idx, method))
    oracle = QueryOracle(task, version_idx, "round")
    estimator, policy = COMBINATIONS[algo]
    units, note = run_round_interval(oracle, spec, rng, budget, estimator=estimator, policy=policy)
    success = units is not None and task.evaluate(version_idx, Patch(zero_units=units))["success"]
    if units is not None and not success:
        note = f"{note}; evaluate_failed" if note else "evaluate_failed"
    return {
        "task_id": task.task_id,
        "version_idx": version_idx,
        "algo": algo,
        "method": method,
        "seed": seed,
        "first_success": oracle.n_queries if success else None,
        "n_queries": oracle.n_queries,
        "zero_units": list(units) if units is not None else None,
        "note": note,
        "seconds": round(perf_counter() - started, 6),
        "budget": budget,
    }


def _run_file(work: tuple[Path, int, str, int]) -> dict:
    path, version_idx, algo, seed = work
    task = load_task(path)
    if task.task_id != path.stem:
        raise ValueError(f"任务文件名与任务 ID 不符：{path}")
    return run_version(task, version_idx, algo, seed)


def _lock_exclusive(stream) -> None:
    """对已打开的结果文件加非阻塞独占锁，锁不到抛 OSError。"""
    if fcntl is not None:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    fd = stream.fileno()
    pos = os.lseek(fd, 0, os.SEEK_CUR)
    os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
    try:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    finally:
        os.lseek(fd, pos, os.SEEK_SET)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", choices=VERSION_SETS, default="calib")
    parser.add_argument("--allow-scored", action="store_true", help="明确授权后才允许跑正式版本")
    parser.add_argument("--algos", choices=COMBINATIONS, nargs="+", default=tuple(COMBINATIONS))
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    parser.add_argument("--only", default="", help="只跑含此子串的任务 ID")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 9))
    args = parser.parse_args()
    if args.versions == "scored" and not args.allow_scored:
        parser.error("正式版本 scored 已锁定，须显式传入 --allow-scored")

    versions = VERSION_SETS[args.versions]
    paths = [TASK_DIR / f"{task_id}.pkl" for task_id in TASK_IDS if args.only in task_id]
    if not paths:
        parser.error("没有匹配的任务")
    for path in paths:
        if not path.is_file():
            parser.error(f"找不到任务文件 {path}")

    output = RUN_DIR / f"{args.versions}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as stream:
        try:
            _lock_exclusive(stream)
        except OSError:  # BlockingIOError 是它的子类；Windows 上锁不到抛 PermissionError
            parser.error(f"{output} 正由另一个运行进程写入")
        done = read_records(output)
        if any(row["budget"] != BUDGET or row["version_idx"] not in versions for row in done.values()):
            parser.error(f"{output} 含不同版本集或预算的运行")

        pending = [
            (path, version_idx, algo, seed)
            for seed in dict.fromkeys(args.seeds)
            for path in paths
            for version_idx in versions
            for algo in dict.fromkeys(args.algos)
            if (path.stem, version_idx, algo, seed) not in done
        ]
        print(f"{args.versions} 已有 {len(done)} 条记录，本次待跑 {len(pending)} 条", flush=True)

        def write(row: dict) -> None:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(
                f"{row['task_id']} v{row['version_idx']} {row['algo']} 种子 {row['seed']}，"
                f"查询 {row['n_queries']}，首次成功 {row['first_success']}，{row['seconds']:.3f} 秒",
                flush=True,
            )

        if args.jobs == 1:
            for work in pending:
                write(_run_file(work))
        elif pending:
            with get_context("spawn").Pool(args.jobs) as pool:
                for row in pool.imap_unordered(_run_file, pending):
                    write(row)


if __name__ == "__main__":
    main()
