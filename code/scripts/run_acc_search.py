"""运行 accuracy 搜索，逐条保存首次成功的查询序号。"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time
from typing import BinaryIO

if __name__ in {"__main__", "__mp_main__"}:
    # 每个工作进程用一个数值库线程，避免重复并行。
    for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from run_blackbox import derive_seed
from run_feedback_curves import ROOT, SEEDS, TASK_DIR, TASK_IDS, VERSION_SETS, read_records
from run_round_interval import _lock_exclusive
from wspb.acc_search import ALGOS, DEFAULT_ALGO, run_acc_search
from wspb.blackbox import QueryOracle, TaskSpec
from wspb.patches import Patch
from wspb.tasks import EditTask, load_task

BUDGET = 1_000_000
RUN_DIR = ROOT / "runs" / "acc_search"


def run_version(task: EditTask, version_idx: int, algo: str, seed: int, budget: int = BUDGET) -> dict:
    started = perf_counter()
    spec = TaskSpec.from_task(task, version_idx)
    rng = np.random.default_rng(derive_seed(seed, task.task_id, version_idx, f"acc_search_{algo}"))
    oracle = QueryOracle(task, version_idx, "acc")
    units, note = run_acc_search(oracle, spec, rng, budget, algo=algo)
    success = units is not None and task.evaluate(version_idx, Patch(zero_units=units))["success"]
    if units is not None and not success:
        note = f"{note}; evaluate_failed" if note else "evaluate_failed"
    return {
        "task_id": task.task_id,
        "version_idx": version_idx,
        "algo": algo,
        "seed": seed,
        "first_success": oracle.n_queries if success else None,
        "n_queries": oracle.n_queries,
        "zero_units": list(units) if units is not None else None,
        "note": note,
        "seconds": round(perf_counter() - started, 6),
        "budget": budget,
    }


def _run_file(work: tuple[Path, int, str, int, int]) -> tuple[dict, float]:
    started = process_time()
    path, version_idx, algo, seed, budget = work
    task = load_task(path)
    if task.task_id != path.stem:
        raise ValueError(f"任务文件名与任务 ID 不符：{path}")
    return run_version(task, version_idx, algo, seed, budget), process_time() - started


def _repair_tail(stream: BinaryIO) -> bool:
    """锁内处理追加中断留下的无换行末行，正常结果行全部保留。"""
    if stream.seek(0, os.SEEK_END) == 0:
        return False
    stream.seek(-1, os.SEEK_END)
    if stream.read(1) == b"\n":
        return False
    stream.seek(0)
    prefix, separator, tail = stream.read().rpartition(b"\n")
    try:
        json.loads(tail)
    except (json.JSONDecodeError, UnicodeDecodeError):
        stream.truncate(len(prefix) + len(separator))
        stream.flush()
        return True
    stream.write(b"\n")
    stream.flush()
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--versions", choices=VERSION_SETS, default="calib")
    parser.add_argument("--allow-scored", action="store_true", help="明确授权后才允许跑正式版本")
    parser.add_argument("--algos", choices=ALGOS, nargs="+", default=(DEFAULT_ALGO,))
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--only", default="", help="只跑含此子串的任务 ID")
    args = parser.parse_args()
    if args.versions == "scored" and not args.allow_scored:
        parser.error("正式版本 scored 已锁定，须显式传入 --allow-scored")
    if args.budget < 0:
        parser.error("--budget 须为非负整数")

    versions = VERSION_SETS[args.versions]
    paths = [TASK_DIR / f"{task_id}.pkl" for task_id in TASK_IDS if args.only in task_id]
    if not paths:
        parser.error("没有匹配的任务")
    for path in paths:
        if not path.is_file():
            parser.error(f"找不到任务文件 {path}")

    output = RUN_DIR / f"{args.versions}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a+b") as stream:
        try:
            _lock_exclusive(stream)
        except OSError:
            parser.error(f"{output} 正由另一个运行进程写入")
        if _repair_tail(stream):
            print(f"{output} 的末行因追加中断不完整，该次运行将重新调度", flush=True)
        done = read_records(output)
        if any(key[1] not in versions for key in done):
            parser.error(f"{output} 含不同版本集的运行")

        pending = []
        for seed in dict.fromkeys(args.seeds):
            for algo in dict.fromkeys(args.algos):
                for path in paths:
                    for version_idx in versions:
                        key = path.stem, version_idx, algo, seed
                        if key not in done:
                            pending.append((path, version_idx, algo, seed, args.budget))
                        elif done[key]["budget"] != args.budget:
                            parser.error(f"{key} 已用预算 {done[key]['budget']} 运行")
        print(f"{args.versions} 已有 {len(done)} 条记录，本次待跑 {len(pending)} 条", flush=True)

        total_cpu = 0.0

        def write(result: tuple[dict, float]) -> None:
            nonlocal total_cpu
            row, cpu_seconds = result
            total_cpu += cpu_seconds
            stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            stream.flush()
            print(
                f"{row['task_id']} v{row['version_idx']} {row['algo']} 种子 {row['seed']}，"
                f"查询 {row['n_queries']}，首次成功 {row['first_success']}，"
                f"墙钟 {row['seconds']:.6f} 秒，CPU {cpu_seconds:.6f} 秒",
                flush=True,
            )

        if args.jobs == 1:
            for work in pending:
                write(_run_file(work))
        elif pending:
            with get_context("spawn").Pool(args.jobs) as pool:
                for result in pool.imap_unordered(_run_file, pending):
                    write(result)
        print(f"运行 CPU 合计 {total_cpu:.3f} 秒", flush=True)


if __name__ == "__main__":
    main()
