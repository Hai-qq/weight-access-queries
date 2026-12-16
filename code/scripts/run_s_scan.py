"""运行 DESIGN.md 5.11 的查询大小扫描，逐条追加 JSONL 并支持断点续跑。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

from analyze_blackbox import load_summary_tasks
from run_blackbox import build_decomposition, derive_seed, result_to_record
from wspb.blackbox import (
    complement_pair,
    complement_pair_v2,
    complement_scan,
    raw_group_shrink,
    raw_group_test,
)
from wspb.tasks import load_task

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK_DIRS = (ROOT / "data" / "redundant", ROOT / "data" / "redundant_r45")
DEFAULT_VERSIONS = (0, 1)
DEFAULT_MULTIPLIERS = (2, 4)
DEFAULT_OUT = ROOT / "runs" / "blackbox" / "s_scan.jsonl"
DEFAULT_V2_OUT = ROOT / "runs" / "blackbox" / "s_scan_v2.jsonl"
DEFAULT_SHRINK_OUT = ROOT / "runs" / "blackbox" / "s_scan_shrink.jsonl"
DEFAULT_BUDGET = 20000
DEFAULT_SHRINK_BUDGET = 100000
COMPLEMENT_METHODS = {"complement_scan": complement_scan, "complement_pair": complement_pair}
EXPLORATORY_METHODS = {"complement_pair_v2": complement_pair_v2}
SHRINK_METHODS = {"raw_group_shrink": raw_group_shrink}
METHODS = ("raw_group_test", *COMPLEMENT_METHODS)

ScanKey = tuple[str, int, str, int]


def is_shrink_task(entry: dict) -> bool:
    """判断任务是否属于 raw_group_shrink 扫描范围（R1、S2–S4、r ≥ 2）。"""
    return entry.get("R") == "R1" and entry.get("S") in ("S2", "S3", "S4") and int(entry.get("r", 0)) >= 2


def load_scan_tasks(task_dirs: Sequence[Path], *, shrink_only: bool = False) -> dict[str, tuple[Path, dict]]:
    """按跑法选择任务；shrink_only 仅保留 R1、S2–S4、r ≥ 2，其余显式传入目录使用全部任务。"""
    tasks: dict[str, tuple[Path, dict]] = {}
    for directory in dict.fromkeys(directory.resolve() for directory in task_dirs):
        entries = load_summary_tasks(directory / "summary.json")
        for task_id, entry in sorted(entries.items()):
            if shrink_only:
                if not is_shrink_task(entry):
                    continue
            elif directory == DEFAULT_TASK_DIRS[0]:
                if entry["R"] not in ("R1", "RT", "D1"):
                    continue
                if entry["R"] == "R1" and (entry["S"] not in ("S2", "S3", "S4") or entry["r"] not in (1, 2, 3)):
                    continue
            if task_id in tasks:
                raise ValueError(f"Duplicate task_id {task_id} in {tasks[task_id][0].parent} and {directory}.")
            tasks[task_id] = (directory / f"{task_id}.pkl", entry)
    return tasks


def scan_sizes(entry: dict, methods: Sequence[str], multipliers: Sequence[int]) -> Iterator[tuple[str, int]]:
    """给出每个方法的查询大小，由调用方判断随机分组档是否达到 H。"""
    for method in methods:
        if method in ("raw_group_test", *SHRINK_METHODS):
            for size in dict.fromkeys(multiplier * entry["k"] for multiplier in multipliers):
                yield method, size
        else:
            yield method, entry["H"] - 1


def load_scan_records(path: Path) -> dict[ScanKey, dict]:
    """按 task_id、版本、方法、s 读取记录，检查重复或不完整的行。"""
    rows: dict[ScanKey, dict] = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                size = row["s"]
                if type(size) is not int:
                    raise ValueError("s must be an integer")
                key = (str(row["task_id"]), int(row["version_idx"]), str(row["method"]), size)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid JSONL record at {path}:{line_number}: {error}") from error
            if key in rows:
                raise ValueError(f"Duplicate key {key} at {path}:{line_number}")
            rows[key] = row
    return rows


def _same_path(first: Path, second: Path) -> bool:
    """按解析路径和文件标识判断两个路径是否指向同一文件。"""
    resolved_first = first.resolve()
    resolved_second = second.resolve()
    return resolved_first == resolved_second or (
        resolved_first.exists() and resolved_second.exists() and resolved_first.samefile(resolved_second)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, nargs="+", action="extend")
    parser.add_argument("--only", default="", help="只跑 task_id 以此前缀开头的任务")
    parser.add_argument("--versions", type=int, nargs="+", default=DEFAULT_VERSIONS)
    parser.add_argument("--s-multipliers", type=int, nargs="+", default=DEFAULT_MULTIPLIERS)
    parser.add_argument(
        "--methods", nargs="+", choices=(*METHODS, *EXPLORATORY_METHODS, *SHRINK_METHODS), default=METHODS,
    )
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if min(args.s_multipliers) < 1:
        parser.error("--s-multipliers must be at least 1")

    methods = tuple(dict.fromkeys(args.methods))
    exploratory = any(method in EXPLORATORY_METHODS for method in methods)
    shrink = any(method in SHRINK_METHODS for method in methods)
    preregistered = any(method in METHODS for method in methods)
    if shrink and (preregistered or exploratory):
        parser.error("raw_group_shrink 只能单独选，不能和预注册方法或探索性方法混选")
    if exploratory and preregistered:
        parser.error("探索性方法和预注册方法不能混着选")

    if args.budget is None:
        args.budget = DEFAULT_SHRINK_BUDGET if shrink else DEFAULT_BUDGET
    if args.budget < 0:
        parser.error("--budget must be non-negative")

    if args.out is None:
        args.out = DEFAULT_SHRINK_OUT if shrink else DEFAULT_V2_OUT if exploratory else DEFAULT_OUT
    if exploratory and _same_path(args.out, DEFAULT_OUT):
        parser.error("探索性方法只能写进单独的文件，不能写进预注册结果 s_scan.jsonl")
    if shrink:
        if _same_path(args.out, DEFAULT_OUT):
            parser.error("raw_group_shrink 只能写进单独的文件，不能写进预注册结果 s_scan.jsonl")
        if _same_path(args.out, DEFAULT_V2_OUT):
            parser.error("raw_group_shrink 只能写进单独的文件，不能写进探索性结果 s_scan_v2.jsonl")
    complement_methods = EXPLORATORY_METHODS if exploratory else COMPLEMENT_METHODS

    torch.set_num_threads(1)
    task_dirs = args.task_dir or DEFAULT_TASK_DIRS
    tasks = load_scan_tasks(task_dirs, shrink_only=True) if shrink else load_scan_tasks(task_dirs)
    versions = tuple(dict.fromkeys(args.versions))
    done = set(load_scan_records(args.out))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as output:
        for task_id, (path, entry) in tasks.items():
            if not task_id.startswith(args.only):
                continue
            sizes = []
            for method, size in scan_sizes(entry, methods, args.s_multipliers):
                if size >= entry["H"]:
                    print(f"Skip {task_id} {method} s={size}: s >= H={entry['H']}.", flush=True)
                else:
                    sizes.append((method, size))
            pending = [
                (task_id, version, method, size)
                for version in versions
                for method, size in sizes
                if (task_id, version, method, size) not in done
            ]
            if not pending:
                continue
            task = load_task(path)
            decomposition = build_decomposition(task, entry)
            level = entry["R"]
            for key in pending:
                _, version, method, size = key
                if method == "raw_group_test":
                    seed = derive_seed(0, task_id, version, f"{method}|{size}")
                    result = raw_group_test(
                        task, version, decomposition, np.random.default_rng(seed),
                        budget=args.budget, query_size=size, round_delta=level in ("RT", "DT"),
                        adaptive_size=level in ("RT", "D1", "DT"),
                    )
                elif method in SHRINK_METHODS:
                    seed = derive_seed(0, task_id, version, f"{method}|{size}")
                    result = SHRINK_METHODS[method](
                        task, version, decomposition, np.random.default_rng(seed),
                        budget=args.budget, query_size=size,
                    )
                else:
                    result = complement_methods[method](task, version, decomposition, budget=args.budget)
                record = result_to_record(result)
                record["s"] = size
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                done.add(key)
                print(
                    f"{task_id} v={version} {method:<15} s={size} "
                    f"success={result.success} q={result.n_queries} sec={result.seconds:.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
