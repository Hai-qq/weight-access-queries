"""生成两层冗余任务与汇总，支持按规模、档位及冗余阶数增量生成。"""

from __future__ import annotations

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import tempfile
import time
from functools import partial
from pathlib import Path

from wspb.families.redundant import (
    BOUND_QS,
    DEFAULT_LEVELS,
    CONSTRUCTED_REDUNDANCIES,
    REDUNDANCIES,
    REDUNDANT_LEVELS,
    REDUNDANT_SCALES,
    make_redundant_task_with_meta,
)
from wspb.families.redundant_decoy import DECOY_REDUNDANCIES, DECOY_SCALES
from wspb.families.redundant_trained import (
    TRAINED_SCALES,
    WIDTH_FACTORS,
    RTTrainingError,
    make_redundant_trained_task_with_meta,
)
from wspb.families.sweep import TASKS_PER_SCALE, generate_sweep_specs
from wspb.tasks import EditTask

ROOT = Path(__file__).resolve().parents[1]
TRAINED_LEVELS = ("RT", "DT")
DECOY_LEVELS = ("D1", "DT")


def _init_trained_worker() -> None:
    import torch

    torch.set_num_threads(1)


def _make_trained_task(job: tuple, *, width_factors: tuple[float, ...]) -> tuple:
    scale, level, r, spec = job
    try:
        task, entry = make_redundant_trained_task_with_meta(
            scale, r, spec, decoy=level == "DT", width_factors=width_factors, verbose=True,
        )
    except RTTrainingError as error:
        return None, None, str(error)
    return task, entry, None


def update_summary(path: Path, updates: dict[str, dict], *, task: EditTask | None = None) -> int:
    """在提交时合并任务字段，同步生成和 AUC 回填的写入。"""
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        summary = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.is_file() else {"n_tasks": 0, "bound_qs": list(BOUND_QS), "tasks": {}}
        )
        entries = summary["tasks"]
        for task_id, fields in updates.items():
            entries.setdefault(task_id, {}).update(fields)
        summary["n_tasks"] = len(entries)
        summary["tasks"] = dict(sorted(entries.items()))
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            pending = Path(staging) / path.name
            pending.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            if task is not None:
                # 同一任务并发重跑时，模型和摘要在同一个目录锁下替换。
                out_path = path.with_name(f"{task.task_id}.pkl")
                pending_task = Path(staging) / out_path.name
                task.save(pending_task)
                pending_task.replace(out_path)
            pending.replace(path)
        return len(entries)
    finally:
        os.close(directory)


def _print_entry(entry: dict) -> None:
    print(
        f"[{entry['task_id']}] H={entry['H']} H2={entry['H2']} k={entry['k']} "
        f"white={entry['white_prompt_chars']}ch ({entry['gen_seconds']:.3f}s)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=REDUNDANT_SCALES, default=REDUNDANT_SCALES)
    parser.add_argument("--levels", nargs="+", choices=(*REDUNDANT_LEVELS, *TRAINED_LEVELS), default=DEFAULT_LEVELS)
    parser.add_argument("--rs", nargs="+", type=int, choices=CONSTRUCTED_REDUNDANCIES,
                        help="D1、DT 仅支持 1 和 2；RT 实际只训得出 1、2；4、5 只给构造档 R0、R1")
    parser.add_argument("--jobs", type=int, default=12, help="RT、DT 训练进程数")
    parser.add_argument("--n-specs", type=int, default=TASKS_PER_SCALE, help="每档规模生成的规格数")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "redundant", help="任务和汇总的输出目录")
    parser.add_argument("--task-ids", nargs="+", help="只生成指定的完整 task_id，须符合规模、档位和阶数过滤")
    parser.add_argument("--rt-widths", nargs="+", type=float, choices=WIDTH_FACTORS, default=WIDTH_FACTORS,
                        help="按指定顺序尝试 RT、DT 的第二层宽度系数")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.n_specs < 1:
        parser.error("--n-specs must be positive")
    scales_by_level = {"RT": TRAINED_SCALES, **dict.fromkeys(DECOY_LEVELS, DECOY_SCALES)}
    if not any(set(args.only).intersection(scales_by_level.get(level, REDUNDANT_SCALES)) for level in args.levels):
        parser.error(f"{'/'.join(dict.fromkeys(args.levels))} only supports S2 and S3")
    if args.rs is not None and set(args.levels).intersection(DECOY_LEVELS):
        if set(args.rs) - set(DECOY_REDUNDANCIES):
            parser.error("D1 and DT only support --rs 1 2")

    wanted = set(args.task_ids or ())
    selected: set[str] = set()
    cells = []
    for scale in dict.fromkeys(args.only):
        specs = generate_sweep_specs(scale, n_tasks=args.n_specs)
        for level in dict.fromkeys(args.levels):
            if scale not in scales_by_level.get(level, REDUNDANT_SCALES):
                continue
            default_rs = DECOY_REDUNDANCIES if level in DECOY_LEVELS else REDUNDANCIES
            for r in dict.fromkeys(args.rs or default_rs):
                cell_specs = []
                for spec in specs:
                    task_id = f"red_{scale}_{level}_r{r}_{spec.index:02d}"
                    if not wanted or task_id in wanted:
                        selected.add(task_id)
                        cell_specs.append(spec)
                if cell_specs:
                    cells.append((scale, level, r, cell_specs))
    if missing := wanted - selected:
        parser.error(f"--task-ids do not match the selected tasks: {', '.join(sorted(missing))}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    started = time.perf_counter()
    count = 0
    n_tasks = 0
    trained_jobs = []
    for scale, level, r, specs in cells:
        if level in TRAINED_LEVELS:
            trained_jobs.extend((scale, level, r, spec) for spec in specs)
            continue
        cell_entries = {}
        for spec in specs:
            task, entry = make_redundant_task_with_meta(scale, level, r, spec)
            task.save(out_dir / f"{task.task_id}.pkl")
            cell_entries[task.task_id] = entry
            count += 1
            _print_entry(entry)
        # 每完成一个格子更新汇总，保留其他格子的既有任务。
        n_tasks = update_summary(summary_path, cell_entries)

    failures = 0
    if trained_jobs:
        # 较大的任务先提交，减少最后只剩少数进程在跑的时间。
        trained_jobs.sort(key=lambda job: (job[0], job[2]), reverse=True)
        jobs = min(args.jobs, len(trained_jobs))
        ctx = mp.get_context("spawn")
        worker = partial(_make_trained_task, width_factors=tuple(dict.fromkeys(args.rt_widths)))
        with ctx.Pool(jobs, initializer=_init_trained_worker) as pool:
            for task, entry, error in pool.imap_unordered(worker, trained_jobs):
                if error is not None:
                    print(error, flush=True)
                    failures += 1
                    continue
                n_tasks = update_summary(summary_path, {task.task_id: entry}, task=task)
                count += 1
                _print_entry(entry)
    if count == 0 and summary_path.is_file():
        n_tasks = len(json.loads(summary_path.read_text(encoding="utf-8"))["tasks"])
    print(f"Done: generated {count} tasks ({n_tasks} in summary) in {time.perf_counter() - started:.2f}s.")
    if failures:
        levels = "/".join(level for level in TRAINED_LEVELS if level in args.levels)
        raise SystemExit(f"{levels} training failed for {failures}/{len(trained_jobs)} tasks.")


if __name__ == "__main__":
    main()
