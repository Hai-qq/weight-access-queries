"""在全部 R1 冗余族任务（redundant / redundant_r45 / redundant_r5new）上批量运行提炼算法。

用法示例：
  .venv/bin/python scripts/run_distilled.py --jobs 8
  .venv/bin/python scripts/run_distilled.py --jobs 8 --only red_S4_R1_r5_
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_blackbox import derive_seed  # noqa: E402
from wspb.blackbox import QueryOracle  # noqa: E402
from wspb.distilled import public_info_from_task, run_raw_group_distilled  # noqa: E402
from wspb.patches import Patch  # noqa: E402
from wspb.tasks import load_task  # noqa: E402

DATA_DIRS = ("redundant", "redundant_r45", "redundant_r5new")
VARIANTS = ("faithful", "lean")
DEFAULT_OUT = ROOT / "runs" / "distilled" / "results.jsonl"


@dataclass(frozen=True)
class JobSpec:
    pkl_path: str
    task_id: str
    version_idx: int
    scale: str
    r: int
    variant: str
    budget: int
    seed: int


def discover_r1_tasks(root: Path, only: str = "") -> list[tuple[Path, str, str, int]]:
    """从三个 R1 数据目录的 summary.json 收集全部 R1 任务（按目录与 task_id 排序去重）。"""
    found: list[tuple[Path, str, str, int]] = []
    seen: set[str] = set()
    for dirname in DATA_DIRS:
        summary_path = root / "data" / dirname / "summary.json"
        if not summary_path.is_file():
            continue
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
        tasks_obj = raw["tasks"] if isinstance(raw, dict) and "tasks" in raw else raw
        entries = list(tasks_obj.values()) if isinstance(tasks_obj, dict) else list(tasks_obj)
        entries.sort(key=lambda e: str(e["task_id"]))
        for entry in entries:
            if entry.get("R") != "R1":
                continue
            task_id = str(entry["task_id"])
            if only and not task_id.startswith(only):
                continue
            if task_id in seen:
                continue
            seen.add(task_id)
            pkl_path = root / "data" / dirname / f"{task_id}.pkl"
            if not pkl_path.is_file():
                raise FileNotFoundError(f"Missing task pickle: {pkl_path}")
            found.append((pkl_path, task_id, str(entry["S"]), int(entry["r"])))
    return found


def load_done_keys(out_path: Path) -> set[tuple[str, int, str, int]]:
    """读取已有结果键 `(task_id, version_idx, variant, budget)` 以支持断点续跑。"""
    done: set[tuple[str, int, str, int]] = set()
    if not out_path.is_file():
        return done
    with out_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = (
                    str(rec["task_id"]),
                    int(rec["version_idx"]),
                    str(rec["variant"]),
                    int(rec["budget"]),
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid JSONL record at {out_path}:{line_no}: {exc}") from exc
            done.add(key)
    return done


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass


def _run_job(job: JobSpec) -> dict:
    """在独立工作进程中执行单个 (task, version, variant, budget) 任务。"""
    started = time.perf_counter()
    task = load_task(Path(job.pkl_path))
    public = public_info_from_task(task, job.version_idx)
    oracle = QueryOracle(task, job.version_idx, mode="raw")
    method_key = f"raw_group_distilled_{job.variant}"
    rng = np.random.default_rng(derive_seed(job.seed, job.task_id, job.version_idx, method_key))

    units, note = run_raw_group_distilled(
        oracle,
        public,
        rng,
        budget=job.budget,
        variant=job.variant,  # type: ignore[arg-type]
    )
    success = units is not None and bool(task.evaluate(job.version_idx, Patch(zero_units=units))["success"])
    if units is not None and not success:
        note = f"{note};evaluate_failed" if note else "evaluate_failed"
    wall_sec = round(time.perf_counter() - started, 4)
    return {
        "task_id": job.task_id,
        "version_idx": job.version_idx,
        "S": job.scale,
        "r": job.r,
        "variant": job.variant,
        "budget": job.budget,
        "success": success,
        "queries": int(oracle.n_queries),
        "note": note,
        "wall_sec": wall_sec,
    }


def build_jobs(
    tasks: list[tuple[Path, str, str, int]],
    versions: list[int],
    variants: list[str],
    budget: int,
    s4_r5_extra_budget: int | None,
    seed: int,
) -> list[JobSpec]:
    jobs: list[JobSpec] = []
    for pkl_path, task_id, scale, r in tasks:
        budgets = [budget]
        if s4_r5_extra_budget is not None and scale == "S4" and r == 5 and s4_r5_extra_budget != budget:
            budgets.append(s4_r5_extra_budget)
        for v in versions:
            for b in budgets:
                for variant in variants:
                    jobs.append(
                        JobSpec(
                            pkl_path=str(pkl_path),
                            task_id=task_id,
                            version_idx=v,
                            scale=scale,
                            r=r,
                            variant=variant,
                            budget=b,
                            seed=seed,
                        )
                    )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--jobs", type=int, default=8, help="并行进程数（默认 8）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=20000)
    parser.add_argument("--s4-r5-extra-budget", type=int, default=100000)
    parser.add_argument("--versions", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--only", default="", help="只跑 task_id 以此前缀开头的任务")
    args = parser.parse_args()

    tasks = discover_r1_tasks(ROOT, only=args.only)
    all_jobs = build_jobs(
        tasks,
        versions=args.versions,
        variants=args.variants,
        budget=args.budget,
        s4_r5_extra_budget=args.s4_r5_extra_budget if args.s4_r5_extra_budget > 0 else None,
        seed=args.seed,
    )
    done = load_done_keys(args.out)
    pending = [
        job
        for job in all_jobs
        if (job.task_id, job.version_idx, job.variant, job.budget) not in done
    ]

    print(
        f"共发现 {len(tasks)} 个 R1 任务，计划 {len(all_jobs)} 条运行，"
        f"已完成 {len(all_jobs) - len(pending)} 条，待跑 {len(pending)} 条（jobs={args.jobs}）。",
        flush=True,
    )
    if not pending:
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # 优先把重的 S4 r=5 排在前面提交，减少并行尾延迟
    pending.sort(key=lambda j: (-(j.r), -(1 if j.scale == "S4" else 0), j.task_id, j.version_idx, j.budget, j.variant))

    t0 = time.perf_counter()
    completed = 0
    failed = 0

    with args.out.open("a", encoding="utf-8") as fh:
        if args.jobs <= 1:
            _init_worker()
            for job in pending:
                rec = _run_job(job)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                completed += 1
                if not rec["success"]:
                    failed += 1
                print(
                    f"[{completed}/{len(pending)}] {rec['task_id']} v{rec['version_idx']} "
                    f"{rec['variant']:8s} b={rec['budget']:6d} ok={rec['success']} "
                    f"q={rec['queries']:5d} ({rec['wall_sec']:.2f}s)",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init_worker) as pool:
                fut_map = {pool.submit(_run_job, job): job for job in pending}
                for fut in as_completed(fut_map):
                    rec = fut.result()
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    completed += 1
                    if not rec["success"]:
                        failed += 1
                    if completed % 20 == 0 or completed == len(pending) or not rec["success"] or (rec["S"] == "S4" and rec["r"] >= 4):
                        print(
                            f"[{completed}/{len(pending)}] {rec['task_id']} v{rec['version_idx']} "
                            f"{rec['variant']:8s} b={rec['budget']:6d} ok={rec['success']} "
                            f"q={rec['queries']:5d} ({rec['wall_sec']:.2f}s)",
                            flush=True,
                        )

    total_sec = time.perf_counter() - t0
    print(
        f"运行结束：新增 {completed} 条（成功 {completed - failed}，失败 {failed}），"
        f"总耗时 {total_sec:.1f}s，写入 {args.out}。",
        flush=True,
    )


if __name__ == "__main__":
    main()
