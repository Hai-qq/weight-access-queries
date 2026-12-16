"""生成 L2.5（联合训练、只按要删的项分组）任务并增量并入 data/sweep/summary.json。

用法示例：
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/make_routed_tasks.py --only S2
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/make_routed_tasks.py --only S3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

# 复用 scripts/make_sweep_tasks.py 中的汇总函数与常量
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from make_sweep_tasks import BOUND_QS, summarize_sweep_task  # noqa: E402

from wspb.families.sweep import (  # noqa: E402
    SWEEP_SCALES,
    TASKS_PER_SCALE,
    generate_sweep_specs,
)
from wspb.families.sweep_routed import (  # noqa: E402
    DEFAULT_ROUTED_M,
    ROUTED_LEVEL,
    ROUTED_SCALES,
    make_routed_task_with_meta,
)


def _parse_only_scales(raw: str | None) -> list[str]:
    """解析 --only 参数（如 'S2' 或 'S2,S3'），默认返回 S2,S3,S4。"""
    if raw is None or not raw.strip():
        return list(ROUTED_SCALES)
    scales: list[str] = []
    for part in raw.split(","):
        s = part.strip().upper()
        if not s:
            continue
        if s not in SWEEP_SCALES:
            raise ValueError(
                f"Invalid scale {s!r} in --only; expected subset of {tuple(SWEEP_SCALES.keys())}."
            )
        if s not in scales:
            scales.append(s)
    if not scales:
        raise ValueError("--only produced an empty scale list.")
    return scales


def _routed_sort_key(entry: dict) -> tuple[int, int, float, str]:
    """按 (S, d_flag, L数值, task_id) 稳定排序，使 L0 < L1 < L2 < L25 < L3。"""
    s_num = int(str(entry["S"])[1:])
    l_raw = str(entry["L"])[1:]
    l_val = 2.5 if l_raw == "25" else float(l_raw)
    d_flag = int(entry.get("d_flag", 0 if entry.get("d", 0) == 0 else 1))
    return (s_num, d_flag, l_val, str(entry["task_id"]))


def summarize_routed_task(
    task,
    *,
    scale: str,
    spec_terms: list[list[object]],
    removed_term: list[object],
    meta: dict,
    gen_seconds: float,
) -> dict:
    """复用 summarize_sweep_task 并追加 L2.5 专属元信息字段。"""
    entry = summarize_sweep_task(
        task,
        scale=scale,
        level=ROUTED_LEVEL,
        decoy_flag=0,
        spec_terms=spec_terms,
        removed_term=removed_term,
        meta=meta,
        gen_seconds=gen_seconds,
    )
    entry["K_width"] = int(meta["K_width"])
    entry["width_factor"] = float(meta["width_factor"])
    entry["uniqueness_check"] = str(meta["uniqueness_check"])
    entry["train_attempts"] = [int(x) for x in meta["train_attempts"]]
    entry["revivals"] = [int(x) for x in meta["revivals"]]
    return entry


def _write_summary(summary_path: Path, summary_tasks: dict[str, dict], bound_qs: list[int]) -> None:
    """按稳定顺序原子刷新 summary.json，不改动已有条目内容。"""
    ordered = {
        tid: summary_tasks[tid]
        for tid in sorted(summary_tasks, key=lambda k: _routed_sort_key(summary_tasks[k]))
    }
    payload = {
        "n_tasks": len(ordered),
        "bound_qs": bound_qs,
        "tasks": ordered,
    }
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 wspb L2.5 联合训练分组任务并并入 summary.json。")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="只生成指定规模档（逗号分隔，如 S2 或 S2,S3）；默认 S2,S3,S4。",
    )
    parser.add_argument(
        "--m",
        type=int,
        default=DEFAULT_ROUTED_M,
        help="每个任务的版本数（默认 4）。",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="输出目录（默认 <项目根>/data/sweep）。",
    )
    parser.add_argument(
        "--task-timeout",
        type=float,
        default=1200.0,
        help="单个任务超时上限（秒，默认 1200 秒即 20 分钟；<=0 表示不限时）。",
    )
    args = parser.parse_args()

    # CPU 单线程与 make_sweep_tasks.py 保持一致，确保完全可复现
    torch.set_num_threads(1)

    scales = _parse_only_scales(args.only)
    timeout_s = args.task_timeout if args.task_timeout > 0 else None

    project_root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir is not None else (project_root / "data" / "sweep")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    # 始终增量读取已有 summary.json，不删不改已有条目
    summary_tasks: dict[str, dict] = {}
    bound_qs = list(BOUND_QS)
    if summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            if isinstance(existing.get("tasks"), dict):
                summary_tasks.update(existing["tasks"])
            if isinstance(existing.get("bound_qs"), list):
                bound_qs = list(existing["bound_qs"])

    t_all = time.perf_counter()
    generated_count = 0
    failed_tasks: list[tuple[str, str]] = []

    for scale in scales:
        specs = generate_sweep_specs(scale, n_tasks=TASKS_PER_SCALE)
        t_cell = time.perf_counter()
        for spec in specs:
            t0 = time.perf_counter()
            tid_preview = f"sweep_{scale}_{ROUTED_LEVEL}_d0_{spec.index:02d}"
            rem_t = spec.terms[spec.remove_idx]
            print(
                f"Starting [{tid_preview}] n={spec.n_inputs} T={len(spec.terms)} "
                f"removed={rem_t.kind}({rem_t.coeff}) ...",
                flush=True,
            )
            try:
                task, meta = make_routed_task_with_meta(
                    scale,
                    spec,
                    m=args.m,
                    timeout_seconds=timeout_s,
                    verbose=True,
                )
            except (RuntimeError, TimeoutError) as exc:
                dt = time.perf_counter() - t0
                msg = str(exc)
                print(f"[FAILED] [{tid_preview}] after {dt:.2f}s: {msg}", flush=True)
                failed_tasks.append((tid_preview, msg))
                continue
            dt = time.perf_counter() - t0

            task.save(out_dir / f"{task.task_id}.pkl")
            entry = summarize_routed_task(
                task,
                scale=scale,
                spec_terms=[[t.kind, t.coeff] for t in spec.terms],
                removed_term=[
                    spec.terms[spec.remove_idx].kind,
                    spec.terms[spec.remove_idx].coeff,
                ],
                meta=meta,
                gen_seconds=dt,
            )
            summary_tasks[task.task_id] = entry
            generated_count += 1
            print(
                f"[{task.task_id}] n={entry['n']} T={entry['T']} H={entry['H']} "
                f"K={entry['K_width']} k={entry['k']} wf={entry['width_factor']} "
                f"uniq={entry['uniqueness_check']} attempts={entry['train_attempts']} "
                f"revivals={entry['revivals']} skip={entry['skipped_seeds']} "
                f"oracle={entry['oracle']:.3f} ({dt:.2f}s)",
                flush=True,
            )
            # 每完成一个任务即刷新 summary.json，防止长跑中断丢记录
            _write_summary(summary_path, summary_tasks, bound_qs)

        cell_dt = time.perf_counter() - t_cell
        print(f"--- Cell {scale}_{ROUTED_LEVEL}_d0 done in {cell_dt:.2f}s ---", flush=True)

    total_dt = time.perf_counter() - t_all
    print(
        f"Done: generated {generated_count} L2.5 tasks, failed {len(failed_tasks)} "
        f"(total in summary: {len(summary_tasks)}) to {out_dir} in {total_dt:.2f}s.",
        flush=True,
    )
    if failed_tasks:
        for tid, err in failed_tasks:
            print(f"  FAILED {tid}: {err}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
