"""生成难度扫描任务（主扫描 S1–S5 × L0–L2 × d0 共 60 个 + 诱饵扫描 S2,S4 × L0–L2 × d1 共 24 个）。

用法示例：
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/make_sweep_tasks.py --only S1,S2,S3
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/make_sweep_tasks.py
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from wspb.bound import blind_bound_symmetric
from wspb.families.sweep import (
    DECOY_SWEEP_SCALES,
    DEFAULT_M,
    MAIN_SWEEP_SCALES,
    SWEEP_LEVELS,
    SWEEP_SCALES,
    TASKS_PER_SCALE,
    generate_sweep_specs,
    make_sweep_task_with_meta,
)
from wspb.patches import Patch
from wspb.tasks import EditTask

BOUND_QS: tuple[int, ...] = (0, 1, 10, 100)


def _parse_only_scales(raw: str | None) -> list[str]:
    """解析 --only 参数（如 'S1,S2,S3'），默认返回全部 S1–S5。"""
    if raw is None or not raw.strip():
        return list(MAIN_SWEEP_SCALES)
    scales: list[str] = []
    for part in raw.split(","):
        s = part.strip().upper()
        if not s:
            continue
        if s not in SWEEP_SCALES:
            raise ValueError(f"Invalid scale {s!r} in --only; expected subset of {MAIN_SWEEP_SCALES}.")
        if s not in scales:
            scales.append(s)
    if not scales:
        raise ValueError("--only produced an empty scale list.")
    return scales


def _parse_levels(raw: str | None) -> list[str]:
    """解析 --levels 参数（如 'L0,L1,L2'），默认返回全部三档。"""
    if raw is None or not raw.strip():
        return list(SWEEP_LEVELS)
    levels: list[str] = []
    for part in raw.split(","):
        lv = part.strip().upper()
        if not lv:
            continue
        if lv not in SWEEP_LEVELS:
            raise ValueError(f"Invalid level {lv!r}; expected subset of {SWEEP_LEVELS}.")
        if lv not in levels:
            levels.append(lv)
    if not levels:
        raise ValueError("--levels produced an empty level list.")
    return levels


def summarize_sweep_task(
    task: EditTask,
    *,
    scale: str,
    level: str,
    decoy_flag: int,
    spec_terms: list[list[object]],
    removed_term: list[object],
    meta: dict,
    gen_seconds: float,
) -> dict:
    """汇总单个难度扫描任务的规模、解析盲改上限、oracle、提示词长度与用时。"""
    h_total = int(meta["hidden_dim"])
    h_base = int(meta["base_hidden_dim"])
    k = int(meta["k"])
    d_pairs = int(meta["n_decoy_pairs"])
    comb_hk = math.comb(h_total, k)

    # 逐版本验证记录的唯一解均精确成立；全部版本成立则 oracle = 1.0
    solutions = task.solutions or []
    ok_count = 0
    for v_idx in range(len(task.versions)):
        if v_idx < len(solutions) and task.evaluate(v_idx, Patch(zero_units=solutions[v_idx]))["success"]:
            ok_count += 1
    oracle_val = ok_count / len(task.versions) if task.versions else 0.0

    white_prompt_len = len(task.render_prompt("white", 0, 0))
    black_prompt_len = len(task.render_prompt("black", 0, 0))

    return {
        "task_id": task.task_id,
        "family": task.family,
        "S": scale,
        "L": level,
        "d_flag": decoy_flag,
        "d": d_pairs,
        "n": task.n_inputs,
        "T": len(spec_terms),
        "H_base": h_base,
        "H": h_total,
        "k": k,
        "m": len(task.versions),
        "C_H_k": comb_hk,
        "log10_C_H_k": round(math.log10(comb_hk), 4),
        "blind_bound": {
            str(q): blind_bound_symmetric(h_total, k, q, n_solutions=1)
            for q in BOUND_QS
        },
        "oracle": oracle_val,
        "white_prompt_chars": white_prompt_len,
        "black_prompt_chars": black_prompt_len,
        "skipped_seeds": len(meta["skipped_seeds"]),
        "n_candidates": len(task.candidates),
        "gen_seconds": round(gen_seconds, 3),
        "terms": spec_terms,
        "removed_term": removed_term,
    }


def _task_sort_key(entry: dict) -> tuple[int, int, int, str]:
    """按 (S, d_flag, L, task_id) 稳定排序，便于汇总表阅读。"""
    s_num = int(str(entry["S"])[1:])
    l_num = int(str(entry["L"])[1:])
    d_flag = int(entry.get("d_flag", 0 if entry.get("d", 0) == 0 else 1))
    return (s_num, d_flag, l_num, str(entry["task_id"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 wspb 难度扫描任务集与 summary.json。")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="只生成指定规模档（逗号分隔，如 S1,S2,S3）；默认生成全部 S1–S5。",
    )
    parser.add_argument(
        "--levels",
        type=str,
        default=None,
        help="只生成指定可读性档（逗号分隔，如 L0,L1,L2）；默认生成全部三档。",
    )
    parser.add_argument(
        "--m",
        type=int,
        default=DEFAULT_M,
        help="每个任务的版本数（默认 8）。",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="输出目录（默认 <项目根>/data/sweep）。",
    )
    args = parser.parse_args()

    # CPU 单线程在小规模全连接块上更快且完全可复现
    torch.set_num_threads(1)

    scales = _parse_only_scales(args.only)
    levels = _parse_levels(args.levels)

    project_root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir is not None else (project_root / "data" / "sweep")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    # 分批跑（指定 --only 或 --levels）时保留已有 summary.json 中的其他任务记录
    summary_tasks: dict[str, dict] = {}
    if (args.only is not None or args.levels is not None) and summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and isinstance(existing.get("tasks"), dict):
            summary_tasks.update(existing["tasks"])

    t_all = time.perf_counter()
    generated_count = 0

    for scale in scales:
        specs = generate_sweep_specs(scale, n_tasks=TASKS_PER_SCALE)
        decoy_flags = (0, 1) if scale in DECOY_SWEEP_SCALES else (0,)

        for decoy_flag in decoy_flags:
            for level in levels:
                t_cell = time.perf_counter()
                for spec in specs:
                    t0 = time.perf_counter()
                    task, meta = make_sweep_task_with_meta(
                        scale,
                        level,
                        spec,
                        decoy_flag=decoy_flag,
                        m=args.m,
                    )
                    dt = time.perf_counter() - t0

                    task.save(out_dir / f"{task.task_id}.pkl")
                    entry = summarize_sweep_task(
                        task,
                        scale=scale,
                        level=level,
                        decoy_flag=decoy_flag,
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
                        f"d={entry['d']} k={entry['k']} log10C={entry['log10_C_H_k']:.2f} "
                        f"oracle={entry['oracle']:.3f} white={entry['white_prompt_chars']}ch "
                        f"skip={entry['skipped_seeds']} ({dt:.2f}s)",
                        flush=True,
                    )
                cell_dt = time.perf_counter() - t_cell
                print(
                    f"--- Cell {scale}_{level}_d{decoy_flag} done in {cell_dt:.2f}s ---",
                    flush=True,
                )
                # 每完成一个格子立即刷新 summary.json，避免分批或长跑中断丢失记录
                ordered_now = {
                    tid: summary_tasks[tid]
                    for tid in sorted(summary_tasks, key=lambda k: _task_sort_key(summary_tasks[k]))
                }
                summary_path.write_text(
                    json.dumps(
                        {
                            "n_tasks": len(ordered_now),
                            "bound_qs": list(BOUND_QS),
                            "tasks": ordered_now,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )

    ordered_tasks = {
        tid: summary_tasks[tid]
        for tid in sorted(summary_tasks, key=lambda k: _task_sort_key(summary_tasks[k]))
    }
    summary_payload = {
        "n_tasks": len(ordered_tasks),
        "bound_qs": list(BOUND_QS),
        "tasks": ordered_tasks,
    }
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    total_dt = time.perf_counter() - t_all
    print(
        f"Done: generated {generated_count} tasks (total in summary: {len(ordered_tasks)}) "
        f"to {out_dir} in {total_dt:.2f}s."
    )


if __name__ == "__main__":
    main()
