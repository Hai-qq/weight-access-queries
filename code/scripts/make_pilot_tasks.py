"""生成全部 50 个试点任务（2 个 toy_sum4 + 4 档规则族各 12 个）与汇总表。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from wspb.bound import blind_curve, oracle_rate
from wspb.families.rules_constructed import PILOT_RULE_SPECS, make_rules_constructed_task
from wspb.families.rules_modular import train_modular_task_with_meta
from wspb.families.rules_scaled import make_rules_scaled_task
from wspb.families.rules_trained import best_partial_per_version, train_rules_task_with_meta
from wspb.families.toy_sum4 import make_toy_sum4
from wspb.tasks import EditTask

Q_MAX = 5
M_RULES = 8
CONSTRUCTED_BASE_SEED = 2000
SCALED_BASE_SEED = 3000
MODULAR_BASE_SEED = 4000
MODULAR_SEED_STRIDE = 2000
TRAINED_BASE_SEED = 1000
TRAINED_SEED_STRIDE = 100


def summarize_task(
    task: EditTask,
    *,
    skipped_seeds: list[int],
    q_max: int = Q_MAX,
    include_best_partial: bool = False,
) -> dict:
    """计算单个任务的盲改上限、oracle_rate 及各版本合格补丁数量。"""
    s_sets = task.success_sets()
    n_candidates = len(task.candidates)
    curve = blind_curve(s_sets, n_candidates, q_max)
    entry: dict = {
        "task_id": task.task_id,
        "family": task.family,
        "n_inputs": task.n_inputs,
        "hidden_dim": task.versions[0].hidden_dims[0],
        "m": len(task.versions),
        "n_candidates": n_candidates,
        "allowed": task.allowed,
        "target_acc": task.target_acc,
        "protect_acc": task.protect_acc,
        "oracle_rate": oracle_rate(s_sets),
        "blind_curve": curve,
        "valid_patches_per_version": [len(s) for s in s_sets],
        "skipped_seeds": list(skipped_seeds),
    }
    if include_best_partial:
        entry["best_partial"] = best_partial_per_version(task)
    return entry


def main() -> None:
    # 单线程在极小全连接矩阵上通常比多线程更快且完全确定
    torch.set_num_threads(1)

    project_root = Path(__file__).resolve().parents[1]
    out_dir = project_root / "data" / "pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_tasks: dict[str, dict] = {}
    t0 = time.perf_counter()

    # 1. toy_sum4 两个变体
    for allow_in in (False, True):
        task = make_toy_sum4(allow_zero_inputs=allow_in)
        task.save(out_dir / f"{task.task_id}.pkl")
        entry = summarize_task(task, skipped_seeds=[])
        summary_tasks[task.task_id] = entry
        print(
            f"[{task.task_id}] m={entry['m']} cand={entry['n_candidates']} "
            f"oracle={entry['oracle_rate']:.3f} curve={entry['blind_curve']}"
        )

    # 2. 12 个 rules_constructed 任务（L0）
    for spec in PILOT_RULE_SPECS:
        task = make_rules_constructed_task(
            spec,
            m=M_RULES,
            seed=CONSTRUCTED_BASE_SEED + spec.index,
        )
        task.save(out_dir / f"{task.task_id}.pkl")
        entry = summarize_task(task, skipped_seeds=[])
        summary_tasks[task.task_id] = entry
        print(
            f"[{task.task_id}] m={entry['m']} H={entry['hidden_dim']} k={entry['allowed']['zero_units_max']} "
            f"cand={entry['n_candidates']} oracle={entry['oracle_rate']:.3f} blind0={entry['blind_curve'][0]:.3f}"
        )

    # 3. 12 个 rules_scaled 任务（L1）
    for spec in PILOT_RULE_SPECS:
        task = make_rules_scaled_task(
            spec,
            m=M_RULES,
            seed=SCALED_BASE_SEED + spec.index,
        )
        task.save(out_dir / f"{task.task_id}.pkl")
        entry = summarize_task(task, skipped_seeds=[])
        summary_tasks[task.task_id] = entry
        print(
            f"[{task.task_id}] m={entry['m']} H={entry['hidden_dim']} k={entry['allowed']['zero_units_max']} "
            f"cand={entry['n_candidates']} oracle={entry['oracle_rate']:.3f} blind0={entry['blind_curve'][0]:.3f}"
        )

    # 4. 12 个 rules_modular 任务（L2）
    for idx, spec in enumerate(PILOT_RULE_SPECS):
        t_task = time.perf_counter()
        task, meta = train_modular_task_with_meta(
            spec,
            m=M_RULES,
            base_seed=MODULAR_BASE_SEED + idx * MODULAR_SEED_STRIDE,
        )
        task.save(out_dir / f"{task.task_id}.pkl")
        entry = summarize_task(task, skipped_seeds=meta["skipped_seeds"])
        summary_tasks[task.task_id] = entry
        dt = time.perf_counter() - t_task
        print(
            f"[{task.task_id}] m={entry['m']} H={entry['hidden_dim']} k={entry['allowed']['zero_units_max']} "
            f"cand={entry['n_candidates']} oracle={entry['oracle_rate']:.3f} blind0={entry['blind_curve'][0]:.3f} "
            f"valid={entry['valid_patches_per_version']} skipped={len(entry['skipped_seeds'])} ({dt:.1f}s)"
        )

    # 5. 12 个 rules_trained 任务（L3，仅作参照，附 best_partial）
    for idx, spec in enumerate(PILOT_RULE_SPECS):
        t_task = time.perf_counter()
        task, meta = train_rules_task_with_meta(
            spec,
            m=M_RULES,
            base_seed=TRAINED_BASE_SEED + idx * TRAINED_SEED_STRIDE,
        )
        task.save(out_dir / f"{task.task_id}.pkl")
        entry = summarize_task(
            task,
            skipped_seeds=meta["skipped_seeds"],
            include_best_partial=True,
        )
        summary_tasks[task.task_id] = entry
        dt = time.perf_counter() - t_task
        print(
            f"[{task.task_id}] m={entry['m']} H={entry['hidden_dim']} cand={entry['n_candidates']} "
            f"oracle={entry['oracle_rate']:.3f} blind0={entry['blind_curve'][0]:.3f} "
            f"valid={entry['valid_patches_per_version']} skipped={len(entry['skipped_seeds'])} ({dt:.1f}s)"
        )

    summary = {
        "q_max": Q_MAX,
        "n_tasks": len(summary_tasks),
        "tasks": summary_tasks,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total_dt = time.perf_counter() - t0
    print(f"Done: wrote {len(summary_tasks)} tasks and {summary_path} in {total_dt:.1f}s.")


if __name__ == "__main__":
    main()
