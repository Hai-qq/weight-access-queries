"""为 data/sweep/ 下全部任务逐版本计算 legibility_auc，写入 summary.json 对应条目。

只新增（或刷新）各条目的 legibility_auc 字段，其余所有字段保持原样不动。

用法：
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/add_legibility.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from wspb.legibility import legibility_auc
from wspb.tasks import load_task


def add_legibility_to_summary(sweep_dir: Path) -> dict[str, list[float]]:
    """遍历 sweep_dir/summary.json 中全部任务，计算各版本 legibility_auc 并原地写回。

    返回按可读性档 L 分组的所有版本 AUC 列表，供调用方汇总打印。
    """
    summary_path = sweep_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"summary.json not found in {sweep_dir}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tasks_dict = summary.get("tasks")
    if not isinstance(tasks_dict, dict):
        raise ValueError(f"Unexpected summary.json format in {summary_path}: missing 'tasks' dict.")

    by_level: dict[str, list[float]] = defaultdict(list)
    updated = 0
    missing = 0

    for task_id, entry in tasks_dict.items():
        pkl_path = sweep_dir / f"{task_id}.pkl"
        if not pkl_path.is_file():
            print(f"[WARN] Missing pkl for {task_id}: {pkl_path}", flush=True)
            missing += 1
            continue

        task = load_task(pkl_path)
        if task.solutions is None:
            aucs: list[float] | None = None
        else:
            aucs = []
            for v_idx in range(len(task.versions)):
                val = legibility_auc(task, v_idx)
                aucs.append(val)  # type: ignore[arg-type]
                if val is not None:
                    by_level[str(entry.get("L", "?"))].append(val)

        # 只写入 legibility_auc 字段，不动其他字段
        entry["legibility_auc"] = aucs
        updated += 1

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Updated legibility_auc for {updated} tasks (missing pkl: {missing}) in {summary_path}")
    return dict(by_level)


def main() -> None:
    parser = argparse.ArgumentParser(description="为 data/sweep/ 全部任务计算并写入 legibility_auc。")
    parser.add_argument(
        "--sweep-dir",
        type=Path,
        default=None,
        help="任务目录（默认 <项目根>/data/sweep）。",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    sweep_dir = args.sweep_dir if args.sweep_dir is not None else (project_root / "data" / "sweep")
    by_level = add_legibility_to_summary(sweep_dir)

    print("各档 legibility_auc 平均（全版本）：")
    for lv in sorted(by_level, key=lambda s: 2.5 if s == "L25" else float(s[1:]) if s.startswith("L") else 99.0):
        vals = by_level[lv]
        mean_v = sum(vals) / len(vals)
        print(f"  {lv}: mean={mean_v:.4f} (min={min(vals):.4f}, max={max(vals):.4f}, n_versions={len(vals)})")


if __name__ == "__main__":
    main()
