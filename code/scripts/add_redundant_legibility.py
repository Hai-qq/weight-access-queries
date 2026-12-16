"""给已生成的 R0、R1 汇总条目补算逐版本激活 AUC。"""

from __future__ import annotations

import json
from pathlib import Path

from wspb.families.redundant_trained import activation_legibility_auc
from wspb.tasks import load_task

from make_redundant_tasks import update_summary
from run_blackbox import build_decomposition


def main() -> None:
    task_dir = Path(__file__).resolve().parents[1] / "data" / "redundant"
    path = task_dir / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    updates = {}
    for task_id, entry in summary["tasks"].items():
        if entry["R"] not in ("R0", "R1"):
            continue
        task = load_task(task_dir / f"{task_id}.pkl")
        decomposition = build_decomposition(task, entry)
        removed_effects = decomposition.E[list(decomposition.removed_rows)]
        updates[task_id] = {
            "legibility_auc_act": [
                activation_legibility_auc(net, task.inputs, removed_effects, solution)
                for net, solution in zip(task.versions, task.solutions, strict=True)
            ]
        }
    update_summary(path, updates)
    print(f"Updated legibility_auc_act for {len(updates)} R0/R1 tasks.")


if __name__ == "__main__":
    main()
