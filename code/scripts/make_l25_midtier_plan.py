"""生成 S4 L2.5 中间两档主计划或一次报错重跑计划。"""

from __future__ import annotations

from make_black_tools_plan import EDITOR
from make_r5expand_plan import write_experiment_plan

EXP = "l25_midtier"
SPECS = (
    "01", "02", "03", "04", "05c1", "05c3", "06c1", "06c3",
    "08c1", "08c3", "09c1", "09c3", "10c1", "10c3", "11c1", "11c3",
)
VERSION = 0
BUDGETS = {"round": 20000, "acc": 100000}


def main_rows() -> list[dict]:
    rows = []
    for spec in SPECS:
        name = f"S4_L25_d0_{spec}"
        for mode, budget in BUDGETS.items():
            rows.append({
                "session_id": f"l25m_{name}_v{VERSION}_{mode}",
                "task_path": f"data/sweep/sweep_{name}.pkl",
                "version_idx": VERSION,
                "editor": EDITOR,
                "condition": "black_tools",
                "q": 0,
                "query_mode": mode,
                "query_budget": budget,
            })
    return rows


def main(argv: list[str] | None = None) -> None:
    write_experiment_plan(EXP, main_rows(), __doc__, argv)


if __name__ == "__main__":
    main()
