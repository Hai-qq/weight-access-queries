"""生成 R5 两臂配对扩样主计划或一次报错重跑计划。"""

from __future__ import annotations

import argparse
from pathlib import Path

from make_black_tools_plan import EDITOR
from make_r45pair_plan import ROOT, read_result, retry_rows, write_plan

EXP = "r5expand"
EDITORS = {"eg": EDITOR, "ec": "claude:claude-opus-5-5:max"}
VERSION = 1
BLACK_BUDGET = 20000


def main_rows() -> list[dict]:
    rows = []
    for spec in range(1, 9):
        directory = "redundant_r45" if spec <= 4 else "redundant_r5new"
        task_path = f"data/{directory}/red_S4_R1_r5_{spec:02d}.pkl"
        for editor, repeats in (("eg", ("a", "b")), ("ec", ("a",))):
            for repeat in repeats:
                common = dict(task_path=task_path, version_idx=VERSION, q=0, editor=EDITORS[editor])
                prefix = f"r5x_{spec:02d}_v{VERSION}_{editor}"
                rows.append(dict(
                    common, session_id=f"{prefix}_white_{repeat}", condition="white_tools_file",
                ))
                rows.append(dict(
                    common, session_id=f"{prefix}_black_{repeat}", condition="black_tools",
                    query_mode="raw", query_budget=BLACK_BUDGET,
                ))
    return rows


def write_experiment_plan(exp: str, rows: list[dict], description: str, argv: list[str] | None) -> None:
    exp_dir = ROOT / "runs" / exp
    main_plan = exp_dir / "plan.jsonl"
    retry_plan = exp_dir / "plan_retry.jsonl"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, help="指定输出计划路径")
    parser.add_argument("--retry", action="store_true", help="读取主计划，为尚未重跑的报错会话生成计划")
    args = parser.parse_args(argv)
    if args.retry:
        if not main_plan.is_file():
            parser.error(f"主计划不存在：{main_plan}")
        rows = [
            row for row in retry_rows(main_plan, exp_dir)
            if read_result(exp_dir, row["session_id"]) is None
        ]
    out = ROOT / args.out if args.out is not None else retry_plan if args.retry else main_plan
    write_plan(out, rows)


def main(argv: list[str] | None = None) -> None:
    write_experiment_plan(EXP, main_rows(), __doc__, argv)


if __name__ == "__main__":
    main()
