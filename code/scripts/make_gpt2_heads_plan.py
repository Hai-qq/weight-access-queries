"""生成 GPT-2 头实验主计划、全量 calib 冒烟计划或一次报错重跑计划。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from make_r45pair_plan import ROOT, read_result, retry_rows

EXP = "gpt2_heads_llm"
SMOKE_EXP = "gpt2_heads_smoke"
EDITORS = {"eg": "agy:gemini-4-neon-xhigh", "ec": "claude:claude-opus-5-5:max"}


def plan_row(circuit: str, design: str, arm: str, editor_key: str, rep: str, version: int) -> dict:
    split = {"main": "eval", "plain": "eval_plain", "smoke": "calib_full"}[design]
    return {
        "session_id": f"g2h_{circuit}_{design}_{arm}_{editor_key}_{rep}",
        "task_path": f"data/gpt2_heads/{circuit}_{split}.json",
        "version_idx": version,
        "condition": f"{arm}_tools",
        "q": 0,
        "editor": EDITORS[editor_key],
        "circuit": circuit,
        "design_condition": design,
        "arm": arm,
        "editor_key": editor_key,
        "rep": rep,
    }


def main_rows() -> list[dict]:
    rows = []
    repeats: Counter[tuple[str, str, str, str]] = Counter()
    slots = (("gt", "black"), ("ioi", "white"), ("gt", "white"), ("ioi", "black"))
    plain_editors = {0: ("eg", "ec"), 2: ("ec", "eg"), 4: ("eg", "eg")}

    def add(circuit: str, design: str, arm: str, editor: str) -> None:
        key = circuit, design, arm, editor
        rep = "abcd"[repeats[key]]
        repeats[key] += 1
        rows.append(plan_row(*key, rep, len(rows)))

    for round_index in range(6):
        for slot_index, (circuit, arm) in enumerate(slots):
            editor = "ec" if (round_index + slot_index) % 3 == 1 else "eg"
            add(circuit, "main", arm, editor)
            # 把对照插入主条件的半轮处，两种电路保持交替。
            if slot_index == 1 and round_index in plain_editors:
                for plain_circuit, plain_editor in zip(("gt", "ioi"), plain_editors[round_index]):
                    add(plain_circuit, "plain", "black", plain_editor)
    return rows


def smoke_rows() -> list[dict]:
    slots = (("gt", "black", "eg"), ("ioi", "white", "eg"),
             ("gt", "white", "ec"), ("ioi", "black", "ec"))
    return [
        plan_row(circuit, "smoke", arm, editor, "a", version)
        for version, (circuit, arm, editor) in enumerate(slots)
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="结果根目录")
    parser.add_argument("--out", type=Path, help="指定输出计划路径")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retry", action="store_true", help="为尚未重跑的主计划报错会话生成计划")
    mode.add_argument("--smoke", action="store_true", help="生成四个全量 calib 冒烟会话")
    args = parser.parse_args(argv)

    exp_dir = ROOT / args.runs_dir / (SMOKE_EXP if args.smoke else EXP)
    main_plan = exp_dir / "plan.jsonl"
    out = ROOT / args.out if args.out is not None else main_plan
    if args.retry:
        if not main_plan.is_file():
            parser.error(f"主计划不存在：{main_plan}")
        rows = [
            row for row in retry_rows(main_plan, exp_dir)
            if read_result(exp_dir, row["session_id"]) is None
        ]
        if args.out is None:
            out = exp_dir / "plan_retry.jsonl"
    else:
        rows = smoke_rows() if args.smoke else main_rows()
    # 固定换行字节，让 Mac 和 Windows 生成的计划可核对同一哈希。
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                   encoding="utf-8", newline="\n")
    print(f"写了 {len(rows)} 个会话到 {out}")


if __name__ == "__main__":
    main()
