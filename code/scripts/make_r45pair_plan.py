"""生成 R4/R5 两臂配对的主计划、一次报错重跑计划和追加计划。

追加计划另用实验名 r45pair_b20k、--timeout 7200 运行。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from analyze_black_tools import ELIGIBLE, outcome
from analyze_sweep import ROOT, classify_result
from make_black_tools_plan import EDITOR

RETRY_SUFFIX = "_retry1"
FOLLOWUP_SUFFIX = "_b20k"
MAIN_BUDGET = 2000
FOLLOWUP_BUDGET = 20000


def scored_task_paths(data_dir: Path) -> list[Path]:
    """按预注册顺序列出全部计分规格。"""
    paths = []
    for scale, r, count in (("S4", 5, 8), ("S4", 4, 4), ("S3", 4, 4), ("S3", 5, 4)):
        for spec in range(1, count + 1):
            directory = "redundant_r5new" if spec > 4 else "redundant_r45"
            paths.append(data_dir / directory / f"red_{scale}_R1_r{r}_{spec:02d}.pkl")
    return paths


def plan_row(task_path: Path, condition: str, *, followup: bool = False) -> dict:
    row = {
        "session_id": f"{task_path.stem}_v0_{condition}_q0",
        "task_path": str(task_path.resolve(strict=True)),
        "version_idx": 0,
        "condition": condition,
        "q": 0,
        "editor": EDITOR,
    }
    if condition == "black_tools":
        row["query_budget"] = FOLLOWUP_BUDGET if followup else MAIN_BUDGET
    if followup:
        row["session_id"] += FOLLOWUP_SUFFIX
    return row


def main_rows(data_dir: Path) -> list[dict]:
    rows = []
    for path in scored_task_paths(data_dir):
        white_condition = "white_tools_file" if path.stem.startswith("red_S4_") else "white_tools"
        rows.extend((plan_row(path, white_condition), plan_row(path, "black_tools")))
    return rows


@dataclass(frozen=True)
class SessionResult:
    path: Path
    result: dict
    category: str

    @property
    def eligible(self) -> bool:
        return self.category in ELIGIBLE

    @property
    def success(self) -> bool:
        return outcome(self.result, self.category) == "成"


def read_result(exp_dir: Path, session_id: str) -> SessionResult | None:
    path = exp_dir / session_id / "result.json"
    if not path.is_file():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    return SessionResult(path, result, classify_result(result))


def effective_result(exp_dir: Path, session_id: str) -> SessionResult | None:
    """原会话报错时改用重跑结果；还没重跑就当没跑完（返回 None），判定报「未定」而不是先把它剔掉。"""
    original = read_result(exp_dir, session_id)
    if original is not None and original.category == "error" and not session_id.endswith(RETRY_SUFFIX):
        return read_result(exp_dir, session_id + RETRY_SUFFIX)
    return original


def retry_rows(plan: Path, exp_dir: Path) -> list[dict]:
    rows = []
    for line in plan.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        session_id = row["session_id"]
        result = read_result(exp_dir, session_id)
        if result is None:
            print(f"未跑完，跳过 {session_id}")
        elif result.category == "error" and not session_id.endswith(RETRY_SUFFIX):
            rows.append({**row, "session_id": session_id + RETRY_SUFFIX})
    return rows


def followup_rows(data_dir: Path, exp_dir: Path) -> list[dict]:
    rows = []
    for path in scored_task_paths(data_dir):
        original_id = plan_row(path, "black_tools")["session_id"]
        result = effective_result(exp_dir, original_id)
        if result is not None and result.eligible and not result.success:
            rows.append(plan_row(path, "black_tools", followup=True))
    return rows


def write_plan(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"写了 {len(rows)} 个会话到 {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("main", help="生成 40 行主实验计划")
    retry = subcommands.add_parser("retry", help="生成报错会话的一次重跑计划")
    retry.add_argument("--plan", type=Path, required=True)
    followup = subcommands.add_parser("followup", help="生成预算 20000 的追加计划")
    for command in (retry, followup):
        command.add_argument("--exp", required=True)
        command.add_argument("--runs-dir", type=Path, default=Path("runs"))
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "main":
        write_plan(ROOT / "data/plans/r45pair.jsonl", main_rows(ROOT / "data"))
    elif args.command == "retry":
        write_plan(args.out, retry_rows(args.plan, args.runs_dir / args.exp))
    else:
        write_plan(args.out, followup_rows(ROOT / "data", args.runs_dir / args.exp))


if __name__ == "__main__":
    main()
