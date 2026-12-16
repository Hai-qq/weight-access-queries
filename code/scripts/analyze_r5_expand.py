"""描述 R5 两臂配对扩样并按预注册判定 X1–X5。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import islice
from math import inf
from pathlib import Path
from statistics import median

from analyze_black_tools import read_jsonl, table_row
from analyze_r45_pair import load_baselines, sign_p
from make_r45pair_plan import RETRY_SUFFIX, SessionResult, effective_result, read_result
from make_r5expand_plan import BLACK_BUDGET, EDITORS, EXP, ROOT, VERSION, main_rows
from wspb.tasks import load_task

PREREG = "2026-12-05_r5_pair_expand.md"
PAIR_BUDGET = 2000
CURVE_BUDGETS = (1000, PAIR_BUDGET, 5000, 10000, BLACK_BUDGET)
CATEGORY_NAMES = {"valid": "有效", "invalid": "无效", "error": "报错", "exhausted": "耗尽"}
METRIC_COLUMNS = ("成败", "N", "拒绝数", "工具调用数", "输出 token", "用时（秒）",
                  "PC 脚本运行次数", "PC 墙钟秒", "PC CPU 秒")


@dataclass(frozen=True)
class Session:
    plan: dict
    result: SessionResult | None
    missing_id: str | None = None

    @property
    def sid(self) -> str:
        return self.plan["session_id"]

    @property
    def task_id(self) -> str:
        return Path(self.plan["task_path"]).stem

    @property
    def eligible(self) -> bool:
        return self.result is not None and self.result.eligible

    @property
    def n(self) -> int | float | None:
        if self.result is None or not self.result.eligible:
            return None
        if not self.result.success:
            return inf
        if self.plan["condition"] == "white_tools_file":
            return 0
        return self.result.result.get("n_queries")

    def solved_by(self, budget: int) -> bool:
        n = self.n
        return n is not None and n <= budget


def load_sessions(exp_dir: Path, rows: list[dict]) -> list[Session]:
    sessions = []
    for row in rows:
        sid = row["session_id"]
        result = effective_result(exp_dir, sid)
        missing_id = None
        if result is None:
            missing_id = sid + RETRY_SUFFIX if read_result(exp_dir, sid) is not None else sid
        sessions.append(Session(row, result, missing_id))
    return sessions


def pending(sessions: list[Session]) -> list[str]:
    missing = [session.missing_id for session in sessions if session.missing_id is not None]
    missing.extend(f"{session.sid} 的 N" for session in sessions if session.eligible and session.n is None)
    return missing


def verdict_line(name: str, status: str, details: str) -> str:
    return f"{name} {status}（{details}）"


def pending_line(name: str, missing: list[str]) -> str:
    return verdict_line(name, "未定", "缺 " + "、".join(missing))


def number(value: object) -> str:
    if value is None:
        return "—"
    if value == inf:
        return "+∞"
    return str(value) if not isinstance(value, float) else f"{value:g}"


def metric_cells(session: Session) -> tuple[str, ...]:
    result = session.result
    if result is None:
        return ("未定",) + ("—",) * (len(METRIC_COLUMNS) - 1)
    data = result.result
    category = CATEGORY_NAMES[result.category]
    if result.eligible:
        category += "·成功" if result.success else "·失败"
    if result.path.parent.name.endswith(RETRY_SUFFIX):
        category += "（重跑）"
    audit = data.get("tool_audit") or {}
    calls = audit.get("n_tool_calls")
    if calls is None and data.get("tool_calls") is not None:
        calls = len(data["tool_calls"])
    remote = data.get("remote_compute") or {}
    metrics = (
        session.n, data.get("n_queries_rejected"), calls, (data.get("usage") or {}).get("output_tokens"),
        data.get("duration_s"), remote.get("n_runs"), remote.get("wall_s_total"), remote.get("cpu_s_total"),
    )
    return (category, *map(number, metrics))


def query_log(result: SessionResult) -> Path:
    return result.path.with_name(result.result.get("query_log") or "queries.jsonl")


@cache
def task_width(path: Path, version: int) -> int:
    return load_task(path).versions[version].hidden_dims[0]


def starts_with_singletons(session: Session) -> str:
    if session.result is None:
        return "—"
    log = query_log(session.result)
    task_path = ROOT / session.plan["task_path"]
    if not log.is_file() or not task_path.is_file():
        return "—"
    width = task_width(task_path, session.plan["version_idx"])
    with log.open(encoding="utf-8") as stream:
        entries = (line for line in stream if line.strip())
        # 只读取开头所需的查询，拒绝的查询不占位置。
        accepted = (entry for line in entries if (entry := json.loads(line))["accepted"])
        prefix = list(islice(accepted, width + 1))
    expected = {(), *((unit,) for unit in range(width))}
    return "是" if {tuple(entry["zero_units"]) for entry in prefix} == expected else "否"


def n_values(sessions: list[Session]) -> list[int | float]:
    return [n for session in sessions if (n := session.n) is not None]


def curve_cells(sessions: list[Session], budgets: tuple[int, ...]) -> tuple[str, ...]:
    known = n_values(sessions)
    return tuple(f"{sum(n <= budget for n in known)}/{len(known)}" for budget in budgets)


def quartile(values: list[int | float], quarter: int) -> int | float | None:
    """在排序后的样本上按百分位线性插值，保留正无穷。"""
    if not values:
        return None
    values = sorted(values)
    index, remainder = divmod((len(values) - 1) * quarter, 4)
    low = values[index]
    if remainder == 0:
        return low
    high = values[index + 1]
    return inf if high == inf else low + (high - low) * remainder / 4


def lean_baselines(runs_dir: Path) -> dict[str, int | float]:
    return {
        row["task_id"]: row["queries"] if row["success"] else inf
        for row in read_jsonl(runs_dir / "distilled" / "results.jsonl")
        if row["variant"] == "lean" and row["budget"] == BLACK_BUDGET and row["version_idx"] == VERSION
    }


def paired_counts(pairs: list[tuple[Session, Session]]) -> tuple[int, int, int, int, int]:
    eligible = [(white, black) for white, black in pairs if white.eligible and black.eligible]
    a = sum(white.solved_by(0) and not black.solved_by(PAIR_BUDGET) for white, black in eligible)
    r = sum(black.solved_by(PAIR_BUDGET) and not white.solved_by(0) for white, black in eligible)
    invalid = sum(
        any(session.result is not None and session.result.category == "invalid" for session in pair)
        for pair in pairs
    )
    return a, r, len(eligible), invalid, len(pairs) - len(eligible) - invalid


def x2_verdict(pairs: list[tuple[Session, Session]], missing: list[str]) -> tuple[str, str]:
    if missing:
        return pending_line("X2", missing), "未定"
    a, r, eligible, invalid, errors = paired_counts(pairs)
    status = "成立" if a >= 15 and r <= 1 else "部分成立" if a >= 10 and r <= 3 else "不成立"
    per_editor = []
    for editor, label in (("eg", "E-G"), ("ec", "E-C")):
        editor_pairs = [pair for pair in pairs if pair[0].plan["editor"] == EDITORS[editor]]
        editor_a, editor_r, editor_n, _, _ = paired_counts(editor_pairs)
        per_editor.append(f"{label} A={editor_a}，R={editor_r}，有效 {editor_n} 对")
    details = (f"A={a}，R={r}，有效 {eligible} 对，无效 {invalid} 对，报错 {errors} 对，"
               f"双侧精确符号检验 p={sign_p(a, r):.6g}；" + "；".join(per_editor))
    return verdict_line("X2", status, details), status


def verdicts(sessions: list[Session], lean: dict[str, int | float]) -> list[str]:
    whites, blacks = sessions[::2], sessions[1::2]
    eg_white, ec_white = ([s for s in whites if s.plan["editor"] == editor] for editor in EDITORS.values())
    eg_black, ec_black = ([s for s in blacks if s.plan["editor"] == editor] for editor in EDITORS.values())

    g, c = (sum(s.solved_by(0) for s in arm) for arm in (eg_white, ec_white))
    x1 = "成立" if g >= 14 and c >= 6 else "部分成立" if g >= 12 and c >= 5 else "不成立"
    lines = [pending_line("X1", missing) if (missing := pending(whites)) else verdict_line(
        "X1", x1, f"E-G {g}/{sum(s.eligible for s in eg_white)}，E-C {c}/{sum(s.eligible for s in ec_white)}",
    )]
    x2_line, x2 = x2_verdict(list(zip(whites, blacks, strict=True)), pending(sessions))
    lines.append(x2_line)

    early = sum(s.solved_by(PAIR_BUDGET) for s in eg_black)
    late = sum(s.solved_by(BLACK_BUDGET) for s in eg_black)
    x3 = ("不成立", "部分成立", "成立")[(early <= 6) + (late >= 14)]
    n_eg = sum(s.eligible for s in eg_black)
    lines.append(pending_line("X3", missing) if (missing := pending(eg_black)) else verdict_line(
        "X3", x3, f"2,000 次内 {early}/{n_eg}，20,000 次内 {late}/{n_eg}",
    ))

    count = sum(s.solved_by(BLACK_BUDGET) for s in ec_black)
    x4 = "成立" if count >= 6 else "部分成立" if count >= 4 else "不成立"
    lines.append(pending_line("X4", missing) if (missing := pending(ec_black)) else verdict_line(
        "X4", x4, f"20,000 次内 {count}/{sum(s.eligible for s in ec_black)}",
    ))

    task_ids = list(dict.fromkeys(s.task_id for s in eg_black))
    missing = pending(eg_black) + [f"lean {task_id}" for task_id in task_ids if task_id not in lean]
    eg_values = n_values(eg_black)
    if missing:
        lines.append(pending_line("X5", missing))
    elif not eg_values:
        lines.append(verdict_line("X5", "未定", "E-G 不读权重臂有效会话 0"))
    else:
        eg_median, lean_median = median(eg_values), median(lean[task_id] for task_id in task_ids)
        x5 = "成立" if eg_median >= lean_median else "不成立"
        lines.append(verdict_line("X5", x5, f"E-G N 中位 {number(eg_median)}，lean 中位 {number(lean_median)}"))

    conclusions = {
        "成立": "正文 C2 的配对结论扩到两个编辑者、两个版本、重复会话",
        "部分成立": "照实报告，正文写明条件",
        "不成立": "先查泄漏（工作目录、查询日志、PC 侧护栏违规记录、工具审计），确认无泄漏后将配对结论改弱",
        "未定": "等待 X2 所需结果齐备",
    }
    lines.append(verdict_line("总结论", x2, conclusions[x2]))
    return lines


def black_description(sessions: list[Session]) -> list[str]:
    columns = ("编辑者", *map(str, CURVE_BUDGETS), "N 中位", "N 第一四分位", "N 第三四分位")
    lines = ["不读权重臂预算曲线（成功数/可计入会话数）",
             table_row(*columns), table_row(*(["---"] * len(columns)))]
    eg_by_task = defaultdict(list)
    for editor, label in (("eg", "E-G"), ("ec", "E-C")):
        group = [s for s in sessions if s.plan["editor"] == EDITORS[editor] and s.plan["condition"] == "black_tools"]
        values = n_values(group)
        lines.append(table_row(label, *curve_cells(group, CURVE_BUDGETS),
                               number(median(values) if values else None),
                               number(quartile(values, 1)), number(quartile(values, 3))))
        if editor == "eg":
            for session in group:
                eg_by_task[session.task_id].append(session.n)
    differences = []
    both_failed = 0
    for repeats in eg_by_task.values():
        if len(repeats) != 2 or None in repeats:
            continue
        a, b = repeats
        if a == b == inf:
            both_failed += 1
        else:
            differences.append(abs(a - b))
    lines.append(f"E-G 两次重复的 |a − b| 中位 {number(median(differences) if differences else None)}"
                 f"（可计算 {len(differences)} 对，两次均失败、差值未定义 {both_failed} 对）")
    return lines


def build_report(runs_dir: Path, exp: str) -> str:
    exp_dir = runs_dir / exp
    smoke = exp == f"{EXP}_smoke"
    sessions = load_sessions(exp_dir, read_jsonl(exp_dir / "plan.jsonl") if smoke else main_rows())
    columns = ("会话", *METRIC_COLUMNS, "开头逐个清零 H 个单元")
    lines = [f"# R5 两臂配对扩样 {exp}", "", table_row(*columns), table_row(*(["---"] * len(columns)))]
    for session in sessions:
        lines.append(table_row(session.sid, *metric_cells(session), starts_with_singletons(session)))
    lines.extend(("", "读权重臂的本地模拟量见逐会话的 PC 脚本运行次数与 PC CPU 秒。", ""))
    lines.extend(black_description(sessions))

    baselines = load_baselines(runs_dir)
    lean = lean_baselines(runs_dir)
    methods = ("raw_group_test", "raw_group_shrink")
    lines.extend(("", "同版本脚本参照（查询数）", table_row("规格", "版本", *methods, "lean"),
                  table_row(*(["---"] * 5))))
    for task_id, version in dict.fromkeys((s.task_id, s.plan["version_idx"]) for s in sessions):
        cells = [baseline.display() if (baseline := baselines.get((task_id, version, method))) else "—"
                 for method in methods]
        lines.append(table_row(task_id, version, *cells, number(lean.get(task_id) if version == VERSION else None)))

    lines.extend(("", f"预注册判定（{PREREG}）"))
    if smoke:
        lines.extend(verdict_line(name, "未定", "冒烟会话不计分") for name in ("X1", "X2", "X3", "X4", "X5", "总结论"))
    else:
        lines.extend(verdicts(sessions, lean))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", default=EXP, help="结果子目录名")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="结果根目录")
    args = parser.parse_args(argv)
    print(build_report(ROOT / args.runs_dir, args.exp), end="")


if __name__ == "__main__":
    main()
