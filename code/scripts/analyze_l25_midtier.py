"""描述 S4 L2.5 中间两档会话并按预注册判定 M1–M3。"""

from __future__ import annotations

# 手工阅读有效会话的工具调用与提交前的搜索步骤，以最终候选的主要生成方式归类：
# 单单元扫描：遍历单单元清零查询，按各单元的测量结果直接选出候选。
# 回归：对多个查询的反馈拟合回归模型，用估计的单元效应选出候选。
# 贪心：从当前集合出发，反复选反馈最有利的一次增删或交换。
# 区间约束：由取整反馈构造连续值的上下界，用这些约束求出候选。
# 其他：主要步骤可以辨认，但与以上四种操作均不匹配。

import argparse
import json
from collections import Counter
from math import inf
from pathlib import Path
from statistics import median

from analyze_black_tools import read_jsonl, table_row
from analyze_r5_expand import (
    METRIC_COLUMNS, Session, curve_cells, load_sessions, metric_cells, n_values, number,
    pending, pending_line, query_log, verdict_line,
)
from analyze_sweep import ROOT
from make_l25_midtier_plan import BUDGETS, EXP, VERSION, main_rows

PREREG = "2026-12-05_l25_midtier_llm.md"
CURVE_BUDGETS = {
    "round": (1000, 2000, 5000, 10000, BUDGETS["round"]),
    "acc": (1000, 10000, 20000, 50000, BUDGETS["acc"]),
}
MODE_NAMES = {"round": "rounded", "acc": "accuracy"}
BASELINES = ("interval fit", "LS-round", "G-acc")
STRATEGIES = ("单单元扫描", "回归", "贪心", "区间约束", "其他")


def load_script_baselines(runs_dir: Path) -> dict[tuple[str, str], int | float]:
    records = {}
    for path, algorithms in (
        ("round_interval/scored.jsonl", {"deadzone+uniform": "interval fit"}),
        ("feedback_curves/scored.jsonl", {"LS-round": "LS-round", "G-acc": "G-acc"}),
    ):
        for row in read_jsonl(runs_dir / path):
            method = algorithms.get(row["algo"])
            if method is None or row["seed"] != 0 or row["version_idx"] != VERSION:
                continue
            if method == "G-acc" and row["budget"] != 1000000:
                continue
            first = row["first_success"]
            records[row["task_id"], method] = first if first is not None else inf
    return records


def first_success_query(session: Session) -> int | str | None:
    """用查询编号连接日志与保留的答案；无法确认最早成功时用占位符。"""
    result = session.result
    if result is None:
        return None
    count = result.result.get("n_queries")
    if count == 0:
        return None
    log = query_log(result)
    if not log.is_file():
        return "—"

    answer_dirs = [result.path.parent / "answers"]
    if workdir := result.result.get("workdir"):
        answer_dirs.append(Path(workdir) / "answers")
    answer_dirs = [path for path in answer_dirs if path.is_dir()]

    seen = 0
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            entry = json.loads(line)
            if not entry.get("accepted"):
                continue
            seen += 1
            query_id = entry.get("query_id")
            if query_id != seen:
                return "—"
            filename = f"q{query_id:05d}.json"
            answer_path = next((path / filename for path in answer_dirs if (path / filename).is_file()), None)
            if answer_path is None:
                return "—"
            answer = json.loads(answer_path.read_text(encoding="utf-8"))
            if answer.get("query_id") != query_id or not isinstance(answer.get("success"), bool):
                return "—"
            if answer["success"]:
                return query_id
    return None if count == seen else "—"


def strategy_labels(exp_dir: Path) -> dict[str, str]:
    path = exp_dir / "strategy_labels.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def strategy_label(session: Session, labels: dict[str, str]) -> str:
    actual_id = session.result.path.parent.name if session.result is not None else session.sid
    label = labels.get(actual_id, labels.get(session.sid))
    return label if label in STRATEGIES else "未归类"


def verdicts(
    rounded: list[Session], accuracy: list[Session], baselines: dict[tuple[str, str], int | float],
) -> list[str]:
    round_count = sum(session.solved_by(BUDGETS["round"]) for session in rounded)
    m1 = "成立" if round_count >= 12 else "部分成立" if round_count >= 8 else "不成立"
    pending_round = pending(rounded)
    round_n = sum(session.eligible for session in rounded)
    lines = [pending_line("M1", pending_round) if pending_round else verdict_line(
        "M1", m1, f"20,000 次内 {round_count}/{round_n}",
    )]

    paired = [session for session in rounded if session.eligible]
    missing = pending_round + [
        f"interval fit {session.task_id}" for session in paired if (session.task_id, "interval fit") not in baselines
    ]
    if missing:
        lines.append(pending_line("M2", missing))
    else:
        longer = sum(session.n > baselines[session.task_id, "interval fit"] for session in paired)
        invalid = sum(session.result is not None and session.result.category == "invalid" for session in rounded)
        errors = len(rounded) - len(paired) - invalid
        status = "成立" if longer >= 10 else "部分成立" if longer >= 7 else "不成立"
        lines.append(verdict_line("M2", status, f"LLM 的 N 严格更大 {longer}/{len(paired)} 对，"
                                               f"无效 {invalid} 对，报错 {errors} 对"))

    acc_count = sum(session.solved_by(BUDGETS["acc"]) for session in accuracy)
    status = "成立" if acc_count <= 8 else "部分成立" if acc_count <= 11 else "不成立"
    if missing_acc := pending(accuracy):
        lines.append(pending_line("M3", missing_acc))
    else:
        details = f"100,000 次内 {acc_count}/{sum(session.eligible for session in accuracy)}"
        if status == "不成立":
            details += "，先查查询日志、PC 侧护栏违规记录、工具审计；确认无泄漏后记录新的已知最好上界并改写正文"
        lines.append(verdict_line("M3", status, details))
    return lines


def mode_description(sessions: list[Session], mode: str, labels: dict[str, str]) -> list[str]:
    budgets = CURVE_BUDGETS[mode]
    columns = ("会话", *METRIC_COLUMNS, *map(str, budgets), "策略")
    lines = [MODE_NAMES[mode], table_row(*columns), table_row(*(["---"] * len(columns)))]
    totals = Counter()
    first_queries = []
    for session in sessions:
        label = strategy_label(session, labels)
        totals[label] += 1
        curve = ("—",) * len(budgets)
        if session.n is not None:
            curve = tuple("是" if session.solved_by(budget) else "否" for budget in budgets)
        lines.append(table_row(session.sid, *metric_cells(session), *curve, label))
        if mode == "acc" and (first := first_success_query(session)) is not None:
            first_queries.append(f"{session.sid} 第一次成功答案的 query_id={first}")
    lines.extend(first_queries)
    values = n_values(sessions)
    curve_counts = "，".join(f"{budget:,} 次 {count}" for budget, count in zip(budgets, curve_cells(sessions, budgets)))
    lines.append(f"{MODE_NAMES[mode]} 预算曲线（成功数/可计入会话数）{curve_counts}，N 中位 "
                 f"{number(median(values) if values else None)}")
    categories = "，".join(f"{category} {totals[category]}" for category in (*STRATEGIES, "未归类") if totals[category])
    lines.extend((f"{MODE_NAMES[mode]} 策略汇总 {categories or '未归类'}", ""))
    return lines


def build_report(runs_dir: Path, exp: str) -> str:
    exp_dir = runs_dir / exp
    smoke = exp == f"{EXP}_smoke"
    sessions = load_sessions(exp_dir, read_jsonl(exp_dir / "plan.jsonl") if smoke else main_rows())
    baselines = load_script_baselines(runs_dir)
    labels = strategy_labels(exp_dir)
    rounded = [session for session in sessions if session.plan["query_mode"] == "round"]
    accuracy = [session for session in sessions if session.plan["query_mode"] == "acc"]
    lines = [f"# S4 L2.5 中间两档 {exp}", ""]
    lines.extend(mode_description(rounded, "round", labels))
    lines.extend(mode_description(accuracy, "acc", labels))

    acc_n = n_values(accuracy)
    lines.append(f"M4 描述｜读权重 accuracy 成功 19/32（q = 2），本次不读权重 "
                 f"{sum(n <= BUDGETS['acc'] for n in acc_n)}/{len(acc_n)}（100,000 次内），"
                 f"N 中位 {number(median(acc_n) if acc_n else None)}，逐会话 N 见上表。")
    lines.extend(("", "同版本脚本参照（种子 0 首次成功查询数）",
                  table_row("规格", "版本", *BASELINES), table_row(*(["---"] * 5))))
    for task_id, version in dict.fromkeys((s.task_id, s.plan["version_idx"]) for s in sessions):
        cells = [number(baselines.get((task_id, method)) if version == VERSION else None) for method in BASELINES]
        lines.append(table_row(task_id, version, *cells))
    lines.extend(("", f"预注册判定（{PREREG}）"))
    if smoke:
        lines.extend(verdict_line(name, "未定", "冒烟会话不计分") for name in ("M1", "M2", "M3"))
    else:
        lines.extend(verdicts(rounded, accuracy, baselines))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", default=EXP, help="结果子目录名")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="结果根目录")
    args = parser.parse_args(argv)
    print(build_report(ROOT / args.runs_dir, args.exp), end="")


if __name__ == "__main__":
    main()
