"""汇总黑盒加工具会话，配对同版本的基线并打印 B1、B2 判定。"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from analyze_sweep import ROOT, classify_result, median_output_tokens

L25 = "S4 L2.5"
R1_FAMILIES = {f"red_{size}_R1_r{r}_": f"R1 {size} r{r}" for size in ("S2", "S3") for r in (2, 3)}
ELIGIBLE = ("valid", "exhausted")


@dataclass
class Session:
    result: dict
    family: str
    category: str
    width: int | None
    scan: int | None
    decomp: int | None
    group_test: int | None
    ratio: float | None

    @property
    def key(self) -> tuple[str, int]:
        return self.result["task_id"], self.result["version_idx"]

    @property
    def success(self) -> bool:
        return self.category == "valid" and bool(self.result.get("success"))


def family_of(task_id: str) -> str | None:
    if task_id.startswith("sweep_S4_L25_"):
        return L25
    return next((family for prefix, family in R1_FAMILIES.items() if task_id.startswith(prefix)), None)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_sessions(runs_dir: Path, exp: str) -> list[Session]:
    widths = {}
    for directory in ("sweep", "redundant"):
        summary = json.loads((ROOT / "data" / directory / "summary.json").read_text(encoding="utf-8"))
        widths.update({task_id: task["H"] for task_id, task in summary["tasks"].items()})

    algorithm_queries = {}
    for filename, methods in (
        ("results.jsonl", ("raw_scan", "raw_group_decomp")),
        ("redundant.jsonl", ("raw_group_test",)),
    ):
        for result in read_jsonl(runs_dir / "blackbox" / filename):
            if result["method"] in methods:
                key = (result["task_id"], result["version_idx"], result["method"])
                algorithm_queries[key] = result.get("n_queries")

    sessions = []
    for path in sorted((runs_dir / exp).glob("*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("condition") != "black_tools" or result.get("q", 0) != 0:
            continue
        task_id, version = result["task_id"], result["version_idx"]
        family = family_of(task_id)
        if family is None:
            continue
        width = widths.get(task_id)
        scan = algorithm_queries.get((task_id, version, "raw_scan"))
        decomp = algorithm_queries.get((task_id, version, "raw_group_decomp"))
        group_test = algorithm_queries.get((task_id, version, "raw_group_test"))
        denominator = group_test
        if family == L25:
            denominator = width + 2 if width is not None else None
        queries = result.get("n_queries")
        ratio = queries / denominator if queries is not None and denominator else None
        sessions.append(Session(result, family, classify_result(result), width, scan, decomp, group_test, ratio))
    return sessions


def number(value: int | float | None) -> str:
    return "-" if value is None else f"{value:.6g}"


def outcome(result: dict, category: str) -> str:
    if category not in ELIGIBLE:
        return "-"
    return "成" if category == "valid" and result.get("success") else "败"


def baseline_outcome(runs_dir: Path, exp: str, stem: str, condition: str) -> str:
    path = runs_dir / exp / f"{stem}_{condition}_q0" / "result.json"
    if not path.is_file():
        return "-"
    result = json.loads(path.read_text(encoding="utf-8"))
    return outcome(result, classify_result(result))


def table_row(*cells: str | int) -> str:
    return "| " + " | ".join(map(str, cells)) + " |"


def summarize_family(family: str, sessions: list[Session]) -> str:
    counts = Counter(session.category for session in sessions)
    results = [session.result for session in sessions]
    queries = [result["n_queries"] for result in results if result.get("n_queries") is not None]
    rejected = [result["n_queries_rejected"] for result in results if result.get("n_queries_rejected") is not None]
    durations = [result["duration_s"] for result in results if result.get("duration_s") is not None]
    tool_counts = [
        (result.get("tool_audit") or {}).get("n_tool_calls", len(result.get("tool_calls") or []))
        for result in results
    ]
    return table_row(
        family, counts["valid"] + counts["exhausted"], sum(session.success for session in sessions),
        counts["exhausted"], counts["invalid"], counts["error"], number(median(queries) if queries else None),
        number(max(queries, default=None)), number(sum(rejected) if rejected else None),
        number(median_output_tokens(results)), number(median(durations) if durations else None),
        number(median(tool_counts) if tool_counts else None),
    )


def judgment(
    name: str, sessions: list[Session], expected: set[tuple[str, int]], min_success: int, max_ratio: int,
) -> str:
    matched = [session for session in sessions if session.key in expected]
    by_key = {session.key: session for session in matched}
    if len(by_key) != len(matched):
        duplicates = sorted(key for key, count in Counter(session.key for session in matched).items() if count > 1)
        detail = "、".join(f"{task}_v{version}" for task, version in duplicates)
        return f"{name} 缺数据（已有 {len(by_key)}/16，重复会话 {detail}）"
    eligible = sum(session.category in ELIGIBLE for session in by_key.values())
    successes = [session for session in by_key.values() if session.success]
    threshold = math.ceil(min_success * eligible / 16)
    ratios = [session.ratio for session in successes if session.ratio is not None]
    ratio_median = median(ratios) if ratios and len(ratios) == len(successes) else None
    if len(by_key) < 16:
        status = f"缺数据（已有 {len(by_key)}/16）"
    elif eligible == 0 or len(ratios) < len(successes):
        status = "缺数据"
    else:
        criteria_met = int(len(successes) >= threshold) + int(ratio_median is not None and ratio_median <= max_ratio)
        status = ("不成立", "部分成立", "成立")[criteria_met]
    return (
        f"{name} {status}｜成功 {len(successes)}/{eligible}，门槛 ceil({min_success} × {eligible} / 16) = {threshold}"
        f"｜成功会话查询比值中位 {number(ratio_median)}（{len(ratios)}/{len(successes)} 个比值，门槛 ≤ {max_ratio}）"
    )


def build_report(runs_dir: Path, exp: str) -> str:
    sessions = load_sessions(runs_dir, exp)
    lines = [f"# 黑盒加工具会话 {exp}", "", "## 按族汇总", ""]
    summary_columns = (
        "族", "有效（含耗尽）", "成功", "耗尽", "无效", "报错", "查询数中位", "查询数最大",
        "拒绝合计", "输出 token 中位", "用时中位（秒）", "工具调用数中位",
    )
    lines.extend((table_row(*summary_columns), table_row(*(["---"] * len(summary_columns)))))
    for family in (L25, *R1_FAMILIES.values()):
        lines.append(summarize_family(family, [session for session in sessions if session.family == family]))

    session_columns = (
        "会话", "成败", "类别", "计数查询数", "H", "查询数/(H+2)", "raw_group_test 查询数",
        "查询数/raw_group_test", "白盒", "白盒加工具", "raw_scan 查询数", "raw_group_decomp 查询数",
    )
    lines.extend(("", "## 逐会话配对", "", table_row(*session_columns), table_row(*(["---"] * len(session_columns)))))
    for session in sessions:
        result = session.result
        task_id, version = session.key
        stem = f"{task_id}_v{version}"
        is_l25 = session.family == L25
        white_exp, tools_exp = ("sweep_neon", "l25_tools") if is_l25 else ("red_white", "red_tools")
        lines.append(table_row(
            result["session_id"], outcome(result, session.category), session.category,
            number(result.get("n_queries")), number(session.width), number(session.ratio if is_l25 else None),
            number(session.group_test), number(session.ratio if not is_l25 else None),
            baseline_outcome(runs_dir, white_exp, stem, "white"),
            baseline_outcome(runs_dir, tools_exp, stem, "white_tools"),
            number(session.scan), number(session.decomp),
        ))

    expected_l25, expected_r1 = set(), set()
    for row in read_jsonl(ROOT / "data" / "plans" / "black_tools.jsonl"):
        task_id = Path(row["task_path"]).stem
        expected = expected_l25 if family_of(task_id) == L25 else expected_r1
        expected.add((task_id, row["version_idx"]))
    lines.extend((
        "", "## 预注册判定", "",
        judgment("B1（S4 L2.5）", sessions, expected_l25, min_success=14, max_ratio=2),
        judgment("B2（R1 r=2、3）", sessions, expected_r1, min_success=8, max_ratio=3),
    ))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = build_report(args.runs_dir, args.exp)
    if args.out is not None:
        args.out.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
