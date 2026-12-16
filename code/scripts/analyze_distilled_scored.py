"""按预注册汇总 lean 的 R1 留出版本评测。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import product
from math import inf
from pathlib import Path
from statistics import median

from run_distilled_scored import (
    BUDGET,
    DEFAULT_OUT,
    EXTRA_BUDGET,
    EXTRA_CELL,
    METHODS,
    ROOT,
    SEEDS,
    TASKS_PER_CELL,
    VERSIONS,
    RunKey,
    TaskInfo,
    discover_tasks,
    read_records,
)

DEFAULT_SUMMARY = DEFAULT_OUT.with_name("scored_summary.txt")
BOUNDS = ROOT / "runs" / "tight_bounds" / "per_task.jsonl"
CELLS = tuple(TASKS_PER_CELL)
MAIN_CELLS = tuple(cell for cell in CELLS if cell[1] >= 2)
Cell = tuple[str, int]
PairKey = tuple[str, int, int]


def _cell_name(cell: Cell) -> str:
    return f"{cell[0]} r={cell[1]}"


def _run_name(row: dict) -> str:
    return f"{row['task_id']} v{row['version_idx']} seed={row['seed']}"


def _value(row: dict) -> int | float:
    return row["queries"] if row["success"] and row["queries"] <= row["budget"] else inf


def _number(value: int | float | None) -> str:
    if value is None:
        return "—"
    return "无穷" if value == inf else f"{value:.8g}"


def quartiles(values: list[int | float]) -> tuple[int | float, int | float]:
    """用含端点的线性插值，跨到无穷时避免产生 NaN。"""
    ordered = sorted(values)
    result = []
    for numerator in (1, 3):
        index, remainder = divmod((len(ordered) - 1) * numerator, 4)
        lower = ordered[index]
        if remainder == 0:
            result.append(lower)
        else:
            upper = ordered[index + 1]
            result.append(inf if upper == inf else lower + (upper - lower) * remainder / 4)
    return result[0], result[1]


def _verdict(value: bool | None) -> str:
    if value is None:
        return "数据未齐"
    return "成立" if value else "不成立"


def _checks(rows: list[dict], task_limits: dict[str, int]) -> tuple[list[str], bool]:
    lean_rows = [row for row in rows if row["method"] == "lean"]
    evaluation_failures = 0
    ambiguous_sum = 0
    ambiguous_nonzero = 0
    ambiguous_missing = 0
    for row in lean_rows:
        expected_evaluation = True if row["success"] else None
        if "evaluate_failed" in row["note"] or row["evaluate_ok"] is not expected_evaluation:
            evaluation_failures += 1
        counts = [
            field.strip().removeprefix("ambiguous=") for field in row["note"].split(";")
            if field.strip().startswith("ambiguous=")
        ]
        if len(counts) != 1 or not counts[0].isascii() or not counts[0].isdigit():
            ambiguous_missing += 1
        else:
            count = int(counts[0])
            ambiguous_sum += count
            ambiguous_nonzero += count != 0

    over_budget = sum(not 0 <= row["queries"] <= row["budget"] for row in rows)
    invalid_sizes = []
    for row in lean_rows:
        size = row["max_query_units"]
        limit = task_limits[row["task_id"]]
        if type(size) is not int or not 0 <= size <= limit:
            invalid_sizes.append(f"  {_run_name(row)} b={row['budget']} max_query_units={size} k={limit}")

    k1 = not (evaluation_failures or ambiguous_nonzero or ambiguous_missing)
    k2 = not (over_budget or invalid_sizes)
    k1_text = ("通过" if k1 else "未通过") if lean_rows else "数据未齐"
    k2_text = ("通过" if k2 else "未通过") if rows else "数据未齐"
    lines = [
        f"K1 {k1_text}（已读 lean {len(lean_rows)} 条，复核异常 {evaluation_failures} 条，"
        f"ambiguous 合计 {ambiguous_sum}，非零 {ambiguous_nonzero} 条，缺失或无效 {ambiguous_missing} 条）",
        f"K2 {k2_text}（已读 {len(rows)} 条，查询数越界 {over_budget} 条，"
        f"lean 最大清零单元数越界或缺失 {len(invalid_sizes)} 条）",
        *invalid_sizes,
    ]
    return lines, k1 and k2


def _method_stats(rows: list[dict], expected: int) -> str:
    values = [_value(row) for row in rows]
    counts = f"解出 {sum(value < inf for value in values)}/{expected}，已读 {len(rows)}/{expected}"
    if len(rows) != expected:
        return f"数据未齐，{counts}"
    if not values:
        return counts
    q1, q3 = quartiles(values)
    return (f"中位 {_number(median(values))}，Q1 {_number(q1)}，Q3 {_number(q3)}，"
            f"最大 {_number(max(values))}，{counts}")


def _pair_counts(pairs: list[tuple[int | float, int | float]], expected: int) -> str:
    less = sum(lean < shrink for lean, shrink in pairs)
    more = sum(lean > shrink for lean, shrink in pairs)
    same = len(pairs) - less - more
    counts = (less, more, same)
    labels = ("更少", "更多", "相同")
    details = [f"{label} {count}（{count / len(pairs):.2%}）" if pairs else f"{label} 0（—）"
               for label, count in zip(labels, counts, strict=True)]
    return f"已配对 {len(pairs)}/{expected}，" + "，".join(details)


def _ratio_stats(pairs: list[tuple[int | float, int | float]]) -> str:
    ratios = []
    for lean, shrink in pairs:
        if (lean == shrink == inf) or (lean == shrink == 0):
            continue
        ratios.append(inf if shrink == 0 else lean / shrink)
    q1, q3 = quartiles(ratios) if ratios else (None, None)
    return f"Q1 {_number(q1)}，Q3 {_number(q3)}，未定义 {len(pairs) - len(ratios)} 对"


def analyze(records: dict[RunKey, dict], tasks: list[TaskInfo], bounds: list[dict]) -> str:
    tasks_by_id = {task.task_id: task for task in tasks}
    task_ids: dict[Cell, list[str]] = defaultdict(list)
    for task in tasks:
        task_ids[task.scale, task.r].append(task.task_id)

    # 用固定版本、种子和任务清单建立预期键，整格缺失时也能识别。
    expected = {
        cell: set(product(task_ids[cell], VERSIONS, SEEDS))
        for cell in CELLS
    }
    expected_count = {cell: TASKS_PER_CELL[cell] * len(VERSIONS) * len(SEEDS) for cell in CELLS}
    rows: dict[tuple[Cell, str], dict[PairKey, dict]] = defaultdict(dict)
    for (task_id, version, method, seed, budget), row in records.items():
        task = tasks_by_id.get(task_id)
        if task is None or (row["S"], row["r"]) != (task.scale, task.r):
            raise ValueError(f"结果与 R1 任务清单不符：{task_id} {row['S']} r={row['r']}")
        if (version in VERSIONS and seed in SEEDS and budget == BUDGET and method in METHODS):
            rows[(task.scale, task.r), method][task_id, version, seed] = row

    checks, checks_ok = _checks(list(records.values()), {task.task_id: task.k for task in tasks})
    lines = ["机械检查", *checks]
    predictions = ["", "预测"]

    mids = {}
    pairs = {}
    for cell in CELLS:
        for method in METHODS:
            group = rows[cell, method]
            if len(group) == expected_count[cell] and group.keys() == expected[cell]:
                mids[cell, method] = median(_value(row) for row in group.values())
        lean_group = rows[cell, "lean"]
        shrink_group = rows[cell, "raw_group_shrink"]
        pairs[cell] = [(_value(lean_group[key]), _value(shrink_group[key]))
                       for key in sorted(lean_group.keys() & shrink_group.keys())]

    d1_cells = []
    for cell in MAIN_CELLS:
        lean = mids.get((cell, "lean"))
        shrink = mids.get((cell, "raw_group_shrink"))
        comparison = lean < shrink if lean is not None and shrink is not None else None
        d1_cells.append(comparison)
        predictions.append(f"  D1 {_cell_name(cell)} lean {_number(lean)}，shrink {_number(shrink)}，{_verdict(comparison)}")
    d1 = None if None in d1_cells else all(d1_cells)
    predictions.append(f"D1 {_verdict(d1)}（成立 {d1_cells.count(True)}/12 格）")

    all_pairs = [pair for cell in MAIN_CELLS for pair in pairs[cell]]
    extra_pairs = pairs[EXTRA_CELL]
    complete_pairs = all((cell, method) in mids for cell in MAIN_CELLS for method in ("lean", "raw_group_shrink"))
    # 用整数比较比例，避免浮点舍入影响恰好达标的结果。
    d2 = None
    if complete_pairs:
        d2 = (10 * sum(lean < shrink for lean, shrink in all_pairs) >= 9 * len(all_pairs)
              and 10 * sum(lean < shrink for lean, shrink in extra_pairs) >= 7 * len(extra_pairs))
    predictions.append(f"D2 {_verdict(d2)}（合计至少 90%，S4 r=5 至少 70%）")
    predictions.append(f"  合计 {_pair_counts(all_pairs, sum(expected_count[cell] for cell in MAIN_CELLS))}")
    predictions.append(f"  S4 r=5 {_pair_counts(extra_pairs, expected_count[EXTRA_CELL])}")

    d3_median = mids.get((("S4", 4), "lean"))
    d3 = d3_median <= 715 if d3_median is not None else None
    predictions.append(f"D3 {_verdict(d3)}（单独判定，S4 r=4 lean 中位 {_number(d3_median)}，阈值 715）")

    failures = [row for cell in MAIN_CELLS for _, row in sorted(rows[cell, "lean"].items()) if _value(row) == inf]
    complete_lean = all((cell, "lean") in mids for cell in MAIN_CELLS)
    d4 = not failures if complete_lean else None
    predictions.append(f"D4 {_verdict(d4)}（20,000 次内未解出 {len(failures)} 条）")
    predictions.extend(f"  {_run_name(row)} q={row['queries']} note={row['note']}" for row in failures)

    if checks_ok:
        if d1 is False:
            overall = "不成立"
        elif d1 is True and (d2 is False or d4 is False):
            overall = "部分成立"
        elif d1 is True and d2 is True and d4 is True:
            overall = "成立"
        else:
            overall = "数据未齐"
        lines.extend([*predictions, f"总判定 {overall}"])
    else:
        lines.append("K 未通过，不报判定")

    lines.extend(["", "描述（20,000 次预算）"])
    bounds_by_task = {row["task_id"]: row for row in bounds if row["R"] == "R1"}
    for cell in CELLS:
        lines.append(_cell_name(cell))
        for method in METHODS:
            lines.append(f"  {method} {_method_stats(list(rows[cell, method].values()), expected_count[cell])}")
        if len(pairs[cell]) == expected_count[cell]:
            lines.append(f"  lean ÷ shrink {_ratio_stats(pairs[cell])}")
        else:
            lines.append(f"  lean ÷ shrink 数据未齐（已配对 {len(pairs[cell])}/{expected_count[cell]}）")
        for version in VERSIONS:
            values = [_value(row) for (_, v, _), row in rows[cell, "lean"].items() if v == version]
            center = _number(median(values)) if len(values) == expected_count[cell] // len(VERSIONS) else "数据未齐"
            lines.append(f"  版本 {version} lean 中位 {center}")

        cell_bounds = [bounds_by_task[task_id] for task_id in task_ids[cell] if task_id in bounds_by_task]
        lower = [row["lb_expected"] for row in cell_bounds if row["lb_expected"] is not None]
        upper = [row["ub_total"] for row in cell_bounds if row["theorem_u_ok"] is True and row["ub_total"] is not None]
        lines.append(
            f"  lean 中位 {_number(mids.get((cell, 'lean')))}，"
            f"定理 L 期望下界中位 {_number(median(lower) if lower else None)}（{len(lower)} 个任务），"
            f"定理 U 期望上界中位 {_number(median(upper) if upper else None)}（{len(upper)} 个任务）"
        )

    lines.extend(["", "S4 r=5 的 100,000 次预算结果（按方法追踪 20,000 次内未解出者）"])
    for method in METHODS:
        original = rows[EXTRA_CELL, method]
        recorded = sum((task_id, version, method, seed, EXTRA_BUDGET) in records
                       for task_id, version, seed in expected[EXTRA_CELL])
        failures_at_20k = sorted(key for key, row in original.items() if _value(row) == inf)
        reruns = []
        for task_id, version, seed in failures_at_20k:
            row = records.get((task_id, version, method, seed, EXTRA_BUDGET))
            if row is not None:
                reruns.append(row)
        partial = "（20,000 次数据未齐）" if len(original) != expected_count[EXTRA_CELL] else ""
        lines.append(f"  {method} 加跑已读 {recorded}/{expected_count[EXTRA_CELL]}，"
                     f"其中 20,000 次未解出者 {_method_stats(reruns, len(failures_at_20k))}{partial}")
        lines.extend(f"    {_run_name(row)} ok={_value(row) < inf} q={row['queries']} note={row['note']}" for row in reruns)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()
    records = read_records(args.input)
    tasks = discover_tasks(ROOT)
    bounds = []
    if BOUNDS.is_file():
        with BOUNDS.open(encoding="utf-8") as stream:
            bounds = [json.loads(line) for line in stream if line.strip()]
    output = analyze(records, tasks, bounds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
