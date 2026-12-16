"""汇总 DESIGN.md 5.11 的查询大小扫描，按预注册条件输出判定。"""

from __future__ import annotations

import argparse
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

from analyze_blackbox import load_blackbox_results
from run_s_scan import (
    DEFAULT_MULTIPLIERS,
    DEFAULT_OUT,
    DEFAULT_TASK_DIRS,
    DEFAULT_VERSIONS,
    METHODS,
    ScanKey,
    load_scan_records,
    load_scan_tasks,
    scan_sizes,
)

BASELINE_FILES = ("redundant.jsonl", "redundant_r45.jsonl", "redundant_r45_budget100k.jsonl")
RAW_COLUMNS = ("k", *(f"{multiplier}k" for multiplier in DEFAULT_MULTIPLIERS))
COMPLEMENT_COLUMNS = ("complement_scan", "complement_pair")
BASELINE_METHOD = "raw_group_test"
Cell = tuple[str, str, int]


def load_k_baseline(directory: Path, entries: dict[str, dict]) -> list[dict]:
    """读取 s=k 的原始记录，其中 S4 r5 取 10 万预算重跑。"""
    rows: dict[tuple[str, int], dict] = {}
    for filename in BASELINE_FILES:
        for row in load_blackbox_results(directory / filename):
            task_id = row["task_id"]
            version = row["version_idx"]
            if row["method"] != BASELINE_METHOD or task_id not in entries or version not in DEFAULT_VERSIONS:
                continue
            entry = entries[task_id]
            use_100k = (entry["R"], entry["S"], entry["r"]) == ("R1", "S4", 5)
            if use_100k != (filename == "redundant_r45_budget100k.jsonl"):
                continue
            key = (task_id, version)
            if key in rows:
                raise ValueError(f"Duplicate s=k baseline record for {key} in {filename}")
            rows[key] = {**row, "s": entry["k"]}
    expected = {(task_id, version) for task_id in entries for version in DEFAULT_VERSIONS}
    missing = expected - rows.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} s=k baseline records: {sorted(missing)[:5]}")
    return list(rows.values())


def cell_key(entry: dict) -> Cell:
    return entry["R"], entry["S"], entry["r"]


def ambiguous_count(row: dict) -> int:
    for part in row["note"].split(";"):
        if part.startswith("ambiguous="):
            return int(part.removeprefix("ambiguous="))
    raise ValueError(f"Missing ambiguous count for {row['task_id']} v{row['version_idx']} {row['method']}")


def metric(rows: list[dict], entries: dict[str, dict]) -> str:
    if not rows:
        return "-"
    queries = [row["n_queries"] for row in rows]
    successes = sum(row["success"] for row in rows)
    reference = []
    for row in rows:
        entry = entries[row["task_id"]]
        reference.append(math.log10(math.comb(entry["H"], entry["r"]) / math.comb(row["s"], entry["r"])))
    return (
        f"{successes}/{len(rows)} {stats.median(queries):g}({max(queries)}) "
        f"{stats.median(reference):.2f} {stats.median(map(ambiguous_count, rows)):g}"
    )


def number_range(values: list[int]) -> str:
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}-{high}"


def prereg_lines(
    cells: dict[Cell, dict[str, list[dict]]],
    entries: dict[str, dict],
) -> list[str]:
    """按 2026-11-26_batch1.md 生成 P1 至 P4。"""
    p1_cells = 0
    p1_violations = []
    for (level, scale, redundancy), columns in sorted(cells.items()):
        if level != "R1" or redundancy < 2:
            continue
        p1_cells += 1
        medians = [
            (column, stats.median(row["n_queries"] for row in columns[column]))
            for column in RAW_COLUMNS if columns[column]
        ]
        if any(before <= after for (_, before), (_, after) in zip(medians, medians[1:])):
            detail = "、".join(f"{column}={median:g}" for column, median in medians)
            p1_violations.append(f"{scale} r{redundancy}（{detail}）")
    n_violations = len(p1_violations)
    p1_status = ("成立", "部分成立")[n_violations] if n_violations <= 1 else "不成立"
    p1_detail = "、".join(p1_violations) or "0"

    r1_scan = [row for (level, _, _), columns in cells.items() if level == "R1"
               for row in columns["complement_scan"]]
    exact = [row["n_queries"] == entries[row["task_id"]]["H"] + 2 for row in r1_scan]
    p2_satisfied = sum(row["success"] and at_h_plus_two for row, at_h_plus_two in zip(r1_scan, exact))
    p2_exceptions = len(r1_scan) - p2_satisfied
    p2_status = "成立" if p2_exceptions <= 1 else "不成立"

    d1_r2 = [columns for (level, _, redundancy), columns in cells.items()
             if level == "D1" and redundancy == 2]
    d1_scan = [row for columns in d1_r2 for row in columns["complement_scan"]]
    d1_pair = [row for columns in d1_r2 for row in columns["complement_pair"]]
    scan_successes = sum(row["success"] for row in d1_scan)
    pair_successes = [row for row in d1_pair if row["success"]]
    n_pair_successes = len(pair_successes)
    if pair_successes:
        median_queries = stats.median(row["n_queries"] for row in pair_successes)
        median_2h = stats.median(2 * entries[row["task_id"]]["H"] for row in pair_successes)
        pair_ok = 10 * n_pair_successes >= 9 * len(d1_pair) and median_queries <= median_2h
        p3_cost = f"成功查询中位 {median_queries:g}，同批 2H 中位 {median_2h:g}"
    else:
        pair_ok = False
        p3_cost = "成功查询中位 -，同批 2H 中位 -"
    p3_status = ("不成立", "部分成立", "成立")[int(scan_successes == 0) + int(pair_ok)]

    rt = [columns for (level, _, _), columns in cells.items() if level == "RT"]
    rt_r2 = [columns for (level, _, redundancy), columns in cells.items()
             if level == "RT" and redundancy == 2]
    rt_complement = []
    for method in COMPLEMENT_COLUMNS:
        rows = [row for columns in rt_r2 for row in columns[method]]
        rt_complement.append(f"{method} 成功 {sum(row['success'] for row in rows)}/{len(rows)}")

    def rt_ambiguous(groups: list[dict[str, list[dict]]]) -> str:
        fields = []
        for column in RAW_COLUMNS:
            counts = [ambiguous_count(row) for columns in groups for row in columns[column]]
            fields.append(f"{column}={stats.median(counts):g}（n={len(counts)}，合计 {sum(counts)}）" if counts
                          else f"{column}=-（n=0）")
        return "，".join(fields)

    return [
        f"P1 {p1_status}（{p1_cells - n_violations}/{p1_cells} 格严格下降，不满足 {p1_detail}）",
        f"P2 {p2_status}（成功且查询为 H+2 的版本 {p2_satisfied}/{len(r1_scan)}，"
        f"成功 {sum(row['success'] for row in r1_scan)}/{len(r1_scan)}，"
        f"H+2 {sum(exact)}/{len(exact)}，例外 {p2_exceptions}）",
        f"P3 {p3_status}（complement_scan 成功 {scan_successes}/{len(d1_scan)}，"
        f"complement_pair 成功 {n_pair_successes}/{len(d1_pair)}，{p3_cost}）",
        f"P4 RT r2（{'，'.join(rt_complement)}）。raw_group_test 作废查询中位与合计，"
        f"r2 {rt_ambiguous(rt_r2)}，RT 全部 {rt_ambiguous(rt)}。",
    ]


def exploratory_lines(
    entries: dict[str, dict],
    scan_rows: dict[ScanKey, dict],
    v2_rows: dict[ScanKey, dict],
) -> list[str]:
    """核对探索性扫描的版本范围，并与同批 v1 结果对照。"""
    v1_method, v2_method = "complement_pair", "complement_pair_v2"
    expected = {
        (task_id, version, v2_method, entry["H"] - 1)
        for task_id, entry in entries.items()
        for version in DEFAULT_VERSIONS
    }
    missing = expected - v2_rows.keys()
    extra = v2_rows.keys() - expected
    if missing or extra:
        raise ValueError(
            f"Exploratory scan scope mismatch: missing {len(missing)} {sorted(missing)[:5]}, "
            f"extra {len(extra)} {sorted(extra)[:5]}"
        )

    entries_by_cell: dict[Cell, list[dict]] = defaultdict(list)
    v1_by_cell: dict[Cell, list[dict]] = defaultdict(list)
    v2_by_cell: dict[Cell, list[dict]] = defaultdict(list)
    d1_pairs: list[tuple[dict, dict]] = []
    for entry in entries.values():
        entries_by_cell[cell_key(entry)].append(entry)
    for (task_id, version, _, size), row in sorted(v2_rows.items()):
        if type(row["version_idx"]) is not int:
            raise ValueError(f"Invalid exploratory version for {task_id}: {row['version_idx']!r}")
        key = (task_id, version, v1_method, size)
        if key not in scan_rows:
            raise ValueError(f"Missing v1 comparison record: {key}")
        v1 = scan_rows[key]
        cell = cell_key(entries[task_id])
        v1_by_cell[cell].append(v1)
        v2_by_cell[cell].append(row)
        if cell[0] == "D1":
            d1_pairs.append((v1, row))

    widths = (12, 8, 7, 26, 26)

    def table_row(values: tuple[str, ...]) -> str:
        return "  ".join(f"{value:>{width}}" for value, width in zip(values, widths))

    header = table_row(("cell", "H", "k", v1_method, v2_method))
    lines = [
        "探索性、事后：complement_pair_v2（锚点扩散 + 标量众数底），不改预注册判定（prereg/2026-11-26_batch1.md）",
        "",
        header,
        "-" * len(header),
    ]
    for (level, scale, redundancy), group in sorted(entries_by_cell.items()):
        cell = (level, scale, redundancy)
        lines.append(table_row((
            f"{level}_{scale}_r{redundancy}", number_range([entry["H"] for entry in group]),
            number_range([entry["k"] for entry in group]),
            metric(v1_by_cell[cell], entries), metric(v2_by_cell[cell], entries),
        )))

    d1_r2 = [(v1, v2) for v1, v2 in d1_pairs if entries[v2["task_id"]]["r"] == 2]
    d1_r2_successes = [v2 for _, v2 in d1_r2 if v2["success"]]
    median_queries = median_2h = "-"
    if d1_r2_successes:
        median_queries = f"{stats.median(row['n_queries'] for row in d1_r2_successes):g}"
        median_2h = f"{stats.median(2 * entries[row['task_id']]['H'] for row in d1_r2_successes):g}"
    r1 = [row for (level, _, _), rows in v2_by_cell.items() if level == "R1" for row in rows]
    rt = [row for (level, _, _), rows in v2_by_cell.items() if level == "RT" for row in rows]
    r1_exact = sum(row["n_queries"] == entries[row["task_id"]]["H"] + 2 for row in r1)
    lines.extend([
        "",
        f"D1 r2（P3 同口径）：v1 成功 {sum(v1['success'] for v1, _ in d1_r2)}/{len(d1_r2)}，"
        f"v2 成功 {len(d1_r2_successes)}/{len(d1_r2)}，"
        f"v2 成功版本查询中位 {median_queries}，同批 2H 中位 {median_2h}",
        f"D1 全部：v1 成功 {sum(v1['success'] for v1, _ in d1_pairs)}/{len(d1_pairs)}，"
        f"v2 成功 {sum(v2['success'] for _, v2 in d1_pairs)}/{len(d1_pairs)}",
        f"R1：v2 成功 {sum(row['success'] for row in r1)}/{len(r1)}，查询数正好 H+2 的 {r1_exact}/{len(r1)}",
        f"RT：v2 成功 {sum(row['success'] for row in rt)}/{len(rt)}",
        "",
        "D1 逐版本对照",
    ])
    for v1, v2 in d1_pairs:
        lines.append(
            f"{v2['task_id']} v{v2['version_idx']} "
            f"v1={'成' if v1['success'] else '败'} q={v1['n_queries']} "
            f"v2={'成' if v2['success'] else '败'} q={v2['n_queries']}"
        )
    lines.extend(("", "补集配对 v2 失败版本"))
    for (task_id, version, _, _), row in sorted(v2_rows.items()):
        if not row["success"]:
            lines.append(f"{task_id} v{version} q={row['n_queries']} {row['note']}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--v2", type=Path)
    args = parser.parse_args()

    entries = {task_id: entry for task_id, (_, entry) in load_scan_tasks(DEFAULT_TASK_DIRS).items()}
    scan_rows = load_scan_records(args.results)
    if args.v2 is not None:
        print("\n".join(exploratory_lines(entries, scan_rows, load_scan_records(args.v2))))
        return

    expected = {
        (task_id, version, method, size)
        for task_id, entry in entries.items()
        for version in DEFAULT_VERSIONS
        for method, size in scan_sizes(entry, METHODS, DEFAULT_MULTIPLIERS)
        if size < entry["H"]
    }
    missing = expected - scan_rows.keys()
    extra = scan_rows.keys() - expected
    if missing or extra:
        raise ValueError(
            f"Scan scope mismatch: missing {len(missing)} {sorted(missing)[:5]}, "
            f"extra {len(extra)} {sorted(extra)[:5]}"
        )

    baseline = load_k_baseline(DEFAULT_OUT.parent, entries)
    entries_by_cell: dict[Cell, list[dict]] = defaultdict(list)
    rows_by_cell: dict[Cell, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for entry in entries.values():
        entries_by_cell[cell_key(entry)].append(entry)
    for row in (*baseline, *scan_rows.values()):
        entry = entries[row["task_id"]]
        column = row["method"]
        if column == BASELINE_METHOD:
            multiplier = row["s"] // entry["k"]
            column = "k" if multiplier == 1 else f"{multiplier}k"
        rows_by_cell[cell_key(entry)][column].append(row)

    widths = (12, 8, 7, 26, 26, 26, 26, 26)

    def table_row(values: tuple[str, ...]) -> str:
        return "  ".join(f"{value:>{width}}" for value, width in zip(values, widths))

    skipped = len(entries) * len(DEFAULT_VERSIONS) * (len(COMPLEMENT_COLUMNS) + len(DEFAULT_MULTIPLIERS))
    skipped -= len(expected)
    header = table_row(("cell", "H", "k", *RAW_COLUMNS, *COMPLEMENT_COLUMNS))
    lines = [
        f"查询大小扫描 | {len(entries)} 个任务 | {len(scan_rows)} 条扫描记录 | "
        f"{len(baseline)} 条 s=k 基线 | {skipped} 个版本档因 s≥H 跳过",
        "k、2k、4k 使用 raw_group_test，两种补集方法各取 s=H−1。",
        "每档依次为成功数/版本数、查询数中位(最大)、log10[C(H,r)/C(s,r)] 中位、作废查询数中位。",
        "查询数含失败版本，4k 按实际运行的版本汇总。s=k 的 S4 R1 r5 取 10 万预算重跑。",
        "",
        header,
        "-" * len(header),
    ]
    for (level, scale, redundancy), group in sorted(entries_by_cell.items()):
        columns = rows_by_cell[(level, scale, redundancy)]
        lines.append(table_row((
            f"{level}_{scale}_r{redundancy}", number_range([entry["H"] for entry in group]),
            number_range([entry["k"] for entry in group]),
            *(metric(columns[column], entries) for column in (*RAW_COLUMNS, *COMPLEMENT_COLUMNS)),
        )))

    lines.extend([
        "",
        "补集配对失败版本（undecided 含未归入候选类的单元及尚未定型的候选单元）",
    ])
    for (task_id, version, method, _), row in sorted(scan_rows.items()):
        if method == "complement_pair" and not row["success"]:
            lines.append(f"{task_id} v{version} q={row['n_queries']} {row['note']}")
    lines.extend(("", *prereg_lines(rows_by_cell, entries)))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
