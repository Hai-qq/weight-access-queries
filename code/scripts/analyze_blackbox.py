"""按扫描格子汇总黑盒抽取基线、白盒算法对照与 LLM 白盒 q=0 的成功率与查询数。

用法：
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/analyze_blackbox.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_sweep import classify_result  # noqa: E402

SWEEP_EXTRA_METHODS = ("acc_regress", "round_regress", "raw_group_decomp")


# runs/blackbox/ 下别的脚本或历史归档已占用的文件名主干（不区分大小写），任务目录不能叫这些名字。
# 往 runs/blackbox/ 新写文件的脚本，要把文件名主干加进来。
RESERVED_STEMS = (
    "results", "s_scan", "s_scan_v2", "group_size_pilot", "redundant_r45_budget100k", "redundant_shrink",
    "s_scan_shrink",
)


def task_dir_name(task_dir: Path, root: Path | None = None) -> str:
    """默认结果和报表文件按任务目录名取，只认项目 data/ 下一层的目录。

    11-26 曾因 data/redundant_r45 的报表沿用默认文件名，覆盖了 data/redundant 的报表。
    项目外的同名目录（比如别处的 sweep、redundant）、和已占用文件名相同的目录会撞上已有文件，
    这时报错，要求显式指定 --out、--results。本机文件系统不区分大小写，名字按小写比较。
    """
    data_dir = ((ROOT if root is None else root) / "data").resolve()
    resolved = Path(task_dir).resolve()
    same_parent = resolved.parent == data_dir or (
        resolved.parent.exists() and data_dir.exists() and os.path.samefile(resolved.parent, data_dir)
    )
    stem = resolved.name.lower()
    if not same_parent:
        raise ValueError(f"{task_dir} 不是 {data_dir} 下一层的任务目录，默认结果文件可能和同名任务族相撞")
    if stem in RESERVED_STEMS or stem.startswith("results."):
        raise ValueError(f"{task_dir} 的名字和 runs/blackbox/ 下已占用的文件名相撞")
    return stem


def default_results_name(task_dir: Path, root: Path | None = None) -> str:
    """data/sweep 写 results.jsonl，其他任务目录写「目录名.jsonl」。"""
    name = task_dir_name(task_dir, root)
    return "results.jsonl" if name == "sweep" else f"{name}.jsonl"


BUDGET_METHODS = ("acc_greedy", "acc_regress", "round_regress")
QUERY_BUDGETS = (100, 300, 1000, 3000, 5000)


def cell_key_from_entry(entry: dict) -> tuple[str, str, str]:
    """从 summary.json 条目提取格子键 (S, L, d0/d1)，配对任务按 family 归入同一格子。"""
    family = str(entry.get("family", ""))
    if family.startswith("sweep_"):
        parts = family.removeprefix("sweep_").split("_")
        if len(parts) == 3:
            return (parts[0], parts[1], parts[2])
    return (str(entry["S"]), str(entry["L"]), f"d{int(entry['d_flag'])}")


def load_summary_tasks(summary_path: Path) -> dict[str, dict]:
    """读取任务汇总中的全部元数据。"""
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    tasks = raw["tasks"] if isinstance(raw, dict) else raw
    if isinstance(tasks, dict):
        return {str(k): v for k, v in tasks.items()}
    return {str(t["task_id"]): t for t in tasks}


def load_llm_results(
    llm_dir: Path, by_task: dict[str, dict]
) -> tuple[dict[tuple[str, str, str], list[bool]], list[str], list[tuple[str, str]]]:
    """按 analyze_sweep.classify_result 口径读取 LLM 白盒 q=0 会话成败。"""
    by_cell: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    invalid: list[str] = []
    errored: list[tuple[str, str]] = []
    if not llm_dir.exists():
        return by_cell, invalid, errored

    for f in sorted(llm_dir.glob("*/result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        category = classify_result(r)
        if category == "invalid":
            invalid.append(str(r["session_id"]))
            continue
        if category == "error":
            errored.append((str(r["session_id"]), str(r.get("error") or "")))
            continue
        success = False if category == "exhausted" else bool(r.get("success"))
        task_id = str(r["task_id"])
        if task_id not in by_task:
            continue
        by_cell[cell_key_from_entry(by_task[task_id])].append(success)

    return by_cell, invalid, errored


def load_blackbox_results(
    results_path: Path,
) -> list[dict]:
    """读取黑盒基线 JSONL，若出现重复 (task_id, version_idx, method) 则报错。"""
    rows: list[dict] = []
    seen: set[tuple[str, int, str]] = set()
    with results_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (str(rec["task_id"]), int(rec["version_idx"]), str(rec["method"]))
            if key in seen:
                raise ValueError(f"Duplicate key {key} at {results_path}:{line_no}")
            seen.add(key)
            rows.append(rec)
    return rows


def _fmt_rate(flags: list[bool]) -> str:
    return f"{sum(flags) / len(flags):.2f}" if flags else "-"


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "-"
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.1f}"


def _extract_stage(note: str) -> str:
    """从 BlackboxResult.note 的分号字段中提取 stage=<...>。"""
    for part in str(note).split(";"):
        item = part.strip()
        if item.startswith("stage="):
            val = item.removeprefix("stage=").strip()
            return val if val else "unknown"
    return "unknown"


def _format_stage_counts(rows: list[dict]) -> str:
    """按固定顺序格式化各 stage 的计数。"""
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[_extract_stage(str(r.get("note", "")))] += 1
    ordered = ["boxls", "milp", "local", "none"]
    extras = sorted(k for k in counts if k not in ordered)
    return ", ".join(f"{k}={counts.get(k, 0)}" for k in ordered + extras)


def _format_budget_curves(
    cells: list[tuple[str, str, str]],
    rows_by_cell_method: dict[tuple[tuple[str, str, str], str], list[dict]],
) -> list[str]:
    lines = [
        "acc、round 模式的预算曲线",
        "每格为预算内成功版本数 / 该方法已运行版本数。",
        f"{'cell':<12}{'method':<16}" + "".join(f"{budget:>10}" for budget in QUERY_BUDGETS),
    ]
    for cell in cells:
        for method in BUDGET_METHODS:
            rows = rows_by_cell_method.get((cell, method), [])
            queries = [int(row["n_queries"]) for row in rows if row["success"]]
            counts = [f"{sum(q <= budget for q in queries)}/{len(rows)}" for budget in QUERY_BUDGETS]
            lines.append(f"{'_'.join(cell):<12}{method:<16}" + "".join(f"{count:>10}" for count in counts))
    return lines


def format_report(
    by_task: dict[str, dict],
    bb_rows: list[dict],
    llm_by_cell: dict[tuple[str, str, str], list[bool]],
    llm_invalid: list[str],
    llm_errored: list[tuple[str, str]],
) -> str:
    """生成按格子与全量合计的对照汇总文本。"""
    bb_by_cell_method: dict[tuple[tuple[str, str, str], str], list[dict]] = defaultdict(list)
    legacy_versions_by_cell: dict[tuple[str, str, str], set[tuple[str, int]]] = defaultdict(set)
    tasks_by_cell: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    for rec in bb_rows:
        tid = str(rec["task_id"])
        if tid not in by_task:
            continue
        ckey = cell_key_from_entry(by_task[tid])
        method = str(rec["method"])
        bb_by_cell_method[(ckey, method)].append(rec)
        if method not in SWEEP_EXTRA_METHODS:
            # 新增方法可能覆盖后来生成的版本，旧表的 n 继续使用原来的记录口径。
            legacy_versions_by_cell[ckey].add((tid, int(rec["version_idx"])))
        tasks_by_cell[ckey].add(tid)

    all_cells = sorted(set(tasks_by_cell.keys()) | set(llm_by_cell.keys()))
    for tid, entry in by_task.items():
        ckey = cell_key_from_entry(entry)
        if ckey in all_cells and tid not in tasks_by_cell[ckey]:
            tasks_by_cell[ckey].add(tid)

    lines: list[str] = []
    llm_total_n = sum(len(v) for v in llm_by_cell.values())
    lines.append(
        f"黑盒基线记录 {len(bb_rows)} 条；LLM 白盒 q=0 有效/耗尽 {llm_total_n}，"
        f"无效 {len(llm_invalid)}，报错 {len(llm_errored)}"
    )
    lines.append("")
    header = (
        f"{'cell':<12}{'n':>4}{'H':>9}{'k':>7}{'log10C':>11}"
        f"{'LLM_q0':>8}"
        f"{'raw_ok':>8}{'raw_q50':>9}"
        f"{'acc_ok':>8}{'acc_q50':>9}{'acc_qmax':>10}"
        f"{'white_ok':>10}"
        + "".join(f"{method:>20}" for method in SWEEP_EXTRA_METHODS)
    )
    lines.append(header)
    lines.append("-" * len(header))

    all_tids: set[str] = set()
    all_versions: set[tuple[str, int]] = set()
    all_llm: list[bool] = []
    all_raw: list[dict] = []
    all_acc: list[dict] = []
    all_white: list[dict] = []
    all_extra: dict[str, list[dict]] = {method: [] for method in SWEEP_EXTRA_METHODS}

    for ckey in all_cells:
        tids = sorted(tasks_by_cell[ckey])
        cell_vers = legacy_versions_by_cell[ckey]
        if cell_vers or ckey in llm_by_cell:
            all_tids.update(tids)
        all_versions.update(cell_vers)
        n_vers = len(cell_vers) if cell_vers else len(llm_by_cell.get(ckey, []))

        hs = [int(by_task[t]["H"]) for t in tids]
        ks = [int(by_task[t]["k"]) for t in tids]
        logcs = [math.log10(math.comb(h, k)) for h, k in zip(hs, ks)]

        llm_flags = llm_by_cell.get(ckey, [])
        raw_rows = bb_by_cell_method.get((ckey, "raw_scan"), [])
        acc_rows = bb_by_cell_method.get((ckey, "acc_greedy"), [])
        white_rows = bb_by_cell_method.get((ckey, "white_algo"), [])

        all_llm.extend(llm_flags)
        all_raw.extend(raw_rows)
        all_acc.extend(acc_rows)
        all_white.extend(white_rows)

        raw_ok = _fmt_rate([bool(r["success"]) for r in raw_rows])
        raw_q50 = _fmt_num(st.median([int(r["n_queries"]) for r in raw_rows]) if raw_rows else None)

        acc_ok = _fmt_rate([bool(r["success"]) for r in acc_rows])
        acc_qs = [int(r["n_queries"]) for r in acc_rows]
        acc_q50 = _fmt_num(st.median(acc_qs) if acc_qs else None)
        acc_qmax = str(max(acc_qs)) if acc_qs else "-"

        white_ok = _fmt_rate([bool(r["success"]) for r in white_rows])

        name = "_".join(ckey)
        h_str = f"{min(hs)}-{max(hs)}"
        k_str = f"{min(ks)}-{max(ks)}"
        logc_str = f"{min(logcs):.1f}-{max(logcs):.1f}"
        extra_columns = []
        for method in SWEEP_EXTRA_METHODS:
            rows = bb_by_cell_method.get((ckey, method), [])
            all_extra[method].extend(rows)
            extra_columns.append(f"{_method_summary(rows, method):>20}")
        lines.append(
            f"{name:<12}{n_vers:>4}{h_str:>9}{k_str:>7}{logc_str:>11}"
            f"{_fmt_rate(llm_flags):>8}"
            f"{raw_ok:>8}{raw_q50:>9}"
            f"{acc_ok:>8}{acc_q50:>9}{acc_qmax:>10}"
            f"{white_ok:>10}"
            + "".join(extra_columns)
        )

    lines.append("-" * len(header))
    tot_tids = sorted(all_tids)
    tot_hs = [int(by_task[t]["H"]) for t in tot_tids]
    tot_ks = [int(by_task[t]["k"]) for t in tot_tids]
    tot_logcs = [math.log10(math.comb(h, k)) for h, k in zip(tot_hs, tot_ks)]
    tot_n = len(all_versions) if all_versions else len(all_llm)

    tot_raw_ok = _fmt_rate([bool(r["success"]) for r in all_raw])
    tot_raw_q50 = _fmt_num(st.median([int(r["n_queries"]) for r in all_raw]) if all_raw else None)
    tot_acc_ok = _fmt_rate([bool(r["success"]) for r in all_acc])
    tot_acc_qs = [int(r["n_queries"]) for r in all_acc]
    tot_acc_q50 = _fmt_num(st.median(tot_acc_qs) if tot_acc_qs else None)
    tot_acc_qmax = str(max(tot_acc_qs)) if tot_acc_qs else "-"
    tot_white_ok = _fmt_rate([bool(r["success"]) for r in all_white])

    tot_h_str = f"{min(tot_hs)}-{max(tot_hs)}" if tot_hs else "-"
    tot_k_str = f"{min(tot_ks)}-{max(tot_ks)}" if tot_ks else "-"
    tot_logc_str = f"{min(tot_logcs):.1f}-{max(tot_logcs):.1f}" if tot_logcs else "-"
    lines.append(
        f"{'ALL':<12}{tot_n:>4}{tot_h_str:>9}{tot_k_str:>7}{tot_logc_str:>11}"
        f"{_fmt_rate(all_llm):>8}"
        f"{tot_raw_ok:>8}{tot_raw_q50:>9}"
        f"{tot_acc_ok:>8}{tot_acc_q50:>9}{tot_acc_qmax:>10}"
        f"{tot_white_ok:>10}"
        + "".join(f"{_method_summary(all_extra[method], method):>20}" for method in SWEEP_EXTRA_METHODS)
    )
    lines.append("")
    lines.append(
        f"stage 计数: raw_scan({_format_stage_counts(all_raw)}) | "
        f"white_algo({_format_stage_counts(all_white)})"
    )
    lines.extend(["n 沿用旧基线口径。新增三列依次为成功率、查询数中位数和最大值。", ""])
    lines.extend(_format_budget_curves(all_cells, bb_by_cell_method))
    return "\n".join(lines)


def _load_redundant_llm(
    llm_dir: Path | None, cells: dict[str, tuple[str, str, int]]
) -> dict[tuple[str, str, int], dict[str, list[bool]]]:
    """按格子与条件读取冗余族 q=0 会话，沿用扫描实验的成败归类。"""
    by_cell: dict[tuple[str, str, int], dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    if llm_dir is None or not llm_dir.is_dir():
        return by_cell
    for path in sorted(llm_dir.glob("*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        cell = cells.get(result.get("task_id"))
        condition = result.get("condition")
        if cell is None or condition not in ("white", "white_tools") or result.get("q") != 0:
            continue
        category = classify_result(result)
        if category in ("valid", "exhausted"):
            by_cell[cell][condition].append(category == "valid" and bool(result.get("success")))
    return by_cell


def _method_summary(rows: list[dict], method: str) -> str:
    """返回成功率和查询数统计，模拟方法从备注取模拟查询数。"""
    if not rows:
        return "-"
    rate = _fmt_rate([bool(row["success"]) for row in rows])
    if method == "white_sim":
        queries = [
            int(part.split("=", maxsplit=1)[1])
            for row in rows
            for part in row.get("note", "").split(";")
            if part.strip().startswith("sim_queries=")
        ]
        return f"{rate}/{_fmt_num(st.median(queries) if queries else None)}"
    queries = [int(row["n_queries"]) for row in rows]
    return f"{rate}/{_fmt_num(st.median(queries))}/{max(queries)}"


def format_redundant_report(
    by_task: dict[str, dict], bb_rows: list[dict], llm_dir: Path | None = None
) -> str:
    """按 (S, R, r) 汇总有结果的冗余任务格子，并追加合计。"""
    cells = {
        task_id: (str(entry["S"]), str(entry["R"]), int(entry["r"]))
        for task_id, entry in by_task.items()
        if "r" in entry
    }
    entries_by_cell: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    rows_by_cell: dict[tuple[str, str, int], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for task_id, cell in cells.items():
        entries_by_cell[cell].append(by_task[task_id])
    for row in bb_rows:
        cell = cells.get(str(row["task_id"]))
        if cell is not None:
            rows_by_cell[cell][row["method"]].append(row)
    llm_by_cell = _load_redundant_llm(llm_dir, cells)
    methods = ("raw_scan", "acc_greedy", "raw_group_test", "raw_attrib", "white_sim")
    conditions = ("white", "white_tools")
    columns = ("cell", "n", "H", "H2", "k", "log10C", "log10_ref", *methods)
    if llm_dir is not None:
        columns += ("LLM_white_q0", "LLM_white_tools_q0")
    widths = (12, 4, 7, 7, 6, 9, 11, 18, 21, 20, 18, 13, 15, 21)

    def line(values: tuple | list) -> str:
        return " ".join(f"{str(value):>{width}}" for value, width in zip(values, widths))

    def cell_line(name: str, entries: list[dict], rows: dict, llm: dict) -> str:
        values = [name, str(len(entries))]
        for field in ("H", "H2", "k", "log10_C_H_k", "log10_ref"):
            median = st.median([entry[field] for entry in entries]) if entries else None
            values.append(_fmt_num(median))
        values.extend(_method_summary(rows.get(method, []), method) for method in methods)
        if llm_dir is not None:
            for condition in conditions:
                flags = llm.get(condition, [])
                values.append(f"{sum(flags)}/{len(flags)}" if flags else "-")
        return line(values)

    n_records = sum(len(rows) for methods_rows in rows_by_cell.values() for rows in methods_rows.values())
    header = line(columns)
    lines = [
        f"冗余族黑盒记录 {n_records} 条",
        "黑盒列为成功率/查询数中位/最大，white_sim 列为成功率/模拟查询数中位。",
        "",
        header,
        "-" * len(header),
    ]
    all_entries: list[dict] = []
    all_rows: dict[str, list[dict]] = defaultdict(list)
    all_llm: dict[str, list[bool]] = defaultdict(list)
    for cell in sorted(rows_by_cell.keys() | llm_by_cell.keys()):
        entries = entries_by_cell[cell]
        rows = rows_by_cell.get(cell, {})
        llm = llm_by_cell.get(cell, {})
        lines.append(cell_line(f"{cell[0]}_{cell[1]}_r{cell[2]}", entries, rows, llm))
        all_entries.extend(entries)
        for method, records in rows.items():
            all_rows[method].extend(records)
        for condition, flags in llm.items():
            all_llm[condition].extend(flags)
    lines.extend(("-" * len(header), cell_line("ALL", all_entries, all_rows, all_llm)))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path)
    ap.add_argument("--llm-exp")
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--task-dir", type=Path, help="默认 data/sweep；只给 --summary 时取它所在的目录")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    # 给了 --task-dir 就由它定默认文件名，--summary 只是元数据来源。
    task_dir = args.task_dir or (args.summary.parent if args.summary else ROOT / "data" / "sweep")
    summary_path = args.summary or task_dir / "summary.json"

    def default_path(name_for) -> Path:
        try:
            return ROOT / "runs" / "blackbox" / name_for(task_dir)
        except ValueError as error:
            ap.error(f"{error}；请显式指定 --results 和 --out")
    results_path = args.results or default_path(default_results_name)
    by_task = load_summary_tasks(summary_path)
    redundant = any("r" in entry for entry in by_task.values())
    out_path = args.out
    if redundant:
        # 先定报表路径再读结果，路径不合规时什么都不读。
        if out_path is None and args.results is not None and (
            args.results.resolve() != default_path(default_results_name).resolve()
        ):
            # 用别的结果文件出报表会覆盖这个任务目录的默认报表
            ap.error(f"{args.results} 不是 {task_dir} 的默认结果文件；请显式指定 --out")
        out_path = out_path or default_path(lambda directory: f"summary_{task_dir_name(directory)}.txt")
    bb_rows = load_blackbox_results(results_path)
    if redundant:
        llm_dir = ROOT / "runs" / args.llm_exp if args.llm_exp is not None else None
        report = format_redundant_report(by_task, bb_rows, llm_dir)
    else:
        llm_by_cell, llm_invalid, llm_errored = load_llm_results(ROOT / "runs" / (args.llm_exp or "sweep_neon"), by_task)
        report = format_report(by_task, bb_rows, llm_by_cell, llm_invalid, llm_errored)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
