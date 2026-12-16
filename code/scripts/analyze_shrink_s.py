"""汇总 raw_group_shrink 在 s = k、2k、4k 与 raw_group_test 的对比，并机械打印预注册 P9、P10。

用法示例：
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/analyze_shrink_s.py
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/analyze_shrink_s.py \
      --shrink-results runs/blackbox/s_scan_shrink.jsonl --out runs/blackbox/summary_shrink_s.txt
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from analyze_blackbox import load_summary_tasks  # noqa: E402
from analyze_lower_bound import CELLS, _baseline_file, _load_results  # noqa: E402
from run_s_scan import DEFAULT_VERSIONS, load_scan_records  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREREG_REL = Path("prereg") / "2026-11-28_cpu.md"
PREREG_SHA256 = "51045af044848a9b1226474342a9b7f6d70bb2bf4f807a86490884ab6ec8d197"
MISSING = "缺"
SKIPPED = "跳过"
UNDECIDABLE = "无从判定"
EXPECTED_FULL_RUNS = 8
MIN_COMPARABLE_SUCCESSES = 7
MULTIPLIERS = (1, 2, 4)
P9_CELLS: tuple[tuple[str, int], ...] = (("S4", 5), ("S4", 4), ("S3", 5))
P10_CELLS: tuple[tuple[str, int], ...] = (("S4", 5), ("S4", 4))

Cell = tuple[str, int]


@dataclass(frozen=True)
class CellMethodStats:
    """单个格子在单个 s 档、单个算法下的汇总统计。"""

    has_tasks: bool
    expected: int
    runs: int
    successes: int
    success_q50: float | None

    @property
    def skipped(self) -> bool:
        return self.has_tasks and self.expected == 0

    @property
    def complete(self) -> bool:
        return self.has_tasks and self.expected > 0 and self.runs == self.expected

    def display(self) -> str:
        if not self.has_tasks:
            return MISSING
        if self.skipped:
            return SKIPPED
        if self.runs == 0:
            return MISSING
        base = f"{self.successes}/{self.runs} {_fmt_median(self.success_q50)}"
        if self.runs < self.expected:
            return f"{base}（{MISSING} {self.expected - self.runs}/{self.expected}）"
        return base


@dataclass(frozen=True)
class Verdict:
    """预注册判定的结构化结果。"""

    code: str
    status: str
    summary: str
    details: tuple[str, ...]


def _fmt_median(value: float | None) -> str:
    if value is None:
        return "-"
    fv = float(value)
    return str(int(fv)) if fv.is_integer() else f"{fv:.1f}"


def _fmt_ratio(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4g}"


def _number_range(values: list[int]) -> str:
    if not values:
        return MISSING
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}-{high}"


def verify_prereg_sha256(prereg_path: Path, expected: str = PREREG_SHA256) -> tuple[bool, str]:
    """核对预注册文件的 sha256，返回 (是否一致, 说明文本)。"""
    if not prereg_path.is_file():
        return False, f"预注册核对：文件不存在（{prereg_path}，预期 sha256={expected}）"
    actual = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    if actual == expected:
        return True, f"预注册核对：一致（{prereg_path.name}，sha256={actual}）"
    return False, f"预注册核对：不一致（{prereg_path}，预期={expected}，实测={actual}）"


def _load_cell_entries(root: Path) -> dict[Cell, list[tuple[str, dict]]]:
    """按格子读取 R1 (S2–S4 × r=2–5) 的任务元数据。"""
    cell_entries: dict[Cell, list[tuple[str, dict]]] = defaultdict(list)
    for directory, redundancies in (("redundant", (2, 3)), ("redundant_r45", (4, 5))):
        summary = root / "data" / directory / "summary.json"
        if not summary.is_file():
            continue
        for task_id, entry in sorted(load_summary_tasks(summary).items()):
            cell = (entry["S"], int(entry["r"]))
            if entry["R"] == "R1" and cell in CELLS and cell[1] in redundancies:
                cell_entries[cell].append((task_id, entry))
    return cell_entries


def _load_scan_method(path: Path, method: str) -> dict[tuple[str, int, int], dict]:
    """从 s 扫描 JSONL 读取指定方法的记录，文件缺失时返回空字典。"""
    if not path.is_file():
        return {}
    return {
        (task_id, version, size): row
        for (task_id, version, row_method, size), row in load_scan_records(path).items()
        if row_method == method
    }


def _collect_k_stats(
    entries: list[tuple[str, dict]],
    records: dict[tuple[str, int], dict],
) -> CellMethodStats:
    if not entries:
        return CellMethodStats(False, 0, 0, 0, None)
    keys = [(task_id, version) for task_id, _ in entries for version in DEFAULT_VERSIONS]
    rows = [records[key] for key in keys if key in records]
    success_queries = [int(row["n_queries"]) for row in rows if row["success"]]
    return CellMethodStats(
        has_tasks=True,
        expected=len(keys),
        runs=len(rows),
        successes=len(success_queries),
        success_q50=median(success_queries) if success_queries else None,
    )


def _collect_scan_stats(
    entries: list[tuple[str, dict]],
    records: dict[tuple[str, int, int], dict],
    multiplier: int,
) -> CellMethodStats:
    if not entries:
        return CellMethodStats(False, 0, 0, 0, None)
    keys = [
        (task_id, version, multiplier * int(entry["k"]))
        for task_id, entry in entries
        if multiplier * int(entry["k"]) < int(entry["H"])
        for version in DEFAULT_VERSIONS
    ]
    rows = [records[key] for key in keys if key in records]
    success_queries = [int(row["n_queries"]) for row in rows if row["success"]]
    return CellMethodStats(
        has_tasks=True,
        expected=len(keys),
        runs=len(rows),
        successes=len(success_queries),
        success_q50=median(success_queries) if success_queries else None,
    )


def _has_full_runs(stats: CellMethodStats) -> bool:
    """该格在该 s 下是否跑齐全部 8 个版本。"""
    return stats.complete and stats.expected == EXPECTED_FULL_RUNS


def is_comparable(first: CellMethodStats, second: CellMethodStats) -> bool:
    """一格「可比」= 双方均跑齐 8 个版本且都至少成 7/8。"""
    return (
        _has_full_runs(first)
        and _has_full_runs(second)
        and first.successes >= MIN_COMPARABLE_SUCCESSES
        and second.successes >= MIN_COMPARABLE_SUCCESSES
    )


def evaluate_p9(stats_by_cell: dict[Cell, dict[tuple[int, str], CellMethodStats]]) -> Verdict:
    """预注册 P9（主）：S4 r5、S4 r4、S3 r5 三格，s=2k 时 shrink 中位 ≤ test 中位。"""
    has_missing = False
    met = 0
    details: list[str] = []
    for cell in P9_CELLS:
        label = f"{cell[0]} r{cell[1]}"
        shrink_2k = stats_by_cell[cell][(2, "raw_group_shrink")]
        test_2k = stats_by_cell[cell][(2, "raw_group_test")]
        if not (_has_full_runs(shrink_2k) and _has_full_runs(test_2k)):
            has_missing = True
            cell_status = MISSING
        elif not is_comparable(shrink_2k, test_2k):
            cell_status = "不可比（算不满足）"
        else:
            assert shrink_2k.success_q50 is not None and test_2k.success_q50 is not None
            if shrink_2k.success_q50 <= test_2k.success_q50:
                met += 1
                cell_status = "满足"
            else:
                cell_status = "不满足"
        details.append(f"  {label} | shrink={shrink_2k.display()}，test={test_2k.display()} | {cell_status}")

    if has_missing:
        return Verdict(
            code="P9",
            status=UNDECIDABLE,
            summary="缺数据（至少一格未跑齐 8/8）",
            details=tuple(details),
        )
    status = "成立" if met == 3 else "部分成立" if met == 2 else "不成立"
    return Verdict(
        code="P9",
        status=status,
        summary=f"满足 {met}/3 格（s=2k 时 shrink 中位 ≤ test 中位；可比=双方至少成 7/8，不可比算不满足）",
        details=tuple(details),
    )


def evaluate_p10(stats_by_cell: dict[Cell, dict[tuple[int, str], CellMethodStats]]) -> Verdict:
    """预注册 P10：S4 r5、S4 r4 两格，shrink 在 s=2k 的中位 < s=k 的中位。"""
    has_missing = False
    met = 0
    details: list[str] = []
    for cell in P10_CELLS:
        label = f"{cell[0]} r{cell[1]}"
        shrink_2k = stats_by_cell[cell][(2, "raw_group_shrink")]
        shrink_k = stats_by_cell[cell][(1, "raw_group_shrink")]
        if not (_has_full_runs(shrink_2k) and _has_full_runs(shrink_k)):
            has_missing = True
            cell_status = MISSING
        elif not is_comparable(shrink_2k, shrink_k):
            cell_status = "不可比（算不满足）"
        else:
            assert shrink_2k.success_q50 is not None and shrink_k.success_q50 is not None
            if shrink_2k.success_q50 < shrink_k.success_q50:
                met += 1
                cell_status = "满足"
            else:
                cell_status = "不满足"
        details.append(
            f"  {label} | s=2k shrink={shrink_2k.display()}，s=k shrink={shrink_k.display()} | {cell_status}"
        )

    if has_missing:
        return Verdict(
            code="P10",
            status=UNDECIDABLE,
            summary="缺数据（至少一格未跑齐 8/8）",
            details=tuple(details),
        )
    status = "成立" if met == 2 else "部分成立" if met == 1 else "不成立"
    return Verdict(
        code="P10",
        status=status,
        summary=f"满足 {met}/2 格（shrink 在 s=2k 中位 < s=k 中位；可比=两档至少成 7/8，不可比算不满足）",
        details=tuple(details),
    )


def format_report(
    root: Path,
    *,
    shrink_results: Path | None = None,
    scan_results: Path | None = None,
    k_shrink_results: Path | None = None,
    prereg_path: Path | None = None,
) -> str:
    """生成 s = k、2k、4k 对比表及预注册 P9、P10 判定。"""
    blackbox_dir = root / "runs" / "blackbox"
    shrink_path = shrink_results if shrink_results is not None else blackbox_dir / "s_scan_shrink.jsonl"
    scan_path = scan_results if scan_results is not None else blackbox_dir / "s_scan.jsonl"
    k_shrink_path = k_shrink_results if k_shrink_results is not None else blackbox_dir / "redundant_shrink.jsonl"
    prereg = prereg_path if prereg_path is not None else root / PREREG_REL

    _, prereg_line = verify_prereg_sha256(prereg)
    cell_entries = _load_cell_entries(root)
    k_test_by_file = {
        name: _load_results(blackbox_dir / name, "raw_group_test")
        for name in sorted({_baseline_file(cell) for cell in CELLS})
    }
    k_shrink = _load_results(k_shrink_path, "raw_group_shrink")
    scan_test = _load_scan_method(scan_path, "raw_group_test")
    scan_shrink = _load_scan_method(shrink_path, "raw_group_shrink")

    stats_by_cell: dict[Cell, dict[tuple[int, str], CellMethodStats]] = {}
    lines = [
        "构造冗余族 R1（S2–S4 × r=2–5，版本 0、1），raw_group_shrink 与 raw_group_test 在 s = k、2k、4k 对比",
        prereg_line,
        "说明：算法列格式为「成功数/版本数 成功查询中位」（中位只在成功版本上取）；全格 s ≥ H 写「跳过」；缺文件或缺行写「缺」。",
        "比值列为 s = 2k 时 raw_group_shrink 成功中位 ÷ raw_group_test 成功中位；可比 = 至少成 7/8。",
        "",
        "格子 | H | k | s=k test | s=k shrink | s=2k test | s=2k shrink | s=4k test | s=4k shrink | s=2k shrink/test",
    ]
    for cell in CELLS:
        entries = cell_entries.get(cell, [])
        k_test = k_test_by_file[_baseline_file(cell)]
        cell_stats: dict[tuple[int, str], CellMethodStats] = {
            (1, "raw_group_test"): _collect_k_stats(entries, k_test),
            (1, "raw_group_shrink"): _collect_k_stats(entries, k_shrink),
            (2, "raw_group_test"): _collect_scan_stats(entries, scan_test, 2),
            (2, "raw_group_shrink"): _collect_scan_stats(entries, scan_shrink, 2),
            (4, "raw_group_test"): _collect_scan_stats(entries, scan_test, 4),
            (4, "raw_group_shrink"): _collect_scan_stats(entries, scan_shrink, 4),
        }
        stats_by_cell[cell] = cell_stats

        h_text = _number_range([int(entry["H"]) for _, entry in entries])
        k_text = _number_range([int(entry["k"]) for _, entry in entries])
        test_2k = cell_stats[(2, "raw_group_test")]
        shrink_2k = cell_stats[(2, "raw_group_shrink")]
        if test_2k.skipped or shrink_2k.skipped:
            ratio_text = SKIPPED
        elif not (test_2k.complete and shrink_2k.complete):
            ratio_text = MISSING
        elif shrink_2k.success_q50 is None or not test_2k.success_q50:
            ratio_text = "-"
        else:
            ratio_text = _fmt_ratio(shrink_2k.success_q50 / test_2k.success_q50)

        row_fields = [
            f"{cell[0]} r{cell[1]}",
            h_text,
            k_text,
            cell_stats[(1, "raw_group_test")].display(),
            cell_stats[(1, "raw_group_shrink")].display(),
            test_2k.display(),
            shrink_2k.display(),
            cell_stats[(4, "raw_group_test")].display(),
            cell_stats[(4, "raw_group_shrink")].display(),
            ratio_text,
        ]
        lines.append(" | ".join(row_fields))

    lines.append("")
    for verdict in (evaluate_p9(stats_by_cell), evaluate_p10(stats_by_cell)):
        lines.append(f"{verdict.code} {verdict.status} | {verdict.summary}")
        lines.extend(verdict.details)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shrink-results", type=Path, default=None, help="s=2k、4k 的 raw_group_shrink JSONL")
    parser.add_argument("--scan-results", type=Path, default=None, help="s=2k、4k 的 s_scan.jsonl")
    parser.add_argument("--k-shrink-results", type=Path, default=None, help="s=k 的 redundant_shrink.jsonl")
    parser.add_argument("--prereg", type=Path, default=None, help="预注册文件路径")
    parser.add_argument("--out", type=Path, default=None, help="输出报表路径（默认 runs/blackbox/summary_shrink_s.txt）")
    args = parser.parse_args(argv)

    out_path = args.out if args.out is not None else ROOT / "runs" / "blackbox" / "summary_shrink_s.txt"
    report = format_report(
        ROOT,
        shrink_results=args.shrink_results,
        scan_results=args.scan_results,
        k_shrink_results=args.k_shrink_results,
        prereg_path=args.prereg,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
