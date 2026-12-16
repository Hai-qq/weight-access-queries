"""汇总构造冗余族 R1 的查询下界、分组测试结果和预注册判定。"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from analyze_blackbox import load_blackbox_results, load_summary_tasks

ROOT = Path(__file__).resolve().parents[1]
CELLS = tuple((scale, r) for scale in ("S2", "S3", "S4") for r in range(2, 6))
METHODS = ("raw_group_test", "raw_group_shrink")
MISSING = "缺数据"


@dataclass(frozen=True)
class QueryStats:
    expected: int
    runs: int
    successes: int
    q50: float | None
    qmax: int | None
    success_q50: float | None

    @property
    def complete(self) -> bool:
        return self.expected > 0 and self.runs == self.expected

    def display(self) -> str:
        if not self.runs:
            return MISSING
        counts = f"{self.successes}/{self.runs} {_number(self.q50)} {_number(self.qmax)}"
        return counts if self.complete else f"{counts}（已跑 {self.runs}/{self.expected}，{MISSING}）"


def _number(value: float | None) -> str:
    return MISSING if value is None else f"{value:.8g}"


def _task_metrics(entry: dict) -> tuple[int, int, int, int, int, int, float, float]:
    h, k, r = (int(entry[key]) for key in ("H", "k", "r"))
    n_rows, d = (int(entry[key]) for key in ("n_windows", "n_removed_windows"))
    # summary 的 n_windows 含 count_1 效应行（每行 1 个单元、不冗余）：H = r·U + c1，n_windows = U + c1
    c1, rest = divmod(r * n_rows - h, r - 1)
    if rest or c1 < 0:
        raise ValueError(f"{entry.get('task_id')}: H={h}, r={r}, n_windows={n_rows} 对不上 H = r·U + c1")
    u = n_rows - c1
    grouped = r * u
    choices = math.comb(k, r)
    bound = 0.5 * math.comb(grouped, r) / (u * choices) - 1
    mean_field = sum(
        math.comb(r * g, r) / (g * choices) if r * g > k else 1
        for g in range(1, u + 1)
    )
    return h, k, u, d, c1, grouped, bound, mean_field


def _baseline_file(cell: tuple[str, int]) -> str:
    if cell == ("S4", 5):
        return "redundant_r45_budget100k.jsonl"
    return "redundant.jsonl" if cell[1] <= 3 else "redundant_r45.jsonl"


def _load_results(path: Path, method: str) -> dict[tuple[str, int], dict]:
    if not path.is_file():
        return {}
    return {
        (row["task_id"], int(row["version_idx"])): row
        for row in load_blackbox_results(path) if row["method"] == method
    }


def _stats(task_ids: list[str], results: dict[tuple[str, int], dict]) -> QueryStats:
    keys = [(task_id, version) for task_id in task_ids for version in (0, 1)]
    rows = [results[key] for key in keys if key in results]
    queries = [int(row["n_queries"]) for row in rows]
    success_queries = [int(row["n_queries"]) for row in rows if row["success"]]
    return QueryStats(
        len(keys), len(rows), len(success_queries),
        median(queries) if queries else None, max(queries, default=None),
        median(success_queries) if success_queries else None,
    )


def _verdict(count: int, full: int, partial: int | None = None) -> str:
    if count >= full:
        return "成立"
    if partial is not None and count >= partial:
        return "部分成立"
    return "不成立"


def format_report(root: Path, shrink_results: Path) -> str:
    """按格子汇总版本 0、1，并按预注册阈值作判定。"""
    task_ids = defaultdict(list)
    metrics = defaultdict(list)
    for directory, redundancies in (("redundant", (2, 3)), ("redundant_r45", (4, 5))):
        summary = root / "data" / directory / "summary.json"
        if not summary.is_file():
            continue
        for task_id, entry in load_summary_tasks(summary).items():
            cell = (entry["S"], int(entry["r"]))
            if entry["R"] == "R1" and cell in CELLS and cell[1] in redundancies:
                task_ids[cell].append(task_id)
                metrics[cell].append(_task_metrics(entry))

    baselines = {
        name: _load_results(root / "runs" / "blackbox" / name, METHODS[0])
        for name in sorted({_baseline_file(cell) for cell in CELLS})
    }
    shrink = _load_results(shrink_results, METHODS[1])
    stats = {}
    ratios = {}
    bounds = {}
    negative_c1 = []
    lines = [
        "构造冗余族 R1，版本 0、1，s = k",
        "结构量、下界和平均场估计先逐任务计算，再取格子中位。平均场只计随机抽样。",
        "方法列依次为成功数/已跑数、查询数中位、最大。比值为 shrink 中位 / test 中位。",
        "",
        "格子 | H k U d c1 H' | 命题1下界 | 平均场 | raw_group_test | raw_group_shrink | 中位之比",
    ]
    for cell in CELLS:
        name = f"{cell[0]} r{cell[1]}"
        test_stats = _stats(task_ids[cell], baselines[_baseline_file(cell)])
        shrink_stats = _stats(task_ids[cell], shrink)
        stats[cell] = test_stats, shrink_stats
        ratio = shrink_stats.q50 / test_stats.q50 if shrink_stats.q50 is not None and test_stats.q50 else None
        ratios[cell] = ratio if test_stats.complete and shrink_stats.complete else None
        structure = f"{MISSING} | {MISSING} | {MISSING}"
        if metrics[cell]:
            *dimensions, bound, mean_field = map(median, zip(*metrics[cell]))
            bounds[cell] = bound
            structure = f"{' '.join(map(_number, dimensions))} | {_number(bound)} | {_number(mean_field)}"
            if any(values[4] < 0 for values in metrics[cell]):
                negative_c1.append(name)
        ratio_text = _number(ratio)
        if ratio is not None and ratios[cell] is None:
            ratio_text += f"（{MISSING}）"
        lines.append(f"{name} | {structure} | {test_stats.display()} | {shrink_stats.display()} | {ratio_text}")
    if negative_c1:
        lines.append("以下格子有任务按 summary.n_windows 计算得到 c1 < 0，涉及 count_1 效应行：" + "、".join(negative_c1))

    lines.append("")
    _, main = stats["S4", 5]
    status = MISSING
    if main.complete and main.runs == 8 and main.q50 is not None:
        status = _verdict(int(main.successes == 8) + int(main.q50 <= 6000), 2, 1)
    lines.append(
        f"P5 {status} | S4 r5 成功 {main.successes}/8，已跑 {main.runs}/8，"
        f"q50={_number(main.q50)}（阈值 6000）"
    )
    cells_p6 = (("S3", 5), ("S4", 4), ("S4", 5))
    cells_p7 = tuple(cell for cell in CELLS if cell[1] <= 3)
    for label, cells, threshold, meets, full, partial in (
        ("P6", cells_p6, "≤ 0.67", lambda value: value <= 0.67, 3, 2),
        ("P7", cells_p7, "0.7–1.3", lambda value: 0.7 <= value <= 1.3, 5, None),
    ):
        values = [ratios[cell] for cell in cells]
        count = sum(meets(value) for value in values if value is not None)
        status = MISSING if None in values else _verdict(count, full, partial)
        details = "，".join(f"{s} r{r}={_number(ratios[s, r])}" for s, r in cells)
        lines.append(f"{label} {status} | {threshold}，满足 {count}/{len(cells)} 格 | {details}")

    checks = []
    details = []
    for cell in CELLS:
        bound = bounds.get(cell)
        test_stats, shrink_stats = stats[cell]
        medians = []
        for method_stats in (test_stats, shrink_stats):
            q50 = method_stats.success_q50
            checks.append(q50 >= bound if method_stats.complete and q50 is not None and bound is not None else None)
            medians.append(_number(q50) if method_stats.complete else MISSING)
        details.append(f"  {cell[0]} r{cell[1]} | 下界={_number(bound)}，test={medians[0]}，shrink={medians[1]}")
    status = "不成立" if False in checks else MISSING if None in checks else "成立"
    lines.append(f"P8 {status} | 各格成功版本的查询数中位 ≥ 命题 1 下界")
    return "\n".join([*lines, *details]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shrink-results", type=Path, default=ROOT / "runs/blackbox/redundant_shrink.jsonl")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    report = format_report(ROOT, args.shrink_results)
    if args.out is None:
        print(report, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
