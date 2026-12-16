"""汇总 accuracy 查询预算曲线，与同版本同种子的 G-acc 配对。"""

from __future__ import annotations

import argparse
from math import comb, inf
from statistics import median

import numpy as np

from analyze_feedback_curves import READOUTS, _solved_at
from run_acc_search import ALGOS, BUDGET, RUN_DIR
from run_feedback_curves import ROOT, SEEDS, TASK_IDS, VERSION_SETS, read_records

BASELINE = "G-acc"
RunKey = tuple[str, int, str, int]
Version = tuple[str, int]
Records = dict[RunKey, dict]


def _event(row: dict | None) -> int | float | None:
    solved = _solved_at(row, BUDGET)
    if solved is None:
        return None
    return row["first_success"] if solved else inf


def _number(value: int | float | None) -> str:
    if value is None:
        return "未齐"
    if value == inf:
        return "∞"
    return f"{value:,.1f}".removesuffix(".0")


def _runs(records: Records, versions: list[Version], algo: str, seeds: tuple[int, ...]) -> list[dict | None]:
    return [records.get((*version, algo, seed)) for seed in seeds for version in versions]


def _curve(rows: list[dict | None], *, fraction: bool) -> list[str]:
    cells = []
    for budget in READOUTS:
        solved = [_solved_at(row, budget) for row in rows]
        lower = solved.count(True)
        upper = lower + solved.count(None)
        if fraction:
            bounds = f"{lower / len(rows):.2%}", f"{upper / len(rows):.2%}"
        else:
            bounds = str(lower), str(upper)
        cells.append(bounds[0] if lower == upper else "–".join(bounds))
    return cells


def _order_statistics(rows: list[dict | None]) -> tuple[float | None, int | float | None]:
    observed = [_event(row) for row in rows]
    if any(event is None for event in observed):
        return None, None
    events = sorted(event for event in observed if event is not None)
    return median(events), events[15]


def _paired(left: list[dict | None], right: list[dict | None]) -> str:
    earlier = later = tied = 0
    ratios = []
    for row, baseline in zip(left, right, strict=True):
        a, b = _event(row), _event(baseline)
        if a is None or b is None:
            continue
        earlier += a < b
        later += a > b
        tied += a == b
        if a < inf and b < inf:
            ratios.append(a / b)
    quartiles = " / ".join(f"{q:.3f}" for q in np.quantile(ratios, (0.25, 0.5, 0.75))) if ratios else "—"
    return (
        f"{earlier} / {later} / {tied}（{earlier + later + tied}/{len(left)} 对），"
        f"比值 Q1 / Q2 / Q3 {quartiles}（{len(ratios)} 对）"
    )


def analyze(records: Records, baseline: Records, version_set: str) -> str:
    versions = [(task, version) for task in TASK_IDS for version in VERSION_SETS[version_set]]
    expected = {(*version, algo, seed) for version in versions for algo in ALGOS for seed in SEEDS}
    if records.keys() - expected:
        raise ValueError("结果包含当前版本集、变体或种子范围之外的记录")
    algos = [algo for algo in ALGOS if any(key[2] == algo for key in records)]
    all_records = {key: row for key, row in baseline.items() if key[2] == BASELINE} | records
    zero = {algo: _runs(all_records, versions, algo, (0,)) for algo in (*algos, BASELINE)}
    pooled = {algo: _runs(all_records, versions, algo, SEEDS) for algo in (*algos, BASELINE)}

    n_versions = len(versions)
    failed = sum("evaluate_failed" in row["note"] for row in records.values())
    heading = "\t".join(f"{budget:,}" for budget in READOUTS)
    lines = [
        f"预算曲线 {version_set}，{n_versions} 个版本，新算法 {len(records)} 条记录，evaluate_failed {failed} 条",
        f"首次成功以 {BUDGET:,} 次为截点。达到截点仍未解出记 ∞，记录缺失或预算不足时给出曲线的上下界。",
        "",
        f"种子 0 解出版本数（分母 {n_versions}）",
        f"变体\t{heading}\t第 16 小\t中位",
    ]
    for algo, rows in zero.items():
        med, half = _order_statistics(rows)
        lines.append("\t".join((algo, *_curve(rows, fraction=False), _number(half), _number(med))))

    lines.extend(["", "五种子平均解出比例", f"变体\t{heading}\t五种子中位\t记录数"])
    for algo, rows in pooled.items():
        med, _ = _order_statistics(rows)
        n_done = sum(row is not None for row in rows)
        lines.append("\t".join((algo, *_curve(rows, fraction=True), _number(med), f"{n_done}/{len(rows)}")))

    lines.extend(["", "同版本同种子配对 更早 / 更晚 / 相同。两边均解出时取变体查询数与 G-acc 查询数之比。"])
    for algo in algos:
        lines.append(f"{algo} 种子 0　{_paired(zero[algo], zero[BASELINE])}")
        lines.append(f"{algo} 五种子　{_paired(pooled[algo], pooled[BASELINE])}")

    lines.extend(["", "单次运行墙钟用时（秒）", "变体\t记录数\t中位\t最长\t合计"])
    for algo in (*algos, BASELINE):
        seconds = [row["seconds"] for row in pooled[algo] if row is not None]
        if seconds:
            lines.append(f"{algo}\t{len(seconds)}\t{median(seconds):.3f}\t{max(seconds):.3f}\t{sum(seconds):.3f}")
    if version_set == "scored":
        lines.extend(["", *verdicts(records, pooled)])
    return "\n".join(lines) + "\n"


SCORED_ALGO = "tabu-medium"


def _sign_test_p(wins: int, losses: int) -> float:
    """双侧精确符号检验，平局不计。"""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def verdicts(records: Records, pooled: dict[str, list[dict | None]]) -> list[str]:
    """预注册 2026-12-05_acc_tabu.md 的 K、T1–T3 和总判定，只用计分版本五种子。"""
    lines = ["预注册判定（2026-12-05_acc_tabu.md）"]
    new, base = pooled.get(SCORED_ALGO), pooled[BASELINE]
    expected = len(TASK_IDS) * len(VERSION_SETS["scored"]) * len(SEEDS)
    if new is None or any(row is None for row in (*new, *base)) or len(new) != expected:
        lines.append(f"数据未齐（{SCORED_ALGO} 与 {BASELINE} 各需 {expected} 条），不报判定")
        return lines
    failed = sum("evaluate_failed" in row["note"] for row in new)
    over = sum(row["n_queries"] > row["budget"] for row in new)
    k_ok = failed == 0 and over == 0
    lines.append(f"K {'通过' if k_ok else '未通过'}（evaluate_failed {failed} 条，查询数超预算 {over} 条）")
    if not k_ok:
        lines.append("K 未通过，不报判定")
        return lines
    solved_new = sum(_event(row) < inf for row in new)
    solved_base = sum(_event(row) < inf for row in base)
    gap = solved_new - solved_base
    t1 = "成立" if gap >= 8 else ("部分成立" if gap > 0 else "不成立")
    lines.append(f"T1 {t1}（{BUDGET:,} 次内解出 {SCORED_ALGO} {solved_new}/{expected}，"
                 f"{BASELINE} {solved_base}/{expected}，差 {gap}；成立需 ≥ 8）")
    pairs = [(_event(a), _event(b)) for a, b in zip(new, base, strict=True)]
    wins = sum(a < b for a, b in pairs)
    losses = sum(a > b for a, b in pairs)
    p = _sign_test_p(wins, losses)
    t2 = "成立" if wins > losses and p < 0.05 else ("部分成立" if wins > losses else "不成立")
    lines.append(f"T2 {t2}（更早 {wins}、更晚 {losses}、相同 {len(pairs) - wins - losses}，双侧精确符号检验 p={p:.4g}）")
    med_new, _ = _order_statistics(new)
    med_base, _ = _order_statistics(base)
    t3 = "成立" if med_new <= med_base else "不成立"
    lines.append(f"T3 {t3}（单独判定，五种子中位 {SCORED_ALGO} {_number(med_new)}，{BASELINE} {_number(med_base)}）")
    overall = {("成立", "成立"): "成立"}.get((t1, t2))
    if overall is None:
        overall = "不成立" if t1 == "不成立" and t2 == "不成立" else "部分成立"
    lines.append(f"总判定 {overall}（只看 T1、T2）")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", choices=VERSION_SETS, default="calib")
    args = parser.parse_args()
    source = RUN_DIR / f"{args.versions}.jsonl"
    baseline = ROOT / "runs" / "feedback_curves" / source.name
    for path in (source, baseline):
        if not path.is_file():
            parser.error(f"找不到结果文件 {path}")
    print(analyze(read_records(source), read_records(baseline), args.versions), end="")


if __name__ == "__main__":
    main()
