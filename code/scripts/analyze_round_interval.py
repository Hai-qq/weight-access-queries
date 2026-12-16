"""汇总 rounded 区间估计的校准消融和正式版本结果，并与 LS-round 对照。"""

from __future__ import annotations

import argparse
from math import inf
from statistics import median

from analyze_feedback_curves import _count_range, _format_count, _solved_at
from run_feedback_curves import ROOT, SEEDS, TASK_IDS, VERSION_SETS, read_records
from run_round_interval import BUDGET, COMBINATIONS, RUN_DIR

READOUTS = (1_000, 2_000, 5_000, 10_000, BUDGET)
BASELINE = "LS-round"
PRIMARY = "deadzone+uniform"
PREDICTIONS = {"R1": (64, 8), "R2": 24, "R3": 2_000}
R2_BUDGET = 5_000
LONG_BUDGET = 1_000_000
RunKey = tuple[str, int, str, int]
Version = tuple[str, int]


def _censored_success(row: dict) -> int | float:
    first = row["first_success"]
    if first is None or first > BUDGET:
        return inf
    return first


def _median_queries(
    records: dict[RunKey, dict], versions: list[Version], algo: str, seeds: tuple[int, ...],
) -> float | None:
    queries: list[int | float] = []
    for seed in seeds:
        for version in versions:
            row = records.get((*version, algo, seed))
            solved = _solved_at(row, BUDGET)
            if solved is None:
                return None
            queries.append(row["first_success"] if solved else inf)
    return median(queries)


def _format_median(value: float | None) -> str:
    if value is None:
        return "未齐"
    if value == inf:
        return f"> {BUDGET:,}"
    return f"{value:,.1f}".removesuffix(".0")


def _median_seed_zero(records: dict[RunKey, dict], versions: list[Version], algo: str) -> str:
    return _format_median(_median_queries(records, versions, algo, (0,)))


def _verdict(result: bool | None) -> str:
    return "数据未齐" if result is None else "成立" if result else "不成立"


def analyze(records: dict[RunKey, dict], baseline: dict[RunKey, dict]) -> str:
    versions = [(task_id, version) for task_id in TASK_IDS for version in VERSION_SETS["calib"]]
    expected = {(*version, algo, seed) for version in versions for algo in COMBINATIONS for seed in SEEDS}
    if set(records) - expected or any(row["budget"] != BUDGET for row in records.values()):
        raise ValueError("消融结果含校准范围外或不同预算的记录")
    ls_round = {
        key: baseline[key]
        for version in versions
        for seed in SEEDS
        if (key := (*version, BASELINE, seed)) in baseline
    }
    n_versions, n_runs = len(versions), len(versions) * len(SEEDS)
    if len(ls_round) != n_runs:
        raise ValueError(f"同批校准版本的 LS-round 记录不齐，只有 {len(ls_round)}/{n_runs} 条")
    all_records = records | ls_round
    methods = (*COMBINATIONS, BASELINE)

    budget_headings = "　".join(f"{budget:>9,}" for budget in READOUTS)
    lines = [
        f"预算曲线　calib，共 {n_versions} 个版本，消融记录 {len(records)}/{len(expected)} 条",
        "区间是未齐数据的解出数或比例下界和上界。种子 0 记录齐备后计算中位数，20,000 次内未解出按右删失计。",
        "",
        "种子 0 解出数与首次成功查询数中位",
        f"{'组合':<19}　{budget_headings}　中位",
    ]
    for algo in methods:
        counts = [
            _format_count(_count_range(all_records, versions, algo, (0,), budget), n_versions)
            for budget in READOUTS
        ]
        cells = "　".join(f"{count:>9}" for count in counts)
        lines.append(f"{algo:<20}　{cells}　{_median_seed_zero(all_records, versions, algo)}")

    lines.extend(["", "五种子平均解出比例", f"{'组合':<19}　{budget_headings}　记录数"])
    for algo in methods:
        rates = []
        for budget in READOUTS:
            lo, hi = _count_range(all_records, versions, algo, SEEDS, budget)
            rates.append(f"{lo / n_runs:.2%}" if lo == hi else f"{lo / n_runs:.2%}–{hi / n_runs:.2%}")
        cells = "　".join(f"{rate:>9}" for rate in rates)
        n_done = sum((task_id, version, algo, seed) in all_records for task_id, version in versions for seed in SEEDS)
        lines.append(f"{algo:<20}　{cells}　{n_done}/{n_runs}")
    return "\n".join(lines) + "\n"


def scored_report(records: dict[RunKey, dict], baseline: dict[RunKey, dict]) -> str:
    versions = [(task_id, version) for task_id in TASK_IDS for version in VERSION_SETS["scored"]]
    expected = {(*version, PRIMARY, seed) for version in versions for seed in SEEDS}
    if set(records) - expected or any(row.get("budget") != BUDGET for row in records.values()):
        raise ValueError(f"正式版本结果含范围外、非 {PRIMARY} 或不同预算的记录")
    ls_round = {
        key: baseline[key]
        for version in versions
        for seed in SEEDS
        if (key := (*version, BASELINE, seed)) in baseline
    }
    n_versions, n_runs = len(versions), len(versions) * len(SEEDS)
    if len(ls_round) != n_runs:
        raise ValueError(f"正式版本的 {BASELINE} 记录不齐，只有 {len(ls_round)}/{n_runs} 条")
    if any(_solved_at(row, BUDGET) is None for row in ls_round.values()):
        raise ValueError(f"正式版本的 {BASELINE} 存在预算不足 {BUDGET:,} 且未解出的记录")

    all_records = records | ls_round
    methods = (PRIMARY, BASELINE)
    k_failed = sum("evaluate_failed" in (row.get("note") or "") for row in records.values())

    budget_headings = "　".join(f"{budget:>9,}" for budget in READOUTS)
    lines = [
        f"预算曲线　scored，共 {n_versions} 个版本，{PRIMARY} 记录 {len(records)}/{n_runs} 条",
        f"两边的首次成功查询数均在 {BUDGET:,} 次处右删失；未解出或超过 {BUDGET:,} 次按无穷计，配对比较、中位数与解出数均用截断后的值。",
        f"K　evaluate_failed {k_failed} 条",
    ]
    if k_failed > 0:
        lines.append("K 不过：代码错，修好重跑后再报")

    lines.extend([
        "",
        "种子 0 解出数与首次成功查询数中位",
        f"{'方法':<18}　{budget_headings}　中位",
    ])
    for algo in methods:
        counts = [
            _format_count(_count_range(all_records, versions, algo, (0,), budget), n_versions)
            for budget in READOUTS
        ]
        cells = "　".join(f"{count:>9}" for count in counts)
        lines.append(f"{algo:<20}　{cells}　{_median_seed_zero(all_records, versions, algo)}")

    lines.extend(["", "五种子平均解出比例", f"{'方法':<18}　{budget_headings}　记录数"])
    for algo in methods:
        rates = []
        for budget in READOUTS:
            lo, hi = _count_range(all_records, versions, algo, SEEDS, budget)
            rates.append(f"{lo / n_runs:.2%}" if lo == hi else f"{lo / n_runs:.2%}–{hi / n_runs:.2%}")
        cells = "　".join(f"{rate:>9}" for rate in rates)
        n_done = sum((task_id, version, algo, seed) in all_records for task_id, version in versions for seed in SEEDS)
        lines.append(f"{algo:<20}　{cells}　{n_done}/{n_runs}")

    primary_median = _median_queries(all_records, versions, PRIMARY, SEEDS)
    baseline_median = _median_queries(all_records, versions, BASELINE, SEEDS)
    lines.extend([
        "",
        f"五种子首次成功查询数中位（共 {n_runs} 次运行）",
        f"{PRIMARY:<20}　{_format_median(primary_median)}",
        f"{BASELINE:<20}　{_format_median(baseline_median)}",
    ])

    ls_long = _format_count(_count_range(ls_round, versions, BASELINE, (0,), LONG_BUDGET), n_versions)
    lines.extend(["", f"描述（不计入判定）　{BASELINE} 种子 0 在 {LONG_BUDGET:,} 次内解出 {ls_long}"])

    earlier = later = tied = 0
    for (task_id, version_idx, _, seed), row in records.items():
        p_val = _censored_success(row)
        b_val = _censored_success(ls_round[(task_id, version_idx, BASELINE, seed)])
        if p_val < b_val:
            earlier += 1
        elif p_val > b_val:
            later += 1
        else:
            tied += 1
    lines.extend(["", f"配对　更早 {earlier}、更晚 {later}、相同 {tied}（共 {len(records)}/{n_runs} 对）"])

    min_earlier, max_later = PREDICTIONS["R1"]
    missing = n_runs - len(records)
    if missing == 0:
        r1: bool | None = earlier >= min_earlier and later <= max_later
    elif later > max_later:
        r1 = False
    elif earlier >= min_earlier and later + missing <= max_later:
        r1 = True
    else:
        r1 = None

    r2_lo, r2_hi = _count_range(all_records, versions, PRIMARY, (0,), R2_BUDGET)
    r2_target = PREDICTIONS["R2"]
    r2: bool | None = True if r2_lo >= r2_target else False if r2_hi < r2_target else None

    r3: bool | None = None if primary_median is None else primary_median <= PREDICTIONS["R3"]

    if k_failed > 0:
        overall = "不报（K 不过）"
    elif r1 is False:
        overall = "不成立"
    elif r1 is True and r2 is True and r3 is True:
        overall = "成立"
    elif r1 is True and (r2 is False or r3 is False):
        overall = "部分成立"
    else:
        overall = "数据未齐"

    lines.extend([
        "",
        f"R1　{_verdict(r1)}",
        f"R2　{_verdict(r2)}",
        f"R3　{_verdict(r3)}",
        f"总判定　{overall}",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", choices=VERSION_SETS, default="calib")
    args = parser.parse_args()
    if args.versions == "calib":
        source = RUN_DIR / "calib.jsonl"
        baseline = ROOT / "runs" / "feedback_curves" / "calib.jsonl"
        (RUN_DIR / "calib_summary.txt").write_text(
            analyze(read_records(source), read_records(baseline)), encoding="utf-8",
        )
        return
    source = RUN_DIR / "scored.jsonl"
    if not source.is_file():
        parser.error(f"还没有正式版本的结果：{source}")
    baseline = ROOT / "runs" / "feedback_curves" / "scored.jsonl"
    if not baseline.is_file():
        parser.error(f"找不到正式版本的基线结果：{baseline}")
    output = scored_report(read_records(source), read_records(baseline))
    (RUN_DIR / "scored_summary.txt").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
