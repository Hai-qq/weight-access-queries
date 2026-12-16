"""从首次成功的查询序号读出两档预算曲线，逐版本核对 K1、K2。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_feedback_curves import ALGORITHMS, ROOT, SEEDS, TASK_IDS, VERSION_SETS, algo_budget, read_records

READOUTS = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000)
TIERS = {"accuracy": ("G-acc", "Reg-acc"), "rounded": ("G-round", "Reg-round", "LS-round")}
BASELINE = ROOT / "runs" / "blackbox" / "results.jsonl"
K1_METHODS = {"G-acc": "acc_greedy", "Reg-acc": "acc_regress", "Reg-round": "round_regress"}
K1_BUDGET = 5_000
HALF = 16
# F1 填 True 启用。F2 填 (x, y)，F3 填 z，F4 填 (b_r, b_a)。
# 12-02 看过校准版本（runs/feedback_curves/calib_summary.txt）、没看计分版本时填，见预注册第二部分。
PREDICTIONS: dict[str, bool | int | tuple[int, int] | None] = {
    "F1": True,
    "F2": (18, 28),
    "F3": 30,
    "F4": (5_000, 10_000),
}

Version = tuple[str, int]
RunKey = tuple[str, int, str, int]
CountRange = tuple[int, int]


def _solved_at(row: dict | None, budget: int) -> bool | None:
    if row is None:
        return None
    first = row["first_success"]
    if first is not None:
        return first <= budget
    if row["budget"] >= budget or row["n_queries"] < row["budget"]:
        return False
    return None


def k1_report(records: dict[RunKey, dict], versions: list[Version], baseline: Path) -> list[str]:
    expected = {(*version, method) for version in versions for method in K1_METHODS.values()}
    old = {}
    with baseline.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["task_id"], row["version_idx"], row["method"]
            if key in expected:
                if key in old:
                    raise ValueError(f"{baseline} 的基线运行重复：{key}")
                old[key] = row

    lines = ["K1　种子 0、5,000 次预算与旧结果逐版本对照"]
    checked = 0
    mismatches = []
    missing = []
    for algo, method in K1_METHODS.items():
        successes = []
        for task_id, version_idx in versions:
            key = task_id, version_idx
            row = records.get((*key, algo, 0))
            base = old.get((*key, method))
            solved = _solved_at(row, K1_BUDGET)
            label = f"{task_id} v{version_idx}"
            if solved:
                successes.append(f"    {label}，{row['first_success']} 次")
            if base is None or solved is None:
                missing.append(f"  {label} {algo}，缺运行、旧结果或预算不足")
                continue
            checked += 1
            queries = min(row["n_queries"], K1_BUDGET)
            if (solved, queries) != (base["success"], base["n_queries"]):
                mismatches.append(
                    f"  {label} {algo}，长跑截取 {solved}/{queries}，旧结果 {base['success']}/{base['n_queries']}"
                )
        lines.append(f"  {algo} 解出 {len(successes)}/{len(versions)}")
        lines.extend(successes)
    lines.append(f"  已对照 {checked}/{len(expected)}，不一致 {len(mismatches)}，未核对 {len(missing)}")
    lines.extend(mismatches)
    lines.extend(missing)
    return lines


def k2_report(records: dict[RunKey, dict], versions: list[Version]) -> list[str]:
    seeds = sorted(set(SEEDS) | {key[3] for key in records})
    mismatches = []
    checked = 0
    for task_id, version_idx in versions:
        for seed in seeds:
            acc = records.get((task_id, version_idx, "G-acc", seed))
            rounded = records.get((task_id, version_idx, "G-round", seed))
            if acc is None or rounded is None:
                continue
            if acc["budget"] != rounded["budget"]:
                # 不同预算时，仅两边都已经观察到首次成功才可直接比较序号。
                if acc["first_success"] is None or rounded["first_success"] is None:
                    continue
            checked += 1
            if acc["first_success"] != rounded["first_success"]:
                mismatches.append(
                    f"  {task_id} v{version_idx} 种子 {seed}，"
                    f"G-acc={acc['first_success']}，G-round={rounded['first_success']}"
                )
    total = len(versions) * len(seeds)
    return [f"K2　已对照 {checked}/{total}，不一致 {len(mismatches)}，未核对 {total - checked}", *mismatches]


def _count_range(
    records: dict[RunKey, dict], versions: list[Version], algo: str, seeds: tuple[int, ...], budget: int,
) -> CountRange:
    # 有预算上限的算法在上限以上按上限时的解出数计（轨迹和预算无关，是下界）。
    budget = algo_budget(algo, budget)
    outcomes = [_solved_at(records.get((*version, algo, seed)), budget) for seed in seeds for version in versions]
    solved = outcomes.count(True)
    return solved, solved + outcomes.count(None)


def _format_count(bounds: CountRange, total: int) -> str:
    lo, hi = bounds
    return f"{lo}/{total}" if lo == hi else f"{lo}–{hi}/{total}（未齐）"


def _half_budget(curve: dict[int, CountRange]) -> str:
    possible = next((budget for budget, (_, hi) in curve.items() if hi >= HALF), None)
    certain = next((budget for budget, (lo, _) in curve.items() if lo >= HALF), None)
    if possible != certain:
        return "未定（数据未齐）"
    return "到不了" if certain is None else f"{certain:,} 次"


def prediction_report(
    seed0: dict[str, dict[int, CountRange]], tiers: dict[str, dict[int, CountRange]],
) -> list[str]:
    accuracy, rounded = tiers["accuracy"], tiers["rounded"]

    def exact(bounds: CountRange) -> int | None:
        return bounds[0] if bounds[0] == bounds[1] else None

    def reached(curve: dict[int, CountRange], threshold: int) -> bool | None:
        lo, hi = next((curve[b] for b in reversed(READOUTS) if b <= threshold), (0, 0))
        return True if lo >= HALF else False if hi < HALF else None

    lines = []
    for name, threshold in PREDICTIONS.items():
        if threshold is None:
            lines.append(f"{name}　预测未填")
            continue
        result = None
        if name == "F1":
            pairs = [(exact(rounded[b]), exact(accuracy[b])) for b in READOUTS if b >= 2_000]
            if all(r is not None and a is not None for r, a in pairs):
                result = all(r > a for r, a in pairs)
        elif name == "F2":
            x, y = threshold
            short = exact(seed0["LS-round"][5_000])
            long = exact(seed0["LS-round"][100_000])
            if short is not None and long is not None:
                result = short >= x and long >= y
        elif name == "F3":
            count = exact(accuracy[1_000_000])
            if count is not None:
                result = count <= threshold
        elif name == "F4":
            b_r, b_a = threshold
            r, a = reached(rounded, b_r), reached(accuracy, b_a)
            if r is not None and a is not None:
                result = r and not a
        verdict = "数据未齐" if result is None else "成立" if result else "不成立"
        lines.append(f"{name}　{verdict}")
    return lines


def analyze(records: dict[RunKey, dict], dataset: str, *, baseline: Path = BASELINE) -> str:
    versions = [(task_id, v) for task_id in TASK_IDS for v in VERSION_SETS[dataset]]
    allowed = set(versions)
    records = {key: row for key, row in records.items() if key[:2] in allowed}
    total = len(versions)
    lines = [f"预算曲线　{dataset}，共 {total} 个版本"]
    if dataset == "scored":
        lines.extend(k1_report(records, versions, baseline))
    lines.extend(k2_report(records, versions))

    seed0 = {}
    for algo in ALGORITHMS:
        lines.extend(["", algo, "预算　种子 0 解出数　五种子平均解出比例"])
        seed0[algo] = {}
        for budget in READOUTS:
            bounds = _count_range(records, versions, algo, (0,), budget)
            seed0[algo][budget] = bounds
            lo, hi = _count_range(records, versions, algo, SEEDS, budget)
            n = total * len(SEEDS)
            average = f"{lo / n:.2%}" if lo == hi else f"{lo / n:.2%}–{hi / n:.2%}（未齐）"
            capped = algo_budget(algo, budget)
            note = f"　只跑到 {capped:,}，按 {capped:,} 计" if capped < budget else ""
            lines.append(f"  {budget:>9,}　{_format_count(bounds, total)}　{average}{note}")

    tiers = {}
    for level, algos in TIERS.items():
        curve = {
            budget: (
                max(seed0[algo][budget][0] for algo in algos),
                max(seed0[algo][budget][1] for algo in algos),
            )
            for budget in READOUTS
        }
        tiers[level] = curve
        lines.extend(["", f"{level} 档　种子 0 逐点取档内最高解出数"])
        lines.extend(f"  {budget:>9,}　{_format_count(bounds, total)}" for budget, bounds in curve.items())
        lines.append(f"  首次到 {HALF}/{total}　{_half_budget(curve)}")
    lines.extend(["", *prediction_report(seed0, tiers)])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="source", type=Path, required=True)
    parser.add_argument("--set", choices=VERSION_SETS, default="scored")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve():
        parser.error("--in 和 --out 须为不同文件")
    output = analyze(read_records(args.source), args.set)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
