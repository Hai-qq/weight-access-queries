"""按 suite 和案例类别汇总补丁预算、成功率与首次成功成本。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from wspb.wspbench_recompute import MENU_SIZE, PRACTICE_SIZES


def read_cases(path):
    cases = defaultdict(dict)
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            identity = (row["suite"], row["seed"], row["case_id"], row["kind"])
            cell = (row["method"], row["K"], row["P"])
            if cell in cases[identity]:
                raise ValueError(f"重复记录：{identity}, {cell}")
            cases[identity][cell] = row
    if not cases:
        raise ValueError("JSONL 没有案例")
    expected = {("free_scan", K, P) for P in PRACTICE_SIZES for K in range(1, MENU_SIZE + 1)}
    expected.update(("weight_sim", 0, P) for P in PRACTICE_SIZES)
    expected.add(("scripted", 3, 2))
    for identity, rows in cases.items():
        if rows.keys() != expected:
            raise ValueError(f"案例的预算组合不完整或含额外组合：{identity}")
    return cases


SCORED_SEEDS = range(100_000, 100_040)


def scored_verdicts(groups):
    """预注册 2026-12-05_wspbench_scored.md 的 K、W1–W3 和总判定（只看故障案例）。"""
    lines = ["预注册判定（2026-12-05_wspbench_scored.md）"]
    mismatches = 0
    results = {}
    for suite in ("hard", "hard_fixed"):
        faults = groups[suite, "故障"]
        total = len(faults)
        count = Counter(key for rows in faults for key, row in rows.items() if row["success"])
        for rows in faults:
            for P in PRACTICE_SIZES:
                mismatches += rows["free_scan", MENU_SIZE, P]["chosen"] != rows["weight_sim", 0, P]["chosen"]
        weight = count["weight_sim", 0, 12]
        parity = next((K for K in range(1, MENU_SIZE + 1) if abs(count["free_scan", K, 12] - weight) <= 1), None)
        results[suite] = (total, count["free_scan", 2, 2], weight, parity)
    k_ok = mismatches == 0
    lines.append(f"K {'通过' if k_ok else '未通过'}（K={MENU_SIZE} 的 free_scan 与 weight_sim 选择不同的案例×P 数 {mismatches}）")
    if not k_ok:
        lines.append("K 未通过，不报判定")
        return lines
    floors = {"hard": 0.60, "hard_fixed": 0.70}
    w1 = all(free * 100 <= 15 * total for total, free, _, _ in results.values())
    w2 = all(weight >= floors[suite] * total for suite, (total, _, weight, _) in results.items())
    w3 = all(parity is not None and parity >= 12 for _, _, _, parity in results.values())
    for suite, (total, free, weight, parity) in results.items():
        lines.append(f"  {suite}：free_scan K=2,P=2 {rate(free, total)}；weight_sim P=12 {rate(weight, total)}；"
                     f"P=12 最小追平 K={parity}")
    verdict = {True: "成立", False: "不成立"}
    lines.append(f"W1 {verdict[w1]}（两个 suite 的 free_scan K=2,P=2 都 ≤ 15%）")
    lines.append(f"W2 {verdict[w2]}（weight_sim P=12：hard ≥ 60%，hard_fixed ≥ 70%）")
    lines.append(f"W3 {verdict[w3]}（两个 suite 的 P=12 最小追平 K 都 ≥ 12）")
    n_true = w1 + w2 + w3
    overall = "成立" if n_true == 3 else ("不成立" if n_true == 0 or not w2 else "部分成立")
    lines.append(f"总判定 {overall}")
    return lines


def rate(count, total):
    return f"{count}/{total} ({count / total:.1%})"


def print_group(suite, category, cases):
    total = len(cases)
    successes = Counter()
    first_costs = {P: Counter() for P in PRACTICE_SIZES}
    for rows in cases:
        successes.update(key for key, row in rows.items() if row["success"])
        for P in PRACTICE_SIZES:
            for K in range(1, MENU_SIZE + 1):
                row = rows["free_scan", K, P]
                if row["success"]:
                    first_costs[P][row["patch_tests"], row["input_probes"]] += 1
                    break

    print(f"\n{suite} · {category} · {total} 个案例")
    print("free_scan 固定预算成功率")
    print("K   " + " | ".join(f"P={P:<2}".ljust(19) for P in PRACTICE_SIZES))
    for K in range(1, MENU_SIZE + 1):
        rates = [rate(successes["free_scan", K, P], total) for P in PRACTICE_SIZES]
        print(f"{K:2}  " + " | ".join(value.ljust(19) for value in rates))
    print(f"WSPBench 预算比较点 free_scan K=2, P=2  {rate(successes['free_scan', 2, 2], total)}")
    print(f"WSPBench 自带脚本  {rate(successes['scripted', 3, 2], total)}")
    for P in PRACTICE_SIZES:
        weight_success = successes["weight_sim", 0, P]
        parity = next((K for K in range(1, MENU_SIZE + 1)
                       if abs(successes["free_scan", K, P] - weight_success) <= 1), None)
        print(f"P={P:<2}  weight_sim {rate(weight_success, total)}  最小追平 K={parity}")
    for P, costs in first_costs.items():
        entries = [f"{tests}/{probes}={count}" for (tests, probes), count in sorted(costs.items())]
        print(f"P={P:<2}  首次成功成本  {' '.join(entries) or '无'}  始终未成功={total - sum(costs.values())}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--expect-dev", action="store_true",
                        help="核对两个 suite 各有种子 1–40，每种子有 4 个故障和 1 个干净对照")
    parser.add_argument("--expect-scored", action="store_true",
                        help="核对两个 suite 各有计分种子 100000–100039，并在末尾打印预注册判定")
    args = parser.parse_args()
    cases = read_cases(args.jsonl)
    for flag, seeds, label in ((args.expect_dev, range(1, 41), "开发"), (args.expect_scored, SCORED_SEEDS, "计分")):
        if not flag:
            continue
        expected = Counter({(suite, seed, category): count
                            for suite in ("hard", "hard_fixed") for seed in seeds
                            for category, count in (("故障", 4), ("干净对照", 1))})
        actual = Counter((suite, seed, "干净对照" if kind == "clean" else "故障")
                         for suite, seed, _, kind in cases)
        if actual != expected:
            parser.error(f"{label}结果的 suite、种子或案例数不完整或含额外记录")

    groups = defaultdict(list)
    for (suite, _, _, kind), rows in cases.items():
        groups[suite, "干净对照" if kind == "clean" else "故障"].append(rows)

    print("追平按固定预算成功案例数的绝对差 ≤ 1 判定。")
    print("首次成功成本由隐藏评分离线确定，显示为 补丁测试数/输入探针数=案例数。")
    for (suite, category), cases in groups.items():
        print_group(suite, category, cases)
    if args.expect_scored:
        print()
        print("\n".join(scored_verdicts(groups)))


if __name__ == "__main__":
    main()
