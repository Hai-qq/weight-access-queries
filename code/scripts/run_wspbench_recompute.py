"""生成开发案例并输出 WSPBench 补丁预算扫描的 JSONL。"""

import argparse
import json
from pathlib import Path

from wspb.wspbench_recompute import (
    CALIBRATION_SEED,
    MENU_SIZE,
    PRACTICE_SIZES,
    SCORED_SEED_START,
    free_scan_prefixes,
    load_benchmark,
    run_scripted,
    weight_sim,
)


def parse_seeds(values, allow_scored):
    seeds = {}
    for value in values:
        for item in value.split(","):
            first, separator, last = item.partition("-")
            if not first.isdecimal() or (separator and not last.isdecimal()):
                raise ValueError(f"种子必须是非负整数或闭区间：{item}")
            start = int(first)
            end = int(last) if separator else start
            if end < start:
                raise ValueError(f"种子区间的起点大于终点：{item}")
            if end >= SCORED_SEED_START and not allow_scored:
                raise ValueError(f"种子 ≥ {SCORED_SEED_START} 已锁定，需显式传入 --allow-scored")
            if start <= CALIBRATION_SEED <= end:
                raise ValueError(f"种子 {CALIBRATION_SEED} 仅用于自带脚本校准测试")
            seeds.update(dict.fromkeys(range(start, end + 1)))
    return seeds


def case_rows(case, benchmark, seed, suite):
    menu = case.public["interventions"]
    if len(menu) != MENU_SIZE or next(iter(menu)) != "none":
        raise ValueError("预期 14 项干预，且 none 排第一")
    forecast_keys = case.public["forecast"]["keys"]
    placeholder = {patch: {key: 0.5 for key in forecast_keys} for patch in menu}
    scores = {}
    identity = {"seed": seed, "suite": suite, "case_id": case.id, "kind": case.kind}

    def row(method, K, P, selection, success):
        return {**identity, "method": method, "K": K, "P": P,
                "patch_tests": selection.patch_tests, "input_probes": selection.input_probes,
                "chosen": selection.chosen, "success": success}

    def success_for(patch):
        if patch not in scores:
            scores[patch] = case.grade(placeholder, patch)["success"]
        return scores[patch]

    for P in PRACTICE_SIZES:
        for K, selection in enumerate(free_scan_prefixes(case, MENU_SIZE, P), 1):
            yield row("free_scan", K, P, selection, success_for(selection.chosen))
        selection = weight_sim(case, P)
        yield row("weight_sim", 0, P, selection, success_for(selection.chosen))

    selection, forecasts = run_scripted(case, benchmark)
    yield row("scripted", 3, 2, selection, case.grade(forecasts, selection.chosen)["success"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", required=True, help="例如 1-40 或 1,2,3")
    parser.add_argument("--suite", action="append", choices=("hard", "hard_fixed"),
                        help="可重复指定，默认 hard")
    parser.add_argument("--out", type=Path, help="新建的 JSONL 输出路径")
    parser.add_argument("--wspbench-src", help="WSPBench 的 experiments 目录或源码根目录")
    parser.add_argument("--allow-scored", action="store_true", help="显式解锁计分种子")
    args = parser.parse_args()
    try:
        seeds = parse_seeds(args.seeds, args.allow_scored)
    except ValueError as error:
        parser.error(str(error))
    if args.out is None:
        parser.error("需要 --out")
    if args.out.exists():
        parser.error(f"输出路径已存在：{args.out}")

    benchmark = load_benchmark(args.wspbench_src)
    suites = dict.fromkeys(args.suite or ["hard"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as output:
        for suite in suites:
            for seed in seeds:
                for case in benchmark.make_cases(seed, fixed_decoy=(suite == "hard_fixed")):
                    for record in case_rows(case, benchmark, seed, suite):
                        output.write(json.dumps(record) + "\n")
                output.flush()
    print(f"已输出 {len(suites)} 个 suite、每个 {len(seeds)} 个种子至 {args.out}")


if __name__ == "__main__":
    main()
