"""运行隐藏分组精确求解和模拟，按实例、s、反馈追加 JSONL。"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
from math import comb, factorial
from pathlib import Path
from time import monotonic

import numpy as np

from wspb.exact_dp import (
    ExactDP,
    SolveTimeout,
    bound_first_signal,
    effective_query_size,
    expected_lower_bound,
    first_hit_relaxation,
    genie_terms,
    simulate_sample_localize,
    upper_bound_sample_localize,
    validate_success_prefix,
)

INSTANCES = ((2, 2, 1), (3, 2, 1), (3, 2, 2), (4, 2, 1), (4, 2, 2), (2, 3, 1), (3, 3, 1), (3, 3, 2), (4, 3, 1))
FEEDBACKS = ("labels", "binary")
N_MAX = 60
N_RUNS = 20_000
TOLERANCE = Fraction(1, 10**12)
RESULTS = Path(__file__).resolve().parents[1] / "runs" / "exact_dp" / "results.jsonl"


def instance_name(instance: tuple[int, int, int]) -> str:
    U, r, d = instance
    return f"U{U}_r{r}_d{d}"


def parse_instance(text: str) -> tuple[int, int, int]:
    for instance in INSTANCES:
        if text in {instance_name(instance), ",".join(map(str, instance))}:
            return instance
    raise argparse.ArgumentTypeError(f"未知实例 {text!r}，请用 U,r,d，如 2,2,1")


def load_records(path: Path, *, repair_tail: bool = False) -> dict[tuple[str, int, str], dict]:
    records = {}
    if path.exists():
        with path.open("r+b" if repair_tail else "rb") as file:
            number = 0
            while True:
                start = file.tell()
                line = file.readline()
                if not line:
                    break
                number += 1
                if not line.strip():
                    continue
                complete_line = line.endswith(b"\n")
                try:
                    record = json.loads(line)
                except ValueError as error:
                    if repair_tail and not complete_line:
                        file.truncate(start)
                        print(f"已丢弃中断写入的第 {number} 行片段。", flush=True)
                        break
                    raise ValueError(f"无法读取 {path} 第 {number} 行") from error
                try:
                    key = record["instance"], record["s"], record["feedback"]
                except (KeyError, TypeError) as error:
                    raise ValueError(f"{path} 第 {number} 行缺少合法的结果键") from error
                records[key] = record
                if repair_tail and not complete_line:
                    file.write(b"\n")
    return records


def simulate(U: int, r: int, d: int, s: int, seed: int) -> dict:
    counts = simulate_sample_localize(U, r, d, s, np.random.default_rng(seed), N_RUNS)
    mean = float(counts.mean())
    half_width = 1.959963984540054 * float(counts.std(ddof=1)) / len(counts)**0.5
    return {
        "n_runs": N_RUNS,
        "seed": seed,
        "mean": mean,
        "ci95": [mean - half_width, mean + half_width],
        "minimum": int(counts.min()),
        "maximum": int(counts.max()),
    }


def _prior_counts(instance: tuple[int, int, int], feedback: str) -> tuple[int, int]:
    U, r, d = instance
    partition_count = factorial(U * r) // factorial(r) ** U
    denominator = partition_count if feedback == "labels" else partition_count // (factorial(d) * factorial(U - d))
    return partition_count, denominator


def _solve(instance: tuple[int, int, int], s: int, feedback: str, time_limit: float, prefix: list[int]) -> dict:
    U, r, d = instance
    start = monotonic()
    partition_count, denominator = _prior_counts(instance, feedback)
    counts = prefix.copy()
    expected = None
    solver = None
    status = "complete"
    try:
        solver = ExactDP(U, r, d, s, feedback, deadline=start + time_limit)
        solver.restore_success_prefix(counts, witness_seconds=min(30, time_limit / 10))
        for n in range(len(counts) + 1, N_MAX + 1):
            if counts and counts[-1] == denominator:
                break
            counts.append(solver.success_count(n))
        expected = solver.expected_value()
    except SolveTimeout:
        status = "timeout"
    return {
        "status": status,
        "phase": solver.phase if solver is not None else "precompute",
        "partition_count": partition_count,
        "denominator": denominator,
        "p_numerators": counts,
        "v_star_exact": str(expected) if expected is not None else None,
        "v_star": float(expected) if expected is not None else None,
        "state_count": solver.state_count if solver is not None else 0,
        "dp_seconds": monotonic() - start,
    }


def _first_at_least_half(values: list[Fraction]) -> int | None:
    return next((n for n, value in enumerate(values, 1) if 2 * value >= 1), None)


def _checks(instance: tuple[int, int, int], s: int, dp: dict) -> dict:
    U, r, d = instance
    probabilities = [Fraction(count, dp["denominator"]) for count in dp["p_numerators"]]
    terms = [genie_terms(U, r, d, s, T) for T in range(N_MAX)]
    envelope = [min(1, *row) for row in terms]
    violations = []
    exact_checks = 0
    saturated_checks = 0
    relaxed_checks = 0
    unchecked = []
    relaxation = first_hit_relaxation(U, r, d, s, N_MAX) if len(probabilities) < N_MAX and (not probabilities or probabilities[-1] != 1) else None
    if relaxation is not None and any(probability > relaxation[n] for n, probability in enumerate(probabilities, 1)):
        raise ArithmeticError("独立概率上界低于已算出的精确 P*")
    for n, (components, bound) in enumerate(zip(terms, envelope), 1):
        if n <= len(probabilities):
            probability = probabilities[n - 1]
        elif probabilities and probabilities[-1] == 1:
            probability = Fraction(1)
        elif bound == 1:
            saturated_checks += 1
            continue
        elif relaxation is not None and relaxation[n] <= bound + TOLERANCE:
            relaxed_checks += 1
            continue
        else:
            unchecked.append(n)
            continue
        exact_checks += 1
        if probability > bound + TOLERANCE:
            violations.append({
                "n": n, "T": n - 1, "p_star": str(probability), "bound": str(bound),
                "violated_m": {m: str(term) for m, term in enumerate(components, 1) if probability > term + TOLERANCE},
            })
    lower = expected_lower_bound(U, r, d, s)
    tail_prefix = 1 + sum(1 - probability for probability in probabilities)
    tail_lower = tail_prefix
    if dp["v_star_exact"] is not None:
        lower_result = "violation" if Fraction(dp["v_star_exact"]) + TOLERANCE < lower else "exact"
    else:
        if relaxation is not None:
            tail_lower = sum(1 - (probabilities[n - 1] if n <= len(probabilities) else relaxation[n])
                             for n in range(1, N_MAX + 1)) + 1
        if tail_prefix + TOLERANCE >= lower:
            lower_result = "tail_prefix"
        else:
            lower_result = "relaxed_tail" if tail_lower + TOLERANCE >= lower else "unchecked"
    return {
        "p_star": [float(p) for p in probabilities],
        "first_signal_bounds": [bound_first_signal(U, r, s, T) for T in range(N_MAX)],
        "l_bounds": [float(bound) for bound in envelope],
        "l_minimizing_m": [min(range(1, U + 1), key=lambda m: row[m - 1]) for row in terms],
        "l_terms": [[float(term) for term in row] for row in terms],
        "optimal_median_n": _first_at_least_half(probabilities),
        "l_median_n": _first_at_least_half(envelope),
        "l_expected": float(lower),
        "l_expected_exact": str(lower),
        "l_p_exact_checks": exact_checks,
        "l_p_saturated_checks": saturated_checks,
        "l_p_relaxation_checks": relaxed_checks,
        "relaxed_success_upper": [str(probability) for probability in relaxation[1:]] if relaxation is not None else None,
        "l_p_unchecked_n": unchecked,
        "l_p_violations": violations,
        "l_v_check": lower_result,
        "optimal_tail_prefix_exact": str(tail_prefix),
        "verified_tail_lower_exact": str(tail_lower),
    }


def run_group(
    instance: tuple[int, int, int], feedback: str, effective_s: int,
    sizes_and_seeds: list[tuple[int, int | None]], time_limit: float, previous: dict | None,
) -> list[dict]:
    U, r, d = instance
    prefix = []
    if previous is not None:
        partition_count, denominator = _prior_counts(instance, feedback)
        if (previous["partition_count"], previous["denominator"]) != (partition_count, denominator):
            raise ValueError("续跑记录的划分数或概率分母不一致")
        prefix = previous["p_numerators"]
        validate_success_prefix(prefix, denominator, comb(r * U, r * d))
    simulation_stats = {}
    for s, seed in sizes_and_seeds:
        start = monotonic()
        simulation = simulate(U, r, d, s, seed) if seed is not None else None
        simulation_stats[s] = simulation, monotonic() - start
    if previous is None or previous["status"] != "complete":
        own_simulation_time = simulation_stats.get(effective_s, (None, 0))[1]
        dp = _solve(instance, effective_s, feedback, max(0, time_limit - own_simulation_time), prefix)
    else:
        fields = ("status", "phase", "partition_count", "denominator", "p_numerators",
                  "v_star_exact", "v_star", "state_count", "dp_seconds")
        dp = {field: previous[field] for field in fields}
    records = []
    for s, _ in sizes_and_seeds:
        start = monotonic()
        simulation, simulation_time = simulation_stats[s]
        upper = upper_bound_sample_localize(U, r, d, s) if feedback == "labels" else None
        if simulation is not None:
            simulation["mean_le_ub"] = simulation["mean"] <= float(upper)
            simulation["ci95_upper_le_ub"] = simulation["ci95"][1] <= float(upper)
        record = {
            "instance": instance_name(instance), "U": U, "r": r, "d": d, "s": s,
            "effective_s": effective_s, "feedback": feedback, **dp,
            **_checks(instance, s, dp),
            "u_expected": float(upper) if upper is not None else None,
            "u_expected_exact": str(upper) if upper is not None else None,
            "simulation": simulation,
            "simulation_seconds": simulation_time,
            "elapsed_seconds": dp["dp_seconds"] + simulation_time + monotonic() - start,
        }
        records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", type=parse_instance, nargs="+", default=INSTANCES, metavar="U,r,d")
    parser.add_argument("--feedback", choices=FEEDBACKS, nargs="+", default=FEEDBACKS)
    parser.add_argument("--sizes", type=int, nargs="+", help="只跑给定的 s，取每个实例的合法交集")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--time-limit", type=float, default=1800, help="每个实例、s、反馈的用时上限（秒）")
    parser.add_argument("--retry-incomplete", action="store_true", help="重新尝试超时行，追加新结果")
    args = parser.parse_args()
    if not 0 < args.time_limit <= 1800:
        parser.error("--time-limit 必须在 (0, 1800] 秒之间")

    existing = load_records(RESULTS, repair_tail=True)
    checkpoints = {}
    for (name, _, feedback), row in existing.items():
        key = name, row["effective_s"], feedback
        rank = row["status"] == "complete", len(row["p_numerators"])
        if key not in checkpoints or rank > checkpoints[key][0]:
            checkpoints[key] = rank, row
    jobs = []
    for instance in dict.fromkeys(args.instances):
        U, r, d = instance
        name = instance_name(instance)
        sizes = [s for s in range(r * d, r * U + 1) if args.sizes is None or s in args.sizes]
        for feedback in dict.fromkeys(args.feedback):
            requested: dict[int, list[int]] = {}
            for s in sizes:
                record = existing.get((name, s, feedback))
                if record is not None and (record["status"] == "complete" or not args.retry_incomplete):
                    continue
                effective_s = effective_query_size(U, r, d, s, feedback)
                requested.setdefault(effective_s, []).append(s)
            for effective_s, group in requested.items():
                previous = checkpoints.get((name, effective_s, feedback), (None, None))[1]
                jobs.append((instance, feedback, effective_s, group, previous))
    if not jobs:
        print("没有待运行的实例。")
        return

    # 只调用原脚本的种子派生函数，模拟与求解均使用组合状态。
    if any(feedback == "labels" for _, feedback, _, _, _ in jobs):
        from run_blackbox import derive_seed
    inputs = [
        (instance, feedback, effective_s,
         [(s, derive_seed(0, instance_name(instance), s, "exact_dp_sim") if feedback == "labels" else None) for s in sizes],
         args.time_limit, previous)
        for instance, feedback, effective_s, sizes, previous in jobs
    ]
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    print(f"待运行 {len(inputs)} 个等价查询空间，{sum(len(job[3]) for job in inputs)} 行结果。", flush=True)

    def write(rows: list[dict], file) -> None:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
            print(f"{row['instance']} s={row['s']} {row['feedback']} {row['status']} "
                  f"n={len(row['p_star'])} V*={row['v_star_exact']} {row['state_count']} 状态 "
                  f"{row['elapsed_seconds']:.2f}s（停在 {row['phase']}）", flush=True)

    with RESULTS.open("a", encoding="utf-8") as file:
        if args.jobs == 1:
            for job in inputs:
                write(run_group(*job), file)
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                remaining = iter(inputs)
                pending = {pool.submit(run_group, *next(remaining)) for _ in range(min(args.jobs, len(inputs)))}
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        write(future.result(), file)
                        if (job := next(remaining, None)) is not None:
                            pending.add(pool.submit(run_group, *job))


if __name__ == "__main__":
    main()
