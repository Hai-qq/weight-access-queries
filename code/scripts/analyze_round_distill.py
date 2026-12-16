"""汇总 scanfit 的探索结果，或对冻结后的配对计分做机械检查和判定。

探索挑选规则见 docs/round_distill_strategy.md，DR1–DR4、K1–K3 见
prereg/2026-12-08_round_distill.md。没有查到成功的运行记作 +∞。
冻结后的改动（B5 求解失败时跳过 B5）见 prereg/2026-12-09_supp2_round_distill.md。
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import median

from run_feedback_curves import ROOT, SEEDS, TASK_IDS, read_records as read_interval_records
from run_round_distill import BUDGET, INTERVAL_ALGO, RUN_DIR, VERSIONS, read_configs, read_records

THRESHOLD_KEYS = ("a", "b", "c", "m", "d1", "d2")
# 出处和余量见补充说明 2026-12-08_supp_round_distill.md 第三节（只用版本 0、1 的探索结果定）。
THRESHOLDS = {"a": 144, "b": 8, "c": 40, "m": 1, "d1": 240, "d2": 191}
_BUDGET_POINTS = (1_000, 2_000, 5_000, BUDGET)
_INTERVAL_DIR = ROOT / "runs" / "round_interval"
_LLM_DIR = ROOT / "runs" / "l25_midtier"
_TASK_CLASSES = {
    "c3": tuple(task for task in TASK_IDS if task.endswith("c3")),
    "c1": tuple(task for task in TASK_IDS if task.endswith("c1")),
    "无后缀": tuple(task for task in TASK_IDS if task.endswith(("_01", "_02", "_03", "_04"))),
}
PairKey = tuple[str, int, int]
# 策略说明「探索分两轮」的预定网格，按参数表的行序和取值序嵌套展开；平局按这个顺序取靠前的。
_FIXED_B4 = {"n_sub": 400, "milp_time_limit": 60.0}
E1_GRID = [
    dict(denoise=denoise, m1=m1, complete_limit=limit, estimator="ls", refit_every=64, m2=1, **_FIXED_B4)
    for denoise in ("none", "relu_lp") for m1 in (1, 3, 6) for limit in (0, "H")
]


def e2_grid(e1_winner: dict) -> list[dict]:
    """E2 固定 E1 胜者的扫描参数，展开 estimator × B × M₂。"""
    return [
        dict(e1_winner, estimator=estimator, refit_every=refit_every, m2=m2)
        for estimator in ("ls", "deadzone") for refit_every in (32, 64, 128) for m2 in (1, 3)
    ]


def grid_problem(config_set: dict[str, dict], grid: list[dict]) -> str | None:
    """配置文件必须恰好是预定网格、顺序也相同，否则不挑胜者。"""
    if list(config_set.values()) != grid:
        return f"配置文件不是预定的 {len(grid)} 组（或顺序不同），不挑胜者"
    return None


def expected_keys(mode: str) -> set[PairKey]:
    return set(product(TASK_IDS, VERSIONS[mode], SEEDS))


def pair_key(row: dict) -> PairKey:
    return row["task_id"], row["version_idx"], row["seed"]


def query_count(row: dict) -> int | float:
    count = row["first_success"]
    return count if count is not None and count <= BUDGET else math.inf


def _quantile(ordered: list, fraction: float) -> int | float | None:
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower, upper = ordered[math.floor(position)], ordered[math.ceil(position)]
    if lower == upper or math.isinf(upper):
        return upper
    return lower + (upper - lower) * (position % 1)


def summarize(rows: Iterable[dict]) -> dict:
    counts = sorted(query_count(row) for row in rows)
    return {
        "runs": len(counts), "median": median(counts) if counts else None,
        "q1": _quantile(counts, 0.25), "q3": _quantile(counts, 0.75),
        "max": counts[-1] if counts else None, "mean": sum(counts) / len(counts) if counts else None,
        "solved": sum(math.isfinite(count) for count in counts),
        "within": {limit: sum(count <= limit for count in counts) for limit in _BUDGET_POINTS},
    }


def paired_counts(scanfit: dict[PairKey, dict], interval: dict[PairKey, dict]) -> dict:
    counts = dict(less=0, more=0, equal=0)
    for key in scanfit.keys() & interval.keys():
        left, right = query_count(scanfit[key]), query_count(interval[key])
        if left < right:
            counts["less"] += 1
        elif left > right:
            counts["more"] += 1
        else:
            counts["equal"] += 1
    return dict(counts, pairs=sum(counts.values()))


def _class_rows(rows: Iterable[dict], label: str) -> list[dict]:
    return [row for row in rows if row["task_id"] in _TASK_CLASSES[label]]


def _fast_c3(rows: Iterable[dict], m: int) -> int:
    return sum(query_count(row) <= row["n_hidden"] + 1 + m for row in _class_rows(rows, "c3"))


def _stages(rows: Iterable[dict]) -> dict:
    stages: Counter = Counter()
    notes: Counter = Counter()
    triggered = timeouts = b5_failed = 0
    for row in rows:
        stats = row.get("stats", {})
        triggered += stats.get("queries", {}).get("regress_sample", 0) > 0
        timeouts += stats.get("b4_timeouts", 0)
        b5_failed += stats.get("b5_failed", 0)
        if math.isfinite(query_count(row)):
            note = row["note"]
            notes[note] += 1
            stages[note.split(";", 1)[0].removeprefix("stage=")] += 1
    return {
        "successes": dict(stages), "success_notes": dict(notes), "regress_triggered": triggered, "b4_timeouts": timeouts,
        "b5_failed": b5_failed,
    }


def _number(value: int | float | None) -> str:
    if value is None:
        return "缺数据"
    return "+∞" if math.isinf(value) else f"{value:.8g}"


def _description(summary: dict) -> str:
    within = "，".join(f"{limit:,} 内 {count}" for limit, count in summary["within"].items())
    return (
        f"中位 {_number(summary['median'])}，Q1 {_number(summary['q1'])}，Q3 {_number(summary['q3'])}，"
        f"最大 {_number(summary['max'])}，解出 {summary['solved']}/{summary['runs']}，{within}"
    )


def _pairs_text(counts: dict) -> str:
    return f"{counts['pairs']} 对，更少 {counts['less']}，更多 {counts['more']}，相同 {counts['equal']}"


def _stages_text(stages: dict, runs: int) -> list[str]:
    phase_details = "，".join(f"{note} 共 {count}" for note, count in sorted(stages["success_notes"].items()))
    return [
        f"回退触发 {stages['regress_triggered']}/{runs}", f"成功阶段 {phase_details or '无'}",
        f"B4 整数规划超时 {stages['b4_timeouts']} 次（超时时候选取决于墙钟，那些运行不保证逐字复现）",
        f"B5 去噪求解失败、整次跳过 B5 的运行 {stages['b5_failed']} 个（补充说明 2）",
    ]


def _llm_counts(directory: Path) -> dict[str, int]:
    summary = directory / "summary.txt"
    prefix = "l25m_"
    suffix = "_v0_round"
    counts = {}
    if summary.is_file():
        for line in summary.read_text(encoding="utf-8-sig").splitlines():
            cells = [cell.strip() for cell in line.split("|")]
            if len(cells) > 4 and cells[1].startswith(prefix) and cells[1].endswith(suffix):
                task_id = "sweep_" + cells[1][len(prefix):-len(suffix)]
                if task_id in TASK_IDS and cells[3].isdigit():
                    counts[task_id] = int(cells[3])
    for task in TASK_IDS:
        if task in counts:
            continue
        session = prefix + task.removeprefix("sweep_") + suffix
        result_path = directory / session / "result.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8-sig"))
            if result["success"]:
                counts[task] = result["n_queries"]
    return counts


def pick_winner(summaries: dict[str, dict], order: Iterable[str]) -> str | None:
    """按给定顺序消解中位、解出数和平均都相同的并列。"""
    return min(
        order,
        key=lambda name: (summaries[name]["median"], -summaries[name]["solved"], summaries[name]["mean"]),
        default=None,
    )


def _round_selection(summaries: dict[str, dict], names: list[str]) -> dict:
    missing = [name for name in names if summaries[name]["missing"] or summaries[name]["short_budget"]]
    if not names:
        return {"winner": None, "status": "没有本轮配置", "candidates": names}
    if missing:
        return {"winner": None, "status": "数据未齐或预算不足", "candidates": names, "incomplete": missing}
    return {"winner": pick_winner(summaries, names), "status": "已选", "candidates": names}


def explore_report(
    rows: Iterable[dict], interval: dict[PairKey, dict], llm: dict[str, int],
    config_sets: list[dict[str, dict]] | None = None,
) -> tuple[str, dict]:
    expected = expected_keys("explore")
    groups: dict[str, dict[PairKey, dict]] = {}
    configs: dict[str, dict] = {}
    for config_set in config_sets or ():
        for name, config in config_set.items():
            if configs.setdefault(name, config) != config:
                raise ValueError(f"配置 {name} 对应了多组参数")
    for row in rows:
        key, name = pair_key(row), row["config_name"]
        if key not in expected or row["arm"] != "scanfit":
            raise ValueError(f"探索记录超出版本、任务、种子或实验臂范围，{key} {row['arm']}")
        if configs.setdefault(name, row["config"]) != row["config"]:
            raise ValueError(f"配置 {name} 对应了多组参数")
        groups.setdefault(name, {})[key] = row

    lines = ["scanfit 探索（版本 0、1）"]
    summaries = {}
    for name, config in configs.items():
        paired_rows = groups.get(name, {})
        runs = paired_rows.values()
        summary = summarize(runs)
        summary.update(
            config=config, missing=len(expected - paired_rows.keys()),
            short_budget=sum(row["budget"] != BUDGET for row in runs),
            classes={label: summarize(_class_rows(runs, label)) for label in _TASK_CLASSES},
            pairs=paired_counts(paired_rows, interval), stages=_stages(runs),
            c3_fast={m: _fast_c3(runs, m) for m in range(1, 7)},
        )
        comparisons = {}
        lines.extend((
            "", f"配置 {name}，{summary['runs']}/{len(expected)} 条，缺 {summary['missing']} 条",
            f"{_description(summary)}，平均 {_number(summary['mean'])}",
            "分系数类中位 " + "，".join(f"{label} {_number(item['median'])}" for label, item in summary["classes"].items()),
            f"与 interval fit 同版本同种子配对 {_pairs_text(summary['pairs'])}",
            *_stages_text(summary["stages"], summary["runs"]),
        ))
        if summary["short_budget"]:
            lines.append(f"低预算冒烟 {summary['short_budget']} 条")
        for m, count in summary["c3_fast"].items():
            lines.append(f"c3 查询数 ≤ H + 1 + {m}，{count}/{summary['classes']['c3']['runs']} 条")
        lines.append("规格　scanfit 版本 0 中位　rounded LLM 版本 0 的 N")
        for task in TASK_IDS:
            counts = summarize(row for row in runs if row["task_id"] == task and row["version_idx"] == 0)
            comparisons[task] = {"scanfit_median": counts["median"], "llm_n": llm.get(task)}
            lines.append(f"{task.rsplit('_', 1)[-1]}　{_number(counts['median'])}　{_number(llm.get(task))}")
        summary["llm_v0"] = comparisons
        summaries[name] = summary

    # 只按 --configs 给的预定网格和文件顺序挑；没给文件或网格不对就只出汇总。
    e1 = {"winner": None, "status": "没给 E1 配置文件（--configs），不挑胜者", "candidates": []}
    e2 = {"winner": None, "status": "等待 E1 胜者和 E2 配置文件", "candidates": []}
    if config_sets:
        names = list(config_sets[0])
        problem = grid_problem(config_sets[0], E1_GRID)
        e1 = {"winner": None, "status": problem, "candidates": names} if problem else _round_selection(summaries, names)
        if e1["winner"] is not None and len(config_sets) == 2:
            names = list(config_sets[1])
            problem = grid_problem(config_sets[1], e2_grid(configs[e1["winner"]]))
            e2 = {"winner": None, "status": problem, "candidates": names} if problem else _round_selection(summaries, names)
    for label, result in (("E1", e1), ("E2", e2)):
        lines.append(f"{label} 胜者 {result['winner']}" if result["winner"] else f"{label} {result['status']}")
    return "\n".join(lines) + "\n", {"configs": summaries, "E1": e1, "E2": e2}


def threshold_problem(thresholds) -> str | None:
    """阈值必须恰好是 a、b、c、m、d1、d2 六个键，值都是有限的数（布尔不算）；有问题返回说明，没问题返回 None。

    计分入口（run_round_distill scored2）和判定（judge_predictions）共用这一处检查。
    """
    if not isinstance(thresholds, dict) or set(thresholds) != set(THRESHOLD_KEYS):
        keys = sorted(map(str, thresholds)) if isinstance(thresholds, dict) else type(thresholds).__name__
        return f"阈值的键必须恰好是 {list(THRESHOLD_KEYS)}，现在是 {keys}"
    unfilled = [key for key in THRESHOLD_KEYS if thresholds[key] is None]
    if unfilled:
        return f"阈值未填：{unfilled}"
    bad = [key for key in THRESHOLD_KEYS if isinstance(thresholds[key], bool) or not isinstance(thresholds[key], (int, float))
           or (isinstance(thresholds[key], float) and not math.isfinite(thresholds[key]))]  # 大整数转浮点会溢出，整数直接收
    return f"阈值不是有限的数：{bad}" if bad else None


def judge_predictions(scanfit: dict[PairKey, dict], interval: dict[PairKey, dict], thresholds: dict) -> dict:
    """对完整计分网格执行预注册的含等号阈值规则。"""
    if (problem := threshold_problem(thresholds)) is not None:
        return {"status": f"{problem}（第二次批准后填）", "predictions": None, "verdict": None}
    expected = expected_keys("scored2")
    if scanfit.keys() != expected or interval.keys() != expected:
        return {"status": "计分数据未齐", "predictions": None, "verdict": None}
    pairs = paired_counts(scanfit, interval)
    c3_fast = _fast_c3(scanfit.values(), thresholds["m"])
    c1_median = summarize(_class_rows(scanfit.values(), "c1"))["median"]
    plain_median = summarize(_class_rows(scanfit.values(), "无后缀"))["median"]
    solved = summarize(scanfit.values())["solved"]
    dr1 = pairs["less"] >= thresholds["a"] and pairs["more"] <= thresholds["b"]
    dr2 = c3_fast >= thresholds["c"]
    dr3 = c1_median <= thresholds["d1"] and plain_median <= thresholds["d2"]
    dr4 = solved == len(expected)
    # 预注册第三节两句判定有重叠（DR1、DR4 成立而 DR2 或 DR3 不成立时）；按严的读法：四条全成立才算成立，
    # DR1 成立、其余有一条不成立算部分成立。用户 12-08 第二次批准时确认这个读法（补充说明第四节第 4 条）。
    verdict = "不成立"
    if dr1:
        verdict = "成立" if dr2 and dr3 and dr4 else "部分成立"
    return {
        "status": "已判定", "predictions": {"DR1": dr1, "DR2": dr2, "DR3": dr3, "DR4": dr4},
        "verdict": verdict, "c3_fast": c3_fast, "c1_median": c1_median, "plain_median": plain_median, "solved": solved,
    }


def _k_checks(scanfit: dict, interval: dict, calib: dict, expected: set[PairKey]) -> dict:
    evaluate_failed = sum("evaluate_failed" in row["note"] for row in scanfit.values())
    units_over = sum(row["max_units_per_query"] > row["k"] for row in scanfit.values())
    queries_over = sum(row["n_queries"] > row["budget"] for row in scanfit.values())
    bad_budget = sum(row["budget"] != BUDGET for row in scanfit.values())
    paired = interval.keys() & calib.keys()
    different = sorted(key for key in paired if interval[key]["first_success"] != calib[key]["first_success"])
    return {
        "K1": {"passed": not (evaluate_failed or units_over or queries_over or bad_budget),
               "evaluate_failed": evaluate_failed, "units_over": units_over, "queries_over": queries_over,
               "wrong_budget": bad_budget},
        "K2": {"passed": paired == expected and not different, "pairs": len(paired), "different": different},
        "K3": "见 tests",
    }


def scored_report(rows: Iterable[dict], calib: dict[PairKey, dict], llm: dict[str, int], thresholds: dict) -> tuple[str, dict]:
    expected = expected_keys("scored2")
    arms: dict[str, dict[PairKey, dict]] = {"scanfit": {}, "interval": {}}
    for row in rows:
        key, arm = pair_key(row), row["arm"]
        if key not in expected or arm not in arms or key in arms[arm]:
            raise ValueError(f"非法或重复的计分记录 {key} {arm}")
        arms[arm][key] = row
    scanfit, interval = arms["scanfit"], arms["interval"]
    checks = _k_checks(scanfit, interval, calib, expected)
    pairs = paired_counts(scanfit, interval)
    stages = _stages(scanfit.values())
    decision = judge_predictions(scanfit, interval, thresholds)
    k1, k2 = checks["K1"], checks["K2"]
    lines = [
        "scanfit 与 interval fit 配对计分（版本 2、3）",
        f"scanfit {len(scanfit)}/{len(expected)} 条，interval fit {len(interval)}/{len(expected)} 条",
        f"同规格、同版本、同种子 {_pairs_text(pairs)}",
        f"K1 {'通过' if k1['passed'] else '未通过'}，evaluate_failed {k1['evaluate_failed']} 条，"
        f"清零单元数越界 {k1['units_over']} 条，查询数越界 {k1['queries_over']} 条，预算不符 {k1['wrong_budget']} 条",
        f"K2 {'通过' if k2['passed'] else '未通过'}，与校准配对 {k2['pairs']}/{len(expected)}，首次成功不同 {len(k2['different'])} 条",
        "K3 见 tests",
    ]
    for key in k2["different"]:
        lines.append(f"K2 {key} 重跑 {interval[key]['first_success']}，校准 {calib[key]['first_success']}")
    if not k1["passed"] or not k2["passed"]:
        lines.append("机械检查未通过，须核查后再报判定")
        if decision["predictions"] is not None:
            decision = {"status": "机械检查未通过", "predictions": None, "verdict": None}
    if decision["predictions"] is None:
        if decision["status"] != "机械检查未通过":
            lines.append(decision["status"])
    else:
        lines.extend((
            f"DR1 更少 {pairs['less']}（阈值 ≥ {thresholds['a']}），更多 {pairs['more']}（阈值 ≤ {thresholds['b']}）",
            f"DR2 c3 查询数 ≤ H + 1 + {thresholds['m']}，{decision['c3_fast']}/60 条（阈值 ≥ {thresholds['c']}）",
            f"DR3 c1 中位 {_number(decision['c1_median'])}（阈值 ≤ {thresholds['d1']}），"
            f"无后缀中位 {_number(decision['plain_median'])}（阈值 ≤ {thresholds['d2']}）",
            f"DR4 20,000 次内解出 {decision['solved']}/{len(expected)} 条",
        ))
        lines.extend(f"{name} {'成立' if passed else '不成立'}" for name, passed in decision["predictions"].items())
        lines.append(f"总判定 {decision['verdict']}")

    lines.extend(("", *_stages_text(stages, len(scanfit)), "", "分系数类（版本 2、3 合计）"))
    classes = {}
    for label in _TASK_CLASSES:
        classes[label] = {arm: summarize(_class_rows(group.values(), label)) for arm, group in arms.items()}
        for arm, summary in classes[label].items():
            lines.append(f"{label}　{arm}　{_description(summary)}")
    lines.append("\n分规格（版本 2、3 合计与逐版本）")
    tasks = {}
    for task in TASK_IDS:
        task_results: dict = {"llm_v0_n": llm.get(task)}
        short_name = task.rsplit("_", 1)[-1]
        for arm, group in arms.items():
            runs = [row for key, row in group.items() if key[0] == task]
            summary = summarize(runs)
            versions = {version: summarize(row for row in runs if row["version_idx"] == version)
                        for version in VERSIONS["scored2"]}
            task_results[arm] = dict(summary, versions=versions)
            lines.append(f"{short_name}　{arm}　{_description(summary)}")
            for version, values in versions.items():
                lines.append(f"  版本 {version}　{_description(values)}")
        lines.append(f"  scanfit 版本 2、3 中位 {_number(task_results['scanfit']['median'])}，"
                     f"rounded LLM 版本 0 的 N {_number(llm.get(task))}")
        tasks[task] = task_results
    return "\n".join(lines) + "\n", dict(
        checks=checks, pairs=pairs, stages=stages, classes=classes, tasks=tasks, thresholds=thresholds, decision=decision,
    )


def check_code_version(rows: list[dict]) -> str:
    """所有行必须由同一版 round_distill.py 跑出（`code_sha256` 相同，且是 64 位小写十六进制），返回那个哈希。"""
    versions = {row.get("code_sha256") for row in rows}
    if len(versions) != 1 or not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in versions):
        raise ValueError(f"结果来自 {len(versions)} 个算法版本或缺算法哈希：{sorted(map(str, versions))}")
    return versions.pop()


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return "+∞" if isinstance(value, float) and math.isinf(value) else value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=VERSIONS, default="scored2")
    parser.add_argument("--dir", type=Path, default=RUN_DIR, help="JSONL 和汇总文件所在目录")
    parser.add_argument("--configs", type=Path, nargs="+", help="探索配置顺序，可依次传入 E1、E2 两份文件")
    args = parser.parse_args(argv)
    if args.configs and (args.mode != "explore" or len(args.configs) > 2):
        parser.error("--configs 仅用于探索，可传一份或两份配置文件")
    if not args.dir.is_dir():
        parser.error(f"找不到结果目录 {args.dir}")
    baseline_path = _INTERVAL_DIR / ("scored.jsonl" if args.mode == "explore" else "calib.jsonl")
    try:
        rows = list(read_records(args.dir / f"{args.mode}.jsonl").values())
        code_version = check_code_version(rows)
        expected = expected_keys(args.mode)
        baseline = {
            pair_key(row): row for row in read_interval_records(baseline_path).values()
            if row["algo"] == INTERVAL_ALGO and pair_key(row) in expected
        } if baseline_path.is_file() else {}
        llm = _llm_counts(_LLM_DIR)
        if args.mode == "explore":
            config_sets = [
                {name: asdict(config) for name, config in read_configs(path).items()} for path in args.configs or ()
            ]
            report, data = explore_report(rows, baseline, llm, config_sets)
        else:
            report, data = scored_report(rows, baseline, llm, THRESHOLDS)
        data["code_sha256"] = code_version
        report += f"算法版本 round_distill.py sha256 {code_version}\n"
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(f"无法汇总结果，{exc}")
    (args.dir / f"{args.mode}_summary.txt").write_text(report, encoding="utf-8")
    (args.dir / f"{args.mode}_summary.json").write_text(
        json.dumps(_json_safe(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(report, end="")


if __name__ == "__main__":
    main()
