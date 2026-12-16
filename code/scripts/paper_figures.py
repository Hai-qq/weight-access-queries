"""从已有结果生成论文图和可追溯的绘图数据。"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import binomtest

from analyze_black_tools import outcome
from analyze_feedback_curves import READOUTS, TIERS, _count_range
from analyze_l25_q import feedback_of
from analyze_sweep import classify_result
from make_r45pair_plan import FOLLOWUP_BUDGET, MAIN_BUDGET, RETRY_SUFFIX, effective_result
from run_feedback_curves import algo_budget

CODE = Path(__file__).resolve().parents[1]
PROJECT = CODE.parent
RUNS = CODE / "runs"
DATA = CODE / "data"
BLACKBOX = RUNS / "blackbox"
DEFAULT_OUTDIR = PROJECT / "论文" / "manuscript" / "figures"
NEON_XHIGH = "gemini-4-neon-xhigh"
# 论文里的 interval fit：12-04 预注册（code/prereg/2026-12-04_rounded_interval.md），归入 rounded 档。
INTERVAL_ALGO = "deadzone+uniform"
INTERVAL_TIER = "rounded"
INTERVAL_BUDGET = 20_000
# 第二批预注册：code/prereg/2026-12-05_acc_tabu.md、2026-12-05_distilled_lean.md。
TABU_ALGO = "tabu-medium"
LEAN_METHOD = "lean"
LEAN_BUDGET = 20_000
# 第三批预注册：code/prereg/2026-12-08_round_distill.md（DR1 成立，总判定部分成立）。图 1 rounded 档的最佳脚本
# 照 lean 的做法用留出版本 2–3、种子 0–4 的全部 160 个运行合并取中位（12-09 用户定）。
SCANFIT_METHOD = "round_distill_scanfit"
SCANFIT_BUDGET = 20_000
SCANFIT_VERSIONS = (2, 3)
SCANFIT_SEEDS = tuple(range(5))
# 汇总 scored2_summary.txt「分系数类」那几行的类名；规格名以 c3、c1 结尾的归那一类，其余（01–04）是无后缀。
SCANFIT_CLASSES = ("c3", "c1", "无后缀")
# 版本 0 的不读权重工具会话：code/prereg/2026-12-05_l25_midtier_llm.md。
MIDTIER_SESSION_SUFFIX = {"rounded": "round", "accuracy": "acc"}

BLUE = "#0072B2"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
GREEN = "#009E73"
GRAY = "#999999"
LIGHT_GRAY = "#DDDDDD"
SKY = "#56B4E9"
SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

STYLE = {
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def source(path, **selector):
    return {"path": path.relative_to(PROJECT).as_posix(), **selector}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [
            (json.loads(line), source(path, line=number))
            for number, line in enumerate(stream, 1) if line.strip()
        ]


def summary_row(path, pattern):
    matches = [
        (match, source(path, line=number))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if (match := re.match(pattern, line))
    ]
    if len(matches) != 1:
        raise ValueError(f"{path.name}: {pattern!r} 匹配 {len(matches)} 行，预期 1 行")
    return matches[0]


def check(actual, expected, ref):
    if actual != expected:
        raise ValueError(f"{ref}: 记录重算为 {actual!r}，对照值为 {expected!r}")


def fraction(text):
    numerator, denominator = text.split("/")
    return int(numerator), int(denominator)


def session_rows(experiment):
    return [
        (read_json(path), source(path, record="整个 result.json"))
        for path in sorted((RUNS / experiment).glob("*/result.json"))
    ]


def session_count(rows, *, failures=False):
    outcomes = []
    for row, ref in rows:
        status = classify_result(row)
        if status == "valid":
            status = "success" if row["success"] else "wrong"
        outcomes.append({"source": ref, "outcome": status})
    valid = sum(row["outcome"] in {"success", "wrong", "exhausted"} for row in outcomes)
    successes = sum(row["outcome"] == "success" for row in outcomes)
    return {
        "numerator": valid - successes if failures else successes,
        "denominator": valid,
        "sessions": outcomes,
    }


def rate(counts):
    numerator, denominator = counts["numerator"], counts["denominator"]
    ci = binomtest(numerator, denominator).proportion_ci(confidence_level=0.95, method="exact")
    return {**counts, "rate": numerator / denominator, "ci95": [ci.low, ci.high]}


def count_pair(counts):
    return counts["numerator"], counts["denominator"]


def feedback_llm(versions):
    conditions = [
        ("q=0", "sweep_neon", "white", 0, "bin", "white q=0", "0"),
        ("q=2\nbin.", "l25_q2", "white", 2, "bin", "white q=2(bin)", "2"),
        ("q=2\nacc.", "l25_q2acc", "white", 2, "acc", "white q=2(acc)", "q=2(acc)"),
        ("Tools", "l25_tools", "white_tools", 0, "bin", "white_tools q=0", None),
    ]
    bars = []
    for label, experiment, condition, budget, feedback, robust_label, q_label in conditions:
        rows = [
            (row, ref) for row, ref in session_rows(experiment)
            if (row["task_id"], row["version_idx"]) in versions
            and (row["condition"], row["q"], feedback_of(row)) == (condition, budget, feedback)
            and row["model"] == NEON_XHIGH
        ]
        check(sorted((row["task_id"], row["version_idx"]) for row, _ in rows),
              sorted(versions), experiment)
        counts = rate(session_count(rows))
        for session, (row, _) in zip(counts["sessions"], rows, strict=True):
            session.update(task_id=row["task_id"], version=row["version_idx"])
        match, ref = summary_row(RUNS / "robustness_summary.txt",
                                 rf"^\s+{re.escape(robust_label)}\s+成 (\d+/\d+)（")
        check(count_pair(counts), fraction(match[1]), ref)
        checks = [ref]
        if q_label is not None:
            match, ref = summary_row(RUNS / "l25_q2acc_summary.txt",
                                     rf"^white\s+{re.escape(q_label)}\s+0\s+(\d+)\s+(\d+)\s")
            check(count_pair(counts), (int(match[2]), int(match[1])), ref)
            checks.append(ref)
        bars.append({"label": label, **counts, "summary_checks": checks})
    return bars


def solved_points(successes):
    start, stop = 10, READOUTS[-1]
    budgets = sorted({start, *READOUTS, *(q for q in successes if start < q < stop)})
    return [{"budget": q, "solved": sum(first <= q for first in successes)} for q in budgets]


def feedback_curves(versions, raw):
    path = RUNS / "feedback_curves" / "scored.jsonl"
    by_key = {}
    records = defaultdict(list)
    for row, ref in read_jsonl(path):
        if row["seed"] != 0:
            continue
        key = row["task_id"], row["version_idx"], row["algo"], row["seed"]
        check(key in by_key, False, ref)
        by_key[key] = row
        first = row["first_success"]
        check(row["budget"], algo_budget(row["algo"], READOUTS[-1]), ref)
        if first is not None:
            check(0 < first <= row["n_queries"] <= row["budget"], True, ref)
        records[row["algo"]].append({
            "task_id": key[0], "version": key[1], "first_success": first,
            "budget": row["budget"], "source": ref,
        })
    check(sorted(by_key), sorted((*version, algo, 0) for version in versions
                                 for algos in TIERS.values() for algo in algos), path.name)

    start, stop = 10, READOUTS[-1]
    curves = {"seed": 0, "readout_budgets": list(READOUTS)}
    for method, data in raw.items():
        rows = [{**row, "first_success": row["queries"] if row["success"] else None}
                for row in data["records"]]
        successes = [row["first_success"] for row in rows if row["first_success"] is not None]
        points = solved_points(successes)
        curves[method] = {"records": rows, "points": points,
                          "readout_counts": [point["solved"] for point in points if point["budget"] in READOUTS]}

    summary = path.with_name("scored_summary.txt")
    lines = summary.read_text(encoding="utf-8").splitlines()
    interval, interval_refs = interval_fit_records(versions)
    for tier, algos in TIERS.items():
        extra = interval if tier == INTERVAL_TIER else []
        _, header = summary_row(summary, rf"^{tier} 档\s")
        # 每次跃迁取同一预算下的档内最大值，保留各算法自己的逐版本记录。
        budgets = sorted({start, stop, *READOUTS, *(row["first_success"] for algo in algos
                           for row in records[algo] if row["first_success"] is not None
                           and start < row["first_success"] < stop),
                          *(row["first_success"] for row in extra if start < row["first_success"] < stop)})
        points, prior = [], []
        for budget in budgets:
            counts = []
            for algo in algos:
                low, high = _count_range(by_key, versions, algo, (0,), budget)
                check(low, high, (path.name, algo, budget))
                counts.append(low)
            # 12-02 的 scored_summary.txt 只含原有算法，对照用不含 interval fit 的最大值。
            prior.append(max(counts))
            # interval fit 每次都在预算内解出（interval_fit_records 已核），任何预算下的解出数都是精确值。
            counts.extend([sum(row["first_success"] <= budget for row in extra)] if extra else [])
            points.append({"budget": budget, "solved": max(counts)})
        readouts = [(point, old) for point, old in zip(points, prior) if point["budget"] in READOUTS]
        refs = []
        for offset, (point, old) in enumerate(readouts, 1):
            line = header["line"] + offset
            ref = source(summary, line=line)
            budget, count = lines[line - 1].split()
            check((point["budget"], old, len(versions)),
                  (int(budget.replace(",", "")), *fraction(count)), ref)
            refs.append(ref)
        tier_records = {algo: records[algo] for algo in algos}
        if extra:
            tier_records[INTERVAL_ALGO] = extra
            refs.extend(interval_refs)
        curves[tier] = {"algorithms": tier_records, "points": points,
                        "readout_counts": [point["solved"] for point, _ in readouts], "summary_checks": refs}
    # 虚线图例指 G-acc 本身，不能用 accuracy 档内多算法的最大值。
    greedy = records["G-acc"]
    points = solved_points([row["first_success"] for row in greedy if row["first_success"] is not None])
    _, header = summary_row(summary, r"^G-acc$")
    refs = []
    for offset, point in enumerate((point for point in points if point["budget"] in READOUTS), 2):
        line = header["line"] + offset
        ref = source(summary, line=line)
        budget, count, *_ = lines[line - 1].split()
        check((point["budget"], point["solved"], len(versions)),
              (int(budget.replace(",", "")), *fraction(count)), ref)
        refs.append(ref)
    curves["accuracy_greedy"] = {"points": points, "summary_checks": refs}
    return curves


def interval_summary_row():
    """round_interval/scored_summary.txt 里 interval fit 种子 0 的解出数和中位那一行。"""
    summary = RUNS / "round_interval" / "scored_summary.txt"
    fractions = r"\s+".join([r"(\d+/\d+)"] * 5)
    match, ref = summary_row(summary, rf"^{re.escape(INTERVAL_ALGO)}\s+{fractions}\s+([\d,]+)$")
    header = summary.read_text(encoding="utf-8").splitlines()[ref["line"] - 2].split()
    check(header[0], "方法", ref)
    budgets = [int(text.replace(",", "")) for text in header[1:6]]
    check(budgets, list(READOUTS[:5]), ref)
    return summary, ref, dict(zip(budgets, (fraction(text) for text in match.groups()[:5]))), match[6]


def interval_fit_records(versions):
    """rounded 档的 interval fit（12-04 预注册），种子 0 的逐版本记录。

    预算 20,000；32 个版本全部在预算内解出，查询轨迹和预算无关，所以任何更大预算下的解出数都是精确值，
    不是下界。这里核对全部解出，否则报错。
    """
    path = RUNS / "round_interval" / "scored.jsonl"
    rows = {}
    for row, ref in read_jsonl(path):
        if row["seed"] != 0:
            continue
        check(row["algo"], INTERVAL_ALGO, ref)
        key = row["task_id"], row["version_idx"]
        check(key in rows, False, ref)
        first = row["first_success"]
        check(row["budget"], INTERVAL_BUDGET, ref)
        check(first is not None and 0 < first <= row["n_queries"] <= row["budget"], True, ref)
        rows[key] = {"task_id": key[0], "version": key[1], "first_success": first,
                     "budget": row["budget"], "source": ref}
    keys = sorted(tuple(version) for version in versions)
    check(sorted(rows), keys, path.name)
    _, ref, counts, _ = interval_summary_row()
    for budget, expected in counts.items():
        check((sum(row["first_success"] <= budget for row in rows.values()), len(rows)), expected,
              (ref, budget))
    return [rows[key] for key in keys], [ref]


def tabu_curve(versions):
    path = RUNS / "acc_search" / "scored.jsonl"
    stop = READOUTS[-1]
    records = []
    for row, ref in read_jsonl(path):
        if (row["algo"], row["seed"]) != (TABU_ALGO, 0):
            continue
        first = row["first_success"]
        check(row["budget"], stop, ref)
        if first is not None:
            check(0 < first <= row["n_queries"] <= stop, True, ref)
        records.append({"task_id": row["task_id"], "version": row["version_idx"],
                        "first_success": first, "budget": row["budget"], "source": ref})
    check(sorted((row["task_id"], row["version"]) for row in records), sorted(versions), path.name)
    successes = [row["first_success"] for row in records if row["first_success"] is not None]
    n_unsolved = len(records) - len(successes)
    value = median(successes + [math.inf] * n_unsolved)
    points = solved_points(successes)
    readout_counts = [point["solved"] for point in points if point["budget"] in READOUTS]

    summary = path.with_name("scored_summary.txt")
    match, ref = summary_row(summary, rf"^{TABU_ALGO}\s+((?:\d+\s+){{{len(READOUTS)}}})[\d,]+\s+([\d,.]+)$")
    denominator, header = summary_row(summary, r"^种子 0 解出版本数（分母 (\d+)）$")
    lines = summary.read_text(encoding="utf-8").splitlines()
    columns = lines[header["line"]].split("\t")[1:-2]
    check(list(READOUTS), [int(text.replace(",", "")) for text in columns], header)
    check(ref["line"], header["line"] + 2, ref)
    check(len(versions), int(denominator[1]), header)
    check(readout_counts, [int(count) for count in match[1].split()], ref)
    check(value, float(match[2].replace(",", "")), ref)
    return {"algorithm": TABU_ALGO, "seed": 0, "budget": stop, "median": value,
            "numerator": len(successes), "denominator": len(records), "n_unsolved": n_unsolved,
            "records": records, "points": points, "readout_counts": readout_counts,
            "source": source(path, algo=TABU_ALGO, seed=0), "summary_checks": [header, ref]}


def midtier_llm(versions, prefix):
    path = RUNS / "l25_midtier" / "summary.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    results = {}
    for tier, suffix in MIDTIER_SESSION_SUFFIX.items():
        _, start = summary_row(path, rf"^{tier}$")
        match, ref = summary_row(path, rf"^{tier} 预算曲线（成功数/可计入会话数）(.+)，N 中位 ([\d.]+)$")
        sessions = []
        for number in range(start["line"] + 1, ref["line"]):
            line = lines[number - 1]
            if not line.startswith("| l25m_"):
                continue
            session_id, status, queries = (field.strip() for field in line.split("|")[1:4])
            row_ref = source(path, line=number)
            session_match = re.fullmatch(rf"l25m_S4_L25_d0_(\w+)_v(\d+)_{suffix}", session_id)
            check(session_match is not None, True, row_ref)
            task_id, version = prefix + session_match[1], int(session_match[2])
            status = status.removesuffix("（重跑）")
            if status == "有效·成功":
                queries = int(queries.replace(",", ""))
                check(queries > 0, True, row_ref)
                result = "success"
            else:
                result, expected = {
                    "有效·失败": ("wrong", "+∞"), "耗尽·失败": ("exhausted", "+∞"),
                    "无效": ("invalid", "—"), "报错": ("error", "—"),
                }[status]
                check(queries, expected, row_ref)
                queries = None
            sessions.append({"task_id": task_id, "version": version, "outcome": result,
                             "queries": queries, "source": row_ref})
        check(sorted((row["task_id"], row["version"]) for row in sessions),
              sorted(key for key in versions if key[1] == 0), ref)
        successes = sorted((row for row in sessions if row["outcome"] == "success"),
                           key=lambda row: row["queries"])
        failures = sum(row["outcome"] in {"wrong", "exhausted"} for row in sessions)
        denominator = len(successes) + failures
        value = median([row["queries"] for row in successes] + [math.inf] * failures)
        readouts = re.findall(r"([\d,]+) 次 (\d+/\d+)", match[1])
        for budget_text, count in readouts:
            budget = int(budget_text.replace(",", ""))
            check((sum(row["queries"] <= budget for row in successes), denominator), fraction(count), ref)
        check((len(successes), denominator), fraction(readouts[-1][1]), ref)
        check(value, float(match[2]), ref)
        results[tier] = {"model": NEON_XHIGH, "median": value, "numerator": len(successes),
                         "denominator": denominator, "sessions": sessions,
                         "points": [{"budget": row["queries"], "fraction": rank / denominator,
                                     "source": row["source"]} for rank, row in enumerate(successes, 1)],
                         "summary_checks": [ref]}
    return results


def feedback_data():
    results_path = BLACKBOX / "results.jsonl"
    tasks_path = DATA / "sweep" / "summary.json"
    prefix = "sweep_S4_L25_d0_"
    task_data = read_json(tasks_path)["tasks"]
    methods = defaultdict(dict)
    for row, ref in read_jsonl(results_path):
        if row["task_id"].startswith(prefix):
            key = row["task_id"], row["version_idx"]
            result = {"task_id": key[0], "version": key[1], "queries": row["n_queries"],
                      "success": row["success"], "source": ref}
            if key in methods[row["method"]]:
                raise ValueError(f"{ref}: {row['method']} 有重复版本 {key}")
            methods[row["method"]][key] = result

    # 单元扫描覆盖原始 32 个版本，分解另外覆盖 12 个后增版本。
    versions = sorted(methods["raw_scan"])
    core = {}
    for method in ("raw_scan", "raw_group_decomp", "acc_greedy", "white_algo"):
        keys = methods[method].keys()
        if method == "raw_group_decomp":
            keys = {key for key in keys if not re.match(r"1[234]c", key[0].removeprefix(prefix))}
        check(sorted(keys), versions, method)
        core[method] = [methods[method][key] for key in versions]

    # 二元反馈的精确上限只在已证唯一的版本上成立：唯一性看 uniqueness 结果（重跑那份覆盖主跑同一版本）。
    # 12-02 Codex 审稿查出：原来对全部 32 个版本取 min/median/max，把超时没证完的 06c1 v1 也算进去了。
    uniqueness = {}
    for path in (RUNS / "uniqueness" / "sweep.jsonl", RUNS / "uniqueness" / "rerun_06c1_v1.jsonl"):
        for row, ref in read_jsonl(path):
            uniqueness[row["task_id"], row["version_idx"]] = {"status": row["status"], "source": ref}
    binary_points = []
    for task_id, version in versions:
        task = task_data[task_id]
        status = uniqueness[task_id, version]
        binary_points.append({
            "task_id": task_id, "version": version, "H": task["H"], "k": task["k"],
            "q_half": math.comb(task["H"], task["k"]) / 2 - 1,
            "H_plus_2": task["H"] + 2,
            "proven_unique": status["status"] == "unique", "uniqueness_source": status["source"],
            "source": source(tasks_path, record=f"tasks.{task_id}", fields=["H", "k"]),
        })

    raw = {}
    generator = np.random.default_rng(0)
    for method in ("raw_group_decomp", "raw_scan"):
        records = core[method]
        for point, offset in zip(records, generator.uniform(-0.16, 0.16, len(records)), strict=True):
            point["x_jitter"] = float(offset)
        values = [point["queries"] for point in records]
        raw[method] = {
            "median": median(values), "quartiles": np.quantile(values, [0.25, 0.75]).tolist(),
            "records": records,
        }

    summary = BLACKBOX / "summary.txt"
    match, summary_ref = summary_row(summary, r"^S4_L25_d0\s+(\d+\s+\S+\s+\S+\s+.*\/\S+)$")
    fields = match[1].split()
    check(len(versions), int(fields[0]), summary_ref)
    check(raw["raw_scan"]["median"], float(fields[6]), summary_ref)
    check(median(point["queries"] for point in methods["raw_group_decomp"].values()),
          float(fields[13].split("/")[1]), summary_ref)
    match, budget_ref = summary_row(summary, r"^S4_L25_d0\s+acc_greedy\s+(?:\d+/\d+\s+){4}(\d+/\d+)\s*$")
    budget = int(fields[9])
    accuracy = core["acc_greedy"]
    successes = [point for point in accuracy if point["success"] and point["queries"] <= budget]
    censored = [point for point in accuracy if not point["success"]]
    check((len(successes), len(accuracy)), fraction(match[1]), budget_ref)
    check({point["queries"] for point in censored}, {budget}, summary_ref)
    check(len(successes) + len(censored), len(accuracy), summary_ref)
    white = core["white_algo"]
    check({point["queries"] for point in white}, {0}, summary_ref)
    white_success = sum(point["success"] for point in white)
    check(white_success / len(white), float(fields[10]), summary_ref)

    llm = feedback_llm(set(versions))
    outcomes = [{(row["task_id"], row["version"]): row for row in condition["sessions"]}
                for condition in llm]
    by_version = []
    for point in sorted(binary_points, key=lambda row: (row["H"], row["task_id"], row["version"])):
        key = point["task_id"], point["version"]
        scan = methods["raw_scan"][key]
        check(scan["queries"], point["H_plus_2"], scan["source"])
        by_version.append({
            "task_id": key[0], "version": key[1], "H": point["H"], "source": point["source"],
            "scan": scan, "decomposition": methods["raw_group_decomp"][key],
            "accuracy": methods["acc_greedy"][key], "llm": [condition[key] for condition in outcomes],
        })

    values = [point["q_half"] for point in binary_points if point["proven_unique"]]
    curves = feedback_curves(versions, raw)
    curves["accuracy_tabu"] = tabu_curve(versions)
    return {
        "n_versions": len(versions),
        "binary": {
            "n_proven_unique": len(values),
            "min": min(values), "median": median(values), "max": max(values),
            "annotation_power": math.floor(math.log10(min(values))), "records": binary_points,
        },
        "accuracy": {"budget": budget, "successes": successes, "n_censored": len(censored),
                     "censored": censored, "summary_checks": [summary_ref, budget_ref]},
        "raw": raw,
        "median_H_plus_2": median(point["H_plus_2"] for point in binary_points),
        "white_box": {"queries": white[0]["queries"], "numerator": white_success,
                      "denominator": len(white), "records": white},
        "llm": llm,
        "by_version": by_version,
        "curves": curves,
        "midtier_llm": midtier_llm(versions, prefix),
    }


def redundancy_llm(levels):
    grouped = defaultdict(list)
    summaries = {"red": ("red_llm", {"R1"}), "redt": ("redt_llm", {"RT"}),
                 "redd1": ("redd_llm", {"D1"}), "reddt": ("redd_llm", {"DT"})}
    refs = defaultdict(list)
    for stem, (summary, families) in summaries.items():
        for suffix, condition in (("white", "white"), ("tools", "white_tools")):
            cells = defaultdict(list)
            for row, ref in session_rows(f"{stem}_{suffix}"):
                _, scale, family, level, _ = row["task_id"].split("_")
                if scale in {"S2", "S3"} and family in families:
                    check((row["condition"], row["q"], row["model"]), (condition, 0, NEON_XHIGH), ref)
                    cells[(scale, family, int(level[1:]))].append((row, ref))
            path = RUNS / f"{summary}_summary.txt"
            family_pattern = "|".join(sorted(families))
            for line, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                match = re.match(rf"^\s*{condition}\s+(S[23])\s+({family_pattern})\s+"
                                 r"(\d+)\s+(?:\S+\s+){4}(\d+/\d+)\s", raw)
                if match:
                    scale, family, level, expected = match.groups()
                    key = (scale, family, int(level))
                    rows = cells.pop(key, [])
                    ref = source(path, line=line)
                    check(count_pair(session_count(rows)), fraction(expected), ref)
                    grouped[key[2]].extend(rows)
                    refs[key[2]].append(ref)
            check(dict(cells), {}, path.name)

    plan = DATA / "plans" / "red_r45_white.jsonl"
    planned = {row["session_id"]: ref for row, ref in read_jsonl(plan)}
    extra = session_rows("red_r45_white")
    check(sorted(row["session_id"] for row, _ in extra), sorted(planned), plan.name)
    for row, ref in extra:
        match = re.fullmatch(r"red_S3_R1_r([45])_\d+", row["task_id"])
        check((row["condition"], row["q"], row["model"]), ("white", 0, NEON_XHIGH), ref)
        level = int(match[1])
        grouped[level].append((row, ref))
        refs[level].append(planned[row["session_id"]])

    return [
        {"r": level, **session_count(grouped[level]), "summary_checks": refs[level]}
        for level in levels
    ]


def weightfree_llm_data():
    def record(row, ref, summary_ref):
        _, scale, _, level, _ = row["task_id"].split("_")
        return {"task_id": row["task_id"], "version": row["version_idx"], "r": int(level[1:]),
                "scale": scale, "session_id": row["session_id"], "condition": row["condition"],
                "queries": row.get("n_queries", row["q"]), "success": outcome(row, classify_result(row)) == "成",
                "source": ref, "summary_source": summary_ref}

    records = []
    pairs = {}
    pair_summary = RUNS / "r45pair_summary.txt"
    for row, ref in session_rows("r45pair"):
        if row["session_id"].endswith(RETRY_SUFFIX):
            continue
        if classify_result(row) == "error":
            retry = effective_result(RUNS / "r45pair", row["session_id"])
            check(retry is not None, True, ref)
            check((retry.result["task_id"], retry.result["version_idx"], retry.result["condition"]),
                  (row["task_id"], row["version_idx"], row["condition"]), ref)
            row, ref = retry.result, source(retry.path, record="整个 result.json")
        check((row["version_idx"], row["q"], row["model"]), (0, 0, NEON_XHIGH), ref)
        key = row["task_id"], row["condition"]
        check(key in pairs, False, ref)
        pairs[key] = row, ref

    followups = {}
    for row, ref in session_rows("r45pair_b20k"):
        key = row["task_id"], row["version_idx"]
        check(key in followups, False, ref)
        check((row["condition"], row["query_budget"], row["q"], row["model"]),
              ("black_tools", FOLLOWUP_BUDGET, 0, NEON_XHIGH), ref)
        followups[key] = row, ref
    match, followup_summary = summary_row(
        pair_summary, r"^B7 成功会话查询数｜中位 ([\d.]+)，最大 (\d+)（(\d+) 个会话）$",
    )
    followup_counts = (float(match[1]), int(match[2]), int(match[3]))
    for task_id, condition in sorted(pairs):
        if condition != "black_tools":
            continue
        black, black_ref = pairs[task_id, condition]
        white_condition = "white_tools_file" if task_id.startswith("red_S4_") else "white_tools"
        white, white_ref = pairs[task_id, white_condition]
        match, ref = summary_row(pair_summary, rf"^\| {re.escape(task_id)} \| (.+) \|$")
        level, _, _, _, _, white_status, white_result, black_status, black_result, queries, *_ = match[1].split(" | ")
        check((classify_result(black), black["n_queries"]), (black_status, int(queries)), ref)
        check(classify_result(white), white_status, ref)
        check(black["query_budget"], MAIN_BUDGET, black_ref)
        point = record(black, black_ref, ref)
        point["white_tools"] = record(white, white_ref, ref)
        check((point["r"], point["success"], point["white_tools"]["success"]),
              (int(level), black_result == "成", white_result == "成"), ref)
        point["followup"] = None
        if not point["success"]:
            check(point["queries"], MAIN_BUDGET, black_ref)
            row, retry_ref = followups.pop((task_id, black["version_idx"]))
            point["followup"] = record(row, retry_ref, followup_summary)
            check(MAIN_BUDGET < point["followup"]["queries"] <= FOLLOWUP_BUDGET, True, retry_ref)
        records.append(point)
    check(len(pairs), 2 * len(records), pair_summary.name)
    check(followups, {}, followup_summary)
    queries = [point["followup"]["queries"] for point in records
               if point["followup"] and point["followup"]["success"]]
    check((median(queries), max(queries), len(queries)), followup_counts, followup_summary)

    red_tools = {(row["task_id"], row["version_idx"]): (row, ref) for row, ref in session_rows("red_tools")}
    for row, ref in session_rows("black_tools"):
        if not re.fullmatch(r"red_S[23]_R1_r[23]_\d+", row["task_id"]):
            continue
        summary = RUNS / "black_tools_summary.txt"
        match, summary_ref = summary_row(summary, rf"^\| {re.escape(row['session_id'])} \| (.+) \|$")
        result, status, queries, _, _, _, _, _, white_result, *_ = match[1].split(" | ")
        check((classify_result(row), outcome(row, classify_result(row)), row["n_queries"]),
              (status, result, int(queries)), summary_ref)
        check((row["condition"], row["query_budget"], row["model"]),
              ("black_tools", MAIN_BUDGET, NEON_XHIGH), ref)
        white, white_ref = red_tools[row["task_id"], row["version_idx"]]
        check((white["condition"], white["model"]), ("white_tools", NEON_XHIGH), white_ref)
        check(outcome(white, classify_result(white)), white_result, summary_ref)
        records.append({**record(row, ref, summary_ref), "white_tools": record(white, white_ref, summary_ref),
                        "followup": None})

    white = [point["white_tools"] for point in records]
    check({row["queries"] for row in white}, {0}, "读权重加工具臂")
    successes = sum(row["success"] for row in white)
    check((successes, len(white)), (36, 36), "两组汇总所列的读权重加工具臂")
    return {"budget": MAIN_BUDGET, "followup_budget": FOLLOWUP_BUDGET, "records": records,
            "white_tools": {"queries": white[0]["queries"], "numerator": successes, "denominator": len(white)}}


def distilled_lean_data(tasks):
    # 预注册 D1 的格：S4 R1 每个 r 的全部 lean 记录（留出版本 2–3 × 种子 0–4）。r≤4 与图中 s=k 曲线同一批任务；
    # r=5 的预注册格另含 redundant_r5new 的 4 个新规格（共 8 个），中位 2,529.5 按全格算，和正文、表 1 一致。
    path = RUNS / "distilled_scored" / "scored.jsonl"
    summary = path.with_name("scored_summary.txt")
    lines = summary.read_text(encoding="utf-8").splitlines()
    records = defaultdict(list)
    for row, ref in read_jsonl(path):
        r = row["r"]
        if (row["method"], row["budget"]) != (LEAN_METHOD, LEAN_BUDGET) or not row["task_id"].startswith(f"red_S4_R1_r{r}_"):
            continue
        check(row["S"], "S4", ref)
        check(row["evaluate_ok"], True if row["success"] else None, ref)
        check("evaluate_failed" in row["note"], False, ref)
        check(0 <= row["queries"] <= row["budget"], True, ref)
        records[r].append({"task_id": row["task_id"], "version": row["version_idx"], "seed": row["seed"],
                           "queries": row["queries"], "success": row["success"], "source": ref})

    lean = []
    for r, cell in sorted(tasks.items()):
        rows = records[r]
        if r == 1 and not rows:
            continue
        task_ids = sorted({row["task_id"] for row in rows})
        if r < 5:
            check(task_ids, sorted(cell), (path.name, r))
        else:
            check(set(cell) <= set(task_ids), True, (path.name, r))
        check(sorted((row["task_id"], row["version"], row["seed"]) for row in rows),
              sorted((task_id, version, seed) for task_id in task_ids for version in (2, 3) for seed in range(5)),
              (path.name, r))
        value = median(row["queries"] if row["success"] else math.inf for row in rows)
        solved = sum(row["success"] for row in rows)
        _, header = summary_row(summary, rf"^S4 r={r}$")
        ref = source(summary, line=header["line"] + 1)
        match = re.fullmatch(r"\s+lean 中位 ([\d.]+)，.+，解出 (\d+/\d+)，已读 (\d+)/\d+", lines[header["line"]])
        check(match is not None, True, ref)
        check((solved, len(rows)), fraction(match[2]), ref)
        check(len(rows), int(match[3]), ref)
        check(value, float(match[1]), (ref, f"未解出 {len(rows) - solved}/{len(rows)}"))
        refs = [ref]
        if r > 1:
            match, d1_ref = summary_row(summary, rf"^\s+D1 S4 r={r} lean ([\d.]+)，")
            check(value, float(match[1]), d1_ref)
            refs.append(d1_ref)
        lean.append({"r": r, "method": LEAN_METHOD, "budget": LEAN_BUDGET, "median": value, "numerator": solved,
                     "denominator": len(rows), "tasks": task_ids, "records": rows, "summary_checks": refs})
    return lean


def tight_bounds_data(lean):
    # 定理 L、U 的期望查询数界（analyze_tight_bounds.py 逐任务算，per_task.jsonl 的 lb_expected、ub_total），
    # 按 lean 的同一格任务取中位：r=5 是 8 个规格，和预注册汇总 distilled_scored/scored_summary.txt 的那行同口径。
    # 两边都是期望查询数，所以正文、表 1、图都用 E[N] 界；τ=1/2 的下界（lb_half）只留在数据里给附录对照。
    path = RUNS / "tight_bounds" / "per_task.jsonl"
    summary = RUNS / "distilled_scored" / "scored_summary.txt"
    lines = summary.read_text(encoding="utf-8").splitlines()
    cells = {row["r"]: set(row["tasks"]) for row in lean if row["r"] >= 2}
    records = defaultdict(dict)
    for row, ref in read_jsonl(path):
        r = row["r"]
        if (row["S"], row["R"]) != ("S4", "R1") or row["task_id"] not in cells.get(r, set()):
            continue
        check(row["task_id"] in records[r], False, ref)
        check(row["s"], row["k"], ref)
        check(row["theorem_u_ok"], True, ref)
        records[r][row["task_id"]] = {"task_id": row["task_id"], "dataset": row["dataset"],
                                      "lb_expected": row["lb_expected"], "lb_half": row["lb_half"],
                                      "ub_total": row["ub_total"], "theorem_u_ok": row["theorem_u_ok"], "source": ref}

    bounds = []
    for r, task_ids in sorted(cells.items()):
        rows = [records[r][task_id] for task_id in sorted(task_ids) if task_id in records[r]]
        check(sorted(row["task_id"] for row in rows), sorted(task_ids), (path.name, r))
        _, header = summary_row(summary, rf"^S4 r={r}$")
        number = next(i for i in range(header["line"], len(lines))
                      if re.match(r"\s+lean 中位 [\d.]+，定理 L 期望下界中位", lines[i])) + 1
        ref = source(summary, line=number)
        match = re.fullmatch(r"\s+lean 中位 [\d.]+，定理 L 期望下界中位 ([\d.]+)（(\d+) 个任务），"
                             r"定理 U 期望上界中位 ([\d.]+)（(\d+) 个任务）", lines[number - 1])
        check(match is not None, True, ref)
        lower = median(row["lb_expected"] for row in rows)
        upper = median(row["ub_total"] for row in rows)
        check((len(rows), len(rows)), (int(match[2]), int(match[4])), ref)
        check(f"{lower:.8g}", match[1], ref)
        check(f"{upper:.8g}", match[3], ref)
        bounds.append({"r": r, "lower": lower, "upper": upper, "quantity": "expected queries",
                       "lower_tau_half": median(row["lb_half"] for row in rows),
                       "records": rows, "summary_checks": [ref]})
    return bounds
def redundancy_data():
    from analyze_lower_bound import _baseline_file

    paths = [DATA / dataset / "summary.json" for dataset in ("redundant", "redundant_r45")]
    tasks = defaultdict(dict)
    for path in paths:
        for task_id, task in read_json(path)["tasks"].items():
            if (task["S"], task["R"]) == ("S4", "R1"):
                tasks[task["r"]][task_id] = (task, source(path, record=f"tasks.{task_id}"))
    levels = sorted(tasks)

    scans = read_jsonl(BLACKBOX / "s_scan.jsonl")
    shrink_scans = read_jsonl(BLACKBOX / "s_scan_shrink.jsonl")
    shrink_k = read_jsonl(BLACKBOX / "redundant_shrink.jsonl")
    series = {label: [] for label in ("k", "2k", "4k", "unrestricted")}
    for level, cell in sorted(tasks.items()):
        test_k = read_jsonl(BLACKBOX / _baseline_file(("S4", level)))
        match, scan_ref = summary_row(BLACKBOX / "summary_s_scan.txt", rf"^\s*R1_S4_r{level}\s+(.+)")
        scan_values = re.findall(r"(\d+/\d+) ([\d.]+)\(", match[1])
        if level > 1:
            match, shrink_ref = summary_row(BLACKBOX / "summary_shrink_s.txt", rf"^S4 r{level} \| (.+)")
            shrink_values = re.findall(r"(\d+/\d+) ([\d.]+)", match[1])

        for index, (label, limits, test_rows, shrink_rows) in enumerate([
            ("k", 1, test_k, shrink_k), ("2k", 2, scans, shrink_scans),
            ("4k", 4, scans, shrink_scans), ("unrestricted", None, scans, []),
        ]):
            method = "complement_pair" if limits is None else "raw_group_test"
            candidates = {}
            for rows, name in ((test_rows, method), (shrink_rows, "raw_group_shrink")):
                if name == "raw_group_shrink" and (level == 1 or limits is None):
                    continue
                selected = []
                for row, ref in rows:
                    if row["task_id"] not in cell or row["version_idx"] not in (0, 1) or row["method"] != name:
                        continue
                    task, task_ref = cell[row["task_id"]]
                    size = task["H"] - 1 if limits is None else task["k"] * limits
                    if limits != 1 and row["s"] != size:
                        continue
                    selected.append({
                        "task_id": row["task_id"], "version": row["version_idx"], "s": size,
                        "queries": row["n_queries"], "success": row["success"], "source": ref,
                        "size_source": task_ref,
                    })
                check(sorted((row["task_id"], row["version"]) for row in selected),
                      sorted((task_id, version) for task_id in cell for version in (0, 1)), name)
                successful = [row["queries"] for row in selected if row["success"]]
                value = median(successful)
                if name == method:
                    expected_count, expected_value = scan_values[-1 if limits is None else index]
                    check((len(successful), len(selected)), fraction(expected_count), scan_ref)
                    check(median(row["queries"] for row in selected), float(expected_value), scan_ref)
                if level > 1 and limits is not None:
                    expected_count, expected_value = shrink_values[2 * index + (name != method)]
                    check((len(successful), len(selected)), fraction(expected_count), shrink_ref)
                    check(value, float(expected_value), shrink_ref)
                candidates[name] = {"median": value, "records": selected}
            winner = min(candidates, key=lambda name: candidates[name]["median"])
            series[label].append({"r": level, "median": candidates[winner]["median"],
                                  "selected_method": winner, "methods": candidates})

    lean = distilled_lean_data(tasks)
    return {"series": series, "tight_bounds": tight_bounds_data(lean),
            "lean": lean, "llm": redundancy_llm(levels),
            "weightfree_llm": weightfree_llm_data()}


def failures_data():
    from analyze_trap_batch import session_id_of
    from analyze_trap_curve import extract_ref_groups

    trap_path = DATA / "redundant_traps" / "summary.json"
    curve_path = DATA / "redundant_traps_curve" / "summary.json"
    traps = read_json(trap_path)["versions"]
    curve = read_json(curve_path)["versions"]
    editors = [
        ("Neon xhigh", "xhigh", "trapbatch_xhigh", NEON_XHIGH),
        ("Opus max", "opusmax", "trapbatch_claude_opusmax", "claude-opus-5-5"),
        ("Neon low", "low", "trapbatch_low", "gemini-4-neon-low"),
        ("Flash high", "flash", "trapbatch_flash", "gemini-3.8-flash-high"),
        ("Sonnet low", "sonnetlow", "trapbatch_claude_sonnetlow", "claude-sonnet-5-5"),
    ]

    def outcomes(experiment, entries, model, condition="white"):
        sessions = {session_id_of(entry, condition) for entry in entries}
        rows = session_rows(experiment)
        check(sorted(row["session_id"] for row, _ in rows), sorted(sessions), experiment)
        for row, ref in rows:
            check((row["condition"], row["q"], row["model"]), (condition, 0, model), ref)
        return {row["session_id"]: (row, ref) for row, ref in rows}

    def group_counts(rows, entries, condition, data_path, selector):
        selected = [rows[session_id_of(entry, condition)] for entry in entries]
        return {**session_count(selected, failures=True), "selection": source(data_path, record=selector)}

    batches = {}
    bars = []
    groups = {"trap": [entry for entry in traps if entry["class"] != "control"],
              "control": [entry for entry in traps if entry["class"] == "control"]}
    for label, editor, experiment, model in editors:
        batches[editor] = outcomes(experiment, traps, model)
        claude, claude_ref = summary_row(RUNS / "claude_editor_summary.txt",
                                         rf"^{editor}\s+(\d+/\d+)\s+(\d+/\d+)")
        conditions = [("without_tools", "white", batches[editor], claude, claude_ref)]
        additional_check = None
        if editor in {"xhigh", "low", "flash"}:
            additional_check = summary_row(RUNS / "trapbatch_summary.txt",
                                           rf"^\s+{editor}\s+陷阱 (\d+/\d+)，对照 (\d+/\d+)，")
        if editor in {"low", "flash"}:
            tool_row, tool_ref = summary_row(RUNS / "trapbatch_tools_summary.txt",
                                             rf"^\s+{editor}\s+陷阱 (\d+/\d+)，对照 (\d+/\d+)，")
            tools = outcomes(f"{experiment}_tools", traps, model, "white_tools")
            conditions.append(("with_tools", "white_tools", tools, tool_row, tool_ref))
        bar = {"label": label}
        for name, condition, rows, expected, ref in conditions:
            bar[name] = {}
            for index, (group, entries) in enumerate(groups.items(), 1):
                selector = f"versions: class {'==' if group == 'control' else '!='} control"
                counts = group_counts(rows, entries, condition, trap_path, selector)
                check(count_pair(counts), fraction(expected[index]), ref)
                checks = [ref]
                if name == "without_tools" and additional_check is not None:
                    extra_match, extra_ref = additional_check
                    check(count_pair(counts), fraction(extra_match[index]), extra_ref)
                    checks.append(extra_ref)
                values = rate(counts) if name == "without_tools" else {**counts, "rate": counts["numerator"] / counts["denominator"]}
                bar[name][group] = {**values, "summary_checks": checks}
        bars.append(bar)

    curve_batches = {editor: outcomes(f"trapcurve_{editor}", curve, model)
                     for _, editor, _, model in editors if editor in {"low", "flash"}}
    bins = []
    for number in range(1, 6):
        label = f"B{number}"
        if number == 5:
            _, entries = extract_ref_groups(traps)
            rows, path, selector = batches, trap_path, "versions: class == kept_impostor"
        else:
            entries = [entry for entry in curve if entry["bin"] == label]
            rows, path, selector = curve_batches, curve_path, f"versions: bin == {label}"
        match, ref = summary_row(RUNS / "trapcurve_summary.txt",
                                 rf"^{label}(?:\(参照\))?\s+\[[^|]+\|\s*(\d+/\d+)[^|]+\|\s*(\d+/\d+)\s")
        counts = [group_counts(rows[editor], entries, "white", path, selector) for editor in ("low", "flash")]
        check([count_pair(group) for group in counts], [fraction(match[1]), fraction(match[2])], ref)
        bins.append({
            "label": label, "reference": number == 5,
            **rate({key: sum(group[key] for group in counts) for key in ("numerator", "denominator")}),
            "low": counts[0], "flash": counts[1], "summary_checks": [ref],
        })
    return {"editors": bars, "bins": bins}


def ioi_overview_data():
    """图 1 的 IOI 点：12-08 预注册的随机 11 头搜索（seed 200 份，S2C 两区标准），和表 1 的 IOI 行同一个数。

    IR2 的计费不含空集查询（和 group splitting 并列时另报「计费 + 1」，图里只有这一个点，照表 1 用实付计费）。
    中位、运行数、删失数在 ioi_heldout 汇总和反馈阶梯汇总里各记一次，两边逐项对上才出图。
    """
    path = RUNS / "ioi_heldout" / "summary.txt"
    verdict, verdict_ref = summary_row(path, r"^IR2 \S+，S2C 计费中位=([\d.]+)，")
    runs, runs_ref = summary_row(
        path, r"^正式 (\d+) 个运行，右删失 (\d+) 个，实付计费四分位 ([\d.]+) / ([\d.]+) / ([\d.]+)，最大 (\d+)。")
    ladder, ladder_ref = summary_row(
        RUNS / "gpt2_ladder" / "summary.txt",
        r"^ioi/binary 成功 (\d+)/(\d+)，删失 (\d+)，成功计费 [\d.]+/[\d.]+/([\d.]+)/[\d.]+/[\d.]+，删失按 \+∞ 中位 ([\d.]+)，")
    n_runs, n_censored = int(runs.group(1)), int(runs.group(2))
    median_queries = float(verdict.group(1))
    check((float(runs.group(4)), n_censored), (median_queries, 0), runs_ref)
    check((int(ladder.group(1)), int(ladder.group(2)), int(ladder.group(3)), float(ladder.group(4)),
           float(ladder.group(5))), (n_runs - n_censored, n_runs, n_censored, median_queries, median_queries),
          ladder_ref)
    return {"algorithm": "random", "criterion": "S2C", "s": 11, "numerator": n_runs - n_censored,
            "denominator": n_runs, "median": median_queries, "source": verdict_ref,
            "checks": [runs_ref, ladder_ref]}


def scanfit_class(task_id):
    suffix = task_id.rsplit("_", 1)[-1]
    return suffix[-2:] if suffix[-2:] in ("c3", "c1") else "无后缀"


def scanfit_overview():
    """rounded 档的 scanfit（12-08 预注册）：留出版本 2–3 × 种子 0–4 的全部运行，未解出记 +∞。"""
    path = RUNS / "round_distill" / "scored2.jsonl"
    records = []
    for row, ref in read_jsonl(path):
        if row["method"] != SCANFIT_METHOD:
            continue
        check((row["budget"], row["config_name"], row["version_idx"] in SCANFIT_VERSIONS,
               row["seed"] in SCANFIT_SEEDS), (SCANFIT_BUDGET, "frozen", True, True), ref)
        records.append({"task_id": row["task_id"], "version": row["version_idx"], "seed": row["seed"],
                        "first_success": row["first_success"]})
    keys = {(row["task_id"], row["version"], row["seed"]) for row in records}
    check((len(records), len(keys)), (160, 160), source(path, method=SCANFIT_METHOD))
    unsolved = sum(row["first_success"] is None for row in records)
    value = median(math.inf if row["first_success"] is None else row["first_success"] for row in records)
    # 和预注册汇总的分系数类中位逐类核对（汇总里没有 160 个合并的中位）。
    summary = path.with_name("scored2_summary.txt")
    checks = []
    for name in SCANFIT_CLASSES:
        match, ref = summary_row(summary, rf"^{name}\s+scanfit\s+中位 ([\d.]+)，")
        group = [row["first_success"] for row in records if scanfit_class(row["task_id"]) == name]
        check(median(math.inf if q is None else q for q in group), float(match.group(1)), ref)
        checks.append(ref)
    return {"algorithm": "scanfit", "versions": list(SCANFIT_VERSIONS), "seeds": list(SCANFIT_SEEDS),
            "budget": SCANFIT_BUDGET, "median": value, "n_unsolved": unsolved, "records": records,
            "source": source(path, method=SCANFIT_METHOD), "summary_checks": checks}


def overview_data():
    feedback = feedback_data()
    # rounded 档的最佳实测：12-09 起换成留出版本上的 scanfit（此前是种子 0 的 interval fit 1,945）。
    rounded = scanfit_overview()
    redundancy = redundancy_data()
    limited = redundancy["lean"][-1]
    unrestricted = redundancy["series"]["unrestricted"][-1]
    bound = next(row for row in redundancy["tight_bounds"] if row["r"] == limited["r"])
    return {
        **{key: feedback[key] for key in ("n_versions", "binary", "accuracy", "raw", "white_box", "midtier_llm")},
        "accuracy_tabu": feedback["curves"]["accuracy_tabu"],
        "rounded": rounded,
        "redundancy": {
            "s_k": limited,
            "unrestricted": {"r": unrestricted["r"], "selected_method": unrestricted["selected_method"],
                             **unrestricted["methods"][unrestricted["selected_method"]]},
            "tight_bounds": bound,
        },
        "ioi": ioi_overview_data(),
    }


def plot_concept():
    from matplotlib import pyplot as plt
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    fig = plt.figure(figsize=(3.25, 1.75))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 234), ylim=(0, 126), aspect="equal")
    ax.set_axis_off()

    for x, label in ((39, "Weight-reading editor"), (117, "Edit task"),
                     (200, "Weight-free baseline")):
        ax.text(x, 115, label, ha="center", va="center", fontsize=7, fontweight="bold")

    ax.add_patch(FancyBboxPatch((5, 50), 68, 38, boxstyle="round,pad=1,rounding_size=4",
                               facecolor="#EDF6FB", edgecolor=BLUE, linewidth=0.9))
    ax.text(9, 83, "W1 = [[.41, ...],\n      [-1.2,...]]", va="top",
            fontfamily="monospace", fontsize=6, color=BLUE)
    ax.text(39, 58, "LLM editor (± code tools)", ha="center", va="center", fontsize=6)
    ax.add_patch(FancyBboxPatch((174, 54), 55, 29, boxstyle="round,pad=1,rounding_size=4",
                               facecolor="#FFF6E4", edgecolor=ORANGE, linewidth=0.9))
    ax.text(201.5, 68.5, "ablation-query\nalgorithm", ha="center", va="center")

    hidden = [(x, 68) for x in np.linspace(93, 141, 8)]
    inputs = [(x, 49) for x in np.linspace(97, 137, 5)]
    output = (117, 92)
    edges = [(unit, output) for unit in hidden]
    edges += [(inputs[index % len(inputs)], unit) for index, unit in enumerate(hidden)]
    edges += [(inputs[(index + 2) % len(inputs)], unit) for index, unit in enumerate(hidden)]
    for dx, dy, ghost in ((-5, 7, True), (-2.5, 3.5, True), (0, 0, False)):
        for (x1, y1), (x2, y2) in edges:
            ax.plot([x1 + dx, x2 + dx], [y1 + dy, y2 + dy],
                    color="#E8E8E8" if ghost else "#B6B6B6", linewidth=0.5, zorder=1)
        for index, (x, y) in enumerate(hidden + inputs + [output]):
            foreground = not ghost and index in (1, 3, 6)
            ax.add_patch(Circle((x + dx, y + dy), 2.35 if index < len(hidden) else 1.9,
                                facecolor=VERMILION if foreground else "white",
                                edgecolor=LIGHT_GRAY if ghost else VERMILION if foreground else "#333333",
                                linewidth=0.7, zorder=1))
    ax.text(124, 99, r"$\equiv$ equivalent versions", ha="left", va="center", fontsize=6)
    ax.text(117, 39, "delete one rule term", ha="center", va="center", fontsize=6)
    ax.text(131, 88, r"$G$", ha="center", va="center", color=VERMILION, fontsize=7)

    for start, end, color in [((73, 71), (91, 71), BLUE), ((174, 75), (144, 75), ORANGE),
                              ((144, 56), (174, 56), ORANGE)]:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8,
                                    color=color, linewidth=0.9))
    ax.text(81, 95, "patch:\nzero $\\leq k$ units", ha="center", va="center", fontsize=6)
    ax.text(157, 87, r"zero $S$, $|S|\leq s$", ha="center", va="center", fontsize=6)
    ax.text(177, 43, "feedback $\\mathcal{M}$:\nbin / acc / round / raw",
            ha="center", va="center", fontsize=6)

    # mathtext 自动缩小上下标，公式主体留出 6 pt 的上下标字号。
    definition = VPacker(align="center", pad=0, sep=1, children=[
        HPacker(align="baseline", pad=0, sep=2, children=[
            TextArea("Query value of weight access:"),
            TextArea(r"$Q^*_{\mathcal{M},s}(p_E)$", textprops={"fontsize": 8.6}),
            TextArea("= fewest"),
        ]),
        HPacker(align="baseline", pad=0, sep=2, children=[
            TextArea("queries to match the editor's success rate"),
            TextArea(r"$p_E$", textprops={"fontsize": 8.6}),
        ]),
    ])
    ax.add_artist(AnnotationBbox(definition, (117, 15), frameon=False, pad=0))
    return fig


def two_panels(widths, *, left, bottom, top, gap, height=2.0):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(3.25, height), width_ratios=widths)
    fig.subplots_adjust(left=left, right=0.985, bottom=bottom, top=top, wspace=gap)
    for label, ax in zip(("(a)", "(b)"), axes, strict=True):
        ax.text(0, 1.035, label, transform=ax.transAxes, va="bottom", fontsize=8, fontweight="bold")
    return fig, axes


def probability_axis(ax, label):
    ax.set_ylim(-0.035, 1.07)
    ax.spines["left"].set_bounds(0, 1)
    ax.spines["bottom"].set_position(("data", 0))
    ax.set_yticks([0, 0.5, 1], labels=["0", "0.5", "1"])
    if label:
        ax.set_ylabel(label, labelpad=2)


def intervals(ax, xs, values, color="#333333"):
    rates = [row["rate"] for row in values]
    errors = [
        [value - row["ci95"][0] for value, row in zip(rates, values, strict=True)],
        [row["ci95"][1] - value for value, row in zip(rates, values, strict=True)],
    ]
    ax.errorbar(xs, rates, yerr=errors, fmt="none", ecolor=color,
                elinewidth=0.8, capsize=1.5, capthick=0.8, zorder=4)


def annotate_fraction(ax, x, y, row, *, offset=2, fontsize=6, color="#222222"):
    ax.annotate("{numerator}/{denominator}".format(**row), (x, y), xytext=(0, offset),
                textcoords="offset points", ha="center",
                va="bottom" if offset >= 0 else "top", fontsize=fontsize, color=color)


def plot_feedback(data):
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(3.25, 2.8))
    queries = fig.add_axes((0.187, 0.565, 0.685, 0.367))
    outcomes = fig.add_axes((0.187, 0.158, 0.685, 0.183))
    for ax, top, panel, title in [
        (queries, 0.985, "(a)", "Weight-free algorithms by feedback"),
        (outcomes, 0.396, "(b)", "Weight-reading Gemini 4 Neon (xhigh)"),
    ]:
        ax.text(0.025, top, panel, transform=fig.transFigure, va="top", fontsize=7.5, fontweight="bold")
        ax.annotate(title, (0.025, top), xycoords="figure fraction", xytext=(14, 0),
                    textcoords="offset points", va="top", fontsize=7.5)

    versions = data["by_version"]
    queries.set(xscale="log", xlim=(10, data["curves"]["readout_budgets"][-1]), ylim=(0, 1))
    queries.set_xticks([10**power for power in range(1, 7)])
    queries.tick_params(axis="x", labelsize=7.2)
    queries.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    queries.minorticks_off()
    queries.set_xlabel("Ablation queries", labelpad=0)
    queries.set_ylabel("Fraction solved", labelpad=2)

    tier_colors = {"rounded": ORANGE, "accuracy": "#E9BF6B"}
    lines = {}
    for name, color, linestyle, width in [
        ("raw_group_decomp", VERMILION, "-", 1.05),
        ("raw_scan", VERMILION, "--", 0.65),
        ("rounded", tier_colors["rounded"], "-", 1.05),
        ("accuracy_greedy", tier_colors["accuracy"], "--", 0.8),
        ("accuracy_tabu", tier_colors["accuracy"], "-", 1.05),
    ]:
        points = data["curves"][name]["points"]
        lines[name], = queries.plot([point["budget"] for point in points],
                                   [point["solved"] / data["n_versions"] for point in points],
                                   color=color, ls=linestyle, lw=width, drawstyle="steps-post")
    for tier, result in data["midtier_llm"].items():
        points = result["points"]
        xs = [point["budget"] for point in points]
        ys = [point["fraction"] for point in points]
        color = tier_colors[tier]
        # 只在成功会话的位置画点，阶梯从零延续至查询预算轴右端。
        queries.step([queries.get_xlim()[0], *xs, queries.get_xlim()[1]], [0, *ys, ys[-1]],
                     where="post", color=color, lw=0.6)
        queries.plot(xs, ys, "o", color=color, ms=2.5, mec="#333333", mew=0.32,
                     clip_on=False, zorder=4)

    queries.axhline(0.5, color=GRAY, linewidth=0.65, linestyle=(0, (3, 2)), zorder=0)
    queries.annotate("50%", (1, 0.5), xycoords=queries.get_yaxis_transform(),
                     xytext=(3, 0), textcoords="offset points", va="center", color="#555555", fontsize=6)
    queries.legend([(lines["raw_scan"], lines["raw_group_decomp"]), lines["rounded"],
                    (lines["accuracy_tabu"], lines["accuracy_greedy"]),
                    Line2D([], [], marker="o", ls="none", color=ORANGE, ms=2.5, mec="#333333", mew=0.32)],
                   ["raw (scan / decomposition)", "rounded", "accuracy (tabu / greedy)",
                    "LLM editor + tools (version 0)"],
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
                   loc="upper center", bbox_to_anchor=(0.5, 0.464), bbox_transform=fig.transFigure,
                   ncol=2, fontsize=6, handlelength=1.65, handletextpad=0.35, labelspacing=0.15,
                   columnspacing=1.1, borderpad=0, borderaxespad=0)
    power = str(data["binary"]["annotation_power"]).translate(SUPERSCRIPT_DIGITS)
    queries.text(0.99, 0.15, f"binary: >10{power} for 50%", transform=queries.transAxes,
                 ha="right", va="bottom", fontsize=6)
    queries.text(0.99, 0.012, "white-box script: {queries} queries ({numerator}/{denominator})".format(
        **data["white_box"]), transform=queries.transAxes, ha="right", va="bottom", fontsize=6, color=BLUE)

    statuses = {
        "success": ("Pass", GREEN), "wrong": ("Wrong", VERMILION), "exhausted": ("Exhausted", ORANGE),
        "invalid": ("Invalid", LIGHT_GRAY), "error": ("Error", GRAY),
    }
    codes = {status: i for i, status in enumerate(statuses)}
    matrix = np.array([[codes[session["outcome"]] for session in row["llm"]] for row in versions]).T
    row_names = [r"$q=0$", r"$q=2$ binary", r"$q=2$ accuracy", "code tools"]
    edges = np.arange(len(row_names) + 1) - 0.5
    outcomes.pcolormesh(np.arange(len(versions) + 1) - 0.5, edges, matrix,
                        cmap=ListedColormap([color for _, color in statuses.values()]),
                        vmin=-0.5, vmax=len(statuses) - 0.5, linewidth=0.4, edgecolors="white")
    outcomes.set_ylim(edges[-1], edges[0])
    outcomes.set_yticks(range(len(row_names)), row_names)
    outcomes.tick_params(axis="y", length=0, pad=2, labelsize=6)
    for spine in outcomes.spines.values():
        spine.set_visible(False)
    for y, row in enumerate(data["llm"]):
        outcomes.annotate("{numerator}/{denominator}".format(**row), (1, y),
                          xycoords=outcomes.get_yaxis_transform(), xytext=(3, 0),
                          textcoords="offset points", va="center", fontsize=6)

    ticks = [0, len(versions) // 5, len(versions) // 2, len(versions) - 1]
    outcomes.set_xticks(ticks, [versions[index]["H"] for index in ticks])
    outcomes.set_xlabel(r"Versions (sorted by $H$)", labelpad=1)
    fig.legend(handles=[Patch(facecolor=color, label=label) for label, color in statuses.values()],
               loc="lower center", bbox_to_anchor=(0.54, 0.005), ncol=len(statuses),
               fontsize=6, handlelength=1, handletextpad=0.35, columnspacing=1, borderaxespad=0)
    return fig


def plot_redundancy(data):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(3.25, 3.4))
    ax = fig.add_axes((0.163, 0.583, 0.807, 0.371))
    editor = fig.add_axes((0.163, 0.11, 0.807, 0.31), sharex=ax)
    for top, panel, title in [
        (0.984, "(a)", "Weight-free algorithms"),
        (0.558, "(b)", "Weight-free LLM editor with queries and code tools"),
    ]:
        fig.text(0.025, top, panel, va="top", fontsize=7.5, fontweight="bold")
        fig.text(0.085, top, title, va="top", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(0.9, 15000)
    ax.set_yticks([1, 10, 100, 1_000, 10_000])
    ax.tick_params(axis="y", labelsize=7.2)
    ax.tick_params(axis="x", labelbottom=False)
    ax.set_ylabel("Median ablation queries", labelpad=2)
    ax.set_xticks([row["r"] for row in data["llm"]])
    ax.set_xlim(0.36, 5.43)
    ax.minorticks_off()

    bound = data["tight_bounds"]
    xs = [row["r"] for row in bound]
    lower = [row["lower"] for row in bound]
    upper = [row["upper"] for row in bound]
    ax.fill_between(xs, lower, upper, color=LIGHT_GRAY, alpha=0.6, linewidth=0, zorder=0)
    lower_line, = ax.plot(xs, lower, color="#555555", lw=0.8, zorder=1,
                          label=r"Proven lower bound ($s=k$, expected)")
    upper_line, = ax.plot(xs, upper, color="#555555", lw=0.8, ls="--", zorder=1,
                          label=r"Proven upper bound ($s=k$, expected)")
    styles = [
        ("k", r"$s=k$", ORANGE, "-", "o"),
        ("2k", r"$s=2k$", ORANGE, "--", "s"),
        ("4k", r"$s=4k$", ORANGE, "-.", "^"),
        ("unrestricted", r"$s$ unrestricted (pairwise complement)", SKY, "--", "D"),
    ]
    curves = []
    for name, label, color, linestyle, marker in styles:
        points = data["series"][name]
        line, = ax.plot([row["r"] for row in points], [row["median"] for row in points],
                        label=label, color=color, linestyle=linestyle, marker=marker,
                        markersize=3.4, markeredgewidth=0.75)
        curves.append(line)
    lean = data["lean"]
    lean_line, = ax.plot([row["r"] for row in lean], [row["median"] for row in lean],
                         color=VERMILION, ls="-", marker="P", markersize=3.4, markeredgewidth=0.75,
                         label=r"lean, $s=k$ (distilled; held-out versions)")
    detail_legend = ax.legend(handles=[curves[-1], lean_line, lower_line, upper_line], loc="upper left",
                              bbox_to_anchor=(0.03, 1.015), fontsize=6, handlelength=1.6, handletextpad=0.5,
                              labelspacing=0.1, borderpad=0, borderaxespad=0)
    ax.add_artist(detail_legend)
    ax.legend(handles=curves[:-1], loc="lower left", bbox_to_anchor=(0.03, 0.035),
              fontsize=6, handlelength=1.6, handletextpad=0.5, labelspacing=0.15, borderpad=0, borderaxespad=0)

    editor.set(yscale="log", ylim=(50, 25_000))
    editor.set_yticks([100, 1_000, 10_000])
    editor.tick_params(axis="y", labelsize=7.2)
    editor.set_ylabel("Ablation queries", labelpad=2)
    editor.set_xlabel(r"Redundancy $r$", labelpad=2)
    editor.minorticks_off()
    # 这行计数合并了读权重有工具、无工具两种会话（r=4、5 只有无工具），Codex 12-02 查出原标签写错
    fig.text(0.025, 0.499, "weight-reading sessions, S2–S3 (with or without tools)", va="center", color=BLUE, fontsize=6)
    for row in data["llm"]:
        editor.text(row["r"], 1.09, "{numerator}/{denominator}".format(**row),
                    transform=editor.get_xaxis_transform(), ha="center", va="center", color=BLUE, fontsize=6)

    llm = data["weightfree_llm"]
    budget = llm["budget"]
    editor.axhline(budget, color=GRAY, linewidth=0.65, linestyle=(0, (3, 2)), zorder=0)
    editor.annotate(f"budget {budget:,}", (0.48, budget), xytext=(0, 3), textcoords="offset points",
                    va="bottom", color="#555555", fontsize=6)
    groups = defaultdict(list)
    for row in llm["records"]:
        groups[row["scale"], row["r"]].append(row)
    styles = {"S2": (-0.22, BLUE), "S3": (0, GREEN), "S4": (0.19, "#8856A7")}
    for (scale, level), rows in sorted(groups.items()):
        offset, color = styles[scale]
        width = 0.20 if any(row["followup"] for row in rows) else 0.09
        for dx, row in zip(np.linspace(-width, width, len(rows)), rows, strict=True):
            x = level + offset + dx
            followup = row["followup"]
            if followup:
                editor.vlines(x, budget, followup["queries"], color=color, lw=0.55)
                editor.plot(x, followup["queries"], "o", color=color, ms=2.0, mew=0.65)
            editor.plot(x, row["queries"], "o", color=color, ms=2.15, mew=0.65,
                        mfc=color if row["success"] else "white")
    editor.legend(handles=[Line2D([], [], marker="o", color=color, ls="none", ms=2.8, label=scale)
                           for scale, (_, color) in styles.items()], loc="upper left",
                  bbox_to_anchor=(0.015, 0.985), borderaxespad=0, ncol=3, fontsize=6,
                  handlelength=0.65, handletextpad=0.3, columnspacing=0.7)
    editor.text(0.98, 0.91, "weight-reading + tools: {numerator}/{denominator} at {queries} queries".format(
        **llm["white_tools"]), transform=editor.transAxes, ha="right", va="top", color=BLUE, fontsize=6)
    return fig


def plot_failures(data):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, (batch, curve) = two_panels([1.9, 1], left=0.135, bottom=0.255, top=0.82, gap=0.32, height=1.85)
    probability_axis(batch, "Failure rate")
    probability_axis(curve, "Failure rate")
    positions = np.arange(len(data["editors"]))
    batch.set_xticks(positions, [row["label"] for row in data["editors"]],
                     rotation=30, ha="right", rotation_mode="anchor")
    batch.set_xlim(-0.49, positions[-1] + 0.51)
    for group, color, offset in (("trap", VERMILION, -0.19), ("control", GRAY, 0.19)):
        bars = [row["without_tools"][group] for row in data["editors"]]
        xs = positions + offset
        batch.bar(xs, [row["rate"] for row in bars], width=0.34, color=color)
        intervals(batch, xs, bars)
        for x, editor, row in zip(xs, data["editors"], bars, strict=True):
            if group == "trap":
                annotate_fraction(batch, x, row["ci95"][1], row, fontsize=5.5)
            if "with_tools" in editor:
                batch.plot(x, editor["with_tools"][group]["rate"], "D", mfc="white",
                           mec=GREEN, mew=0.9, ms=3.7, zorder=5)

    legend = [Patch(facecolor=VERMILION, label="Trap"), Patch(facecolor=GRAY, label="Control"),
              Line2D([], [], marker="D", linestyle="none", mfc="white", mec=GREEN,
                     mew=0.9, ms=3.7, label="With tools")]
    fig.legend(handles=legend, ncols=3, loc="upper left", bbox_to_anchor=(0.115, 1.0),
               handlelength=1.05, handletextpad=0.4, columnspacing=1.1, borderaxespad=0)

    bins = data["bins"]
    positions = np.arange(len(bins))
    ordinary = [row for row in bins if not row["reference"]]
    reference = [row for row in bins if row["reference"]]
    curve.plot(positions[:len(ordinary)], [row["rate"] for row in ordinary], "-o",
               color=VERMILION, ms=3.4, zorder=5)
    curve.plot(positions[-1:], [row["rate"] for row in reference], "o", mfc="white",
               mec=VERMILION, mew=0.9, ms=3.6, zorder=5)
    intervals(curve, positions, bins, color=VERMILION)
    # 分箱只印序号：B1–B7 在论文里是 r=4,5 配对等预测的编号，分箱用「bin 1–5」避免撞名（12-02 模拟审稿）。
    curve.set_xticks(positions, [row["label"].removeprefix("B") + ("\n(ref.)" if row["reference"] else "")
                                 for row in bins])
    curve.set_xlim(-0.35, positions[-1] + 0.65)
    curve.set_xlabel("Margin bin")
    return fig


def plot_overview(data):
    from matplotlib import pyplot as plt
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

    fig = plt.figure(figsize=(6.75, 2.15))
    page_width, page_height = fig.get_size_inches() * 72

    def panel(left, bottom, width, height, *, schematic=False):
        ax = fig.add_axes((left / page_width, bottom / page_height,
                           width / page_width, height / page_height))
        if schematic:
            ax.set(xlim=(0, width), ylim=(0, height))
            ax.set_axis_off()
        return ax

    def arrow(ax, start, end, color, **kwargs):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=5.5,
                                    color=color, linewidth=0.75, shrinkA=0, shrinkB=0, **kwargs))

    task = panel(4, 0, 135, 142, schematic=True)
    routes = panel(147, 0, 145, 142, schematic=True)
    queries = panel(325, 20, 157, 102)
    for ax, label, title, offset in [
        (task, "(a)", "Edit task", 0),
        (routes, "(b)", r"Two ways to find $G$", 0),
        (queries, "(c)", "What weight access is worth", -25),
    ]:
        position = ax.get_position()
        x = offset / (position.width * page_width)
        y = (151 / page_height - position.y0) / position.height
        ax.text(x, y, label, transform=ax.transAxes, va="top", fontsize=7.5, fontweight="bold")
        ax.text(x + 15 / (position.width * page_width), y, title, transform=ax.transAxes,
                va="top", fontsize=7.5, fontweight="bold")

    # 背景两层重排隐藏单元，前层标出需要删除的出边。
    hidden = np.linspace(10, 126, 10)
    inputs = np.linspace(18, 94, 6)
    hidden_y, input_y = 88, 62
    output = (61, 120)
    selected = (1, 4, 8)
    for dx, dy, shift in [(-7, 11, 5), (-3.5, 5.5, 2), (0, 0, 0)]:
        edge_gray = LIGHT_GRAY if shift else GRAY
        for index, x in enumerate(hidden):
            original_index = (index + shift) % len(hidden)
            for input_index in (original_index % len(inputs), (original_index + 2) % len(inputs)):
                task.plot([inputs[input_index] + dx, x + dx], [input_y + dy, hidden_y + dy],
                          color=edge_gray, lw=0.45, alpha=0.48 if shift else 0.58, zorder=2)
            cut = not shift and index in selected
            task.plot([x + dx, output[0] + dx], [hidden_y + dy, output[1] + dy],
                      color=VERMILION if cut else edge_gray, lw=0.8 if cut else 0.48,
                      ls=(0, (2, 2)) if cut else "-", alpha=0.72 if shift else 1,
                      zorder=3 if cut else 2)
            if cut:
                task.plot((x + output[0]) / 2, (hidden_y + output[1]) / 2, marker="x",
                          color=VERMILION, ms=4.2, mew=0.85, zorder=4)

        nodes = [(x, hidden_y) for x in hidden] + [(x, input_y) for x in inputs] + [output]
        for index, (x, y) in enumerate(nodes):
            cut = not shift and index in selected
            task.add_patch(Circle((x + dx, y + dy), 2.5 if index < len(hidden) else 2.2,
                                  fc=VERMILION if cut else "white",
                                  ec=VERMILION if cut else edge_gray, lw=0.7, zorder=4))

    task.text(0, 141, r"$\equiv$ equivalent versions", fontsize=6, va="top")
    task.text(76, 123.5, r"$f(x)=\sum$ rule terms", fontsize=6, va="bottom")
    task.text(105, 62, "binary input $x$", fontsize=6, va="center")
    task.text(67.5, 49, "Exact rounded outputs in both regions", fontsize=6, ha="center")
    for x, label, color, fill in [
        (0.5, "target region:\noutput must change", VERMILION, "#FBE9E1"),
        (69.5, "protected region:\noutput kept", GRAY, "#F0F0F0"),
    ]:
        task.add_patch(FancyBboxPatch((x, 21), 65, 22, boxstyle="round,pad=0,rounding_size=2",
                                      fc=fill, ec=color, lw=0.65))
        task.text(x + 32.5, 32, label, ha="center", va="center", fontsize=6)
    task.text(67.5, 9, r"delete one rule term: zero out-edges of $\leq k$ units ($G$)",
              ha="center", va="center", fontsize=6)

    for y, fill, color in [(101, "#EDF6FB", BLUE), (57, "#FFF6E4", ORANGE)]:
        routes.add_patch(FancyBboxPatch((0.5, y), 144, 38, boxstyle="round,pad=0,rounding_size=3",
                                       fc=fill, ec=color, lw=0.8))
    routes.text(5, 124, "W1=[[.41,-1.2,…],\n    [.07, .93,…]]", va="center",
                color=BLUE, fontfamily="monospace", fontsize=6)
    routes.text(98, 124, "LLM editor\n(± code tools)", ha="center", va="center", fontsize=6)
    routes.text(133, 124, "patch", ha="center", va="center", fontsize=6)
    arrow(routes, (68, 124), (76, 124), BLUE)
    arrow(routes, (119, 124), (124, 124), BLUE)
    routes.text(98, 106, "0 ablation queries", ha="center", va="center", color=BLUE, fontsize=6)

    for x, label in [(23, "weight-free\nalgorithm"), (73, "zero $S$,\n$|S|\\leq s$"),
                     (120, "run all\ninputs")]:
        routes.text(x, 84, label, ha="center", va="center", fontsize=6)
    arrow(routes, (43, 84), (57, 84), ORANGE)
    arrow(routes, (89, 84), (104, 84), ORANGE)
    routes.plot([120, 120, 23], [75, 62, 62], color=ORANGE, lw=0.75)
    arrow(routes, (23, 62), (23, 75), ORANGE)
    routes.text(73, 65, r"feedback $\mathcal{M}$", ha="center", va="bottom", fontsize=6)

    for index, label in enumerate(("binary", "accuracy", "rounded", "raw")):
        x = 4 + 34 * index
        height = 3 + 2 * index
        routes.add_patch(Rectangle((x, 36), 34, height, fc=ORANGE, ec="none",
                                   alpha=0.24 + index * 0.19))
        routes.text(x + 17, 37.5 + height, label, ha="center", va="bottom", fontsize=6)
    arrow(routes, (5, 33), (140, 33), ORANGE)
    routes.text(72.5, 30.5, "more information per query", ha="center", va="top", fontsize=6)
    definition = HPacker(align="baseline", pad=0, sep=2, children=[
        TextArea(r"$Q^*_{\mathcal{M},s}(\tau)$", textprops={"fontsize": 8.6}),
        TextArea(r"= fewest ablation queries to match", textprops={"fontsize": 6}),
    ])
    routes.add_artist(AnnotationBbox(definition, (72.5, 17), frameon=False, pad=0))
    routes.text(72.5, 9, r"success rate $\tau$ without weights",
                ha="center", va="top", fontsize=6)

    # 右图留出独立的分组标题行，零查询线放在对数轴的下缘。
    queries.set(xlim=(0, 157), yscale="log", ylim=(1, 1e15))
    queries.set_yticks([10**power for power in range(0, 16, 3)])
    queries.tick_params(axis="y", labelsize=8.6)
    queries.set_ylabel("Ablation queries", fontsize=7, labelpad=2)
    xs = (11, 36, 62, 86, 104, 124, 145)
    queries.set_xticks(xs, ["Binary", "Accuracy", "Rounded", "Raw", r"$s=k$", "$s$\nunrestricted", r"$s=k$"])
    queries.tick_params(axis="x", labelsize=6)
    queries.minorticks_off()

    binary = data["binary"]
    redundancy = data["redundancy"]
    bound = redundancy["tight_bounds"]
    k = binary["records"][0]["k"]
    for left, right, label, fill, alpha in [
        (0, 94, f"single-hidden-layer,\n$k={k}$, $s=k$", "#FFF6E4", 0.54),
        (95.5, 132, f"redundant,\n$r={bound['r']}$", "#F0F0F0", 0.68),
        (133.5, 157, "GPT-2\nsmall IOI", "#FFF6E4", 0.54),
    ]:
        transform = queries.get_xaxis_transform()
        queries.add_patch(Rectangle((left, 0), right - left, 1.185, transform=transform,
                                    fc=fill, ec="none", alpha=alpha, clip_on=False, zorder=0))
        queries.text((left + right) / 2, 1.167, label, transform=transform, ha="center",
                     va="top", fontsize=6, fontstyle="italic")

    binary_x, accuracy_x, rounded_x, raw_x, limited_x, unrestricted_x, ioi_x = xs
    queries.vlines(binary_x, binary["min"], binary["max"], color=ORANGE, lw=0.8)
    queries.plot(binary_x, binary["median"], "D", color=ORANGE, ms=3.8, zorder=4)
    exact_label = HPacker(align="baseline", pad=0, sep=0.8, children=[
        TextArea(rf"$>10^{{{binary['annotation_power']}}}$", textprops={"fontsize": 8.6}),
        TextArea(", exact", textprops={"fontsize": 6}),
    ])
    queries.add_artist(AnnotationBbox(exact_label, (binary_x, binary["median"]), xybox=(5, 0),
                                      boxcoords="offset points", box_alignment=(0, 0.5),
                                      frameon=False, pad=0))

    open_marker = {"mfc": "white", "mec": ORANGE, "mew": 0.9, "ms": 3.8, "zorder": 4}
    filled_marker = {**open_marker, "mfc": ORANGE}
    # 同一栏里 LLM（实心）在左、脚本（空心）在右，数字标在外侧，免得两点和标签互相压住；会话计数写在图注。
    for x, key, tier in [(accuracy_x, "accuracy_tabu", "accuracy"), (rounded_x, "rounded", "rounded")]:
        editor = data["midtier_llm"][tier]["median"]
        queries.plot(x - 4, editor, "o", **filled_marker)
        queries.annotate(f"{editor:,g}", (x - 4, editor), xytext=(-3, 0), textcoords="offset points",
                         ha="right", va="center", fontsize=6)
        script = data[key]["median"]
        queries.plot(x + 4, script, "o", **open_marker)
        queries.annotate(f"{script:,g}", (x + 4, script), xytext=(3, 0), textcoords="offset points",
                         ha="left", va="center", fontsize=6)

    # raw 档只画最好的脚本（group decomposition）；单单元扫描的 H+2 写在图注。
    decomp = data["raw"]["raw_group_decomp"]["median"]
    queries.plot(raw_x, decomp, "o", **open_marker)
    queries.annotate(f"{decomp:,g}", (raw_x, decomp), xytext=(3, -2.5), textcoords="offset points",
                     ha="left", va="top", fontsize=6)

    # IOI 只画随机搜索的中位，不画范围：其他空心点都没有竖条，4–409 的长条会被看成灰色的证明区间。
    ioi = data["ioi"]
    for x, value, offset, va in [(unrestricted_x, redundancy["unrestricted"]["median"], -4, "top"),
                                 (ioi_x, ioi["median"], 4, "bottom")]:
        queries.plot(x, value, "o", **open_marker)
        queries.annotate(f"{value:,g}", (x, value), xytext=(0, offset),
                         textcoords="offset points", ha="center", va=va, fontsize=6)

    # 证过的期望查询数区间画成灰色竖条加帽，数字标在帽的上下；lean 的实测中位放在竖条右侧，免得压在条上。
    queries.plot([limited_x, limited_x], [bound["lower"], bound["upper"]], color="#555555",
                 marker="_", ms=5, mew=0.8, lw=0.8, zorder=3)
    lean = redundancy["s_k"]["median"]
    queries.plot(limited_x + 6, lean, "o", **open_marker)
    queries.annotate(f"{bound['upper']:,.0f}", (limited_x, bound["upper"]), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=6)
    queries.annotate(f"{bound['lower']:,.1f}", (limited_x, bound["lower"]), xytext=(0, -3),
                     textcoords="offset points", ha="center", va="top", fontsize=6)
    queries.annotate(f"{lean:,g}", (limited_x + 6, lean), xytext=(3, 0), textcoords="offset points",
                     ha="left", va="center", fontsize=6)

    queries.axhline(1.4, color=GRAY, lw=0.65, ls=(0, (3, 2)), zorder=2)
    queries.annotate(f"white-box script: {data['white_box']['queries']} queries", (3, 1.4),
                     xytext=(0, 2), textcoords="offset points", va="bottom", fontsize=6)

    transform = queries.get_xaxis_transform()
    for y, marker, style, label in [
        (0.80, "D", filled_marker, "Exact value (blind-editing ceiling)"),
        (0.70, "_", None, "Proven range of expected queries (s = k)"),
        (0.60, "o", open_marker, "Best weight-free script (median)"),
        (0.50, "o", filled_marker, "Weight-free LLM editor + tools (median)"),
    ]:
        if marker == "_":
            queries.plot([15, 15], [y - 0.027, y + 0.027], transform=transform, color="#555555",
                         marker="_", ms=5, mew=0.8, lw=0.8, zorder=4)
        else:
            queries.plot(15, y, marker, transform=transform, **style)
        queries.text(21, y, label, transform=transform, va="center", fontsize=6)
    return fig


def trap_example_data():
    from analyze_redundant_traps import DISGUISE_MAX, abs_corr, indicator, window_labels
    from analyze_trap_batch import disguised_units, impostored_units, load_task, session_id_of

    directory = DATA / "redundant_traps"
    manifest_path = directory / "summary.json"
    summary_path = RUNS / "trapbatch_summary.txt"
    entries = read_json(manifest_path)["versions"]
    examples = []
    for pair, kind in [("disguised_01", "disguised"), ("kept_impostor_02", "kept_impostor")]:
        index, entry = next((i, row) for i, row in enumerate(entries)
                            if (row["pair"], row["class"]) == (pair, kind))
        manifest_ref = source(manifest_path, record=f"versions.{index}")
        task_path = directory / entry["file"]
        task = load_task(task_path)
        disguised = disguised_units(task, entry["task_id"])
        # 汇总列统计强冒名窗口，和清单的普通冒名计数口径不同。
        strong = entry["strong_windows"]
        impostors = {window["impostor"] for window in strong}
        match, summary_ref = summary_row(summary_path, rf"^{pair}\s+{kind}\s+(\S+)\s+\d+\s+\S+\s+(\d+)\s+(\d+)")
        check(task_path.name, match[1], summary_ref)
        check((len(disguised), len(strong)), (int(match[2]), int(match[3])), summary_ref)
        target, = disguised if disguised else impostored_units(task, entry["task_id"], strong)

        # 每个示例按受陷阱影响的被删窗口给单元排序。
        window_kind, pos = next(label for label, group in zip(window_labels(entry["task_id"]),
                                task.window_groups[0], strict=True) if target in group)
        net = task.versions[0]
        activation = np.maximum(task.inputs @ net.weights[0].T + net.biases[0], 0)
        scores = abs_corr(activation, indicator(window_kind, pos, np.rint(task.inputs).astype(np.int64)))
        task_ref = source(task_path, version=0, fields=["inputs", "weights", "biases", "solutions", "window_groups"])
        solution = set(task.solutions[0])
        units = [{"unit": unit, "abs_rho": float(score), "true_copy": unit in solution,
                  "impostor": unit in impostors, "source": task_ref}
                 for unit, score in enumerate(scores)]
        units.sort(key=lambda unit: (-unit["abs_rho"], unit["unit"]))

        sessions = {}
        session_id = session_id_of(entry)
        for editor in ("low", "flash"):
            result_path = RUNS / f"trapbatch_{editor}" / session_id / "result.json"
            result = read_json(result_path)
            ref = source(result_path, fields=["submitted_patch", "success", "tool_calls", "error", "condition", "q"])
            check((result["session_id"], result["condition"], result["q"]), (session_id, "white", 0), ref)
            check((classify_result(result), result["success"]), ("valid", False), ref)
            zeroed = sorted({int(unit) for unit in result["submitted_patch"]["zero_units"]})
            sessions[editor] = {"zeroed": zeroed, "outcome": "wrong", "source": ref}
        examples.append({
            "pair": pair, "kind": kind, "target": target, "window": [window_kind, pos],
            "units": units, "disguised": len(disguised), "strong_impostors": len(strong),
            "sessions": sessions, "source": [manifest_ref, task_ref, summary_ref],
        })
    return {"examples": examples, "threshold": {"value": DISGUISE_MAX, "source": source(
        CODE / "scripts" / "analyze_redundant_traps.py", field="DISGUISE_MAX")}}


def plot_trap_example(data):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 1, figsize=(3.25, 2.4))
    fig.subplots_adjust(left=0.145, right=0.98, bottom=0.132, top=0.802, hspace=0.63)
    impostor_style = {"facecolor": GRAY, "edgecolor": "black", "linewidth": 1, "hatch": "///"}
    patch_style = {"marker": "x", "color": BLUE, "markersize": 3.6, "markeredgewidth": 0.8, "linestyle": "none"}
    fig.legend(handles=[Patch(facecolor=VERMILION, label=r"$G$ (true copies)"),
                        Patch(facecolor=GRAY, label="other units"),
                        Patch(label="impostor", **impostor_style),
                        Line2D([], [], label="patch by editor", **patch_style)],
               loc="upper center", bbox_to_anchor=(0.5, 0.986), ncol=4, fontsize=6,
               handlelength=1.1, handletextpad=0.45, columnspacing=1.1, borderaxespad=0)

    for ax, example, panel, title in zip(axes, data["examples"], ("(a)", "(b)"), ("Camouflage", "Impostor"), strict=True):
        zeroed = example["sessions"]["low"]["zeroed"]
        editor = ("Neon low and Flash high, no tools (same patch)"
                  if zeroed == example["sessions"]["flash"]["zeroed"] else "Neon low, no tools")
        ax.text(-0.136, 1.12, panel, transform=ax.transAxes, va="bottom", fontsize=7.5, fontweight="bold")
        ax.annotate(title, (-0.136, 1.12), xycoords="axes fraction", xytext=(14, 0),
                    textcoords="offset points", va="bottom", fontsize=7.5)
        ax.text(0.166, 1.12, f"{example['pair']} · {editor}", transform=ax.transAxes, va="bottom", fontsize=6)

        target = next(unit for unit in example["units"] if unit["unit"] == example["target"])
        units = example["units"][:15]
        xs = list(range(len(units)))
        ticks = [str(unit["unit"]) for unit in units]
        tick_positions = xs.copy()
        if target not in units:
            units.append(target)
            xs.append(len(xs) + 1)
            ticks.extend(["…", str(target["unit"])])
            tick_positions.extend([xs[-1] - 1, xs[-1]])

        positions = {}
        for x, unit in zip(xs, units, strict=True):
            index, rho = unit["unit"], unit["abs_rho"]
            positions[index] = (x, rho)
            style = impostor_style if unit["impostor"] else {"color": VERMILION if unit["true_copy"] else GRAY}
            ax.bar(x, rho, width=0.69, **style)
            if index in zeroed:
                ax.plot(x, rho + 0.085, **patch_style)

        ax.axhline(data["threshold"]["value"], color=GRAY, linewidth=0.7, linestyle=(0, (3, 2)), zorder=0)
        ax.set(xlim=(-0.6, xs[-1] + 0.6), ylim=(0, 1.18), ylabel=r"$|\rho|$")
        ax.set_yticks([0, data["threshold"]["value"], 1])
        ax.set_xticks(tick_positions, ticks, fontsize=6)
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", labelsize=6)

        target_x, target_rho = positions[target["unit"]]
        if example["kind"] == "disguised":
            ax.annotate("camouflaged copy: missed", (target_x, target_rho), xytext=(target_x - 0.75, 0.367),
                        ha="right", va="center", fontsize=6,
                        arrowprops={"arrowstyle": "->", "lw": 0.7, "mutation_scale": 6})
        else:
            impostor, = (unit for unit in units if unit["impostor"])
            x, rho = positions[impostor["unit"]]
            ax.annotate("impostor: zeroed", (x, rho + 0.085), xytext=(x + 2.1, 1.02),
                        va="center", fontsize=6,
                        arrowprops={"arrowstyle": "->", "lw": 0.7, "mutation_scale": 6})
            # 被漏掉的真副本：用文字箭头标出，不另设无图例的记号。
            ax.annotate("true copy: missed", (target_x, target_rho + 0.02), xytext=(x + 2.1, 0.74),
                        va="center", fontsize=6,
                        arrowprops={"arrowstyle": "->", "lw": 0.7, "mutation_scale": 6})

    axes[-1].set_xlabel("Hidden unit (sorted by correlation)", labelpad=2)
    return fig


def ioi_data():
    directory = RUNS / "ioi"
    reference_path = directory / "reference.json"
    partial_path = directory / "partial.json"
    reference = read_json(reference_path)
    partial = read_json(partial_path)
    reference_set = reference["reference_set"]
    reference_source = source(reference_path, field="reference_set")
    check(len(set(reference_set)), reference["k"], reference_source)
    check(partial["reference_set"], reference_set, source(partial_path, field="reference_set"))

    ablations = {}
    for shard in sorted((directory / "pairs").glob("shard_*_of_4.jsonl")):
        for row, ref in read_jsonl(shard):
            heads = tuple(row["heads"])
            if len(heads) <= 1:
                check(heads in ablations, False, ref)
                ablations[heads] = row["ld"], ref

    clean_ld, clean_source = ablations.pop(())
    width = math.isqrt(reference["H"])
    check(len(ablations), reference["H"], source(reference_path, field="H"))
    single_heads = {}
    for layer in range(width):
        for head in range(width):
            name = f"{layer}.{head}"
            ld, ref = ablations[(name,)]
            single_heads[name] = {"delta": clean_ld - ld, "source": ref}

    delta_g = clean_ld - reference["ld_g"]
    # 21% 指 G 内的最大单头效应，热图还包含 G 外的头。
    best_head = max(reference_set, key=lambda name: single_heads[name]["delta"])
    delta_g_source = source(reference_path, field="ld_g")
    by_j = [{"j": 0, "median": 0.0, "min": 0.0, "max": 0.0, "source": clean_source}]
    for j in range(1, len(reference_set) + 1):
        row = partial["by_j"][str(j)]
        by_j.append({"j": row["j"], "median": row["delta_median"], "min": row["delta_min"],
                     "max": row["delta_max"], "source": source(partial_path, field=f"by_j.{j}")})
    return {
        "clean_ld": {"value": clean_ld, "source": clean_source},
        "reference_set": {"heads": reference_set, "source": reference_source},
        "single_heads": single_heads,
        "by_j": by_j,
        "delta_g": {"value": delta_g, "source": [clean_source, delta_g_source]},
        "delta_star": {"value": reference["delta_star"], "source": source(reference_path, field="delta_star")},
        "max_single_ratio": {"head": best_head, "value": single_heads[best_head]["delta"] / delta_g,
                             "source": [single_heads[best_head]["source"], clean_source, delta_g_source]},
    }


def plot_ioi(data):
    from matplotlib import pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(3.25, 2.05))
    heatmap_width = 0.380
    panel_height = heatmap_width * fig.get_figwidth() / fig.get_figheight()
    heatmap = fig.add_axes((0.097, 0.19, heatmap_width, panel_height))
    curve = fig.add_axes((0.661, 0.19, 0.324, panel_height))
    colorbar_ax = fig.add_axes((0.489, 0.19, 0.017, panel_height))
    for ax, left, label, title in [(heatmap, -0.18, "(a)", "Single-head ablation"),
                                   (curve, -0.26, "(b)", r"Partial ablation of $G$")]:
        ax.text(left, 1.21, label, transform=ax.transAxes, va="top", fontsize=7.5, fontweight="bold")
        ax.annotate(title, (left, 1.21), xycoords=ax.transAxes, xytext=(13, 0),
                    textcoords="offset points", va="top", fontsize=7.5)

    single_heads = data["single_heads"]
    width = math.isqrt(len(single_heads))
    values = np.array([[single_heads[f"{layer}.{head}"]["delta"] for head in range(width)]
                       for layer in range(width)])
    edges = np.arange(width + 1) - 0.5
    heat = heatmap.pcolormesh(edges, edges, values, cmap="RdBu_r",
                               norm=TwoSlopeNorm(vmin=values.min(), vcenter=0, vmax=values.max()))
    heatmap.invert_yaxis()
    heatmap.set_aspect("equal")
    ticks = [0, 3, 6, 9, 11]
    heatmap.set(xlabel="Head", xticks=ticks, yticks=ticks)
    heatmap.set_ylabel("Layer", labelpad=0.5)
    for name in data["reference_set"]["heads"]:
        layer, head = map(int, name.split("."))
        # 略微内缩，避免邻接格的黑框共用边线，边缘格也保留整条线宽。
        heatmap.add_patch(Rectangle((head - 0.45, layer - 0.45), 0.9, 0.9,
                                    fill=False, edgecolor="black", lw=1, clip_on=False))
    colorbar = fig.colorbar(heat, cax=colorbar_ax, ticks=[-1, 0, 1])
    colorbar.solids.set_rasterized(False)
    colorbar_ax.set_title(r"$\Delta$ logit diff.", fontsize=7, pad=3)

    rows = data["by_j"]
    sizes = [row["j"] for row in rows]
    band = curve.fill_between(sizes, [row["min"] for row in rows], [row["max"] for row in rows],
                              color=BLUE, alpha=0.2, linewidth=0, label="Min–max")
    line, = curve.plot(sizes, [row["median"] for row in rows], "o-", color=BLUE, ms=2.4, label="Median")
    curve.set(xlabel=r"Heads ablated ($j$)", xlim=(-0.4, sizes[-1] + 0.4),
              ylim=(-1.55, 2.30), xticks=[0, 3, 6, 9, sizes[-1]], yticks=[-1, 0, 1, 2])
    # 图例放进 (b) 右下角的空白（j≥7 处阴影下沿都在 −0.8 以上），不再占 (a) 上方的高度。
    curve.legend(handles=[line, band], loc="lower right", ncol=1, frameon=False,
                 fontsize=6, handlelength=1.2, handletextpad=0.35, borderaxespad=0.2)
    delta_g = data["delta_g"]["value"]
    delta_star = data["delta_star"]["value"]
    curve.axhline(delta_g, color="0.25", lw=0.75, zorder=1)
    curve.axhline(delta_star, color=GRAY, lw=0.75, ls="--", zorder=1)
    curve.annotate(rf"$\Delta(G)$ = {delta_g:.2f}", (0, delta_g), xytext=(0, 2),
                   textcoords="offset points", va="bottom", fontsize=6, color="0.25")
    curve.annotate(f"Δ* = {delta_star:.2f}", (0, delta_star), xytext=(0, -2),
                   textcoords="offset points", va="top", fontsize=6, color="0.35")
    max_single = data["max_single_ratio"]
    # 单头最大值落在 j=1 的阴影上沿，画个空心圈让箭头有落点。
    curve.plot([1], [single_heads[max_single["head"]]["delta"]], "o", ms=3, mfc="white", mec=BLUE, mew=0.8, zorder=3)
    curve.annotate("max single head:\n" rf"{max_single['value']:.0%} of $\Delta(G)$",
                   (1, single_heads[max_single["head"]]["delta"]), xytext=(2.55, 1.08),
                   va="center", fontsize=6,
                   arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.7, "mutation_scale": 6,
                               "relpos": (0, 0.15)})
    return fig


def main(argv=None):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    data = {"fig_concept": {"schematic": True}, "fig_feedback": feedback_data(),
            "fig_redundancy": redundancy_data(), "fig_failures": failures_data(),
            "fig_overview": overview_data(), "fig_ioi": ioi_data(), "fig_trap_example": trap_example_data()}
    preview = args.outdir / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, figure in (
            ("fig_concept", plot_concept()),
            ("fig_feedback", plot_feedback(data["fig_feedback"])),
            ("fig_redundancy", plot_redundancy(data["fig_redundancy"])),
            ("fig_failures", plot_failures(data["fig_failures"])),
            ("fig_overview", plot_overview(data["fig_overview"])),
            ("fig_ioi", plot_ioi(data["fig_ioi"])),
            ("fig_trap_example", plot_trap_example(data["fig_trap_example"])),
        ):
            figure.savefig(args.outdir / f"{name}.pdf")
            figure.savefig(preview / f"{name}.png", dpi=300)
            plt.close(figure)
    (args.outdir / "figure_data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        newline="\n",  # Windows 上出图也写 LF，两台机器导出的字节一致
    )


if __name__ == "__main__":
    main()
