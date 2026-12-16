"""汇总 B1/B2/B3/B4，只读归档结果，输出中文报告和 JSON。

B1 使用 R5 的 X2 截点，B2 比较同规格 v0 的 accuracy 查询数，
B3 用正式提示查询折算重放计算量，B4 区分半成功预算与期望查询界。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from math import ceil, inf
from pathlib import Path
from statistics import mean, median

from analyze_black_tools import read_jsonl
from analyze_r45_pair import sign_p
from analyze_r5_expand import PAIR_BUDGET, load_sessions, pending
from make_l25_midtier_plan import main_rows as accuracy_plan
from make_r5expand_plan import EDITORS
from replay_gpt2_white_fpe import ROOT, SESSIONS, load_json

ACCURACY_CAP = 100_000
SCRIPT_BUDGET = 1_000_000
BASELINES = ("tabu-medium", "G-acc")
SEEDS = tuple(range(5))
B4_EXPECTED = {
    2: (106.5, 6.28, 627.70),
    3: (232, 27.02, 969.10),
    4: (668, 130.57, 1809.18),
    5: (2529.5, 670.78, 3892.27),
}
B1_RULE = (
    "读取 runs/r5expand/plan.jsonl 和逐会话 result.json，按预注册 X2 以规格、版本、编辑者、重复配对。"
    "双方均有效才计入，耗尽算失败。读权重成功计 0 次，不读权重成功须在 2,000 次内。"
    "双侧精确符号检验只用非平局。按规格投票时，对内 A 多于 R 投 A，反向投 R，同数记平。"
)
B2_RULE = (
    "读取 runs/l25_midtier 的 v0 accuracy 会话与 v0 脚本首次成功查询。"
    "tabu-medium 取 runs/acc_search/scored.jsonl，G-acc 取该批既有汇总使用的 runs/feedback_curves/scored.jsonl。"
    "LLM 取成功提交时的计费查询数，耗尽及超过 100,000 次记 +∞，+∞ 参与中位排序。"
    "按同规格比较，LLM 更少为胜，平局剔除后做双侧精确符号检验。"
    "种子 0 为主分析，五种子共用每个规格的同一个 LLM 结果，合并检验仅作敏感性描述。"
)
B3_RULE = (
    "读取 runs/b3_replay 的完整重放与 unit.json，以及 runs/gpt2_heads_llm 的主条件逐会话表。"
    "读权重臂计重放主进程 FLOPs（含反向）与 GPT-2 块 token，分别除以同电路一次正式提示查询用量。"
    "不读权重臂以提示计费数加上保护计费数乘同口径的保护/提示单位比，是按计费查询折算的名义当量（oracle 对已缓存查询不重算，实际前向可能更少）。"
    "读权重臂有缺快照、重放超时、重放与原退出码不同或子进程漏计的会话，计数有已知缺口："
    "缺快照和子进程漏计说明计数覆盖不全，重放超时和退出码不同说明这次重放的执行和原实验不同；"
    "记录值只是这次重放的计数，不当作原实验算量的上界或下界。不读权重臂没有重放，不报缺口。"
    "双成按电路、编辑者及重复字母配对，与 H4 一致。"
    "墙钟截断、超时及子进程漏计会改变计数，逐会话保留比对和覆盖信息。"
)
B4_RULE = (
    "读取 runs/tight_bounds/per_task.jsonl 与 runs/distilled_scored/scored.jsonl。"
    "按 analyze_distilled_scored.py 选 S4 R1，版本 2、3 各五种子，预算 20,000 次，r=5 合并八个规格。"
    "对每任务计算期望界与 50% 成功预算界，再按格取中位。"
    "50% 上界用 ceil(2 × ub_total) − 1，只对 theorem_u_ok 的任务计算。"
)


def pair_outcome(left: int | float, right: int | float) -> int:
    """左侧查询更少记 1，更多记 -1，相同或均失败记 0。"""
    return int(left < right) - int(left > right)


def markov_upper(expected_upper: float) -> int:
    """由 Pr[N ≥ 2U] ≤ 1/2 得到最紧的整数预算 ceil(2U) − 1。"""
    return ceil(2 * expected_upper) - 1


def direction_counts(directions: list[int]) -> dict:
    wins, losses = directions.count(1), directions.count(-1)
    return {"wins": wins, "losses": losses, "ties": directions.count(0), "p": sign_p(wins, losses)}


def pair_stats(pairs: list[tuple[int | float, int | float]]) -> dict:
    left, right = zip(*pairs, strict=True)
    return {
        "n": len(pairs), **direction_counts([pair_outcome(a, b) for a, b in pairs]),
        "llm_solved": sum(value < inf for value in left),
        "script_solved": sum(value < inf for value in right),
        "llm_median": median(left), "script_median": median(right),
    }


def display(value: int | float | None) -> str:
    if value is None:
        return "—"
    if value == inf:
        return "+∞"
    return f"{value:.12g}"


def triplet(stats: dict) -> tuple[int, int, int]:
    return stats["wins"], stats["losses"], stats["ties"]


def analyze_b1(runs: Path) -> tuple[dict, list[str]]:
    exp = runs / "r5expand"
    sessions = load_sessions(exp, read_jsonl(exp / "plan.jsonl"))
    if missing := pending(sessions):
        raise ValueError(f"B1 X2 未完成，缺 {'、'.join(missing)}")
    pairs = defaultdict(dict)
    for session in sessions:
        _, arm, repeat = session.sid.rsplit("_", 2)
        key = (session.task_id, session.plan["version_idx"], session.plan["editor"], repeat)
        if arm in pairs[key]:
            raise ValueError(f"B1 重复配对 {session.sid}")
        pairs[key][arm] = session
    if len(pairs) != 24 or any(set(pair) != {"white", "black"} for pair in pairs.values()):
        raise ValueError("B1 会话计划与预注册的 24 个完整配对不符")

    data = {"groups": {}, "ec_validity": []}
    lines = ["B1 · R5 配对检验", B1_RULE]
    for label, editor in (("全体", None), ("E-G", EDITORS["eg"]), ("E-C", EDITORS["ec"])):
        by_spec = defaultdict(list)
        directions = []
        n_planned = 0
        for (task, version, pair_editor, repeat), pair in sorted(pairs.items()):
            if editor is not None and editor != pair_editor:
                continue
            n_planned += 1
            white, black = pair["white"], pair["black"]
            spec = (task, version)
            votes = by_spec[spec]
            eligible = white.eligible and black.eligible
            if eligible:
                vote = int(white.solved_by(0)) - int(black.solved_by(PAIR_BUDGET))
                directions.append(vote)
                votes.append(vote)
            if label == "E-C":
                data["ec_validity"].append({
                    "task_id": task, "version": version, "repeat": repeat,
                    "white": white.result.category, "black": black.result.category, "paired": eligible,
                })

        spec_votes = [int(sum(votes) > 0) - int(sum(votes) < 0) for votes in by_spec.values() if votes]
        paired = {"planned": n_planned, "valid": len(directions), **direction_counts(directions)}
        specifications = {"planned": len(by_spec), "valid": len(spec_votes), **direction_counts(spec_votes)}
        data["groups"][label] = {"pairs": paired, "specifications": specifications}
        for name, stats in (("会话对", paired), ("规格票", specifications)):
            a, r, tie = triplet(stats)
            lines.append(f"  {label} {name} 有效 {stats['valid']}/{stats['planned']}，"
                         f"A={a}，R={r}，平={tie}，p={display(stats['p'])}")

    for row in data["ec_validity"]:
        status = "成对有效" if row["paired"] else "剔除"
        lines.append(f"  E-C {row['task_id']} v{row['version']} 读权重 {row['white']}，"
                     f"不读权重 {row['black']}，{status}")
    expected = {"全体": (18, 0, 0), "E-G": (16, 0, 0), "E-C": (2, 0, 0)}
    actual = {label: triplet(group["pairs"]) for label, group in data["groups"].items()}
    p = data["groups"]["全体"]["pairs"]["p"]
    x2 = next(line for line in (exp / "summary.txt").read_text(encoding="utf-8-sig").splitlines()
              if line.startswith("X2 "))
    expected_fields = ("A=18，R=0", "p=7.62939e-06", "E-G A=16，R=0", "E-C A=2，R=0")
    if actual != expected or f"{p:.6g}" != "7.62939e-06" or not all(part in x2 for part in expected_fields):
        raise ValueError(f"B1 X2 未复现，实际 A/R/平 {actual}，p={p:.12g}，原报告 {x2}")
    data["reproduced_x2"] = True
    return data, [*lines, "  X2 与原汇总一致。"]


def analyze_b2(runs: Path) -> tuple[dict, list[str]]:
    plans = [row for row in accuracy_plan() if row["query_mode"] == "acc"]
    sessions = load_sessions(runs / "l25_midtier", plans)
    if missing := pending(sessions):
        raise ValueError(f"B2 缺会话或查询数 {'、'.join(missing)}")
    valid = {s.task_id: s.n for s in sessions if s.eligible}
    # 无效会话只在原始结果成功时按提交计费数计成本，没成功的按 +∞（12-07 Codex 审查建议）
    invalid = {s.task_id: s.result.result["n_queries"] if s.result.result.get("success") is True else inf
               for s in sessions if s.result.category == "invalid"}
    if len(valid) != 13 or sum(value < inf for value in valid.values()) != 11 or len(invalid) != 3:
        raise ValueError(f"B2 会话覆盖与预期不符，可评 {len(valid)}，无效 {len(invalid)}")
    datasets = {"main": valid, "include_invalid": {**valid, **invalid}}

    baseline = {}
    sources = {"tabu-medium": "acc_search/scored.jsonl", "G-acc": "feedback_curves/scored.jsonl"}
    for method, path in sources.items():
        for row in read_jsonl(runs / path):
            if (row["task_id"] in datasets["include_invalid"] and row["algo"] == method
                    and row["version_idx"] == 0 and row["seed"] in SEEDS and row["budget"] == SCRIPT_BUDGET):
                key = (row["task_id"], method, row["seed"])
                if key in baseline:
                    raise ValueError(f"B2 重复的脚本结果 {key}")
                baseline[key] = row["first_success"] if row["first_success"] is not None else inf
    expected = set(product(datasets["include_invalid"], BASELINES, SEEDS))
    if baseline.keys() != expected:
        raise ValueError(f"B2 缺脚本结果 {sorted(expected - baseline.keys())}")

    def capped(number: int | float) -> int | float:
        return number if number <= ACCURACY_CAP else inf

    data = {"script_sources": sources, "invalid_queries": invalid,
            "invalid_queries_verified": sorted(invalid.values()) == [24292, 27490, 28810],
            "analyses": {}}
    lines = ["B2 · Accuracy 同版本配对", B2_RULE]
    lines.append("  无效会话的提交计费 N " + "，".join(f"{task}={n:,}" for task, n in sorted(invalid.items()))
                 + ("，与稿件一致。" if data["invalid_queries_verified"] else "，与稿件有差异。"))
    for name, values in datasets.items():
        group = data["analyses"][name] = {}
        label = "主分析可评会话" if name == "main" else "计入无效会话"
        for method in BASELINES:
            group[method] = {}
            for key, seeds in (("seed_0", (0,)), ("five_seeds", SEEDS)):
                pairs = [(capped(number), capped(baseline[task, method, seed]))
                         for task, number in values.items() for seed in seeds]
                stats = group[method][key] = pair_stats(pairs)
                wins, losses, ties = triplet(stats)
                lines.append(f"  {label}，{method}，{'种子 0' if key == 'seed_0' else '五种子'} "
                             f"{stats['n']} 对，胜/负/平 {wins}/{losses}/{ties}，p={display(stats['p'])}，"
                             f"解出 LLM {stats['llm_solved']}、脚本 {stats['script_solved']}，"
                             f"中位 LLM {display(stats['llm_median'])}、脚本 {display(stats['script_median'])}")

    unbounded = pair_stats([(value, baseline[task, "G-acc", 0]) for task, value in valid.items()])
    bounded = data["analyses"]["main"]["G-acc"]["seed_0"]
    uncapped_ok = triplet(unbounded) == (9, 4, 0) and round(unbounded["p"], 2) == 0.27
    capped_ok = triplet(bounded) == (9, 3, 1)
    data["g_acc_check"] = {"uncapped": unbounded, "uncapped_matches": uncapped_ok, "capped_matches": capped_ok}
    for label, stats, ok in (("不截到 100,000（脚本上限 1,000,000）", unbounded, uncapped_ok),
                             ("双方截到 100,000", bounded, capped_ok)):
        record = "/".join(map(str, triplet(stats)))
        lines.append(f"  稿件核对 G-acc {label}，胜/负/平 {record}，p={display(stats['p'])}，"
                     f"{'一致' if ok else '有差异'}。")
    return data, lines


def b4_method(
    values: dict[str, list[int]], by_task: dict[str, dict], marks: dict[str, int],
) -> dict:
    pooled = [value for group in values.values() for value in group]
    tasks = {task: {"mean": mean(group), "median": median(group)} for task, group in values.items()}
    expected_inside = successes_inside = expected_comparable = success_comparable = 0
    for task, stats in tasks.items():
        bounds = by_task[task]
        expected_lower = bounds["lb_expected"]
        half_lower = bounds["lb_half"]
        if task in marks and expected_lower is not None:
            expected_comparable += 1
            expected_inside += expected_lower <= stats["mean"] <= bounds["ub_total"]
        if task in marks and half_lower is not None:
            success_comparable += 1
            successes_inside += half_lower <= stats["median"] <= marks[task]
    return {
        "runs": len(pooled), "pooled_mean": mean(pooled), "pooled_median": median(pooled),
        "median_task_mean": median(row["mean"] for row in tasks.values()),
        "median_task_median": median(row["median"] for row in tasks.values()),
        "expected_inside": expected_inside, "expected_comparable": expected_comparable,
        "half_inside": successes_inside, "half_comparable": success_comparable, "by_task": tasks,
    }


def analyze_b4(runs: Path) -> tuple[dict, list[str]]:
    from run_distilled_scored import BUDGET, SEEDS as SCORED_SEEDS, TASKS_PER_CELL, VERSIONS, discover_tasks, read_records

    tasks = discover_tasks(ROOT)
    records = read_records(runs / "distilled_scored" / "scored.jsonl")
    bounds = {row["task_id"]: row for row in read_jsonl(runs / "tight_bounds" / "per_task.jsonl")
              if row["S"] == "S4" and row["R"] == "R1"}
    data = {}
    lines = ["B4 · 50% 成功预算、期望查询与实测", B4_RULE]
    for r, expected in B4_EXPECTED.items():
        ids = sorted(task.task_id for task in tasks if (task.scale, task.r) == ("S4", r))
        if len(ids) != TASKS_PER_CELL["S4", r]:
            raise ValueError(f"B4 r={r} 规格数不符")
        by_task = {task: bounds[task] for task in ids}
        marks = {task: markov_upper(row["ub_total"]) for task, row in by_task.items()
                 if row["theorem_u_ok"] and row["ub_total"] is not None}
        exp_lower = median(row["lb_expected"] for row in by_task.values() if row["lb_expected"] is not None)
        exp_upper = median(by_task[task]["ub_total"] for task in marks)
        half_lower = median(row["lb_half"] for row in by_task.values() if row["lb_half"] is not None)
        half_upper = median(marks.values())
        cell = data[str(r)] = {
            "task_count": len(ids), "theorem_u_count": len(marks),
            "expected_lower_median": exp_lower, "expected_upper_median": exp_upper,
            "half_lower_median": half_lower, "half_upper_median": half_upper,
            "by_task": {task: {**{key: row[key] for key in ("lb_half", "lb_expected", "ub_total", "theorem_u_ok")},
                               "half_upper": marks.get(task)} for task, row in by_task.items()},
            "methods": {},
        }
        lines.append(f"  r={r}，{len(ids)} 规格，50% 预算 [{display(half_lower)}, {display(half_upper)}]，"
                     f"期望查询 [{display(exp_lower)}, {display(exp_upper)}]")
        for method in ("lean", "raw_group_shrink"):
            queries = defaultdict(list)
            for task, version, seed in product(ids, VERSIONS, SCORED_SEEDS):
                row = records[task, version, method, seed, BUDGET]
                if not row["success"] or row["queries"] > BUDGET:
                    raise ValueError(f"B4 {task} v{version} seed={seed} {method} 未在原预算内成功")
                queries[task].append(row["queries"])
            stats = cell["methods"][method] = b4_method(queries, by_task, marks)
            lines.append(f"    {method} {stats['runs']} 次，合并均值/中位 "
                         f"{display(stats['pooled_mean'])}/{display(stats['pooled_median'])}，"
                         f"每任务均值与中位的跨任务中位 "
                         f"{display(stats['median_task_mean'])}/{display(stats['median_task_median'])}，"
                         f"落在期望界 {stats['expected_inside']}/{stats['expected_comparable']}，"
                         f"落在 50% 界 {stats['half_inside']}/{stats['half_comparable']}")
        lean = cell["methods"]["lean"]
        ratio = median(lean["by_task"][task]["mean"] / by_task[task]["ub_total"] for task in marks)
        cell["median_lean_mean_over_expected_upper"] = ratio
        lines.append(f"    lean 每任务均值除以期望上界的中位 {display(ratio)}")
        actual = (lean["pooled_median"], round(exp_lower, 2), round(exp_upper, 2))
        if actual != expected:
            raise ValueError(f"B4 r={r} 未复现原汇总，实际 {actual}，预期 {expected}")
    return data, [*lines, "  四格 lean 中位与期望界中位均复现。"]


def read_gpt2_table(path: Path) -> dict[str, dict[str, str]]:
    header = []
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("| 会话 |"):
            header = [part.strip() for part in line.strip("|").split("|")]
        elif line.startswith("| g2h_"):
            fields = [part.strip() for part in line.strip("|").split("|")]
            rows[fields[0]] = dict(zip(header, fields, strict=True))
    return rows


def distribution(values: list[float]) -> dict:
    return {"count": len(values), "min": min(values) if values else None,
            "median": median(values) if values else None, "max": max(values) if values else None}


def fpe_coverage(summary: dict, counters: list[dict]) -> tuple[int, bool]:
    """读权重会话的 FPE 是否完整：返回（缺快照的运行数，计数是否有已知缺口）。

    缺快照时 read_checkpoint 给 None、累计时按 0 加；重放超时、子进程漏计会少计；
    重放与原实验退出码不同（如前一次超时没写出中间文件，后一次读不到就报错退出）说明执行路径变了。
    任一种都标「有已知缺口」（12-07 Codex 第二轮审查：退出码不同但有最终快照的运行原来会漏标）。
    """
    missing = sum(not item.get("snapshot_available", False) for item in counters)
    gap = bool(missing or summary["partial_runs"] or summary["timed_out_runs"]
               or summary["known_uncounted_subprocess_runs"] or summary["exit_code_mismatch_runs"])
    return missing, gap


def analyze_b3(runs: Path, replay: Path) -> tuple[dict, list[str]]:
    lines = ["B3 · GPT-2 本地前向当量", B3_RULE]
    index = replay / "replay_summary.tsv"
    if not index.is_file() or not (replay / "unit.json").is_file():
        return {"status": "pending", "message": "待重放完成"}, [*lines, "  待重放完成"]
    with index.open(encoding="utf-8", newline="") as handle:
        recorded = {row["session"]: row for row in csv.DictReader(handle, delimiter="\t")}
    if set(recorded) != set(SESSIONS) or any(row["n_runs"] != row["n_original_runs"] for row in recorded.values()):
        return {"status": "pending", "message": "待重放完成"}, [*lines, "  待重放完成"]

    unit = load_json(replay / "unit.json")
    for circuit in ("gt", "ioi"):
        units = unit[circuit]
        lines.append(f"  单位 {circuit}：一次提示查询 FLOPs {units['flops_prompt_query']:.4g}，块 token "
                     f"{units['block_tokens_prompt_query']}；保护/提示 FLOPs 比 "
                     f"{units['flops_protect_query'] / units['flops_prompt_query']:.4f}，"
                     f"单次校准墙钟比（提示查询开/关 FLOP 计数，固定先开）{units['prompt_wall_ratio']:.3f}")
    exp = runs / "gpt2_heads_llm"
    table = read_gpt2_table(exp / "summary.txt")
    pairs = defaultdict(dict)
    sessions = []
    for plan in read_jsonl(exp / "plan.jsonl"):
        if plan["design_condition"] != "main":
            continue
        sid, circuit, arm = (plan[key] for key in ("session_id", "circuit", "arm"))
        stats = table[sid]
        units = unit[circuit]
        row = {"session_id": sid, "circuit": circuit, "arm": arm, "outcome": stats["成败"],
               "success": stats["成败"].startswith("成功"), "original_cpu_s": float(stats["PC CPU 秒"])}
        if arm == "white":
            replay_id = sid
            if sid not in recorded and f"{sid}_retry1" in recorded:
                replay_id = f"{sid}_retry1"
            summary = load_json(replay / replay_id / "summary.json")
            if summary["n_runs"] != summary["n_original_runs"] or summary["session"] != replay_id:
                raise ValueError(f"B3 重放汇总记录不匹配 {replay_id}")
            row.update(
                replay_session_id=replay_id, fpe=summary["flops"] / units["flops_prompt_query"],
                block_token_equivalent=summary["block_tokens"] / units["block_tokens_prompt_query"],
                **{key: summary[key] for key in ("stdout_match", "timed_out_runs", "original_timed_out_runs",
                                                  "partial_runs", "known_uncounted_subprocess_runs",
                                                  "exit_code_mismatch_runs",
                                                  "initial_timestamps")},
            )
            # 缺快照、重放超时、子进程漏计、退出码不同都标「计数有已知缺口」（12-07 Codex 两轮审查）
            counters = [load_json(path) for path in sorted((replay / replay_id / "runs").glob("*/counters.json"))]
            if len(counters) != summary["n_original_runs"]:
                raise ValueError(f"B3 {replay_id} 逐运行计数 {len(counters)} 条，原运行 {summary['n_original_runs']} 条")
            row["missing_snapshot_runs"], row["fpe_known_gap"] = fpe_coverage(summary, counters)
            matches = row["stdout_match"]
            details = (
                f"，stdout exact/masked/differ {matches['exact']}/{matches['masked']}/{matches['differ']}，"
                f"重放超时 {row['timed_out_runs']}，原超时 {row['original_timed_out_runs']}，"
                f"退出码不同 {row['exit_code_mismatch_runs']}，"
                f"部分 {row['partial_runs']}，子进程漏计 {row['known_uncounted_subprocess_runs']}，"
                f"缺快照 {row['missing_snapshot_runs']}，{'计数有已知缺口' if row['fpe_known_gap'] else '未发现已知缺口'}，"
                f"初始文件时间核对 {'通过' if row['initial_timestamps']['ok'] else '有较晚文件'}"            )
        else:
            prompt, protect = int(stats["提示计费"]), int(stats["保护计费"])
            row.update(
                prompt_queries=prompt, protect_queries=protect,
                fpe=prompt + protect * units["flops_protect_query"] / units["flops_prompt_query"],
                block_token_equivalent=prompt + protect * units["block_tokens_protect_query"]
                / units["block_tokens_prompt_query"],
            )
            details = f"，提示/保护计费 {prompt}/{protect}"
        sessions.append(row)
        key = (circuit, plan["editor_key"], plan["rep"])
        if arm in pairs[key]:
            raise ValueError(f"B3 H4 重复配对成员 {key} {arm}")
        pairs[key][arm] = row
        lines.append(f"  {row.get('replay_session_id', sid)} {row['outcome']}，FPE {display(row['fpe'])}，"
                     f"块 token 当量 {display(row['block_token_equivalent'])}，原 CPU 秒 "
                     f"{display(row['original_cpu_s'])}{details}")

    white_rows = [row for row in sessions if row["arm"] == "white"]
    match_total = {key: sum(row["stdout_match"][key] for row in white_rows) for key in ("exact", "masked", "differ")}
    lines.append(f"  读权重 {len(white_rows)} 会话重放 stdout exact/masked/differ 合计 "
                 f"{match_total['exact']}/{match_total['masked']}/{match_total['differ']}，"
                 f"计数有已知缺口 {sum(row['fpe_known_gap'] for row in white_rows)} 会话")
    by_circuit = {}
    for circuit in ("gt", "ioi", "all"):
        by_circuit[circuit] = {}
        for arm, label in (("white", "读权重"), ("black", "不读权重")):
            group = [row for row in sessions if row["success"] and row["arm"] == arm
                     and (circuit == "all" or row["circuit"] == circuit)]
            stats = by_circuit[circuit][arm] = {
                metric: distribution([row[metric] for row in group]) for metric in ("fpe", "block_token_equivalent")
            }
            fpe = stats["fpe"]
            gap_note = ""
            if arm == "white":  # 不读权重臂是按计费数折算，没有重放，不报缺口（12-07 Codex 第三轮）
                stats["known_gap_sessions"] = sum(bool(row.get("fpe_known_gap")) for row in group)
                gap_note = f"，其中计数有已知缺口 {stats['known_gap_sessions']} 会话"
            lines.append(f"  {circuit} {label}成功 {fpe['count']} 会话，FPE 中位 {display(fpe['median'])}，"
                         f"范围 [{display(fpe['min'])}, {display(fpe['max'])}]{gap_note}")
    both = [pair for pair in pairs.values() if all(arm in pair and pair[arm]["success"] for arm in ("white", "black"))]
    if len(both) != 10:
        raise ValueError(f"B3 H4 双成对数为 {len(both)}，预期 10")
    paired = {arm: median(pair[arm]["fpe"] for pair in both) for arm in ("white", "black")}
    lines.append(f"  H4 双成 {len(both)} 对，读权重 FPE 中位 {display(paired['white'])}，"
                 f"不读权重 FPE 中位 {display(paired['black'])}")
    return {"status": "complete", "unit": unit, "sessions": sessions, "successes": by_circuit,
            "both_success_n": len(both), "both_success_fpe_medians": paired}, lines


def json_safe(value):
    """正无穷用字符串 +inf 表示，确保输出为标准 JSON。"""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return "+inf" if value == inf else value


def main() -> None:
    output_root = ROOT / "runs" / "batch_b"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--replay", type=Path, help="B3 重放结果，默认读取 runs 下的 b3_replay")
    parser.add_argument("--out", type=Path, default=output_root)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(output_root):
        parser.error("--out 必须位于 runs/batch_b 内")
    report = ["# 批次 B 重分析"]
    data = {}
    data["B1"], b1 = analyze_b1(args.runs)
    data["B2"], b2 = analyze_b2(args.runs)
    data["B4"], b4 = analyze_b4(args.runs)
    data["B3"], b3 = analyze_b3(args.runs, args.replay or args.runs / "b3_replay")
    for section in (b1, b2, b3, b4):
        report.extend(["", *section])
    output = "\n".join(report) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.txt").write_text(output, encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(json_safe(data), ensure_ascii=False, indent=2,
                                                      allow_nan=False) + "\n", encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
