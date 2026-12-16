"""按 GPT-2 反馈阶梯预注册 (c) 第三、五节输出中文判定、描述和 JSON。

python scripts/analyze_gpt2_ladder.py [--dir runs/gpt2_ladder] [--calib]
计分 raw 用旧记录，重跑只进 K2；校准用新运行和旧 GT 随机样本。
校准的暂定阈值预览只作参考。此脚本读取已有结果，无模型前向。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median, quantiles

from analyze_ioi_heldout import check_ir as check_a_ir, check_k1 as check_a_k1
from run_gpt2_ladder import (
    DEFAULT_OUT, GRIDS, LEGACY_DATA, PD_EMPTY_ATOL, PREREG_PATH, REQUIRED_FILES, RUNS, SPLITS, json_text, on_grid,
    read_json, write_atomic,
)
from wspb.greater_than import K_GT, REFERENCE_SET as GT_G
from wspb.ioi import H, K, REFERENCE_SET as IOI_G, head_str
from wspb.ioi.criterion import STEP4_BUDGET
from wspb.prereg_lock import NotFrozenError, verify_frozen

THRESHOLDS = {
    "LG1": {"holds_max": 3, "partial_max": 7, "median_max": 198},
    "LG2": {"holds_max": 0, "partial_max": 2},
    "LG3": {"holds_min": 8, "median_max": 208, "partial_min": 6},
    "LG4": {"holds_min": 3, "partial_min": 1},  # 草稿 6/3；按 IOI seed 0 校准 1/3 下调，见补充说明第三节
    "LG5": {"holds_max": 0, "partial_max": 1},
    "LG6": {"holds_min": 5, "partial_min": 2},
}
EXPECTED_RUNS = 10
CALIB_RUNS = 3
BINARY_NEW_RUNS = 7
NOMINAL = {
    "LG1": ("gt", "r0.1"), "LG2": ("gt", "r0.5"),
    "LG3": ("ioi", "r0.1"), "LG4": ("ioi", "r0.5"), "LG5": ("gt", "binary"),
}
TIERS = {circuit: tuple(tier for tier in GRIDS if circuit == "gt" or tier != "binary") for circuit in SPLITS}


def verdict(label, n, successes, middle=None, *, calib=False):
    """输入运行数、成功数和成功中位；LG6 的 successes 参数为两电路下降量之差。"""
    needed = CALIB_RUNS if calib else EXPECTED_RUNS
    if not n:
        return "缺数据"
    if label != "LG5" and n != needed:
        return "缺数据" if n < needed else "运行数超出"
    threshold = THRESHOLDS[label]
    if label == "LG1":
        if successes <= threshold["holds_max"]:
            return "成立"
        if successes <= threshold["partial_max"]:
            return "部分成立"
        return "不成立" if middle <= threshold["median_max"] else "部分成立"
    if label in ("LG2", "LG5"):
        if successes <= threshold["holds_max"]:
            return "成立"
        return "部分成立" if successes <= threshold["partial_max"] else "不成立"
    if label in ("LG3", "LG4", "LG6"):
        if successes >= threshold["holds_min"] and (
            label != "LG3" or middle <= threshold["median_max"]
        ):
            return "成立"
        return "部分成立" if successes >= threshold["partial_min"] else "不成立"
    raise ValueError(f"未知判定项 {label}。")


def read_jsonl(paths):
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)


def _indexed(rows, key):
    indexed = {}
    for row in rows:
        index = row[key]
        if index in indexed:
            raise ValueError(f"结果包含重复的 {key}={index}。")
        indexed[index] = row
    return indexed


def _pinned_paths(runs, folder, pattern):
    """计分读的已有记录必须正好是冻结时钉住的那几个文件（run_gpt2_ladder.LEGACY_DATA），多一个少一个都拒绝。"""
    paths = sorted((runs / folder).glob(pattern))
    pinned = sorted(
        Path(rel).name for rel in LEGACY_DATA if rel.startswith(f"runs/{folder}/") and Path(rel).match(pattern)
    )
    if [path.name for path in paths] != pinned:
        raise ValueError(f"runs/{folder} 下的 {pattern} 与冻结时钉住的不一致：现有 {[path.name for path in paths]}，钉住 {pinned}。")
    return paths


def _gt_history(runs, part, *, pinned=False):
    """pinned=True 用于计分：只读 LEGACY_DATA 钉住的分片；校准和描述照旧按目录读。"""
    folder = f"gt_formal/{part}"
    paths = _pinned_paths(runs, folder, "results_*.jsonl") if pinned else sorted((runs / folder).glob("results_*.jsonl"))
    return list(read_jsonl(paths))


def _new_runs(root, circuit, split, tier, seeds):
    directory = root / f"{circuit}_{split}"
    rows = []
    for seed in seeds:
        path = directory / f"{tier}_seed{seed}.json"
        if not path.is_file():
            continue
        row = read_json(path)
        if (row["circuit"], row["split"], row["tier"], row["seed"]) != (circuit, split, tier, seed):
            raise ValueError(f"{path} 的作业标识与文件名不一致。")
        if split == SPLITS[circuit][1] and row["budget"] != STEP4_BUDGET:
            raise ValueError(f"{path} 的计分预算不是 1000。")
        rows.append(row)
    return rows


def _first_o(row):
    first = next((item for item in row["judgments"] if item["pass_o"]), None)
    if first is None:
        return None
    return first["total_billed"] - int(first["delta_ce"] is not None)


def _legacy_raw(runs, circuit, gt_history=None):
    k, reference = (K_GT, GT_G) if circuit == "gt" else (K, IOI_G)
    reference_heads = {head_str(head) for head in reference}
    if circuit == "gt":
        rows = _gt_history(runs, "search", pinned=True) if gt_history is None else gt_history
    else:
        rows = read_jsonl(_pinned_paths(runs, "ioi_step4", "part3_*.jsonl"))
    expected = [f"group_split_s{k}_seed{seed}" for seed in range(EXPECTED_RUNS)]
    indexed = _indexed((row for row in rows if row["run_id"] in expected), "run_id")
    return [
        {
            **row, "tier": "raw", "censored": not row["success"], "source": "已有 raw",
            "first_o_billed": _first_o(row), "n_restarts": 0,
            "overlap_with_G": len(reference_heads.intersection(row["final_set"])),
        }
        for key in expected if (row := indexed.get(key)) is not None
    ]


def _random_samples(gt_history, limit):
    indexed = _indexed((row for row in gt_history if row["method"] == "random"), "idx")
    return [indexed[index] for index in range(limit) if index in indexed]


def _legacy_binary(samples):
    by_index = _indexed(samples, "idx")
    reference_heads = {head_str(head) for head in GT_G}
    result = []
    for block in range(3):
        indices = range(block * STEP4_BUDGET, (block + 1) * STEP4_BUDGET)
        if any(index not in by_index for index in indices):
            continue
        rows = [by_index[index] for index in indices]
        succeeded = next((row for row in rows if row["success"]), None)
        final = succeeded or rows[-1]
        protection = 0
        first_o = None
        for index, row in enumerate(rows, start=1):
            final_judgment = row["final_judgment"]
            if first_o is None and final_judgment["pass_o"]:
                first_o = index + protection
            # 仅 E、F 全过的保护核验计费，诊断抽样另存于 sample_only_delta_ce。
            protection += int(final_judgment["pass_e"] and final_judgment["pass_f"])
        result.append({
            "run_id": f"binary_legacy{block}", "tier": "binary", "source": "已有 GT 随机样本",
            "success": succeeded is not None, "censored": succeeded is None,
            "total_billed": STEP4_BUDGET + protection,
            "n_prompt_queries": STEP4_BUDGET, "n_protect_queries": protection,
            "first_o_billed": first_o, "n_restarts": 0, "final_set": final["final_set"],
            "overlap_with_G": len(reference_heads.intersection(final["final_set"])),
            "shown_values": sorted({int(row["success"]) for row in rows}), "shown_on_grid": True,
        })
    return result


_A_RANDOM_RUNS = 30  # 预注册 (a) 第二部分的正式随机搜索运行：种子 0–29 各一次


def _a_row_problems(row, seen):
    """(a) 随机运行行不是正式行的地方：种子、run_id、预算、seed_tag、冒烟标记、重复。"""
    seed = row.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < _A_RANDOM_RUNS:
        return [f"种子 {seed!r} 不在 0–{_A_RANDOM_RUNS - 1}"]
    problems = []
    if row.get("run_id") != f"random_seed{seed}":
        problems.append(f"run_id {row.get('run_id')!r} 和种子 {seed} 对不上")
    if row.get("budget") != STEP4_BUDGET:
        problems.append(f"预算 {row.get('budget')!r} 不是 {STEP4_BUDGET}")
    if row.get("seed_tag") != f"ioi_random_search:step4:{seed}":
        problems.append(f"seed_tag {row.get('seed_tag')!r} 不是正式前缀")
    if not isinstance(row.get("metadata"), dict) or row["metadata"].get("smoke") is not False:
        problems.append("不是正式行（metadata.smoke 不是 false）")
    if row.get("run_id") in seen:
        problems.append("重复出现")
    return problems


def _a_random_rows(runs):
    """预注册 (a) 第二部分的正式随机搜索运行原行。

    只收正式行；有一行不合（冒烟、预算不对、种子越界、重复……）或整批没过 (a) 自己的 K1 计费检查就报错，
    不悄悄跳过或混进来；留出复评先调这里，所以会在复评和写结果之前退出。
    """
    raw, seen = [], set()
    for path in sorted((runs / "ioi_heldout").glob("random_shard_*_of_*.jsonl")):
        for row in read_jsonl([path]):
            if problems := _a_row_problems(row, seen):
                raise ValueError(f"{path.name} 的 {row.get('run_id')!r} 不是 (a) 的正式运行：{'；'.join(problems)}")
            seen.add(row["run_id"])
            raw.append(row)
    if raw and (k1 := check_a_k1(raw))["verdict"] != "通过":
        raise ValueError(f"(a) 的随机运行没过 (a) 的 K1 计费检查：{k1['failures']}")
    return raw


def _ioi_binary_from_a(runs, a_rows=None):
    """IOI 二元档 = 预注册 (a) 第二部分的 30 个正式随机搜索运行（判定只引用 (a) 的 IR2，这里只作描述和留出复评）。"""
    rows = []
    for row in (_a_random_rows(runs) if a_rows is None else a_rows):
        heads = row.get("final_set") or []
        rows.append({
            "run_id": f"binary_{row['run_id']}", "tier": "binary", "source": "预注册 (a) 第二部分",
            "success": bool(row["success"]), "total_billed": row["total_billed"],
            "first_o_billed": row.get("first_o_billed"), "n_restarts": 0, "final_set": heads,
            "overlap_with_G": len(set(heads).intersection(map(head_str, IOI_G))),
        })
    return rows


def _ioi_ir2(runs, calib, a_rows=None):
    """LG5 引用的 (a) IR2：只在计分模式读。三条都满足才引用：(a) 的汇总 verdicts_valid 为 true（K1、K2 都通过）；
    这次读到、逐行核过的 (a) 随机运行正好 30 个；用这 30 个按 (a) 自己的 check_ir 重算，判定和计费中位都和汇总一致
    （防止汇总不是由当前记录算出的）。"""
    path = runs / "ioi_heldout/summary.json"
    if calib:
        return {"verdict": "校准模式不读", "median_billed": None}
    if not path.is_file():
        return {"verdict": "待 (a)", "median_billed": None}
    summary = read_json(path)
    verdicts = summary.get("verdicts") if summary.get("verdicts_valid") is True else None
    ir2 = verdicts.get("IR2") if isinstance(verdicts, dict) else None
    if not isinstance(ir2, dict):
        return {"verdict": "(a) 判定无效或缺 IR2", "median_billed": None}
    rows = _a_random_rows(runs) if a_rows is None else a_rows
    if len(rows) != _A_RANDOM_RUNS:
        return {"verdict": f"(a) 随机运行读到 {len(rows)}/{_A_RANDOM_RUNS} 个，不引用", "median_billed": None}
    _, now = check_a_ir(rows)
    if (now["verdict"], now["median_billed"]) != (ir2.get("verdict"), ir2.get("median_billed")):
        return {"verdict": "(a) 汇总的 IR2 和当前记录重算的不一致，不引用", "median_billed": None}
    return {"verdict": ir2.get("verdict"), "median_billed": ir2.get("median_billed")}


def scored_runs_missing(scored):
    """计分作业还缺几个运行：r0.1、r0.5 各 EXPECTED_RUNS 个，GT 二元新跑 BINARY_NEW_RUNS 个，IOI 二元取自 (a) 的 30 个。

    留出复评会整份重写 `<电路>_heldout_reeval.jsonl`，所以没齐就不许复评；汇总也照这里标缺。
    """
    missing = {}
    for (name, tier), rows in scored.items():
        if tier in ("r0.1", "r0.5"):
            need, have = EXPECTED_RUNS, len(rows)
        elif tier == "binary" and name == "gt":
            need, have = BINARY_NEW_RUNS, sum(not row.get("source") for row in rows)
        elif tier == "binary":
            need, have = _A_RANDOM_RUNS, len(rows)
        else:
            continue
        if have < need:
            missing[f"{name}/{tier}"] = need - have
    return missing


def load_scored_runs(root, runs, *, circuit=None, gt_history=None, a_rows=None):
    """读取用于正式计分与留出复评的作业，重跑的 raw 只由 K2 单独读取。"""
    scored = {}
    for name in SPLITS if circuit is None else (circuit,):
        split = SPLITS[name][1]
        history = (_gt_history(runs, "search", pinned=True) if gt_history is None else gt_history) if name == "gt" else None
        scored[name, "raw"] = _legacy_raw(runs, name, history)
        for tier in ("r0.1", "r0.5"):
            scored[name, tier] = _new_runs(root, name, split, tier, range(EXPECTED_RUNS))
        if name == "gt":
            scored[name, "binary"] = (
                _legacy_binary(_random_samples(history, 3000))
                + _new_runs(root, name, split, "binary", range(BINARY_NEW_RUNS))
            )
        else:
            scored[name, "binary"] = _ioi_binary_from_a(runs, a_rows)
    return scored


def _stats(values):
    if not values:
        return {key: None for key in ("min", "q1", "median", "q3", "max")}
    q1, _, q3 = quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return {"min": min(values), "q1": q1, "median": median(values), "q3": q3, "max": max(values)}


def describe(rows):
    costs = [row["total_billed"] for row in rows if row["success"]]
    middle = median([row["total_billed"] if row["success"] else math.inf for row in rows]) if rows else None
    return {
        "n": len(rows), "successes": len(costs), "censored": len(rows) - len(costs),
        "successful_billed": _stats(costs),
        "censored_median_billed": "+∞" if middle == math.inf else middle,
        "first_o_billed": _stats([row["first_o_billed"] for row in rows if row["first_o_billed"] is not None]),
        "restart_distribution": dict(sorted(Counter(row["n_restarts"] for row in rows).items())),
        "runs": [
            {key: row[key] for key in (
                "run_id", "success", "total_billed", "first_o_billed", "n_restarts", "final_set", "overlap_with_G"
            )}
            for row in rows
        ],
    }


def check_k1(rows):
    failed = []
    for circuit, split, tier, row in rows:
        prompt, protect, total = row["n_prompt_queries"], row["n_protect_queries"], row["total_billed"]
        passed = 0 <= prompt and 0 <= protect and total == prompt + protect <= row.get("budget", STEP4_BUDGET) <= STEP4_BUDGET
        # 冒烟（小预算）的运行不能混进校准或计分汇总。
        passed &= row.get("budget", STEP4_BUDGET) == STEP4_BUDGET and not row.get("smoke")
        if GRIDS[tier] is not None:
            g = GRIDS[tier]
            passed &= row["shown_on_grid"] is True and all(on_grid(v, g) for v in row["shown_values"])
            for attempt in row.get("trace", ()):
                for event in attempt["trace"]:
                    if event["event"] == "baseline":
                        passed &= event["mean_ld"] == 0
                    elif event["event"] == "verify":
                        passed &= on_grid(event["delta"], g)
        elif tier == "binary":
            passed &= row["shown_on_grid"] is True and set(row["shown_values"]) <= {0, 1}
            passed &= all(item["shown"] in (0, 1) for item in row.get("trace", ()))
        if not passed:
            failed.append(f"{circuit}/{split}/{row['run_id']}")
    return {
        "verdict": "不通过" if failed else "通过" if rows else "缺数据",
        "checked": len(rows), "failed": failed,
    }


def check_k2(raw_reruns, scored):
    details = []
    for circuit, rows in raw_reruns.items():
        old = {row["seed"]: row for row in scored[circuit, "raw"]}
        new = {row["seed"]: row for row in rows}
        for seed in (0, 1):
            actual, expected = new.get(seed), old.get(seed)
            match = None
            if actual is not None and expected is not None:
                match = (
                    set(actual["final_set"]) == set(expected["final_set"])
                    and actual["total_billed"] == expected["total_billed"]
                )
            details.append({
                "circuit": circuit, "seed": seed, "match": match,
                "actual": _k2_fields(actual), "expected": _k2_fields(expected),
            })
    matches = [row["match"] for row in details]
    status = "不通过" if False in matches else "缺数据" if None in matches else "通过"
    return {"verdict": status, "details": details}


def _k2_fields(row):
    return {key: row[key] for key in ("final_set", "total_billed")} if row is not None else None


def check_references(rows, calib):
    details = {}
    for circuit in SPLITS:
        relevant = [
            row.get("reference_check", {}) for name, _, _, row in rows
            if name == circuit and not row.get("source")
        ]
        diffs = [item["max_abs_diff"] for item in relevant if item.get("max_abs_diff") is not None]
        details[SPLITS[circuit][0 if calib else 1]] = {
            "circuit": circuit, "n": len(relevant), "max_abs_diff": max(diffs, default=None),
            "passed": bool(relevant) and all(
                item.get("passed") is True and item.get("max_abs_diff") is not None
                and 0 <= item["max_abs_diff"] <= PD_EMPTY_ATOL for item in relevant
            ),
        }
    return details


def _visible(ratios):
    return {
        "profiled_heads": len(ratios), "unprofiled_heads": max(0, H - len(ratios)),
        "counts": {
            "raw": {
                "positive": sum(ratio > 0 for ratio in ratios),
                "negative": sum(ratio < 0 for ratio in ratios),
            },
            **{
                tier: {
                    "positive": sum(ratio >= g / 2 for ratio in ratios),
                    "negative": sum(ratio <= -g / 2 for ratio in ratios),
                }
                for tier, g in GRIDS.items() if g is not None
            },
        },
    }


def _visibility(runs, gt_history):
    profile = next((row for row in gt_history if row["run_id"] == "single_head_profile_s7"), None)
    ioi = runs / "ioi"
    path = ioi / "reference.json"
    profile_ioi = None
    if path.is_file() and (ioi / "methods.jsonl").is_file():
        ref = read_json(path)
        scan = next(
            (row for row in read_jsonl([ioi / "methods.jsonl"])
             if row["method"] == "scan_topk" and row.get("seed") in (None, 0)),
            None,
        )
        if scan is not None:
            empty = next(item["mean_ld"] for item in scan["query_log"] if not item["heads"])
            delta_g = empty - ref["ld_g"]
            if ref["seed"] != 0 or abs(empty - ref["ld_clean"]) > 1e-5 or abs(delta_g - 1.8813) > 1e-3:
                raise ValueError(f"IOI seed 0 的单头剖面与同份参考量不一致，Δ(G)={delta_g:.8g}。")
            profile_ioi = {
                **_visible([(empty - item["mean_ld"]) / delta_g for item in scan["query_log"] if len(item["heads"]) == 1]),
                "delta_g": delta_g,
            }
    return {
        "gt": _visible([row["delta_ratio"] for row in profile["ranking"]]) if profile is not None else None,
        "ioi": profile_ioi,
    }


def _binary_rate(old, new):
    n = len(old) + sum(row["n_prompt_queries"] for row in new)
    if not n:
        return None
    success = sum(row["success"] for row in old) + sum(row["success"] for row in new)
    p = success / n
    z = 1.959963984540054
    upper = min(1.0, (p + z**2 / (2 * n) + z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / (1 + z**2 / n))
    return {
        "samples": n, "successes": success, "rate": p,
        "wilson_95_upper": upper, "expected_queries_lower": 1 / upper,
        "historical_samples": len(old),
        "budget_exhausted_at_protect": sum(
            bool(item.get("budget_exhausted_at_protect")) for row in new for item in row["judgments"]
        ),
    }


def _predict(descriptions, allowed, calib):
    decisions = {}
    target = CALIB_RUNS if calib else EXPECTED_RUNS
    for label, (circuit, tier) in NOMINAL.items():
        stats = descriptions[circuit, tier]
        n, successes = stats["n"], stats["successes"]
        middle = stats["successful_billed"]["median"]
        status = verdict(label, n, successes, middle, calib=calib) if allowed else "仅描述"
        decisions[label] = {
            "verdict": status, "runs": n, "successes": successes, "median_billed": middle,
            "missing": max(0, target - n), "extra": max(0, n - target),
        }

    inputs = {
        f"{circuit}/{tier}": descriptions[circuit, tier]["n"]
        for circuit in SPLITS for tier in ("raw", "r0.1")
    }
    drops = {
        circuit: descriptions[circuit, "raw"]["successes"] - descriptions[circuit, "r0.1"]["successes"]
        for circuit in SPLITS
        if all(inputs[f"{circuit}/{tier}"] == target for tier in ("raw", "r0.1"))
    }
    status = "仅描述"
    if allowed:
        status = verdict("LG6", target, drops["gt"] - drops["ioi"], calib=calib) if len(drops) == 2 else "缺数据"
    decisions["LG6"] = {"verdict": status, "runs": inputs, "drops": drops}
    return decisions


def analyze(root, runs=RUNS, *, calib=False):
    search_history = _gt_history(runs, "search", pinned=not calib)
    if calib:
        data = {
            (circuit, tier): _new_runs(root, circuit, SPLITS[circuit][0], tier, range(CALIB_RUNS))
            for circuit, tiers in TIERS.items() for tier in tiers
        }
        random = _random_samples(_gt_history(runs, "calib"), 500)
        reruns, a_rows = {}, None  # 校准不读 (a)
    else:
        # (a) 的随机运行只读一次，二元描述、缺项和 IR2 引用用同一批记录。
        a_rows = _a_random_rows(runs)
        data = load_scored_runs(root, runs, gt_history=search_history, a_rows=a_rows)
        random = _random_samples(search_history, 3000)
        reruns = {
            circuit: _new_runs(root, circuit, SPLITS[circuit][1], "raw", (0, 1))
            for circuit in SPLITS
        }
    split_index = 0 if calib else 1
    mechanical_rows = [
        (circuit, SPLITS[circuit][split_index], tier, row)
        for (circuit, tier), rows in data.items() for row in rows
        if row.get("source") != "预注册 (a) 第二部分"  # (a) 的运行由 (a) 自己的 K1 检查
    ] + [
        (circuit, SPLITS[circuit][1], "raw", row)
        for circuit, rows in reruns.items() for row in rows
    ]
    k1 = check_k1(mechanical_rows)
    k2 = {"verdict": "计分模式检查", "details": []} if calib else check_k2(reruns, data)
    ref = check_references(mechanical_rows, calib)
    refs_pass = all(item["passed"] for item in ref.values())
    lg0 = "计分模式检查" if calib else "通过" if refs_pass and k2["verdict"] == "通过" else "不满足"
    descriptions = {key: describe(rows) for key, rows in data.items()}
    # 校准份每档只有 3 个种子，不按 10 个种子的阈值判，只出描述（第二次批准用的补充说明从描述里取数）。
    verdicts = _predict(descriptions, (not calib) and lg0 == "通过" and k1["verdict"] != "不通过", calib)

    verdicts["LG5"]["ioi_ir2"] = _ioi_ir2(runs, calib, a_rows)
    heldout = {}
    for circuit in SPLITS:
        path = root / f"{circuit}_heldout_reeval.jsonl"
        if not calib and path.is_file():
            rows = list(read_jsonl([path]))
            expected = {
                (tier, row["run_id"], frozenset(row["final_set"]))
                for (name, tier), tier_rows in data.items() if name == circuit for row in tier_rows if row["success"]
            }
            completed = {
                (row["tier"], row["run_id"], frozenset(row["heads"])): row["pass_s2c"] is True
                for row in rows
            }
            matched = expected.intersection(completed)
            heldout[circuit] = {
                "n": len(matched), "successes": sum(completed[key] for key in matched),
                "missing": len(expected.difference(completed)), "stale": len(rows) - len(matched),
            }
    new_binary = [row for row in data["gt", "binary"] if not row.get("source")]
    return {
        "mode": "校准" if calib else "计分", "thresholds": THRESHOLDS,
        "LG0": {"verdict": lg0, "reference_checks": ref}, "verdicts": verdicts,
        "K1": k1, "K2": k2, "K3": "见 tests/test_gpt2_ladder.py",
        "descriptions": {f"{circuit}/{tier}": desc for (circuit, tier), desc in descriptions.items()},
        "visibility": _visibility(runs, search_history),
        "gt_binary_rate": _binary_rate(random, [] if calib else new_binary),
        "heldout": heldout, "scored_missing": {} if calib else scored_runs_missing(data),
    }


def _fmt(value):
    if value is None:
        return "缺"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _stats_text(stats):
    return "/".join(_fmt(stats[key]) for key in ("min", "q1", "median", "q3", "max"))


def render(report):
    calib = report["mode"] == "校准"
    target = CALIB_RUNS if calib else EXPECTED_RUNS
    lines = [f"GPT-2 反馈阶梯 · {report['mode']}", "", "机械检查"]
    lines.append(f"LG0 {report['LG0']['verdict']}")
    for split, check in report["LG0"]["reference_checks"].items():
        state = "缺：参考量核对" if not check["n"] else "通过" if check["passed"] else "不通过"
        lines.append(f"  {check['circuit']}/{split} {state}，核对运行 {check['n']}，最大差 {_fmt(check['max_abs_diff'])}")
    k1, k2 = report["K1"], report["K2"]
    lines.append(f"K1 {k1['verdict']}，核对 {k1['checked']} 个运行")
    lines.extend(f"  失败 {item}" for item in k1["failed"])
    lines.append(f"K2 {k2['verdict']}")
    for item in k2["details"]:
        label = f"  {item['circuit']} 种子 {item['seed']}"
        if item["match"] is None:
            missing = "重跑" if item["expected"] is not None else "已有记录"
            lines.append(f"{label} 缺：{missing}")
            continue
        state = "一致" if item["match"] else "不一致"
        actual, old = item["actual"], item["expected"]
        lines.append(
            f"{label} {state}，实际 {actual['final_set']} / {actual['total_billed']} 次，"
            f"已有 {old['final_set']} / {old['total_billed']} 次"
        )
    lines.append(f"K3 {report['K3']}")
    title = "按暂定阈值会怎么判（只作校准参考，不是判定）" if calib else "计分预测"
    lines.extend(["", title])
    for label, item in report["verdicts"].items():
        status = item["verdict"]
        if label == "LG6":
            gaps = [f"{key} 缺 {target - n} 个" for key, n in item["runs"].items() if n < target]
            lines.append(f"LG6 {status}，下降量 {item['drops']}。" + ("缺：" + "、".join(gaps) if gaps else ""))
            continue
        n = item["runs"]
        gap = f"；运行数不足，缺 {item['missing']} 个" if item["missing"] else ""
        lines.append(f"{label} {status}，成功 {item['successes']}/{n}，成功中位 {_fmt(item['median_billed'])}{gap}")
        if label == "LG5":
            ir2 = item["ioi_ir2"]
            lines.append(f"  IOI (a) IR2 {ir2['verdict']}，计费中位 {_fmt(ir2['median_billed'])}")

    lines.extend(["", "各档描述（计费依次列最小值、第一四分位、中位、第三四分位、最大值）"])
    for name, item in report["descriptions"].items():
        if not item["n"]:
            note = "；旧 GT 随机样本见下方" if name == "gt/binary" and calib else ""
            lines.append(f"缺：{name} 的阶梯运行{note}")
            continue
        lines.append(
            f"{name} 成功 {item['successes']}/{item['n']}，删失 {item['censored']}，"
            f"成功计费 {_stats_text(item['successful_billed'])}，删失按 +∞ 中位 {_fmt(item['censored_median_billed'])}，"
            f"首次 O 计费 {_stats_text(item['first_o_billed'])}，重启次数分布 {item['restart_distribution']}"
        )
        for row in item["runs"]:
            lines.append(
                f"  {row['run_id']} {'通过' if row['success'] else '删失'}，计费 {row['total_billed']}，"
                f"首次 O {_fmt(row['first_o_billed'])}，重启 {row['n_restarts']}，"
                f"最终头集 {row['final_set']}，与 G 重合 {_fmt(row['overlap_with_G'])}"
            )
    lines.extend(["", "可见单头数（GT 计分剖面、IOI seed 0 剖面）"])
    for circuit, profile in report["visibility"].items():
        if profile is None:
            lines.append(f"缺：{circuit} 单头剖面")
            continue
        counts = "，".join(f"{tier} 正 {count['positive']} / 负 {count['negative']}" for tier, count in profile["counts"].items())
        lines.append(f"{circuit} 覆盖 {profile['profiled_heads']} 头，缺 {profile['unprofiled_heads']} 头；{counts}；二元无幅度反馈")
    rate = report["gt_binary_rate"]
    if rate is None:
        lines.append("缺：GT 二元样本")
    else:
        lines.append(
            f"GT 二元抽样通过 {rate['successes']}/{rate['samples']}（已有 {rate['historical_samples']} 个），"
            f"通过率 {rate['rate']:.6%}，Wilson 95% 上端 {rate['wilson_95_upper']:.6%}，"
            f"期望查询数下界 {rate['expected_queries_lower']:.6g}，"
            f"保护预算不足 {rate['budget_exhausted_at_protect']} 个"
        )
    if report.get("scored_missing"):
        lines.append("计分运行未齐（留出复评须等齐）：" + "，".join(f"{key} 缺 {count} 个" for key, count in report["scored_missing"].items()))
    for circuit in SPLITS:
        heldout = report["heldout"].get(circuit)
        if heldout is None:
            lines.append(f"缺：{circuit} 留出复评")
        else:
            lines.append(
                f"{circuit} 留出复评通过 {heldout['successes']}/{heldout['n']}，"
                f"待复评 {heldout['missing']} 个，旧或重复记录 {heldout['stale']} 个"
            )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--calib", action="store_true")
    args = parser.parse_args(argv)
    if not args.calib:
        # 计分汇总读的已有记录和判定代码都钉在预注册第七节：读任何输入之前先核对冻结（补充说明第四节）。
        try:
            verify_frozen(PREREG_PATH, required=REQUIRED_FILES)
        except NotFrozenError as exc:
            parser.error(str(exc))
    report = analyze(args.dir, calib=args.calib)
    name = "summary_calib" if args.calib else "summary"
    content = render(report)
    write_atomic(args.dir / f"{name}.txt", content)
    write_atomic(args.dir / f"{name}.json", json_text(report, indent=2))
    print(content, end="")


if __name__ == "__main__":
    main()
