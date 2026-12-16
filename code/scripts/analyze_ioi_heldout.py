"""按 IOI 留出复评预注册 (a) 第三、五节出判定、描述和机械检查。

用法：python scripts/analyze_ioi_heldout.py [--out runs/ioi_heldout]
也可用 --dir 指向冒烟或 K2 预检目录。每个目录写 summary.txt 和 summary.json。
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import median

import numpy as np

from analyze_ioi_step4 import wilson_ci
from run_ioi_heldout import (
    DEFAULT_OUT, MAIN_RUNS, RANDOM_RUNS, SMOKE_BUDGET, SMOKE_RUNS, STEP4_DIR,
    _read_json, _write_json, canonical_heads, read_jsonl, reference_sha256, seed_tag,
)
from wspb.ioi.criterion import STEP4_BUDGET
from wspb.ioi.verdicts import C0_RATIO_MIN

IH1_LIMITS = (24, 16)
IH2_LIMITS = (16, 8)
IR1_LIMITS = ((7, 20), (6, 23))
IR2_LIMITS = ((48, 132), (31, 210))
K2_ATOL = 1e-4
GROUP_SPLIT_S11 = {"median_billed": 104, "median_first_o": 84}
MISSING = "缺数据"
NO_IH0 = "前提不满足，不判"
ESTABLISHED = "成立"
PARTIAL = "部分成立"
NOT_ESTABLISHED = "不成立"
INFINITE = "+∞"
METRICS = ("delta", "corr", "delta_ce")
CRITERIA = ("pass_e", "pass_f", "pass_pr")
CATEGORIES = ("main", "random_s2c", "reference", "desc_fail", "llm")
SPLIT_LABELS = {"H": "H", "Hprime": "H′"}


def check_ih0(ref):
    if ref is None:
        return {"verdict": MISSING, "passed": None}
    ld_empty, delta_g, dce_g = (ref.get(key) for key in ("ld_empty_mean", "delta_g_mean", "dce_g"))
    c0 = delta_g / ld_empty if delta_g is not None and ld_empty is not None and ld_empty > 0 else None
    passed = c0 is not None and c0 >= C0_RATIO_MIN and dce_g is not None and dce_g > 0
    return {"verdict": "满足" if passed else "不满足", "passed": passed, "c0_ratio": c0, "dce_g": dce_g}


def check_ih(ih0, n_pass, n_main, limits):
    if ih0 is False:
        verdict = NO_IH0
    elif ih0 is None or n_main != MAIN_RUNS:
        verdict = MISSING
    elif n_pass >= limits[0]:
        verdict = ESTABLISHED
    elif n_pass >= limits[1]:
        verdict = PARTIAL
    else:
        verdict = NOT_ESTABLISHED
    return {"verdict": verdict, "n_pass": n_pass, "n_main": n_main}


def censored_median(values):
    """None 对应 +∞，偶数样本取排序后居中的两个数的均值。"""
    return median(math.inf if value is None else value for value in values)


def _ir_verdict(value, limits):
    inner, outer = limits
    if inner[0] <= value <= inner[1]:
        return ESTABLISHED
    if outer[0] <= value <= outer[1]:
        return PARTIAL
    return NOT_ESTABLISHED


def check_ir(rows):
    if len(rows) != RANDOM_RUNS:
        return (
            {"verdict": MISSING, "median_draw": None},
            {"verdict": MISSING, "median_billed": None, "median_billed_plus_one": None},
        )
    first_o = censored_median([row["first_o_draw"] for row in rows])
    billed = censored_median([None if row["censored"] else row["total_billed"] for row in rows])
    first_o_infinite = math.isinf(first_o)
    billed_infinite = math.isinf(billed)
    return (
        {"verdict": _ir_verdict(first_o, IR1_LIMITS),
         "median_draw": INFINITE if first_o_infinite else first_o,
         "median_is_infinite": first_o_infinite},
        {"verdict": _ir_verdict(billed, IR2_LIMITS),
         "median_billed": INFINITE if billed_infinite else billed,
         "median_billed_plus_one": INFINITE if billed_infinite else billed + 1,
         "median_is_infinite": billed_infinite},
    )


def _billing_trace_matches(row):
    cumulative = 0
    first_o_draw = first_o_billed = None
    for index, draw in enumerate(row["draws"], 1):
        passed_ef = draw["pass_e"] and draw["pass_f"]
        checked_protect = draw["pass_pr"] is not None
        refused = draw.get("budget_exhausted_at_protect", False)
        last_draw = index == len(row["draws"])
        if (
            refused != (last_draw and row["protect_refused_at_budget"])
            or checked_protect != (passed_ef and not refused)
            or draw["pass_o"] != draw["pass_e"]
            or draw["pass_s2c"] != (passed_ef and draw["pass_pr"] is True)
            or (draw["pass_s2c"] and not last_draw)
        ):
            return False
        cumulative += 1
        if draw["pass_o"] and first_o_draw is None:
            first_o_draw, first_o_billed = index, cumulative
        cumulative += int(checked_protect)
        if draw["total_billed"] != cumulative or draw["prompt_query"] != index:
            return False
    return (
        cumulative == row["total_billed"]
        and first_o_draw == row["first_o_draw"] and first_o_billed == row["first_o_billed"]
    )


def check_k1(rows):
    failed = []
    for row in rows:
        prompt = row["n_prompt_queries"]
        protect = row["n_protect_queries"]
        total = row["total_billed"]
        ef_pass = row["n_ef_pass"]
        refused = row["protect_refused_at_budget"]
        budget = row.get("budget", STEP4_BUDGET)
        draws = row["draws"]
        last = draws[-1] if draws else {}
        if not (
            total == prompt + protect
            and len(draws) == prompt == row["n_draws"]
            and protect == sum(draw["pass_pr"] is not None for draw in draws)
            and ef_pass == sum(draw["pass_e"] and draw["pass_f"] for draw in draws)
            and protect == ef_pass - int(refused)
            and 0 <= total <= min(budget, STEP4_BUDGET)
            and row["success"] == bool(last.get("pass_s2c"))
            and (row["censored"] == (not row["success"]))
            and (row["success"] or total == budget)
            and (not refused or (
                total == budget and last.get("pass_e") and last.get("pass_f")
                and last.get("budget_exhausted_at_protect") is True
                and last.get("pass_pr") is None and row["censored"]
            ))
            and _billing_trace_matches(row)
        ):
            failed.append(row["run_id"])
    status = "未通过" if failed else "通过" if rows else MISSING
    return {"verdict": status, "n_checked": len(rows), "failures": failed}


def _stage4_judgment(run):
    heads = canonical_heads(run["final_set"])
    matching = [row for row in run["judgments"] if canonical_heads(row["heads"]) == heads]
    return next((row for row in matching if row["pass_s2c"]), matching[-1] if matching else {})


def check_k2(main, reeval_by_key, part3):
    successes = [row for row in part3 if row["success"]]
    original = {row["run_id"]: row for row in successes}
    main_ids = {row["run_id"] for row in main}
    max_diffs = dict.fromkeys(METRICS, None)
    failed = []
    if len(original) != len(successes) or len(main_ids) != len(main):
        failed.append("主对象或第四步成功记录含重复运行 id")
    if max(len(original), len(main_ids)) > MAIN_RUNS:
        failed.append(f"主对象或第四步成功记录超过 {MAIN_RUNS} 个运行")
    if len(original) == MAIN_RUNS and len(main_ids) == MAIN_RUNS and original.keys() != main_ids:
        failed.append("主对象运行 id 与第四步成功记录不一致")
    n_checked = 0
    for obj in main:
        current = reeval_by_key.get(obj["set_key"])
        previous = original.get(obj["run_id"])
        if current is None or previous is None:
            continue
        n_checked += 1
        expected = _stage4_judgment(previous)
        run_fails = current.get("pass_s2c") is not expected.get("pass_s2c")
        run_fails |= canonical_heads(previous["final_set"]) != current["heads"]
        for metric in METRICS:
            a, b = current.get(metric), expected.get(metric)
            if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
                run_fails = True
                continue
            diff = abs(a - b)
            max_diffs[metric] = diff if max_diffs[metric] is None else max(diff, max_diffs[metric])
            run_fails |= diff > K2_ATOL
        if run_fails:
            failed.append(obj["run_id"])
    complete = n_checked == len(main_ids) == len(original) == MAIN_RUNS
    status = "未通过" if failed else "通过" if complete else MISSING
    return {"verdict": status, "n_checked": n_checked, "max_abs_diff": max_diffs, "failures": failed}


def _optional_json(path):
    return _read_json(path) if path.is_file() else None


def _index_rows(rows, field, label):
    index = {}
    for row in rows:
        key = row[field]
        if key in index:
            raise ValueError(f"{label} 有重复的 {field} {key!r}。")
        index[key] = row
    return index


def _verify_reeval_references(reeval, refs):
    hashes = {}
    for split, rows in reeval.items():
        for row in rows.values():
            if row["split"] != split:
                raise ValueError(f"{split} 复评分片里混入了 {row['split']} 的记录。")
            expected_splits = {split, "seed200"}
            row_hashes = row["reference_sha256"]
            if row_hashes.keys() != expected_splits:
                raise ValueError(f"{split} 复评记录的参考量哈希缺少对应的数据份。")
            for ref_split, digest in row_hashes.items():
                if hashes.setdefault(ref_split, digest) != digest:
                    raise ValueError(f"结果混用了 {ref_split} 的不同参考量。")
    for split, ref in refs.items():
        if ref is not None and split in hashes and hashes[split] != reference_sha256(ref):
            raise ValueError(f"{split} 复评记录与当前 prepare 参考量不一致。")


def _tally(rows):
    return {
        "n": len(rows), "n_s2c": sum(row["pass_s2c"] is True for row in rows),
        "failures": {field: sum(row[field] is False for row in rows) for field in CRITERIA},
    }


def _counts_by_object(objects):
    return {
        "distinct_sets": _tally(list({row["set_key"]: row for row in objects}.values())),
        "categories": {
            category: {
                **_tally([row for row in objects if row["category"] == category]),
                "distinct_sets": _tally(list({
                    row["set_key"]: row for row in objects if row["category"] == category
                }.values())),
            }
            for category in CATEGORIES
        },
    }


def _reeval_description(objects, rows_by_key, ref):
    results = []
    for obj in objects:
        row = rows_by_key.get(obj["set_key"])
        if row is None:
            continue
        if obj["id"] not in row["objects"] or row["heads"] != obj["heads"]:
            raise ValueError(f"复评行与对象清单中的 {obj['id']} 不一致。")
        fields = (*METRICS, "delta_ratio", "delta_ce_ratio", *CRITERIA, "pass_o", "pass_s2c")
        result = {**obj, **{field: row[field] for field in fields}}
        if "seed200_thresholds" in row:
            result["seed200_thresholds"] = row["seed200_thresholds"]
        results.append(result)
    sensitivity = [
        {**row, **row["seed200_thresholds"]} for row in results if "seed200_thresholds" in row
    ]
    loo = (ref or {}).get("loo_subsets") or [
        {"dropped_head": row["dropped_head"], "corr": row["corr"]}
        for row in results if "dropped_head" in row
    ]
    r_star = (ref or {}).get("r_star")
    return {
        **_counts_by_object(results), "objects": results, "n_expected_objects": len(objects),
        "n_reevaluated_sets": len(rows_by_key),
        "loo_subsets": loo, "r_star": r_star,
        "r_star_dropped_heads": [
            row["dropped_head"] for row in loo if r_star is not None and row["corr"] == r_star
        ],
        "seed200_sensitivity": _counts_by_object(sensitivity) if sensitivity else None,
    }


def _random_description(rows):
    if not rows:
        return None
    billed = [row["total_billed"] for row in rows]
    draws = sum(row["n_draws"] for row in rows)
    successes = sum(row["success"] for row in rows)
    return {
        "n_runs": len(rows), "n_success": successes,
        "n_censored": sum(row["censored"] for row in rows), "n_draws": draws,
        "billed_quartiles": np.quantile(billed, [0.25, 0.5, 0.75]).tolist(),
        "max_billed": max(billed),
        "s2c_rate": successes / draws if draws else None, "wilson_95": wilson_ci(successes, draws),
    }


def _runtime_sources(refs, reeval, random, manifest):
    metadata = {}

    def record(group, rows):
        unique = []
        for row in rows:
            if row and row not in unique:
                unique.append(row)
        if unique:
            metadata[group] = unique

    for split, ref in refs.items():
        if ref is not None:
            record(f"prepare_{split}", [{
                field: ref.get(field) for field in (
                    "repo", "revision", "device", "torch_version",
                    "transformers_version", "torch_num_threads", "git",
                )
            }])
    for split, rows in reeval.items():
        record(f"reeval_{split}", (row.get("metadata") for row in rows.values()))
    record("random", (row.get("metadata") for row in random))
    if manifest is not None:
        record("objects", [manifest.get("metadata")])
    return metadata


def analyze(out):
    refs = {split: _optional_json(out / f"prepare_{split}.json") for split in SPLIT_LABELS}
    manifest = _optional_json(out / "objects.json")
    objects = (manifest or {}).get("objects", [])
    _index_rows(objects, "id", "对象清单")
    reeval = {
        split: _index_rows(
            read_jsonl(sorted(out.glob(f"reeval_{split}_shard_*_of_*.jsonl"))), "set_key", split,
        )
        for split in (*SPLIT_LABELS, "seed200")
    }
    _verify_reeval_references(reeval, refs)
    random = read_jsonl(sorted(out.glob("random_shard_*_of_*.jsonl")))
    formal = [row for row in random if row["seed_tag"].startswith("ioi_random_search:step4:")]
    smoke = [row for row in random if row["seed_tag"].startswith("ioi_random_search:smoke:")]
    if len(formal) + len(smoke) != len(random) or (formal and smoke):
        raise ValueError("随机结果含未知或混用的种子键。")
    for group, is_smoke, count, budget in (
        (formal, False, RANDOM_RUNS, STEP4_BUDGET), (smoke, True, SMOKE_RUNS, SMOKE_BUDGET),
    ):
        _index_rows(group, "run_id", "随机搜索")
        _index_rows(group, "seed", "随机搜索")
        for row in group:
            seed = row["seed"]
            if (
                type(seed) is not int or not 0 <= seed < count
                or row["run_id"] != f"random_seed{seed}"
                or row["seed_tag"] != seed_tag(seed, smoke=is_smoke)
                or row["budget"] != budget
            ):
                raise ValueError(f"随机搜索记录 {row['run_id']} 的种子、键或预算不符。")

    ih0 = {split: check_ih0(ref) for split, ref in refs.items()}
    described = {
        split: _reeval_description(objects, reeval[split], refs[split]) for split in SPLIT_LABELS
    }
    verdicts = {"IH0": ih0}
    for split, key, limits in (("H", "IH1", IH1_LIMITS), ("Hprime", "IH2", IH2_LIMITS)):
        counts = described[split]["categories"]["main"]
        verdicts[key] = check_ih(ih0[split]["passed"], counts["n_s2c"], counts["n"], limits)
    verdicts["IR1"], verdicts["IR2"] = check_ir(formal)
    old_paths = [STEP4_DIR / f"part3_shard_{index}_of_8.jsonl" for index in range(8)]
    old = read_jsonl(path for path in old_paths if path.is_file()) if reeval["seed200"] else []
    mechanical = {
        "K1": check_k1(random),
        "K2": check_k2([row for row in objects if row["category"] == "main"], reeval["seed200"], old),
    }
    # K1、K2 都必须实际「通过」才算有效：缺数据（例如 K2 的 seed 200 复评没在本目录跑）也不对外标有效。
    valid = all(result["verdict"] == "通过" for result in mechanical.values())
    if not valid and verdicts["IR2"]["verdict"] != MISSING:
        # (c) 只读这两个字段；无效的计算结果仍保留给本报告打印。
        verdicts["IR2"] = {
            "verdict": MISSING, "median_billed": None, "median_billed_plus_one": None,
            "invalid_result": verdicts["IR2"],
        }
    return {
        "verdicts": verdicts, "verdicts_valid": valid, "mechanical_checks": mechanical,
        "descriptions": {
            "reeval": described, "random": _random_description(formal),
            "smoke": _random_description(smoke), "group_split_s11": GROUP_SPLIT_S11,
        },
        "metadata": _runtime_sources(refs, reeval, random, manifest),
    }


def _number(value):
    if value is None:
        return "缺"
    if value == math.inf or value == INFINITE:
        return INFINITE
    return f"{value:.8g}"


def _pass(value):
    return "过" if value is True else "不过" if value is False else "缺"


def _tally_text(counts):
    e, f, pr = (counts["failures"][field] for field in CRITERIA)
    return f"S2C {counts['n_s2c']}/{counts['n']}，E 未过 {e}，F 未过 {f}，Pr 未过 {pr}"


def format_report(summary):
    invalid = not summary["verdicts_valid"]
    validity = "（无效）" if invalid else ""
    lines = ["机械检查不过：代码错，修好重跑后再报"] if invalid else []
    lines += ["IOI 留出复评与真随机搜索", "", "机械检查"]
    for code, check in summary["mechanical_checks"].items():
        status = check["verdict"]
        if status == MISSING:
            missing = "随机搜索运行" if code == "K1" else f"seed 200 主对象复评或第四步记录（已比 {check['n_checked']}/{MAIN_RUNS}）"
            lines.append(f"{code} 缺：{missing}")
            continue
        line = f"{code} {status}，已查 {check['n_checked']} 项"
        if code == "K2":
            line += "，最大绝对差 " + "，".join(
                f"{name}={_number(diff)}" for name, diff in check["max_abs_diff"].items()
            )
        lines.append(line)
        if check["failures"]:
            lines.append("  未通过 " + "、".join(check["failures"]))

    verdicts = summary["verdicts"]
    descriptions = summary["descriptions"]
    lines += ["", "留出复评"]
    for split, label in SPLIT_LABELS.items():
        ih0 = verdicts["IH0"][split]
        if ih0["passed"] is None:
            lines.append(f"IH0 {label} 缺：prepare_{split}.json")
        else:
            lines.append(
                f"IH0 {label} {ih0['verdict']}{validity}，C0={_number(ih0['c0_ratio'])}，"
                f"ΔCE(G)={_number(ih0['dce_g'])}"
            )
        key = "IH1" if split == "H" else "IH2"
        ih = verdicts[key]
        lines.append(f"{key} {label} {ih['verdict']}{validity}，主对象通过 {ih['n_pass']}/{ih['n_main']}（预期 {MAIN_RUNS} 个）")
        desc = descriptions["reeval"][split]
        if not desc["objects"]:
            lines.append(f"{label} 缺：对象清单或复评记录")
        elif len(desc["objects"]) != desc["n_expected_objects"]:
            lines.append(f"{label} 缺：部分复评记录（已读 {len(desc['objects'])}/{desc['n_expected_objects']} 个对象）")
        if desc["objects"]:
            lines.append(f"{label} 不同头集 {_tally_text(desc['distinct_sets'])}")
            for category, counts in desc["categories"].items():
                lines.append(f"  {category} {_tally_text(counts)}，不同头集 {_tally_text(counts['distinct_sets'])}")
            for row in desc["objects"]:
                flags = ", ".join(f"{field.removeprefix('pass_').upper()}={_pass(row[field])}" for field in CRITERIA)
                alt = row.get("seed200_thresholds")
                sensitivity = "" if alt is None else (
                    "，seed 200 门槛 "
                    + ", ".join(f"{field.removeprefix('pass_').upper()}={_pass(alt[field])}" for field in (*CRITERIA, "pass_s2c"))
                )
                lines.append(f"  {row['id']} [{row['set_key']}] {flags}，S2C={_pass(row['pass_s2c'])}{sensitivity}")
            alternate = desc["seed200_sensitivity"]
            if alternate is not None:
                lines.append(f"{label} seed 200 门槛，不同头集 {_tally_text(alternate['distinct_sets'])}")
                for category, counts in alternate["categories"].items():
                    lines.append(f"  {category} {_tally_text(counts)}")
            else:
                lines.append(f"{label} 缺：用 seed 200 门槛的敏感性结果")
        if desc["loo_subsets"]:
            lines.append(f"{label} G 去一子集的 corr")
            lines += [
                f"  去 {row['dropped_head']}，corr={_number(row['corr'])}" for row in desc["loo_subsets"]
            ]
            dropped = "、".join(desc["r_star_dropped_heads"]) or "缺"
            lines.append(f"  r*={_number(desc['r_star'])}，取到的去一头 {dropped}")

    lines += ["", "随机搜索"]
    random = descriptions["random"]
    n_runs = random["n_runs"] if random else 0
    if n_runs != RANDOM_RUNS:
        lines.append(f"缺：正式随机搜索运行（已读 {n_runs}/{RANDOM_RUNS}）")
    ir1, ir2 = verdicts["IR1"], verdicts["IR2"]
    ir2 = ir2.get("invalid_result", ir2)
    base = descriptions["group_split_s11"]
    lines.append(
        f"IR1 {ir1['verdict']}{validity}，O 首次达标抽数中位={_number(ir1['median_draw'])}，"
        f"group_split s=11 为 {base['median_first_o']} 次"
    )
    lines.append(
        f"IR2 {ir2['verdict']}{validity}，S2C 计费中位={_number(ir2['median_billed'])}，"
        f"计费 + 1 中位={_number(ir2['median_billed_plus_one'])}，"
        f"group_split s=11 为 {base['median_billed']} 次"
    )
    for label, data in (("正式", random), ("冒烟", descriptions["smoke"])):
        if data is None:
            continue
        quartiles = " / ".join(map(_number, data["billed_quartiles"]))
        lo, hi = map(_number, data["wilson_95"])
        lines.append(
            f"{label} {data['n_runs']} 个运行，右删失 {data['n_censored']} 个，"
            f"实付计费四分位 {quartiles}，最大 {data['max_billed']}。"
        )
        lines.append(
            f"  S2C 每抽通过率 {data['n_success']}/{data['n_draws']} = {_number(data['s2c_rate'])}，"
            f"Wilson 95% [{lo}, {hi}]"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", "--dir", type=Path, default=DEFAULT_OUT, help="读取结果与写出汇总的目录")
    args = parser.parse_args(argv)
    try:
        summary = analyze(args.out)
    except (KeyError, ValueError) as exc:
        error = f"结果文件校验不过：{exc}"
        # 汇总失败时撤下旧的有效 IR2，避免 (c) 继续引用上一次的结果。
        _write_json(args.out / "summary.json", {
            "verdicts": {"IR2": {"verdict": MISSING, "median_billed": None}},
            "verdicts_valid": False, "error": error,
        })
        (args.out / "summary.txt").write_text(error + "\n", encoding="utf-8")
        parser.error(error)
    _write_json(args.out / "summary.json", summary)
    report = format_report(summary)
    (args.out / "summary.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
