"""汇总完整的 greater-than 实验分片及计费，输出描述性统计。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from analyze_ioi_step4 import wilson_ci
from run_gt_formal import RUN_ROOT, SPLIT_RANGES, read_completed_part
from wspb.greater_than import REFERENCE_SET, head_str


def _fmt(value: float | int | None) -> str:
    return "—" if value is None else f"{value:.6g}"


def _passed(value: bool | None) -> str:
    if value is None:
        return "—"
    return "过" if value else "不过"


def _method_title(row: dict[str, Any]) -> str:
    method = row["method"]
    if method == "group_split":
        return f"group_split s={row['s']}"
    if method == "literature":
        return "literature 重排" if row.get("seed") is not None else "literature 原编号"
    return method


def _groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[_method_title(row)].append(row)
    return dict(sorted(grouped.items()))


def _reference_lines(part: str, ref: dict[str, Any], rows: list[dict[str, Any]]) -> list[str]:
    start, stop = ref["protect_range"]
    config = ref["run_config"]
    reduced = "是" if config["reduced_calib"] else "否"
    dce_positive = ref.get("delta_ce_g_positive", ref["dce_g"] > 0)
    return [
        f"run_config  part={config['part']}  减量={reduced}  分片大小={config['shard_sizes']}  "
        f"排程 sha256={config['schedule_sha256']}",
        f"greater-than {part} | {ref['split']} N={ref['n_prompts']} | WikiText-2 [{start}, {stop})",
        f"GPT-2 revision {ref['revision']}",
        f"PD(∅) 均值 {_fmt(ref['pd_empty_mean'])}  Δ(G) {_fmt(ref['delta_g_mean'])}  "
        f"Δ* {_fmt(ref['delta_star'])}  r* {_fmt(ref['r_star'])}",
        f"ΔCE(G) {_fmt(ref['dce_g'])} nats  保护阈值 {_fmt(ref['dce_threshold'])} nats  "
        f"干净 CE {_fmt(ref['ce_clean'])} nats  C0 {_fmt(ref['c0'])}",
        f"前提 ΔCE(G) > 0：{'成立' if dce_positive else '不成立'}",
        f"前向（参考量及各结果行所记，整份数据一次）  "
        f"提示 {ref['prompt_forwards'] + sum(r['prompt_forwards'] for r in rows)}"
        f"  01 均值 {ref['mean_forwards'] + sum(r['mean_forwards'] for r in rows)}"
        f"  保护 {ref['protect_forwards'] + sum(r['protect_forwards'] for r in rows)}",
        "",
        "G 去一",
        "去掉的头  Δ  Δ/δ_G  corr",
        *[
            f"{row['dropped']}  {_fmt(row['delta'])}  {_fmt(row['delta_ratio'])}  {_fmt(row['corr'])}"
            for row in ref["loo"]
        ],
    ]


def _profile_lines(profile: dict[str, Any]) -> list[str]:
    ranking = profile["ranking"]
    top7 = profile["top7"]
    return [
        "", "单头剖面前 15 名",
        f"实测前向  提示 {profile['prompt_forwards']}  01 均值 {profile['mean_forwards']}  "
        f"保护 {profile['protect_forwards']}",
        "排名  头  Δ  Δ/δ_G  属于 G",
        *[
            f"{row['rank']:2d}  {row['head']:>4}  {_fmt(row['delta'])}  "
            f"{_fmt(row['delta_ratio'])}  {'是' if row['in_g'] else '否'}"
            for row in ranking[:15]
        ],
        "G 排名  " + "，".join(f"{row['head']} 第 {row['rank']} 名" for row in ranking if row["in_g"]),
        f"前 7 名联合  {' '.join(top7['heads'])}  Δ/δ_G {_fmt(top7['delta_ratio'])}"
        f"  corr {_fmt(top7['corr'])}  ΔCE {_fmt(top7['delta_ce'])}"
        f"  E {_passed(top7['pass_e'])}  F {_passed(top7['pass_f'])}"
        f"  Pr {_passed(top7['pass_pr'])}  S2C {_passed(top7['pass_s2c'])}",
    ]


def _median(values: list[int]) -> str:
    return _fmt(median(values)) if values else "—"


def _median_range(values: list[int]) -> str:
    return f"{_median(values)}（{min(values)}–{max(values)}）" if values else "—"


def _method_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "", "方法计费",
        "方法 | 运行数 | S2C 成功数 | 成功总计费中位（最小–最大） | "
        "成功提示/保护中位 | 全部总计费中位 | O 首次达标中位（有达标者） | "
        "I4-4 型额外计费中位（最小–最大）［运行数］",
    ]
    for method, entries in _groups(rows).items():
        success = [row for row in entries if row["success"]]
        totals = [row["total_billed"] for row in success]
        o_queries = [row["first_o_query"] for row in entries if row["first_o_query"] is not None]
        extra = [row["total_billed"] - row["first_o_query"] for row in success
                 if row["first_o_query"] is not None]
        prompt = _median([row["n_prompt_queries"] for row in success])
        protect = _median([row["n_protect_queries"] for row in success])
        overall = _median([row["total_billed"] for row in entries])
        lines.append(
            f"{method} | {len(entries)} | {len(success)} | {_median_range(totals)} | "
            f"{prompt}/{protect} | {overall} | {_median(o_queries)}（{len(o_queries)}）"
            f" | {_median_range(extra)}［{len(extra)}］"
        )
    return lines


def _quantiles(values: list[float]) -> str:
    if not values:
        return "—"
    return " / ".join(_fmt(float(value)) for value in np.percentile(values, [5, 50, 95, 99, 100]))


def _random_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["", "随机 7 头集合", "标准  通过数/样本数  通过率（Wilson 95%）  1/通过率"]
    size = len(rows)
    counts = {
        "O": sum(row["final_judgment"]["pass_o"] for row in rows),
        "E&F": sum(row["final_judgment"]["pass_e"] and row["final_judgment"]["pass_f"] for row in rows),
        "S2C": sum(row["success"] for row in rows),
    }
    for label, count in counts.items():
        lower, upper = wilson_ci(count, size)
        reciprocal = _fmt(size / count) if count else "∞"
        lines.append(f"{label}  {count}/{size}  {count/size:.3%}（{lower:.3%}–{upper:.3%}）  {reciprocal}")
    ratios = [row["delta_ratio"] for row in rows if row["delta_ratio"] is not None]
    lines.append(f"Δ/δ_G 分位（5/50/95/99/max）  {_quantiles(ratios)}")
    dces = [
        row.get("sample_only_delta_ce", row["final_judgment"]["delta_ce"])
        for row in rows if row["in_protect_sample"]
    ]
    if dces:
        lines.append(
            f"ΔCE 抽样 n={len(dces)}（nats）  均值 {_fmt(float(np.mean(dces)))}"
            f"  标准差 {_fmt(float(np.std(dces)))}  最小 {_fmt(min(dces))}"
            f"  分位（5/50/95/99/max） {_quantiles(dces)}"
        )
    else:
        lines.append("ΔCE 抽样 n=0  无")
    return lines


def _extra_method_lines(rows: list[dict[str, Any]], profile: dict[str, Any]) -> list[str]:
    lines = [
        "", "文献编号与层先验逐次结果",
        "运行  S2C  Δ/δ_G  总计费（提示+保护）  O 首次达标  最终真实头集",
    ]
    priors = sorted(
        (row for row in rows if row["method"] in ("literature", "layer_prior")),
        key=lambda row: (row["method"], -1 if row["seed"] is None else row["seed"]),
    )
    for row in priors:
        lines.append(
            f"{row['run_id']}  {_passed(row['success'])}  {_fmt(row['delta_ratio'])}"
            f"  {row['total_billed']}（{row['n_prompt_queries']}+{row['n_protect_queries']}）"
            f"  {_fmt(row['first_o_query'])}  {' '.join(row['final_set'])}"
        )
    whitebox = next(row for row in rows if row["method"] == "whitebox_attr")
    profile_forwards = whitebox.get("profile_prompt_forwards", profile["prompt_forwards"])
    protect_label = "保护请求" if "profile_prompt_forwards" in whitebox else "保护前向（缓存未命中）"
    lines.extend([
        "", "whitebox_attr",
        f"本地修补前向  提示 {whitebox['local_prompt_forwards']}  01 均值 {whitebox['local_mean_forwards']}"
        f"  {protect_label} {whitebox['local_protect_forwards']}  单头剖面提示前向 {profile_forwards}"
        f"  替换尝试 {len(whitebox['local_steps'])}"
        f"  S2C {_passed(whitebox['local_success'])}",
        f"归因候选 Δ/δ_G {_fmt(whitebox['initial']['delta_ratio'])}"
        f"  修补后 {_fmt(whitebox['local_final']['delta_ratio'])}"
        f"  最终 {' '.join(whitebox['final_set'])}",
        f"最终核验 S2C {_passed(whitebox['success'])}  "
        f"计费 {whitebox['total_billed']}（{whitebox['n_prompt_queries']}+{whitebox['n_protect_queries']}）",
    ])
    return lines


def _heldout_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["", "留出复评按来源汇总", "来源 / 方法  S2C 通过数/头集数"]
    for search_success, label in [(True, "搜索成功的最终头集"), (False, "搜索失败的最终头集")]:
        final_sets = [row for row in rows if row.get("search_success") is search_success]
        lines.append(f"{label}  {sum(row['pass_s2c'] for row in final_sets)}/{len(final_sets)}")
        for method, entries in _groups(final_sets).items():
            lines.append(f"  {method}  {sum(row['pass_s2c'] for row in entries)}/{len(entries)}")
    references = [row for row in rows if row["method"] == "reference"]
    lines.append("参照组")
    for prefix, label in [("reference_G", "G"), ("reference_empty", "∅"),
                          ("reference_drop_", "G 去一子集"), ("feasibility_profile_top7", "可行性前 7 名")]:
        entries = [row for row in references if row["run_id"].startswith(prefix)]
        lines.append(f"  {label}  {sum(row['pass_s2c'] for row in entries)}/{len(entries)}")
    lines.extend(["", "逐头集留出结果", "运行  Δ  Δ/δ_G  corr  ΔCE  E/F/Pr/S2C  最终真实头集"])
    for row in rows:
        flags = "/".join(_passed(row[key]) for key in ("pass_e", "pass_f", "pass_pr", "pass_s2c"))
        lines.append(
            f"{row['run_id']}  {_fmt(row['delta'])}  {_fmt(row['delta_ratio'])}  "
            f"{_fmt(row['corr'])}  {_fmt(row['delta_ce'])}  {flags}  "
            f"{' '.join(row['heads']) or '∅'}"
        )
    return lines


# 预注册判定：照 prereg/2026-12-05_gt_formal.md 第三节，冻结前写好，跑完照数机械打印。
PREREG_TITLE = "预注册判定（prereg/2026-12-05_gt_formal.md 第三节）"
G_REAL = frozenset(head_str(head) for head in REFERENCE_SET)
# G6 的分母只含这些方法里搜索成功的最终头集；literature 只算原编号那一次。
G6_METHODS = ("group_split", "layer_prior", "scan_topk", "scan_greedy", "literature", "whitebox_attr")


def g0_holds(reference: dict[str, Any]) -> bool:
    # G 按定义满足 (E)(F)：比值 1 ≥ 0.9，corr(δ(G), δ(G)) = 1 ≥ r*；ΔCE(G) > 0 时 (Pr) 也成立。
    return reference["c0"] >= 0.3 and reference["dce_g"] > 0


def _g0_line(reference: dict[str, Any], label: str = "") -> str:
    return (f"G0{label}  C0 {_fmt(reference['c0'])}（需 ≥ 0.3）  ΔCE(G) {_fmt(reference['dce_g'])}"
            f"（需 > 0）  → {'成立' if g0_holds(reference) else '不成立'}")


def _successes(rows) -> list[dict[str, Any]]:
    return [row for row in rows if row["success"]]


def _search_verdicts(reference: dict[str, Any], rows: list[dict[str, Any]]) -> list[str]:
    lines = ["", PREREG_TITLE, _g0_line(reference)]
    if not g0_holds(reference):
        return lines + ["G0 不成立：G1–G5 不判定，只报上面的描述。"]

    random_rows = [row for row in rows if row["method"] == "random"]
    n1 = len(_successes(random_rows))
    g1 = "成立" if n1 <= 3 else "部分成立" if n1 <= 30 else "不成立"

    group = [row for row in rows if row["method"] == "group_split" and row["s"] in (14, 28)]
    totals2 = [row["total_billed"] for row in _successes(group)]
    m2 = median(totals2) if totals2 else None
    if len(totals2) >= 14 and m2 <= 150:
        g2 = "成立"
    elif 8 <= len(totals2) <= 13 or (len(totals2) >= 14 and m2 <= 400):
        g2 = "部分成立"
    else:
        g2 = "不成立"

    literature = [row for row in rows if row["method"] == "literature" and row.get("seed") is not None]
    n3 = len(_successes(literature))
    g3 = "成立" if n3 <= 1 else "部分成立" if n3 <= 3 else "不成立"

    prior = [row for row in rows if row["method"] == "layer_prior"]
    totals4 = [row["total_billed"] for row in _successes(prior)]
    s14 = [row["total_billed"] for row in _successes(
        row for row in rows if row["method"] == "group_split" and row["s"] == 14)]
    m4 = median(totals4) if totals4 else None
    m14 = median(s14) if s14 else None
    if len(totals4) < 8:
        g4 = "不成立"
    elif m14 is None:
        g4 = "未定"
    else:
        # 比值 m4/m14 和 0.8、1.0 比，交叉相乘免得浮点误差（中位数只会是整数或 .5）。
        g4 = "成立" if 5 * m4 <= 4 * m14 else "部分成立" if m4 <= m14 else "不成立"
    ratio = m4 / m14 if m4 is not None and m14 else None

    extra = [row["total_billed"] - row["first_o_query"] for row in _successes(group + prior)
             if row["first_o_query"] is not None]
    m5 = median(extra) if extra else None
    g5 = "未定" if m5 is None else "成立" if m5 <= 2 else "部分成立" if m5 < 20 else "不成立"

    return lines + [
        f"G1  随机 7 头集合 S2C 通过 {n1}/{len(random_rows)}（预注册 3000 个）  → {g1}",
        f"G2  group_split s∈{{14,28}} 成功 {len(totals2)}/{len(group)}（预注册 20 个）"
        f"  成功计费中位 {_fmt(m2)}  → {g2}",
        f"G3  literature 重排 成功 {n3}/{len(literature)}（预注册 10 个）  → {g3}",
        f"G4  layer_prior 成功 {len(totals4)}/{len(prior)}（预注册 10 个）  成功计费中位 {_fmt(m4)}"
        f"  s=14 成功中位 {_fmt(m14)}  比值 {_fmt(ratio)}  → {g4}",
        f"G5  s∈{{14,28}} 与 layer_prior 成功运行的「计费 − O 首次达标序号」中位 {_fmt(m5)}"
        f"［{len(extra)} 个运行］  → {g5}",
    ]


def _heldout_verdicts(rows: list[dict[str, Any]], search_reference: dict[str, Any] | None) -> list[str]:
    lines = ["", PREREG_TITLE]
    if search_reference is None:
        lines.append("G0（search 份）  缺 search 份参考量，未核对；G0 不成立时 G6 作废")
    else:
        lines.append(_g0_line(search_reference, "（search 份）"))
        if not g0_holds(search_reference):
            return lines + ["G0 不成立：G6 不判定，只报上面的描述。"]
    found = [
        row for row in rows
        if row.get("search_success") is True and row["method"] in G6_METHODS
        and not (row["method"] == "literature" and row.get("seed") is not None)
    ]
    n, k = len(found), sum(bool(row["pass_s2c"]) for row in found)
    # 比例和 80%、50% 比，用整数比较。
    g6 = "未定" if n == 0 else "成立" if 5 * k >= 4 * n else "部分成立" if 2 * k >= n else "不成立"
    equal = [row for row in found if frozenset(row["heads"]) == G_REAL]
    other = [row for row in found if frozenset(row["heads"]) != G_REAL]
    share = f"{k / n:.1%}" if n else "—"
    return lines + [
        f"G6  搜索成功的最终头集在 query 份 S2C 通过 {k}/{n}（{share}）  → {g6}",
        f"    其中 最终头集 = G：{sum(bool(r['pass_s2c']) for r in equal)}/{len(equal)}"
        f"；≠ G：{sum(bool(r['pass_s2c']) for r in other)}/{len(other)}",
    ]


def format_report(
    part: str, reference: dict[str, Any], rows: list[dict[str, Any]],
    search_reference: dict[str, Any] | None = None,
) -> str:
    lines = _reference_lines(part, reference, rows)
    if part == "heldout":
        lines += _heldout_lines(rows) + _heldout_verdicts(rows, search_reference)
        return "\n".join(lines) + "\n"
    profile = next(row for row in rows if row["method"] == "single_head_profile")
    method_rows = [row for row in rows if row["method"] != "single_head_profile"]
    random_rows = [row for row in method_rows if row["method"] == "random"]
    lines += _profile_lines(profile)
    lines += _method_lines(method_rows)
    lines += _random_lines(random_rows)
    lines += _extra_method_lines(method_rows, profile)
    if part == "search":
        lines += _search_verdicts(reference, method_rows)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=SPLIT_RANGES, required=True)
    args = parser.parse_args(argv)
    out_dir: Path = RUN_ROOT / args.part
    reference, rows = read_completed_part(out_dir, args.part)
    search_reference = None
    search_reference_path = RUN_ROOT / "search" / "reference.json"
    if args.part == "heldout" and search_reference_path.exists():
        search_reference = json.loads(search_reference_path.read_text(encoding="utf-8"))
    summary = format_report(args.part, reference, rows, search_reference)
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
