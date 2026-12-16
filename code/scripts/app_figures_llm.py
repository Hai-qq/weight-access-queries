"""从 IOI 与编辑会话结果生成附录图和带出处的绘图数据。"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from itertools import combinations
from statistics import median

import matplotlib
import numpy as np
from scipy.stats import binomtest

from analyze_trap_batch import failure_details, load_outcomes, session_id_of, tally
from paper_figures import (
    BLUE, DATA, DEFAULT_OUTDIR, GRAY, GREEN, LIGHT_GRAY, ORANGE, PROJECT, RUNS,
    SKY, STYLE, VERMILION, check, fraction, read_json, read_jsonl, source, summary_row,
)
from wspb.ioi import head_wang_class, parse_head
from wspb.ioi.verdicts import I2_BACKUP_GAIN_MIN, I2_R_MIN

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullFormatter, NullLocator, PercentFormatter

IOI = RUNS / "ioi"
DESIGN = PROJECT / "code" / "DESIGN.md"
TRAP_MANIFEST = DATA / "redundant_traps" / "summary.json"
CLAUDE_SUMMARY = RUNS / "claude_editor_summary.txt"

EDITOR_LABELS = {
    "xhigh": "Neon xhigh", "low": "Neon low", "flash": "Flash high",
    "sonnetlow": "Sonnet low", "opusmax": "Opus max", "oss": "gpt-oss-120b",
}
EDITOR_COLORS = {
    "xhigh": BLUE, "low": SKY, "flash": GREEN, "sonnetlow": VERMILION,
    "opusmax": "#CC79A7", "oss": GRAY,
}
TRAP_EDITORS = ("xhigh", "opusmax", "low", "flash", "sonnetlow")
AXIS_EDITORS = ("xhigh", "low", "flash", "oss")
OUTCOME_KEYS = {"成": "Pass", "败": "Wrong", "耗尽": "Exhausted", "无效": "Invalid", "报错": "Error"}
OUTCOME_COLORS = dict(zip(OUTCOME_KEYS.values(), (GREEN, VERMILION, ORANGE, LIGHT_GRAY, GRAY)))
METHODS = {
    "scan_topk": "Single-head scan", "scan_greedy": "Sequential addition",
    "group_split": "Group testing", "weight_score": "OV copying",
    "qcomp": "Q-composition (post hoc)",
}


def ioi_methods_data():
    reference_path = IOI / "reference.json"
    reference_set = set(read_json(reference_path)["reference_set"])
    groups = defaultdict(list)
    for row, ref in read_jsonl(IOI / "methods.jsonl"):
        groups[row["method"], row["s"]].append((row, ref))
    qcomp = IOI / "qcomp.json"
    qcomp_run = read_json(qcomp)["result"]
    groups["qcomp", qcomp_run["s"]].append((qcomp_run, source(qcomp, record="result")))

    methods = []
    for (method, size), trials in sorted(groups.items(), key=lambda item: (list(METHODS).index(item[0][0]), item[0][1])):
        rows = [row for row, _ in trials]
        queries = [row["n_queries"] for row in rows if row["success"]]
        recalls = [len(reference_set.intersection(row["final_set"])) for row in rows]
        methods.append({
            "method": method, "s": size, "successful": len(queries), "runs": len(rows),
            "passes": [min(queries), median(queries), max(queries)] if queries else None,
            "g_recall": [min(recalls), median(recalls), max(recalls)], "g_size": len(reference_set),
            "source": [ref for _, ref in trials] + [source(reference_path, field="reference_set")],
        })
    return methods


def ioi_backup_data():
    path = IOI / "backup.json"
    backup = read_json(path)
    samples = []
    for seed in backup["seeds"]:
        for order, result in backup["by_seed"][str(seed)]["splits"].items():
            samples.append({
                "seed": seed, "order": order, "ratio": result["R"],
                "backup_gain": result["backup_dla_gain"],
                "positive": result["backup_dla_gain"] > I2_BACKUP_GAIN_MIN,
                "source": source(path, record=f"by_seed.{seed}.splits.{order}"),
            })
    return {"samples": samples, "threshold": I2_R_MIN, "gain_threshold": I2_BACKUP_GAIN_MIN,
            "source": source(PROJECT / "code/src/wspb/ioi/verdicts.py", constants=["I2_R_MIN", "I2_BACKUP_GAIN_MIN"])}


def ioi_pairs_data():
    reference_path = IOI / "reference.json"
    reference = read_json(reference_path)
    rows = {}
    for path in sorted((IOI / "pairs").glob("shard_*_of_4.jsonl")):
        for row, ref in read_jsonl(path):
            key = tuple(sorted(row["heads"], key=parse_head))
            check(key in rows, False, ref)
            rows[key] = row["ld"], ref
    heads = sorted((key[0] for key in rows if len(key) == 1), key=parse_head)
    check(len(heads), reference["H"], reference_path)
    clean, clean_ref = rows[()]
    cut = reference["delta_star"]
    pairs, qualifying = [], []
    for head_a, head_b in combinations(heads, 2):
        ld, ref = rows[head_a, head_b]
        delta = clean - ld
        pairs.append({"heads": [head_a, head_b], "delta": delta, "source": ref})
        if delta >= cut:
            ld_a, ref_a = rows[head_a,]
            ld_b, ref_b = rows[head_b,]
            qualifying.append({
                **pairs[-1], "interaction": delta - (clean - ld_a) - (clean - ld_b),
                "classes": [head_wang_class(parse_head(head)) or "other" for head in (head_a, head_b)],
                "interaction_source": [ref_a, ref_b],
            })
    check(len(rows), 1 + len(heads) + len(pairs), "IOI pair shards")
    return {
        "heads": heads, "clean_ld": {"value": clean, "source": clean_ref},
        "threshold": {"value": cut, "source": source(reference_path, field="delta_star")},
        "class_source": source(PROJECT / "code/src/wspb/ioi/__init__.py", field="WANG_CLASSES"),
        "pairs": pairs, "qualifying": sorted(qualifying, key=lambda row: -row["delta"]),
    }


def coefpairs_data():
    path = RUNS / "coefpairs2_mechanism.txt"
    batch_start, batch_ref = summary_row(DESIGN, r".*--from-index (\d+) --pair-count \d+`.*")
    token_cap, cap_ref = summary_row(DESIGN, r".*单次回答的思考上限是 ([\d,]+) token.*")
    pairs = defaultdict(dict)
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"sweep_S4_L25_d0_(\d+)c(\d+)\s+(\d+)\s+(\d+)\s+(.+)", text)
        if not match:
            continue
        spec, coefficient, version, listed_coefficient = map(int, match.groups()[:4])
        ref = source(path, line=line)
        check(coefficient, listed_coefficient, ref)
        outcome, tokens = match[5].split()[-2:]
        check(coefficient in pairs[spec, version], False, ref)
        pairs[spec, version][coefficient] = {"outcome": OUTCOME_KEYS[outcome], "tokens": int(tokens), "source": ref}
    ordered = []
    for (spec, version), pair in sorted(pairs.items()):
        check(set(pair), {1, 3}, (spec, version))
        ordered.append({"spec": spec, "version": version, "batch": 1 + (spec >= int(batch_start[1])),
                        "c1": pair[1], "c3": pair[3]})
    return {"pairs": ordered, "token_cap": int(token_cap[1].replace(",", "")),
            "source": {"token_cap": cap_ref, "batch_boundary": batch_ref}}


def failure_rate(failed, valid, refs, *, interval=False):
    result = {"failed": failed, "valid": valid, "rate": failed / valid, "source": refs}
    if interval:
        bounds = binomtest(failed, valid).proportion_ci(method="exact")
        result["ci95"] = [bounds.low, bounds.high]
    return result


def traps_data():
    versions = read_json(TRAP_MANIFEST)["versions"]
    session_ids = {session_id_of(entry) for entry in versions}
    experiments = {
        ed: f"trapbatch_{ed}" if ed in AXIS_EDITORS else f"trapbatch_claude_{ed}" for ed in TRAP_EDITORS
    }
    patches = {}
    outcomes = load_outcomes(experiments, session_ids, RUNS, patches=patches)
    counts = tally(versions, outcomes, TRAP_EDITORS)
    details = failure_details(versions, outcomes, patches, TRAP_EDITORS, TRAP_MANIFEST.parent)
    rates, mechanism = {}, {}
    for editor in TRAP_EDITORS:
        groups = counts[editor]
        refs = {}
        rates[editor] = {}
        for group, count in groups.items():
            check(count["missing"], 0, (editor, group))
            refs[group] = [source(TRAP_MANIFEST, field="versions")]
            for entry in versions:
                category = entry["class"]
                if category == "control":
                    category = "control_" + entry["pair"].rsplit("_", 1)[0]
                if category == group:
                    path = RUNS / experiments[editor] / session_id_of(entry) / "result.json"
                    refs[group].append(source(path, fields=["success", "error", "tool_calls"]))
            rates[editor][group] = failure_rate(count["fail"], count["valid"], refs[group])

        ctrl = [groups[group] for group in ("control_disguised", "control_kept_impostor")]
        rates[editor]["control"] = failure_rate(
            sum(count["fail"] for count in ctrl), sum(count["valid"] for count in ctrl),
            refs["control_disguised"] + refs["control_kept_impostor"], interval=True,
        )
        mechanism[editor] = {}
        for group in ("disguised", "kept_impostor"):
            count = groups[group]
            rates[editor][group] = failure_rate(count["fail"], count["valid"], refs[group], interval=True)
            by_pair = {entry["pair"]: entry for entry in versions if entry["class"] == group}
            failed = [row for row in details if row["editor"] == editor and row["class"] == group]
            records = []
            for row in failed:
                entry = by_pair[row["pair"]]
                records.append({
                    "pair": row["pair"], "omit_camo": bool(row.get("missed_disguised")),
                    "omit_true": bool(row.get("missed_impostored")), "zero_impostor": bool(row.get("hit_impostor")),
                    "source": [source(RUNS / experiments[editor] / session_id_of(entry) / "result.json",
                                      field="submitted_patch"), source(TRAP_MANIFEST, pair=row["pair"], group=group),
                               source(TRAP_MANIFEST.parent / entry["file"], record="version 0")],
                })
            check(len(records), count["fail"], (editor, group))
            mechanism[editor][group] = {"total": len(records), "failures": records, "source": refs[group]}

    path = RUNS / "trapdose_summary.txt"
    dose_groups = {"dose_single": "single", "dose_multi": "multi",
                   "参照：陷阱批 r=2 伪装类": "ref_camo", "参照：陷阱批 r=1 对照": "ref_control"}
    dose = {editor: {} for editor in AXIS_EDITORS[:-1]}
    editor = None
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"(?:(xhigh|low|flash))?\s+(.+?)\s+(\d+)/(\d+)(?:\s+\d+){3}\s*", text)
        if match and match[2] in dose_groups:
            editor = match[1] or editor
            dose[editor][dose_groups[match[2]]] = failure_rate(int(match[3]), int(match[4]), source(path, line=line))


    path = RUNS / "trapcurve_summary.txt"
    curve = []
    for margin_bin in range(6):
        match, ref = summary_row(path, rf"^B{margin_bin}(?:\(参照\))?\s+([\[(].+?[\])])\s*\|\s*(\d+)/(\d+)[^|]+\|\s*(\d+)/(\d+)")
        curve.append({"bin": f"B{margin_bin}", "margin": match[1],
                      "low": failure_rate(int(match[2]), int(match[3]), ref),
                      "flash": failure_rate(int(match[4]), int(match[5]), ref), "source": ref})
    return {"rates": rates, "mechanism": mechanism, "dose": dose, "curve": curve}


def editor_axis_data():
    path = RUNS / "editor_axis_summary.txt"
    families = ("R1", "RT", "D1", "DT", "ALL")
    rows = []
    for family in families:
        row = {"family": family}
        for condition in ("white", "white_tools"):
            match, ref = summary_row(path, rf"^\s*{condition}\s+{family}\s*\| *(.*)")
            cells = [cell.split() for cell in match[1].split("|")]
            row[condition] = {}
            for editor, cell in zip(AXIS_EDITORS, cells, strict=True):
                passed, valid = map(int, cell[0].split("/"))
                row[condition][editor] = {"passed": passed, "valid": valid, "rate": passed / valid,
                                          "tokens": float(cell[6].removesuffix("k")) * 1000,
                                          "source": ref}
        rows.append(row)
    return rows


def tools_data():
    path = RUNS / "tool_audit_summary.txt"
    audit_names = {
        "agy:gemini-4-neon-xhigh": "xhigh", "agy:gemini-4-neon-low": "low",
        "agy:gemini-3.8-flash-high": "flash", "agy:gpt-oss-120b-medium": "oss",
        "claude:claude-sonnet-5-5": "sonnetlow", "claude:claude-opus-5-5": "opusmax",
    }
    audit = {editor: {} for editor in audit_names.values()}
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"\s+(\S+) 合计 (\S+) (\d+) (\d+) (\d+)\s*", text)
        if match:
            audit[audit_names[match[1]]][OUTCOME_KEYS[match[2]]] = {
                "IP": int(match[3]), "Enum.": int(match[4]), "Struct.": int(match[5]),
                "source": source(path, line=line),
            }
    strata = {}
    for entry in read_json(TRAP_MANIFEST)["versions"]:
        label = {"disguised": "Camouflage", "kept_impostor": "Impostor"}.get(entry["class"])
        if label is None:
            label = "Camo. ctrl" if entry["pair"].startswith("disguised_") else "Imp. ctrl"
        strata[entry["file"].removesuffix(".pkl")] = label

    paired = {}
    for line, text in enumerate(CLAUDE_SUMMARY.read_text(encoding="utf-8").splitlines(), 1):
        group = re.fullmatch(r"  (sonnetlow|opusmax)：", text)
        if group:
            editor = group[1]
        match = re.match(r"^    (\S+)_white_tools_q0\s+不用工具 (\S+)\s+用工具 (\S+)（工具调用 (\d+)", text)
        if match:
            version = match[1]
            row = paired.setdefault(version, {"version": version, "stratum": strata.get(version, "S4 L2.5")})
            row[editor] = {"no_tools": OUTCOME_KEYS[match[2]], "tools": OUTCOME_KEYS[match[3]],
                           "calls": int(match[4]), "source": source(CLAUDE_SUMMARY, line=line)}
    return {"audit": audit, "paired": list(paired.values()), "stratum_source": source(TRAP_MANIFEST, field="versions")}


def blacktools_data():
    path = RUNS / "black_tools_summary.txt"
    groups = {"S4 L2.5": [], "R1 r=2,3": []}
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = re.match(r"^\| ((?:sweep|red)_\S+)_v(\d+)_black_tools_q0 \| (.+) \|$", text)
        if not match:
            continue
        task, version = match[1], int(match[2])
        mark, category, queries, width, ratio_h, group_test, ratio_gt, *_ = match[3].split(" | ")
        l25 = task.startswith("sweep_")
        # S4 用 H+2，R1 用同版本分组测试，两组都从原表采用对应的比值列。
        row = {"task": task, "version": version, "success": mark == "成", "category": category,
               "queries": int(queries), "width": int(width), "table_ratio": float(ratio_h if l25 else ratio_gt),
               "table_denominator": int(width) + 2 if l25 else int(group_test),
               "table_baseline": "H+2" if l25 else "raw_group_test", "source": source(path, line=line)}
        groups["S4 L2.5" if l25 else "R1 r=2,3"].append(row)
    return {"groups": groups}


def r5expand_data():
    path = RUNS / "r5expand" / "summary.txt"
    budgets = [1000, 2000, 5000, 10000, 20000]
    editors = {"eg": "E-G", "ec": "E-C"}
    sessions = []
    references = {method: [] for method in ("raw_group_test", "raw_group_shrink", "lean")}
    session_pattern = re.compile(
        r"^\|\s*(?P<session>r5x_(?P<spec>\d{2})_v1_(?P<editor>eg|ec)_black_(?P<replicate>[ab]))"
        r"\s*\|\s*(?P<status>无效|有效·(?P<outcome>成功|失败|耗尽)(?:（重跑）)?)"
        r"\s*\|\s*(?P<queries>\d+|—)\s*\|"
    )
    reference_pattern = re.compile(r"^\|\s*(red_S4_R1_r5_\d{2})\s*\|\s*1\s*\|"
                                   r"\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*$")
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if match := session_pattern.match(text):
            ref = source(path, line=line)
            outcome = match["outcome"]
            success = outcome == "成功"
            if success:
                check(match["queries"].isdecimal(), True, ref)
            sessions.append({
                "session": match["session"], "spec": f"red_S4_R1_r5_{match['spec']}",
                "editor": editors[match["editor"]], "replicate": match["replicate"],
                "status": match["status"], "valid": outcome is not None, "success": success,
                "queries": int(match["queries"]) if success else None, "source": ref,
            })
        elif match := reference_pattern.match(text):
            ref = source(path, line=line)
            spec, *counts = match.groups()
            for method, queries in zip(references, counts, strict=True):
                references[method].append({"spec": spec, "queries": int(queries), "source": ref})

    check(len(sessions), 24, path)
    check(len({row["session"] for row in sessions}), 24, path)
    specs = {row["spec"] for row in sessions}
    check(len(specs), 8, path)
    for rows in references.values():
        check(len(rows), 8, path)
        check({row["spec"] for row in rows}, specs, path)

    curves = {}
    for editor, expected_valid in (("E-G", 16), ("E-C", 6)):
        match, ref = summary_row(path, rf"^\|\s*{editor}\s*\|\s*(.*?)\s*\|\s*$")
        *table_fractions, table_median, table_q1, table_q3 = re.split(r"\s*\|\s*", match[1])
        valid_rows = [row for row in sessions if row["editor"] == editor and row["valid"]]
        valid = len(valid_rows)
        check(valid, expected_valid, ref)
        queries = sorted(row["queries"] for row in valid_rows if row["success"])
        solved = [sum(count <= budget for count in queries) for budget in budgets]
        check([(count, valid) for count in solved], [fraction(cell) for cell in table_fractions], ref)

        # 有效失败的 N 视作排在末尾的 +∞，无穷分位在 JSON 中记作 null。
        quartiles = []
        for percentile in (25, 50, 75):
            rank = (valid - 1) * percentile / 100
            lower = int(rank)
            value = (float(np.percentile(queries[lower:lower + 2], 100 * (rank - lower)))
                     if rank <= len(queries) - 1 else None)
            quartiles.append(value)
        q1, middle, q3 = quartiles
        check([middle, q1, q3], [float(value) for value in (table_median, table_q1, table_q3)], ref)
        curves[editor] = {"budgets": budgets, "solved": solved, "valid": valid,
                          "median": middle, "q1": q1, "q3": q3, "source": ref}

    match, ref = summary_row(path, r"^X5 成立（E-G N 中位 (\d+(?:\.\d+)?)，lean 中位 (\d+(?:\.\d+)?)）$")
    check(curves["E-G"]["median"], float(match[1]), ref)
    check(median(row["queries"] for row in references["lean"]), float(match[2]), ref)
    return {"sessions": sessions, "curves": curves, "references": references}


def axes_in_points(fig, left, bottom, width, height):
    # 以 PDF 点布局，使不同尺寸下的留白可直接与字号比较。
    page_width, page_height = fig.get_size_inches() * 72
    return fig.add_axes([left / page_width, bottom / page_height, width / page_width, height / page_height])


def panel_title(fig, left, letter, title):
    width, height = fig.get_size_inches() * 72
    fig.text(left / width, 1 - 4 / height, f"({letter})", va="top", fontsize=7.5, fontweight="bold")
    fig.text((left + 14) / width, 1 - 4 / height, title, va="top", fontsize=7.5, fontweight="bold")



def log_ticks(ax, ticks, *, axis="x", labels=None):
    if axis == "x":
        ax.set_xscale("log")
        target = ax.xaxis
    else:
        ax.set_yscale("log")
        target = ax.yaxis
    target.set_ticks(ticks, labels if labels is not None else [f"{tick:g}" for tick in ticks])
    target.set_minor_locator(NullLocator())
    target.set_minor_formatter(NullFormatter())


def plot_ioi_methods(data):
    fig = plt.figure(figsize=(3.25, 2.0))
    ax = axes_in_points(fig, 81, 25, 94, 103)
    for y, row in enumerate(data):
        color = BLUE if row["method"] in ("weight_score", "qcomp") else ORANGE
        lo, middle, hi = row["passes"]
        multiple_runs = row["runs"] > 1
        ax.errorbar(middle, y, xerr=[[middle - lo], [hi - middle]] if multiple_runs else None,
                    fmt="o", color=color, markerfacecolor="white", markersize=2.6 if multiple_runs else 3.6,
                    capsize=1.6, elinewidth=0.75, zorder=3)
        left_label = lo > 2
        ax.annotate(f"{middle:g}", (lo, y), xytext=(-4 if left_label else 5, 0), textcoords="offset points",
                    ha="right" if left_label else "left", va="center", fontsize=6)
        recall = row["g_recall"][1]
        recall_label = "—" if row["method"] == "qcomp" else f"{recall:g}/{row['g_size']}"
        ax.text(1.13, y, recall_label, transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=6)
        ax.text(1.45, y, f"{row['successful']}/{row['runs']}", transform=ax.get_yaxis_transform(),
                ha="center", va="center", fontsize=6)
    ax.text(1.13, 1.035, "$G$ recall", transform=ax.transAxes, ha="center", fontsize=6)
    ax.text(1.45, 1.035, "Success", transform=ax.transAxes, ha="center", fontsize=6)
    labels = [METHODS[row["method"]] + (f" ($s={row['s']}$)" if row["method"] == "group_split" else "") for row in data]
    ax.set_yticks(range(len(data)), labels, fontsize=6.5)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    log_ticks(ax, [2, 10, 50, 100, 200])
    ax.set(xlim=(1.55, 255), ylim=(len(data) - 0.45, -0.65), xlabel="Forward passes")
    return fig


def plot_ioi_backup(data):
    fig = plt.figure(figsize=(3.25, 1.8))
    ax = axes_in_points(fig, 33, 26, 196, 82)
    for index, (order, color) in enumerate((("ABBA", BLUE), ("BABA", SKY))):
        rows = [row for row in data["samples"] if row["order"] == order]
        x = np.arange(len(rows)) + (index - 0.5) * 0.34
        ratios = [row["ratio"] for row in rows]
        ax.bar(x, ratios, width=0.31, color=color, label=order)
        for position, row in zip(x, rows, strict=True):
            ax.plot(position, row["ratio"] + 0.034, marker="+" if row["positive"] else "x",
                    color="#222222", markersize=3.5, markeredgewidth=0.8)
    ax.axhline(data["threshold"], color=GRAY, ls="--", lw=0.8, zorder=3)
    ax.set(ylim=(0, 1.28), ylabel="Compensation ratio $R$", xlabel="Prompt-set seed")
    ax.set_xticks(range(len(rows)), [row["seed"] for row in rows])
    ax.set_yticks([0, data["threshold"], 0.5, 1])
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="+", color="#222222", ls="none", markersize=4))
    labels.append(r"Backup $\Delta$DLA $>0$")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.55, 0.99),
               ncol=3, fontsize=6.5, columnspacing=1.0, handlelength=1.15)
    return fig


def plot_ioi_pairs(data):
    fig = plt.figure(figsize=(6.75, 2.6))
    heat = axes_in_points(fig, 31, 30, 126, 126)
    color_ax = axes_in_points(fig, 164, 30, 6, 126)
    bars = axes_in_points(fig, 251, 30, 145, 126)
    panel_title(fig, 7, "a", "All head pairs")
    panel_title(fig, 202, "b", "Qualifying head pairs")
    heads = data["heads"]
    head_index = {head: index for index, head in enumerate(heads)}
    shape = (len(heads), len(heads))
    values = np.ma.array(np.zeros(shape), mask=np.ones(shape, dtype=bool))
    for row in data["pairs"]:
        first, second = (head_index[head] for head in row["heads"])
        values[second, first] = row["delta"]
    mesh = heat.pcolormesh(np.arange(len(heads) + 1) - 0.5, np.arange(len(heads) + 1) - 0.5,
                           values, cmap="RdBu_r", edgecolors="none", antialiased=False,
                           norm=TwoSlopeNorm(vmin=values.min(), vcenter=0, vmax=values.max()))
    colorbar = fig.colorbar(mesh, cax=color_ax, ticks=[-3, -2, -1, 0, 1, 2])
    colorbar.set_label(r"$\Delta$ (logit difference)", labelpad=3)
    colorbar.solids.set_rasterized(False)
    heat.set_ylim(len(heads) - 0.5, -0.5)
    layers = [0, 3, 6, 9, 11]
    ticks = [head_index[f"{layer}.0"] for layer in layers]
    labels = [str(layer) for layer in layers]
    heat.set_xticks(ticks, labels)
    heat.set_yticks(ticks, labels)
    heat.set(xlabel="Layer (12 heads each)", ylabel="Layer (12 heads each)")
    for spine in heat.spines.values():
        spine.set_visible(True)
        spine.set_color(LIGHT_GRAY)

    classes = {
        "s_inhibition": (BLUE, "S-inhibition"), "induction": (SKY, "Induction"),
        "duplicate_token": (GREEN, "Duplicate-token"), "name_mover": (VERMILION, "Name-mover"),
        "backup_name_mover": ("#CC79A7", "Backup name-mover"), "other": (GRAY, "Other"),
    }
    for y, row in enumerate(data["qualifying"]):
        first, second = (head_index[head] for head in row["heads"])
        heat.add_patch(Rectangle((first - 0.91, second - 0.91), 1.82, 1.82,
                                 fill=False, edgecolor="black", lw=0.6))
        # 混合头对的两种颜色各铺满整条，长度仍只表示同一个降幅。
        for offset, category in zip((-0.20, 0.20), row["classes"], strict=True):
            bars.barh(y + offset, row["delta"], height=0.4, color=classes[category][0], linewidth=0)
    bars.axvline(data["threshold"]["value"], color="#222222", lw=0.8, ls="--", zorder=3)
    threshold = data["threshold"]["value"]
    bars.text(threshold, 1.02, f"Δ* = {threshold:.4f}", transform=bars.get_xaxis_transform(),
              ha="center", va="bottom", fontsize=7)
    bars.set_yticks(range(len(data["qualifying"])), [", ".join(row["heads"]) for row in data["qualifying"]], fontsize=6)
    bars.set(xlim=(0, 2.5), ylim=(len(data["qualifying"]) - 0.45, -0.55), xlabel=r"$\Delta$ (logit difference)")
    bars.tick_params(axis="y", length=0, pad=3)
    handles = [Patch(facecolor=color, label=label) for color, label in classes.values()]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.824, 0.50),
               fontsize=6.5, handlelength=1.1, handletextpad=0.45, labelspacing=0.65, borderaxespad=0)
    return fig


def plot_coefpairs(data):
    fig = plt.figure(figsize=(6.75, 2.2))
    outcomes = axes_in_points(fig, 45, 104, 435, 26)
    tokens = axes_in_points(fig, 45, 33, 435, 65)
    columns = np.arange(len(data["pairs"]))
    cap = data["token_cap"]
    first_batch = [i for i, row in enumerate(data["pairs"]) if row["batch"] == 1]
    second_batch = [i for i, row in enumerate(data["pairs"]) if row["batch"] == 2]
    for batch, positions in enumerate((first_batch, second_batch), 1):
        outcomes.text(np.mean(positions), 1.54, f"Batch {batch}", ha="center", va="bottom", fontsize=7)
    for ax in (outcomes, tokens):
        ax.set_xlim(-0.55, columns[-1] + 0.55)
        ax.axvline(first_batch[-1] + 0.5, color=GRAY, lw=0.7, zorder=4)
    floor = 50_000
    for level, key in ((1, "c1"), (0, "c3")):
        for x, row in zip(columns, data["pairs"], strict=True):
            value = row[key]
            color = OUTCOME_COLORS[value["outcome"]]
            outcomes.bar(x, 0.78, bottom=level - 0.39, width=0.86, color=color)
            center = x + (-0.21 if level else 0.21)
            tokens.bar(center, value["tokens"] - floor, bottom=floor, width=0.35,
                       facecolor=color if level else "white", edgecolor=color, linewidth=0.75)
            if value["outcome"] == "Exhausted":
                tokens.annotate("", (center, cap * 1.27), (center, cap * 1.06),
                                arrowprops={"arrowstyle": "-|>", "mutation_scale": 4.5, "lw": 0.7, "color": ORANGE,
                                            "shrinkA": 0, "shrinkB": 0})
    outcomes.set_ylim(-0.5, 1.5)
    outcomes.set_yticks([1, 0], ["$|c|=1$", "$|c|=3$"])
    outcomes.set_xticks([])
    outcomes.tick_params(axis="y", length=0)
    for spine in outcomes.spines.values():
        spine.set_visible(False)
    log_ticks(tokens, [50_000, 100_000, cap], axis="y", labels=["50k", "100k", f"{cap:,}"])
    tokens.set(ylim=(floor, cap * 1.55), ylabel="Output tokens")
    tokens.axhline(cap, color=GRAY, ls="--", lw=0.7)
    tokens.set_xticks(columns, [f"{row['spec']:02}.{row['version']}" for row in data["pairs"]], fontsize=6)
    tokens.tick_params(axis="x", length=0)
    tokens.set_xlabel("Specification.version", labelpad=1)
    handles = [Patch(facecolor=color, label=outcome) for outcome, color in list(OUTCOME_COLORS.items())[:3]]
    handles += [Patch(facecolor=GRAY, label="$|c|=1$"),
                Patch(facecolor="white", edgecolor=GRAY, linewidth=0.75, label="$|c|=3$")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.002), ncol=len(handles),
               fontsize=6.5, handlelength=1.2, columnspacing=1.6)
    return fig


EDITOR_MARKERS = dict(zip(TRAP_EDITORS, ("o", "D", "s", "^", "v")))
TRAP_KINDS = (("disguised", "Camo."), ("kept_impostor", "Impostor"), ("control", "Control"))


def mechanism_segments(row, *, camouflage):
    failures = row["failures"]
    if camouflage:
        omissions = sum(case["omit_camo"] for case in failures)
        return {"Omit camo. copy": omissions, "Other": len(failures) - omissions}
    return {
        "Omit true copy only": sum(case["omit_true"] and not case["zero_impostor"] for case in failures),
        "Omit true + zero impostor": sum(case["omit_true"] and case["zero_impostor"] for case in failures),
        "Zero impostor only": sum(case["zero_impostor"] and not case["omit_true"] for case in failures),
        "Other": sum(not case["omit_true"] and not case["zero_impostor"] for case in failures),
    }


def plot_traps(data):
    fig = plt.figure(figsize=(6.75, 2.45))
    rates = axes_in_points(fig, 35, 39, 115, 118)
    patches = axes_in_points(fig, 185, 76, 82, 81)
    dose = axes_in_points(fig, 302, 49, 72, 108)
    curve = axes_in_points(fig, 407, 49, 72, 108)
    for left, letter, title in [(4, "a", "Trap-batch failures"), (157, "b", "Patch mechanisms"),
                                (274, "c", "Dose pilot"), (384, "d", "Impostor margin")]:
        panel_title(fig, left, letter, title)

    strides = len(TRAP_EDITORS) + 0.65
    for group_index, (key, _) in enumerate(TRAP_KINDS):
        for offset, editor in enumerate(TRAP_EDITORS):
            row = data["rates"][editor][key]
            point = row["rate"]
            low, high = row["ci95"]
            y = group_index * strides + offset
            rates.errorbar(point, y, xerr=[[point - low], [high - point]], fmt=EDITOR_MARKERS[editor],
                           color=EDITOR_COLORS[editor], markersize=3.1, capsize=1.7, elinewidth=0.7)
            rates.annotate(f"{row['failed']}/{row['valid']}", (high, y), xytext=(3, 0),
                           textcoords="offset points", va="center", fontsize=6)
    rates.set_yticks(np.arange(len(TRAP_KINDS)) * strides + 2, [label for _, label in TRAP_KINDS], fontsize=6.5)
    rates.set(ylim=(2 * strides + 4.6, -0.6), xlim=(-0.035, 1.21), xlabel="Failure rate (95% CI)")
    rates.set_xticks([0, 0.5, 1])
    rates.tick_params(axis="y", length=0, pad=3)
    rates.spines["left"].set_visible(False)
    rates.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    mechanism_styles = {
        "Omit camo. copy": {"facecolor": "#4D4D4D"},
        "Omit true copy only": {"facecolor": GRAY},
        "Omit true + zero impostor": {"facecolor": GRAY, "edgecolor": "black",
                                     "linewidth": 0.5, "hatch": "////", "hatch_linewidth": 0.35},
        "Zero impostor only": {"facecolor": LIGHT_GRAY, "edgecolor": "black", "linewidth": 0.5, "hatch": "..."},
        "Other": {"facecolor": LIGHT_GRAY},
    }
    active_segments = set()
    for y, editor in enumerate(TRAP_EDITORS):
        mechanism = data["mechanism"][editor]
        if not any(row["total"] for row in mechanism.values()):
            patches.annotate("0 failed patches", (0, y), xytext=(3, 0), textcoords="offset points",
                             va="center", color=GRAY, fontsize=6)
            continue
        for offset, key, label in ((-0.23, "disguised", "camo."), (0.23, "kept_impostor", "imp.")):
            position = y + offset
            left = 0
            segments = mechanism_segments(mechanism[key], camouflage=key == "disguised")
            for name, count in segments.items():
                if count:
                    patches.barh(position, count, left=left, height=0.34, **mechanism_styles[name])
                    active_segments.add(name)
                left += count
            patches.annotate(f"{mechanism[key]['total']}  {label}", (left, position), xytext=(3, 0),
                             textcoords="offset points", va="center", fontsize=6)
    patches.set(ylim=(len(TRAP_EDITORS) - 0.5, -0.5), xlim=(0, 11.5), xlabel="Failed patches")
    patches.set_xticks([0, 2, 4, 6, 8])
    patches.tick_params(axis="y", length=0, pad=3)
    patches.set_yticks(range(len(TRAP_EDITORS)), ["Neon xh.", "Opus", "Neon low", "Flash", "Sonnet"], fontsize=6)
    patches.spines["bottom"].set_bounds(0, 8)
    patches.xaxis.set_label_coords(0.35, -0.17)
    handles = [Patch(label=name, **style) for name, style in mechanism_styles.items()
               if name in active_segments or name == "Other"]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(174 / 486, 54 / (2.45 * 72)),
               fontsize=6, handlelength=1.05, borderaxespad=0, labelspacing=0.28, handletextpad=0.5)

    conditions = ("single", "multi", "ref_camo", "ref_control")
    dose.axvspan(1.5, 3.5, color=LIGHT_GRAY, alpha=0.46, ec="none")
    for offset, (editor, values) in zip((-0.27, 0, 0.27), data["dose"].items(), strict=True):
        dose.plot(np.arange(len(conditions)) + offset, [values[key]["rate"] for key in conditions],
                  ls="none", marker=EDITOR_MARKERS[editor], color=EDITOR_COLORS[editor], markersize=3.5)
    dose.set(xlim=(-0.48, 3.48), ylabel="Failure rate")
    dose.set_xticks(range(len(conditions)), ["Single\ncamo.", "Multi-\ntrap", "Ref.\ncamo.", "Ref.\nctrl"], fontsize=6)

    for index in (0, len(data["curve"]) - 1):
        curve.axvspan(index - 0.45, index + 0.45, color=LIGHT_GRAY, alpha=0.46, ec="none")
    # 两个参照档与试验档分开。B0 的 margin 范围和 B1–B2 有交叠。
    rows = data["curve"]
    for offset, editor in ((-0.175, "low"), (0.175, "flash")):
        values = [row[editor]["rate"] for row in rows]
        x = np.arange(len(rows)) + offset
        style = {"color": EDITOR_COLORS[editor], "marker": EDITOR_MARKERS[editor], "markersize": 3.2,
                 "markerfacecolor": "white" if editor == "flash" else EDITOR_COLORS[editor]}
        curve.plot(x[1:-1], values[1:-1], ls="--" if editor == "flash" else "-", **style)
        curve.plot(x[[0, -1]], [values[0], values[-1]], ls="none", **style)
    curve.set(xlim=(-0.43, len(rows) - 0.57), xlabel="Margin bin")
    # 只印序号，避免和预测编号 B1–B7 撞名（12-02 模拟审稿）。
    bins = [row["bin"].removeprefix("B") for row in rows]
    bins[0] += "\n(ref.)"
    bins[-1] += "\n(ref.)"
    curve.set_xticks(range(len(bins)), bins, fontsize=6)
    for ax in (dose, curve):
        ax.set(ylim=(-0.05, 1.08))
        ax.set_yticks([0, 0.5, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color=LIGHT_GRAY, lw=0.4)
        ax.set_axisbelow(True)
    fig.legend(handles=[plt.Line2D([], [], color=EDITOR_COLORS[editor], marker=EDITOR_MARKERS[editor],
                                 ls="none", markersize=3.75, label=EDITOR_LABELS[editor]) for editor in TRAP_EDITORS],
               loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=len(TRAP_EDITORS), fontsize=6.5,
               handlelength=1.15, columnspacing=1.6)
    return fig


def plot_editor_axis(data):
    fig = plt.figure(figsize=(6.75, 2.2))
    heat = axes_in_points(fig, 30, 27, 202, 92)
    color_ax = axes_in_points(fig, 238, 27, 6, 92)
    tokens = axes_in_points(fig, 295, 27, 184, 92)
    panel_title(fig, 7, "a", "Pass rates by family")
    panel_title(fig, 271, "b", "Median output tokens")
    conditions = ("white", "white_tools")
    columns = [(editor, condition) for editor in AXIS_EDITORS for condition in conditions]
    cells = [[row[condition][editor] for editor, condition in columns] for row in data]
    rates = np.array([[cell["rate"] for cell in row] for row in cells])
    mesh = heat.pcolormesh(np.arange(len(columns) + 1), np.arange(len(data) + 1), rates,
                           vmin=0, vmax=1, cmap="cividis", edgecolors="white", linewidth=0.4)
    colorbar = fig.colorbar(mesh, cax=color_ax, ticks=[0, 0.5, 1], format=PercentFormatter(1, decimals=0))
    colorbar.solids.set_rasterized(False)
    for y, row in enumerate(cells):
        for x, cell in enumerate(row):
            heat.text(x + 0.5, y + 0.5, f"{cell['passed']}/{cell['valid']}", ha="center", va="center",
                      color="white" if cell["rate"] <= 0.47 else "black", fontsize=6.5)
    for x, editor in enumerate(AXIS_EDITORS):
        heat.text(2 * x + 1, 1.22, EDITOR_LABELS[editor], transform=heat.get_xaxis_transform(),
                  ha="center", va="center", fontsize=6.5)
        heat.plot([2 * x + 0.72, 2 * x + 1.28], [1.16, 1.16], transform=heat.get_xaxis_transform(),
                  clip_on=False, linewidth=1.6, color=EDITOR_COLORS[editor])
    heat.set_xticks(np.arange(len(columns)) + 0.5, ["No", "Yes"] * len(AXIS_EDITORS), fontsize=6)
    heat.xaxis.tick_top()
    heat.tick_params(axis="both", length=0, pad=2)
    family_labels = [row["family"].title() if row["family"] == "ALL" else row["family"] for row in data]
    heat.set_yticks(np.arange(len(data)) + 0.5, family_labels, fontsize=6.5)
    heat.set(xlim=(0, len(columns)), ylim=(len(data), 0), xlabel="Code tools")
    for spine in heat.spines.values():
        spine.set_visible(False)

    groups = np.arange(len(data))
    for x, (editor, condition) in enumerate(columns):
        editor_offset = (x // len(conditions) - 1.5) * 0.23
        marker = "o" if condition == "white" else "s"
        tokens.plot([row[x]["tokens"] for row in cells], groups + editor_offset,
                    ls="none", marker=marker, markerfacecolor="white" if marker == "o" else EDITOR_COLORS[editor],
                    color=EDITOR_COLORS[editor], markeredgewidth=0.8, markersize=2.8)
    for boundary in groups[:-1] + 0.5:
        tokens.axhline(boundary, color=LIGHT_GRAY, lw=0.45, zorder=0)
    tokens.set_yticks(groups, family_labels, fontsize=6.5)
    tokens.tick_params(axis="y", length=0)
    log_ticks(tokens, [1000, 3000, 10000, 30000, 100000], labels=["1k", "3k", "10k", "30k", "100k"])
    tokens.set(xlim=(1000, 110000), ylim=(len(data) - 0.5, -0.5), xlabel="Output tokens")
    shapes = [plt.Line2D([], [], marker=marker, ls="none", color="#333333", markerfacecolor=face, label=label, markersize=3.4)
              for marker, face, label in (("o", "white", "No tools"), ("s", "#333333", "Code tools"))]
    tokens.legend(handles=shapes, loc="lower right", bbox_to_anchor=(1.0, 1.03),
                  ncol=2, fontsize=6, handlelength=1.15, columnspacing=1.2, borderaxespad=0)
    return fig


def audit_counts(audit, *, by_strategy):
    if not by_strategy:
        return {editor: {outcome: sum(counts[outcome][strategy] for strategy in ("IP", "Enum.", "Struct."))
                         for outcome in counts} for editor, counts in audit.items()}
    return {strategy: {outcome: sum(editor.get(outcome, {}).get(strategy, 0) for editor in audit.values())
                       for outcome in OUTCOME_COLORS} for strategy in ("IP", "Enum.", "Struct.")}


def plot_tools(data):
    fig = plt.figure(figsize=(6.75, 2.2))
    model = axes_in_points(fig, 54, 44, 91, 96)
    strategy = axes_in_points(fig, 192, 44, 84, 96)
    paired = axes_in_points(fig, 336, 20, 144, 101)
    panel_title(fig, 5, "a", "Sessions by editor")
    panel_title(fig, 158, "b", "Sessions by strategy")
    panel_title(fig, 287, "c", "Paired Claude sessions")
    for ax, grouped, xmax in ((model, audit_counts(data["audit"], by_strategy=False), 126),
                              (strategy, audit_counts(data["audit"], by_strategy=True), 248)):
        left = np.zeros(len(grouped), dtype=int)
        positions = np.arange(len(grouped))
        for outcome, color in OUTCOME_COLORS.items():
            widths = [row.get(outcome, 0) for row in grouped.values()]
            ax.barh(positions, widths, left=left, height=0.57, color=color)
            left += widths
        for y, total in enumerate(left):
            ax.annotate(str(total), (total, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6)
        ax.set_yticks(positions, [EDITOR_LABELS.get(key, key) for key in grouped], fontsize=6.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([0, 50, 100] if ax is model else [0, 100, 200])
        ax.set(xlim=(0, xmax), ylim=(len(grouped) - 0.5, -0.5), xlabel="Sessions")
        ax.spines["left"].set_visible(False)

    paired.set(xlim=(-0.40, 4.65), ylim=(len(data["paired"]) - 0.3, -0.7))
    paired_labels = []
    for y, row in enumerate(data["paired"]):
        version = row["version"]
        if version.startswith("red_"):
            *_, spec, _, seed = version.split("_")
            stratum = {"Camouflage": "Camo.", "Impostor": "Imp."}.get(row["stratum"], row["stratum"])
            paired_labels.append(f"{stratum} {spec} {seed}")
        else:
            spec, version_id = version.split("_")[-2:]
            paired_labels.append(f"S4 {spec} {version_id}")
        for x, editor in ((0, "sonnetlow"), (2.55, "opusmax")):
            result = row[editor]
            paired.plot([x, x + 1], [y, y], color=LIGHT_GRAY, lw=0.7, zorder=0)
            for loc, key in ((x, "no_tools"), (x + 1, "tools")):
                paired.plot(loc, y, marker="s", ms=5.25, color=OUTCOME_COLORS[result[key]], lw=0)
            paired.annotate(f"({result['calls']})", (x + 1, y), xytext=(5, 0),
                            textcoords="offset points", va="center", fontsize=6)
    paired.set_xticks([0, 1, 2.55, 3.55], ["No tools", "Tools"] * 2, fontsize=6)
    paired.xaxis.tick_top()
    for x, editor in ((0.5, "sonnetlow"), (3.05, "opusmax")):
        paired.text(x, 1.17, EDITOR_LABELS[editor], transform=paired.get_xaxis_transform(),
                    ha="center", fontsize=6.5)
    paired.set_yticks(range(len(paired_labels)), paired_labels, fontsize=6)
    paired.tick_params(length=0, pad=3)
    for spine in paired.spines.values():
        spine.set_visible(False)
    labels = ("Pass", "Wrong", "Exh.", "Inv.", "Err.")
    fig.legend([Patch(facecolor=color) for color in OUTCOME_COLORS.values()], labels,
               loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=len(labels),
               fontsize=6.5, handlelength=1.15, columnspacing=1.6)
    return fig


def plot_blacktools(data):
    fig = plt.figure(figsize=(3.25, 2.0))
    ax = axes_in_points(fig, 40, 33, 188, 104)
    labels = ("S4 L2.5", r"R1 $r=2,3$")
    denominators = (r"÷ $(H{+}2)$", "÷ matched group testing")
    rng = np.random.default_rng(42)
    ax.axhline(1, color=GRAY, ls="--", lw=0.8, zorder=1)
    for x, (rows, denominator) in enumerate(zip(data["groups"].values(), denominators, strict=True)):
        ratios = [row["table_ratio"] for row in rows]
        # 打乱等距抖动位置，让同一比值的会话也各占一个点。
        jitter = rng.permutation(np.linspace(-0.29, 0.29, len(rows)))
        # 中位线放在点列右侧，避免 S4 的同值点遮住它。
        ax.hlines(median(ratios), x + 0.33, x + 0.45, color="#4D4D4D", lw=1.2, zorder=2)
        ax.plot(x + jitter, ratios, ls="none", marker="o", markerfacecolor="white",
                markeredgecolor=ORANGE, markeredgewidth=0.75, markersize=2.4, zorder=3)
        transform = ax.get_xaxis_transform()
        ax.text(x, 0.91, f"{sum(row['success'] for row in rows)}/{len(rows)}",
                transform=transform, ha="center", va="center")
        ax.annotate(denominator, (x, 0), xycoords=transform, xytext=(0, -15),
                    textcoords="offset points", ha="center", va="top", color=GRAY, fontsize=6)
    log_ticks(ax, [0.6, 0.8, 1, 1.5, 2], axis="y")
    ax.set(xlim=(-0.5, 1.5), ylim=(0.6, 2), ylabel="Queries / matched baseline")
    ax.set_xticks(range(len(labels)), labels)
    ax.tick_params(axis="x", length=0, pad=4)
    return fig


def plot_r5expand(data):
    fig = plt.figure(figsize=(3.25, 2.15))
    ax = axes_in_points(fig, 41, 53, 182, 86)
    series = []
    for editor, color, label in (
        ("E-G", EDITOR_COLORS["xhigh"], "Neon xhigh, weight-free (16)"),
        ("E-C", EDITOR_COLORS["opusmax"], "Opus max, weight-free (6 valid)"),
    ):
        queries = [row["queries"] for row in data["sessions"] if row["editor"] == editor and row["success"]]
        series.append((queries, data["curves"][editor]["valid"], color, "-", 1.4, label))
    for method, color, style, label in (
        ("lean", "#4D4D4D", "--", "lean (seed 0)"),
        ("raw_group_shrink", GRAY, ":", "improved GT"),
        ("raw_group_test", LIGHT_GRAY, "-.", "GT"),
    ):
        queries = [row["queries"] for row in data["references"][method]]
        series.append((queries, len(queries), color, style, 1.0, label))

    for queries, denominator, color, style, width, label in series:
        budgets = sorted({400, 2000, 32000, *queries})
        solved = np.searchsorted(sorted(queries), budgets, side="right") / denominator
        ax.step(budgets, solved, where="post", color=color, ls=style, lw=width, label=label)

    for budget, style, width, label in ((2000, "--", 0.7, "primary B"), (20000, "-", 0.5, "session cap")):
        ax.axvline(budget, color=GRAY, ls=style, lw=width, zorder=0)
        ax.text(budget, 1.025, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
    log_ticks(ax, [500, 1000, 2000, 5000, 10000, 20000, 30000],
              labels=["500", "1k", "2k", "5k", "10k", "20k", "30k"])
    ax.set(xlim=(400, 32000), ylim=(0, 1.04), xlabel="Query budget $B$", ylabel="Solved within budget")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    # 图例放在坐标轴下方靠右，给晚跳升的参照曲线留出空间。
    ax.legend(loc="lower right", bbox_to_anchor=(0.95, 0.03), bbox_transform=fig.transFigure,
              fontsize=6, frameon=False, ncol=2, borderaxespad=0)
    return fig


PLOTS = {
    "fig_app_ioi_methods": (ioi_methods_data, plot_ioi_methods),
    "fig_app_ioi_backup": (ioi_backup_data, plot_ioi_backup),
    "fig_app_ioi_pairs": (ioi_pairs_data, plot_ioi_pairs),
    "fig_app_coefpairs": (coefpairs_data, plot_coefpairs),
    "fig_app_traps": (traps_data, plot_traps),
    "fig_app_editor_axis": (editor_axis_data, plot_editor_axis),
    "fig_app_tools": (tools_data, plot_tools),
    "fig_app_blacktools": (blacktools_data, plot_blacktools),
    "fig_app_r5expand": (r5expand_data, plot_r5expand),
}


def main():
    data = {name: getter() for name, (getter, _) in PLOTS.items()}
    preview = DEFAULT_OUTDIR / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, (_, plot) in PLOTS.items():
            figure = plot(data[name])
            figure.savefig(DEFAULT_OUTDIR / f"{name}.pdf")
            figure.savefig(preview / f"{name}.png", dpi=300)
            plt.close(figure)
    (DEFAULT_OUTDIR / "app_llm_data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        newline="\n",  # Windows 上出图也写 LF，两台机器导出的字节一致
    )
    print(f"已生成 {len(PLOTS)} 张图。")


if __name__ == "__main__":
    main()
