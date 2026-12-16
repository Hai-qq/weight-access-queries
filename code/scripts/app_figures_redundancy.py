"""生成附录中冗余族与理论部分的 5 张图及可追溯绘图数据。"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from analyze_lower_bound import _baseline_file, _task_metrics
from paper_figures import (
    BLACKBOX,
    BLUE,
    CODE,
    DATA,
    DEFAULT_OUTDIR,
    GRAY,
    GREEN,
    LIGHT_GRAY,
    NEON_XHIGH,
    ORANGE,
    PROJECT,
    RUNS,
    SKY,
    STYLE,
    VERMILION,
    check,
    count_pair,
    fraction,
    read_json,
    read_jsonl,
    session_count,
    session_rows,
    source,
    summary_row,
)

# 干预规模由深到浅的橙色阶梯（严格区分于参考解 VERMILION 与编辑者 BLUE）。
ORANGE_DARK = "#8F4200"
ORANGE_MID = ORANGE
ORANGE_LIGHT = "#F2B830"
COMP_SCAN_COLOR = "#666666"
COMP_PAIR_COLOR = ORANGE
COMP_V2_COLOR = "#8F4200"


def _fmt_query(value: float) -> str:
    """将查询数格式化为表格一致的简洁数字（整数去 .0，千位加逗号）。"""
    fv = float(value)
    if abs(fv - round(fv)) < 1e-9:
        return f"{int(round(fv)):,}"
    return f"{fv:,.1f}"


def _sim_queries_of(row: dict) -> int:
    """从 white_sim 记录的 note 中提取 sim_queries。"""
    for part in str(row.get("note", "")).split(";"):
        item = part.strip()
        if item.startswith("sim_queries="):
            return int(item.split("=", maxsplit=1)[1])
    raise ValueError(f"缺少 sim_queries: {row['task_id']} v{row['version_idx']}")


def _ambiguous_of(row: dict) -> int:
    """从 s_scan 记录的 note 中提取作废/歧义查询数 ambiguous。"""
    for part in str(row.get("note", "")).split(";"):
        item = part.strip()
        if item.startswith("ambiguous="):
            return int(item.split("=", maxsplit=1)[1])
    raise ValueError(f"缺少 ambiguous: {row['task_id']} v{row['version_idx']} {row['method']}")


def _load_redundant_tasks() -> dict[str, tuple[dict, dict]]:
    """读取 redundant 与 redundant_r45 两个任务目录的元数据及溯源。"""
    tasks: dict[str, tuple[dict, dict]] = {}
    for directory in ("redundant", "redundant_r45"):
        path = DATA / directory / "summary.json"
        for task_id, entry in read_json(path)["tasks"].items():
            if task_id in tasks:
                raise ValueError(f"重复任务编号: {task_id}")
            tasks[task_id] = (entry, source(path, record=f"tasks.{task_id}"))
    return tasks


def sweep_data() -> dict:
    """图 1（fig_app_sweep）：L0–L2 难度扫描热图数据（替换 tab:app_sweep）。"""
    tasks_path = DATA / "sweep" / "summary.json"
    summary_path = BLACKBOX / "summary.txt"
    tasks = read_json(tasks_path)["tasks"]

    grouped: dict[tuple[str, str, int], list[tuple[dict, dict]]] = defaultdict(list)
    for row, ref in session_rows("sweep_neon"):
        task = tasks[row["task_id"]]
        if task["L"] not in {"L0", "L1", "L2"}:
            continue
        check((row["condition"], row["q"], row["model"]), ("white", 0, NEON_XHIGH), ref)
        grouped[(task["S"], task["L"], int(task["d_flag"]))].append((row, ref))

    scales = ["S1", "S2", "S3", "S4", "S5"]
    tiers = ["L0", "L1", "L2"]
    cells = []
    for decoy_flag in (0, 1):
        for scale in scales:
            for tier in tiers:
                key = (scale, tier, decoy_flag)
                rows = grouped.get(key, [])
                if not rows:
                    continue
                counts = session_count(rows)
                task_ids = sorted({row["task_id"] for row, _ in rows})
                task_entries = [tasks[tid] for tid in task_ids]
                hs = [int(t["H"]) for t in task_entries]
                ks = [int(t["k"]) for t in task_entries]
                ds = [int(t["d"]) for t in task_entries]
                log10c_vals = [math.log10(math.comb(h, k)) for h, k in zip(hs, ks, strict=True)]
                log10c_range = [round(min(log10c_vals), 4), round(max(log10c_vals), 4)]
                log10c_label = f"{min(log10c_vals):.1f}–{max(log10c_vals):.1f}"
                h_range = [min(hs), max(hs)]
                k_range = [min(ks), max(ks)]

                cell_name = f"{scale}_{tier}_d{decoy_flag}"
                match, sref = summary_row(
                    summary_path,
                    rf"^{re.escape(cell_name)}\s+(\d+)\s+(\d+-\d+)\s+(\d+-\d+)\s+([\d.]+-[\d.]+)\s+([\d.]+)\s",
                )
                check(counts["denominator"], int(match[1]), sref)
                check(f"{h_range[0]}-{h_range[1]}", match[2], sref)
                check(f"{k_range[0]}-{k_range[1]}", match[3], sref)
                check(f"{min(log10c_vals):.1f}-{max(log10c_vals):.1f}", match[4], sref)
                rate = counts["numerator"] / counts["denominator"]
                check(f"{rate:.2f}", match[5], sref)

                cells.append({
                    "scale": scale,
                    "tier": tier,
                    "decoy": decoy_flag,
                    "d_pairs": [min(ds), max(ds)],
                    "H_range": h_range,
                    "k_range": k_range,
                    "log10_comb_range": log10c_range,
                    "log10_comb_label": log10c_label,
                    "numerator": counts["numerator"],
                    "denominator": counts["denominator"],
                    "rate": rate,
                    "sessions": counts["sessions"],
                    "task_sources": [
                        source(tasks_path, record=f"tasks.{tid}", fields=["H", "k", "d"])
                        for tid in task_ids
                    ],
                    "summary_checks": [sref],
                })

    total_num = sum(c["numerator"] for c in cells)
    total_den = sum(c["denominator"] for c in cells)
    return {
        "scales": scales,
        "tiers": tiers,
        "cells": cells,
        "total": {"numerator": total_num, "denominator": total_den},
    }


def bound_data() -> dict:
    """图 2（fig_app_bound）：下界、均值场、抽象模拟与实测对比（替换 tab:app_lower_bound & tab:app_mean_field）。"""
    tasks = _load_redundant_tasks()
    lb_summary = BLACKBOX / "summary_lower_bound.txt"
    mf_note = PROJECT / "论文" / "下界命题.md"

    shrink_rows = read_jsonl(BLACKBOX / "redundant_shrink.jsonl")
    baseline_cache = {
        fname: read_jsonl(BLACKBOX / fname)
        for fname in ("redundant.jsonl", "redundant_r45.jsonl", "redundant_r45_budget100k.jsonl")
    }

    scales = ["S2", "S3", "S4"]
    rs = [2, 3, 4, 5]
    cells = []
    for scale in scales:
        for r in rs:
            cell_tasks = {
                tid: (entry, tref)
                for tid, (entry, tref) in tasks.items()
                if entry["R"] == "R1" and entry["S"] == scale and int(entry["r"]) == r
            }
            check(len(cell_tasks), 4, f"R1 {scale} r={r} 任务数")

            # 按任务重算结构指标、下界与均值场估计，并与 summary_lower_bound.txt 交叉校验。
            per_task = []
            for tid, (entry, tref) in sorted(cell_tasks.items()):
                h, k, u, d, c1, grouped, lower, mf = _task_metrics(entry)
                per_task.append({
                    "task_id": tid, "H": h, "k": k, "U": u, "d": d, "c1": c1, "H_prime": grouped,
                    "lower_bound": lower, "mean_field": mf, "source": tref,
                })
            med_h = median(x["H"] for x in per_task)
            med_k = median(x["k"] for x in per_task)
            med_u = median(x["U"] for x in per_task)
            med_d = median(x["d"] for x in per_task)
            med_c1 = median(x["c1"] for x in per_task)
            med_hp = median(x["H_prime"] for x in per_task)
            med_lb = median(x["lower_bound"] for x in per_task)
            med_mf = median(x["mean_field"] for x in per_task)

            # 实测 group testing 与 improved group testing。
            test_file = _baseline_file((scale, r))
            test_records = []
            for row, ref in baseline_cache[test_file]:
                if row["method"] == "raw_group_test" and row["task_id"] in cell_tasks and row["version_idx"] in (0, 1):
                    test_records.append({
                        "task_id": row["task_id"], "version": int(row["version_idx"]),
                        "queries": int(row["n_queries"]), "success": bool(row["success"]), "source": ref,
                    })
            shrink_records = []
            for row, ref in shrink_rows:
                if row["method"] == "raw_group_shrink" and row["task_id"] in cell_tasks and row["version_idx"] in (0, 1):
                    shrink_records.append({
                        "task_id": row["task_id"], "version": int(row["version_idx"]),
                        "queries": int(row["n_queries"]), "success": bool(row["success"]), "source": ref,
                    })
            expected_keys = sorted((tid, v) for tid in cell_tasks for v in (0, 1))
            check(sorted((x["task_id"], x["version"]) for x in test_records), expected_keys, f"{scale} r={r} test")
            check(sorted((x["task_id"], x["version"]) for x in shrink_records), expected_keys, f"{scale} r={r} shrink")

            test_med = median(x["queries"] for x in test_records)
            test_max = max(x["queries"] for x in test_records)
            test_succ = sum(x["success"] for x in test_records)
            shrink_med = median(x["queries"] for x in shrink_records)
            shrink_max = max(x["queries"] for x in shrink_records)
            shrink_succ = sum(x["success"] for x in shrink_records)

            pattern = (
                rf"^{scale} r{r} \|\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\|\s*"
                r"([-\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(\d+/\d+)\s+([\d.]+)\s+(\d+)\s*\|\s*(\d+/\d+)\s+([\d.]+)\s+(\d+)\s*\|"
            )
            match, sref = summary_row(lb_summary, pattern)
            check(float(f"{med_h:.8g}"), float(match[1]), sref)
            check(float(f"{med_k:.8g}"), float(match[2]), sref)
            check(float(f"{med_u:.8g}"), float(match[3]), sref)
            check(float(f"{med_d:.8g}"), float(match[4]), sref)
            check(float(f"{med_c1:.8g}"), float(match[5]), sref)
            check(float(f"{med_hp:.8g}"), float(match[6]), sref)
            check(float(f"{med_lb:.8g}"), float(match[7]), sref)
            check(float(f"{med_mf:.8g}"), float(match[8]), sref)
            check((test_succ, len(test_records)), fraction(match[9]), sref)
            check(test_med, float(match[10]), sref)
            check(test_max, int(match[11]), sref)
            check((shrink_succ, len(shrink_records)), fraction(match[12]), sref)
            check(shrink_med, float(match[13]), sref)
            check(shrink_max, int(match[14]), sref)

            # 抽象分组结构模拟中位数（tab:app_mean_field 的 3 个高冗余格）。
            sim_entry = None
            if (scale, r) in {("S3", 5), ("S4", 4), ("S4", 5)}:
                smatch, smref = summary_row(
                    mf_note,
                    rf"^\|\s*{scale} r{r}\s*\|\s*([\d,]+)\s*\+\s*定位\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,.]+)\s*\|",
                )
                mf_rounded = int(smatch[1].replace(",", ""))
                sim_target = int(smatch[2].replace(",", ""))
                sim_shrink = int(smatch[3].replace(",", ""))
                check(round(med_mf), mf_rounded, smref)
                check(test_med, float(smatch[4].replace(",", "")), smref)
                sim_entry = {
                    "target_only": sim_target,
                    "shrink_rule": sim_shrink,
                    "mean_field_rounded": mf_rounded,
                    "source": smref,
                }

            cells.append({
                "scale": scale,
                "r": r,
                "H": med_h,
                "k": med_k,
                "U": med_u,
                "d": med_d,
                "c1": med_c1,
                "H_prime": med_hp,
                "lower_bound": med_lb,
                "lower_bound_plotted": med_lb > 0,
                "lower_bound_status": "vacuous" if med_lb <= 0 else "positive",
                "mean_field": med_mf,
                "group_test": {
                    "numerator": test_succ, "denominator": len(test_records),
                    "median": test_med, "max": test_max, "records": test_records,
                },
                "improved": {
                    "numerator": shrink_succ, "denominator": len(shrink_records),
                    "median": shrink_med, "max": shrink_max, "records": shrink_records,
                },
                "simulation": sim_entry,
                "task_metrics": per_task,
                "summary_checks": [sref] + ([sim_entry["source"]] if sim_entry else []),
            })

    return {"scales": scales, "rs": rs, "cells": cells}


def sscan_data() -> dict:
    """图 3（fig_app_sscan）：R1、D1、RT 的干预规模扫描数据（替换 tab:app_sscan_r1 & tab:app_sscan_d1_rt）。"""
    tasks = _load_redundant_tasks()
    summary_scan = BLACKBOX / "summary_s_scan.txt"
    summary_shrink = BLACKBOX / "summary_shrink_s.txt"

    s_scan_rows = read_jsonl(BLACKBOX / "s_scan.jsonl")
    s_shrink_rows = read_jsonl(BLACKBOX / "s_scan_shrink.jsonl")
    k_shrink_rows = read_jsonl(BLACKBOX / "redundant_shrink.jsonl")
    k_base_rows = {
        fname: read_jsonl(BLACKBOX / fname)
        for fname in ("redundant.jsonl", "redundant_r45.jsonl", "redundant_r45_budget100k.jsonl")
    }

    def collect_group(cell_tasks: dict[str, tuple[dict, dict]], rows, method: str, mult: int | None):
        selected = []
        for row, ref in rows:
            tid = row["task_id"]
            if tid not in cell_tasks or row["version_idx"] not in (0, 1) or row["method"] != method:
                continue
            entry, tref = cell_tasks[tid]
            expected_s = entry["H"] - 1 if mult is None else mult * entry["k"]
            if mult != 1 and row.get("s") != expected_s:
                continue
            selected.append({
                "task_id": tid,
                "version": int(row["version_idx"]),
                "s": expected_s,
                "queries": int(row["n_queries"]),
                "success": bool(row["success"]),
                "ambiguous": _ambiguous_of(row),
                "source": ref,
                "task_source": tref,
            })
        if mult is None:
            expected_keys = sorted((tid, v) for tid in cell_tasks for v in (0, 1))
        else:
            expected_keys = sorted(
                (tid, v)
                for tid, (entry, _) in cell_tasks.items()
                if mult * entry["k"] < entry["H"]
                for v in (0, 1)
            )
        check(sorted((x["task_id"], x["version"]) for x in selected), expected_keys, f"{method} mult={mult}")
        if not selected:
            return None
        qs = [x["queries"] for x in selected]
        succ_qs = [x["queries"] for x in selected if x["success"]]
        return {
            "numerator": len(succ_qs),
            "denominator": len(selected),
            "median": median(qs),
            "success_median": median(succ_qs) if succ_qs else None,
            "max": max(qs),
            "discarded_median": median(x["ambiguous"] for x in selected),
            "records": selected,
        }

    def parse_scan_cell_line(family: str, scale: str, r: int):
        """解析 summary_s_scan.txt 中的一行（k, 2k, 4k, complement_scan, complement_pair）。"""
        match, ref = summary_row(summary_scan, rf"^\s*{family}_{scale}_r{r}\s+\S+\s+\S+\s+(.+)$")
        tokens = re.findall(r"(?:(\d+/\d+)\s+([\d.]+)\((\d+)\)\s+[\d.]+\s+([\d.]+)|(-))", match[1])
        check(len(tokens), 5, ref)
        parsed = []
        for frac_s, med_s, max_s, disc_s, dash in tokens:
            if dash:
                parsed.append(None)
            else:
                parsed.append({
                    "count": fraction(frac_s),
                    "median": float(med_s),
                    "max": int(max_s),
                    "discarded": float(disc_s),
                })
        return parsed, ref

    # 1. R1（S2–S4 × r=1–5）：group testing + improved group testing（r≥2）+ unrestricted（complement_pair）
    r1_cells = []
    for scale in ("S2", "S3", "S4"):
        for r in range(1, 6):
            cell_tasks = {
                tid: (entry, tref)
                for tid, (entry, tref) in tasks.items()
                if entry["R"] == "R1" and entry["S"] == scale and int(entry["r"]) == r
            }
            parsed, scan_ref = parse_scan_cell_line("R1", scale, r)
            k_file = _baseline_file((scale, r)) if r >= 2 else "redundant.jsonl"

            gt = {}
            for idx, (s_label, mult, src_rows) in enumerate([
                ("k", 1, k_base_rows[k_file]),
                ("2k", 2, s_scan_rows),
                ("4k", 4, s_scan_rows),
            ]):
                stat = collect_group(cell_tasks, src_rows, "raw_group_test", mult)
                exp = parsed[idx]
                if exp is None:
                    check(stat, None, scan_ref)
                else:
                    check((stat["numerator"], stat["denominator"]), exp["count"], scan_ref)
                    check(stat["median"], exp["median"], scan_ref)
                    check(stat["max"], exp["max"], scan_ref)
                    check(stat["discarded_median"], exp["discarded"], scan_ref)
                gt[s_label] = stat

            unres = collect_group(cell_tasks, s_scan_rows, "complement_pair", None)
            exp_u = parsed[4]
            check((unres["numerator"], unres["denominator"]), exp_u["count"], scan_ref)
            check(unres["median"], exp_u["median"], scan_ref)
            check(unres["max"], exp_u["max"], scan_ref)

            imp = {"k": None, "2k": None, "4k": None}
            checks = [scan_ref]
            if r >= 2:
                smatch, shrink_ref = summary_row(summary_shrink, rf"^{scale} r{r} \| (.+)$")
                checks.append(shrink_ref)
                cols = [c.strip() for c in smatch[1].split("|")]
                # cols: [H, k, s=k test, s=k shrink, s=2k test, s=2k shrink, s=4k test, s=4k shrink, ratio]
                for col_idx, (s_label, mult, src_rows) in [
                    (3, ("k", 1, k_shrink_rows)),
                    (5, ("2k", 2, s_shrink_rows)),
                    (7, ("4k", 4, s_shrink_rows)),
                ]:
                    stat = collect_group(cell_tasks, src_rows, "raw_group_shrink", mult)
                    col_text = cols[col_idx]
                    if col_text == "跳过":
                        check(stat, None, shrink_ref)
                    else:
                        f_str, m_str = col_text.split()
                        check((stat["numerator"], stat["denominator"]), fraction(f_str), shrink_ref)
                        check(stat["success_median"], float(m_str), shrink_ref)
                    imp[s_label] = stat

            hs = [entry["H"] for entry, _ in cell_tasks.values()]
            ks = [entry["k"] for entry, _ in cell_tasks.values()]
            r1_cells.append({
                "family": "R1",
                "scale": scale,
                "r": r,
                "H_range": [min(hs), max(hs)],
                "k_range": [min(ks), max(ks)],
                "group_test": gt,
                "improved": imp,
                "unrestricted": unres,
                "summary_checks": checks,
            })

    # 2. D1 和 RT（S2–S3 × r=1–2）：group testing across s ∈ {k, 2k, 4k}
    d1_rt_cells = {}
    for family in ("D1", "RT"):
        fam_list = []
        for scale in ("S2", "S3"):
            for r in (1, 2):
                cell_tasks = {
                    tid: (entry, tref)
                    for tid, (entry, tref) in tasks.items()
                    if entry["R"] == family and entry["S"] == scale and int(entry["r"]) == r
                }
                parsed, scan_ref = parse_scan_cell_line(family, scale, r)
                gt = {}
                for idx, (s_label, mult, src_rows) in enumerate([
                    ("k", 1, k_base_rows["redundant.jsonl"]),
                    ("2k", 2, s_scan_rows),
                    ("4k", 4, s_scan_rows),
                ]):
                    stat = collect_group(cell_tasks, src_rows, "raw_group_test", mult)
                    exp = parsed[idx]
                    if exp is None:
                        check(stat, None, scan_ref)
                    else:
                        check((stat["numerator"], stat["denominator"]), exp["count"], scan_ref)
                        check(stat["median"], exp["median"], scan_ref)
                        check(stat["max"], exp["max"], scan_ref)
                        check(stat["discarded_median"], exp["discarded"], scan_ref)
                    gt[s_label] = stat
                hs = [entry["H"] for entry, _ in cell_tasks.values()]
                ks = [entry["k"] for entry, _ in cell_tasks.values()]
                fam_list.append({
                    "family": family,
                    "scale": scale,
                    "r": r,
                    "H_range": [min(hs), max(hs)],
                    "k_range": [min(ks), max(ks)],
                    "group_test": gt,
                    "summary_checks": [scan_ref],
                })
        d1_rt_cells[family] = fam_list

    return {"R1": r1_cells, "D1": d1_rt_cells["D1"], "RT": d1_rt_cells["RT"]}


def complement_data() -> dict:
    """图 4（fig_app_complement）：不限 s 的三种补集方法数据（替换 tab:app_sscan_comp）。"""
    tasks = _load_redundant_tasks()
    summary_scan = BLACKBOX / "summary_s_scan.txt"
    summary_v2 = BLACKBOX / "summary_s_scan_v2.txt"

    s_scan_rows = read_jsonl(BLACKBOX / "s_scan.jsonl")
    s_v2_rows = read_jsonl(BLACKBOX / "s_scan_v2.jsonl")

    cell_order = (
        [("R1", s, r) for s in ("S2", "S3", "S4") for r in range(1, 6)]
        + [("D1", s, r) for s in ("S2", "S3") for r in (1, 2)]
        + [("RT", s, r) for s in ("S2", "S3") for r in (1, 2)]
    )
    methods_spec = [
        ("complement_scan", s_scan_rows),
        ("complement_pair", s_scan_rows),
        ("complement_pair_v2", s_v2_rows),
    ]

    rows_out = []
    for family, scale, r in cell_order:
        cell_tasks = {
            tid: (entry, tref)
            for tid, (entry, tref) in tasks.items()
            if entry["R"] == family and entry["S"] == scale and int(entry["r"]) == r
        }
        expected_keys = sorted((tid, v) for tid in cell_tasks for v in (0, 1))

        # 校验 summary_s_scan.txt（complement_scan, complement_pair）与 summary_s_scan_v2.txt（complement_pair_v2）
        m1, ref1 = summary_row(summary_scan, rf"^\s*{family}_{scale}_r{r}\s+\S+\s+\S+\s+(.+)$")
        t1 = re.findall(r"(?:(\d+/\d+)\s+([\d.]+)\((\d+)\)\s+[\d.]+\s+([\d.]+)|(-))", m1[1])
        check(len(t1), 5, ref1)

        m2, ref2 = summary_row(summary_v2, rf"^\s*{family}_{scale}_r{r}\s+\S+\s+\S+\s+(.+)$")
        t2 = re.findall(r"(\d+/\d+)\s+([\d.]+)\((\d+)\)\s+[\d.]+\s+([\d.]+)", m2[1])
        check(len(t2), 2, ref2)

        expected_summary = {
            "complement_scan": (t1[3][:4], ref1),
            "complement_pair": (t1[4][:4], ref1),
            "complement_pair_v2": (t2[1], ref2),
        }

        method_data = {}
        for method_name, raw_rows in methods_spec:
            selected = []
            for row, ref in raw_rows:
                tid = row["task_id"]
                if tid not in cell_tasks or row["version_idx"] not in (0, 1) or row["method"] != method_name:
                    continue
                entry, tref = cell_tasks[tid]
                h = int(entry["H"])
                q = int(row["n_queries"])
                selected.append({
                    "task_id": tid,
                    "version": int(row["version_idx"]),
                    "H": h,
                    "queries": q,
                    "queries_over_H": q / h,
                    "success": bool(row["success"]),
                    "ambiguous": _ambiguous_of(row),
                    "source": ref,
                    "task_source": tref,
                })
            check(sorted((x["task_id"], x["version"]) for x in selected), expected_keys, f"{family}_{scale}_r{r} {method_name}")
            succ = sum(x["success"] for x in selected)
            med_q = median(x["queries"] for x in selected)
            max_q = max(x["queries"] for x in selected)
            med_amb = median(x["ambiguous"] for x in selected)
            med_ratio = median(x["queries_over_H"] for x in selected)

            (exp_frac, exp_med, exp_max, exp_amb), exp_ref = expected_summary[method_name]
            check((succ, len(selected)), fraction(exp_frac), exp_ref)
            check(med_q, float(exp_med), exp_ref)
            check(max_q, int(exp_max), exp_ref)
            check(med_amb, float(exp_amb), exp_ref)

            method_data[method_name] = {
                "numerator": succ,
                "denominator": len(selected),
                "median": med_q,
                "max": max_q,
                "ambiguous_median": med_amb,
                "median_queries_over_H": med_ratio,
                "min_queries_over_H": min(x["queries_over_H"] for x in selected),
                "max_queries_over_H": max(x["queries_over_H"] for x in selected),
                "records": selected,
            }

        hs = [entry["H"] for entry, _ in cell_tasks.values()]
        ks = [entry["k"] for entry, _ in cell_tasks.values()]
        rows_out.append({
            "family": family,
            "scale": scale,
            "r": r,
            "H_range": [min(hs), max(hs)],
            "k_range": [min(ks), max(ks)],
            "methods": method_data,
            "summary_checks": [ref1, ref2],
        })

    return {"cells": rows_out}


def baselines_data() -> dict:
    """图 5（fig_app_baselines）：全部冗余族在 s=k 时的五种基线（替换 tab:app_sscan_baselines）。"""
    methods = ("raw_scan", "acc_greedy", "raw_group_test", "raw_attrib", "white_sim")
    sources_spec = [
        ("redundant", "redundant.jsonl", "summary_redundant.txt"),
        ("redundant_r45", "redundant_r45.jsonl", "summary_redundant_r45.txt"),
    ]

    cells_map: dict[tuple[str, str, int], dict] = {}
    for dname, jname, sname in sources_spec:
        tasks_path = DATA / dname / "summary.json"
        tasks = read_json(tasks_path)["tasks"]
        summary_path = BLACKBOX / sname
        raw_rows = read_jsonl(BLACKBOX / jname)

        by_cell_method: dict[tuple[str, str, int], dict[str, list[tuple[dict, dict]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        entries_by_cell: dict[tuple[str, str, int], list[tuple[str, dict]]] = defaultdict(list)
        for tid, entry in sorted(tasks.items()):
            entries_by_cell[(str(entry["S"]), str(entry["R"]), int(entry["r"]))].append((tid, entry))
        for row, ref in raw_rows:
            entry = tasks[row["task_id"]]
            cell_key = (str(entry["S"]), str(entry["R"]), int(entry["r"]))
            by_cell_method[cell_key][row["method"]].append((row, ref))

        for cell_key in sorted(by_cell_method):
            scale, family, r = cell_key
            cell_entries = entries_by_cell[cell_key]
            match, sref = summary_row(
                summary_path,
                rf"^\s*{scale}_{family}_r{r}\s+(\d+)\s+([\d.]+)\s+[\d.]+\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+(.+)$",
            )
            check(len(cell_entries), int(match[1]), sref)
            med_h = median(entry["H"] for _, entry in cell_entries)
            med_k = median(entry["k"] for _, entry in cell_entries)
            check(med_h, float(match[2]), sref)
            check(med_k, float(match[3]), sref)

            method_tokens = match[4].split()
            check(len(method_tokens), len(methods), sref)

            method_stats = {}
            for method_name, token in zip(methods, method_tokens, strict=True):
                recs = by_cell_method[cell_key][method_name]
                records_out = []
                for row, ref in recs:
                    q = _sim_queries_of(row) if method_name == "white_sim" else int(row["n_queries"])
                    records_out.append({
                        "task_id": row["task_id"],
                        "version": int(row["version_idx"]),
                        "queries": q,
                        "success": bool(row["success"]),
                        "source": ref,
                    })
                succ = sum(x["success"] for x in records_out)
                den = len(records_out)
                rate = succ / den
                qs = [x["queries"] for x in records_out]
                med_q = median(qs)
                max_q = max(qs)

                parts = token.split("/")
                check(f"{rate:.2f}", parts[0], sref)
                check(med_q, float(parts[1]), sref)
                if method_name != "white_sim":
                    check(max_q, int(parts[2]), sref)

                method_stats[method_name] = {
                    "numerator": succ,
                    "denominator": den,
                    "rate": rate,
                    "median": med_q,
                    "max": None if method_name == "white_sim" else max_q,
                    "records": records_out,
                }

            cells_map[cell_key] = {
                "scale": scale,
                "family": family,
                "r": r,
                "n_tasks": len(cell_entries),
                "H": med_h,
                "k": med_k,
                "methods": method_stats,
                "task_sources": [source(tasks_path, record=f"tasks.{tid}") for tid, _ in cell_entries],
                "summary_checks": [sref],
            }

    # 按表格原序（Scale -> Family -> r）排序存储
    ordered = [cells_map[k] for k in sorted(cells_map)]
    return {"methods": list(methods), "cells": ordered}


# ==============================================================================
# 绘图函数
# ==============================================================================

def _panel_title(ax, label: str, title: str, *, y: float = 1.04, fontsize: float = 7.5):
    """统一的面板标题：粗体 (a)/(b) 加短标题。"""
    ax.text(0.0, y, f"{label}  {title}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=fontsize, fontweight="bold")


def plot_app_sweep(data: dict):
    """图 1：L0–L2 难度扫描两块热图（全宽 6.75 × 2.05 in）。"""
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(6.75, 2.05))
    pw, ph = fig.get_size_inches() * 72

    # 精确布局：底部为 Tier 标签与说明行留足间距，避免重叠
    ax_left = fig.add_axes((38 / pw, 37 / ph, 192 / pw, 92 / ph))
    ax_right = fig.add_axes((246 / pw, 37 / ph, 192 / pw, 92 / ph))
    cax = fig.add_axes((448 / pw, 37 / ph, 8 / pw, 92 / ph))

    scales = data["scales"]
    tiers = data["tiers"]
    lookup = {(c["scale"], c["tier"], c["decoy"]): c for c in data["cells"]}
    cmap = plt.get_cmap("cividis")
    norm = Normalize(vmin=0.0, vmax=1.0)

    for ax, decoy, label, title in (
        (ax_left, 0, "(a)", "No decoy ($d = 0$)"),
        (ax_right, 1, "(b)", r"With decoys ($d = \lceil H_{\mathrm{base}}/4 \rceil$)"),
    ):
        n_rows, n_cols = len(scales), len(tiers)
        ax.set_xlim(0, n_cols)
        ax.set_ylim(n_rows, 0)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)
            spine.set_color("#888888")

        for r_idx, scale in enumerate(scales):
            for c_idx, tier in enumerate(tiers):
                cell = lookup.get((scale, tier, decoy))
                if cell is None:
                    ax.add_patch(Rectangle((c_idx, r_idx), 1, 1, facecolor="#FAFAFA",
                                           edgecolor="#DCDCDC", linewidth=0.6))
                    ax.text(c_idx + 0.5, r_idx + 0.5, "—", ha="center", va="center",
                            fontsize=6.5, color="#888888")
                    continue
                rate = cell["rate"]
                bg = cmap(norm(rate))
                ax.add_patch(Rectangle((c_idx, r_idx), 1, 1, facecolor=bg,
                                       edgecolor="white", linewidth=1.0))
                dark = rate < 0.55
                main_color = "#FFFFFF" if dark else "#1A1A1A"
                sub_color = "#E0E0E0" if dark else "#454545"
                ax.text(c_idx + 0.12, r_idx + 0.36, f"{cell['numerator']}/{cell['denominator']}",
                        ha="left", va="center", fontsize=6.5, fontweight="bold", color=main_color)
                ax.text(c_idx + 0.93, r_idx + 0.77, cell["log10_comb_label"],
                        ha="right", va="center", fontsize=6.0, color=sub_color)

        ax.set_xticks([i + 0.5 for i in range(n_cols)], tiers)
        ax.set_yticks([i + 0.5 for i in range(n_rows)], scales if decoy == 0 else [])
        ax.tick_params(length=0, pad=2.5)
        ax.set_xlabel("Tier", labelpad=2.5)
        if decoy == 0:
            ax.set_ylabel("Scale", labelpad=4)
        _panel_title(ax, label, title, y=1.06, fontsize=7.5)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["0", "0.5", "1"])
    cbar.ax.tick_params(labelsize=6.5, length=2, pad=2)
    cbar.set_label("Success rate", fontsize=7, labelpad=3)
    cbar.outline.set_linewidth(0.6)

    fig.text(38 / pw, 3 / ph,
             r"Cell text: succeeded/sessions (top-left) and $\log_{10} \binom{H}{k}$ range (bottom-right); "
             r"total 168/168 across 21 cells.",
             ha="left", va="bottom", fontsize=6.0, color="#444444")
    return fig


def plot_app_bound(data: dict):
    """图 2：下界、均值场估计、抽象模拟与实测分组测试（全宽 6.75 × 2.0 in）。"""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.0), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.195, top=0.765, wspace=0.10)

    by_scale = defaultdict(list)
    for cell in data["cells"]:
        by_scale[cell["scale"]].append(cell)

    sim_target_color = "#333333"
    sim_shrink_color = "#8C8C8C"
    mf_color = "#666666"

    for idx, (ax, scale, panel_lbl) in enumerate(zip(axes, data["scales"], ("(a)", "(b)", "(c)"), strict=True)):
        rows = sorted(by_scale[scale], key=lambda c: c["r"])
        rs = [c["r"] for c in rows]
        u_med = rows[0]["U"]
        d_med = int(rows[0]["d"])

        ax.set_yscale("log")
        ax.set_xlim(1.50, 5.50)
        ax.set_xticks(rs, [str(r) for r in rs])
        ax.set_yticks([1e-1, 1, 1e1, 1e2, 1e3, 1e4])
        # 下限略低于 1e-1，使画在 10^-1 处的空心倒三角与 <=0 标注完整落于轴内且不压底轴线
        ax.set_ylim(0.055, 42000)
        ax.minorticks_off()
        ax.grid(axis="y", color="#EFEFEF", linewidth=0.5, zorder=0)
        ax.set_xlabel(r"Redundancy $r$", labelpad=2)
        if idx == 0:
            ax.set_ylabel("Ablation queries", labelpad=3)
        _panel_title(ax, panel_lbl, rf"{scale} ($U={u_med:g},\ d={d_med}$)", y=1.045, fontsize=7.3)

        # 改进分组测试（ORANGE 实线 + 空心方块），略右偏移
        x_imp = [r + 0.08 for r in rs]
        y_imp = [c["improved"]["median"] for c in rows]
        ax.plot(x_imp, y_imp, "-", color=ORANGE, lw=1.1, zorder=3)
        ax.plot(x_imp, y_imp, "s", mfc="white", mec=ORANGE, mew=0.95, ms=4.0, zorder=4)

        # 实测分组测试（ORANGE 空心圆），略左偏移
        x_gt = [r - 0.08 for r in rs]
        y_gt = [c["group_test"]["median"] for c in rows]
        ax.plot(x_gt, y_gt, "o", mfc="white", mec=ORANGE, mew=0.95, ms=4.3, zorder=4)

        # 均值场估计（灰色空心菱形），与分组测试对齐左侧以避免在 S4 r=5 紧贴改进算法方块
        x_mf = [r - 0.08 for r in rs]
        y_mf = [c["mean_field"] for c in rows]
        ax.plot(x_mf, y_mf, "D", mfc="white", mec=mf_color, mew=0.85, ms=3.7, zorder=3)

        # 下界（τ=1/2）：正值画短横线；≤0 的平凡下界在 10^-1 处画空心向下三角并标 <=0
        for c in rows:
            if c["lower_bound_plotted"]:
                ax.plot(c["r"], c["lower_bound"], "_", color=ORANGE, ms=7.2, mew=1.55, zorder=4)
            else:
                ax.plot(c["r"], 1e-1, "v", mfc="white", mec=ORANGE, mew=0.95, ms=3.8, zorder=4)
                ax.text(c["r"] + 0.13, 1e-1, r"$\leq 0$", ha="left", va="center",
                        fontsize=6.0, color=ORANGE, zorder=4)

        # 抽象分组结构模拟中位数（灰色小点，两种灰度），略右偏于实测点以便对照
        for c in rows:
            sim = c["simulation"]
            if sim is not None:
                ax.plot(c["r"] + 0.24, sim["target_only"], "o", color=sim_target_color,
                        ms=3.1, mew=0, zorder=5)
                ax.plot(c["r"] + 0.24, sim["shrink_rule"], "o", color=sim_shrink_color,
                        ms=3.1, mew=0, zorder=5)

    handles = [
        Line2D([], [], marker="_", linestyle="none", color=ORANGE, ms=7.2, mew=1.55,
               label=r"Lower bound ($\tau=1/2$)"),
        Line2D([], [], marker="v", linestyle="none", mfc="white", mec=ORANGE, mew=0.95, ms=3.8,
               label=r"bound $\leq 0$ (vacuous)"),
        Line2D([], [], marker="D", linestyle="none", mfc="white", mec=mf_color, mew=0.85, ms=3.7,
               label="Mean-field (samp.)"),
        Line2D([], [], marker="o", linestyle="none", color=sim_target_color, ms=3.3,
               label="Sim. (target only)"),
        Line2D([], [], marker="o", linestyle="none", color=sim_shrink_color, ms=3.3,
               label="Sim. (shrink rule)"),
        Line2D([], [], marker="o", linestyle="none", mfc="white", mec=ORANGE, mew=0.95, ms=4.2,
               label="Group testing"),
        Line2D([], [], marker="s", linestyle="-", color=ORANGE, lw=1.1, mfc="white",
               mec=ORANGE, mew=0.95, ms=3.9, label="Improved"),
    ]
    fig.legend(
        handles=handles, ncols=7, loc="upper center", bbox_to_anchor=(0.505, 0.99),
        fontsize=6.0, handlelength=1.15, handletextpad=0.25, columnspacing=0.60, borderaxespad=0,
    )
    return fig


def plot_app_sscan(data: dict):
    """图 3：干预规模扫描 2×3 网格（全宽 6.75 × 3.45 in）。"""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(6.75, 3.45))
    gs = fig.add_gridspec(2, 3, left=0.08, right=0.985, bottom=0.115, top=0.925,
                          wspace=0.12, hspace=0.38)

    r1_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax in r1_axes[1:]:
        ax.sharey(r1_axes[0])
        ax.tick_params(labelleft=False)
    d1_ax = fig.add_subplot(gs[1, 0])
    rt_ax = fig.add_subplot(gs[1, 1], sharey=d1_ax)
    rt_ax.tick_params(labelleft=False)
    leg_ax = fig.add_subplot(gs[1, 2])
    leg_ax.set_axis_off()

    s_styles = [
        ("k", ORANGE_DARK, "o", -0.14),
        ("2k", ORANGE_MID, "s", 0.00),
        ("4k", ORANGE_LIGHT, "^", 0.14),
    ]

    def draw_series(ax, xs, stats_list, *, color, marker, linestyle, filled, budget=20000, zorder=3):
        """画中位数折线、到最大值的竖线，以及可能出现的截尾箭头。"""
        valid_x, valid_y = [], []
        for x, st_row in zip(xs, stats_list, strict=True):
            if st_row is None:
                continue
            med = st_row["median"]
            qmax = st_row["max"]
            censored = st_row["numerator"] < st_row["denominator"]
            if censored:
                ax.plot(x, budget, marker, mfc="white", mec=color, mew=0.9, ms=3.7, zorder=zorder + 1)
                ax.annotate("", (x, budget * 2.2), xytext=(x, budget),
                            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.75,
                                        "shrinkA": 0, "shrinkB": 0, "mutation_scale": 5.5})
                ax.annotate(f"{st_row['numerator']}/{st_row['denominator']}", (x, budget * 2.3),
                            ha="center", va="bottom", fontsize=6, color=color)
                continue
            valid_x.append(x)
            valid_y.append(med)
            if qmax > med:
                ax.vlines(x, med, qmax, color=color, lw=0.75, alpha=0.85, zorder=zorder - 0.5)
        if valid_x:
            ax.plot(valid_x, valid_y, linestyle=linestyle, color=color, lw=0.95, zorder=zorder)
            ax.plot(
                valid_x, valid_y, marker=marker, linestyle="none",
                mfc=color if filled else "white", mec=color,
                mew=0.85, ms=3.5 if filled else 3.6, zorder=zorder + 0.5,
            )

    # 第一行：R1 的 S2、S3、S4
    r1_by_scale = defaultdict(list)
    for cell in data["R1"]:
        r1_by_scale[cell["scale"]].append(cell)

    for idx, (ax, scale, plbl) in enumerate(zip(r1_axes, ("S2", "S3", "S4"), ("(a)", "(b)", "(c)"), strict=True)):
        cells = sorted(r1_by_scale[scale], key=lambda c: c["r"])
        rs = [c["r"] for c in cells]
        ax.set_yscale("log")
        ax.set_ylim(14, 62000)
        ax.set_xlim(0.55, 5.45)
        ax.set_xticks(rs, [str(r) for r in rs])
        ax.set_yticks([1e2, 1e3, 1e4])
        ax.minorticks_off()
        ax.grid(axis="y", color="#EFEFEF", linewidth=0.5, zorder=0)
        ax.set_xlabel(r"Redundancy $r$", labelpad=2)
        if idx == 0:
            ax.set_ylabel("Ablation queries", labelpad=3)
        _panel_title(ax, plbl, f"R1, {scale}", y=1.04, fontsize=7.5)

        # 不限 s（成对补集扫描）：GRAY 虚线
        u_stats = [c["unrestricted"] for c in cells]
        ax.plot(rs, [u["median"] for u in u_stats], linestyle="--", color=GRAY, lw=0.95, zorder=2)
        for r_val, u in zip(rs, u_stats, strict=True):
            if u["max"] > u["median"]:
                ax.vlines(r_val, u["median"], u["max"], color=GRAY, lw=0.65, zorder=1.8)
        ax.plot(rs, [u["median"] for u in u_stats], "D", mfc=GRAY, mec=GRAY, ms=2.6, zorder=2.2)

        # s=k, 2k, 4k：实心=分组测试（实线），空心=改进分组测试（点虚线，微小水平偏移）
        for s_label, color, marker, dx in s_styles:
            draw_series(
                ax, [r + dx - 0.035 for r in rs], [c["group_test"][s_label] for c in cells],
                color=color, marker=marker, linestyle="-", filled=True, zorder=3.5,
            )
            draw_series(
                ax, [r + dx + 0.035 for r in rs], [c["improved"][s_label] for c in cells],
                color=color, marker=marker, linestyle=":", filled=False, zorder=4.0,
            )

    # 第二行：D1 和 RT（左半区 S2 r=1,2；右半区 S3 r=1,2；共享与第一行一致的橙色阶梯）
    x_positions = [0.0, 1.0, 2.35, 3.35]
    for idx, (ax, family, plbl, title) in enumerate([
        (d1_ax, "D1", "(d)", "D1 (constructed decoys)"),
        (rt_ax, "RT", "(e)", "RT (trained redundancy)"),
    ]):
        cells = data[family]  # 顺序：S2 r1, S2 r2, S3 r1, S3 r2
        ax.set_yscale("log")
        ax.set_ylim(38, 7500)
        ax.set_xlim(-0.55, 3.90)
        ax.set_xticks(x_positions, [r"$r{=}1$", r"$r{=}2$", r"$r{=}1$", r"$r{=}2$"])
        ax.set_yticks([1e2, 1e3])
        ax.minorticks_off()
        ax.grid(axis="y", color="#EFEFEF", linewidth=0.5, zorder=0)
        ax.axvline(1.675, color="#DDDDDD", lw=0.7, ls="--", zorder=1)
        ax.text(0.5, -0.19, "S2", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.0, fontweight="bold")
        ax.text(2.85, -0.19, "S3", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.0, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Ablation queries", labelpad=3)
        _panel_title(ax, plbl, title, y=1.04, fontsize=7.5)

        for s_label, color, marker, dx in s_styles:
            # S2 和 S3 之间断开连线，各自内部连 r=1 -> r=2
            for seg_idx in ((0, 1), (2, 3)):
                seg_x = [x_positions[i] + dx for i in seg_idx]
                seg_stats = [cells[i]["group_test"][s_label] for i in seg_idx]
                draw_series(
                    ax, seg_x, seg_stats, color=color, marker=marker,
                    linestyle="-", filled=True, zorder=3.5,
                )

    # 第三格（右下）：整图图例与说明
    legend_handles = [
        Line2D([], [], color=ORANGE_DARK, lw=1.0, marker="o", mfc=ORANGE_DARK, mec=ORANGE_DARK,
               ms=3.6, label=r"$s = k$ (group test)"),
        Line2D([], [], color=ORANGE_MID, lw=1.0, marker="s", mfc=ORANGE_MID, mec=ORANGE_MID,
               ms=3.6, label=r"$s = 2k$ (group test)"),
        Line2D([], [], color=ORANGE_LIGHT, lw=1.0, marker="^", mfc=ORANGE_LIGHT, mec=ORANGE_LIGHT,
               ms=3.8, label=r"$s = 4k$ (group test)"),
        Line2D([], [], color=ORANGE_DARK, lw=0.95, ls=":", marker="o", mfc="white", mec=ORANGE_DARK,
               mew=0.85, ms=3.6, label=r"Improved ($r \geq 2$, open, same $s$ color)"),
        Line2D([], [], color=GRAY, lw=0.95, ls="--", marker="D", mfc=GRAY, mec=GRAY,
               ms=2.8, label=r"$s$ unrestricted (R1 only)"),
    ]
    leg_ax.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(0.0, 1.02),
        fontsize=6.2, handlelength=1.7, handletextpad=0.45, labelspacing=0.45, borderaxespad=0,
    )
    leg_ax.text(
        0.02, 0.04,
        "Markers: cell medians.\nVertical bars: median to max.\nAll shown cells solved 100%\n"
        "(S4 R1 r=5, s=k: 100k budget).",
        transform=leg_ax.transAxes, ha="left", va="bottom", fontsize=6.0, color="#444444",
        linespacing=1.35,
    )
    return fig


def plot_app_complement(data: dict):
    """图 4：不限 s 的三种补集方法横向点图（单栏 3.25 × 3.40 in）。"""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(3.25, 3.40))
    pw, ph = fig.get_size_inches() * 72
    # 左侧留给族名与行标签，右侧留给等宽右对齐的三列成功数（Comp. / Pair. / Post-hoc）
    ax_left_pt = 46.0
    ax_width_pt = 102.0
    ax_bottom_pt = 23.0
    ax_height_pt = 188.0
    ax = fig.add_axes((ax_left_pt / pw, ax_bottom_pt / ph, ax_width_pt / pw, ax_height_pt / ph))

    cells = data["cells"]
    # 计算每行 y 坐标（从上到下，族之间多留 0.55 行间距）
    ys = []
    group_seps = []
    group_spans = defaultdict(list)
    cur_y = 0.0
    prev_fam = None
    for cell in cells:
        fam = cell["family"]
        if prev_fam is not None and fam != prev_fam:
            group_seps.append(cur_y - 0.225)
            cur_y += 0.55
        ys.append(cur_y)
        group_spans[fam].append(cur_y)
        cur_y += 1.0
        prev_fam = fam

    ax.set_xlim(0.95, 1.72)
    ax.set_ylim(cur_y - 0.45, -0.55)
    ax.axvline(1.0, color="#D8D8D8", lw=0.65, ls="--", zorder=0)
    ax.set_xticks([1.0, 1.2, 1.4, 1.6])
    ax.set_xlabel(r"Median queries / $H$", labelpad=2)
    ax.set_yticks(ys, [f"{c['scale']} r={c['r']}" for c in cells])
    ax.tick_params(axis="y", length=0, pad=2.5, labelsize=6.0)
    ax.tick_params(axis="x", labelsize=6.5)

    for sep_y in group_seps:
        ax.axhline(sep_y, color="#CCCCCC", lw=0.6, zorder=0)

    # 左侧族名标签（固定放在最左侧，避免撞到刻度文字）
    fam_x_axes = (15.5 - ax_left_pt) / ax_width_pt
    for fam, span in group_spans.items():
        mid_y = 0.5 * (min(span) + max(span))
        ax.text(fam_x_axes, mid_y, fam, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=6.5, fontweight="bold", color="#222222")

    # 三种方法：同行内上下错开（约 0.26 行高），并对应右侧等宽右对齐的三列成功数
    col_right_pts = (177.0, 204.0, 231.0)
    col_x_axes = [(x_pt - ax_left_pt) / ax_width_pt for x_pt in col_right_pts]
    method_styles = [
        ("complement_scan", "Comp.", "o", COMP_SCAN_COLOR, -0.26, 2.05, 3.0),
        ("complement_pair", "Pair.", "s", COMP_PAIR_COLOR, 0.00, 1.95, 3.2),
        ("complement_pair_v2", "Post-hoc", "D", COMP_V2_COLOR, 0.26, 1.75, 3.1),
    ]

    # 右侧三列列头（与每列右对齐，颜色同对应方法，位于 ax 顶缘略上方，不撞图例）
    header_y = -0.68
    for (_, header, _, color, _, _, _), col_x in zip(method_styles, col_x_axes, strict=True):
        ax.text(col_x, header_y, header, transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=6.0, fontweight="bold", color=color)

    for y, cell in zip(ys, cells, strict=True):
        ax.axhline(y, color="#F3F3F3", lw=0.45, zorder=0)
        for (mname, _, marker, color, dy, ms, zord), col_x in zip(method_styles, col_x_axes, strict=True):
            m = cell["methods"][mname]
            solved_all = m["numerator"] == m["denominator"]
            ax.plot(
                m["median_queries_over_H"], y + dy, marker=marker,
                mfc=color if solved_all else "white", mec=color,
                mew=0.65, ms=ms, zorder=zord,
            )
            ax.text(
                col_x, y, f"{m['numerator']}/{m['denominator']}",
                transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=6.0, color=color,
            )

    handles = [
        Line2D([], [], marker="o", linestyle="none", mfc=COMP_SCAN_COLOR, mec=COMP_SCAN_COLOR,
               ms=3.3, label="Comp. scan"),
        Line2D([], [], marker="s", linestyle="none", mfc=COMP_PAIR_COLOR, mec=COMP_PAIR_COLOR,
               ms=3.2, label="Pairwise"),
        Line2D([], [], marker="D", linestyle="none", mfc=COMP_V2_COLOR, mec=COMP_V2_COLOR,
               ms=3.1, label="Post-hoc"),
        Line2D([], [], marker="o", linestyle="none", mfc="white", mec="#444444",
               mew=0.75, ms=3.3, label="Open: <100% solved"),
    ]
    fig.legend(
        handles=handles, ncols=2, loc="upper left", bbox_to_anchor=(0.02, 0.995),
        fontsize=6.0, handlelength=1.1, handletextpad=0.3, columnspacing=0.9,
        labelspacing=0.25, borderaxespad=0,
    )
    return fig


def plot_app_baselines(data: dict):
    """图 5：全部冗余族在 s=k 时的五种基线热图（全宽 6.75 × 2.85 in，按族分两列）。"""
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(6.75, 2.85))
    pw, ph = fig.get_size_inches() * 72

    methods = data["methods"]
    method_labels = ["Single-\nunit", "Greedy\nacc.", "Group\ntest", "Leakage\nscore", "White-box\nsim."]

    # 按族分两列：左列 R1（15 行），右列 R0 / D1 / DT / RT（19 行）
    r1_rows = sorted(
        [c for c in data["cells"] if c["family"] == "R1"],
        key=lambda c: (c["scale"], c["r"]),
    )
    fam_order = {"R0": 0, "D1": 1, "DT": 2, "RT": 3}
    other_rows = sorted(
        [c for c in data["cells"] if c["family"] != "R1"],
        key=lambda c: (fam_order[c["family"]], c["scale"], c["r"]),
    )
    check(len(r1_rows), 15, "R1 行数")
    check(len(other_rows), 19, "其他族行数")

    row_h = 8.7  # 每行 8.7 pt，6 pt 字体上下留白充裕
    top_y = ph - 32.0
    col_w = 184.0

    ax_left = fig.add_axes((40 / pw, (top_y - 15 * row_h) / ph, col_w / pw, (15 * row_h) / ph))
    ax_right = fig.add_axes((294 / pw, (top_y - 19 * row_h) / ph, col_w / pw, (19 * row_h) / ph))
    # 左块下方空出 4 行高度，放置横向色条与简明说明
    cax = fig.add_axes((40 / pw, 24 / ph, 134 / pw, 7 / ph))

    cmap = plt.get_cmap("cividis")
    norm = Normalize(vmin=0.0, vmax=1.0)

    def draw_heatmap(ax, rows, label_prefix, title, group_key, row_label_fn, title_shift_pt):
        n_rows, n_cols = len(rows), len(methods)
        ax.set_xlim(0, n_cols)
        ax.set_ylim(n_rows, 0)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)
            spine.set_color("#888888")

        for r_idx, cell in enumerate(rows):
            for c_idx, mname in enumerate(methods):
                m = cell["methods"][mname]
                rate = m["rate"]
                bg = cmap(norm(rate))
                ax.add_patch(Rectangle((c_idx, r_idx), 1, 1, facecolor=bg,
                                       edgecolor="white", linewidth=0.55))
                if m["numerator"] == 0:
                    txt = "—"
                    tcolor = "#CCCCCC"
                else:
                    txt = _fmt_query(m["median"])
                    tcolor = "#FFFFFF" if rate < 0.55 else "#1A1A1A"
                ax.text(c_idx + 0.5, r_idx + 0.52, txt, ha="center", va="center",
                        fontsize=6.0, color=tcolor)

        # 组间细分隔线
        for r_idx in range(1, n_rows):
            if group_key(rows[r_idx]) != group_key(rows[r_idx - 1]):
                ax.axhline(r_idx, color="white", lw=1.4, zorder=4)

        ax.xaxis.tick_top()
        ax.set_xticks([i + 0.5 for i in range(n_cols)], method_labels)
        ax.tick_params(axis="x", length=0, pad=2.5, labelsize=6.0)
        ax.set_yticks([i + 0.5 for i in range(n_rows)], [row_label_fn(c) for c in rows])
        ax.tick_params(axis="y", length=0, pad=3, labelsize=6.0)

        # 面板标题与 y 轴标签左缘对齐
        pos = ax.get_position()
        fig.text(pos.x0 - title_shift_pt / pw, (ph - 4.0) / ph, f"{label_prefix}  {title}",
                 ha="left", va="top", fontsize=7.5, fontweight="bold")

    draw_heatmap(
        ax_left, r1_rows, "(a)", "R1 (constructed, rescaled)",
        group_key=lambda c: c["scale"],
        row_label_fn=lambda c: f"{c['scale']} r={c['r']}",
        title_shift_pt=29.0,
    )
    draw_heatmap(
        ax_right, other_rows, "(b)", "R0, D1, DT, RT",
        group_key=lambda c: c["family"],
        row_label_fn=lambda c: f"{c['family']} {c['scale']} r={c['r']}",
        title_shift_pt=43.0,
    )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cbar.set_ticklabels(["0", "0.25", "0.5", "0.75", "1"])
    cbar.ax.tick_params(labelsize=6.0, length=2, pad=1.5)
    cbar.outline.set_linewidth(0.6)
    fig.text(40 / pw, 33.5 / ph, "Success rate", ha="left", va="bottom", fontsize=6.5, fontweight="bold")
    fig.text(40 / pw, 4.0 / ph,
             "Cell text: median queries (— = 0% solved; white-box sim.: simulated queries).",
             ha="left", va="bottom", fontsize=6.0, color="#444444")
    return fig


def build_all_data() -> dict:
    """收集 5 张附录图的全部数据与溯源。"""
    return {
        "fig_app_sweep": sweep_data(),
        "fig_app_bound": bound_data(),
        "fig_app_sscan": sscan_data(),
        "fig_app_complement": complement_data(),
        "fig_app_baselines": baselines_data(),
    }


def main(argv=None):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args(argv)

    data = build_all_data()
    preview = args.outdir / "preview"
    preview.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(STYLE):
        for name, plotter in (
            ("fig_app_sweep", plot_app_sweep),
            ("fig_app_bound", plot_app_bound),
            ("fig_app_sscan", plot_app_sscan),
            ("fig_app_complement", plot_app_complement),
            ("fig_app_baselines", plot_app_baselines),
        ):
            fig = plotter(data[name])
            fig.savefig(args.outdir / f"{name}.pdf")
            fig.savefig(preview / f"{name}.png", dpi=300)
            plt.close(fig)

    (args.outdir / "app_redundancy_data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",  # Windows 上出图也写 LF，两台机器导出的字节一致
    )


if __name__ == "__main__":
    main()
