"""汇总难度扫描：每个 规模 × 可读性 × 诱饵 格子里看权重的成功率，对照解析盲改上限。

解析上限（合格补丁唯一、版本是隐藏单元的均匀随机排列）：p_blind(q) = min(1, (q+1)/C(H,k))；
看权重成功率 p_white 对应的等价查询数 q_eq = ceil(p_white·C(H,k)) − 1（p_white=0 时为 0）。
格子的 q_eq 取各任务 C(H,k) 的几何平均来算，同时列出 log10 C(H,k) 的范围。

用法：uv run python scripts/analyze_sweep.py --exp sweep_neon
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]


# agy 自带的任务清单工具：只改界面上的步骤列表，不读写文件、不算东西，不用工具的条件下调用它不算违规（11-24 Flash 出现）。
PLAN_ONLY_TOOLS = frozenset({"update_steps"})


def classify_result(result: dict) -> Literal["valid", "invalid", "exhausted", "error"]:
    """按工具审计、是否提交和错误类型归类单个会话。"""
    if result.get("condition") in ("white_tools", "white_tools_file", "black_tools"):
        if (result.get("tool_audit") or {}).get("flags"):
            return "invalid"
    elif any(
        call.get("step_type") != "error_message" and call.get("tool_name") not in PLAN_ONLY_TOOLS
        for call in result.get("tool_calls") or []
    ):
        return "invalid"
    error = result.get("error")
    if error and result.get("submitted_patch") is None:
        return "exhausted" if error.startswith(("budget_exhausted", "timeout")) else "error"
    return "valid"


def median_output_tokens(results: list[dict]) -> float | None:
    """计算有输出 token 用量的会话的中位数。"""
    tokens = [(r.get("usage") or {}).get("output_tokens") for r in results]
    known = [token for token in tokens if token is not None]
    return st.median(known) if known else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    args = ap.parse_args()

    summary = json.loads((ROOT / "data" / "sweep" / "summary.json").read_text(encoding="utf-8"))
    tasks = summary["tasks"] if isinstance(summary, dict) else summary
    if isinstance(tasks, dict):
        tasks = list(tasks.values())
    by_task = {t["task_id"]: t for t in tasks}

    cells: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    by_coefficient: dict[tuple[str, float], list[dict]] = defaultdict(list)
    pairs: dict[tuple[str, int], dict[str, bool]] = defaultdict(dict)
    invalid, errored = [], []
    for f in sorted((ROOT / "runs" / args.exp).glob("*/result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        category = classify_result(r)
        if category == "invalid":
            invalid.append(r["session_id"])
            continue
        if category == "error":
            errored.append((r["session_id"], r["error"]))
            continue
        r["exhausted"] = category == "exhausted"
        if r["exhausted"]:
            r.update(success=False, target_acc=0, protect_acc=0)
        task_id = r["task_id"]
        _, size, level, dec, suffix = task_id.split("_")
        cells[(size, level, dec)].append(r)
        if level == "L25" and (term := by_task[task_id].get("removed_term")):
            by_coefficient[(size, abs(term[1]))].append(r)
        match = re.fullmatch(r"[0-9]{2}(c[13])", suffix)
        if match:
            # 同一任务编号（去掉 c1/c3）只在相同版本内配对。
            pairs[(task_id[:-2], r["version_idx"])][match[1]] = r["success"]

    print(f"有效会话 {sum(len(v) for v in cells.values())}，无效（有工具调用）{len(invalid)}，报错 {len(errored)}")
    for sid, err in errored:
        print(f"  报错：{sid}: {err[:120]}")
    print()
    print(
        f"{'格子':<10}{'n':>4}{'成功率':>7}{'耗尽':>6}{'H':>9}{'k':>7}{'log10C':>12}"
        f"{'q_eq(log10)':>13}{'可读AUC':>9}{'tgt/prot':>12}{'输出tok中位':>12}"
    )
    for key in sorted(cells):
        rs = cells[key]
        p = sum(r["success"] for r in rs) / len(rs)
        tids = sorted({r["task_id"] for r in rs})
        Hs = [by_task[t]["H"] for t in tids]
        ks = [by_task[t]["k"] for t in tids]
        logC = [math.log10(math.comb(h, k)) for h, k in zip(Hs, ks)]
        geo_logC = sum(logC) / len(logC)
        qeq_log = "0" if p == 0 else f"{math.log10(max(p * 10 ** geo_logC, 1)):.1f}"
        # 格子里各任务版本 0、1 的 legibility_auc 平均
        auc_vals: list[float] = []
        for t in tids:
            aucs = by_task[t].get("legibility_auc")
            if isinstance(aucs, list):
                for v in (0, 1):
                    if v < len(aucs) and aucs[v] is not None:
                        auc_vals.append(float(aucs[v]))
        auc_str = f"{sum(auc_vals) / len(auc_vals):.3f}" if auc_vals else "-"
        ta = sum(r["target_acc"] or 0 for r in rs) / len(rs)
        pa = sum(r["protect_acc"] or 0 for r in rs) / len(rs)
        tok = int(median_output_tokens(rs) or 0)
        exhausted = sum(r["exhausted"] for r in rs)
        name = "_".join(key)
        h_str = f"{min(Hs)}-{max(Hs)}"
        k_str = f"{min(ks)}-{max(ks)}"
        logc_str = f"{min(logC):.1f}-{max(logC):.1f}"
        tp_str = f"{ta:.2f}/{pa:.2f}"
        print(
            f"{name:<12}{len(rs):>4}{p:>10.2f}{exhausted:>7}{h_str:>9}{k_str:>7}{logc_str:>12}"
            f"{qeq_log:>13}{auc_str:>11}{tp_str:>12}{tok:>16}"
        )

    print("\nL2.5 按被删项系数")
    print("规模  |系数|   n  成功  耗尽  答错  输出tok中位")
    for (size, coefficient), rs in sorted(by_coefficient.items()):
        successes = sum(r["success"] for r in rs)
        exhausted = sum(r["exhausted"] for r in rs)
        wrong = sum(r.get("submitted_patch") is not None and not r["success"] for r in rs)
        median = median_output_tokens(rs)
        tok = f"{median:g}" if median is not None else "-"
        print(f"{size:<4}{coefficient:>7g}{len(rs):>4}{successes:>6}{exhausted:>6}{wrong:>6}{tok:>13}")

    print("\n配对")
    outcomes = [(pair["c1"], pair["c3"]) for pair in pairs.values() if len(pair) == 2]
    if not outcomes:
        print("无配对任务")
    else:
        print(f"配对数 {len(outcomes)}")
        print("           c3 成功  c3 失败")
        for success, label in ((True, "成功"), (False, "失败")):
            print(f"c1 {label}{outcomes.count((success, True)):>10}{outcomes.count((success, False)):>9}")


if __name__ == "__main__":
    main()
