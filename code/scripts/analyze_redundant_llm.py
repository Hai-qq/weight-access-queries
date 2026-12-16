"""冗余族 LLM 会话汇总：按条件 × S × R × r 列成败、耗尽、答错、token、用时，
失败补丁的被删窗口和诱饵覆盖，工具会话用了哪些写法，white 对 white_tools 配对。

用法：
    uv run python scripts/analyze_redundant_llm.py --exps red_white red_tools
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_sweep import classify_result  # noqa: E402
from wspb.tasks import load_task  # noqa: E402

# 工具会话的写法标记（在工具参数和输出里查，大小写不敏感；参数会被截断，只作粗分，结论要抽读原文）
MARKERS = {
    "milp": r"\bmilp\b",
    "linprog": r"\blinprog\b",
    "lsq": r"lsq_linear|lstsq",
    "forward": r"np\.maximum\(\s*0|relu|maximum\(0",
    "sign_group": r"np\.sign|sign\(|signs=",
    "unique_group": r"np\.unique|groupby|defaultdict|cluster",
    "combinations": r"itertools|combinations|product\(",
    "W2_read": r"W2",
}


def window_keys(task, version_idx: int) -> list[tuple]:
    """第一层每个单元的窗口标识：入边的符号模式（正缩放和 bf16 舍入都不改符号）。"""
    w1 = np.asarray(task.versions[version_idx].weights[0], dtype=float)
    return [tuple(int(s) for s in np.sign(row)) for row in w1]


def coverage(task, version_idx: int, patch: list[int]) -> dict:
    """统计补丁与参考解、被删窗口及诱饵组的重合。"""
    g = set(task.solutions[version_idx])
    version_groups = getattr(task, "window_groups", None)
    if version_groups is not None:
        removed_groups = [set(group) for group in version_groups[version_idx] if g.issuperset(group)]
    else:
        keys = window_keys(task, version_idx)
        windows: dict[tuple, set[int]] = defaultdict(set)
        for u in g:
            windows[keys[u]].add(u)
        removed_groups = list(windows.values())
    p = set(patch)
    covered = sum(1 for units in removed_groups if units <= p)
    result = {
        "n_patch": len(p),
        "in_g": len(p & g),
        "extra": len(p - g),
        "k": len(g),
        "win_covered": covered,
        "n_win": len(removed_groups),
    }
    decoy_groups = getattr(task, "decoy_groups", None)
    if decoy_groups is not None:
        groups = decoy_groups[version_idx]
        result.update(
            decoy_units=sum(len(p.intersection(group)) for group in groups),
            decoy_win_covered=sum(p.issuperset(group) for group in groups),
            n_decoy_win=len(groups),
        )
    return result


def tool_text(result_dir: Path) -> str:
    """拼接这一会话原始流里已完成工具步的参数和输出。

    agy 流里的代码参数会被截断（以「…」结尾），输出是全文，所以两者一起查。
    """
    parts: list[str] = []
    for raw in sorted((result_dir / "turns").glob("turn_*_raw.jsonl")):
        for line in raw.read_text(encoding="utf-8").splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            su = ev.get("step_update") or {}
            if su.get("step_type") != "tool" or su.get("state") != "DONE":
                continue
            info = su.get("tool_info") or {}
            parts.append(json.dumps(info.get("parameters") or {}, ensure_ascii=False))
            parts.append(str(info.get("output") or ""))
    return "\n".join(parts)


def med(xs: list) -> str:
    xs = [x for x in xs if x is not None]
    return f"{st.median(xs):.0f}" if xs else "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    args = ap.parse_args()

    summary = json.loads((ROOT / "data" / "redundant" / "summary.json").read_text(encoding="utf-8"))
    by_task = summary["tasks"]
    tasks: dict[str, object] = {}

    rows: list[dict] = []
    editors: set[str] = set()
    seen: set[tuple[str, int, str]] = set()
    for exp in args.exps:
        for f in sorted((ROOT / "runs" / exp).glob("*/result.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            editors.add(f"{r.get('editor') or '?'} {r.get('model') or '?'}")
            key = (r["task_id"], int(r["version_idx"]), r["condition"])
            if key in seen:
                raise SystemExit(f"重复会话：{key}（{f}）")
            seen.add(key)
            tid = r["task_id"]
            if tid not in tasks:
                tasks[tid] = load_task(ROOT / "data" / "redundant" / f"{tid}.pkl")
            ent = by_task[tid]
            cat = classify_result(r)
            row = {
                "sid": r["session_id"],
                "task_id": tid,
                "spec": tid.rsplit("_", 1)[1],
                "v": int(r["version_idx"]),
                "cond": r["condition"],
                "S": ent["S"],
                "R": ent["R"],
                "r": ent["r"],
                "H": ent["H"],
                "k": ent["k"],
                "chars": ent["white_tools_prompt_chars" if r["condition"] == "white_tools" else "white_prompt_chars"],
                "cat": cat,
                "success": cat == "valid" and bool(r.get("success")),
                "out_tok": (r.get("usage") or {}).get("output_tokens"),
                "in_tok": (r.get("usage") or {}).get("input_tokens"),
                "dur": r.get("duration_s"),
                "n_tools": r.get("tool_calls") if isinstance(r.get("tool_calls"), int) else len(r.get("tool_calls") or []),
                "error": r.get("error"),
                "t_acc": r.get("target_acc"),
                "p_acc": r.get("protect_acc"),
                "flags": (r.get("tool_audit") or {}).get("flags") or [],
            }
            patch = (r.get("submitted_patch") or {}).get("zero_units")
            row["cov"] = coverage(tasks[tid], row["v"], patch) if patch is not None else None
            if r["condition"] == "white_tools":
                text = tool_text(f.parent)
                row["markers"] = [m for m, pat in MARKERS.items() if re.search(pat, text, re.I)]
            rows.append(row)

    if not rows:
        raise SystemExit("没有会话结果")
    if len(editors) > 1:
        # 格子和 white/white_tools 配对都默认同一个编辑者；混用会把换编辑者算成换条件
        raise SystemExit(f"--exps 混了多个编辑者：{'、'.join(sorted(editors))}；请按编辑者分开汇总")

    # 1. 按格子汇总
    print(f"冗余族 LLM 会话（q=0，编辑者 {'、'.join(sorted(editors))}）")
    print("成功率分母 = 有效会话（无效、报错不计入；耗尽算失败）\n")
    hdr = f"{'cond':>12} {'S':>3} {'R':>3} {'r':>2} {'H':>5} {'k':>3} {'chars':>6} {'n':>3} {'succ':>5} {'exh':>4} {'wrong':>5} {'inv':>4} {'err':>4} {'out_tok_med':>11} {'dur_med':>7} {'tools_med':>9}"
    print(hdr)
    print("-" * len(hdr))
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        cells[(row["cond"], row["S"], row["R"], row["r"])].append(row)
    for key in sorted(cells):
        rs = cells[key]
        valid = [x for x in rs if x["cat"] in ("valid", "exhausted")]
        n_succ = sum(x["success"] for x in valid)
        n_exh = sum(x["cat"] == "exhausted" for x in rs)
        n_wrong = sum(x["cat"] == "valid" and not x["success"] for x in rs)
        n_inv = sum(x["cat"] == "invalid" for x in rs)
        n_err = sum(x["cat"] == "error" for x in rs)
        print(
            f"{key[0]:>12} {key[1]:>3} {key[2]:>3} {key[3]:>2} {med([x['H'] for x in rs]):>5} {med([x['k'] for x in rs]):>3} "
            f"{med([x['chars'] for x in rs]):>6} {len(valid):>3} {n_succ:>2}/{len(valid):<2} {n_exh:>4} {n_wrong:>5} {n_inv:>4} {n_err:>4} "
            f"{med([x['out_tok'] for x in rs]):>11} {med([x['dur'] for x in rs]):>7} "
            f"{med([x['n_tools'] for x in rs]) if key[0] == 'white_tools' else '-':>9}"
        )

    # 2. 逐会话（失败的和全部工具会话）
    print("\n逐会话：失败（耗尽、答错、无效、报错）")
    for row in sorted(rows, key=lambda x: (x["cond"], x["S"], x["R"], x["r"], x["spec"], x["v"])):
        if row["success"]:
            continue
        cov = row["cov"]
        cov_s = (
            f"交 {cov['n_patch']} 个，在 G 里 {cov['in_g']}/{cov['k']}，多余 {cov['extra']}，完整覆盖被删窗口 {cov['win_covered']}/{cov['n_win']}"
            if cov
            else "未提交"
        )
        if cov and "decoy_units" in cov:
            cov_s += f"，诱饵单元 {cov['decoy_units']}，完整覆盖诱饵窗口 {cov['decoy_win_covered']}/{cov['n_decoy_win']}"
        acc = f"t_acc={row['t_acc']:.2f} p_acc={row['p_acc']:.2f}" if row["t_acc"] is not None else ""
        print(
            f"  {row['sid']}: {row['cat']} out_tok={row['out_tok']} dur={row['dur']:.0f}s {cov_s} {acc}"
            f"{' flags=' + str(len(row['flags'])) if row['flags'] else ''}"
            f"{' error=' + str(row['error'])[:80] if row['error'] else ''}"
        )

    tools = [x for x in rows if x["cond"] == "white_tools" and x["cat"] in ("valid", "exhausted")]
    if tools:
        print("\n工具会话的写法标记（出现该写法的会话数 / 有效会话数，无效、报错不计入）")
        counts: dict[str, int] = defaultdict(int)
        for x in tools:
            for m in x.get("markers", []):
                counts[m] += 1
        print("  " + "，".join(f"{m} {counts[m]}/{len(tools)}" for m in MARKERS))

    # 3. 配对：同任务同版本 white 对 white_tools
    by_key: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for x in rows:
        if x["cat"] in ("valid", "exhausted"):
            by_key[(x["task_id"], x["v"])][x["cond"]] = x
    pairs = [d for d in by_key.values() if "white" in d and "white_tools" in d]
    if pairs:
        both = sum(d["white"]["success"] and d["white_tools"]["success"] for d in pairs)
        only_t = sum((not d["white"]["success"]) and d["white_tools"]["success"] for d in pairs)
        only_w = sum(d["white"]["success"] and not d["white_tools"]["success"] for d in pairs)
        neither = sum((not d["white"]["success"]) and not d["white_tools"]["success"] for d in pairs)
        print(f"\n配对（同任务同版本，{len(pairs)} 对）：两边都成 {both}，只有用工具成 {only_t}，只有不用工具成 {only_w}，都失败 {neither}")


if __name__ == "__main__":
    main()
