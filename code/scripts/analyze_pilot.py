"""汇总试点结果：每档 × 条件 × q 的成功率，对照盲改上限，算白盒的「等价查询数」q_eq。

- 口径与 analyze_sweep.py 相同（用它的 classify_result）：有工具调用的会话判无效、其他报错单列，都不计入成功率；
  推理预算耗尽或超时且没交补丁的算失败。
- 盲改上限取同一批任务的 blind_curve[q] 的平均（来自 data/pilot/summary.json，按 m=8 个版本算，
  对盲改者偏乐观，所以「白盒越过上限」的结论是保守的）。

用法：uv run python scripts/analyze_pilot.py --exp pilot96_neon
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import math

import sys

from wspb.bound import query_equivalent

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_sweep import classify_result  # noqa: E402


def load_cells(runs_dir: Path) -> tuple[dict[tuple, list[dict]], list[str], list[tuple[str, str]]]:
    """按 (档, 条件, q) 分格读结果，返回（格子，无效会话 id，报错会话 (id, error)）。耗尽的会话留在格子里算失败。"""
    cells: dict[tuple, list[dict]] = defaultdict(list)
    invalid: list[str] = []
    errored: list[tuple[str, str]] = []
    for f in sorted(runs_dir.glob("*/result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        kind = classify_result(r)
        if kind == "invalid":
            invalid.append(r["session_id"])
        elif kind == "error":
            errored.append((r["session_id"], r["error"]))
        else:
            cells[(r["family"], r["condition"], r["q"])].append(r)
    return cells, invalid, errored


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    args = ap.parse_args()

    summary = json.loads((ROOT / "data" / "pilot" / "summary.json").read_text(encoding="utf-8"))
    if isinstance(summary, dict):
        summary = summary["tasks"]
    if isinstance(summary, dict):
        summary = list(summary.values())
    by_task = {t["task_id"]: t for t in summary}

    cells, invalid, errored = load_cells(ROOT / "runs" / args.exp)

    print(f"有效会话 {sum(len(v) for v in cells.values())}，无效（有工具调用）{len(invalid)}，报错 {len(errored)}")
    for sid, err in errored:
        print(f"  报错：{sid}: {err[:120]}")
    print()
    print(f"{'档':<20}{'条件':<7}{'q':>2}{'n':>4}{'成功率':>8}{'盲改上限':>9}{'oracle':>8}{'q_eq':>6}{'q_eq全排列(任务中位)':>15}  平均 target/protect")
    for key in sorted(cells):
        fam, cond, q = key
        rs = cells[key]
        p = sum(r["success"] for r in rs) / len(rs)
        tids = sorted({r["task_id"] for r in rs})
        # 上限和 oracle 按会话加权，与成功率用同一套权重（某任务缺版本时也对得上）
        curves = [by_task[r["task_id"]]["blind_curve"] for r in rs]
        mean_curve = [sum(c[i] for c in curves) / len(curves) for i in range(len(curves[0]))]
        oracle = sum(by_task[r["task_id"]]["oracle_rate"] for r in rs) / len(rs)
        qeq = query_equivalent(p, mean_curve) if cond == "white" else None
        ta = sum(r["target_acc"] or 0 for r in rs) / len(rs)
        pa = sum(r["protect_acc"] or 0 for r in rs) / len(rs)
        qeq_s = "-" if qeq is None and cond == "black" else (f">{len(mean_curve) - 1}" if qeq is None else str(qeq))
        # 按全部排列的近似解析上限：每个版本有 s 个合格补丁时，盲改上限约 s·(q+1)/C(H,k)，
        # q_eq ≈ ceil(p·C(H,k)/s) − 1。s 取该任务各版本合格补丁数的最大值（对盲改者偏乐观，q_eq 偏保守）。
        # rules_modular 的试点任务有死单元，s 可达几十（11-22 发现），构造和缩放档 s=1。
        def _qeq_full(t: str) -> int:
            c = math.comb(by_task[t]["hidden_dim"], by_task[t]["allowed"]["zero_units_max"])
            s = max(by_task[t].get("valid_patches_per_version") or [1])
            return max(math.ceil(p * c / s) - 1, 0)

        # 只在每个版本都只有 1 个合格补丁时给数：有多个合格补丁时它们大小可能小于 k
        # （11-23 审查发现 rules_modular_02 v1 用 2 个单元就成功、k=5），按 C(H,k) 算会高估 q_eq。
        multi = any(max(by_task[t].get("valid_patches_per_version") or [1]) > 1 for t in tids)
        qeq_full = "-" if cond == "black" or multi else str(sorted(_qeq_full(t) for t in tids)[len(tids) // 2])
        print(f"{fam:<20}{cond:<7}{q:>2}{len(rs):>4}{p:>8.2f}{mean_curve[q]:>9.3f}{oracle:>8.2f}{qeq_s:>6}{qeq_full:>15}  {ta:.2f}/{pa:.2f}")


if __name__ == "__main__":
    main()
