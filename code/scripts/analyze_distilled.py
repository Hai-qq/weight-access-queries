"""汇总提炼算法（faithful / lean）在全部 R1 冗余族任务上的结果，并与现有 GT 基线及 LLM 会话对照。

用法：
  .venv/bin/python scripts/analyze_distilled.py
  .venv/bin/python scripts/analyze_distilled.py --results runs/distilled/results.jsonl --out runs/distilled/summary.txt
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "runs" / "distilled" / "results.jsonl"
DEFAULT_OUT = ROOT / "runs" / "distilled" / "summary.txt"

MAIN_CELLS = tuple((scale, r) for scale in ("S2", "S3", "S4") for r in range(2, 6))
R1_CELLS = tuple((scale, 1) for scale in ("S2", "S3", "S4"))
MISSING = "缺数据"


@dataclass(frozen=True)
class CellStats:
    expected: int
    runs: int
    successes: int
    q50: float | None
    qmax: int | None
    success_q50: float | None

    def display(self) -> str:
        if self.runs == 0:
            return MISSING
        s = f"{self.successes}/{self.runs} {_fmt(self.q50)} {_fmt(self.qmax)}"
        if self.runs != self.expected:
            s += f"（缺 {self.expected - self.runs}）"
        return s

    def display_q50(self) -> str:
        if self.runs == 0:
            return MISSING
        if self.successes == self.runs:
            return _fmt(self.q50)
        return f"{_fmt(self.q50)}({self.successes}/{self.runs})"


def _fmt(val: float | None) -> str:
    if val is None:
        return MISSING
    if float(val).is_integer():
        return str(int(val))
    return f"{val:.1f}"


def _fmt_ratio(num: float | None, den: float | None) -> str:
    if num is None or den is None or den == 0:
        return MISSING
    return f"{num / den:.2f}x"


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _load_r1_task_ids(root: Path) -> dict[tuple[str, int, str], list[str]]:
    """按 (S, r, source_dir) 分组读取全部 R1 task_id。"""
    grouped: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    for dirname in ("redundant", "redundant_r45", "redundant_r5new"):
        summary_path = root / "data" / dirname / "summary.json"
        if not summary_path.is_file():
            continue
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
        tasks_obj = raw["tasks"] if isinstance(raw, dict) and "tasks" in raw else raw
        entries = list(tasks_obj.values()) if isinstance(tasks_obj, dict) else list(tasks_obj)
        entries.sort(key=lambda e: str(e["task_id"]))
        for entry in entries:
            if entry.get("R") == "R1":
                grouped[(str(entry["S"]), int(entry["r"]), dirname)].append(str(entry["task_id"]))
    return grouped


def _load_blackbox_baselines(root: Path) -> tuple[dict[tuple[str, int], dict], dict[tuple[str, int], dict], dict[tuple[str, int], dict]]:
    """从现有 blackbox JSONL（不重跑）读取 raw_group_test(20k/100k) 与 raw_group_shrink。"""
    bb_dir = root / "runs" / "blackbox"
    test_20k: dict[tuple[str, int], dict] = {}
    test_100k: dict[tuple[str, int], dict] = {}
    shrink_20k: dict[tuple[str, int], dict] = {}

    for fname in ("redundant.jsonl", "redundant_r45.jsonl"):
        for row in _load_jsonl(bb_dir / fname):
            if row.get("method") == "raw_group_test":
                test_20k[(str(row["task_id"]), int(row["version_idx"]))] = row

    for fname in ("redundant_r45_budget100k.jsonl", "redundant_r5new.jsonl"):
        for row in _load_jsonl(bb_dir / fname):
            key = (str(row["task_id"]), int(row["version_idx"]))
            if row.get("method") == "raw_group_test":
                test_100k[key] = row
            elif row.get("method") == "raw_group_shrink":
                shrink_20k[key] = row

    for row in _load_jsonl(bb_dir / "redundant_shrink.jsonl"):
        if row.get("method") == "raw_group_shrink":
            shrink_20k[(str(row["task_id"]), int(row["version_idx"]))] = row

    return test_20k, test_100k, shrink_20k


def _load_distilled(results_path: Path) -> dict[tuple[str, int, str, int], dict]:
    table: dict[tuple[str, int, str, int], dict] = {}
    for row in _load_jsonl(results_path):
        key = (
            str(row["task_id"]),
            int(row["version_idx"]),
            str(row["variant"]),
            int(row["budget"]),
        )
        table[key] = row
    return table


def _stats_for_keys(
    keys: list[tuple[str, int]],
    mapping: dict[tuple[str, int], dict],
    q_field: str,
) -> CellStats:
    rows = [mapping[k] for k in keys if k in mapping]
    qs = [int(r[q_field]) for r in rows]
    ok_qs = [int(r[q_field]) for r in rows if r["success"]]
    return CellStats(
        expected=len(keys),
        runs=len(rows),
        successes=len(ok_qs),
        q50=float(median(qs)) if qs else None,
        qmax=max(qs) if qs else None,
        success_q50=float(median(ok_qs)) if ok_qs else None,
    )


def _distilled_view(
    distilled: dict[tuple[str, int, str, int], dict],
    variant: str,
    budget: int,
) -> dict[tuple[str, int], dict]:
    return {
        (tid, v): row
        for (tid, v, var, b), row in distilled.items()
        if var == variant and b == budget
    }


def _collect_llm_reference_lines(root: Path) -> list[str]:
    """只读读取现有 LLM black_tools 会话结果作对照参照。"""
    lines = ["## LLM（Gemini 4 Neon, black_tools）会话参照（均从现有 runs/ 只读汇总）"]

    def read_dir_results(glob_pattern: str) -> list[dict]:
        out = []
        for p in sorted(root.glob(glob_pattern)):
            rj = p / "result.json"
            if not rj.is_file():
                continue
            r = json.loads(rj.read_text(encoding="utf-8"))
            if r.get("n_queries", 0) == 0 and r.get("error"):
                continue
            out.append(r)
        return out

    s4_r4 = read_dir_results("runs/r45pair/red_S4_R1_r4_*_black_tools_q0*")
    s4_r5_2k = read_dir_results("runs/r45pair/red_S4_R1_r5_*_black_tools_q0*")
    s4_r5_20k = read_dir_results("runs/r45pair_b20k/red_S4_R1_r5_*_black_tools_q0*")
    s3_r4 = read_dir_results("runs/r45pair/red_S3_R1_r4_*_black_tools_q0*")
    s3_r5 = read_dir_results("runs/r45pair/red_S3_R1_r5_*_black_tools_q0*")

    if s4_r4:
        qs = sorted(int(r["n_queries"]) for r in s4_r4)
        ok = sum(1 for r in s4_r4 if r["success"])
        lines.append(
            f"- S4 r=4（版本 0，预算 2,000，runs/r45pair/）：成功 {ok}/{len(s4_r4)}，"
            f"查询数 {qs}，中位 {_fmt(float(median(qs)))}。"
        )
    if s4_r5_2k:
        ok_rows = sorted((r["task_id"], int(r["n_queries"])) for r in s4_r5_2k if r["success"])
        fail_n = len(s4_r5_2k) - len(ok_rows)
        ok_desc = "、".join(f"{tid}={q}" for tid, q in ok_rows)
        lines.append(
            f"- S4 r=5（版本 0，预算 2,000，runs/r45pair/）：成功 {len(ok_rows)}/{len(s4_r5_2k)}"
            f"（{ok_desc}），其余 {fail_n} 个在 2,000 上限处耗尽失败。"
        )
    if s4_r5_20k:
        qs = sorted(int(r["n_queries"]) for r in s4_r5_20k)
        ok = sum(1 for r in s4_r5_20k if r["success"])
        lines.append(
            f"- S4 r=5 追加会话（规格 02–07 版本 0，预算 20,000，runs/r45pair_b20k/）："
            f"成功 {ok}/{len(s4_r5_20k)}，查询数 {qs[0]}–{qs[-1]}，中位 {_fmt(float(median(qs)))}。"
        )
    if s3_r4 and s3_r5:
        q34 = sorted(int(r["n_queries"]) for r in s3_r4)
        q35 = sorted(int(r["n_queries"]) for r in s3_r5)
        lines.append(
            f"- S3 r=4 / r=5（版本 0，预算 2,000，runs/r45pair/）："
            f"S3 r=4 成功 {sum(r['success'] for r in s3_r4)}/{len(s3_r4)}（{q34}，中位 {_fmt(float(median(q34)))}）；"
            f"S3 r=5 成功 {sum(r['success'] for r in s3_r5)}/{len(s3_r5)}（{q35}，中位 {_fmt(float(median(q35)))}）。"
        )
    return lines


def format_summary(root: Path, results_path: Path) -> str:
    grouped_tasks = _load_r1_task_ids(root)
    test_20k, test_100k, shrink_20k = _load_blackbox_baselines(root)
    distilled = _load_distilled(results_path)

    faith_20k = _distilled_view(distilled, "faithful", 20000)
    lean_20k = _distilled_view(distilled, "lean", 20000)
    faith_100k = _distilled_view(distilled, "faithful", 100000)
    lean_100k = _distilled_view(distilled, "lean", 100000)

    lines = [
        "【探索性结果说明】本汇总为探索性对照：提炼算法依据上述规格的版本 0 黑盒 LLM 会话设计，非事前预注册测试。",
        "构造冗余族 R1，seed=0（经 derive_seed 派生），查询数含基线空查询与最终核验查询，口径与 raw_group_test / raw_group_shrink 对齐。",
        "提炼算法列依次为：成功数/总数、查询数中位、查询数最大；基线列为同一批版本上的查询数中位（非全成功时括号标出成功/总数）。",
        "",
        "## 1. 主表：S2–S4 × r=2..5（版本 0、1；预算 20,000，S4 r=5 另附 100,000 与分批明细）",
        "格子 | distilled(faithful) | distilled(lean) | raw_group_shrink 中位 | raw_group_test 中位 | lean/shrink | lean/test",
        "--- | --- | --- | --- | --- | --- | ---",
    ]

    def append_row(
        label: str,
        tids: list[str],
        versions: tuple[int, ...],
        f_map: dict[tuple[str, int], dict],
        l_map: dict[tuple[str, int], dict],
        s_map: dict[tuple[str, int], dict],
        t_map: dict[tuple[str, int], dict],
    ) -> None:
        keys = [(tid, v) for tid in tids for v in versions]
        fs = _stats_for_keys(keys, f_map, "queries")
        ls = _stats_for_keys(keys, l_map, "queries")
        ss = _stats_for_keys(keys, s_map, "n_queries")
        ts = _stats_for_keys(keys, t_map, "n_queries")
        lines.append(
            f"{label} | {fs.display()} | {ls.display()} | "
            f"{ss.display_q50()} | {ts.display_q50()} | "
            f"{_fmt_ratio(ls.q50, ss.q50)} | {_fmt_ratio(ls.q50, ts.q50)}"
        )

    for scale, r in MAIN_CELLS:
        if (scale, r) != ("S4", 5):
            src_dir = "redundant" if r <= 3 else "redundant_r45"
            tids = grouped_tasks[(scale, r, src_dir)]
            append_row(f"{scale} r{r}", tids, (0, 1), faith_20k, lean_20k, shrink_20k, test_20k)
        else:
            tids_0104 = grouped_tasks[("S4", 5, "redundant_r45")]
            tids_0508 = grouped_tasks[("S4", 5, "redundant_r5new")]
            tids_all = tids_0104 + tids_0508
            # 1) 01–04（对齐 analyze_lower_bound.py，预算 20k；test 列给出 20k 和 100k 两行）
            append_row("S4 r5 (01–04, b=20k)", tids_0104, (0, 1), faith_20k, lean_20k, shrink_20k, test_20k)
            append_row("S4 r5 (01–04, b=100k)", tids_0104, (0, 1), faith_100k, lean_100k, shrink_20k, test_100k)
            # 2) 05–08（redundant_r5new，其中 raw_group_test 为 100k 预算、shrink 为 20k）
            append_row("S4 r5 (05–08, b=20k)", tids_0508, (0, 1), faith_20k, lean_20k, shrink_20k, test_100k)
            append_row("S4 r5 (05–08, b=100k)", tids_0508, (0, 1), faith_100k, lean_100k, shrink_20k, test_100k)
            # 3) 全部 01–08（16 个任务版本，test 采用 100k 完整成功基线）
            append_row("S4 r5 (全部01–08, b=20k)", tids_all, (0, 1), faith_20k, lean_20k, shrink_20k, test_100k)
            append_row("S4 r5 (全部01–08, b=100k)", tids_all, (0, 1), faith_100k, lean_100k, shrink_20k, test_100k)

    # 版本 0 vs 版本 1 泛化核对（算法看着版本 0 会话提炼，核对版本 1 上是否表现一致）
    lines.extend(
        [
            "",
            "## 2. 版本 0（提炼来源）vs 版本 1（未看会话的留出版本）中位查询数对比（预算 20,000）",
            "格子 | faithful v0 / v1 | lean v0 / v1 | shrink v0 / v1",
            "--- | --- | --- | ---",
        ]
    )
    for scale, r in MAIN_CELLS:
        if (scale, r) == ("S4", 5):
            tids = grouped_tasks[("S4", 5, "redundant_r45")] + grouped_tasks[("S4", 5, "redundant_r5new")]
        else:
            src_dir = "redundant" if r <= 3 else "redundant_r45"
            tids = grouped_tasks[(scale, r, src_dir)]
        f0 = _stats_for_keys([(t, 0) for t in tids], faith_20k, "queries")
        f1 = _stats_for_keys([(t, 1) for t in tids], faith_20k, "queries")
        l0 = _stats_for_keys([(t, 0) for t in tids], lean_20k, "queries")
        l1 = _stats_for_keys([(t, 1) for t in tids], lean_20k, "queries")
        s0 = _stats_for_keys([(t, 0) for t in tids], shrink_20k, "n_queries")
        s1 = _stats_for_keys([(t, 1) for t in tids], shrink_20k, "n_queries")
        label = f"{scale} r{r}" + (" (01–08)" if (scale, r) == ("S4", 5) else "")
        lines.append(
            f"{label} | {_fmt(f0.q50)} / {_fmt(f1.q50)} | "
            f"{_fmt(l0.q50)} / {_fmt(l1.q50)} | {_fmt(s0.q50)} / {_fmt(s1.q50)}"
        )

    # 附录：r=1（包含在 data/redundant 的 R1 任务中，无 shrink 基线）
    lines.extend(
        [
            "",
            "## 3. 附录：r=1（版本 0、1；data/redundant 中同属 R1，现有基线仅含 raw_group_test）",
            "格子 | distilled(faithful) | distilled(lean) | raw_group_test 中位",
            "--- | --- | --- | ---",
        ]
    )
    for scale, r in R1_CELLS:
        tids = grouped_tasks[(scale, r, "redundant")]
        keys = [(tid, v) for tid in tids for v in (0, 1)]
        fs = _stats_for_keys(keys, faith_20k, "queries")
        ls = _stats_for_keys(keys, lean_20k, "queries")
        ts = _stats_for_keys(keys, test_20k, "n_queries")
        lines.append(f"{scale} r{r} | {fs.display()} | {ls.display()} | {ts.display_q50()}")

    lines.append("")
    lines.extend(_collect_llm_reference_lines(root))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    report = format_summary(ROOT, args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
