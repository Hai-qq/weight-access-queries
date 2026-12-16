"""逐版本核验窗口平台和 Assumption (A)，将结果追加写入 JSONL。"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from wspb.tasks import load_task
from wspb.window_cert import LEVELS, plateau_certificate, task_level_and_r, window_layout, window_milp

ROOT = Path(__file__).resolve().parents[1]


def check_version(path: Path, version_idx: int, time_limit: float) -> dict:
    task = load_task(path)
    level, r = task_level_and_r(task.task_id)
    layout = window_layout(task, version_idx)
    a1 = plateau_certificate(task, version_idx)
    a2 = window_milp(task, version_idx, time_limit=time_limit)
    return {
        "task_id": task.task_id,
        "version_idx": version_idx,
        "level": level,
        "r": r,
        "U": len(layout.windows),
        "d": len(layout.removed),
        "k": int(task.allowed["zero_units_max"]),
        "a1_pass": a1["pass"],
        "a1_max_dev": a1["max_dev"],
        "a1_failures": a1["failures"],
        "a2_status": a2["status"],
        "a2_counterexamples": a2["counterexamples"],
        "a2_seconds": a2["seconds"],
    }


def read_records(path: Path) -> dict[tuple[str, int], dict]:
    records = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["task_id"], row["version_idx"]
            if key in records:
                raise ValueError(f"{path}:{line_no} 重复版本 {key}")
            records[key] = row
    return records


def _display_dir(directory: Path) -> str:
    """汇总里写仓库内的相对路径，不写本机绝对路径（runs 汇总有路径守卫）。"""
    try:
        return Path(directory).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(directory).name


def summarize(records: list[dict], directories: dict[str, Path]) -> str:
    def counts(rows: list[dict]) -> str:
        a1 = sum(row["a1_pass"] for row in rows)
        a2 = sum(row["a2_status"] == "infeasible" for row in rows)
        both = sum(row["a1_pass"] and row["a2_status"] == "infeasible" for row in rows)
        max_dev = max(row["a1_max_dev"] for row in rows)
        return f"{len(rows)} 个版本，A1 通过 {a1}，A2 不可行 {a2}，两项均通过 {both}，最大偏差 {max_dev:.3g}"

    def label(row: dict) -> str:
        return f"{row['task_id']} v{row['version_idx']}"

    by_dir = defaultdict(list)
    for row in records:
        by_dir[directories[row["task_id"]]].append(row)
    lines = ["窗口平台与 Assumption (A) 核验", f"合计 {counts(records)}"]
    for directory, rows in sorted(by_dir.items()):
        lines.append(f"{_display_dir(directory)}　{counts(rows)}")
        cells = defaultdict(list)
        for row in rows:
            cells[row["level"], row["r"]].append(row)
        for (level, r), cell in sorted(cells.items()):
            lines.append(f"  {level} r={r}　{counts(cell)}")

    failures = [row for row in records if not row["a1_pass"]]
    counterexamples = [row for row in records if row["a2_status"] == "counterexample"]
    timeouts = [row for row in records if row["a2_status"] == "timeout"]
    lines.extend(["", f"A1 未通过（{len(failures)} 个版本）"])
    for row in failures:
        note = "，(A) 未证" if row["a2_status"] == "infeasible" else ""
        lines.append(f"  {label(row)}　{'；'.join(row['a1_failures'])}{note}")
    lines.append(f"A2 反例（{len(counterexamples)} 个版本）")
    for row in counterexamples:
        for example in row["a2_counterexamples"]:
            lines.append(f"  {label(row)}　{json.dumps(example, ensure_ascii=False)}")
    lines.append(f"A2 超时或切割达到上限（{len(timeouts)} 个版本）")
    lines.extend(f"  {label(row)}　{row['a2_seconds']:.3f} 秒" for row in timeouts)
    if failures:
        lines.append("A1 未通过的版本按预注册和 A2 超时同档，记为未定。")
    # 预注册：A1 不过的版本和 A2 超时同档，都算「未定」（推论对它们仍带 (A)）。
    verdict = "不成立" if counterexamples else "部分成立" if (timeouts or failures) else "成立"
    lines.append(f"A {verdict}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dirs", type=Path, nargs="+", required=True, help="任务数据目录")
    parser.add_argument("--levels", choices=LEVELS, nargs="+", default=LEVELS)
    parser.add_argument("--min-r", type=int, default=2)
    parser.add_argument("--only", default="", help="只跑含此前缀或子串的任务 ID")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--time-limit", type=float, default=300.0, help="每版本 A2 时限（秒）")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "window_cert.jsonl")
    parser.add_argument("--summary", type=Path, default=ROOT / "runs" / "window_cert_summary.txt")
    args = parser.parse_args()
    if args.min_r < 2 or args.jobs < 1 or not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("--min-r 须至少为 2，--jobs 和 --time-limit 须为正数，时限须有限")
    if args.out.resolve() == args.summary.resolve():
        parser.error("--out 和 --summary 须为不同文件")

    records = read_records(args.out)
    directories = {}
    selected = []
    pending = []
    for directory in dict.fromkeys(path.resolve() for path in args.data_dirs):
        if not directory.is_dir():
            parser.error(f"找不到任务目录 {directory}")
        for path in sorted(directory.glob("*.pkl")):
            try:
                level, r = task_level_and_r(path.stem)
            except ValueError:
                continue
            if level not in args.levels or r < args.min_r or args.only not in path.stem:
                continue
            if path.stem in directories:
                parser.error(f"多个目录含同一个任务 ID {path.stem}")
            task = load_task(path)
            if task.task_id != path.stem:
                parser.error(f"任务文件名与任务 ID 不符：{path}")
            directories[task.task_id] = directory
            for version_idx in range(len(task.versions)):
                key = task.task_id, version_idx
                selected.append(key)
                if key not in records:
                    pending.append((path, version_idx, args.time_limit))
    if not selected:
        parser.error("没有匹配的版本")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as stream:
        def write(row: dict) -> None:
            records[row["task_id"], row["version_idx"]] = row
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{row['task_id']} v{row['version_idx']}  A1={row['a1_pass']}  A2={row['a2_status']}", flush=True)

        if args.jobs == 1:
            for work in pending:
                write(check_version(*work))
        elif pending:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                futures = [pool.submit(check_version, *work) for work in pending]
                for future in as_completed(futures):
                    write(future.result())

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(summarize([records[key] for key in selected], directories), encoding="utf-8")


if __name__ == "__main__":
    main()
