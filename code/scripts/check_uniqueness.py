"""核验单隐层任务在最多清 k 个单元时的合格补丁是否唯一。"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from wspb.blackbox import compute_unit_contributions
from wspb.patches import Patch
from wspb.tasks import EditTask, load_task

ROOT = Path(__file__).resolve().parents[1]
# 预注册批次中 S3 有 4 个任务，S4 有 28 个（含两批系数配对）。
U1_TASK_COUNTS = {"S3": 4, "S4": 28}
U1_VERSIONS = (0, 1)


def exclude_patch(hidden_width: int, units: tuple[int, ...]) -> LinearConstraint:
    # Σ_{u∈S}(1−z_u) + Σ_{u∉S} z_u ≥ 1，只排除这个集合。
    row = np.ones(hidden_width)
    row[list(units)] = -1
    return LinearConstraint(row, 1 - len(units), np.inf)


def check_version(
    task: EditTask,
    version_idx: int,
    *,
    time_limit: float = 300,
    max_solutions: int = 20,
) -> dict:
    start = monotonic()
    _, size, level, decoy, _ = task.task_id.split("_", 4)
    net = task.versions[version_idx]
    hidden_width = net.hidden_dims[0] if net.hidden_dims else 0
    k = int(task.allowed["zero_units_max"])
    record = {
        "task_id": task.task_id,
        "version_idx": version_idx,
        "S": size,
        "level": level,
        "decoy": decoy,
        "H": hidden_width,
        "k": k,
        "status": "skipped",
        "n_extra_solutions": 0,
        "extra_solutions": [],
        "n_false_candidates": 0,
    }
    if (
        level != "L3"
        and len(net.weights) == 2
        and net.n_outputs == 1
        and task.target_acc == task.protect_acc == 1.0
    ):
        search_alternatives(task, version_idx, record, start + time_limit, max_solutions)
    record["seconds"] = round(monotonic() - start, 6)
    return record


def search_alternatives(
    task: EditTask, version_idx: int, record: dict, deadline: float, max_solutions: int
) -> None:
    label = f"{task.task_id} v{version_idx}"
    if task.solutions is None:
        raise ValueError(f"{label} 缺少参考解")
    reference = Patch(zero_units=task.solutions[version_idx])
    if not task.evaluate(version_idx, reference)["success"]:
        raise ValueError(f"{label} 的参考解未通过 evaluate：{reference.zero_units}")

    contributions, original = compute_unit_contributions(task, version_idx)
    _, hidden_width = contributions.shape
    expected = np.where(task.target_mask, task.target_fn, task.orig_fn)
    delta = original - expected
    tolerance = 0.5 + 1e-6
    k = record["k"]
    constraints = [
        LinearConstraint(contributions, delta - tolerance, delta + tolerance),
        LinearConstraint(np.ones(hidden_width), -np.inf, k),
        exclude_patch(hidden_width, reference.zero_units),
    ]
    bounds = Bounds(np.zeros(hidden_width), np.ones(hidden_width))
    integrality = np.ones(hidden_width, dtype=np.int8)
    objective = np.zeros(hidden_width)
    excluded = {reference.zero_units}
    extras = record["extra_solutions"]
    record["status"] = "timeout"

    while len(extras) < max_solutions:
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        result = milp(
            objective,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"time_limit": remaining},
        )
        if result.status == 2:
            record["status"] = "multiple" if extras else "unique"
            break
        if result.status not in (0, 1):
            raise RuntimeError(f"{label} MILP 状态 {result.status}：{result.message}")
        if result.status == 1 and result.x is None:
            break
        if result.x is None or np.any(np.abs(result.x - np.rint(result.x)) > 1e-5):
            raise RuntimeError(f"{label} MILP 未返回整数候选：{result.message}")
        units = tuple(int(u) for u in np.flatnonzero(result.x > 0.5))
        if units in excluded or len(units) > k:
            raise RuntimeError(f"{label} MILP 返回已排除或超出基数限制的补丁：{units}")

        if task.evaluate(version_idx, Patch(zero_units=units))["success"]:
            extras.append(list(units))
        else:
            record["n_false_candidates"] += 1
        if result.status == 1:
            break
        excluded.add(units)
        constraints.append(exclude_patch(hidden_width, units))
    if len(extras) == max_solutions:
        record["status"] = "multiple"
    record["n_extra_solutions"] = len(extras)


def read_records(path: Path) -> dict[tuple[str, int], dict]:
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = record["task_id"], record["version_idx"]
                if key in records:
                    raise ValueError(f"重复版本 {key}")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}：{exc}") from exc
            records[key] = record
    return records


def status_counts(records: list[dict]) -> str:
    counts = Counter(record["status"] for record in records)
    return (
        f"版本数 {len(records)}，唯一 {counts['unique']}，多解 {counts['multiple']}，"
        f"未判完 {counts['timeout']}，跳过 {counts['skipped']}"
    )


def report(records: list[dict]) -> None:
    cells = defaultdict(list)
    for record in records:
        cells[record["S"], record["level"], record["decoy"]].append(record)
    print("单隐层合格补丁唯一性核验")
    print(status_counts(records))
    print()
    print("S × 档 × 诱饵")
    for (size, level, decoy), rows in sorted(cells.items()):
        print(f"{size} {level} {decoy}  {status_counts(rows)}")
        with_extras = [row for row in rows if row["n_extra_solutions"]]
        if with_extras:
            counts = Counter(row["n_extra_solutions"] for row in with_extras)
            sizes = Counter(len(units) for row in with_extras for units in row["extra_solutions"])
            print(f"  已找到的额外解数 → 版本数  {dict(sorted(counts.items()))}")
            print(f"  额外解大小 → 解数  {dict(sorted(sizes.items()))}")

    print("\n多解明细（仅列已找到的额外补丁，每版本最多记录到运行上限）")
    for record in records:
        if record["n_extra_solutions"]:
            suffix = "（搜索未判完）" if record["status"] == "timeout" else ""
            print(f"  {record['task_id']} v{record['version_idx']}  {record['extra_solutions']}{suffix}")
    print("\n未判完与跳过的版本")
    for record in records:
        if record["status"] in ("timeout", "skipped"):
            print(f"  {record['task_id']} v{record['version_idx']}  {record['status']}")
    print(f"\n放宽约束下被 evaluate 判假的候选  {sum(r['n_false_candidates'] for r in records)}")

    print("\nU2（描述）")
    for level in ("L0", "L1", "L2"):
        print(f"  {level}  {status_counts([row for row in records if row['level'] == level])}")

    scope = [
        row for row in records
        if row["level"] == "L25" and row["S"] in U1_TASK_COUNTS and row["version_idx"] in U1_VERSIONS
    ]
    scope_counts = Counter((row["S"], row["version_idx"]) for row in scope)
    missing = sum(
        max(0, expected - scope_counts[size, version])
        for size, expected in U1_TASK_COUNTS.items()
        for version in U1_VERSIONS
    )
    print("\nU1（S3、S4 L2.5，版本 0、1）")
    for size in U1_TASK_COUNTS:
        print(f"  {size}  {status_counts([row for row in scope if row['S'] == size])}")
    witnesses = sum(bool(row["n_extra_solutions"]) for row in scope)
    unique = sum(row["status"] == "unique" for row in scope)
    if witnesses:
        verdict = "不成立"
    elif missing or unique != len(scope):
        verdict = "有未判完"
    else:
        verdict = "成立"
    print(
        f"U1（S3、S4 L2.5，版本 0、1）{verdict}（{status_counts(scope)}，缺行 {missing}，"
        f"已证多解 {witnesses} 个版本，含未判完版本中的反例）"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, default=ROOT / "data" / "sweep")
    parser.add_argument("--only", nargs="+", default=[], help="只跑匹配任一任务 ID 前缀的任务")
    parser.add_argument("--versions", nargs="+", type=int, default=list(U1_VERSIONS))
    parser.add_argument("--time-limit", type=float, default=300)
    parser.add_argument("--max-solutions", type=int, default=20)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "uniqueness" / "sweep.jsonl")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(list(read_records(args.out).values()))
        return
    if not math.isfinite(args.time_limit) or args.time_limit <= 0 or args.max_solutions <= 0:
        parser.error("--time-limit 和 --max-solutions 必须为有限正数")
    if min(args.versions) < 0:
        parser.error("--versions 必须为非负整数")

    paths = sorted(
        path for path in args.task_dir.glob("*.pkl")
        if not args.only or path.stem.startswith(tuple(args.only))
    )
    if not paths:
        parser.error(f"{args.task_dir} 没有匹配的任务")
    done = set(read_records(args.out)) if args.out.exists() else set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as stream:
        for path in paths:
            versions = [
                version for version in dict.fromkeys(args.versions) if (path.stem, version) not in done
            ]
            if not versions:
                continue
            task = load_task(path)
            for version in versions:
                record = check_version(
                    task, version, time_limit=args.time_limit, max_solutions=args.max_solutions
                )
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                print(
                    f"{task.task_id} v{version}  {record['status']}  "
                    f"+{record['n_extra_solutions']}  {record['seconds']:.3f} s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
