"""一次长跑记录首次成功的查询序号，用于 accuracy 与 rounded 预算曲线。"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from run_blackbox import derive_seed
from wspb.blackbox import (
    METHOD_MODES,
    QueryOracle,
    TaskSpec,
    run_acc_greedy,
    run_acc_regress,
    run_round_lsq,
    run_round_regress,
)
from wspb.patches import Patch
from wspb.tasks import EditTask, load_task

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "data" / "sweep"
TASK_IDS = tuple(
    f"sweep_S4_L25_d0_{suffix}"
    for suffix in ("01", "02", "03", "04", "05c1", "05c3", "06c1", "06c3",
                   "08c1", "08c3", "09c1", "09c3", "10c1", "10c3", "11c1", "11c3")
)
VERSION_SETS = {"scored": (0, 1), "calib": (2, 3)}
SEEDS = (0, 1, 2, 3, 4)
ALGORITHMS = {
    "G-acc": ("acc_greedy", run_acc_greedy),
    "Reg-acc": ("acc_regress", partial(run_acc_regress, fixed_phase1=True)),
    "G-round": ("acc_greedy", run_acc_greedy),
    "Reg-round": ("round_regress", partial(run_round_regress, fixed_phase1=True)),
    "LS-round": ("round_lsq", run_round_lsq),
}
# 回归基线的本地搜索用尽后，每次重启都要按得分从高往低走过全部已查过的集合，
# 计算量随查询数平方增长（校准 02 v2：2 万次 1.5 秒、4 万次 446 秒），所以只跑到 2 万次。
# 轨迹和预算无关，档位曲线在更大的读数点上按 2 万次时的解出数计，是下界（预注册第二部分）。
BUDGET_CAPS = {"Reg-acc": 20_000, "Reg-round": 20_000}


def algo_budget(algo: str, budget: int) -> int:
    """该算法实际要跑的预算：不超过它的上限。"""
    return min(budget, BUDGET_CAPS.get(algo, budget))


class RoundedAccuracyOracle:
    """从取整输出还原两区正确率，每次转发恰好一条查询。"""

    def __init__(self, rounded: QueryOracle, spec: TaskSpec) -> None:
        self._rounded = rounded
        self._spec = spec
        self._expected = np.where(spec.target_mask, spec.target_fn, spec.orig_fn)
        self._n_target = int(np.count_nonzero(spec.target_mask))
        self._n_protect = len(spec.target_mask) - self._n_target

    @property
    def n_queries(self) -> int:
        return self._rounded.n_queries

    def query(self, patch: Patch) -> dict:
        rounded = self._rounded.query(patch)
        match = rounded == self._expected
        target_correct = int(np.count_nonzero(match[self._spec.target_mask]))
        protect_correct = int(np.count_nonzero(match)) - target_correct
        target_acc = target_correct / self._n_target if self._n_target else 1.0
        protect_acc = protect_correct / self._n_protect if self._n_protect else 1.0
        return {
            "target_acc": target_acc,
            "protect_acc": protect_acc,
            "success": (
                target_acc >= self._spec.target_acc - 1e-12
                and protect_acc >= self._spec.protect_acc - 1e-12
            ),
        }


def run_version(task: EditTask, version_idx: int, algo: str, seed: int, budget: int) -> dict:
    started = perf_counter()
    spec = TaskSpec.from_task(task, version_idx)
    net = task.versions[version_idx]
    if len(net.weights) != 2 or net.n_outputs != 1:
        raise ValueError("预算曲线需要单隐层、标量输出网络")
    method, run = ALGORITHMS[algo]
    rng = np.random.default_rng(derive_seed(seed, task.task_id, version_idx, method))
    mode = "round" if algo == "G-round" else METHOD_MODES[method]
    oracle = QueryOracle(task, version_idx, mode)
    feedback = RoundedAccuracyOracle(oracle, spec) if algo == "G-round" else oracle
    units, note = run(feedback, spec, rng, budget=budget)
    success = units is not None and task.evaluate(version_idx, Patch(zero_units=units))["success"]
    if units is not None and not success:
        note = f"{note}; evaluate_failed" if note else "evaluate_failed"
    return {
        "task_id": task.task_id,
        "version_idx": version_idx,
        "algo": algo,
        "seed": seed,
        "first_success": oracle.n_queries if success else None,
        "n_queries": oracle.n_queries,
        "zero_units": list(units) if units is not None else None,
        "note": note,
        "seconds": round(perf_counter() - started, 6),
        "budget": budget,
    }


def _run_file(path: Path, version_idx: int, algo: str, seed: int, budget: int) -> dict:
    task = load_task(path)
    if task.task_id != path.stem:
        raise ValueError(f"任务文件名与任务 ID 不符：{path}")
    return run_version(task, version_idx, algo, seed, budget)


def record_key(row: dict) -> tuple[str, int, str, int]:
    return row["task_id"], row["version_idx"], row["algo"], row["seed"]


def read_records(path: Path) -> dict[tuple[str, int, str, int], dict]:
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = record_key(row)
            if key in records:
                raise ValueError(f"{path}:{line_no} 重复运行 {key}")
            records[key] = row
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=VERSION_SETS, required=True)
    parser.add_argument("--algos", choices=ALGORITHMS, nargs="+", default=tuple(ALGORITHMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--budget", type=int, default=1_000_000)
    parser.add_argument("--only", default="", help="只跑含此子串的任务 ID")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.budget < 0 or args.jobs < 1:
        parser.error("--budget 须为非负整数，--jobs 须为正整数")

    task_ids = [task_id for task_id in TASK_IDS if args.only in task_id]
    if not task_ids:
        parser.error("没有匹配的任务")
    done = read_records(args.out) if args.out.exists() else {}
    pending = []
    for task_id in task_ids:
        path = TASK_DIR / f"{task_id}.pkl"
        if not path.is_file():
            parser.error(f"找不到任务文件 {path}")
        for version_idx in VERSION_SETS[args.set]:
            for algo in dict.fromkeys(args.algos):
                budget = algo_budget(algo, args.budget)
                for seed in dict.fromkeys(args.seeds):
                    key = task_id, version_idx, algo, seed
                    if key not in done:
                        pending.append((path, version_idx, algo, seed, budget))
                    elif done[key]["budget"] != budget:
                        parser.error(f"{key} 已用预算 {done[key]['budget']} 运行，请为不同预算指定另一个 --out")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as stream:
        def write(row: dict) -> None:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(
                f"{row['task_id']} v{row['version_idx']} {row['algo']} 种子 {row['seed']}，"
                f"查询 {row['n_queries']}，首次成功 {row['first_success']}，{row['seconds']:.3f} 秒",
                flush=True,
            )

        if args.jobs == 1:
            for work in pending:
                write(_run_file(*work))
        elif pending:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                futures = [pool.submit(_run_file, *work) for work in pending]
                for future in as_completed(futures):
                    write(future.result())


if __name__ == "__main__":
    main()
