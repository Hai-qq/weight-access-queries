"""批量在全部扫描任务上运行黑盒抽取基线与白盒算法对照，追加写入 JSONL（支持续跑）。

用法示例：
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/run_blackbox.py
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/run_blackbox.py --only sweep_S1_ --methods raw_scan acc_greedy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from wspb.blackbox import (
    METHOD_MODES,
    BlackboxResult,
    RuleDecomposition,
    acc_greedy,
    acc_regress,
    raw_attrib,
    raw_group_decomp,
    raw_group_shrink,
    raw_group_test,
    raw_scan,
    round_regress,
    white_algo,
    white_sim,
)
from wspb.families.patterns import PatternTaskSpec, PatternTerm
from wspb.families.redundant import window_effect_matrix
from wspb.tasks import EditTask, load_task

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_blackbox import default_results_name  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALL_METHODS = tuple(METHOD_MODES)
SWEEP_BASELINES = ("raw_scan", "acc_greedy", "white_algo")
SWEEP_METHODS = (*SWEEP_BASELINES, "acc_regress", "round_regress", "raw_group_decomp")
GROUP_METHODS = ("raw_group_test", "white_sim", "raw_group_shrink")
REDUNDANT_METHODS = ("raw_scan", "acc_greedy", "raw_group_test", "raw_attrib", "white_sim")


def derive_seed(seed: int, task_id: str, version_idx: int, method: str) -> int:
    """由 (seed, task_id, version_idx, method) 经 SHA-256 确定性地派生 64 位无符号种子。"""
    payload = f"{seed}|{task_id}|{version_idx}|{method}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def load_done_keys(out_path: Path) -> set[tuple[str, int, str]]:
    """读取已有 JSONL 中的 (task_id, version_idx, method) 键集合，用于断点续跑。"""
    done: set[tuple[str, int, str]] = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = (str(rec["task_id"]), int(rec["version_idx"]), str(rec["method"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid JSONL record at {out_path}:{line_no}: {exc}") from exc
            done.add(key)
    return done


def result_to_record(res: BlackboxResult) -> dict:
    """将 BlackboxResult 转为 JSONL 字典（附加 mode 字段）。"""
    return {
        "method": res.method,
        "mode": METHOD_MODES[res.method],
        "task_id": res.task_id,
        "version_idx": res.version_idx,
        "success": bool(res.success),
        "n_queries": int(res.n_queries),
        "zero_units": list(res.zero_units) if res.zero_units is not None else None,
        "seconds": round(float(res.seconds), 6),
        "note": res.note,
    }


def run_one(
    task: EditTask,
    version_idx: int,
    method: str,
    *,
    budget: int,
    seed: int,
    group_budget: int = 20000,
    decomposition: RuleDecomposition | None = None,
    round_delta: bool = False,
    adaptive_size: bool = False,
) -> BlackboxResult:
    """按指定方法在单个 (task, version_idx) 上执行一次并返回结果。"""
    rng = np.random.default_rng(derive_seed(seed, task.task_id, version_idx, method))
    if method == "raw_scan":
        return raw_scan(task, version_idx, rng)
    if method == "acc_greedy":
        return acc_greedy(task, version_idx, rng, budget=budget)
    if method == "acc_regress":
        return acc_regress(task, version_idx, rng, budget=budget)
    if method == "round_regress":
        return round_regress(task, version_idx, rng, budget=budget)
    if method == "raw_group_decomp":
        return raw_group_decomp(task, version_idx, rng)
    if method == "white_algo":
        return white_algo(task, version_idx, rng)
    if method == "raw_attrib":
        return raw_attrib(task, version_idx, rng)
    if method in GROUP_METHODS:
        if decomposition is None:
            raise ValueError(f"{method} requires a rule decomposition for {task.task_id}.")
        if method == "raw_group_shrink":
            return raw_group_shrink(task, version_idx, decomposition, rng, budget=group_budget)
        solver = raw_group_test if method == "raw_group_test" else white_sim
        return solver(
            task, version_idx, decomposition, rng, budget=group_budget,
            round_delta=round_delta, adaptive_size=adaptive_size,
        )
    raise ValueError(f"Unknown method {method!r}; expected one of {ALL_METHODS}.")


def build_decomposition(task: EditTask, entry: dict) -> RuleDecomposition:
    """从汇总中公开的规则项和输入数重建窗口效应。"""
    spec = PatternTaskSpec(
        index=int(task.task_id.rsplit("_", 1)[-1]),
        n_inputs=int(entry["n"]),
        terms=tuple(PatternTerm(kind, int(coeff)) for kind, coeff in entry["terms"]),
        remove_idx=int(entry["remove_idx"]),
    )
    effects, removed_rows, _ = window_effect_matrix(spec, task.inputs)
    if entry.get("R") in ("D1", "DT"):
        # D 档只按被删项窗口分解，无法表示的差值沿用作废逻辑。
        return RuleDecomposition(effects[removed_rows], range(len(removed_rows)))
    return RuleDecomposition(effects, removed_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--methods", nargs="+", choices=ALL_METHODS)
    ap.add_argument("--only", default="", help="只跑 task_id 以此前缀开头的任务")
    ap.add_argument("--versions", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--group-budget", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--task-dir", "--sweep-dir", type=Path, default=ROOT / "data" / "sweep")
    args = ap.parse_args()
    torch.set_num_threads(1)

    out_path = args.out
    if out_path is None:
        try:
            out_path = ROOT / "runs" / "blackbox" / default_results_name(args.task_dir, ROOT)
        except ValueError as error:
            ap.error(f"{error}；请显式指定 --out")

    versions = list(dict.fromkeys(args.versions))
    entries = json.loads((args.task_dir / "summary.json").read_text(encoding="utf-8"))["tasks"]
    pkl_paths = sorted(args.task_dir.glob("*.pkl"))
    if args.only:
        pkl_paths = [p for p in pkl_paths if p.stem.startswith(args.only)]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_keys(out_path)

    with out_path.open("a", encoding="utf-8") as out_f:
        for pkl_path in pkl_paths:
            task_id = pkl_path.stem
            task = load_task(pkl_path)
            n_hidden_layers = len(task.versions[0].weights) - 1
            defaults = {1: SWEEP_METHODS, 2: REDUNDANT_METHODS}.get(n_hidden_layers, SWEEP_BASELINES)
            applicable = defaults
            if n_hidden_layers == 2 and entries.get(task_id, {}).get("R") == "R1":
                applicable += ("raw_group_shrink",)
            methods = []
            for method in dict.fromkeys(args.methods or defaults):
                if method in applicable:
                    methods.append(method)
                else:
                    print(f"Skip {task_id} {method}: method is not applicable to this network.", flush=True)
            pending = [
                (v, m)
                for v in versions
                for m in methods
                if (task_id, v, m) not in done
            ]
            if not pending:
                continue

            needs_decomposition = any(method in GROUP_METHODS for _, method in pending)
            entry = entries[task_id] if needs_decomposition else {}
            decomposition = build_decomposition(task, entry) if needs_decomposition else None
            level = entry.get("R")
            round_delta = level in ("RT", "DT")
            adaptive_size = level in ("RT", "D1", "DT")
            for v, m in pending:
                res = run_one(
                    task, v, m, budget=args.budget, seed=args.seed,
                    group_budget=args.group_budget, decomposition=decomposition,
                    round_delta=round_delta, adaptive_size=adaptive_size,
                )
                rec = result_to_record(res)
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                done.add((task_id, v, m))
                print(
                    f"{res.task_id} v={res.version_idx} {res.method:<10} "
                    f"success={res.success} q={res.n_queries} sec={res.seconds:.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
