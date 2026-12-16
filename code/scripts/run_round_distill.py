"""在版本 0、1 探索 scanfit，预注册冻结后才在版本 2、3 配对计分。

scanfit 见 docs/round_distill_strategy.md，版本、种子和查询预算见
prereg/2026-12-08_round_distill.md。冻结后 B5 求解失败的处理见补充说明 2
prereg/2026-12-09_supp2_round_distill.md，计分前的冻结锁改核对它的第七节。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from run_blackbox import derive_seed
from run_feedback_curves import ROOT, SEEDS, TASK_DIR, TASK_IDS
from run_round_interval import _lock_exclusive, run_version as run_interval_version
from wspb.blackbox import QueryOracle, TaskSpec
from wspb.patches import Patch
from wspb.prereg_lock import NotFrozenError, import_closure, verify_frozen
from wspb.round_distill import DEFAULT_CONFIG, FROZEN_CONFIG, ScanfitConfig, run_scanfit
from wspb.tasks import EditTask, load_task

BUDGET = 20_000
# 原预注册 12-08 已冻结；B5 的改动经补充说明 2 重新冻结，它的第七节钉住原预注册和全部必需文件。
PREREG_PATH = ROOT / "prereg/2026-12-09_supp2_round_distill.md"
RUN_DIR = ROOT / "runs" / "round_distill"
SMOKE_DIR = ROOT / "runs" / "round_distill_smoke"
VERSIONS = {"explore": (0, 1), "scored2": (2, 3)}
ARMS = ("scanfit", "interval")
SCANFIT_METHOD = "round_distill_scanfit"
INTERVAL_ALGO = "deadzone+uniform"
INTERVAL_CONFIG = {"estimator": "deadzone", "policy": "uniform"}
RunKey = tuple[str, int, str, str, int]
# 冻结检查时第七节必须钉住的文件（相对 code/）。
# 计分前必须由第七节钉住的文件：两个入口的项目内导入闭包（含 round_interval、blackbox、tasks 等）+ 策略文档和补充说明
# + 数据：16 个任务文件、K2 对照的 interval fit 校准记录、定 FROZEN_CONFIG 和阈值所依据的探索配置与汇总、正式汇总读的 LLM 会话 N。
REQUIRED_FILES = (
    *import_closure(("scripts/run_round_distill.py", "scripts/analyze_round_distill.py")),
    "docs/round_distill_strategy.md",
    "prereg/2026-12-08_round_distill.md",  # 原预注册（12-08 冻结，有自己的 OpenTimestamps 回执）
    "prereg/2026-12-08_supp_round_distill.md",  # 第二次批准的补充说明（阈值和 FROZEN_CONFIG 的出处）
    "prereg/2026-12-09_supp2_round_distill.diff",  # 补充说明 2 相对 12-08 冻结版的代码差异
    *(f"data/sweep/{task_id}.pkl" for task_id in TASK_IDS),
    "runs/round_interval/calib.jsonl",
    "runs/round_distill/configs_e1.json",
    "runs/round_distill/configs_e2.json",
    "runs/round_distill/explore_summary.json",
    "runs/l25_midtier/summary.txt",  # 正式汇总并列的 rounded LLM 会话 N（16 个规格都在这一份里）
)
# 每行记下算法文件的哈希；续跑和汇总只接受同一版算法跑出的行。
CODE_SHA256 = hashlib.sha256((ROOT / "src/wspb/round_distill.py").read_bytes()).hexdigest()


def _run_scanfit_version(
    task: EditTask, version_idx: int, config: ScanfitConfig, seed: int, budget: int,
) -> dict:
    started = perf_counter()
    spec = TaskSpec.from_task(task, version_idx)
    oracle = QueryOracle(task, version_idx, "round")
    max_units = 0

    class PublicOracle:
        __slots__ = ()

        @property
        def n_queries(self) -> int:
            return oracle.n_queries

        def query(self, patch: Patch) -> np.ndarray:
            nonlocal max_units
            max_units = max(max_units, len(patch.zero_units))
            return oracle.query(patch)

    rng = np.random.default_rng(derive_seed(seed, task.task_id, version_idx, SCANFIT_METHOD))
    stats: dict = {}
    units, note = run_scanfit(PublicOracle(), spec, rng, budget, config=config, stats=stats)
    success = units is not None and task.evaluate(version_idx, Patch(zero_units=units))["success"]
    if units is not None and not success:
        note = f"{note}; evaluate_failed"
    return {
        "task_id": task.task_id, "version_idx": version_idx, "n_hidden": spec.n_hidden, "k": spec.k,
        "method": SCANFIT_METHOD, "seed": seed, "first_success": oracle.n_queries if success else None,
        "n_queries": oracle.n_queries, "zero_units": list(units) if units is not None else None,
        "note": note, "stats": stats, "max_units_per_query": max_units,
        "seconds": round(perf_counter() - started, 6), "budget": budget,
    }


def _run_file(work: tuple[Path, int, str, str, ScanfitConfig | None, int, int]) -> dict:
    path, version_idx, arm, config_name, config, seed, budget = work
    task = load_task(path)
    if task.task_id != path.stem:
        raise ValueError(f"任务文件名与任务 ID 不符，{path}")
    if arm == "interval":
        row = run_interval_version(task, version_idx, INTERVAL_ALGO, seed)
        row.pop("algo")
        spec = TaskSpec.from_task(task, version_idx)
        # 冻结的 interval 入口只返回总查询数。K1 的逐查询统计用于 scanfit。
        row.update(n_hidden=spec.n_hidden, k=spec.k, stats={}, max_units_per_query=None)
        config_values = INTERVAL_CONFIG
    else:
        assert config is not None
        row = _run_scanfit_version(task, version_idx, config, seed, budget)
        config_values = asdict(config)
    return dict(row, arm=arm, config_name=config_name, config=config_values, code_sha256=CODE_SHA256)


def record_key(row: dict) -> RunKey:
    return row["task_id"], row["version_idx"], row["arm"], row["config_name"], row["seed"]


def read_records(path: Path) -> dict[RunKey, dict]:
    records = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = record_key(row)
                if key in records:
                    raise ValueError(f"重复运行 {key}")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path} 第 {line_no} 行，{exc}") from exc
            records[key] = row
    return records


def read_configs(path: Path) -> dict[str, ScanfitConfig]:
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(values, dict) or not values:
        raise ValueError("配置文件须为非空的 {名字: 参数字典}")
    return {name: ScanfitConfig(**parameters) for name, parameters in values.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", choices=VERSIONS, default="explore")
    parser.add_argument("--arms", nargs="+", choices=ARMS, help="探索默认 scanfit，计分默认两臂")
    parser.add_argument("--configs", type=Path, help="探索配置 JSON，保留配置书写顺序")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--only", default="", help="任务 ID 子串")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--out", type=Path, help="结果目录，默认 runs/round_distill，冒烟默认 runs/round_distill_smoke")
    parser.add_argument("--allow-scored", action="store_true", help="显式允许已冻结的计分运行")
    parser.add_argument("--budget", type=int, default=BUDGET, help="查询预算，冒烟时可调小")
    parser.add_argument("--smoke", action="store_true", help="在专用目录执行探索冒烟")
    args = parser.parse_args(argv)

    if args.versions == "scored2" and not args.allow_scored:
        parser.error("正式版本 scored2 已锁定，须显式传入 --allow-scored")
    if args.smoke and args.versions != "explore":
        parser.error("--smoke 只允许 explore 版本")
    if not 1 <= args.budget <= BUDGET or (args.budget != BUDGET and not args.smoke):
        parser.error("默认预算为 20,000，只有 --smoke 可以调小")

    arms = tuple(dict.fromkeys(args.arms or (ARMS[:1] if args.versions == "explore" else ARMS)))
    if args.versions == "scored2":
        try:
            verify_frozen(PREREG_PATH, required=REQUIRED_FILES)
        except NotFrozenError as exc:
            parser.error(str(exc))
        if FROZEN_CONFIG is None:
            parser.error("FROZEN_CONFIG 未填，拒绝运行 scored2")
        from analyze_round_distill import THRESHOLDS, threshold_problem  # 函数内导入：analyze 模块反过来导入本模块

        if (problem := threshold_problem(THRESHOLDS)) is not None:
            parser.error(f"analyze_round_distill.THRESHOLDS {problem}，拒绝运行 scored2")
        if args.configs is not None:
            parser.error("scored2 只使用 FROZEN_CONFIG，--configs 仅用于 explore")
        configs = {"frozen": FROZEN_CONFIG}
    else:
        if "interval" in arms:
            parser.error("explore 只允许 scanfit 臂")
        try:
            configs = read_configs(args.configs) if args.configs else {"default": DEFAULT_CONFIG}
        except (OSError, TypeError, ValueError) as exc:
            parser.error(f"无法读取探索配置，{exc}")

    out = (args.out or (SMOKE_DIR if args.smoke else RUN_DIR)).resolve()
    output = out / f"{args.versions}.jsonl"
    # 测试可以把 SMOKE_DIR 指到其拥有的临时目录。
    if args.smoke and not output.resolve().is_relative_to(SMOKE_DIR.resolve()):
        parser.error(f"--smoke 只允许写入 {SMOKE_DIR}")
    versions = VERSIONS[args.versions]
    paths = [TASK_DIR / f"{task_id}.pkl" for task_id in TASK_IDS if args.only in task_id]
    if not paths:
        parser.error("没有匹配的任务")
    for path in paths:
        if not path.is_file():
            parser.error(f"找不到任务文件 {path}")

    config_sets = {"scanfit": configs, "interval": {INTERVAL_ALGO: None}}
    out.mkdir(parents=True, exist_ok=True)
    with output.open("a+b") as stream:
        try:
            _lock_exclusive(stream)
        except OSError:
            parser.error(f"{output} 正由另一个运行进程写入")
        try:
            done = read_records(output)
        except ValueError as exc:
            parser.error(str(exc))
        if any(row["budget"] != args.budget or row["version_idx"] not in versions for row in done.values()):
            parser.error(f"{output} 含不同版本集或预算的运行")
        if any(row.get("code_sha256") != CODE_SHA256 for row in done.values()):
            parser.error(f"{output} 含另一版 round_distill.py 跑出的运行（或没记算法哈希），换输出目录")
        for row in done.values():
            name = row["config_name"]
            if row["arm"] == "scanfit" and name in configs and row["config"] != asdict(configs[name]):
                parser.error(f"{output} 中的配置 {name} 已用过另一组参数")

        pending = [
            (path, version, arm, name, config, seed, args.budget)
            for seed in dict.fromkeys(args.seeds)
            for path in paths
            for version in versions
            for arm in arms
            for name, config in config_sets[arm].items()
            if (path.stem, version, arm, name, seed) not in done
        ]
        print(f"{args.versions} 已有 {len(done)} 条记录，本次待跑 {len(pending)} 条", flush=True)
        if not pending:
            return
        if stream.seek(0, os.SEEK_END):
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                stream.write(b"\n")

        def write(row: dict) -> None:
            stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            stream.flush()
            print(
                f"{row['task_id']} v{row['version_idx']} {row['arm']}/{row['config_name']} 种子 {row['seed']}，"
                f"查询 {row['n_queries']}，首次成功 {row['first_success']}，{row['note']}，{row['seconds']:.3f} 秒",
                flush=True,
            )

        if args.jobs == 1:
            for work in pending:
                write(_run_file(work))
        else:
            with get_context("spawn").Pool(args.jobs) as pool:
                # 依提交顺序写行，保留同批配置的顺序以供探索并列时使用。
                for row in pool.imap(_run_file, pending):
                    write(row)


if __name__ == "__main__":
    main()
