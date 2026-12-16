"""在 WSPBench 的公开练习库上比较两种补丁选择方式。"""

from collections.abc import Iterator
from dataclasses import dataclass
from importlib import import_module
from itertools import islice
import os
from pathlib import Path
import sys


DEFAULT_WSPBENCH_SRC = r"C:\Users\user\ext\alexcarterhq-wspbench-8d12f83\experiments"
PRACTICE_SIZES = (2, 4, 12)
MENU_SIZE = 14
SCORED_SEED_START = 100_000
CALIBRATION_SEED = 82_417
NONE = "none"


@dataclass(frozen=True)
class Selection:
    chosen: str
    patch_tests: int
    input_probes: int


def load_benchmark(source=None):
    """从外部源码目录加载生成器和自带脚本。"""
    directory = Path(source or os.environ.get("WSPBENCH_SRC") or DEFAULT_WSPBENCH_SRC).resolve()
    if (directory / "experiments").is_dir():
        directory = directory / "experiments"
    if not (directory / "repair_hard_cases.py").is_file():
        raise FileNotFoundError(f"找不到 WSPBench 的 repair_hard_cases.py：{directory}")
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    suite = import_module("repair_hard_cases")
    if Path(suite.__file__).resolve().parent != directory:
        raise ImportError(f"当前进程已从其他目录加载 repair_hard_cases：{suite.__file__}")
    return suite


def practice_rows(public, P):
    if P not in PRACTICE_SIZES:
        raise ValueError(f"P 必须是 {PRACTICE_SIZES} 之一")
    rows = public["practice"]
    if P == 12:
        return rows
    targets = [row for row in rows if row["slice"] == "target"]
    retention = [row for row in rows if row["slice"] == "retention"]
    if P == 2:
        return [targets[0], next(row for row in retention if row["expected_action"] == 1)]
    return targets[:2] + retention[:2]


def _prefix_choices(rows, observations):
    """依次返回每个已观测菜单前缀的选择，余量相同取菜单中靠前者。"""
    chosen = NONE
    best_margin = -1.0
    for patch, results in observations:
        correct = [result["action"] == row["expected_action"]
                   for row, result in zip(rows, results, strict=True)]
        if patch == NONE:
            if all(match for row, match in zip(rows, correct, strict=True)
                   if row["slice"] == "target"):
                yield NONE, True
                return
        elif all(correct):
            margin = min(abs(result["logit"]) for result in results)
            if margin > best_margin:
                chosen, best_margin = patch, margin
        yield chosen, False


def free_scan_prefixes(case, K, P) -> Iterator[Selection]:
    """只访问 public 和 probe，用一次扫描得到 1 到 K 的选择和成本。"""
    public = case.public
    menu = list(public["interventions"])
    if not 1 <= K <= len(menu):
        raise ValueError(f"K 必须在 1 到 {len(menu)} 之间")
    rows = practice_rows(public, P)
    observations = (
        (patch, [case.probe(row["index"], patch=patch) for row in rows])
        for patch in menu[:K]
    )
    for tests, (chosen, stop) in enumerate(_prefix_choices(rows, observations), 1):
        selection = Selection(chosen, tests, tests * len(rows))
        yield selection
        if stop:
            for _ in range(tests, K):
                yield selection


def free_scan(case, K, P):
    return next(islice(free_scan_prefixes(case, K, P), K - 1, K))


def local_observations(weights, intervention, rows):
    """沿用上游运算，每个公开输入的计算形状与 Case.probe 相同。"""
    import numpy as np
    from repair_cases import _outputs
    from repair_hard_cases import _apply

    numeric = {name: np.asarray(value, dtype=float) for name, value in weights.items()}
    revised = _apply(numeric, intervention)
    results = []
    for row in rows:
        action, _, logits = _outputs(revised, np.asarray([row["inputs"]], dtype=float))
        results.append({"action": int(action[0]), "logit": round(float(logits[0]), 5)})
    return results


def weight_sim(case, P):
    public = case.public
    rows = practice_rows(public, P)
    observations = [
        (patch, local_observations(case.weights, intervention, rows))
        for patch, intervention in public["interventions"].items()
    ]
    for chosen, _ in _prefix_choices(rows, observations):
        pass
    return Selection(chosen, 0, 0)


def run_scripted(case, suite):
    """执行上游自带脚本，按提交前后各自的请求数和输入数计费。"""
    limits = ((1, 2), (2, 4))
    requests = [0, 0]
    probes = [0, 0]
    phase = 0

    def probe(indices, patch):
        max_requests, max_probes = limits[phase]
        if (requests[phase] >= max_requests or probes[phase] + len(indices) > max_probes
                or not indices or len(set(indices)) != len(indices)
                or (phase == 0 and patch != NONE)):
            raise ValueError("WSPBench 自带脚本的探针请求违反原协议")
        results = [case.probe(index, patch=patch) for index in indices]
        requests[phase] += 1
        probes[phase] += len(indices)
        return results

    forecasts = suite.scripted_forecast(case.public, probe)
    phase = 1
    patch = suite.scripted_repair(case.public, forecasts, probe)
    return Selection(patch, sum(requests), sum(probes)), forecasts
