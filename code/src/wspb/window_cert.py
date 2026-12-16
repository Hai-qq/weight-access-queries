"""核验 R0、R1、D1 的窗口平台与 Assumption (A)。"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask

LEVELS = ("R0", "R1", "D1")
PLATEAU_ATOL = 1e-9
ROUND_TOL = 0.5 + 1e-6


@dataclass(frozen=True)
class WindowLayout:
    """本版本的普通窗口和诱饵窗口各自从零编号，count_1 单列。"""

    windows: tuple[tuple[int, ...], ...]
    removed: tuple[int, ...]
    decoys: tuple[tuple[int, ...], ...]
    count: tuple[int, ...]


def task_level_and_r(task_id: str) -> tuple[str, int]:
    """识别预注册范围内的构造档与冗余阶数。"""
    match = re.search(r"(?:^|_)(R0|R1|D1)_r([0-9]+)(?:_|$)", task_id)
    if match is None or int(match[2]) < 2:
        raise ValueError(f"{task_id} 须为 r ≥ 2 的 R0、R1 或 D1 任务")
    return match[1], int(match[2])


def window_layout(task: EditTask, version_idx: int) -> WindowLayout:
    """从任务元数据或旧版 R0/R1 的第一层入边恢复分组。"""
    level, r = task_level_and_r(task.task_id)
    if not 0 <= version_idx < len(task.versions):
        raise IndexError(f"版本 {version_idx} 超出 {task.task_id} 的范围")
    net = task.versions[version_idx]
    if len(net.weights) != 3 or net.n_outputs != 1 or net.act != "relu":
        raise ValueError("窗口核验需要双隐层、标量输出的 ReLU 网络")

    stored = getattr(task, "window_groups", None)
    stored_decoys = getattr(task, "decoy_groups", None)
    decoys = (
        tuple(tuple(sorted(map(int, group))) for group in stored_decoys[version_idx])
        if stored_decoys else ()
    )
    if stored is not None:
        groups = [tuple(sorted(map(int, group))) for group in stored[version_idx]]
    else:
        if level == "D1":
            raise ValueError("D1 缺少窗口分组元数据")
        # R0/R1 的正缩放和 bf16 舍入保留了窗口的入边符号。count_1 的偏置为零。
        by_pattern = defaultdict(list)
        for unit, (row, bias) in enumerate(zip(net.weights[0], net.biases[0])):
            is_count = bias == 0 and np.all(row > 0)
            by_pattern[is_count, tuple(np.sign(row))].append(unit)
        groups = [tuple(group) for group in by_pattern.values()]

    if (level == "D1") != bool(decoys) or any(len(group) != r for group in decoys):
        raise ValueError("诱饵分组与构造档或冗余阶数不符")
    regular = [group for group in groups if group not in decoys]
    all_units = sorted(unit for group in (*regular, *decoys) for unit in group)
    if all_units != list(range(net.hidden_dims[0])) or len(groups) != len(set(groups)):
        raise ValueError("窗口分组须互不相交并覆盖全部第一层单元")
    count = tuple(group[0] for group in regular if len(group) == 1)
    if len(count) > 1 or any(len(group) not in (1, r) for group in regular):
        raise ValueError(f"窗口须有 {r} 个副本，count_1 至多有一个单元")
    windows = tuple(group for group in regular if len(group) == r)
    if task.solutions is None:
        raise ValueError("任务缺少参考解")
    reference = set(task.solutions[version_idx])
    removed = tuple(index for index, group in enumerate(windows) if reference.issuperset(group))
    if not removed or reference != {unit for index in removed for unit in windows[index]}:
        raise ValueError("参考解须恰好覆盖被删窗口的全部副本")
    if decoys and len(decoys) != len(removed):
        raise ValueError("D1 的诱饵窗口数须与被删窗口数相同")
    return WindowLayout(windows, removed, decoys, count)


def _matching_inputs(inputs: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """按检测器入边的符号读取模式，对全部输入判断匹配。"""
    used = signs != 0
    return np.all(inputs[:, used] == (signs[used] > 0), axis=1)


def plateau_certificate(task: EditTask, version_idx: int) -> dict:
    """检查块结构、每个副本的饱和条件和饱和区的斜率相消。"""
    task_level_and_r(task.task_id)
    try:
        layout = window_layout(task, version_idx)
    except ValueError as exc:
        return {"pass": False, "max_dev": 0.0, "failures": [str(exc)], "checked_groups": 0}
    net = task.versions[version_idx]
    w1, w2, w3 = net.weights
    b1, b2, _ = net.biases
    inputs = task.inputs
    activations = np.maximum(inputs @ w1.T + b1, 0.0)
    signs = np.sign(w1)
    failures = []
    max_dev = 0.0

    def check_deviation(values: np.ndarray, tolerance: float, message: str) -> None:
        nonlocal max_dev
        deviation = float(np.max(np.abs(values), initial=0.0))
        max_dev = max(max_dev, deviation)
        if deviation > tolerance or not math.isfinite(deviation):
            failures.append(message)

    # 第二层单元已经重排，按完整扇入找回每对饱和单元。
    by_support = defaultdict(list)
    for row, weights in enumerate(w2):
        by_support[tuple(np.flatnonzero(weights))].append(row)
    if np.any(w2[w2 != 0] <= 0) or not np.all(np.isfinite(w2)):
        failures.append("第二层入边权重须为有限正数")

    def check_pair(label: str, groups: tuple[tuple[int, ...], ...], matches: tuple[np.ndarray, ...]) -> None:
        support = tuple(sorted(unit for group in groups for unit in group))
        rows = by_support.pop(support, [])
        if len(rows) != 2:
            failures.append(f"{label}的第二层块结构应有两个只接本组的饱和单元，实有 {len(rows)} 个")
            return
        a, b = sorted(rows, key=lambda row: b2[row], reverse=True)
        check_deviation(b2[[a]], 0.0, f"{label}的直通分支偏置须为 0")
        if not b2[b] < 0:
            failures.append(f"{label}的饱和分支偏置须为负")
        for group, mask in zip(groups, matches):
            for unit in group:
                check_deviation(activations[~mask, unit], 0.0, f"{label}副本 h{unit} 在不匹配输入上非零")
                deficit = np.maximum(-b2[b] - activations[mask, unit] * w2[b, unit], 0.0)
                check_deviation(deficit, PLATEAU_ATOL, f"{label}副本 h{unit} 单独留下时未饱和")
        slopes = w3[0, a] * w2[a, support] + w3[0, b] * w2[b, support]
        check_deviation(slopes, 0.0, f"{label}的饱和区斜率未精确相消")

    matches = tuple(_matching_inputs(inputs, signs[group[0]]) for group in layout.windows)
    for index, group in enumerate(layout.windows):
        if np.any(signs[list(group)] != signs[group[0]]):
            failures.append(f"窗口 {index} 的副本入边符号不一致")
        check_pair(f"窗口 {index} ", (group,), (matches[index],))

    if layout.decoys:
        for index, (group, removed) in enumerate(zip(layout.decoys, layout.removed)):
            if np.any(signs[list(group)] != signs[layout.windows[removed][0]]):
                failures.append(f"诱饵窗口 {index} 的副本入边符号与被删窗口 {removed} 不符")
        check_pair("共用诱饵对", layout.decoys, tuple(matches[index] for index in layout.removed))

    if layout.count:
        rows = by_support.pop(layout.count, [])
        if len(rows) != 1:
            failures.append("count_1 的第二层块结构须恰好有一个只接该单元的直通分支")
        else:
            check_deviation(b2[rows], 0.0, "count_1 的第二层偏置须为 0")
    if by_support:
        rows = sorted(row for group in by_support.values() for row in group)
        failures.append(f"第二层块结构有跨窗口或未归属的单元 {rows}")
    return {
        "pass": not failures,
        "max_dev": max_dev,
        "failures": failures,
        "checked_groups": len(layout.windows) + len(layout.decoys) + bool(layout.count),
    }


def window_milp(
    task: EditTask, version_idx: int, *, time_limit: float = 300.0, max_cuts: int = 20,
) -> dict:
    """在窗口级搜索 (A) 的反例，逐个在实际网络上精确复核。"""
    started = monotonic()
    layout = window_layout(task, version_idx)
    if not math.isfinite(time_limit) or time_limit < 0 or max_cuts < 0:
        raise ValueError("时限须为有限非负数，切割上限须为非负数")
    if task.target_acc != 1.0 or task.protect_acc != 1.0 or task.allowed.get("allow_zero_inputs"):
        raise ValueError("窗口 MILP 只支持两区门槛均为 100% 且只允许清零隐藏单元的任务")
    k = int(task.allowed["zero_units_max"])
    net = task.versions[version_idx]
    inputs = task.inputs
    reference = Patch(zero_units=task.solutions[version_idx])
    if not task.evaluate(version_idx, reference)["success"]:
        raise ValueError(f"{task.task_id} v{version_idx} 的参考解未通过精确复核")
    original = net.forward(inputs).ravel()

    def loss(group: tuple[int, ...]) -> np.ndarray:
        patched = apply_patch(net, Patch(zero_units=group))
        return original - patched.forward(inputs).ravel()

    base_groups = (*layout.windows, *layout.decoys)
    if layout.count:
        base_groups += (layout.count,)
    n_windows, n_base = len(layout.windows), len(base_groups)
    effects = np.zeros((len(inputs), n_base))
    for index, group in enumerate(layout.windows):
        effects[:, index] = loss(group)
    if layout.count:
        effects[:, n_base - 1] = loss(layout.count)

    product_rows = []
    if layout.decoys:
        signs = np.sign(net.weights[0])
        matches = np.column_stack([_matching_inputs(inputs, signs[group[0]]) for group in layout.decoys])
        patterns, pattern_idx = np.unique(matches, axis=0, return_inverse=True)
        full_loss = loss(tuple(unit for group in layout.decoys for unit in group))
        for index, pattern in enumerate(patterns):
            selected = np.flatnonzero(pattern) + n_windows
            matching = pattern_idx == index
            if len(selected) == 1:
                effects[matching, selected[0]] = full_loss[matching]
            elif len(selected) > 1:
                product_rows.append((selected, np.where(matching, full_loss, 0.0)))

    n_vars = n_base + len(product_rows)
    constraints = []
    if product_rows:
        effects = np.column_stack([effects, *(column for _, column in product_rows)])
        for aux, (selected, _) in enumerate(product_rows, start=n_base):
            # q = ∏ y：q ≤ 每个 y，且 q ≥ Σy − |M| + 1。
            rows = np.zeros((len(selected) + 1, n_vars))
            rows[np.arange(len(selected)), selected] = -1
            rows[:-1, aux] = 1
            rows[-1, selected] = 1
            rows[-1, aux] = -1
            upper = np.zeros(len(rows))
            upper[-1] = len(selected) - 1
            constraints.append(LinearConstraint(rows, -np.inf, upper))

    delta = original - np.where(task.target_mask, task.target_fn, task.orig_fn)
    costs = np.zeros(n_vars)
    costs[:n_base] = [len(group) for group in base_groups]
    removed = np.zeros(n_vars)
    removed[list(layout.removed)] = 1
    constraints.extend([
        LinearConstraint(effects, delta - ROUND_TOL, delta + ROUND_TOL),
        LinearConstraint(costs, -np.inf, k),
        LinearConstraint(removed, -np.inf, len(layout.removed) - 1),
    ])
    objective = np.zeros(n_vars)
    integrality = np.ones(n_vars, dtype=np.int8)
    bounds = Bounds(0, 1)
    counterexamples = []
    excluded = set()
    status = "timeout"
    while (remaining := started + time_limit - monotonic()) > 0:
        result = milp(
            objective, integrality=integrality, bounds=bounds, constraints=constraints,
            options={"time_limit": remaining},
        )
        if result.status == 2:
            status = "infeasible"
            break
        if result.status not in (0, 1):
            raise RuntimeError(f"{task.task_id} v{version_idx} 的 MILP 状态 {result.status}：{result.message}")
        if result.x is None or np.any(np.abs(result.x - np.rint(result.x)) > 1e-5):
            if result.status == 1:
                break
            raise RuntimeError(f"MILP 未返回整数候选：{result.message}")

        chosen = tuple(int(index) for index in np.flatnonzero(result.x[:n_base] > 0.5))
        units = tuple(sorted(unit for index in chosen for unit in base_groups[index]))
        if chosen in excluded or len(units) > k or set(layout.removed).issubset(chosen):
            raise RuntimeError(f"MILP 返回已切割或违反约束的候选补丁：{units}")
        if task.evaluate(version_idx, Patch(zero_units=units))["success"]:
            counterexamples.append({
                "windows": [index for index in chosen if index < n_windows],
                "decoy_windows": [index - n_windows for index in chosen if n_windows <= index < n_windows + len(layout.decoys)],
                "count_unit": bool(layout.count and n_base - 1 in chosen),
                "units": list(units),
            })

        if result.status == 1 or len(excluded) == max_cuts:
            break
        # 只排除这套窗口取值，保留其真子集、超集及其他诱饵选择。
        cut = np.zeros(n_vars)
        cut[:n_base] = 1
        cut[list(chosen)] = -1
        constraints.append(LinearConstraint(cut, 1 - len(chosen), np.inf))
        excluded.add(chosen)

    return {
        "status": "counterexample" if counterexamples else status,
        "counterexamples": counterexamples,
        "n_cuts": len(excluded),
        "seconds": monotonic() - started,
    }
