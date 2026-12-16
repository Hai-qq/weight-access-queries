"""两层冗余网络的构造、窗口效应与版本核验。"""

from __future__ import annotations

import hashlib
import itertools
import math
import time

import numpy as np

from wspb.bound import blind_bound_symmetric
from wspb.families.patterns import (
    PATTERN_BITS,
    PatternTaskSpec,
    describe_pattern_spec,
    eval_pattern_spec,
    pattern_term_width,
)
from wspb.families.redundant_decoy import DECOY_REDUNDANCIES, DECOY_SCALES, DecoyWindows, add_decoy_groups
from wspb.nets import MLP, bf16_round, permute_hidden, scale_unit
from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask, build_candidates

REDUNDANT_SCALES = ("S2", "S3", "S4")
DEFAULT_LEVELS = ("R0", "R1")
REDUNDANT_LEVELS = (*DEFAULT_LEVELS, "D1")
REDUNDANCIES = (1, 2, 3)
# 构造档（R0、R1）另允许 r=4、5，只用于拉开黑盒差距（DESIGN 5.7「r=4、5」，11-26）；默认生成仍是 1–3。
CONSTRUCTED_REDUNDANCIES = (1, 2, 3, 4, 5)
BOUND_QS = (0, 1, 10, 100)
MAX_RESAMPLES = 64
PARTIAL_ATOL = 1e-9


def _windows(spec: PatternTaskSpec) -> list[tuple[int, int | None]]:
    """按规则项和位置排序，count_1 的位置记为 None。"""
    return [
        (term_idx, None if term.kind == "count_1" else pos)
        for term_idx, term in enumerate(spec.terms)
        for pos in range(pattern_term_width(spec.n_inputs, term.kind))
    ]


def window_effect_matrix(
    spec: PatternTaskSpec, inputs: np.ndarray
) -> tuple[np.ndarray, list[int], list[tuple[str, int | None]]]:
    """返回窗口效应 (窗口数, 输入数)、被删窗口的行号及 (规则项名, 位置) 标签。"""
    bits = np.rint(inputs).astype(np.int64)
    if bits.ndim != 2 or bits.shape[1] != spec.n_inputs:
        raise ValueError(f"Expected inputs of shape (N, {spec.n_inputs}), got {bits.shape}.")
    effects = []
    removed_rows = []
    labels = []
    for row, (term_idx, pos) in enumerate(_windows(spec)):
        term = spec.terms[term_idx]
        if pos is None:
            values = bits.sum(axis=1)
        else:
            pattern = [int(bit) for bit in PATTERN_BITS[term.kind]]
            values = np.all(bits[:, pos : pos + len(pattern)] == pattern, axis=1)
        effects.append(term.coeff * values)
        labels.append((term.kind, pos))
        if term_idx == spec.remove_idx:
            removed_rows.append(row)
    return np.stack(effects), removed_rows, labels


def compile_redundant_spec(
    spec: PatternTaskSpec, r: int
) -> tuple[MLP, list[tuple[int, ...]], list[tuple[int, ...]]]:
    """编译双隐层网络，按窗口返回两层各自的单元下标。"""
    if r < 1:
        raise ValueError(f"r must be positive, got {r}.")
    windows = _windows(spec)
    n_patterns = sum(pos is not None for _, pos in windows)
    h = r * n_patterns + len(windows) - n_patterns
    h2 = n_patterns + len(windows)
    w1, b1 = np.zeros((h, spec.n_inputs)), np.zeros(h)
    w2, b2 = np.zeros((h2, h)), np.zeros(h2)
    w3 = np.zeros((1, h2))
    first_groups: list[tuple[int, ...]] = []
    second_groups: list[tuple[int, ...]] = []
    first, second = 0, 0
    for term_idx, pos in windows:
        term = spec.terms[term_idx]
        if pos is None:
            w1[first, :] = 1
            w2[second, first] = 1
            w3[0, second] = term.coeff
            n_first, n_second = 1, 1
        else:
            pattern = np.array([int(bit) for bit in PATTERN_BITS[term.kind]])
            copies = slice(first, first + r)
            # 每错一位预激活降 2，匹配预激活为 1。
            w1[copies, pos : pos + len(pattern)] = 4 * pattern - 2
            b1[copies] = 1 - 2 * pattern.sum()
            w2[second : second + 2, copies] = 2
            b2[second + 1] = -1
            w3[0, second : second + 2] = (term.coeff, -term.coeff)
            n_first, n_second = r, 2
        first_groups.append(tuple(range(first, first + n_first)))
        second_groups.append(tuple(range(second, second + n_second)))
        first += n_first
        second += n_second
    return MLP([w1, w2, w3], [b1, b2, np.zeros(1)]), first_groups, second_groups


def _verify_window_effects(
    net: MLP,
    inputs: np.ndarray,
    effects: np.ndarray,
    first_groups: list[tuple[int, ...]],
    second_groups: list[tuple[int, ...]],
) -> bool:
    """在实际权重上核对窗口彼此独立，且任意补丁的舍入输出由覆盖的窗口决定。"""
    w1, w2, w3 = net.weights
    b1, b2, b3 = net.biases
    if b3[0] != 0:
        return False
    hidden = np.maximum(inputs @ w1.T + b1, 0)
    for effect, first, second in zip(effects, first_groups, second_groups, strict=True):
        weights = w2[np.ix_(second, first)]
        biases = b2[list(second)]
        output = w3[0, list(second)]
        acts = hidden[:, first]
        if biases[0] != 0 or np.count_nonzero(w2[list(second)]) != np.count_nonzero(weights):
            return False
        if len(second) == 1:
            # 规则至多有一个 count_1 项，舍入误差不会跨窗口累积。
            actual = np.maximum(acts @ weights.T, 0) @ output
            if np.max(np.abs(actual - effect)) >= 0.5 - PARTIAL_ATOL:
                return False
        else:
            matches = effect != 0
            # 非匹配时所有副本静默。匹配时任一副本都能让两个正斜率的单元进入平台。
            if (
                biases[1] >= 0
                or np.any(weights <= 0)
                or np.any(acts[~matches] != 0)
                or np.any(acts[matches] * weights[1] + biases[1] < 0)
                or not np.array_equal(weights[0] * output[0], -weights[1] * output[1])
                or np.any(effect[matches] != biases[1] * output[1])
            ):
                return False
    return True


def _verify_nearby_patches(
    effects: np.ndarray,
    first_groups: list[tuple[int, ...]],
    removed_rows: list[int],
    solution: tuple[int, ...],
    rng: np.random.Generator,
) -> str | None:
    """按已核验的窗口效应检查少删和交换补丁。"""
    expected = effects[removed_rows].sum(axis=0)
    removed_groups = [set(first_groups[row]) for row in removed_rows]

    def is_success(cleared: set[int]) -> bool:
        covered = [row for row, group in zip(removed_rows, removed_groups, strict=True) if group <= cleared]
        return np.array_equal(effects[covered].sum(axis=0), expected)

    removed_units = set(solution)
    if any(is_success(removed_units - {unit}) for unit in solution):
        return "a one-unit omission succeeds"
    for _ in range(200):
        size = int(rng.integers(len(solution)))
        cleared = set(rng.choice(solution, size=size, replace=False))
        if is_success(cleared):
            return "a random proper subset succeeds"

    # 换出任一副本即恢复对应窗口；换入全部副本才会清除另一个窗口。
    # 先归并清除状态相同的补丁，再比较恢复和新清除的效应，覆盖所有一换一和二换二。
    removed_set = set(removed_rows)
    inside = [row for row in removed_rows for _ in first_groups[row]]
    outside = [row for row, group in enumerate(first_groups) if row not in removed_set for _ in group]
    for size in (1, 2):
        restored = {tuple(sorted(set(rows))) for rows in itertools.combinations(inside, size)}
        newly_cleared = {
            tuple(row for row in sorted(set(rows)) if rows.count(row) == len(first_groups[row]))
            for rows in itertools.combinations(outside, size)
        }
        restored_effects = {effects[list(rows)].sum(axis=0).tobytes() for rows in restored}
        if any(effects[list(rows)].sum(axis=0).tobytes() in restored_effects for rows in newly_cleared):
            return f"a {size}-unit swap succeeds"
    return None


def _verify_version(
    net: MLP,
    inputs: np.ndarray,
    orig_fn: np.ndarray,
    target_fn: np.ndarray,
    effects: np.ndarray,
    removed_rows: list[int],
    first_groups: list[tuple[int, ...]],
    second_groups: list[tuple[int, ...]],
    solution: tuple[int, ...],
    r: int,
    rng: np.random.Generator,
) -> str | None:
    """核查一个版本的原函数、参考解、少删与交换补丁、部分消融。"""
    raw = net.forward(inputs).ravel()
    if not np.array_equal(np.rint(raw), orig_fn):
        return "the network does not compute orig_fn"
    patched = apply_patch(net, Patch(zero_units=solution))
    if not np.array_equal(np.rint(patched.forward(inputs).ravel()), target_fn):
        return "the reference patch does not compute target_fn"
    if not _verify_window_effects(net, inputs, effects, first_groups, second_groups):
        return "window effects do not match the specification"
    failure = _verify_nearby_patches(effects, first_groups, removed_rows, solution, rng)
    if failure is not None or r < 2:
        return failure

    # count_1 直通单元不参与部分消融。其余窗口各保留至少一个副本。
    replicated_groups = [group for group in first_groups if len(group) > 1]
    for _ in range(50):
        cleared = tuple(
            int(unit)
            for group in replicated_groups
            for unit in rng.choice(group, size=int(rng.integers(r)), replace=False)
        )
        partial = apply_patch(net, Patch(zero_units=cleared)).forward(inputs).ravel()
        if np.max(np.abs(raw - partial)) > PARTIAL_ATOL:
            return "partial ablation changes raw output"
    return None


def make_redundant_task_with_meta(
    scale: str,
    level: str,
    r: int,
    spec: PatternTaskSpec,
    *,
    m: int = 4,
    seed: int | None = None,
) -> tuple[EditTask, dict]:
    """生成并核验冗余任务的全部版本，返回任务和汇总条目。"""
    started = time.perf_counter()
    if scale not in REDUNDANT_SCALES or level not in REDUNDANT_LEVELS:
        raise ValueError(f"Unsupported redundant task scale/level: {scale!r}, {level!r}.")
    if level == "D1" and (scale not in DECOY_SCALES or r not in DECOY_REDUNDANCIES):
        raise ValueError(f"D1 requires S2 or S3 and r in {DECOY_REDUNDANCIES}, got {scale!r}, {r}.")
    if m < 1:
        raise ValueError(f"m must be positive, got {m}.")
    family = f"red_{scale}_{level}_r{r}"
    task_id = f"{family}_{spec.index:02d}"
    if seed is None:
        seed = int.from_bytes(hashlib.sha256(f"redundant|{task_id}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)

    inputs, orig_fn, target_fn, target_mask = eval_pattern_spec(spec)
    effects, removed_rows, _ = window_effect_matrix(spec, inputs)
    base_net, first_groups, second_groups = compile_redundant_spec(spec, r)
    decoy = None
    decoy_rows = range(0)
    if level == "D1":
        # D1 和 DT 共用 5.9 的核验，构造档额外查部分消融的实数差。
        from wspb.families.redundant_trained import (
            _Ablations,
            _VersionOutputs,
            _verify_version as verify_ablation_version,
            activation_legibility_auc,
        )

        removed_effects = effects[removed_rows]
        decoy = DecoyWindows(spec, removed_effects)
        orig_fn = orig_fn + decoy.full_effect
        target_fn = target_fn + decoy.full_effect
        base_net, added_groups = add_decoy_groups(
            base_net, [first_groups[row] for row in removed_rows], decoy.coeff,
        )
        decoy_rows = range(len(first_groups), len(first_groups) + len(added_groups))
        first_groups.extend(added_groups)
    h, h2 = base_net.hidden_dims
    k = sum(len(first_groups[row]) for row in removed_rows)
    scaled = level != "R0"
    versions = []
    solutions = []
    resamples = []
    version_kind = []
    window_groups, decoy_groups = [], []
    aucs, decoy_aucs = [], []
    for version_idx in range(m):
        for redraws in range((MAX_RESAMPLES if scaled else 0) + 1):
            net = base_net
            if scaled:
                scales_first = np.exp(rng.uniform(np.log(0.25), np.log(4.0), size=h))
                scales_second = rng.choice([0.25, 0.5, 1.0, 2.0, 4.0], size=h2)
                for unit, factor in enumerate(scales_first):
                    net = scale_unit(net, 0, unit, factor)
                for unit, factor in enumerate(scales_second):
                    net = scale_unit(net, 1, unit, factor)

            perm_first, perm_second = rng.permutation(h), rng.permutation(h2)
            net = permute_hidden(permute_hidden(net, 0, perm_first), 1, perm_second)
            if scaled:
                net = bf16_round(net)
            inv_first, inv_second = np.argsort(perm_first), np.argsort(perm_second)
            version_first = [tuple(int(inv_first[u]) for u in group) for group in first_groups]
            version_second = [tuple(int(inv_second[u]) for u in group) for group in second_groups]
            solution = tuple(sorted(unit for row in removed_rows for unit in version_first[row]))
            if decoy is None:
                failure = _verify_version(
                    net, inputs, orig_fn, target_fn, effects, removed_rows, version_first,
                    version_second, solution, r, rng,
                )
            else:
                version_first = [tuple(sorted(group)) for group in version_first]
                ablations = _Ablations(version_first, removed_rows, decoy_rows)
                failure, _ = verify_ablation_version(
                    _VersionOutputs(net, inputs), orig_fn, target_fn, removed_effects,
                    version_first, ablations, solution, r, rng, decoy=decoy, partial_atol=PARTIAL_ATOL,
                )
            if failure is None:
                break
        else:
            raise RuntimeError(f"{task_id} v{version_idx} failed after {redraws} resamples: {failure}")
        versions.append(net)
        solutions.append(solution)
        resamples.append(redraws)
        version_kind.append(f"scale+perm{version_idx}" if scaled else f"perm{version_idx}")
        if decoy is not None:
            window_groups.append(version_first)
            decoy_groups.append(ablations.decoy_groups)
            aucs.append(activation_legibility_auc(net, inputs, removed_effects, solution))
            decoy_aucs.append(activation_legibility_auc(
                net, inputs, removed_effects, solution,
                comparison_units=[unit for group in ablations.decoy_groups for unit in group],
            ))

    allowed = {"zero_units_max": k, "allow_zero_inputs": False}
    rule_text, goal_text = describe_pattern_spec(spec) if decoy is None else decoy.describe(spec)
    task = EditTask(
        task_id=task_id,
        family=family,
        n_inputs=spec.n_inputs,
        inputs=inputs,
        orig_fn=orig_fn,
        target_fn=target_fn,
        target_mask=target_mask,
        versions=versions,
        version_kind=version_kind,
        goal_text=goal_text,
        rule_text=rule_text,
        allowed=allowed,
        candidates=build_candidates(h, spec.n_inputs, allowed),
        solutions=solutions,
    )
    gen_seconds = time.perf_counter() - started
    comb_hk = math.comb(h, k)
    terms = [[term.kind, term.coeff] for term in spec.terms]
    meta = {
        "task_id": task_id,
        "family": family,
        "S": scale,
        "R": level,
        "r": r,
        "n": spec.n_inputs,
        "T": len(terms),
        "H": h,
        "H2": h2,
        "k": k,
        "m": m,
        "C_H_k": comb_hk,
        "log10_C_H_k": round(math.log10(comb_hk), 4),
        "blind_bound": {str(q): blind_bound_symmetric(h, k, q, n_solutions=1) for q in BOUND_QS},
        "oracle": 1.0,
        "white_prompt_chars": len(task.render_prompt("white", 0, 0)),
        "black_prompt_chars": len(task.render_prompt("black", 0, 0)),
        "white_tools_prompt_chars": len(task.render_prompt("white_tools", 0, 0)),
        "n_candidates": len(task.candidates),
        "gen_seconds": round(gen_seconds, 3),
        "terms": terms,
        "remove_idx": spec.remove_idx,
        "removed_term": terms[spec.remove_idx],
        "n_windows": len(effects),
        "n_removed_windows": len(removed_rows),
        "log10_ref": math.log10(math.comb(h, r)) - math.log10(math.comb(k, r)),
        "resamples": resamples,
    }
    if decoy is not None:
        task.window_groups = window_groups
        task.decoy_groups = decoy_groups
        meta.update(
            decoy_term=[decoy.name, decoy.coeff],
            n_decoy_units=k,
            legibility_auc_act=aucs,
            legibility_auc_decoy=decoy_aucs,
        )
    return task, meta
