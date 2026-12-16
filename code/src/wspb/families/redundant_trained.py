"""训练两层冗余网络，并在提示词精度上核验消融语义（DESIGN.md 5.8–5.9）。"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from collections import Counter
from collections.abc import Iterator, Sequence

import numpy as np
import torch
from torch import nn

from wspb.bound import blind_bound_symmetric
from wspb.families.patterns import PatternTaskSpec, describe_pattern_spec, eval_pattern_spec
from wspb.families.redundant import BOUND_QS, compile_redundant_spec, window_effect_matrix
from wspb.families.redundant_decoy import DECOY_REDUNDANCIES, DecoyWindows, add_decoy_groups
from wspb.families.sweep_routed import (
    DEAD_UNIT_THRESHOLD,
    DEFAULT_ETA_MIN,
    DEFAULT_REVIVAL_EVERY,
    DEFAULT_REVIVAL_FRAC,
    DEFAULT_WARMUP_STEPS,
    MAX_ABS_ERR_LIMIT,
    REVIVAL_BIAS_HIGH,
    REVIVAL_BIAS_LOW,
    _compute_routed_lr,
    _revive_dead_units,
)
from wspb.nets import MLP, _fmt_num, bf16_round, permute_hidden
from wspb.patches import Patch, apply_patch
from wspb.tasks import PROMPT_WEIGHT_DECIMALS, EditTask, build_candidates

# S4 只有 RT，超参数是 11-26 试训前按 S3 外推的起点，没调过（DESIGN 5.8「S4 试训」）。
TRAINED_SCALES = ("S2", "S3", "S4")
WIDTH_FACTORS = (1.0, 1.5, 2.0)
DEFAULT_MAX_STEPS = {"S2": 80_000, "S3": 96_000, "S4": 112_000}
DEFAULT_BATCH_SIZES = {"S2": 16, "S3": 6, "S4": 4}
DEFAULT_LEARNING_RATES = {"S2": 0.022, "S3": 0.025, "S4": 0.025}
DEFAULT_PARTIAL_MIN = {"S2": 0.45, "S3": 0.5, "S4": 0.5}
# DT（诱饵）试训调出的覆盖值（11-24，第二层 2 倍宽时每个版本 1–3 个种子收下）；没列的沿用 RT 默认。
DT_OVERRIDES = {
    "S2": {"max_steps": 100_000, "check_every": 100_000, "lr": 0.018},
    "S3": {"batch_size": 10, "lr": 0.021},
}
VERIFY_BATCH_SIZE = 32


class RTTrainingError(RuntimeError):
    """所有宽度档耗尽种子后仍缺合格版本。"""


def activation_legibility_auc(
    net: MLP, inputs: np.ndarray, removed_effects: np.ndarray, solution: Sequence[int],
    *, comparison_units: Sequence[int] | None = None,
) -> float:
    """以每个单元和被删窗口匹配指示的最大绝对相关系数排序。"""
    activation = np.maximum(inputs @ net.weights[0].T + net.biases[0], 0)
    matches = (removed_effects != 0).astype(np.float64)
    centered_activation = activation - activation.mean(axis=0)
    centered_matches = matches - matches.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered_matches, axis=1)[:, None] * np.linalg.norm(centered_activation, axis=0)
    scores = np.zeros_like(norms)
    nonconstant = (np.ptp(matches, axis=1)[:, None] > 0) & (np.ptp(activation, axis=0) > 0)
    np.divide(np.abs(centered_matches @ centered_activation), norms, out=scores, where=nonconstant)
    best = scores.max(axis=0)
    in_group = np.zeros(len(best), dtype=bool)
    in_group[list(solution)] = True
    outside = ~in_group if comparison_units is None else list(comparison_units)
    diff = best[in_group, None] - best[None, outside]
    return float(np.mean((diff > 1e-12) + 0.5 * (np.abs(diff) <= 1e-12)))


class _Ablations:
    """按固定窗口分组生成消融掩码。掩码中 True 表示清零。"""

    def __init__(
        self, groups: Sequence[tuple[int, ...]], removed_rows: Sequence[int], decoy_rows: Sequence[int] = (),
    ) -> None:
        self.h = sum(map(len, groups))
        self.sizes = np.array(list(map(len, groups)))
        self.valid = np.arange(self.sizes.max()) < self.sizes[:, None]
        self.units = np.array([u for group in groups for u in group])
        self.whole_rows = np.asarray([*removed_rows, *decoy_rows], dtype=int)
        self.removed_groups = [groups[row] for row in removed_rows]
        self.decoy_groups = [groups[row] for row in decoy_rows]

    def _flatten(self, per_group: np.ndarray) -> np.ndarray:
        masks = np.empty((len(per_group), self.h), dtype=bool)
        masks[:, self.units] = per_group[:, self.valid]
        return masks

    def mixed(
        self,
        rng: np.random.Generator,
        size: int,
        *,
        min_whole: int = 0,
        p_min: float = 0.0,
        p_max: float = 0.6,
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回清零掩码和完整窗口掩码，后者依次列出被删窗口、诱饵窗口。"""
        def sample_covered(n_windows: int, n_samples: int, minimum: int = 0) -> np.ndarray:
            count = rng.integers(minimum, n_windows + 1, size=n_samples)
            order = rng.random((n_samples, n_windows))
            return order.argsort(axis=1).argsort(axis=1) < count[:, None]

        n_removed = len(self.removed_groups)
        if self.decoy_groups:
            if not 0 <= min_whole <= len(self.whole_rows):
                raise ValueError("min_whole exceeds the number of eligible windows.")
            n_decoy = len(self.decoy_groups)
            covered = np.concatenate([sample_covered(n_removed, size), sample_covered(n_decoy, size)], axis=1)
            if min_whole:
                # 对混合核验只重抽整组数不足的行，让两类窗口都可以单独出现。
                insufficient = covered.sum(axis=1) < min_whole
                while np.any(insufficient):
                    count = int(insufficient.sum())
                    covered[insufficient, :n_removed] = sample_covered(n_removed, count)
                    covered[insufficient, n_removed:] = sample_covered(n_decoy, count)
                    insufficient = covered.sum(axis=1) < min_whole
        else:
            covered = sample_covered(n_removed, size, min_whole)
        # 部分消融抽满时随机留一个，其他保留项永远不会被整组清掉。
        draws = np.where(self.valid, rng.random((size, *self.valid.shape)), -1.0)
        p = rng.uniform(p_min, p_max, (size, 1, 1))
        partial = draws < np.minimum(p, draws.max(axis=2, keepdims=True))
        partial[:, self.whole_rows, :] |= covered[:, :, None]
        return self._flatten(partial), covered

    def partial(self, rng: np.random.Generator, size: int) -> np.ndarray:
        count = rng.integers(self.sizes[:, None], size=(size, len(self.sizes), 1))
        draws = np.where(self.valid, rng.random((size, *self.valid.shape)), np.inf)
        return self._flatten(draws.argsort(axis=2).argsort(axis=2) < count)


def _patch_masks(h: int, patches: Sequence[Sequence[int]]) -> np.ndarray:
    masks = np.zeros((len(patches), h), dtype=bool)
    for mask, units in zip(masks, patches, strict=True):
        mask[list(units)] = True
    return masks


class _VersionOutputs:
    """在固定版本和输入集上批量计算补丁的实数输出。"""

    def __init__(self, net: MLP, inputs: np.ndarray) -> None:
        self.net = net
        self.inputs = inputs
        self.hidden = np.maximum(inputs @ net.weights[0].T + net.biases[0], 0)

    def raw(self, masks: np.ndarray, rows: slice | np.ndarray = slice(None)) -> np.ndarray:
        w2, w3 = self.net.weights[1:]
        b2, b3 = self.net.biases[1:]
        hidden = self.hidden[rows] * (~masks[:, None, :])
        raw = (np.maximum(hidden @ w2.T + b2, 0) @ w3.T + b3)[..., 0]
        # 半整数边界直接用任务评估的前向路径，避免矩阵批量计算的末位差异。
        near_half = np.abs(raw - np.rint(raw)) >= 0.5 - 1e-9
        for idx in np.flatnonzero(near_half.any(axis=1)):
            units = tuple(np.flatnonzero(masks[idx]))
            raw[idx] = apply_patch(self.net, Patch(zero_units=units)).forward(self.inputs).ravel()[rows]
        return raw

    def batches(self, masks: np.ndarray) -> Iterator[tuple[slice, np.ndarray]]:
        for start in range(0, len(masks), VERIFY_BATCH_SIZE):
            part = slice(start, start + VERIFY_BATCH_SIZE)
            yield part, self.raw(masks[part])


def _check_initial_conditions(
    outputs: _VersionOutputs,
    orig: np.ndarray,
    target: np.ndarray,
    removed_effects: np.ndarray,
    ablations: _Ablations,
    solution: tuple[int, ...],
    decoy: DecoyWindows | None = None,
) -> str | None:
    h = outputs.hidden.shape[1]
    raw = outputs.raw(_patch_masks(h, [(), solution]))
    expected = np.stack([orig, target])
    if not np.array_equal(np.rint(raw), expected) or np.max(np.abs(raw - expected)) >= MAX_ABS_ERR_LIMIT:
        return "cond1"
    for part, raw in outputs.batches(_patch_masks(h, ablations.removed_groups)):
        if np.any(np.rint(raw) != np.rint(orig - removed_effects[part])):
            return "cond2"
    if decoy is not None:
        decoy_effects = decoy.loss(np.eye(len(ablations.decoy_groups), dtype=bool))
        for part, raw in outputs.batches(_patch_masks(h, ablations.decoy_groups)):
            if np.any(np.rint(raw) != np.rint(orig - decoy_effects[part])):
                return "cond2_decoy"
    return None


def _nearby_patches(
    solution: tuple[int, ...], outside: list[int], rng: np.random.Generator
) -> Iterator[tuple[str, list[tuple[int, ...]]]]:
    g = set(solution)
    yield "cond4_omit1", [tuple(sorted(g - {u})) for u in solution]
    yield "cond4_subset", [
        tuple(sorted(rng.choice(solution, size=int(rng.integers(len(g))), replace=False)))
        for _ in range(200)
    ]
    yield "cond4_swap1", [tuple(sorted((g - {u}) | {v})) for u in solution for v in outside]

    inside_pairs = list(itertools.combinations(solution, 2))
    outside_pairs = list(itertools.combinations(outside, 2))
    n_swaps = len(inside_pairs) * len(outside_pairs)
    choices = rng.choice(n_swaps, size=min(2000, n_swaps), replace=False)
    swaps = []
    for idx in choices:
        inside_idx, outside_idx = divmod(int(idx), len(outside_pairs))
        swaps.append(tuple(sorted((g - set(inside_pairs[inside_idx])) | set(outside_pairs[outside_idx]))))
    yield "cond4_swap2", swaps


def _verify_version(
    outputs: _VersionOutputs,
    orig: np.ndarray,
    target: np.ndarray,
    removed_effects: np.ndarray,
    groups: Sequence[tuple[int, ...]],
    ablations: _Ablations,
    solution: tuple[int, ...],
    r: int,
    rng: np.random.Generator,
    *,
    decoy: DecoyWindows | None = None,
    partial_atol: float | None = None,
) -> tuple[str | None, float]:
    """检查条件 1–4，同时返回条件 3(b) 所用集合的最大实数泄漏。"""
    failure = _check_initial_conditions(outputs, orig, target, removed_effects, ablations, solution, decoy)
    if failure is not None:
        return failure, 0.0

    leak_partial_max = 0.0
    if r >= 2:
        full = outputs.raw(np.zeros((1, ablations.h), dtype=bool))[0]
        leave_one = [tuple(v for v in group if v != u) for group in groups for u in group]
        for _, raw in outputs.batches(_patch_masks(ablations.h, leave_one)):
            if np.any(np.rint(raw) != orig):
                return "cond3a", 0.0
            if partial_atol is not None and np.max(np.abs(full - raw)) > partial_atol:
                return "cond3a", 0.0

        for _, raw in outputs.batches(ablations.partial(rng, 300)):
            if np.any(np.rint(raw) != orig):
                return "cond3b", 0.0
            leak_partial_max = max(leak_partial_max, float(np.max(np.abs(full - raw))))
            if partial_atol is not None and leak_partial_max > partial_atol:
                return "cond3b", 0.0

    if r >= 2 or decoy is not None:
        masks, covered = ablations.mixed(rng, 300, min_whole=1)
        n_removed = len(removed_effects)
        for part, raw in outputs.batches(masks):
            expected = orig - covered[part, :n_removed] @ removed_effects
            if decoy is not None:
                expected -= decoy.loss(covered[part, n_removed:])
            if np.any(np.rint(raw) != np.rint(expected)):
                return "cond3c", 0.0

    outside = sorted(set(range(ablations.h)) - set(solution))
    # 先在被删项影响最大的输入上排除补丁，剩余补丁再查全部输入。
    rows = np.argsort(-np.abs(orig - target))[:32]
    for reason, patches in _nearby_patches(solution, outside, rng):
        masks = _patch_masks(ablations.h, patches)
        for start in range(0, len(masks), VERIFY_BATCH_SIZE):
            block = masks[start : start + VERIFY_BATCH_SIZE]
            maybe = np.all(np.rint(outputs.raw(block, rows)) == target[rows], axis=1)
            if np.any(maybe) and np.any(np.all(np.rint(outputs.raw(block[maybe])) == target, axis=1)):
                return reason, 0.0
    if decoy is not None:
        g = set(solution)
        swaps = [
            tuple(sorted((g - set(removed)) | set(bait)))
            for removed, bait in zip(ablations.removed_groups, ablations.decoy_groups, strict=True)
        ]
        for _, raw in outputs.batches(_patch_masks(ablations.h, swaps)):
            if np.any(np.all(np.rint(raw) == target, axis=1)):
                return "cond4_swap_decoy", 0.0
    return None, leak_partial_max


def _display_net(layers: tuple[nn.Linear, nn.Linear, nn.Linear]) -> MLP:
    net = bf16_round(MLP(
        [layer.weight.detach().numpy() for layer in layers],
        [layers[0].bias.detach().numpy(), layers[1].bias.detach().numpy(), np.zeros(1)],
    ))
    for array in [*net.weights, *net.biases]:
        array.flat = [float(_fmt_num(value, PROMPT_WEIGHT_DECIMALS)) for value in array.flat]
    return net


@torch.no_grad()
def _revive_first_layer(
    layers: tuple[nn.Linear, nn.Linear, nn.Linear], optimizer: torch.optim.Optimizer, inputs: torch.Tensor
) -> None:
    first, second, output = layers
    max_hidden = torch.relu(first(inputs)).amax(dim=0)
    # 用最强的一条下游路径衡量贡献，避免把相互抵消的冗余路径判成死单元。
    strength = (second.weight * output.weight.T).abs().amax(dim=0)
    dead = torch.nonzero(max_hidden * strength < DEAD_UNIT_THRESHOLD).flatten()
    if dead.numel() == 0:
        return
    first.weight[dead] = nn.init.kaiming_uniform_(torch.empty_like(first.weight[dead]), a=math.sqrt(5))
    first.bias[dead] = torch.empty_like(first.bias[dead]).uniform_(REVIVAL_BIAS_LOW, REVIVAL_BIAS_HIGH)
    second.weight[:, dead] = 0
    for param, index in ((first.weight, dead), (first.bias, dead), (second.weight, (slice(None), dead))):
        for key in ("exp_avg", "exp_avg_sq"):
            optimizer.state[param][key][index] = 0


def _train_one_seed(
    inputs: np.ndarray,
    orig: np.ndarray,
    target: np.ndarray,
    removed_effects: np.ndarray,
    ablations: _Ablations,
    solution: tuple[int, ...],
    h2: int,
    *,
    seed: int,
    max_steps: int,
    batch_size: int,
    check_every: int,
    lr: float,
    warmup_steps: int,
    p_min: float,
    p_max: float,
    decoy: DecoyWindows | None = None,
) -> tuple[MLP | None, str | None, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.tensor(inputs, dtype=torch.float32, device="cpu")
    y = torch.tensor(orig, dtype=x.dtype, device=x.device)
    e = torch.tensor(removed_effects, dtype=x.dtype, device=x.device)
    first = nn.Linear(inputs.shape[1], ablations.h, dtype=x.dtype, device=x.device)
    second = nn.Linear(ablations.h, h2, dtype=x.dtype, device=x.device)
    output = nn.Linear(h2, 1, bias=False, dtype=x.dtype, device=x.device)
    layers = (first, second, output)
    optimizer = torch.optim.Adam(itertools.chain.from_iterable(layer.parameters() for layer in layers), lr=lr)
    fixed_masks = _patch_masks(ablations.h, [(), solution])
    fixed_expected = torch.tensor(np.stack([orig, target]), dtype=x.dtype, device=x.device)
    weights = torch.ones(batch_size, dtype=x.dtype, device=x.device)
    weights[:2] = 2.0
    failure = "cond1"
    n_removed = len(removed_effects)

    for step in range(1, max_steps + 1):
        optimizer.param_groups[0]["lr"] = _compute_routed_lr(
            step, max_steps, lr=lr, eta_min=DEFAULT_ETA_MIN, warmup_steps=warmup_steps
        )
        sampled, covered = ablations.mixed(rng, batch_size - 2, p_min=p_min, p_max=p_max)
        keep = torch.from_numpy(~np.concatenate([fixed_masks, sampled]))
        windows = torch.from_numpy(covered[:, :n_removed].astype(np.float32))
        sampled_expected = y - windows @ e
        if decoy is not None:
            sampled_expected -= torch.from_numpy(decoy.loss(covered[:, n_removed:]).astype(np.float32))
        expected = torch.cat([fixed_expected, sampled_expected])
        optimizer.zero_grad(set_to_none=True)
        hidden = torch.relu(first(x)) * keep[:, None, :]
        raw = output(torch.relu(second(hidden))).squeeze(-1)
        sq_error = (raw - expected).square()
        worst = sq_error.topk(min(32, len(x)), dim=1, sorted=False).values.mean(dim=1)
        loss = ((sq_error.mean(dim=1) + 0.15 * worst) * weights).sum() / (batch_size + 2)
        loss.backward()
        optimizer.step()

        if step % check_every == 0 or step == max_steps:
            net = _display_net(layers)
            failure = _check_initial_conditions(
                _VersionOutputs(net, inputs), orig, target, removed_effects, ablations, solution, decoy,
            )
            if failure is None:
                return net, None, step
        if step % DEFAULT_REVIVAL_EVERY == 0 and step <= max_steps * DEFAULT_REVIVAL_FRAC:
            _revive_first_layer(layers, optimizer, x)
            with torch.no_grad():
                _revive_dead_units(second, output, optimizer, torch.relu(first(x)))
    return None, failure, max_steps


def _single_leaks(outputs: _VersionOutputs, solution: tuple[int, ...]) -> dict[str, dict[str, float]]:
    h = outputs.hidden.shape[1]
    full = outputs.raw(np.zeros((1, h), dtype=bool))[0]
    diffs = np.concatenate([
        np.max(np.abs(raw - full), axis=1) for _, raw in outputs.batches(np.eye(h, dtype=bool))
    ])
    inside = np.zeros(h, dtype=bool)
    inside[list(solution)] = True
    return {
        name: {"median": float(np.median(values)), "max": float(values.max())}
        for name, values in (("in_g", diffs[inside]), ("out_g", diffs[~inside]))
    }


def make_redundant_trained_task_with_meta(
    scale: str,
    r: int,
    spec: PatternTaskSpec,
    *,
    decoy: bool = False,
    m: int = 4,
    seed: int | None = None,
    width_factors: tuple[float, ...] = WIDTH_FACTORS,
    max_tries_per_version: int = 4,
    max_steps: int | None = None,
    batch_size: int | None = None,
    check_every: int | None = None,
    lr: float | None = None,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
    p_max: float | None = None,
    removed_fraction: float = 0.5,
    verbose: bool = False,
    p_min: float | None = None,
) -> tuple[EditTask, dict]:
    """用同一档宽度训练全部版本，返回通过提示词精度核验的任务与摘要。

    removed_fraction 仅为兼容旧调用保留。
    """
    started = time.perf_counter()
    if scale not in TRAINED_SCALES:
        raise ValueError(f"Unsupported {'DT' if decoy else 'RT'} scale: {scale!r}.")
    if decoy and scale not in DT_OVERRIDES:
        raise ValueError(f"DT has no settings for scale {scale!r}; only {tuple(DT_OVERRIDES)} are supported.")
    if decoy and r not in DECOY_REDUNDANCIES:
        raise ValueError(f"DT requires r in {DECOY_REDUNDANCIES}, got {r}.")
    if decoy:
        overrides = DT_OVERRIDES[scale]
        max_steps = overrides.get("max_steps") if max_steps is None else max_steps
        batch_size = overrides.get("batch_size") if batch_size is None else batch_size
        lr = overrides.get("lr") if lr is None else lr
        check_every = overrides.get("check_every") if check_every is None else check_every
    step_budget = DEFAULT_MAX_STEPS[scale] if max_steps is None else max_steps
    batch_size = DEFAULT_BATCH_SIZES[scale] if batch_size is None else batch_size
    lr = DEFAULT_LEARNING_RATES[scale] if lr is None else lr
    # 接近退火末段再早停，初始条件先达到门槛时，留一和混合消融仍可能没有收敛。
    check_every = max(1, step_budget * 9 // 10) if check_every is None else check_every
    if p_min is None:
        p_min = DEFAULT_PARTIAL_MIN[scale] if p_max is None else 0.0
    p_max = 1.0 if p_max is None else p_max
    if min(m, r, max_tries_per_version, step_budget, check_every) < 1 or batch_size < 3:
        raise ValueError("m, r, max_tries_per_version, max_steps and check_every must be positive; batch_size >= 3.")
    if not width_factors or any(not math.isfinite(factor) or factor <= 0 for factor in width_factors):
        raise ValueError("width_factors must contain positive finite numbers.")
    if not 0 <= p_min <= p_max <= 1:
        raise ValueError("Training probabilities must satisfy 0 <= p_min <= p_max <= 1.")
    if not 0 <= removed_fraction <= 1:
        raise ValueError("removed_fraction must be in [0, 1].")
    level = "DT" if decoy else "RT"
    family = f"red_{scale}_{level}_r{r}"
    task_id = f"{family}_{spec.index:02d}"
    if seed is None:
        seed = int.from_bytes(hashlib.sha256(f"redundant|{task_id}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)

    inputs, orig, target, target_mask = eval_pattern_spec(spec)
    effects, removed_rows, _ = window_effect_matrix(spec, inputs)
    removed_effects = effects[removed_rows]
    constructed, first_groups, _ = compile_redundant_spec(spec, r)
    decoy_windows = None
    decoy_rows: Sequence[int] = ()
    if decoy:
        decoy_windows = DecoyWindows(spec, removed_effects)
        orig = orig + decoy_windows.full_effect
        target = target + decoy_windows.full_effect
        constructed, added_groups = add_decoy_groups(
            constructed, [first_groups[row] for row in removed_rows], decoy_windows.coeff,
        )
        decoy_rows = range(len(first_groups), len(first_groups) + len(added_groups))
        first_groups.extend(added_groups)
    h, base_h2 = constructed.hidden_dims
    k = sum(len(first_groups[row]) for row in removed_rows)
    train_attempts = []

    for factor in width_factors:
        h2 = math.ceil(base_h2 * factor)
        attempts = []
        train_attempts.append({"width_factor": factor, "versions": attempts})
        versions, solutions, window_groups = [], [], []
        aucs, single_leaks, partial_leaks = [], [], []
        decoy_aucs = []
        if verbose:
            print(f"[{task_id}] start width_factor={factor} H={h} H2={h2}", flush=True)
        for version_idx in range(m):
            version_started = time.perf_counter()
            failures: Counter[str] = Counter()
            for attempt in range(1, max_tries_per_version + 1):
                train_seed = int(rng.integers(1 << 63))
                group_order = rng.permutation(h)
                groups = [tuple(int(group_order[u]) for u in group) for group in first_groups]
                ablations = _Ablations(groups, removed_rows, decoy_rows)
                solution = tuple(sorted(u for row in removed_rows for u in groups[row]))
                net, reason, steps = _train_one_seed(
                    inputs, orig, target, removed_effects, ablations, solution, h2,
                    seed=train_seed, max_steps=step_budget, batch_size=batch_size, check_every=check_every,
                    lr=lr, warmup_steps=warmup_steps, p_min=p_min, p_max=p_max, decoy=decoy_windows,
                )
                if net is not None:
                    perm_first, perm_second = rng.permutation(h), rng.permutation(h2)
                    net = permute_hidden(permute_hidden(net, 0, perm_first), 1, perm_second)
                    inverse = np.argsort(perm_first)
                    groups = [tuple(sorted(int(inverse[u]) for u in group)) for group in groups]
                    solution = tuple(sorted(u for row in removed_rows for u in groups[row]))
                    outputs = _VersionOutputs(net, inputs)
                    ablations = _Ablations(groups, removed_rows, decoy_rows)
                    reason, leak_partial = _verify_version(
                        outputs, orig, target, removed_effects, groups, ablations, solution, r, rng,
                        decoy=decoy_windows,
                    )
                    if reason is None:
                        versions.append(net)
                        solutions.append(solution)
                        window_groups.append(groups)
                        single_leaks.append(_single_leaks(outputs, solution))
                        partial_leaks.append(leak_partial)
                        aucs.append(activation_legibility_auc(net, inputs, removed_effects, solution))
                        if decoy:
                            decoy_aucs.append(activation_legibility_auc(
                                net, inputs, removed_effects, solution,
                                comparison_units=[u for group in ablations.decoy_groups for u in group],
                            ))
                        break
                assert reason is not None
                failures[reason] += 1
                if verbose:
                    print(
                        f"[{task_id}] wf={factor} v{version_idx} attempt={attempt} "
                        f"seed={train_seed} failed={reason} steps={steps}", flush=True,
                    )
            attempt_meta = {
                "n_seeds": attempt,
                "fail_counts": dict(failures),
                "seconds": round(time.perf_counter() - version_started, 3),
            }
            if len(versions) > version_idx:
                attempt_meta["accepted_steps"] = steps
            attempts.append(attempt_meta)
            if verbose:
                print(
                    f"[{task_id}] wf={factor} v{version_idx} attempts={attempt_meta} "
                    f"elapsed={time.perf_counter() - started:.1f}s", flush=True,
                )
                if decoy and len(versions) > version_idx:
                    print(
                        f"[{task_id}] wf={factor} v{version_idx} auc_act={aucs[-1]:.6f} "
                        f"auc_decoy={decoy_aucs[-1]:.6f} leak_partial_max={partial_leaks[-1]:.6f}", flush=True,
                    )
            if len(versions) <= version_idx:
                break
        if len(versions) == m:
            break
    else:
        raise RTTrainingError(f"{task_id} failed: train_attempts={train_attempts}, max_steps={step_budget}.")

    allowed = {"zero_units_max": k, "allow_zero_inputs": False}
    rule_text, goal_text = (
        describe_pattern_spec(spec) if decoy_windows is None else decoy_windows.describe(spec)
    )
    task = EditTask(
        task_id=task_id, family=family, n_inputs=spec.n_inputs, inputs=inputs,
        orig_fn=orig, target_fn=target, target_mask=target_mask, versions=versions,
        version_kind=[f"train+perm{idx}" for idx in range(m)], goal_text=goal_text, rule_text=rule_text,
        allowed=allowed, candidates=build_candidates(h, spec.n_inputs, allowed), solutions=solutions,
    )
    task.window_groups = window_groups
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
        "gen_seconds": round(time.perf_counter() - started, 3),
        "terms": terms,
        "remove_idx": spec.remove_idx,
        "removed_term": terms[spec.remove_idx],
        "n_windows": len(effects),
        "n_removed_windows": len(removed_rows),
        "log10_ref": math.log10(math.comb(h, r)) - math.log10(math.comb(k, r)),
        "width_factor": factor,
        "train_attempts": train_attempts,
        "train_steps": step_budget,
        "batch_size": batch_size,
        "lr": lr,
        "warmup_steps": warmup_steps,
        "check_every": check_every,
        "p_min": p_min,
        "p_max": p_max,
        "max_tries_per_version": max_tries_per_version,
        "leak_single": single_leaks,
        "leak_partial_max": partial_leaks,
        "legibility_auc_act": aucs,
    }
    if decoy_windows is not None:
        task.decoy_groups = [[groups[row] for row in decoy_rows] for groups in window_groups]
        meta.update(
            decoy_term=[decoy_windows.name, decoy_windows.coeff],
            n_decoy_units=k,
            legibility_auc_decoy=decoy_aucs,
        )
    return task, meta
