"""用取整区间估计单元贡献，并按估计的不确定性挑选查询。"""

from __future__ import annotations

import math

import numpy as np

from wspb.blackbox import OracleLike, TaskSpec, _raw_matches_spec, run_round_lsq, solve_offline
from wspb.patches import Patch

ESTIMATORS = ("ls", "deadzone")
POLICIES = ("uniform", "thompson")
_RIDGE = 1e-6
_FIT_STEPS = 24
_FIT_TOL = 1e-6
_INPUT_BLOCK = 256
_ROUND_NOISE_STD = 1 / math.sqrt(12)


def _fit_deadzone(
    design: np.ndarray, outputs: np.ndarray, gram: np.ndarray, least_squares: np.ndarray,
) -> np.ndarray:
    """以 XᵀX + λI 为步长矩阵，对区间损失做加速梯度迭代。"""
    regularized_gram = gram + _RIDGE * np.eye(len(gram))
    projected_step = np.linalg.solve(regularized_gram, design.T)
    coefficients = np.empty_like(least_squares)
    for start in range(0, outputs.shape[1], _INPUT_BLOCK):
        block = slice(start, start + _INPUT_BLOCK)
        lower = outputs[:, block].astype(np.float64) - 0.5
        upper = lower + 1.0
        theta = extrapolated = least_squares[:, block]
        momentum = 1.0
        for _ in range(_FIT_STEPS):
            prediction = design @ extrapolated
            # 预条件梯度步等价于对投影后的预测做一次带 ridge 的最小二乘。
            np.clip(prediction, lower, upper, out=prediction)
            updated = projected_step @ prediction
            change = updated - theta
            if np.max(np.abs(change)) <= _FIT_TOL:
                theta = updated
                break
            next_momentum = (1.0 + math.sqrt(1.0 + 4.0 * momentum**2)) / 2.0
            extrapolated = updated + ((momentum - 1.0) / next_momentum) * change
            theta, momentum = updated, next_momentum
        coefficients[:, block] = theta
    return coefficients


class _Observations:
    """累计最小二乘充分统计量，区间估计时额外留存设计和整数输出。"""

    def __init__(self, n_hidden: int, n_inputs: int, capacity: int, estimator: str) -> None:
        n_coefficients = n_hidden + 1
        self.count = 0
        self.gram = np.zeros((n_coefficients, n_coefficients))
        self.rhs = np.zeros((n_coefficients, n_inputs))
        self.design = self.outputs = None
        if estimator == "deadzone":
            self.design = np.zeros((capacity, n_coefficients))
            self.outputs = np.empty((capacity, n_inputs), dtype=np.int16)

    def append(self, units: tuple[int, ...], observed: np.ndarray) -> None:
        indices = [0, *(unit + 1 for unit in units)]
        self.gram[np.ix_(indices, indices)] += 1
        self.rhs[indices] += observed
        if self.design is not None and self.outputs is not None:
            self.design[self.count, indices] = 1
            if self.outputs.dtype == np.int16 and (
                observed.min(initial=0) < -32768 or observed.max(initial=0) > 32767
            ):
                wide = np.empty(self.outputs.shape, dtype=np.int64)
                wide[: self.count] = self.outputs[: self.count]
                self.outputs = wide
            self.outputs[self.count] = observed
        self.count += 1

    def fit(self) -> np.ndarray:
        least_squares = np.linalg.solve(self.gram, self.rhs)
        if self.design is None or self.outputs is None:
            return least_squares
        return _fit_deadzone(
            self.design[: self.count], self.outputs[: self.count], self.gram, least_squares,
        )


def run_round_interval(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
    budget: int,
    *,
    estimator: str = "deadzone",
    policy: str = "thompson",
) -> tuple[tuple[int, ...] | None, str]:
    """只从取整查询和公开任务规格估计贡献，首次查到成功补丁时返回。"""
    if estimator not in ESTIMATORS or policy not in POLICIES:
        raise ValueError(f"未知的估计器或查询策略：{estimator!r}、{policy!r}")
    if estimator == "ls" and policy == "uniform":
        return run_round_lsq(oracle, spec, rng, budget)
    if oracle.n_queries >= budget:
        return None, "budget_exhausted"

    n_hidden = spec.n_hidden
    k = min(max(spec.k, 0), n_hidden)
    if k == 0:
        observed = oracle.query(Patch())
        if _raw_matches_spec(observed, spec):
            return (), "stage=initial"
        return None, "budget_exhausted" if oracle.n_queries == budget else "search_space_exhausted"

    observations = _Observations(n_hidden, len(spec.orig_fn), budget - oracle.n_queries, estimator)
    seen: set[tuple[int, ...]] = set()
    seen_k = 0
    n_k_subsets = math.comb(n_hidden, k)

    def observe(units: tuple[int, ...]) -> bool:
        nonlocal seen_k
        observed = oracle.query(Patch(zero_units=units))
        assert isinstance(observed, np.ndarray)
        if _raw_matches_spec(observed, spec):
            return True
        if len(units) == k and units not in seen:
            seen_k += 1
        seen.add(units)
        observations.append(units, observed)
        return False

    for unit in range(-1, n_hidden):
        if oracle.n_queries >= budget:
            return None, "budget_exhausted"
        units = () if unit == -1 else (unit,)
        if observe(units):
            return units, "stage=initial"

    next_fit = observations.count
    n_active = 0

    def note(label: str) -> str:
        return f"{label}; active={n_active}" if policy == "thompson" else label

    while oracle.n_queries < budget:
        if observations.count == next_fit:
            coefficients = observations.fit()
            f0, a_hat = coefficients[0], -coefficients[1:].T
            if policy == "uniform":
                next_fit *= 2
                tried: set[tuple[int, ...]] = set()
                for attempt in range(1, 7):
                    if oracle.n_queries >= budget or observations.count >= next_fit:
                        break
                    candidate, stage = solve_offline(a_hat, f0, spec, spec.k, rng, exclude=tried)
                    if candidate is None:
                        break
                    if observe(candidate):
                        return candidate, f"stage={stage}; verify={attempt}"
                    tried.add(candidate)
                continue

            next_fit += max(16, next_fit // 2)
            covariance = np.linalg.inv(observations.gram)
            scale = _ROUND_NOISE_STD * np.maximum(0.0, covariance.diagonal()[1:])

        if policy == "thompson":
            sampled = a_hat + rng.standard_normal(a_hat.shape) * scale
            # 保留盒约束、MILP 和第一次局部搜索，每次提案省去额外的随机重启。
            candidate, stage = solve_offline(sampled, f0, spec, spec.k, rng, max_restarts=0)
            if candidate is not None and candidate not in seen:
                n_active += 1
                if observe(candidate):
                    return candidate, note(f"stage=thompson_{stage}")
                continue

        if seen_k == n_k_subsets:
            return None, note("search_space_exhausted")
        while True:
            units = tuple(sorted(rng.choice(n_hidden, size=k, replace=False).tolist()))
            if units not in seen:
                break
        if observe(units):
            return units, note("stage=sample")

    return None, note("budget_exhausted")
