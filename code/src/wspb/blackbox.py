"""黑盒抽取基线、查询预言机与白盒算法对照。"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property, partial
from heapq import heappop, heappush
from itertools import combinations, product
from typing import Protocol

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.stats import mode as column_mode

from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask

METHOD_MODES: dict[str, str] = {
    "raw_scan": "raw",
    "acc_greedy": "acc",
    "white_algo": "white",
    "raw_group_test": "raw",
    "raw_group_shrink": "raw",
    "complement_scan": "raw",
    "complement_pair": "raw",
    "complement_pair_v2": "raw",
    "raw_attrib": "raw",
    "white_sim": "white",
    "acc_regress": "acc",
    "round_regress": "round",
    "round_lsq": "round",
    "raw_group_decomp": "raw",
}
_RAW_GROUP_SIZE = 2
_RAW_GROUP_TOL = 3e-6
_RAW_GROUP_COEFF_TOL = 1e-3
_RAW_QUERY_DIFF_TOL = 1e-6
_RAW_GROUP_RESTARTS = 64
_RAW_GROUP_STEPS = 2000
_RAW_GROUP_TIME_LIMIT = 20.0


@dataclass
class BlackboxResult:
    """单个（任务, 版本, 方法）的运行结果。"""

    method: str
    task_id: str
    version_idx: int
    success: bool
    n_queries: int
    zero_units: tuple[int, ...] | None
    seconds: float
    note: str = ""


@dataclass(frozen=True)
class TaskSpec:
    """黑盒算法可见的任务公开信息（不含权重、版本列表或参考解）。"""

    task_id: str
    n_hidden: int
    k: int
    orig_fn: np.ndarray
    target_fn: np.ndarray
    target_mask: np.ndarray
    target_acc: float
    protect_acc: float
    inputs: np.ndarray | None = None

    @classmethod
    def from_task(cls, task: EditTask, version_idx: int) -> TaskSpec:
        """从 EditTask 提取非权重公开元数据。"""
        if not (0 <= version_idx < len(task.versions)):
            raise IndexError(f"version_idx {version_idx} out of range [0, {len(task.versions)}).")
        net = task.versions[version_idx]
        if len(net.weights) < 2:
            raise ValueError("Task network must have at least one hidden layer.")
        return cls(
            task_id=task.task_id,
            n_hidden=int(net.weights[0].shape[0]),
            k=int(task.allowed["zero_units_max"]),
            orig_fn=np.asarray(task.orig_fn),
            target_fn=np.asarray(task.target_fn),
            target_mask=np.asarray(task.target_mask, dtype=bool),
            target_acc=float(task.target_acc),
            protect_acc=float(task.protect_acc),
            inputs=np.asarray(task.inputs),
        )


class OracleLike(Protocol):
    """黑盒算法依赖的最小预言机接口。"""

    n_queries: int

    def query(self, patch: Patch) -> dict | np.ndarray:
        """查询单个合法补丁。"""


@dataclass(frozen=True)
class RuleDecomposition:
    """公开的窗口效应矩阵 E (窗口数, 输入数) 与被删窗口行号。"""

    E: np.ndarray
    removed_rows: Sequence[int]

    def __post_init__(self) -> None:
        effects = np.asarray(self.E, dtype=np.float64)
        if effects.ndim != 2 or not all(effects.shape):
            raise ValueError("E must be a non-empty (windows, inputs) matrix.")
        rows = tuple(self.removed_rows)
        if any(not 0 <= row < len(effects) for row in rows) or len(set(rows)) != len(rows):
            raise ValueError("removed_rows must contain distinct row indices of E.")
        object.__setattr__(self, "E", effects)
        object.__setattr__(self, "removed_rows", rows)

    @cached_property
    def _pinv(self) -> np.ndarray | None:
        """满行秩时预算伪逆，供同一规则的所有查询复用。"""
        if np.linalg.matrix_rank(self.E) == len(self.E):
            return np.linalg.pinv(self.E.T)
        return None


def decompose_window_effects(
    decomposition: RuleDecomposition, delta: np.ndarray, *, round_delta: bool = False
) -> set[int] | None:
    """从查询差分解出覆盖的窗口，无法确定被删窗口时返回 None。"""
    effects = decomposition.E.T
    delta = np.asarray(delta, dtype=np.float64)
    if delta.shape != (len(effects),):
        raise ValueError(f"Expected delta of shape ({len(effects)},), got {delta.shape}.")
    if round_delta:
        delta = np.rint(delta)
    if np.max(np.abs(delta)) <= 1e-6:
        return set()

    tol = 1e-3

    def valid(z: np.ndarray) -> bool:
        return bool(np.all((z == 0) | (z == 1)) and np.max(np.abs(effects @ z - delta)) <= tol)

    pinv = decomposition._pinv
    if pinv is not None:
        rounded = np.rint(pinv @ delta)
        if valid(rounded):
            return set(np.flatnonzero(rounded))

    n_windows = effects.shape[1]
    fit = LinearConstraint(effects, delta - tol, delta + tol)
    objective = np.zeros(n_windows)
    binary = np.ones(n_windows, dtype=np.int8)
    bounds = Bounds(0, 1)
    first = milp(c=objective, integrality=binary, bounds=bounds, constraints=fit)
    if not first.success or first.x is None:
        return None
    z = np.rint(first.x)
    if not valid(z):
        return None
    removed = list(decomposition.removed_rows)
    if removed:
        # 只在被删窗口上加 no-good 切割，直接寻找会改变编辑判断的另一个解。
        cut = np.zeros(n_windows)
        cut[removed] = 2 * z[removed] - 1
        different_removed = LinearConstraint(cut, -np.inf, z[removed].sum() - 1)
        second = milp(c=objective, integrality=binary, bounds=bounds, constraints=[fit, different_removed])
        if second.status != 2:  # 仅在第二个问题确定无解时接受第一个解
            return None
    return set(np.flatnonzero(z))


def compute_unit_contributions(task: EditTask, version_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """计算单隐层标量输出网络在全部输入上的单元贡献矩阵 A (N, H) 与原输出 f0 (N,)。"""
    if not (0 <= version_idx < len(task.versions)):
        raise IndexError(f"version_idx {version_idx} out of range [0, {len(task.versions)}).")
    net = task.versions[version_idx]
    if len(net.weights) != 2 or net.n_outputs != 1:
        raise ValueError(
            f"Expected single-hidden-layer scalar-output MLP, got {len(net.weights)} layers "
            f"and n_outputs={net.n_outputs}."
        )
    x = np.asarray(task.inputs, dtype=np.float64)
    w0, b0 = net.weights[0], net.biases[0]
    w1, b1 = net.weights[1], net.biases[1]
    z0 = x @ w0.T + b0
    h0 = np.maximum(z0, 0.0) if net.act == "relu" else np.tanh(z0)
    contrib = h0 * w1[0, :]
    f0 = (h0 @ w1.T + b1).reshape(-1)
    return contrib, f0


def _evaluate_raw_vector(
    raw_out: np.ndarray,
    t_mask: np.ndarray,
    p_mask: np.ndarray,
    n_t: int,
    n_p: int,
    target_fn: np.ndarray,
    orig_fn: np.ndarray,
    target_acc_req: float,
    protect_acc_req: float,
) -> bool:
    """按与 EditTask.evaluate 相同的 np.rint 规则判断一维实数输出是否成功。"""
    preds = np.rint(raw_out).astype(np.int64)
    t_acc = float(np.mean(preds[t_mask] == target_fn[t_mask])) if n_t > 0 else 1.0
    p_acc = float(np.mean(preds[p_mask] == orig_fn[p_mask])) if n_p > 0 else 1.0
    return bool((t_acc >= target_acc_req - 1e-12) and (p_acc >= protect_acc_req - 1e-12))


class QueryOracle:
    """黑盒查询预言机，支持 acc（正确率与成败）、round（整数）和 raw（六位小数）。"""

    def __init__(self, task: EditTask, version_idx: int, mode: str, max_units: int | None = None) -> None:
        if mode not in ("acc", "round", "raw"):
            raise ValueError(f"mode must be 'acc', 'round' or 'raw', got {mode!r}.")
        if not (0 <= version_idx < len(task.versions)):
            raise IndexError(f"version_idx {version_idx} out of range [0, {len(task.versions)}).")

        self.mode: str = mode
        self.n_queries: int = 0
        self._task: EditTask = task
        self._version_idx: int = version_idx
        self._max_units = max_units

        net = task.versions[version_idx]
        if len(net.weights) < 2:
            raise ValueError("Task network must have at least one hidden layer.")
        self.n_hidden: int = int(net.weights[0].shape[0])
        self.k: int = int(task.allowed["zero_units_max"])

        self._fast = len(net.weights) in (2, 3) and net.n_outputs == 1
        self._two_hidden = len(net.weights) == 3
        if not self._fast and max_units is None:
            return

        order = slice(None)
        if mode == "acc":
            # acc 模式按 [目标区, 保护区] 预重排，避免每次查询做布尔掩码拷贝
            t_mask = np.asarray(task.target_mask, dtype=bool)
            t_idx = np.flatnonzero(t_mask)
            p_idx = np.flatnonzero(~t_mask)
            order = np.concatenate([t_idx, p_idx])
            self._acc_order = order
            expected_all = np.where(t_mask, task.target_fn, task.orig_fn).astype(np.float64)
            self._n_t = len(t_idx)
            self._n_p = len(p_idx)
            self._expected = np.ascontiguousarray(expected_all[order])
            self._target_acc = float(task.target_acc)
            self._protect_acc = float(task.protect_acc)

        if not self._fast:
            return
        if self._two_hidden:
            w1, self._w2, self._w3 = net.weights
            b1, self._b2, self._b3 = net.biases
            self._act = net.act
            pre_first = task.inputs[order] @ w1.T + b1
            self._h1 = np.maximum(pre_first, 0.0) if self._act == "relu" else np.tanh(pre_first)
            self._p0 = self._h1 @ self._w2.T + self._b2
        else:
            contrib, f0 = compute_unit_contributions(task, version_idx)
            # (H, N) 行连续布局，减法按行切片即可命中缓存
            self._AT = np.ascontiguousarray(contrib[order].T)
            self._f0 = np.ascontiguousarray(f0[order])

    def _patched_forward(self, patch: Patch) -> np.ndarray:
        patched = apply_patch(self._task.versions[self._version_idx], patch)
        return patched.forward(self._task.inputs).reshape(-1)

    def _patched_acc(self, patch: Patch) -> dict:
        if self._max_units is None:
            return self._task.evaluate(self._version_idx, patch)
        raw = self._patched_forward(patch)[self._acc_order]
        return self._acc_result(np.rint(raw) == self._expected)

    def query(self, patch: Patch) -> dict | np.ndarray:
        """校验补丁合法性后计数并返回对应模式下的查询反馈。"""
        if not isinstance(patch, Patch):
            raise ValueError(f"Expected Patch, got {type(patch).__name__}.")

        units = patch.zero_units
        if self._max_units is None:
            self._task._validate_patch(self._version_idx, patch)
        else:
            if len(units) > self._max_units:
                raise ValueError(
                    f"zeroes {len(units)} hidden units but at most {self._max_units} are allowed"
                )
            # Patch 已校验下界，并将下标排序去重。
            if units and units[-1] >= self.n_hidden:
                raise ValueError(f"hidden unit index {units[-1]} out of range [0, {self.n_hidden})")
        if patch.zero_inputs:
            raise ValueError("zeroing input channels is not allowed in blackbox QueryOracle")

        self.n_queries += 1

        if not self._fast:
            if self.mode == "acc":
                return self._patched_acc(patch)
            raw = self._patched_forward(patch)
            if self.mode == "round":
                return np.rint(raw).astype(np.int64)
            return np.round(raw, 6)

        if self._two_hidden:
            pre_second = self._p0
            if self._max_units is not None and len(units) > self.n_hidden // 2:
                # 大补丁直接用少量保留单元的预算激活重建第二层预激活。
                keep = np.ones(self.n_hidden, dtype=bool)
                keep[list(units)] = False
                pre_second = self._h1[:, keep] @ self._w2[:, keep].T + self._b2
            elif units:
                pre_second = pre_second - self._h1[:, units] @ self._w2[:, units].T
            hidden = np.maximum(pre_second, 0.0) if self._act == "relu" else np.tanh(pre_second)
            raw = (hidden @ self._w3.T + self._b3).reshape(-1)
        elif not units:
            raw = self._f0.copy()
        elif len(units) == 1:
            raw = self._f0 - self._AT[units[0]]
        else:
            raw = self._f0.copy()
            for u in units:
                raw -= self._AT[u]

        if self.mode == "raw":
            return np.round(raw, 6)
        if self.mode == "round":
            rounded = np.rint(raw)
            # 消融相减和实际前向可能在半整数附近向不同方向舍入。
            if np.any(np.abs(raw - rounded) >= 0.5 - 1e-9):
                rounded = np.rint(self._patched_forward(patch))
            return rounded.astype(np.int64)

        diff = np.abs(raw - self._expected)
        # 半整数边界以实际前向的取整为准。
        if np.any(np.abs(diff - 0.5) <= 1e-9):
            return self._patched_acc(patch)
        return self._acc_result(diff < 0.5)

    def _acc_result(self, match: np.ndarray) -> dict:
        t_acc = (
            float(np.count_nonzero(match[: self._n_t])) / self._n_t
            if self._n_t > 0
            else 1.0
        )
        p_acc = (
            float(np.count_nonzero(match[self._n_t :])) / self._n_p
            if self._n_p > 0
            else 1.0
        )
        success = bool(
            (t_acc >= self._target_acc - 1e-12) and (p_acc >= self._protect_acc - 1e-12)
        )
        return {"target_acc": t_acc, "protect_acc": p_acc, "success": success}


def _solve_box_ls_fista(
    gram: np.ndarray,
    b_vec: np.ndarray,
    n_iters: int = 3000,
) -> np.ndarray:
    """用 FISTA 投影梯度求解盒约束最小二乘 min_{z in [0,1]^H} 0.5 ||A z - d||^2。"""
    n_hidden = gram.shape[0]
    z = np.full(n_hidden, 0.5, dtype=np.float64)
    if n_hidden == 0:
        return z

    eigvals = np.linalg.eigvalsh(gram)
    lip = float(eigvals[-1])
    if lip <= 1e-15:
        return z

    step = 1.0 / lip
    y = z.copy()
    t = 1.0
    for _ in range(n_iters):
        grad = gram @ y - b_vec
        z_next = np.clip(y - step * grad, 0.0, 1.0)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = z_next + ((t - 1.0) / t_next) * (z_next - z)
        z = z_next
        t = t_next
    return z


def _solve_milp(
    a_mat: np.ndarray,
    d: np.ndarray,
    k_eff: int,
    excluded: set[tuple[int, ...]],
    *,
    time_limit: float = 120.0,
) -> tuple[int, ...] | None:
    """用 HiGHS 0/1 整数规划求满足逐点容差与基数约束的最小单元数解。"""
    _, n_hidden = a_mat.shape
    tol = 0.5 - 1e-6

    c = np.ones(n_hidden, dtype=np.float64)
    integrality = np.ones(n_hidden, dtype=np.int8)
    bounds = Bounds(
        lb=np.zeros(n_hidden, dtype=np.float64),
        ub=np.ones(n_hidden, dtype=np.float64),
    )

    constraints: list[LinearConstraint] = [
        # expected - 0.5 + 1e-6 <= f0 - A z <= expected + 0.5 - 1e-6
        # 等价于 d - (0.5 - 1e-6) <= A z <= d + (0.5 - 1e-6)，其中 d = f0 - expected
        LinearConstraint(a_mat, d - tol, d + tol),
        LinearConstraint(np.ones((1, n_hidden), dtype=np.float64), -np.inf, float(k_eff)),
    ]

    if excluded:
        cut_rows: list[np.ndarray] = []
        cut_lbs: list[float] = []
        cut_ubs: list[float] = []
        for sol in sorted(excluded):
            unique_sol = sorted(set(sol))
            if not unique_sol:
                # 空集被排除时至少选 1 个单元
                cut_rows.append(np.ones(n_hidden, dtype=np.float64))
                cut_lbs.append(1.0)
                cut_ubs.append(np.inf)
                continue
            valid = [u for u in unique_sol if 0 <= u < n_hidden]
            if len(valid) != len(unique_sol):
                continue
            row = np.zeros(n_hidden, dtype=np.float64)
            row[valid] = 1.0
            cut_rows.append(row)
            cut_lbs.append(-np.inf)
            cut_ubs.append(float(len(valid) - 1))
        if cut_rows:
            constraints.append(
                LinearConstraint(
                    np.vstack(cut_rows),
                    np.asarray(cut_lbs, dtype=np.float64),
                    np.asarray(cut_ubs, dtype=np.float64),
                )
            )

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(time_limit)},
    )
    if res.x is None:
        return None
    if not res.success and res.status != 1:
        return None
    if np.any(np.abs(res.x - np.rint(res.x)) > 1e-5):
        return None
    cand = tuple(int(u) for u in np.flatnonzero(res.x > 0.5))
    if len(cand) > k_eff:
        return None
    return cand


def solve_offline(
    A: np.ndarray,
    f0: np.ndarray,
    task: EditTask | TaskSpec,
    k: int,
    rng: np.random.Generator,
    *,
    max_restarts: int = 200,
    exclude: set[tuple[int, ...]] | None = None,
) -> tuple[tuple[int, ...] | None, str]:
    """基于单元贡献矩阵 A 与原输出 f0 的三段离线求解：盒约束最小二乘 -> 0/1 整数规划 -> 局部搜索。"""
    a_mat = np.asarray(A, dtype=np.float64)
    f0_vec = np.asarray(f0, dtype=np.float64).reshape(-1)
    if a_mat.ndim != 2 or a_mat.shape[0] != f0_vec.shape[0]:
        raise ValueError(f"Incompatible shapes: A={a_mat.shape}, f0={f0_vec.shape}.")

    n_samples, n_hidden = a_mat.shape
    a_t = np.ascontiguousarray(a_mat.T, dtype=np.float64)
    t_mask = np.asarray(task.target_mask, dtype=bool)
    p_mask = ~t_mask
    n_t = int(np.sum(t_mask))
    n_p = int(np.sum(p_mask))
    target_fn = np.asarray(task.target_fn, dtype=np.int64)
    orig_fn = np.asarray(task.orig_fn, dtype=np.int64)
    expected = np.where(t_mask, target_fn, orig_fn).astype(np.float64)
    target_acc_req = float(task.target_acc)
    protect_acc_req = float(task.protect_acc)
    require_exact = (target_acc_req >= 1.0 - 1e-12) and (protect_acc_req >= 1.0 - 1e-12)
    excluded = exclude if exclude is not None else set()

    k_eff = min(max(int(k), 0), n_hidden)

    def simulate_success(units: tuple[int, ...]) -> bool:
        if units in excluded:
            return False
        raw = f0_vec.copy()
        for u in units:
            raw -= a_t[u]
        return _evaluate_raw_vector(
            raw, t_mask, p_mask, n_t, n_p, target_fn, orig_fn, target_acc_req, protect_acc_req
        )

    if k_eff == 0:
        return ((), "boxls") if simulate_success(()) else (None, "none")

    d = f0_vec - expected
    gram = a_t @ a_mat  # (H, H)
    b_vec = a_t @ d  # (H,)

    # 1. 盒约束最小二乘 min_{z in [0,1]^H} ||A z - d||，按 z 降序试前 r 个（r = 1..k）
    z = _solve_box_ls_fista(gram, b_vec, n_iters=3000)
    order = np.argsort(-z, kind="mergesort")
    for r in range(1, k_eff + 1):
        cand = tuple(sorted(int(u) for u in order[:r]))
        if simulate_success(cand):
            return cand, "boxls"

    # 2. 0/1 整数规划（HiGHS）：仅在目标区和保护区阈值均为 1.0 时启用
    if require_exact:
        milp_cand = _solve_milp(a_mat, d, k_eff, excluded, time_limit=120.0)
        if milp_cand is not None and simulate_success(milp_cand):
            return milp_cand, "milp"

    # 3. 兜底：基于 Gram 矩阵做 O(kH) 增量式离线交换/增删局部搜索
    d_norm2 = float(d @ d)
    diag = np.diag(gram)
    mse_exact_cap = 0.26 * n_samples

    def compute_mse(indices: np.ndarray) -> tuple[np.ndarray, float]:
        if len(indices) == 0:
            return b_vec.copy(), d_norm2
        q_vec = b_vec - gram[:, indices].sum(axis=1)
        mse_val = d_norm2 - float((b_vec[indices] + q_vec[indices]).sum())
        return q_vec, max(mse_val, 0.0)

    def run_local_search(init_units: list[int]) -> tuple[int, ...] | None:
        in_s = np.zeros(n_hidden, dtype=bool)
        if init_units:
            in_s[init_units] = True

        s_idx = np.flatnonzero(in_s)
        q_vec, cur_mse = compute_mse(s_idx)
        cand = tuple(int(u) for u in s_idx)
        if (not require_exact or cur_mse <= mse_exact_cap) and simulate_success(cand):
            return cand

        # 逐步取 MSE 下降最多的合法移动（交换、去 1 个、或 |S|<k 时加 1 个）
        for _ in range(500):
            o_idx = np.flatnonzero(~in_s)
            best_delta = 0.0
            best_kind = ""
            best_u = -1
            best_v = -1

            if len(s_idx) > 0:
                rem_deltas = 2.0 * q_vec[s_idx] + diag[s_idx]
                rem_pos = int(np.argmin(rem_deltas))
                rem_min = float(rem_deltas[rem_pos])
                if rem_min < best_delta:
                    best_delta = rem_min
                    best_kind = "rem"
                    best_u = int(s_idx[rem_pos])
            else:
                rem_deltas = np.empty(0, dtype=np.float64)

            if len(o_idx) > 0:
                add_deltas = -2.0 * q_vec[o_idx] + diag[o_idx]
                if len(s_idx) < k_eff:
                    add_pos = int(np.argmin(add_deltas))
                    add_min = float(add_deltas[add_pos])
                    if add_min < best_delta:
                        best_delta = add_min
                        best_kind = "add"
                        best_v = int(o_idx[add_pos])

                if len(s_idx) > 0:
                    swap_deltas = (
                        rem_deltas[:, None]
                        + add_deltas[None, :]
                        - 2.0 * gram[np.ix_(s_idx, o_idx)]
                    )
                    flat_pos = int(np.argmin(swap_deltas))
                    r_i, c_j = divmod(flat_pos, len(o_idx))
                    swap_min = float(swap_deltas[r_i, c_j])
                    if swap_min < best_delta:
                        best_delta = swap_min
                        best_kind = "swap"
                        best_u = int(s_idx[r_i])
                        best_v = int(o_idx[c_j])

            if best_delta >= -1e-10 or not best_kind:
                break

            if best_kind == "rem":
                in_s[best_u] = False
            elif best_kind == "add":
                in_s[best_v] = True
            else:
                in_s[best_u] = False
                in_s[best_v] = True

            s_idx = np.flatnonzero(in_s)
            q_vec, cur_mse = compute_mse(s_idx)
            cand = tuple(int(u) for u in s_idx)
            if (not require_exact or cur_mse <= mse_exact_cap) and simulate_success(cand):
                return cand

        return None

    # 首次局部搜索从盒约束最小二乘前 r 个中 MSE 最小的集合出发
    best_init = [int(u) for u in order[:k_eff]]
    best_init_mse = float("inf")
    for r in range(1, k_eff + 1):
        prefix = np.asarray(order[:r], dtype=np.intp)
        _, mse_r = compute_mse(prefix)
        if mse_r < best_init_mse:
            best_init_mse = mse_r
            best_init = [int(u) for u in prefix]

    sol = run_local_search(best_init)
    if sol is not None:
        return sol, "local"

    # 到达局部最优后从随机 k 个单元重启，最多 max_restarts 次
    for _ in range(max_restarts):
        init = [int(u) for u in rng.choice(n_hidden, size=k_eff, replace=False)]
        sol = run_local_search(init)
        if sol is not None:
            return sol, "local"

    return None, "none"


def run_raw_scan(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
) -> tuple[tuple[int, ...] | None, str]:
    """纯预言机版 raw_scan：只能通过 oracle.query 与 TaskSpec 获取信息。"""
    f0 = np.asarray(oracle.query(Patch()), dtype=np.float64).reshape(-1)
    if spec.k == 0:
        ok = _raw_matches_spec(f0, spec)
        return ((), "stage=boxls") if ok else (None, "stage=none; offline_no_solution")

    a_hat = np.empty((len(f0), spec.n_hidden), dtype=np.float64)
    for u in range(spec.n_hidden):
        f_u = np.asarray(oracle.query(Patch(zero_units=(u,))), dtype=np.float64).reshape(-1)
        a_hat[:, u] = f0 - f_u
    return _solve_and_verify(oracle, spec, rng, a_hat, f0)


def _raw_matches_spec(raw: np.ndarray, spec: TaskSpec) -> bool:
    target_mask = spec.target_mask
    n_target = int(np.count_nonzero(target_mask))
    return _evaluate_raw_vector(
        raw, target_mask, ~target_mask, n_target, len(target_mask) - n_target,
        np.asarray(spec.target_fn, dtype=np.int64), np.asarray(spec.orig_fn, dtype=np.int64),
        spec.target_acc, spec.protect_acc,
    )


def _solve_and_verify(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
    a_hat: np.ndarray,
    f0: np.ndarray,
) -> tuple[tuple[int, ...] | None, str]:
    tried: set[tuple[int, ...]] = set()
    extra_notes: list[str] = []
    last_stage = "none"
    # 初次核实 1 次，不通过则最多再搜并核实 5 次
    for attempt in range(6):
        cand, stage = solve_offline(a_hat, f0, spec, spec.k, rng, exclude=tried)
        last_stage = stage
        if cand is None:
            extra_notes.append("offline_no_solution" if attempt == 0 else "offline_exhausted")
            return None, "; ".join([f"stage={last_stage}", *extra_notes])
        y_check = np.asarray(oracle.query(Patch(zero_units=cand)), dtype=np.float64).reshape(-1)
        if _raw_matches_spec(y_check, spec):
            return cand, "; ".join([f"stage={last_stage}", *extra_notes])
        tried.add(cand)
        extra_notes.append(f"verify_failed_{attempt + 1}")

    return None, "; ".join([f"stage={last_stage}", *extra_notes])


def run_round_lsq(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
    budget: int,
) -> tuple[tuple[int, ...] | None, str]:
    """用历次取整输出拟合逐输入的线性效应，定期离线求解并核验。"""
    if oracle.n_queries >= budget:
        return None, "budget_exhausted"
    n_hidden = spec.n_hidden
    k = min(max(spec.k, 0), n_hidden)
    if k == 0:
        observed = oracle.query(Patch())
        if _raw_matches_spec(observed, spec):
            return (), "stage=initial"
        return None, "budget_exhausted" if oracle.n_queries == budget else "search_space_exhausted"

    started = oracle.n_queries
    gram = np.zeros((n_hidden + 1, n_hidden + 1))
    rhs = np.zeros((n_hidden + 1, len(spec.orig_fn)))
    seen_k: set[int] = set()
    n_k_subsets = math.comb(n_hidden, k)

    def observe(units: tuple[int, ...]) -> bool:
        observed = oracle.query(Patch(zero_units=units))
        assert isinstance(observed, np.ndarray)
        if len(units) == k:
            seen_k.add(sum(1 << unit for unit in units))
        # 设计行是 [1, 清零指示向量]。累计 XᵀX、XᵀY，百万次查询只需存充分统计量。
        indices = np.fromiter((unit + 1 for unit in units), dtype=np.intp, count=len(units))
        gram[0, 0] += 1
        gram[0, indices] += 1
        gram[indices, 0] += 1
        gram[np.ix_(indices, indices)] += 1
        rhs[0] += observed
        rhs[indices] += observed
        return _raw_matches_spec(observed, spec)

    for unit in range(-1, n_hidden):
        if oracle.n_queries >= budget:
            return None, "budget_exhausted"
        units = () if unit == -1 else (unit,)
        if observe(units):
            return units, "stage=initial"

    next_fit = started + n_hidden + 1
    while oracle.n_queries < budget:
        if oracle.n_queries < next_fit:
            if len(seen_k) == n_k_subsets:
                return None, "search_space_exhausted"
            # 拒绝已查过的大小为 k 的补丁，在其余集合中均匀抽样。
            units = tuple(sorted(rng.choice(n_hidden, size=k, replace=False).tolist()))
            if sum(1 << unit for unit in units) in seen_k:
                continue
            if observe(units):
                return units, "stage=sample"
            continue

        coefficients = np.linalg.solve(gram, rhs)
        f0, a_hat = coefficients[0], -coefficients[1:].T
        next_fit = started + 2 * (next_fit - started)
        tried: set[tuple[int, ...]] = set()
        for attempt in range(6):
            if oracle.n_queries >= min(budget, next_fit):
                break
            candidate, stage = solve_offline(a_hat, f0, spec, spec.k, rng, exclude=tried)
            if candidate is None:
                break
            if observe(candidate):
                return candidate, f"stage={stage}; verify={attempt + 1}"
            tried.add(candidate)
    return None, "budget_exhausted"


def _relu_difference_seeds(
    design: np.ndarray, target: np.ndarray, n_parts: int, fit_tol: float,
) -> np.ndarray | None:
    """用查询差在立方体相邻顶点上的变化，初始化小组的仿射参数。"""
    n_inputs = design.shape[1] - 1
    if len(target) != 1 << n_inputs or np.count_nonzero(np.abs(target) > fit_tol) <= n_parts:
        return None

    bits = 1 << np.arange(n_inputs)
    vertices = (design[:, :-1] > 0) @ bits
    if len(np.unique(vertices)) != len(target):
        return None
    positions = np.argsort(vertices)
    neighbors = positions[vertices[:, None] ^ bits]
    slopes = 0.5 * design[:, :-1] * (target[:, None] - target[neighbors])
    intercept = target - np.sum(slopes * design[:, :-1], axis=1)
    local = np.column_stack((slopes, intercept))

    # 同一激活区域内的局部仿射面会重复出现，两面之差可给出一个 ReLU 的起点。
    _, groups, counts = np.unique(np.rint(local / (16 * fit_tol)), axis=0, return_inverse=True, return_counts=True)
    common = np.argsort(-counts, kind="stable")[: min(1 << n_parts, 16)]
    planes = [local[groups == group].mean(axis=0) for group in common if counts[group] >= 3]
    if not planes:
        return None
    planes.append(np.zeros(design.shape[1]))
    differences = np.array([left - right for index, left in enumerate(planes) for right in planes[index + 1 :]])
    affines = np.vstack((differences, -differences, np.zeros(design.shape[1])))
    basis = np.maximum(affines @ design.T, 0.0)
    candidates = np.column_stack((np.tile(affines, (2, 1)), np.repeat([1.0, -1.0], len(affines))))
    basis = np.vstack((basis, -basis))
    losses = np.einsum("ij,ij->i", basis, basis)

    # 保留几个和查询差最接近的初值，避免单个分量最优却挤掉抵消的另一分量。
    residuals = target[None, :]
    prefixes = [()]
    for _ in range(n_parts):
        scores = losses - 2 * (residuals @ basis.T) + np.einsum("ij,ij->i", residuals, residuals)[:, None]
        next_prefixes = {}
        for entry in np.argsort(scores, axis=None, kind="stable"):
            parent, part = divmod(int(entry), len(candidates))
            indices = tuple(sorted((*prefixes[parent], part)))
            if indices not in next_prefixes:
                next_prefixes[indices] = residuals[parent] - basis[part]
                if len(next_prefixes) == 8:
                    break
        prefixes = list(next_prefixes)
        residuals = np.array(list(next_prefixes.values()))
    return candidates[list(prefixes[0])]


def _decompose_relu_group(
    design: np.ndarray, delta: np.ndarray, n_parts: int, rng: np.random.Generator,
) -> np.ndarray | None:
    """从一组的查询差拟合带符号的 ReLU 分量，返回 (分量数, 输入数)。"""
    if n_parts == 1:
        return delta[None, :]
    scale = float(np.max(np.abs(delta)))
    if scale <= _RAW_GROUP_TOL:
        return np.zeros((n_parts, len(delta)))

    deadline = time.perf_counter() + _RAW_GROUP_TIME_LIMIT
    target = delta / scale
    n_features = design.shape[1]
    shape = (n_parts, n_features + 1)
    fit_tol = _RAW_GROUP_TOL / scale

    def seeded_initial(values: np.ndarray, size: int) -> np.ndarray:
        # 从查询差明显的输入出发，稀疏差分用窄激活区。
        nonzero = np.flatnonzero(np.abs(values) > fit_tol)
        weights = np.abs(values[nonzero])
        count = min(size, len(nonzero))
        initial = np.zeros((size, n_features + 1))
        if count:
            seeds = rng.choice(nonzero, count, replace=False, p=weights / weights.sum())
            slope_bounds = (0.6, 1.0) if len(nonzero) <= size else (0.05, 0.35)
            slopes = rng.uniform(*slope_bounds, size=(count, n_features - 1))
            initial[:count, :-2] = design[seeds, :-1] * slopes
            initial[:count, -2] = 1.0 - slopes.sum(axis=1)
            initial[:count, -1] = values[seeds] * rng.uniform(0.8, 1.2, size=count)
        return initial

    def contributions(params: np.ndarray) -> np.ndarray:
        return np.maximum(params[:, :-1] @ design.T, 0.0) * params[:, -1, None]

    def polish(params: np.ndarray) -> tuple[np.ndarray, bool]:
        # 在已拟合的激活区内联合解一次线性最小二乘，降低查询舍入和提前停机造成的误差。
        active = params[:, :-1] @ design.T > 0
        signs = np.where(params[:, -1] >= 0, 1.0, -1.0)
        matrix = np.hstack([mask[:, None] * design * sign for mask, sign in zip(active, signs)])
        affines, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
        ambiguous = False
        if rank < matrix.shape[1]:
            # 若秩低于各分量可观测自由度之和，行和相同的分量间还可以转移线性项。
            separate_rank = sum(np.linalg.matrix_rank(design[mask]) for mask in active if np.any(mask))
            ambiguous = rank < separate_rank
        return np.column_stack((affines.reshape(n_parts, n_features), signs)), ambiguous

    def fit(initial: np.ndarray, values: np.ndarray) -> np.ndarray:
        # ReLU 的正齐次性允许把初值的幅度并入入边，只对仿射参数做优化。
        signs = np.where(initial[:, -1] >= 0, 1.0, -1.0)
        affines = initial[:, :-1] * np.abs(initial[:, -1, None])

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            if time.perf_counter() >= deadline:
                raise TimeoutError
            linear = parameters.reshape(affines.shape) @ design.T
            residual = signs @ np.maximum(linear, 0.0) - values
            scaled_residual = residual / len(values)
            grad = ((linear > 0) * scaled_residual) @ design * signs[:, None]
            return 0.5 * float(residual @ scaled_residual), grad.ravel()

        result = minimize(
            objective, affines.ravel(), method="L-BFGS-B", jac=True,
            options={"maxiter": _RAW_GROUP_STEPS, "ftol": 1e-15, "gtol": 1e-11},
        )
        return np.column_stack((result.x.reshape(affines.shape), signs))

    try:
        for attempt in range(_RAW_GROUP_RESTARTS):
            if attempt % 3 == 0:
                initial = _relu_difference_seeds(design, target, n_parts, fit_tol) if attempt == 0 else None
                if initial is None:
                    initial = seeded_initial(target, n_parts)
            elif attempt % 3 == 1:
                initial = rng.normal(size=shape) / math.sqrt(n_features)
            else:
                # 对剩余误差逐个拟合，再把所有分量一起精修。
                residual = target.copy()
                initial = np.zeros(shape)
                for index in range(n_parts):
                    if np.max(np.abs(residual)) <= fit_tol:
                        break
                    single = fit(seeded_initial(residual, 1), residual)
                    initial[index] = single[0]
                    residual -= contributions(single)[0]
            params = fit(initial, target)
            parts = contributions(params)
            error = np.max(np.abs(parts.sum(axis=0) - target))
            if error >= 32 * fit_tol:
                continue
            precise_params, ambiguous = polish(params)
            refined = contributions(precise_params)
            refined_error = np.max(np.abs(refined.sum(axis=0) - target))
            if refined_error < error:
                parts, error = refined, refined_error
            if error <= fit_tol:
                return None if ambiguous else scale * parts
    except TimeoutError:
        return None
    return None


def _match_relu_parts(
    parts_by_row: dict[int, np.ndarray], delta: np.ndarray,
) -> tuple[dict[int, int], list[int]]:
    """从一块的联合差确定每行的分量，或返回须单查的行。"""
    if not parts_by_row:
        return {}, []
    nonzero = {row: np.flatnonzero(np.any(parts, axis=1)) for row, parts in parts_by_row.items()}
    matrix = np.vstack([parts_by_row[row][indices] for row, indices in nonzero.items()]).T
    if matrix.shape[1]:
        left, singular, right = np.linalg.svd(matrix, full_matrices=matrix.shape[1] > len(delta))
        # 把小于查询精度的奇异方向也视为秩亏。
        rank = int(np.count_nonzero(singular > _RAW_GROUP_TOL * math.sqrt(len(delta))))
        if rank < matrix.shape[1]:
            dependent = np.any(np.abs(right[rank:]) > 1e-8, axis=0)
            offset = 0
            dirty = []
            for row, indices in nonzero.items():
                if np.any(dependent[offset : offset + len(indices)]):
                    dirty.append(row)
                offset += len(indices)
            return {}, dirty
        coefficients = right.T @ ((left.T @ delta) / singular)
    else:
        coefficients = np.empty(0)

    selected: dict[int, int] = {}
    dirty: list[int] = []
    offset = 0
    for row, indices in nonzero.items():
        z = coefficients[offset : offset + len(indices)]
        offset += len(indices)
        rounded = np.rint(z)
        if np.any(np.abs(z - rounded) > _RAW_GROUP_COEFF_TOL) or np.any((rounded != 0) & (rounded != 1)):
            dirty.append(row)
        elif np.count_nonzero(rounded) == 1:
            selected[row] = int(indices[np.argmax(rounded)])
        elif not np.any(rounded) and len(indices) < len(parts_by_row[row]):
            selected[row] = int(np.flatnonzero(~np.any(parts_by_row[row], axis=1))[0])
        else:
            dirty.append(row)
    if dirty:
        return {}, dirty

    reconstructed = np.sum([parts_by_row[row][index] for row, index in selected.items()], axis=0)
    if np.max(np.abs(reconstructed - delta)) > _RAW_GROUP_TOL:
        return {}, list(parts_by_row)
    return selected, []


def _recover_group_contributions(
    oracle: OracleLike,
    design: np.ndarray,
    rows: list[list[int]],
    k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    f0 = np.asarray(oracle.query(Patch()), dtype=np.float64).reshape(-1)
    a_hat = np.empty((len(f0), sum(map(len, rows))))
    fallback = np.zeros(a_hat.shape[1], dtype=bool)
    singletons: dict[int, np.ndarray] = {}
    known_for_pairing: dict[int, np.ndarray] = {}

    def query_delta(units: list[int]) -> np.ndarray:
        if len(units) == 1 and units[0] in singletons:
            return singletons[units[0]]
        output = oracle.query(Patch(zero_units=tuple(sorted(units))))
        delta = f0 - np.asarray(output, dtype=np.float64).reshape(-1)
        if len(units) == 1:
            singletons[units[0]] = delta
        return delta

    row_deltas = [query_delta(units) for units in rows]
    row_parts: list[np.ndarray | None] = [None] * len(rows)

    def fallback_row(row: int) -> None:
        # 整行回退会覆盖这行在较早位置上已有的配对结果。
        for unit in rows[row]:
            delta = query_delta([unit])
            a_hat[:, unit] = delta
            fallback[unit] = True
            known_for_pairing[unit] = delta
            # 单查结果留给离线求解。配对时若能拟合到单查的舍入精度，就用精修值避免误差累加。
            active = np.abs(delta) > 0.5 * _RAW_QUERY_DIFF_TOL
            if np.count_nonzero(active) > design.shape[1]:
                sign = np.sign(delta[np.argmax(np.abs(delta))])
                affine, _, _, _ = np.linalg.lstsq(design[active], sign * delta[active], rcond=None)
                refined = sign * np.maximum(design @ affine, 0.0)
                if np.max(np.abs(refined - delta)) <= _RAW_QUERY_DIFF_TOL + 1e-10:
                    known_for_pairing[unit] = refined
        row_parts[row] = None

    for row, (units, delta) in enumerate(zip(rows, row_deltas)):
        if len(units) == 1:
            a_hat[:, units[0]] = delta
            continue
        row_parts[row] = _decompose_relu_group(design, delta, len(units), rng)
        if row_parts[row] is None:
            fallback_row(row)

    assign_queries = 0
    for position in range(max(map(len, rows)) - 1):
        active_rows = [row for row, units in enumerate(rows) if position < len(units) - 1]
        for start in range(0, len(active_rows), k):
            block = active_rows[start : start + k]
            before = oracle.n_queries
            delta = query_delta([rows[row][position] for row in block]).copy()
            assign_queries += oracle.n_queries - before
            pending: dict[int, np.ndarray] = {}
            for row in block:
                parts = row_parts[row]
                if parts is None:
                    delta -= known_for_pairing[rows[row][position]]
                else:
                    pending[row] = parts

            for attempt in range(2):
                selected, dirty = _match_relu_parts(pending, delta)
                if not dirty:
                    for row, index in selected.items():
                        a_hat[:, rows[row][position]] = pending[row][index]
                        row_parts[row] = np.delete(pending[row], index, axis=0)
                    break
                rejected = dirty if attempt == 0 else list(pending)
                for row in rejected:
                    fallback_row(row)
                    delta -= known_for_pairing[rows[row][position]]
                    del pending[row]

    for units, parts in zip(rows, row_parts):
        if parts is not None:
            # 已配对的分量逐个移除，最后一个直接补齐。回退行已逐个查齐。
            a_hat[:, units[-1]] = parts[0]
    return a_hat, f0, fallback, assign_queries


def run_raw_group_decomp(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
    *,
    group_size: int | None = None,
) -> tuple[tuple[int, ...] | None, str]:
    """分解小组的消融差，再用跨行查询线性配对。"""
    units, note, _, _ = _run_raw_group_decomp(oracle, spec, rng, group_size=group_size)
    return units, note


def _run_raw_group_decomp(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
    *,
    group_size: int | None = None,
) -> tuple[tuple[int, ...] | None, str, np.ndarray | None, np.ndarray]:
    size = _RAW_GROUP_SIZE if group_size is None else group_size
    if size < 1:
        raise ValueError("group_size must be positive.")
    size = min(size, spec.k)
    if spec.k <= 0 or spec.n_hidden == 0:
        units, note = run_raw_scan(oracle, spec, rng)
        rows = []
        a_hat, fallback, assign_queries = None, np.zeros(0, dtype=bool), 0
    else:
        if spec.inputs is None:
            raise ValueError("raw_group_decomp requires public task inputs in TaskSpec.")
        order = rng.permutation(spec.n_hidden).tolist()
        rows = [order[start : start + size] for start in range(0, spec.n_hidden, size)]
        # 中心化输入并附上常数项，让拟合参数同时包含入边和偏置。
        design = np.column_stack((2.0 * spec.inputs - 1.0, np.ones(len(spec.inputs))))
        a_hat, f0, fallback, assign_queries = _recover_group_contributions(oracle, design, rows, spec.k, rng)
        units, note = _solve_and_verify(oracle, spec, rng, a_hat, f0)
    note = (
        f"s={size}; rows={len(rows)}; assign_queries={assign_queries}; fallback_units={np.count_nonzero(fallback)}; "
        f"fit_restarts={_RAW_GROUP_RESTARTS}; fit_steps={_RAW_GROUP_STEPS}; tol={_RAW_GROUP_TOL:g}; {note}"
    )
    return units, note, a_hat, fallback


def run_raw_group_test(
    oracle: OracleLike,
    spec: TaskSpec,
    decomposition: RuleDecomposition,
    rng: np.random.Generator,
    *,
    budget: int = 20000,
    round_delta: bool = False,
    adaptive_size: bool = False,
    query_size: int | None = None,
) -> tuple[tuple[int, ...] | None, str]:
    """仅通过查询随机覆盖窗口，再二分定位被删窗口的第一层副本。"""
    first_cover = dict.fromkeys(decomposition.removed_rows, -1)
    ambiguous = 0
    size_limit = spec.k if query_size is None else query_size
    if size_limit < spec.k:
        raise ValueError(f"query_size must be at least k={spec.k}, got {size_limit}.")
    sample_size = size_limit
    min_size = max(1, spec.k // max(1, len(first_cover)))  # k 是所有被删窗口的副本数之和。
    rejected_streak = empty_streak = 0

    def note(reason: str = "") -> str:
        cover_text = ",".join(str(seq) for seq in first_cover.values())
        prefix = f"first_cover={cover_text};ambiguous={ambiguous}"
        if query_size is not None:
            prefix += f";s={query_size}"
        if adaptive_size:
            prefix += f";final_s={sample_size}"
        return f"{prefix};{reason}" if reason else prefix

    if oracle.n_queries >= budget:
        return None, note("budget_exhausted")
    f0 = np.asarray(oracle.query(Patch()), dtype=np.float64)

    def query_covered(units: tuple[int, ...]) -> set[int] | None:
        nonlocal ambiguous
        if oracle.n_queries >= budget:
            return None
        raw = np.asarray(oracle.query(Patch(zero_units=units)), dtype=np.float64)
        covered = decompose_window_effects(decomposition, f0 - raw, round_delta=round_delta)
        if covered is None:
            ambiguous += 1
            return None
        for row in covered & first_cover.keys():
            if first_cover[row] == -1:
                first_cover[row] = oracle.n_queries
        return covered

    def locate(window: int, sample: tuple[int, ...], portion: tuple[int, ...]) -> tuple[int, ...] | None:
        # 已知 portion 中有副本。根节点移去整个 sample 的结果已由空补丁给出。
        if len(portion) == 1:
            return portion
        middle = len(portion) // 2
        units = []
        for half in (portion[:middle], portion[middle:]):
            remainder = tuple(u for u in sample if u not in half)
            covered = query_covered(remainder)
            if covered is None:
                return None
            if window not in covered:
                found = locate(window, sample, half)
                if found is None:
                    return None
                units.extend(found)
        return tuple(units)

    pool = set(range(spec.n_hidden))
    pending = set(first_cover)
    selected: set[int] = set()
    while pending and pool and spec.k > 0 and oracle.n_queries < budget:
        sample = tuple(sorted(rng.choice(sorted(pool), size=min(sample_size, len(pool)), replace=False)))
        covered = query_covered(sample)
        # 用同一大小的随机样本调整 s，二分定位中的作废仍计入总数。
        if covered is None:
            if adaptive_size:
                rejected_streak += 1
                empty_streak = 0
                if rejected_streak == 10:
                    sample_size = max(min_size, sample_size // 2)
                    rejected_streak = 0
            continue
        if adaptive_size:
            rejected_streak = 0
            empty_streak = 0 if covered & first_cover.keys() else empty_streak + 1
            if empty_streak == 10:
                sample_size = min(size_limit, 2 * sample_size)
                empty_streak = 0
        for row in sorted(covered & pending):
            units = locate(row, sample, sample)
            if units:
                pool.difference_update(units)
                selected.update(units)
                pending.remove(row)

    if oracle.n_queries >= budget:
        return None, note("budget_exhausted")
    if pending:
        return None, note("search_space_exhausted")
    if len(selected) > spec.k:
        return None, note("patch_exceeds_limit")
    patch = Patch(zero_units=tuple(selected))
    raw = np.asarray(oracle.query(patch), dtype=np.float64)
    t_mask, p_mask = spec.target_mask, ~spec.target_mask
    if _evaluate_raw_vector(
        raw, t_mask, p_mask, int(t_mask.sum()), int(p_mask.sum()),
        spec.target_fn, spec.orig_fn, spec.target_acc, spec.protect_acc,
    ):
        return patch.zero_units, note()
    return None, note("verify_failed")


def run_raw_group_shrink(
    oracle: OracleLike,
    spec: TaskSpec,
    decomposition: RuleDecomposition,
    rng: np.random.Generator,
    *,
    budget: int = 20000,
    query_size: int | None = None,
) -> tuple[tuple[int, ...] | None, str]:
    """随机覆盖并二分定位窗口，按预期收益决定是否移出保留窗口的副本。"""
    first_cover = dict.fromkeys(decomposition.removed_rows, -1)
    ambiguous = 0
    kept_located = 0
    size_limit = spec.k if query_size is None else query_size
    if size_limit < spec.k:
        raise ValueError(f"query_size must be at least k={spec.k}, got {size_limit}.")
    redundancy = max(1, spec.k // max(1, len(first_cover)))
    locate_cost = 2 * redundancy * math.log2(max(2, size_limit / redundancy)) + 2

    def note(reason: str = "") -> str:
        cover_text = ",".join(str(seq) for seq in first_cover.values())
        prefix = f"first_cover={cover_text};ambiguous={ambiguous};kept_located={kept_located}"
        if query_size is not None:
            prefix += f";s={query_size}"
        return f"{prefix};{reason}" if reason else prefix

    if oracle.n_queries >= budget:
        return None, note("budget_exhausted")
    f0 = np.asarray(oracle.query(Patch()), dtype=np.float64)

    def query_covered(units: tuple[int, ...]) -> set[int] | None:
        nonlocal ambiguous
        if oracle.n_queries >= budget:
            return None
        raw = np.asarray(oracle.query(Patch(zero_units=units)), dtype=np.float64)
        covered = decompose_window_effects(decomposition, f0 - raw)
        if covered is None:
            ambiguous += 1
            return None
        for row in covered & first_cover.keys():
            if first_cover[row] == -1:
                first_cover[row] = oracle.n_queries
        return covered

    def locate(window: int, sample: tuple[int, ...], portion: tuple[int, ...]) -> tuple[int, ...] | None:
        # 已知 portion 中有副本。根节点移去整个 sample 的结果已由空补丁给出。
        if len(portion) == 1:
            return portion
        middle = len(portion) // 2
        units = []
        for half in (portion[:middle], portion[middle:]):
            remainder = tuple(u for u in sample if u not in half)
            covered = query_covered(remainder)
            if covered is None:
                return None
            if window not in covered:
                found = locate(window, sample, half)
                if found is None:
                    return None
                units.extend(found)
        return tuple(units)

    pool = set(range(spec.n_hidden))
    pending = set(first_cover)
    located: set[int] = set()
    selected: set[int] = set()
    while pending and pool and spec.k > 0 and oracle.n_queries < budget:
        sample = tuple(sorted(rng.choice(sorted(pool), size=min(size_limit, len(pool)), replace=False)))
        covered = query_covered(sample)
        if covered is None:
            continue
        for row in sorted(covered - located):
            is_removed = row in pending
            if not is_removed:
                n_pool = len(pool)
                if n_pool < redundancy or not pending:
                    continue
                cover_wait = math.comb(n_pool, redundancy) / math.comb(min(size_limit, n_pool), redundancy)
                harmonic = sum(1 / i for i in range(1, len(pending) + 1))
                saved = cover_wait * (1 - (1 - redundancy / n_pool) ** redundancy) * harmonic
                if saved <= locate_cost:
                    continue
            units = locate(row, sample, sample)
            if units:
                pool.difference_update(units)
                located.add(row)
                if is_removed:
                    selected.update(units)
                    pending.remove(row)
                else:
                    kept_located += 1

    if oracle.n_queries >= budget:
        return None, note("budget_exhausted")
    if pending:
        return None, note("search_space_exhausted")
    if len(selected) > spec.k:
        return None, note("patch_exceeds_limit")
    patch = Patch(zero_units=tuple(selected))
    raw = np.asarray(oracle.query(patch), dtype=np.float64)
    if _raw_matches_spec(raw, spec):
        return patch.zero_units, note()
    return None, note("verify_failed")


def _query_with_kept_units(oracle: OracleLike, all_units: range, *kept: int) -> np.ndarray:
    patch = Patch(zero_units=tuple(unit for unit in all_units if unit not in kept))
    return np.asarray(oracle.query(patch), dtype=np.float64)


def _verify_complement_patch(
    oracle: OracleLike, spec: TaskSpec, selected: list[int], budget: int, note: str,
) -> tuple[tuple[int, ...] | None, str]:
    if len(selected) > min(spec.k, spec.n_hidden - 1):
        return None, f"{note};patch_exceeds_limit"
    if oracle.n_queries >= budget:
        return None, f"{note};budget_exhausted"
    patch = Patch(zero_units=tuple(selected))
    raw = np.asarray(oracle.query(patch), dtype=np.float64)
    if _raw_matches_spec(raw, spec):
        return patch.zero_units, note
    return None, f"{note};verify_failed"


def run_complement_scan(
    oracle: OracleLike,
    spec: TaskSpec,
    decomposition: RuleDecomposition,
    *,
    budget: int = 20000,
) -> tuple[tuple[int, ...] | None, str]:
    """每次只保留一个单元，用唯一未被覆盖的被删窗口识别副本。"""
    all_units = range(spec.n_hidden)
    removed = set(decomposition.removed_rows)
    undecided = spec.n_hidden
    ambiguous = 0
    selected: list[int] = []

    def note() -> str:
        return f"s={spec.n_hidden - 1};undecided={undecided};ambiguous={ambiguous}"

    if oracle.n_queries >= budget:
        return None, f"{note()};budget_exhausted"
    f0 = np.asarray(oracle.query(Patch()), dtype=np.float64)

    # 相同副本可能给出一样的输出，复用分解，但每个单元仍各查一次。
    covered_by_output: dict[bytes, set[int] | None] = {}
    for unit in all_units:
        if oracle.n_queries >= budget:
            return None, f"{note()};budget_exhausted"
        raw = _query_with_kept_units(oracle, all_units, unit)
        key = raw.tobytes()
        if key not in covered_by_output:
            covered_by_output[key] = decompose_window_effects(decomposition, f0 - raw)
        covered = covered_by_output[key]
        if covered is None:
            ambiguous += 1
            continue
        missing = removed - covered
        if len(missing) > 1:
            ambiguous += 1
            continue
        if missing:
            selected.append(unit)
        undecided -= 1

    return _verify_complement_patch(oracle, spec, selected, budget, note())


def run_complement_pair(
    oracle: OracleLike,
    spec: TaskSpec,
    decomposition: RuleDecomposition,
    *,
    budget: int = 20000,
) -> tuple[tuple[int, ...] | None, str]:
    """从单单元输出估计全清输出，再用双单元的「或」与「和」区分诱饵。"""
    all_units = range(spec.n_hidden)
    effects = decomposition.E[list(decomposition.removed_rows)]
    candidates: list[list[int]] = [[] for _ in effects]
    undecided = spec.n_hidden
    ambiguous = first_pair_queries = 0
    mode_nonzero = mode_no_majority = nonoverlap = 0

    def note() -> str:
        counts = ",".join(str(len(units)) for units in candidates)
        return (
            f"s={spec.n_hidden - 1};undecided={undecided};ambiguous={ambiguous};"
            f"first_pair_queries={first_pair_queries};candidate_counts={counts};"
            f"mode_nonzero={mode_nonzero};mode_no_majority={mode_no_majority};"
            f"nonoverlap={nonoverlap}"
        )

    if oracle.n_queries >= budget:
        return None, f"{note()};budget_exhausted"
    oracle.query(Patch())
    singleton_outputs = []
    for unit in all_units:
        if oracle.n_queries >= budget:
            return None, f"{note()};budget_exhausted"
        singleton_outputs.append(_query_with_kept_units(oracle, all_units, unit))
    if not singleton_outputs:
        return None, f"{note()};no_hidden_units"

    # raw 查询已保留六位小数。众数并列时 scipy 取数值最小的一项。
    modes = column_mode(np.stack(singleton_outputs), axis=0, keepdims=False)
    base = modes.mode
    mode_nonzero = int(np.count_nonzero(base))
    mode_no_majority = int(np.count_nonzero(2 * modes.count <= spec.n_hidden))
    tol = 1e-3
    for unit, raw in enumerate(singleton_outputs):
        matching_rows = np.flatnonzero(np.max(np.abs(effects - (raw - base)), axis=1) <= tol)
        if len(matching_rows) == 1:
            candidates[matching_rows[0]].append(unit)
            undecided -= 1
        elif len(matching_rows) > 1:
            ambiguous += 1

    redundancy, remainder = divmod(spec.k, max(1, len(effects)))
    if remainder:
        return None, f"{note()};nonuniform_redundancy"
    if any(len(units) < redundancy for units in candidates):
        return None, f"{note()};insufficient_candidates"
    oversized_rows = [row for row, units in enumerate(candidates) if len(units) > redundancy]
    if not oversized_rows:
        selected = [unit for units in candidates for unit in units]
        return _verify_complement_patch(oracle, spec, selected, budget, note())

    matches = effects != 0

    def both_decoys(first: int, second: int, left: int, right: int) -> bool | None:
        nonlocal ambiguous
        first_effect, second_effect = effects[left], effects[right]
        pair_effect = _query_with_kept_units(oracle, all_units, first, second) - base
        # 两窗系数相同且可为负。取匹配的并集，再恢复带符号的系数。
        or_effect = np.where(matches[left], first_effect, second_effect)
        is_or = np.max(np.abs(pair_effect - or_effect)) <= tol
        is_sum = np.max(np.abs(pair_effect - (first_effect + second_effect))) <= tol
        if is_or == is_sum:
            ambiguous += 1
            return None
        return bool(is_or)

    undecided = spec.n_hidden
    comparable_rows = (
        (left, right) for left, right in combinations(oversized_rows, 2)
        if np.any(matches[left] & matches[right])
    )
    pairs = (
        (first, second, left, right)
        for left, right in comparable_rows
        for first, second in product(candidates[left], candidates[right])
    )
    for first, second, left, right in pairs:
        if oracle.n_queries >= budget:
            return None, f"{note()};budget_exhausted"
        first_pair_queries += 1
        if both_decoys(first, second, left, right) is True:
            decoy, other_decoy, decoy_row = first, second, left
            undecided -= 2
            break
    else:
        return None, f"{note()};no_decoy_pair"

    selected = []
    for row, units in enumerate(candidates):
        for unit in units:
            if unit in (decoy, other_decoy):
                continue
            if oracle.n_queries >= budget:
                return None, f"{note()};budget_exhausted"
            if not np.any(matches[decoy_row] & matches[row]):
                nonoverlap += 1
            # 锚点已证实是诱饵，即使同窗，真副本也会与它分别计数。
            is_decoy = both_decoys(decoy, unit, decoy_row, row)
            if is_decoy is None:
                continue
            undecided -= 1
            if not is_decoy:
                selected.append(unit)

    return _verify_complement_patch(oracle, spec, selected, budget, note())


def run_complement_pair_v2(
    oracle: OracleLike,
    spec: TaskSpec,
    decomposition: RuleDecomposition,
    *,
    budget: int = 20000,
) -> tuple[tuple[int, ...] | None, str]:
    """用标量众数估计全清输出，并扩散已证实的诱饵锚点。"""
    all_units = range(spec.n_hidden)
    effects = decomposition.E[list(decomposition.removed_rows)]
    candidates: list[list[int]] = [[] for _ in effects]
    anchors: list[tuple[int, int]] = []
    unresolved = ambiguous = first_pair_queries = anchor_queries = no_anchor = exact_r_windows = 0
    base = base_share = 0.0

    def note() -> str:
        counts = ",".join(str(len(units)) for units in candidates)
        return (
            f"s={spec.n_hidden - 1};unresolved={unresolved};ambiguous={ambiguous};"
            f"first_pair_queries={first_pair_queries};anchor_queries={anchor_queries};"
            f"anchors={len(anchors)};no_anchor={no_anchor};exact_r_windows={exact_r_windows};"
            f"candidate_counts={counts};base={base:.6f};base_share={base_share:.4f}"
        )

    if oracle.n_queries >= budget:
        return None, f"{note()};budget_exhausted"
    oracle.query(Patch())
    singleton_outputs = []
    for unit in all_units:
        if oracle.n_queries >= budget:
            return None, f"{note()};budget_exhausted"
        singleton_outputs.append(_query_with_kept_units(oracle, all_units, unit))
    if not singleton_outputs:
        return None, f"{note()};no_hidden_units"

    # raw 查询已保留六位小数，众数并列时取数值最小的一项。
    outputs = np.stack(singleton_outputs)
    mode = column_mode(outputs, axis=None, keepdims=False)
    base = float(mode.mode)
    base_share = int(mode.count) / outputs.size
    tol = 1e-3
    for unit, raw in enumerate(outputs):
        matching_rows = np.flatnonzero(np.max(np.abs(effects - (raw - base)), axis=1) <= tol)
        if len(matching_rows) == 1:
            candidates[matching_rows[0]].append(unit)
        elif len(matching_rows) > 1:
            ambiguous += 1

    redundancy, remainder = divmod(spec.k, max(1, len(effects)))
    if remainder:
        return None, f"{note()};nonuniform_redundancy"
    exact_r_windows = sum(len(units) == redundancy for units in candidates)
    if any(len(units) < redundancy for units in candidates):
        return None, f"{note()};insufficient_candidates"

    selected = [unit for units in candidates if len(units) == redundancy for unit in units]
    oversized_rows = [row for row, units in enumerate(candidates) if len(units) > redundancy]
    if not oversized_rows:
        return _verify_complement_patch(oracle, spec, sorted(selected), budget, note())

    matches = effects != 0

    def both_decoys(first: int, second: int, left: int, right: int) -> bool | None:
        nonlocal ambiguous
        first_effect, second_effect = effects[left], effects[right]
        pair_effect = _query_with_kept_units(oracle, all_units, first, second) - base
        # 两窗系数相同且可为负。用匹配的并集恢复带符号的「或」效应。
        or_effect = np.where(matches[left], first_effect, second_effect)
        is_or = np.max(np.abs(pair_effect - or_effect)) <= tol
        is_sum = np.max(np.abs(pair_effect - (first_effect + second_effect))) <= tol
        if is_or == is_sum:
            ambiguous += 1
            return None
        return bool(is_or)

    unresolved = sum(len(candidates[row]) for row in oversized_rows)
    comparable_rows = (
        (left, right) for left, right in combinations(oversized_rows, 2)
        if np.any(matches[left] & matches[right])
    )
    pairs = (
        (first, second, left, right)
        for left, right in comparable_rows
        for first, second in product(candidates[left], candidates[right])
    )
    for first, second, left, right in pairs:
        if oracle.n_queries >= budget:
            return None, f"{note()};budget_exhausted"
        first_pair_queries += 1
        if both_decoys(first, second, left, right) is True:
            anchors.extend(((left, first), (right, second)))
            unresolved -= 2
            break
    else:
        return None, f"{note()};no_decoy_pair"

    pending = [
        (row, unit) for row in oversized_rows for unit in candidates[row]
        if (row, unit) not in anchors
    ]
    while pending:
        deferred = []
        unresolved_before_round = unresolved
        for row, unit in pending:
            anchor = next(
                ((anchor_row, anchor_unit) for anchor_row, anchor_unit in anchors
                 if np.any(matches[anchor_row] & matches[row])),
                None,
            )
            if anchor is None:
                deferred.append((row, unit))
                continue
            if oracle.n_queries >= budget:
                return None, f"{note()};budget_exhausted"
            anchor_row, anchor_unit = anchor
            anchor_queries += 1
            is_decoy = both_decoys(anchor_unit, unit, anchor_row, row)
            if is_decoy is None:
                continue
            unresolved -= 1
            if is_decoy:
                anchors.append((row, unit))
            else:
                selected.append(unit)
        if unresolved == unresolved_before_round:
            no_anchor = len(deferred)
            break
        pending = deferred

    return _verify_complement_patch(oracle, spec, sorted(selected), budget, note())


def run_raw_attrib(oracle: OracleLike, spec: TaskSpec) -> tuple[tuple[int, ...] | None, str]:
    """按单单元消融与被删项的绝对相关系数排序，通过 raw 查询核实。"""
    f0 = np.asarray(oracle.query(Patch()), dtype=np.float64).reshape(-1)
    t_mask, p_mask = spec.target_mask, ~spec.target_mask
    n_t, n_p = int(t_mask.sum()), int(p_mask.sum())

    def matches(raw: np.ndarray) -> bool:
        return _evaluate_raw_vector(
            raw, t_mask, p_mask, n_t, n_p, spec.target_fn, spec.orig_fn, spec.target_acc, spec.protect_acc
        )

    if spec.k == 0:
        return ((), "") if matches(f0) else (None, "verify_failed")

    effects = np.stack([
        f0 - np.asarray(oracle.query(Patch(zero_units=(u,))), dtype=np.float64).reshape(-1)
        for u in range(spec.n_hidden)
    ])
    removed = spec.orig_fn - spec.target_fn
    centered_removed = removed - removed.mean()
    centered_effects = effects - effects.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered_effects, axis=1) * np.linalg.norm(centered_removed)
    scores = np.zeros(spec.n_hidden)
    nonconstant = (np.ptp(effects, axis=1) > 1e-12) & (np.ptp(removed) > 0)
    np.divide(np.abs(centered_effects @ centered_removed), norms, out=scores, where=nonconstant)

    # 同分按单元下标排序。候选按分数降序进入，最后一个始终是当前最低分。
    order = np.argsort(-scores, kind="stable").tolist()
    selected = order[:spec.k]
    for attempt in range(1 + min(30, len(order) - len(selected))):
        if attempt:
            selected[-1] = order[len(selected) + attempt - 1]
        patch = Patch(zero_units=tuple(selected))
        raw = np.asarray(oracle.query(patch), dtype=np.float64).reshape(-1)
        if matches(raw):
            return patch.zero_units, f"swaps={attempt}"
    return None, "verify_failed"


def run_acc_greedy(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
    budget: int = 5000,
) -> tuple[tuple[int, ...] | None, str]:
    """纯预言机版 acc_greedy：前向贪心 + 首次改进交换局部搜索 + 随机重启。"""
    n_hidden = spec.n_hidden
    k_eff = min(max(spec.k, 0), n_hidden)
    n_t = int(np.sum(spec.target_mask))
    n_p = int(np.sum(~spec.target_mask))
    n_total = n_t + n_p

    if budget <= 0:
        return None, "budget_exhausted"

    cache: dict[tuple[int, ...], int] = {}
    best_overall = -1
    max_patches = sum(math.comb(n_hidden, r) for r in range(k_eff + 1))

    def eval_subset(units: tuple[int, ...]) -> tuple[bool, int | None]:
        nonlocal best_overall
        if units in cache:
            return False, cache[units]
        if oracle.n_queries >= budget:
            return False, None
        res = oracle.query(Patch(zero_units=units))
        assert isinstance(res, dict)
        score = int(round(n_t * float(res["target_acc"]) + n_p * float(res["protect_acc"])))
        cache[units] = score
        if score > best_overall:
            best_overall = score
        if res["success"]:
            return True, score
        return False, score

    if k_eff == 0:
        ok, sc = eval_subset(())
        if ok:
            return (), ""
        return None, ("budget_exhausted" if sc is None else "search_space_exhausted")

    # 1. 前向贪心：从空集开始，每步选得分最高的单元加入，同分随机挑，直到成功或 |S| = k
    cur_set: set[int] = set()
    cur_score = -1
    while len(cur_set) < k_eff:
        remaining = [u for u in range(n_hidden) if u not in cur_set]
        order = rng.permutation(len(remaining))
        best_step_score = -1
        best_units: list[int] = []
        for pos in order:
            u = remaining[int(pos)]
            cand = tuple(sorted(cur_set | {u}))
            ok, sc = eval_subset(cand)
            if ok:
                return cand, ""
            if sc is None:
                return None, f"budget_exhausted; best_score={best_overall}/{n_total}"
            if sc > best_step_score:
                best_step_score = sc
                best_units = [u]
            elif sc == best_step_score:
                best_units.append(u)
        chosen = best_units[int(rng.integers(len(best_units)))]
        cur_set.add(chosen)
        cur_score = best_step_score

    # 2. 交换局部搜索（换出1换入1、去掉1、|S|<k 时加入1），首次改进接受；局部最优后随机重启
    stalled_restarts = 0
    while oracle.n_queries < budget and len(cache) < max_patches:
        queries_before_round = oracle.n_queries

        while oracle.n_queries < budget:
            s_list = sorted(cur_set)
            o_list = [u for u in range(n_hidden) if u not in cur_set]
            neighbors: list[tuple[int, ...]] = []
            for u in s_list:
                base = cur_set - {u}
                for v in o_list:
                    neighbors.append(tuple(sorted(base | {v})))
            for u in s_list:
                neighbors.append(tuple(sorted(cur_set - {u})))
            if len(cur_set) < k_eff:
                for v in o_list:
                    neighbors.append(tuple(sorted(cur_set | {v})))

            improved = False
            for pos in rng.permutation(len(neighbors)):
                cand = neighbors[int(pos)]
                ok, sc = eval_subset(cand)
                if ok:
                    return cand, ""
                if sc is None:
                    return None, f"budget_exhausted; best_score={best_overall}/{n_total}"
                if sc > cur_score:
                    cur_set = set(cand)
                    cur_score = sc
                    improved = True
                    break
            if not improved:
                break

        if oracle.n_queries >= budget or len(cache) >= max_patches:
            break

        # 到达局部最优：从随机的 k 个单元重启
        restart_cand: tuple[int, ...] | None = None
        for _ in range(32):
            trial = tuple(sorted(int(u) for u in rng.choice(n_hidden, size=k_eff, replace=False)))
            if trial not in cache:
                restart_cand = trial
                break
        if restart_cand is None:
            restart_cand = tuple(
                sorted(int(u) for u in rng.choice(n_hidden, size=k_eff, replace=False))
            )

        ok, sc = eval_subset(restart_cand)
        if ok:
            return restart_cand, ""
        if sc is None:
            break
        cur_set = set(restart_cand)
        cur_score = sc

        if oracle.n_queries == queries_before_round:
            stalled_restarts += 1
            if stalled_restarts >= 5:
                return None, f"search_space_exhausted; best_score={best_overall}/{n_total}"
        else:
            stalled_restarts = 0

    reason = "search_space_exhausted" if len(cache) >= max_patches else "budget_exhausted"
    return None, f"{reason}; best_score={best_overall}/{n_total}"


def _regression_neighbors(
    current: tuple[int, ...], order: list[int], scores: np.ndarray,
) -> Iterator[tuple[int, ...]]:
    """按预测增益从高到低试单元交换和删除。"""
    selected = set(current)
    outside = [unit for unit in order if unit not in selected]
    inside = [unit for unit in reversed(order) if unit in selected]
    moves: list[tuple[float, int, int | None]] = [
        (scores[enter] - scores[leave], leave, enter) for leave in inside for enter in outside
    ]
    moves.extend((-scores[leave], leave, None) for leave in inside)
    for _, leave, enter in sorted(moves, key=lambda move: -move[0]):
        candidate = selected - {leave}
        if enter is not None:
            candidate.add(enter)
        yield tuple(sorted(candidate))


def _next_ranked_subset(
    order: list[int], scores: np.ndarray, k: int, tried: dict[tuple[int, ...], int],
) -> tuple[int, ...] | None:
    """从得分最高的前 k 个开始，按分数和找尚未查询的集合。"""
    for size in range(k, -1, -1):
        top = tuple(range(size))
        pending = [(-sum(scores[order[pos]] for pos in top), top)]
        while pending:
            _, ranks = heappop(pending)
            units = tuple(sorted(order[pos] for pos in ranks))
            if units not in tried:
                return units
            # 每个组合的唯一父节点由第一个可向前挪的位次决定，避免重复入堆。
            for idx, rank in enumerate(ranks):
                upper = ranks[idx + 1] if idx + 1 < size else len(order)
                if rank + 1 < upper:
                    child = ranks[:idx] + (rank + 1,) + ranks[idx + 1 :]
                    heappush(pending, (-sum(scores[order[pos]] for pos in child), child))
                if rank != idx:
                    break
    return None


def _run_regression_search(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
    budget: int,
    query_subset: Callable[[tuple[int, ...]], tuple[int, bool]],
    fit_scores: Callable[[int], np.ndarray],
    *,
    fixed_phase1: bool = False,
) -> tuple[tuple[int, ...] | None, str]:
    k = min(max(spec.k, 0), spec.n_hidden)
    phase1 = 10 * spec.n_hidden
    if not fixed_phase1:
        phase1 = max(0, min(phase1, budget // 2, budget - oracle.n_queries))
    known: dict[tuple[int, ...], int] = {}
    restarts = 0

    def note() -> str:
        return f"phase1={phase1}; restarts={restarts}"

    # 独立均匀抽样。重复抽到同一集合时仍计入第一段的实际查询和拟合。
    for sampled in range(1, phase1 + 1):
        if fixed_phase1 and oracle.n_queries >= budget:
            return None, f"{note()}; budget_exhausted"
        units = tuple(sorted(rng.choice(spec.n_hidden, size=k, replace=False).tolist()))
        known[units], success = query_subset(units)
        if success:
            return units, f"{note()}; sampled={sampled}"

    scores = fit_scores(phase1)
    order = np.argsort(-scores, kind="stable").tolist()
    current = tuple(sorted(order[:k]))
    while oracle.n_queries < budget:
        if current not in known:
            known[current], success = query_subset(current)
            if success:
                return current, note()

        for candidate in _regression_neighbors(current, order, scores):
            if candidate not in known:
                if oracle.n_queries >= budget:
                    return None, f"{note()}; budget_exhausted"
                known[candidate], success = query_subset(candidate)
                if success:
                    return candidate, note()
            if known[candidate] > known[current]:
                current = candidate
                break
        else:
            if oracle.n_queries >= budget:
                break
            scores = fit_scores(phase1)
            order = np.argsort(-scores, kind="stable").tolist()
            restart = _next_ranked_subset(order, scores, k, known)
            if restart is None:
                return None, f"{note()}; search_space_exhausted"
            current = restart
            restarts += 1

    return None, f"{note()}; budget_exhausted"


def run_acc_regress(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
    budget: int = 5000,
    *,
    fixed_phase1: bool = False,
) -> tuple[tuple[int, ...] | None, str]:
    """用 acc 查询拟合岭回归，再按单元得分做交换搜索。"""
    n_target = int(np.count_nonzero(spec.target_mask))
    n_protect = len(spec.target_mask) - n_target
    n_samples = 0
    reward_sum = 0.0
    selected = np.zeros(spec.n_hidden)
    pair_counts = np.zeros((spec.n_hidden, spec.n_hidden))
    selected_rewards = np.zeros(spec.n_hidden)

    def query_subset(units: tuple[int, ...]) -> tuple[int, bool]:
        nonlocal n_samples, reward_sum
        result = oracle.query(Patch(zero_units=units))
        assert isinstance(result, dict)
        correct = int(round(n_target * result["target_acc"] + n_protect * result["protect_acc"]))
        reward = correct - n_protect
        indices = list(units)
        n_samples += 1
        reward_sum += reward
        selected[indices] += 1
        selected_rewards[indices] += reward
        pair_counts[np.ix_(indices, indices)] += 1
        return correct, bool(result["success"])

    def fit_scores(phase1: int) -> np.ndarray:
        if n_samples == 0:
            return np.zeros(spec.n_hidden)
        # 中心化后消去截距，用全部查询的充分统计量重拟合。
        gram = pair_counts - np.outer(selected, selected) / n_samples
        gram.flat[:: spec.n_hidden + 1] += 1e-3 * max(phase1, 1)
        rhs = selected_rewards - selected * (reward_sum / n_samples)
        return np.linalg.solve(gram, rhs)

    return _run_regression_search(
        oracle, spec, rng, budget, query_subset, fit_scores, fixed_phase1=fixed_phase1,
    )


def run_round_regress(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
    budget: int = 5000,
    *,
    fixed_phase1: bool = False,
) -> tuple[tuple[int, ...] | None, str]:
    """对取整输出逐输入估计标准化效应，再按单元得分做交换搜索。"""
    target_mask = spec.target_mask
    expected = np.where(target_mask, spec.target_fn, spec.orig_fn)
    n_target = int(np.count_nonzero(target_mask))
    n_protect = len(target_mask) - n_target
    n_samples = 0
    selected = np.zeros(spec.n_hidden, dtype=np.int32)
    hits = np.zeros(len(expected), dtype=np.int32)
    selected_hits = np.zeros((spec.n_hidden, len(expected)), dtype=np.int32)

    def query_subset(units: tuple[int, ...]) -> tuple[int, bool]:
        nonlocal n_samples
        result = oracle.query(Patch(zero_units=units))
        assert isinstance(result, np.ndarray)
        match = result == expected
        indices = list(units)
        n_samples += 1
        selected[indices] += 1
        hits[:] += match
        selected_hits[indices] += match
        correct = int(np.count_nonzero(match))
        target_correct = int(np.count_nonzero(match[target_mask]))
        target_acc = target_correct / n_target if n_target else 1.0
        protect_acc = (correct - target_correct) / n_protect if n_protect else 1.0
        success = target_acc >= spec.target_acc - 1e-12 and protect_acc >= spec.protect_acc - 1e-12
        return correct, success

    def fit_scores(_phase1: int) -> np.ndarray:
        scores = np.zeros(spec.n_hidden)
        varying = (hits > 0) & (hits < n_samples)
        comparable = (selected > 0) & (selected < n_samples)
        if not np.any(varying) or not np.any(comparable):
            return scores
        with_hits = selected_hits[np.ix_(comparable, varying)]
        n_with = selected[comparable, None]
        effects = with_hits / n_with - (hits[varying] - with_hits) / (n_samples - n_with)
        hit_rate = hits[varying] / n_samples
        standardized = effects / np.sqrt(hit_rate * (1.0 - hit_rate))
        target = target_mask[varying]
        scores[comparable] = (
            np.maximum(standardized[:, target], 0.0).sum(axis=1)
            - np.maximum(-standardized[:, ~target], 0.0).sum(axis=1)
        )
        return scores

    return _run_regression_search(
        oracle, spec, rng, budget, query_subset, fit_scores, fixed_phase1=fixed_phase1,
    )


def raw_scan(
    task: EditTask,
    v: int,
    rng: np.random.Generator,
    *,
    oracle: OracleLike | None = None,
) -> BlackboxResult:
    """raw 模式黑盒抽取：扫空补丁和全部单单元（H+1 次），离线求解后用预言机核实。"""
    t0 = time.perf_counter()
    spec = TaskSpec.from_task(task, v)
    ora: OracleLike = oracle if oracle is not None else QueryOracle(task, v, mode="raw")
    zero_units, note = run_raw_scan(ora, spec, rng)
    success = (
        bool(task.evaluate(v, Patch(zero_units=zero_units))["success"])
        if zero_units is not None
        else False
    )
    if zero_units is not None and not success:
        note = f"{note}; evaluate_failed" if note else "evaluate_failed"
    elapsed = time.perf_counter() - t0
    return BlackboxResult(
        method="raw_scan",
        task_id=task.task_id,
        version_idx=v,
        success=success,
        n_queries=int(ora.n_queries),
        zero_units=zero_units,
        seconds=elapsed,
        note=note,
    )


def raw_attrib(
    task: EditTask,
    version_idx: int,
    rng: np.random.Generator,
    *,
    oracle: OracleLike | None = None,
) -> BlackboxResult:
    """运行单单元归因基线，计入全部扫描与核实查询。"""
    started = time.perf_counter()
    spec = TaskSpec.from_task(task, version_idx)
    ora = oracle if oracle is not None else QueryOracle(task, version_idx, mode="raw")
    units, note = run_raw_attrib(ora, spec)
    success = units is not None and task.evaluate(version_idx, Patch(zero_units=units))["success"]
    if units is not None and not success:
        note += ";evaluate_failed"
    return BlackboxResult(
        method="raw_attrib", task_id=task.task_id, version_idx=version_idx, success=success,
        n_queries=ora.n_queries, zero_units=units, seconds=time.perf_counter() - started, note=note,
    )


def acc_greedy(
    task: EditTask,
    v: int,
    rng: np.random.Generator,
    budget: int = 5000,
    *,
    oracle: OracleLike | None = None,
) -> BlackboxResult:
    """acc 模式黑盒搜索：前向贪心 + 交换局部搜索 + 随机重启。"""
    t0 = time.perf_counter()
    spec = TaskSpec.from_task(task, v)
    ora: OracleLike = oracle if oracle is not None else QueryOracle(task, v, mode="acc")
    zero_units, note = run_acc_greedy(ora, spec, rng, budget=budget)
    success = (
        bool(task.evaluate(v, Patch(zero_units=zero_units))["success"])
        if zero_units is not None
        else False
    )
    if zero_units is not None and not success:
        note = f"{note}; evaluate_failed" if note else "evaluate_failed"
    elapsed = time.perf_counter() - t0
    return BlackboxResult(
        method="acc_greedy",
        task_id=task.task_id,
        version_idx=v,
        success=success,
        n_queries=int(ora.n_queries),
        zero_units=zero_units,
        seconds=elapsed,
        note=note,
    )


def _single_hidden_result(
    task: EditTask,
    v: int,
    rng: np.random.Generator,
    method: str,
    run: Callable[[OracleLike, TaskSpec, np.random.Generator], tuple[tuple[int, ...] | None, str]],
    oracle: OracleLike | None,
) -> BlackboxResult:
    started = time.perf_counter()
    spec = TaskSpec.from_task(task, v)
    net = task.versions[v]
    if len(net.weights) != 2 or net.n_outputs != 1:
        raise ValueError(f"{method} requires a single-hidden-layer scalar-output network.")
    ora = oracle if oracle is not None else QueryOracle(task, v, mode=METHOD_MODES[method])
    units, note = run(ora, spec, rng)
    success = units is not None and bool(task.evaluate(v, Patch(zero_units=units))["success"])
    if units is not None and not success:
        note += "; evaluate_failed"
    return BlackboxResult(
        method=method, task_id=task.task_id, version_idx=v, success=success,
        n_queries=ora.n_queries, zero_units=units, seconds=time.perf_counter() - started, note=note,
    )


def acc_regress(
    task: EditTask,
    v: int,
    rng: np.random.Generator,
    budget: int = 5000,
    *,
    oracle: OracleLike | None = None,
) -> BlackboxResult:
    """运行 acc 岭回归与交换搜索，最后核对真实网络上的成败。"""
    return _single_hidden_result(task, v, rng, "acc_regress", partial(run_acc_regress, budget=budget), oracle)


def round_regress(
    task: EditTask,
    v: int,
    rng: np.random.Generator,
    budget: int = 5000,
    *,
    oracle: OracleLike | None = None,
) -> BlackboxResult:
    """运行 round 逐输入回归与交换搜索，最后核对真实网络上的成败。"""
    return _single_hidden_result(
        task, v, rng, "round_regress", partial(run_round_regress, budget=budget), oracle,
    )


def raw_group_decomp(
    task: EditTask,
    v: int,
    rng: np.random.Generator,
    *,
    oracle: OracleLike | None = None,
) -> BlackboxResult:
    """运行小组分解和线性配对，随后核对成败及恢复误差。"""
    a_hat: np.ndarray | None = None
    fallback = np.zeros(0, dtype=bool)

    def run(
        ora: OracleLike, spec: TaskSpec, generator: np.random.Generator,
    ) -> tuple[tuple[int, ...] | None, str]:
        nonlocal a_hat, fallback
        units, note, a_hat, fallback = _run_raw_group_decomp(ora, spec, generator)
        return units, note

    result = _single_hidden_result(task, v, rng, "raw_group_decomp", run, oracle)
    diagnostic_started = time.perf_counter()
    error = 0.0
    if a_hat is not None and np.any(~fallback):
        truth, _ = compute_unit_contributions(task, v)
        error = float(np.max(np.abs(a_hat[:, ~fallback] - truth[:, ~fallback])))
    result.note += f"; a_err={error:.12g}"
    result.seconds += time.perf_counter() - diagnostic_started
    return result


def white_algo(
    task: EditTask,
    v: int,
    rng: np.random.Generator,
) -> BlackboxResult:
    """白盒算法对照：直接由权重计算 A 与 f0（0 次查询），调用同一离线求解器。"""
    t0 = time.perf_counter()
    a_mat, f0 = compute_unit_contributions(task, v)
    k = int(task.allowed["zero_units_max"])
    zero_units, stage = solve_offline(a_mat, f0, task, k, rng)
    success = (
        bool(task.evaluate(v, Patch(zero_units=zero_units))["success"])
        if zero_units is not None
        else False
    )
    notes = [f"stage={stage}"]
    if not success:
        notes.append("offline_no_solution" if zero_units is None else "evaluate_failed")
    note = "; ".join(notes)
    elapsed = time.perf_counter() - t0
    return BlackboxResult(
        method="white_algo",
        task_id=task.task_id,
        version_idx=v,
        success=success,
        n_queries=0,
        zero_units=zero_units,
        seconds=elapsed,
        note=note,
    )


def _window_test_result(
    task: EditTask,
    version_idx: int,
    decomposition: RuleDecomposition,
    method: str,
    run: Callable[[OracleLike, TaskSpec, RuleDecomposition], tuple[tuple[int, ...] | None, str]],
    query_size: int | None = None,
) -> BlackboxResult:
    """将任务包装成公开规格和预言机，算法结束后核实提交的补丁。"""
    started = time.perf_counter()
    spec = TaskSpec.from_task(task, version_idx)
    max_units = (
        spec.n_hidden - 1 if method in ("complement_scan", "complement_pair", "complement_pair_v2") else query_size
    )
    oracle = QueryOracle(task, version_idx, mode="raw", max_units=max_units)
    units, note = run(oracle, spec, decomposition)
    success = units is not None and task.evaluate(version_idx, Patch(zero_units=units))["success"]
    if units is not None and not success:
        note += ";evaluate_failed"
    queries = oracle.n_queries
    if method == "white_sim":
        note += f";sim_queries={queries}"
        queries = 0
    return BlackboxResult(
        method=method,
        task_id=task.task_id,
        version_idx=version_idx,
        success=success,
        n_queries=queries,
        zero_units=units,
        seconds=time.perf_counter() - started,
        note=note,
    )


def _group_test_result(
    task: EditTask,
    version_idx: int,
    decomposition: RuleDecomposition,
    rng: np.random.Generator,
    budget: int,
    method: str,
    round_delta: bool,
    adaptive_size: bool,
    query_size: int | None = None,
) -> BlackboxResult:
    run = partial(
        run_raw_group_test, rng=rng, budget=budget, round_delta=round_delta,
        adaptive_size=adaptive_size, query_size=query_size,
    )
    return _window_test_result(task, version_idx, decomposition, method, run, query_size)


def raw_group_test(
    task: EditTask,
    version_idx: int,
    decomposition: RuleDecomposition,
    rng: np.random.Generator,
    *,
    budget: int = 20000,
    round_delta: bool = False,
    adaptive_size: bool = False,
    query_size: int | None = None,
) -> BlackboxResult:
    """运行分组黑盒抽取，记录真实 raw 查询次数。"""
    return _group_test_result(
        task, version_idx, decomposition, rng, budget, "raw_group_test", round_delta, adaptive_size, query_size,
    )


def raw_group_shrink(
    task: EditTask,
    version_idx: int,
    decomposition: RuleDecomposition,
    rng: np.random.Generator,
    *,
    budget: int = 20000,
    query_size: int | None = None,
) -> BlackboxResult:
    """运行收缩候选池的分组黑盒抽取，记录真实 raw 查询次数。"""
    run = partial(run_raw_group_shrink, rng=rng, budget=budget, query_size=query_size)
    return _window_test_result(task, version_idx, decomposition, "raw_group_shrink", run, query_size)


def white_sim(
    task: EditTask,
    version_idx: int,
    decomposition: RuleDecomposition,
    rng: np.random.Generator,
    *,
    budget: int = 20000,
    round_delta: bool = False,
    adaptive_size: bool = False,
) -> BlackboxResult:
    """运行本地模拟对照，记录模拟查询次数。"""
    return _group_test_result(task, version_idx, decomposition, rng, budget, "white_sim", round_delta, adaptive_size)


def complement_scan(
    task: EditTask,
    version_idx: int,
    decomposition: RuleDecomposition,
    *,
    budget: int = 20000,
) -> BlackboxResult:
    """用只留一个单元的补集查询定位被删窗口的副本。"""
    return _window_test_result(
        task, version_idx, decomposition, "complement_scan", partial(run_complement_scan, budget=budget),
    )


def complement_pair(
    task: EditTask,
    version_idx: int,
    decomposition: RuleDecomposition,
    *,
    budget: int = 20000,
) -> BlackboxResult:
    """在补集查询中配对候选单元，区分真副本与共用「或」的诱饵。"""
    return _window_test_result(
        task, version_idx, decomposition, "complement_pair", partial(run_complement_pair, budget=budget),
    )


def complement_pair_v2(
    task: EditTask,
    version_idx: int,
    decomposition: RuleDecomposition,
    *,
    budget: int = 20000,
) -> BlackboxResult:
    """用标量底及多个诱饵锚点区分补集查询中的候选单元。"""
    return _window_test_result(
        task, version_idx, decomposition, "complement_pair_v2", partial(run_complement_pair_v2, budget=budget),
    )
