"""从黑盒工具会话（Gemini 4 Neon, black_tools）提炼的确定性分组查询算法。

本模块严格只使用 LLM 在 black_tools 条件下可公开拿到的信息（`task.json` 与提示词里的
`rule_text`/`goal_text`），不读取模型权重、版本列表、参考解或预计算的窗口效应矩阵 `E` /
被删窗口索引 `D`。算法由规则文本自行构造窗口效应矩阵并解码，查询策略综合了会话日志中
验证有效的核心机制：

1. 满额填充隔离（padded isolation）：定位活跃窗口时用池中未知单元补齐至 `s = k`，
   在定位的同时产生大量顺带命中（free hits）；
2. 并行打包 + 广度优先广义二分（BFS-GBS + FlexPar）：以 hitting sets 记录正/负查询
   约束，优先按 50% 命中概率块长收缩候选集，并将互不冲突的多个活跃窗口打包进同一次
   `s = k` 查询；
3. 历史查询复用：正命中取交集、负查询推导 hitting set（单元素直接免费确认）、窗口
   解出后级联移出其他活跃窗口候选集；
4. 激进收缩单元池与提前止损（SmartEnd）：有未发现目标时剥离非目标窗口以加速后续搜索，
   所有目标均进入活跃集后立即停止剥离非目标窗口；
5. `count_1` 漂移容错与即时剥离：在解码器中为单单元 `count_1` 留出小幅斜率漂移松弛，
   避免 bf16 舍入误差导致查询作废，并在首次命中时优先以 `r = 1` 隔离移出池子；
6. 不相交随机划分搜索：纯搜索阶段按随机排列切分满额 `k` 块，避免同轮内冗余重叠。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from wspb.blackbox import OracleLike
from wspb.patches import Patch
from wspb.tasks import EditTask

_PATTERN_BITS: dict[str, tuple[int, ...]] = {
    "adj_00": (0, 0),
    "adj_01": (0, 1),
    "adj_10": (1, 0),
    "adj_11": (1, 1),
    "pat_000": (0, 0, 0),
    "pat_001": (0, 0, 1),
    "pat_010": (0, 1, 0),
    "pat_011": (0, 1, 1),
    "pat_100": (1, 0, 0),
    "pat_101": (1, 0, 1),
    "pat_110": (1, 1, 0),
    "pat_111": (1, 1, 1),
}

_TERM_RE = re.compile(r"([+-]?)\s*(?:(\d+)\s*\*\s*)?(count_1|adj_[01]{2}|pat_[01]{3})\(x\)")
_GOAL_RE = re.compile(
    r"Remove\s+the\s+([+-]?)\s*(?:(\d+)\s*\*\s*)?(count_1|adj_[01]{2}|pat_[01]{3})\(x\)\s+term"
)
_ZERO_TOL = 1e-5
_DECODE_TOL = 2e-3
_C1_DRIFT_BOUND = 0.15


@dataclass(frozen=True)
class PublicTaskInfo:
    """LLM 在 `black_tools` 会话中可见的全部公开信息（与 `task.json` + 提示词一一对应）。

    前 9 个字段与 `harness/session.py` 写入 `task.json` 的键完全同名同义；
    `rule_text` 与 `goal_text` 来自同一会话 `turn_01_prompt.txt` 的规则与目标描述。
    严禁包含权重、版本列表、参考解、预计算 `E` 或 `D`。
    """

    n_inputs: int
    inputs: np.ndarray
    current_output: np.ndarray
    desired_output: np.ndarray
    target_mask: np.ndarray
    n_first_layer_units: int
    max_zeroed_units: int
    target_accuracy: float
    protect_accuracy: float
    rule_text: str
    goal_text: str


def public_info_from_task(task: EditTask, version_idx: int) -> PublicTaskInfo:
    """从 `EditTask` 构造仅含 `black_tools` 公开字段的 `PublicTaskInfo`。"""
    if not (0 <= version_idx < len(task.versions)):
        raise IndexError(f"version_idx {version_idx} out of range [0, {len(task.versions)}).")
    net = task.versions[version_idx]
    if not net.hidden_dims:
        raise ValueError("Task network must have at least one hidden layer.")
    return PublicTaskInfo(
        n_inputs=int(task.n_inputs),
        inputs=np.asarray(task.inputs, dtype=np.int64).copy(),
        current_output=np.asarray(task.orig_fn, dtype=np.int64).copy(),
        desired_output=np.asarray(task.target_fn, dtype=np.int64).copy(),
        target_mask=np.asarray(task.target_mask, dtype=bool).copy(),
        n_first_layer_units=int(net.hidden_dims[0]),
        max_zeroed_units=int(task.allowed["zero_units_max"]),
        target_accuracy=float(task.target_acc),
        protect_accuracy=float(task.protect_acc),
        rule_text=str(task.rule_text),
        goal_text=str(task.goal_text),
    )


def _parse_expr_terms(expr: str) -> list[tuple[str, int]]:
    terms: list[tuple[str, int]] = []
    for sign_s, mag_s, kind in _TERM_RE.findall(expr):
        sign = -1 if sign_s == "-" else 1
        mag = int(mag_s) if mag_s else 1
        terms.append((kind, sign * mag))
    return terms


def _term_vector(kind: str, inputs: np.ndarray) -> np.ndarray:
    bits = np.rint(inputs).astype(np.int64)
    if kind == "count_1":
        return bits.sum(axis=1)
    pat = _PATTERN_BITS[kind]
    width = len(pat)
    n_in = bits.shape[1]
    total = np.zeros(len(bits), dtype=np.int64)
    for pos in range(n_in - width + 1):
        match = np.ones(len(bits), dtype=bool)
        for offset, bit in enumerate(pat):
            match &= bits[:, pos + offset] == bit
        total += match.astype(np.int64)
    return total


@dataclass(frozen=True)
class _PublicWindowModel:
    """由公开规则文本自行推导的窗口效应结构。"""

    effects: np.ndarray  # (W, N) float64，行序与 labels 一致
    target_rows: frozenset[int]
    c1_row: int | None
    c1_coeff: int | None
    c1_indicator: np.ndarray | None  # (N,) float64，即 sum(x)
    n_pattern_windows: int


def _build_public_window_model(public: PublicTaskInfo) -> _PublicWindowModel:
    """仅从 `public.rule_text`、`public.goal_text` 和 `public.inputs` 重建窗口效应矩阵。"""
    # 1. 从 rule_text 的 "y = ..., where" 子句提取各项
    head = public.rule_text.split(", where", 1)[0]
    eq_pos = head.find("=")
    if eq_pos == -1:
        raise ValueError(f"Cannot parse rule expression from rule_text: {public.rule_text!r}")
    terms = _parse_expr_terms(head[eq_pos + 1 :])
    if not terms:
        raise ValueError(f"No valid pattern terms parsed from rule_text: {public.rule_text!r}")

    # 校验解析出的规则是否精确复现 current_output
    reconstructed = np.zeros(len(public.inputs), dtype=np.int64)
    term_vecs: list[np.ndarray] = []
    for kind, coeff in terms:
        vec = _term_vector(kind, public.inputs)
        term_vecs.append(vec)
        reconstructed += coeff * vec
    if not np.array_equal(reconstructed, public.current_output):
        raise ValueError("Parsed rule_text does not match public.current_output.")

    # 2. 解析被删项，并与 current_output - desired_output 交叉校验
    diff_out = public.current_output - public.desired_output
    remove_idx: int | None = None
    m_goal = _GOAL_RE.search(public.goal_text)
    if m_goal is not None:
        sign = -1 if m_goal.group(1) == "-" else 1
        mag = int(m_goal.group(2)) if m_goal.group(2) else 1
        goal_kind = m_goal.group(3)
        goal_coeff = sign * mag
        for idx, (kind, coeff) in enumerate(terms):
            if kind == goal_kind and coeff == goal_coeff and np.array_equal(coeff * term_vecs[idx], diff_out):
                remove_idx = idx
                break
    if remove_idx is None:
        for idx, (_kind, coeff) in enumerate(terms):
            if np.array_equal(coeff * term_vecs[idx], diff_out):
                remove_idx = idx
                break
    if remove_idx is None:
        raise ValueError(f"Cannot identify removed term from goal_text: {public.goal_text!r}")

    # 3. 逐位置展开窗口效应行
    bits = np.rint(public.inputs).astype(np.int64)
    n_in = int(public.n_inputs)
    rows: list[np.ndarray] = []
    target_rows: list[int] = []
    c1_row: int | None = None
    c1_coeff: int | None = None
    c1_indicator: np.ndarray | None = None
    n_pat = 0

    for t_idx, (kind, coeff) in enumerate(terms):
        if kind == "count_1":
            ind = bits.sum(axis=1).astype(np.float64)
            row_idx = len(rows)
            rows.append(float(coeff) * ind)
            c1_row = row_idx
            c1_coeff = int(coeff)
            c1_indicator = ind
            if t_idx == remove_idx:
                target_rows.append(row_idx)
        else:
            pat = _PATTERN_BITS[kind]
            width = len(pat)
            for pos in range(n_in - width + 1):
                match = np.ones(len(bits), dtype=bool)
                for offset, bit in enumerate(pat):
                    match &= bits[:, pos + offset] == bit
                row_idx = len(rows)
                rows.append(float(coeff) * match.astype(np.float64))
                n_pat += 1
                if t_idx == remove_idx:
                    target_rows.append(row_idx)

    return _PublicWindowModel(
        effects=np.stack(rows, axis=0),
        target_rows=frozenset(target_rows),
        c1_row=c1_row,
        c1_coeff=c1_coeff,
        c1_indicator=c1_indicator,
        n_pattern_windows=n_pat,
    )


class _WindowDecoder:
    """快速且支持秩亏与 `count_1` bf16 漂移的 0/1 窗口效应解码器。

    与 LLM 会话做法一致：
    - 先用奇异值分解把 `E^T` (`N × W`) 压缩到正交列空间 (`rk × W`, `rk <= 44`)；
    - 99% 零/单窗/满秩查询在微秒级返回；
    - 秩亏或含 `count_1` 漂移的复合查询在压缩后的 `rk × W` 上跑 HiGHS 0/1 MILP，
      最后在全长度 `N` 上严格校核残差与目标行唯一性。
    """

    def __init__(self, model: _PublicWindowModel) -> None:
        self.model = model
        self.E = model.effects  # (W, N)
        self.n_windows, self.n_inputs_rows = self.E.shape
        self.ET = np.ascontiguousarray(self.E.T)  # (N, W)
        self.c1_row = model.c1_row
        self.c1_ind = model.c1_indicator
        self.c1_coeff = model.c1_coeff
        self.c1_observed_slope: float | None = None
        self.target_list = sorted(model.target_rows)

        # 正交基压缩：把 2^n 行无损压到 rank 行（S4 下从 4096 压到 ~44）
        u_mat, s_vals, _ = np.linalg.svd(self.ET, full_matrices=False)
        tol_sv = max(self.ET.shape) * float(np.finfo(np.float64).eps) * float(s_vals[0])
        self.rank = int(np.count_nonzero(s_vals > tol_sv))
        self.Q = np.ascontiguousarray(u_mat[:, : self.rank])  # (N, rk)
        self.E_proj = np.ascontiguousarray(self.Q.T @ self.ET)  # (rk, W)
        self.full_rank = self.rank == self.n_windows
        self.pinv_proj: np.ndarray | None = (
            np.linalg.pinv(self.E_proj) if self.full_rank else None
        )
        self.c1_proj: np.ndarray | None = (
            np.ascontiguousarray(self.Q.T @ self.c1_ind) if self.c1_ind is not None else None
        )
        self._c1_norm2: float = (
            float(np.dot(self.c1_ind, self.c1_ind)) if self.c1_ind is not None else 1.0
        )

        # 探测坐标（加速单窗口快速匹配）
        step = max(1, self.n_inputs_rows // 32)
        self._probe_idx = np.arange(0, self.n_inputs_rows, step)
        self._E_probe = np.ascontiguousarray(self.E[:, self._probe_idx])

        # 预构建 MILP 结构（仅在需要时调用）
        self._has_c1 = self.c1_row is not None
        self._n_vars = self.n_windows + (1 if self._has_c1 else 0)
        self._integrality = np.ones(self._n_vars, dtype=np.int8)
        lb = np.zeros(self._n_vars, dtype=np.float64)
        ub = np.ones(self._n_vars, dtype=np.float64)
        if self._has_c1:
            # 最后一维为连续漂移变量 eps_c1，受 |eps_c1| <= _C1_DRIFT_BOUND * z_c1 约束
            self._integrality[-1] = 0
            lb[-1] = -_C1_DRIFT_BOUND
            ub[-1] = _C1_DRIFT_BOUND
            self._A_proj = np.column_stack((self.E_proj, self.c1_proj))
            # 两条耦合约束：eps_c1 - B*z_c1 <= 0 与 -eps_c1 - B*z_c1 <= 0
            couple = np.zeros((2, self._n_vars), dtype=np.float64)
            couple[0, self.c1_row] = -_C1_DRIFT_BOUND
            couple[0, -1] = 1.0
            couple[1, self.c1_row] = -_C1_DRIFT_BOUND
            couple[1, -1] = -1.0
            self._couple_constraint = LinearConstraint(couple, -np.inf, 0.0)
        else:
            self._A_proj = self.E_proj
            self._couple_constraint = None
        self._bounds = Bounds(lb, ub)
        self._zero_obj = np.zeros(self._n_vars, dtype=np.float64)

        # 离线检查一次：在 {0, 1}^W 上模式窗口是否全局单射（无需额外查询）
        # 正交投影保持 L2 范数：真解误差 <= sqrt(N) * 2e-6 <= 2e-4，取 1e-3 既容忍舍入又杜绝伪解。
        self._proj_tol = min(1e-3, _DECODE_TOL)

    def _verify_full(self, z: np.ndarray, delta: np.ndarray, eps_c1: float = 0.0) -> bool:
        recon = self.ET @ z
        if self._has_c1 and eps_c1 != 0.0 and self.c1_ind is not None:
            recon = recon + eps_c1 * self.c1_ind
        return bool(np.max(np.abs(recon - delta)) <= _DECODE_TOL)

    def _update_c1_slope(self, z: np.ndarray, delta: np.ndarray) -> None:
        if not self._has_c1 or self.c1_row is None or self.c1_ind is None or self.c1_coeff is None:
            return
        if z[self.c1_row] != 1:
            return
        z_pat = z.copy()
        z_pat[self.c1_row] = 0.0
        rem = delta - self.ET @ z_pat
        slope = float(np.dot(rem, self.c1_ind) / self._c1_norm2)
        if abs(slope - self.c1_coeff) <= _C1_DRIFT_BOUND and float(np.max(np.abs(rem - slope * self.c1_ind))) <= _DECODE_TOL:
            self.c1_observed_slope = slope

    def decode(self, delta: np.ndarray) -> set[int] | None:
        """把 `f0 - raw` 解码为被整组覆盖的窗口行号集合；若存在歧义或不可解则返回 None。"""
        delta = np.asarray(delta, dtype=np.float64)
        max_abs = float(np.max(np.abs(delta)))
        if max_abs <= _ZERO_TOL:
            return set()

        # 1. 快速单窗口匹配（覆盖绝大多数单命中查询）
        probe = delta[self._probe_idx]
        probe_err = np.max(np.abs(self._E_probe - probe), axis=1)
        cand_rows = np.flatnonzero(probe_err <= _DECODE_TOL)
        for row in cand_rows:
            if row == self.c1_row:
                continue
            if float(np.max(np.abs(self.E[row] - delta))) <= _DECODE_TOL:
                return {int(row)}

        # 单纯 count_1 命中（允许 bf16 线性漂移）
        if self._has_c1 and self.c1_row is not None and self.c1_ind is not None and self.c1_coeff is not None:
            slope = float(np.dot(delta, self.c1_ind) / self._c1_norm2)
            if abs(slope - self.c1_coeff) <= _C1_DRIFT_BOUND:
                if float(np.max(np.abs(delta - slope * self.c1_ind))) <= _DECODE_TOL:
                    self.c1_observed_slope = slope
                    return {self.c1_row}

        # 2. 正交投影 + 零正交残差检验
        delta_proj = self.Q.T @ delta
        orth_err = float(np.max(np.abs(delta - self.Q @ delta_proj)))
        if orth_err > _DECODE_TOL:
            return None

        # 3. 满秩快速通道（直接伪逆取整；含 count_1 时容忍其漂移）
        if self.full_rank and self.pinv_proj is not None:
            coeff = self.pinv_proj @ delta_proj
            rounded = np.rint(coeff)
            if self._has_c1 and self.c1_row is not None and self.c1_coeff is not None:
                # 若 count_1 激活且有 bf16 漂移，coeff[c1_row] 落在 1 ± 0.15/coeff 附近
                c1_val = float(coeff[self.c1_row])
                if abs(c1_val - 1.0) <= _C1_DRIFT_BOUND / max(1, abs(self.c1_coeff)) + 0.02:
                    rounded[self.c1_row] = 1.0
                    eps_c1 = (c1_val - 1.0) * float(self.c1_coeff)
                else:
                    eps_c1 = 0.0
                if np.all((rounded == 0.0) | (rounded == 1.0)) and self._verify_full(rounded, delta, eps_c1):
                    self._update_c1_slope(rounded, delta)
                    return set(int(i) for i in np.flatnonzero(rounded))
            else:
                if np.all((rounded == 0.0) | (rounded == 1.0)) and self._verify_full(rounded, delta):
                    return set(int(i) for i in np.flatnonzero(rounded))

        # 4. 压缩维度的 HiGHS 0/1 MILP（S4 下仅 ~44 条约束）
        # 如果已观测到 count_1 精确斜率，直接优先按固定斜率求解；否则启用漂移变量 eps_c1。
        fit = LinearConstraint(self._A_proj, delta_proj - self._proj_tol, delta_proj + self._proj_tol)
        constraints = [fit]
        if self._couple_constraint is not None:
            constraints.append(self._couple_constraint)

        first = milp(
            c=self._zero_obj,
            integrality=self._integrality,
            bounds=self._bounds,
            constraints=constraints,
        )
        if not first.success or first.x is None:
            return None

        z = np.rint(first.x[: self.n_windows])
        eps_c1 = float(first.x[-1]) if self._has_c1 else 0.0
        if not np.all((z == 0.0) | (z == 1.0)) or not self._verify_full(z, delta, eps_c1):
            return None

        # 5. 唯一性校核：在目标行（以及非满秩场景）检查是否存在不同解
        if not self.full_rank and self.target_list:
            cut = np.zeros(self._n_vars, dtype=np.float64)
            cut[self.target_list] = 2.0 * z[self.target_list] - 1.0
            diff_target = LinearConstraint(cut, -np.inf, float(z[self.target_list].sum()) - 1.0)
            second = milp(
                c=self._zero_obj,
                integrality=self._integrality,
                bounds=self._bounds,
                constraints=[*constraints, diff_target],
            )
            if second.status != 2:
                return None

        self._update_c1_slope(z, delta)
        return set(int(i) for i in np.flatnonzero(z))


@dataclass
class _ActiveWindow:
    """一个已被首次命中、正在并行定位的窗口状态（HittingSets + BFS-GBS）。"""

    win: int
    r_need: int
    is_target: bool
    is_c1: bool
    cand: set[int]
    confirmed: set[int] = field(default_factory=set)
    hitting_sets: list[set[int]] = field(default_factory=list)

    @property
    def d_rem(self) -> int:
        return self.r_need - len(self.confirmed)

    @property
    def solved(self) -> bool:
        return len(self.confirmed) == self.r_need

    def _normalize(self) -> None:
        """持续传播单位 hitting set、去超集、以及不相交 hitting set 满额剪枝。"""
        changed = True
        while changed:
            changed = False
            self.cand.difference_update(self.confirmed)
            if self.d_rem <= 0:
                self.cand.clear()
                self.hitting_sets.clear()
                return
            if len(self.cand) <= self.d_rem:
                self.confirmed.update(self.cand)
                self.cand.clear()
                self.hitting_sets.clear()
                return

            # 清理 hitting sets：过滤已被 confirmed 命中的，与 cand 求交
            cleaned: list[set[int]] = []
            for hs in self.hitting_sets:
                if hs & self.confirmed:
                    continue
                inter = hs & self.cand
                if not inter:
                    continue
                if len(inter) == 1:
                    u = next(iter(inter))
                    self.confirmed.add(u)
                    self.cand.discard(u)
                    changed = True
                    break
                cleaned.append(inter)
            if changed:
                continue

            # 去掉超集（只保留极小 hitting sets），按大小升序排列
            cleaned.sort(key=lambda s: (len(s), min(s)))
            minimal: list[set[int]] = []
            for hs in cleaned:
                if not any(prev <= hs for prev in minimal):
                    minimal.append(hs)
            self.hitting_sets = minimal

            # 若存在 d_rem 个两两不相交的 hitting sets，则其余候选单元必不含副本
            if len(self.hitting_sets) >= self.d_rem:
                disjoint: list[set[int]] = []
                used: set[int] = set()
                for hs in self.hitting_sets:
                    if hs.isdisjoint(used):
                        disjoint.append(hs)
                        used.update(hs)
                        if len(disjoint) == self.d_rem:
                            break
                if len(disjoint) == self.d_rem and len(used) < len(self.cand):
                    self.cand.intersection_update(used)
                    changed = True

    def on_positive(self, query_set: set[int]) -> None:
        """本窗口在 query_set 中被整组覆盖：所有副本必在 query_set 内。"""
        if self.solved:
            return
        self.cand.intersection_update(query_set)
        for hs in self.hitting_sets:
            hs.intersection_update(query_set)
        self._normalize()

    def on_negative(self, query_set: set[int]) -> None:
        """本窗口未在 query_set 中触发：若 confirmed <= query_set，则 cand - query_set 必含副本。"""
        if self.solved:
            return
        if not self.confirmed <= query_set:
            return
        dropped = self.cand - query_set
        if 0 < len(dropped) < len(self.cand):
            self.hitting_sets.append(dropped)
            self._normalize()

    def remove_external_units(self, units: set[int]) -> None:
        """其他窗口已解出并剥离的单元，从本窗口候选集与 hitting sets 中移除。"""
        if self.solved:
            return
        if not (self.cand & units):
            return
        self.cand.difference_update(units)
        for hs in self.hitting_sets:
            hs.difference_update(units)
        self._normalize()

    def propose_test(
        self,
        must_in: set[int] | None = None,
        must_out: set[int] | None = None,
        max_new_in: int | None = None,
    ) -> tuple[set[int], set[int]] | None:
        """构造下一次测试的 (keep, drop)，支持 FlexPar 约束感知并行打包。

        当给定已占用的 `(must_in, must_out)` 和剩余槽位 `max_new_in` 时：
        - 必须保持 `confirmed` 与 `must_out` 不交；
        - 已落在 `must_out` 中的 `cand` 单元自动并入 `drop`，再从 `cand - must_in` 中补足测试块，
          使多个候选集重叠的活跃窗口也能安全打包进同一次 `s = k` 查询。
        """
        d = self.d_rem
        n = len(self.cand)
        if d <= 0 or n <= d:
            return None

        in_set = must_in if must_in is not None else set()
        out_set = must_out if must_out is not None else set()
        if not self.confirmed.isdisjoint(out_set):
            return None

        forced_drop = self.cand & out_set
        avail_drop_all = self.cand - in_set - forced_drop

        # 目标单窗块长：d == 1 时二分最小 hitting set；d >= 2 时按 BFS-p50 块长收缩自由单元
        if d == 1:
            target_set = self.hitting_sets[0] if self.hitting_sets else self.cand
            prefer_pool = sorted(target_set - in_set - forced_drop)
            target_b = max(1, len(target_set) // 2)
        else:
            covered_by_hs: set[int] = set()
            for hs in self.hitting_sets:
                covered_by_hs.update(hs)
            free_units = self.cand - covered_by_hs
            p50_block = max(1, int(round(n * (1.0 - 0.5 ** (1.0 / d)))))
            p50_block = min(p50_block, max(1, n - d))
            if free_units and len(self.hitting_sets) < d:
                prefer_pool = sorted(free_units - in_set - forced_drop)
                target_b = min(p50_block, max(1, len(free_units)))
            elif self.hitting_sets:
                hs = self.hitting_sets[0]
                prefer_pool = sorted(hs - in_set - forced_drop)
                target_b = max(1, len(hs) // 2)
            else:
                prefer_pool = sorted(avail_drop_all)
                target_b = p50_block

        # FlexPar：允许在剩余槽位不足时适度放大 drop（最多不超过 0.45*n 且留足 d 个），以换取并行打包
        base_keep = self.confirmed | (self.cand - forced_drop)
        extra_needed = 0
        if max_new_in is not None:
            new_if_no_more_drop = len(base_keep - in_set)
            extra_needed = max(0, new_if_no_more_drop - max_new_in)

        desired_total_drop = max(target_b, len(forced_drop) + extra_needed)
        # 限制最大 drop 比例，避免打包一个几乎不可能命中的无效测试（单窗留存率保持较高信息量）
        max_useful_drop = max(target_b, min(n - d, int(math.ceil(0.45 * n)))) if d > 1 else max(1, n - 1)
        if desired_total_drop > max_useful_drop:
            return None

        drop = set(forced_drop)
        need_more = desired_total_drop - len(drop)
        if need_more > 0:
            take = prefer_pool[:need_more]
            drop.update(take)
            need_more -= len(take)
        if need_more > 0:
            rest = sorted(avail_drop_all - drop)
            if len(rest) < need_more:
                return None
            drop.update(rest[:need_more])

        if not drop or len(drop) >= n:
            return None
        keep = self.confirmed | (self.cand - drop)
        if not keep.isdisjoint(out_set) or not drop.isdisjoint(in_set):
            return None
        if max_new_in is not None and len(keep - in_set) > max_new_in:
            return None
        return keep, drop


def _raw_matches_public(raw_out: np.ndarray, public: PublicTaskInfo) -> bool:
    """按与 `EditTask.evaluate` 相同的取整口径核验公开成功标准。"""
    preds = np.rint(raw_out).astype(np.int64)
    t_mask = public.target_mask
    p_mask = ~t_mask
    n_t = int(np.count_nonzero(t_mask))
    n_p = int(np.count_nonzero(p_mask))
    t_acc = float(np.mean(preds[t_mask] == public.desired_output[t_mask])) if n_t > 0 else 1.0
    p_acc = float(np.mean(preds[p_mask] == public.current_output[p_mask])) if n_p > 0 else 1.0
    return bool((t_acc >= public.target_accuracy - 1e-12) and (p_acc >= public.protect_accuracy - 1e-12))


def _should_peel_nontarget(
    n_pool: int,
    k: int,
    r: int,
    n_undiscovered_targets: int,
) -> bool:
    """判断剥离一个已命中的非目标窗口是否划算（带填充并行定位的净成本口径）。"""
    if n_undiscovered_targets <= 0:
        return False
    if r <= 1:
        # r = 1 时单次满额查询就会覆盖大量目标，无需特意剥离非目标
        return False
    if n_pool <= k:
        # 池子已不大于 k：一次全池查询即可命中全部剩余目标，不再剥离非目标
        return False

    # 计算移出 r 个单元对找到全部剩余目标的期望搜索查询减少量
    # E_search(N) ≈ H_{t_rem} * C(N, r) / C(k, r)
    harmonic = sum(1.0 / i for i in range(1, n_undiscovered_targets + 1))
    denom = math.comb(k, r)
    if denom <= 0:
        return False
    wait_now = math.comb(n_pool, r) / denom
    wait_after = math.comb(max(r, n_pool - r), r) / denom if n_pool - r >= k else 1.0
    saved = harmonic * max(0.0, wait_now - wait_after)

    # 带满额填充 + 并行打包的净额外定位成本远低于独立二分成本（日志实测约 0.35 * r * log2(k/r)）
    net_iso_cost = 0.35 * r * math.log2(max(2.0, k / r)) + 1.0
    return saved > net_iso_cost


def run_raw_group_distilled(
    oracle: OracleLike,
    public: PublicTaskInfo,
    rng: np.random.Generator,
    budget: int = 20000,
    *,
    variant: Literal["faithful", "lean"] = "lean",
) -> tuple[tuple[int, ...] | None, str]:
    """运行从 LLM 黑盒工具会话提炼出的分组查询算法。

    参数
    ----
    oracle : OracleLike
        raw 模式黑盒查询预言机（只调用 `oracle.query(Patch(...))` 并读 `oracle.n_queries`）。
    public : PublicTaskInfo
        由 `public_info_from_task` 构造的纯公开信息（不含权重、参考解、E、D）。
    rng : np.random.Generator
        唯一随机源，保证同一种子完全可复现。
    budget : int
        总查询预算上限（含基线查询与最终核验查询，与 `run_raw_group_test` / `run_raw_group_shrink` 一致）。
    variant : {"faithful", "lean"}
        - `"faithful"`：保留 LLM 多数会话开头的全量单单元扫描（`H` 次）；
        - `"lean"`：对 `r >= 2` 跳过已证明对模式窗口无用的开头单单元全扫。
    """
    if variant not in ("faithful", "lean"):
        raise ValueError(f"variant must be 'faithful' or 'lean', got {variant!r}.")

    h = int(public.n_first_layer_units)
    k = min(max(int(public.max_zeroed_units), 0), h)

    model = _build_public_window_model(public)
    decoder = _WindowDecoder(model)

    # 仅由公开信息推算冗余度 r：H = r * U_pat + c1
    has_c1 = model.c1_row is not None
    c1_units_count = 1 if has_c1 else 0
    if model.n_pattern_windows <= 0:
        r = 1
    else:
        r, rem = divmod(h - c1_units_count, model.n_pattern_windows)
        if rem != 0 or r < 1:
            # 兜底：若目标不含 count_1，也可用 k // |target_rows|
            n_tgt_pat = len(model.target_rows - ({model.c1_row} if has_c1 else set()))
            r = max(1, k // max(1, n_tgt_pat))

    init_scan_q = 0
    search_q = 0
    iso_q = 0
    free_hits = 0
    kept_located = 0
    ambiguous = 0

    def make_note(reason: str = "") -> str:
        base = (
            f"variant={variant};r={r};init_scan={init_scan_q};search_q={search_q};"
            f"iso_q={iso_q};free_hits={free_hits};kept_located={kept_located};ambiguous={ambiguous}"
        )
        return f"{base};{reason}" if reason else base

    if oracle.n_queries >= budget:
        return None, make_note("budget_exhausted")

    # 阶段 1：基线空查询 f0（与所有 LLM 会话及现有 GT 保持一致）
    f0 = np.asarray(oracle.query(Patch()), dtype=np.float64).reshape(-1)
    if k == 0 or not model.target_rows:
        if _raw_matches_public(f0, public):
            return (), make_note()
        return None, make_note("verify_failed")

    pool: set[int] = set(range(h))
    pending_targets: set[int] = set(model.target_rows)
    located: set[int] = set()
    seen_windows: set[int] = set()
    selected: set[int] = set()
    active: dict[int, _ActiveWindow] = {}
    # 保存近期查询记录用于新命中窗口的负查询剪枝（只存集合，上限控制内存）
    past_queries: list[tuple[set[int], set[int]]] = []
    max_past_keep = 600

    def query_and_decode(units: tuple[int, ...]) -> set[int] | None:
        nonlocal ambiguous
        if oracle.n_queries >= budget:
            return None
        raw = np.asarray(oracle.query(Patch(zero_units=units)), dtype=np.float64).reshape(-1)
        covered = decoder.decode(f0 - raw)
        if covered is None:
            ambiguous += 1
        return covered

    def retire_solved_windows() -> None:
        """把所有已确认全部副本的活跃窗口移出池子并级联更新其余活跃窗口。"""
        nonlocal kept_located
        while True:
            newly_solved = [w for w, st in active.items() if st.solved]
            if not newly_solved:
                break
            for w in sorted(newly_solved):
                st = active.pop(w)
                found_units = set(st.confirmed)
                pool.difference_update(found_units)
                located.add(w)
                if st.is_target:
                    selected.update(found_units)
                    pending_targets.discard(w)
                elif not st.is_c1:
                    kept_located += 1
                # 级联清理其他活跃窗口中的已剥离单元
                for other in active.values():
                    other.remove_external_units(found_units)

    def ingest_observation(q_set: set[int], covered: set[int], *, is_loc_step: bool) -> None:
        """把单次查询的正/负信息同步灌入所有活跃窗口，并登记新命中的窗口。"""
        nonlocal free_hits
        # 1. 更新已有活跃窗口
        for w, st in active.items():
            if w in covered:
                st.on_positive(q_set)
            else:
                st.on_negative(q_set)
        retire_solved_windows()

        # 2. 处理本次新发现的窗口（尚未定位且尚未活跃）
        unseen_now = [w for w in covered if w not in seen_windows]
        if unseen_now:
            seen_windows.update(unseen_now)
            if is_loc_step:
                free_hits += len(unseen_now)
        new_wins = sorted(w for w in covered if w not in located and w not in active)
        if new_wins:
            for w in new_wins:
                is_c1 = w == model.c1_row
                is_tgt = w in pending_targets
                r_w = 1 if is_c1 else r
                cand0 = set(q_set & pool)
                if not cand0 or len(cand0) < r_w:
                    continue
                if not is_c1 and not is_tgt:
                    undisc = len(pending_targets - set(active.keys()))
                    if not _should_peel_nontarget(len(pool), k, r, undisc):
                        continue
                st = _ActiveWindow(
                    win=w,
                    r_need=r_w,
                    is_target=is_tgt,
                    is_c1=is_c1,
                    cand=cand0,
                )
                # 利用历史负查询为新窗口预剪枝（正命中交集已在历史中若重复命中自动处理）
                for pq_set, pq_cov in past_queries:
                    if st.solved:
                        break
                    if w in pq_cov:
                        st.on_positive(pq_set)
                    else:
                        dropped = st.cand - pq_set
                        # 只吸纳小尺寸负查询 hitting set，避免无意义的大集合膨胀
                        if 0 < len(dropped) <= max(6, r_w + 3):
                            st.on_negative(pq_set)
                st._normalize()
                active[w] = st
            retire_solved_windows()

        # 3. 写入历史查询窗口（FIFO 滚动缓存）
        past_queries.append((q_set, covered))
        if len(past_queries) > max_past_keep:
            del past_queries[: len(past_queries) - max_past_keep]

        # 4. SmartEnd：若所有剩余目标窗口都已进入 active，则放弃所有非目标非 c1 活跃窗口
        if pending_targets and pending_targets <= set(active.keys()):
            for w in list(active):
                if w not in pending_targets and w != model.c1_row:
                    del active[w]

    # 阶段 2（仅 variant="faithful"）：开头全量单单元扫描（复现 34/42 个 LLM 会话的做法）
    if variant == "faithful":
        for u in range(h):
            if oracle.n_queries >= budget:
                return None, make_note("budget_exhausted")
            covered = query_and_decode((u,))
            init_scan_q += 1
            if covered is None:
                continue
            if covered:
                for w in sorted(covered):
                    if w in located:
                        continue
                    is_c1 = w == model.c1_row
                    r_w = 1 if is_c1 else r
                    if r_w == 1:
                        pool.discard(u)
                        located.add(w)
                        seen_windows.add(w)
                        if w in pending_targets:
                            selected.add(u)
                            pending_targets.discard(w)
                        elif not is_c1:
                            kept_located += 1
        # 若单单元扫描已集齐全部目标（例如 r = 1），直接跳去最终核验

    # 阶段 3：主循环——不相交随机块搜索 + 并行满额填充 BFS-GBS 定位
    search_queue: list[tuple[int, ...]] = []
    search_queue_pool_size = -1

    def next_search_sample() -> tuple[int, ...]:
        nonlocal search_queue, search_queue_pool_size
        n_pool = len(pool)
        if n_pool <= k:
            return tuple(sorted(pool))
        if not search_queue or search_queue_pool_size != n_pool:
            ordered_pool = np.array(sorted(pool), dtype=np.int64)
            perm = ordered_pool[rng.permutation(n_pool)].tolist()
            blocks: list[tuple[int, ...]] = []
            for start in range(0, n_pool, k):
                chunk = perm[start : start + k]
                if len(chunk) < k:
                    # 尾块不足 k 时从本轮排列头部补足至满额 k，避免低效小查询
                    need = k - len(chunk)
                    chunk = chunk + perm[:need]
                blocks.append(tuple(sorted(chunk)))
            search_queue = blocks
            search_queue_pool_size = n_pool
        return search_queue.pop(0)

    def build_parallel_padded_query() -> tuple[int, ...]:
        """FlexPar 并行打包 + 满额随机填充：把互不冲突的活跃窗口放进同一次 `s = k` 查询。"""
        undisc_targets = len(pending_targets - set(active.keys()))
        # 排序优先级：count_1 最高；收尾阶段优先目标；其余按候选集大小升序，优先打包更易并行的窗口
        order = sorted(
            active.values(),
            key=lambda st: (
                0 if st.is_c1 else 1,
                0 if (st.is_target and (undisc_targets == 0 or len(pool) <= k + 2 * r)) else 1,
                len(st.cand),
                st.d_rem,
                st.win,
            ),
        )

        must_in: set[int] = set()
        must_out: set[int] = set()
        for st in order:
            rem_slots = k - len(must_in)
            if rem_slots <= 0 and not (st.confirmed <= must_in):
                continue
            prop = st.propose_test(must_in=must_in, must_out=must_out, max_new_in=rem_slots)
            if prop is None:
                continue
            keep_w, drop_w = prop
            if len(must_in | keep_w) <= k:
                must_in |= keep_w
                must_out |= drop_w

        # 兜底：若极少数情况无窗口打包成功，退化为对第一个活跃窗口做单窗测试
        if not must_in and order:
            prop = order[0].propose_test()
            if prop is not None:
                keep_w, drop_w = prop
                must_in = set(sorted(keep_w)[:k])
                must_out = drop_w

        # 满额填充：只要还有未发现的目标窗口（且池里还有可用槽位），就用池内随机未知单元填满至 k
        if undisc_targets > 0 and len(must_in) < k:
            avail = sorted(pool - must_in - must_out)
            need = k - len(must_in)
            if len(avail) <= need:
                must_in.update(avail)
            else:
                chosen_idx = rng.choice(len(avail), size=need, replace=False)
                for idx in chosen_idx:
                    must_in.add(avail[int(idx)])
        return tuple(sorted(must_in))

    while pending_targets and pool and oracle.n_queries < budget:
        # 每次循环先清理不再值得剥离的非目标窗口（例如池子缩到 <= k 后）
        if active:
            undisc_now = len(pending_targets - set(active.keys()))
            if undisc_now == 0:
                for w in list(active):
                    if w not in pending_targets and w != model.c1_row:
                        del active[w]
            elif len(pool) <= k:
                # 池子已不大于 k：若尚有未发现目标，立刻一次全池查询覆盖全部剩余目标
                active_only_nontarget = all(not st.is_target and not st.is_c1 for st in active.values())
                if active_only_nontarget:
                    active.clear()

        if active:
            # 若池子 <= k 且还有未发现目标，优先一次性全池查询把全部目标拉进 active
            if len(pool) <= k and len(pending_targets - set(active.keys())) > 0:
                sample = tuple(sorted(pool))
                is_loc = False
            else:
                sample = build_parallel_padded_query()
                is_loc = True
        else:
            sample = next_search_sample()
            is_loc = False

        if not sample:
            break

        covered = query_and_decode(sample)
        if is_loc:
            iso_q += 1
        else:
            search_q += 1
        if covered is None:
            continue
        ingest_observation(set(sample), covered, is_loc_step=is_loc)

    # 阶段 4：最终核验查询（与现有 GT 的计法完全对齐：计入 oracle.n_queries 且不超过 budget）
    if pending_targets:
        reason = "budget_exhausted" if oracle.n_queries >= budget else "search_space_exhausted"
        return None, make_note(reason)
    if len(selected) > k:
        return None, make_note("patch_exceeds_limit")
    if oracle.n_queries >= budget:
        return None, make_note("budget_exhausted")

    patch = Patch(zero_units=tuple(sorted(selected)))
    raw = np.asarray(oracle.query(patch), dtype=np.float64).reshape(-1)
    if _raw_matches_public(raw, public):
        return patch.zero_units, make_note()
    return None, make_note("verify_failed")
