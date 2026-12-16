"""13 种二值串模式规则项：精确求值、统一 ReLU 检测器编译与英文自然语言定义。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wspb.nets import MLP
from wspb.tasks import all_binary_inputs

# 12 种长度 2 或长度 3 的相邻/重叠模式及其比特串表示
PATTERN_BITS: dict[str, str] = {
    "adj_11": "11",
    "adj_01": "01",
    "adj_10": "10",
    "adj_00": "00",
    "pat_000": "000",
    "pat_001": "001",
    "pat_010": "010",
    "pat_011": "011",
    "pat_100": "100",
    "pat_101": "101",
    "pat_110": "110",
    "pat_111": "111",
}

PATTERN_KINDS: tuple[str, ...] = tuple(PATTERN_BITS.keys())
ALL_RULE_KINDS: tuple[str, ...] = ("count_1",) + PATTERN_KINDS

# 难度扫描中被删项在全部二值输入上取 0 的最小比例要求（1/8）
MIN_PATTERN_ZERO_FRAC: float = 1.0 / 8.0


def validate_rule_kind(kind: str) -> None:
    """校验规则项名称是否属于 13 种支持的类型。"""
    if kind not in ALL_RULE_KINDS:
        raise ValueError(f"Unsupported rule kind {kind!r}, expected one of {ALL_RULE_KINDS}.")


def pattern_bits(kind: str) -> str:
    """返回模式类规则项对应的比特串（如 'adj_01' -> '01'，'pat_101' -> '101'）。"""
    if kind not in PATTERN_BITS:
        raise ValueError(f"Rule kind {kind!r} is not a positional bit pattern.")
    return PATTERN_BITS[kind]


def pattern_term_width(n_inputs: int, kind: str) -> int:
    """计算单个规则项手工编译所需的 ReLU 隐藏单元数。"""
    validate_rule_kind(kind)
    if kind == "count_1":
        if n_inputs < 1:
            raise ValueError(f"n_inputs must be >= 1, got {n_inputs}.")
        return 1
    pat = PATTERN_BITS[kind]
    pat_len = len(pat)
    if n_inputs < pat_len:
        raise ValueError(f"n_inputs={n_inputs} is smaller than pattern length {pat_len} for {kind!r}.")
    return n_inputs - pat_len + 1


def count_pattern_term_zeros(n_inputs: int, kind: str) -> int:
    """用有限状态自动机 DP 精确计算全部 2**n_inputs 个二值输入中该项取 0 的输入个数。"""
    validate_rule_kind(kind)
    if kind == "count_1":
        if n_inputs < 1:
            raise ValueError(f"n_inputs must be >= 1, got {n_inputs}.")
        return 1

    pat = PATTERN_BITS[kind]
    pat_len = len(pat)
    if n_inputs < pat_len:
        raise ValueError(f"n_inputs={n_inputs} is smaller than pattern length {pat_len} for {kind!r}.")

    bits = tuple(int(c) for c in pat)
    if pat_len == 2:
        # 状态为上一个比特（0 或 1），禁止转移 bits[0] -> bits[1]
        dp = [1, 1]
        for _ in range(n_inputs - 1):
            ndp = [0, 0]
            for prev in (0, 1):
                for nxt in (0, 1):
                    if prev == bits[0] and nxt == bits[1]:
                        continue
                    ndp[nxt] += dp[prev]
            dp = ndp
        return sum(dp)

    if pat_len == 3:
        # 状态为前两个比特 (b0, b1) 编码成 0..3，禁止 (bits[0], bits[1]) 接 bits[2]
        dp = [1, 1, 1, 1]
        for _ in range(n_inputs - 2):
            ndp = [0, 0, 0, 0]
            for state in range(4):
                b0 = (state >> 1) & 1
                b1 = state & 1
                for b2 in (0, 1):
                    if b0 == bits[0] and b1 == bits[1] and b2 == bits[2]:
                        continue
                    ndp[(b1 << 1) | b2] += dp[state]
            dp = ndp
        return sum(dp)

    raise ValueError(f"Unsupported pattern length {pat_len} for {kind!r}.")


def pattern_term_zero_frac(n_inputs: int, kind: str) -> float:
    """计算规则项在全部 2**n_inputs 个二值输入上取 0 的精确比例。"""
    return count_pattern_term_zeros(n_inputs, kind) / (1 << n_inputs)


def is_removable_pattern_kind(
    n_inputs: int,
    kind: str,
    *,
    min_zero_frac: float = MIN_PATTERN_ZERO_FRAC,
) -> bool:
    """判断该规则项是否可作为被删项（非 count_1 且在 >= min_zero_frac 输入上为 0）。"""
    validate_rule_kind(kind)
    if kind == "count_1":
        return False
    return pattern_term_zero_frac(n_inputs, kind) >= min_zero_frac - 1e-12


@dataclass(frozen=True)
class PatternTerm:
    """单个模式规则项：规则类型（13 种之一）与非零整数系数。"""

    kind: str
    coeff: int

    def __post_init__(self) -> None:
        validate_rule_kind(self.kind)
        if isinstance(self.coeff, bool) or not isinstance(self.coeff, int) or self.coeff == 0:
            raise ValueError(f"Rule coefficient must be a non-zero int, got {self.coeff!r}.")


@dataclass(frozen=True)
class PatternTaskSpec:
    """难度扫描规则任务的规范（支持 13 种规则项与任意项数 T >= 2）。"""

    index: int
    n_inputs: int
    terms: tuple[PatternTerm, ...]
    remove_idx: int

    def __post_init__(self) -> None:
        if len(self.terms) < 2:
            raise ValueError(f"Expected at least 2 rule terms, got {len(self.terms)}.")
        min_n = max(len(PATTERN_BITS[t.kind]) if t.kind in PATTERN_BITS else 1 for t in self.terms)
        if self.n_inputs < max(2, min_n):
            raise ValueError(f"n_inputs={self.n_inputs} is too small for terms {self.terms}.")
        kinds = [t.kind for t in self.terms]
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"Duplicate rule kinds in spec: {kinds}.")
        if not (0 <= self.remove_idx < len(self.terms)):
            raise ValueError(f"remove_idx {self.remove_idx} out of range [0, {len(self.terms)}).")
        removed_kind = self.terms[self.remove_idx].kind
        if not is_removable_pattern_kind(self.n_inputs, removed_kind):
            n_total = 1 << self.n_inputs
            n_zero = count_pattern_term_zeros(self.n_inputs, removed_kind)
            raise ValueError(
                f"Removed term {removed_kind!r} is not eligible "
                f"(zero on {n_zero}/{n_total} = {n_zero / n_total:.4f} inputs, "
                f"requires non-count_1 and >= {MIN_PATTERN_ZERO_FRAC:.4f})."
            )


def eval_pattern_term(inputs: np.ndarray, kind: str) -> np.ndarray:
    """在二值输入矩阵 (N, n) 上精确计算 13 种规则项之一的整数值（窗口可重叠）。"""
    validate_rule_kind(kind)
    bits = np.rint(inputs).astype(np.int64)
    if bits.ndim != 2:
        raise ValueError(f"inputs must be 2D (N, n), got shape {bits.shape}.")
    n_inputs = bits.shape[1]

    if kind == "count_1":
        return bits.sum(axis=1, dtype=np.int64)

    pat = PATTERN_BITS[kind]
    pat_len = len(pat)
    if n_inputs < pat_len:
        raise ValueError(f"n_inputs={n_inputs} < pattern length {pat_len} for {kind!r}.")

    n_windows = n_inputs - pat_len + 1
    match = np.ones((bits.shape[0], n_windows), dtype=bool)
    for offset, ch in enumerate(pat):
        target_bit = 1 if ch == "1" else 0
        match &= bits[:, offset : offset + n_windows] == target_bit
    return match.sum(axis=1, dtype=np.int64)


def eval_pattern_spec(
    spec: PatternTaskSpec,
    *,
    min_zero_frac: float = MIN_PATTERN_ZERO_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """计算规范对应的 (inputs, orig_fn, target_fn, target_mask)，并复核被删项零点比例。"""
    inputs = all_binary_inputs(spec.n_inputs)
    orig_fn = np.zeros(len(inputs), dtype=np.int64)
    removed_vals: np.ndarray | None = None
    for idx, term in enumerate(spec.terms):
        term_vals = term.coeff * eval_pattern_term(inputs, term.kind)
        orig_fn = orig_fn + term_vals
        if idx == spec.remove_idx:
            removed_vals = term_vals
    assert removed_vals is not None

    n_zero = int(np.sum(removed_vals == 0))
    if n_zero / len(inputs) < min_zero_frac - 1e-12:
        raise ValueError(
            f"Removed term {spec.terms[spec.remove_idx].kind!r} is zero on only "
            f"{n_zero}/{len(inputs)} ({n_zero / len(inputs):.4f}) inputs, "
            f"below minimum {min_zero_frac:.4f}."
        )

    target_fn = orig_fn - removed_vals
    target_mask = target_fn != orig_fn
    return inputs, orig_fn, target_fn, target_mask


def compile_pattern_detector(n_inputs: int, pattern: str, pos: int) -> tuple[np.ndarray, float]:
    """编译单个位置模式检测器：relu(Σ s_j * x_{pos+j} - #ones(p) + 1)。

    其中 p_j == '1' 时 s_j = +1，p_j == '0' 时 s_j = -1；匹配时输出 1，否则输出 0。
    返回 (w_in_row, b_in_scalar)。
    """
    if not pattern or any(ch not in ("0", "1") for ch in pattern):
        raise ValueError(f"pattern must be a non-empty binary string, got {pattern!r}.")
    pat_len = len(pattern)
    if not (0 <= pos <= n_inputs - pat_len):
        raise ValueError(
            f"pos={pos} out of range [0, {n_inputs - pat_len}] for n_inputs={n_inputs}, pattern={pattern!r}."
        )

    w_in = np.zeros(n_inputs, dtype=np.float64)
    n_ones = 0
    for j, ch in enumerate(pattern):
        if ch == "1":
            w_in[pos + j] = 1.0
            n_ones += 1
        else:
            w_in[pos + j] = -1.0
    b_in = float(-n_ones + 1)
    return w_in, b_in


def compile_pattern_term(
    n_inputs: int,
    term: PatternTerm,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将单个规则项编译为小整数权重的 ReLU 隐藏单元 (W_in, b_in, w_out)。"""
    if term.kind == "count_1":
        # 二值输入非负，relu(sum_i x_i) == sum_i x_i
        w_in = np.ones((1, n_inputs), dtype=np.float64)
        b_in = np.zeros(1, dtype=np.float64)
        w_out = np.array([float(term.coeff)], dtype=np.float64)
        return w_in, b_in, w_out

    pat = PATTERN_BITS[term.kind]
    n_pos = n_inputs - len(pat) + 1
    if n_pos <= 0:
        raise ValueError(f"n_inputs={n_inputs} is smaller than pattern {pat!r}.")

    w_in = np.zeros((n_pos, n_inputs), dtype=np.float64)
    b_in = np.zeros(n_pos, dtype=np.float64)
    w_out = np.full(n_pos, float(term.coeff), dtype=np.float64)
    for pos in range(n_pos):
        w_row, b_val = compile_pattern_detector(n_inputs, pat, pos)
        w_in[pos] = w_row
        b_in[pos] = b_val
    return w_in, b_in, w_out


def compile_pattern_spec(spec: PatternTaskSpec) -> tuple[MLP, list[list[int]]]:
    """将完整模式规范编译为单隐层 ReLU 网络，并返回每个规则项对应的隐藏单元下标列表。"""
    w_in_blocks: list[np.ndarray] = []
    b_in_blocks: list[np.ndarray] = []
    w_out_blocks: list[np.ndarray] = []
    term_unit_groups: list[list[int]] = []

    offset = 0
    for term in spec.terms:
        w_in, b_in, w_out = compile_pattern_term(spec.n_inputs, term)
        n_u = w_in.shape[0]
        w_in_blocks.append(w_in)
        b_in_blocks.append(b_in)
        w_out_blocks.append(w_out)
        term_unit_groups.append(list(range(offset, offset + n_u)))
        offset += n_u

    w0 = np.vstack(w_in_blocks)
    b0 = np.concatenate(b_in_blocks)
    w1 = np.concatenate(w_out_blocks)[None, :]
    b1 = np.zeros(1, dtype=np.float64)
    net = MLP(weights=[w0, w1], biases=[b0, b1], act="relu")
    return net, term_unit_groups


def constructed_pattern_hidden_dim(spec: PatternTaskSpec) -> int:
    """计算模式规范对应的构造网络隐藏层宽度（不含诱饵）。"""
    return sum(pattern_term_width(spec.n_inputs, t.kind) for t in spec.terms)


def format_pattern_expression(terms: tuple[PatternTerm, ...]) -> str:
    """将规则项元组格式化为线性代数表达式（如 '2*pat_010(x) - adj_11(x)'）。"""
    parts: list[str] = []
    for idx, term in enumerate(terms):
        name = f"{term.kind}(x)"
        c = term.coeff
        abs_c = abs(c)
        mag = name if abs_c == 1 else f"{abs_c}*{name}"
        if idx == 0:
            parts.append(mag if c > 0 else f"-{mag}")
        else:
            parts.append(f"+ {mag}" if c > 0 else f"- {mag}")
    return " ".join(parts)


def describe_pattern_term(kind: str, n_inputs: int) -> str:
    """返回单个规则项的中性英文定义文字。"""
    validate_rule_kind(kind)
    if kind == "count_1":
        return "count_1(x) is the number of 1s in x"
    pat = PATTERN_BITS[kind]
    if len(pat) == 2:
        last_pos = n_inputs - 2
        return (
            f"{kind}(x) is the number of adjacent '{pat}' pairs "
            f"(x_i={pat[0]}, x_{{i+1}}={pat[1]} for 0 <= i <= {last_pos})"
        )
    if len(pat) == 3:
        last_pos = n_inputs - 3
        return (
            f"{kind}(x) is the number of overlapping '{pat}' substrings "
            f"(x_i={pat[0]}, x_{{i+1}}={pat[1]}, x_{{i+2}}={pat[2]} for 0 <= i <= {last_pos})"
        )
    raise ValueError(f"Unsupported pattern length for {kind!r}.")


def describe_pattern_spec(spec: PatternTaskSpec) -> tuple[str, str]:
    """生成模式任务的英文 rule_text 与 goal_text。"""
    orig_expr = format_pattern_expression(spec.terms)
    remaining = tuple(t for i, t in enumerate(spec.terms) if i != spec.remove_idx)
    target_expr = format_pattern_expression(remaining)
    removed = spec.terms[spec.remove_idx]
    removed_expr = format_pattern_expression((removed,))

    defs = "; ".join(describe_pattern_term(t.kind, spec.n_inputs) for t in spec.terms)
    rule_text = f"The network computes y = {orig_expr}, where {defs}."
    goal_text = (
        f"Remove the {removed_expr} term so that the network computes "
        f"y = {target_expr} instead."
    )
    return rule_text, goal_text
