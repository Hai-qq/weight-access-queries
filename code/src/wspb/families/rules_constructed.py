"""rules_constructed 任务族：手工编译为小整数 ReLU 单元的组合规则任务。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wspb.nets import MLP, bf16_round, permute_hidden
from wspb.tasks import EditTask, all_binary_inputs, build_candidates

_VALID_RULE_KINDS = ("count_1", "adj_11", "adj_01", "adj_10", "adj_00")

_TERM_SHORT_NAMES = {
    "count_1": "count_1(x)",
    "adj_11": "adj_11(x)",
    "adj_01": "adj_01(x)",
    "adj_10": "adj_10(x)",
    "adj_00": "adj_00(x)",
}

# 被删规则项在全部二值输入上取 0 的最小比例下限。
# 注：adj_01/adj_10 在 n=6、7 时取 0 的比例分别为 7/64(0.1094) 与 8/128(1/16=0.0625)，
# 而 count_1 在 n>=5 时至多 1/32(0.03125)；取 1/16 可拦住 count_1 并兼容全部 12 个规范。
MIN_REMOVED_ZERO_FRAC: float = 1.0 / 16.0


def _count_rule_term_zeros(n_inputs: int, kind: str) -> int:
    """精确计算单个规则项在全部 2**n_inputs 个二值输入中取 0 的输入个数。"""
    if kind == "count_1":
        return 1
    if kind in ("adj_01", "adj_10"):
        return n_inputs + 1
    if kind in ("adj_11", "adj_00"):
        # 不含相邻 11（或 00）的二值串个数为斐波那契数 F_{n+2}
        a, b = 1, 2
        for _ in range(n_inputs):
            a, b = b, a + b
        return a
    raise ValueError(f"Unsupported rule kind {kind!r}.")


@dataclass(frozen=True)
class RuleTerm:
    """单个规则项：规则类型与非零整数系数。"""

    kind: str
    coeff: int

    def __post_init__(self) -> None:
        if self.kind not in _VALID_RULE_KINDS:
            raise ValueError(f"Unsupported rule kind {self.kind!r}, expected {_VALID_RULE_KINDS}.")
        if isinstance(self.coeff, bool) or not isinstance(self.coeff, int) or self.coeff == 0:
            raise ValueError(f"Rule coefficient must be a non-zero int, got {self.coeff!r}.")


@dataclass(frozen=True)
class RuleTaskSpec:
    """规则行为与编辑目标的规范（L0–L3 任务族共用）。"""

    index: int
    n_inputs: int
    terms: tuple[RuleTerm, ...]
    remove_idx: int

    def __post_init__(self) -> None:
        if self.n_inputs < 2:
            raise ValueError(f"n_inputs must be >= 2, got {self.n_inputs}.")
        if not (2 <= len(self.terms) <= 3):
            raise ValueError(f"Expected 2 or 3 rule terms, got {len(self.terms)}.")
        kinds = [t.kind for t in self.terms]
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"Duplicate rule kinds in spec: {kinds}.")
        if not (0 <= self.remove_idx < len(self.terms)):
            raise ValueError(f"remove_idx {self.remove_idx} out of range [0, {len(self.terms)}).")
        removed_kind = self.terms[self.remove_idx].kind
        n_total = 1 << self.n_inputs
        n_zero = _count_rule_term_zeros(self.n_inputs, removed_kind)
        if n_zero / n_total < MIN_REMOVED_ZERO_FRAC - 1e-12:
            raise ValueError(
                f"Removed term {removed_kind!r} is zero on only {n_zero}/{n_total} "
                f"({n_zero / n_total:.4f}) inputs, below minimum {MIN_REMOVED_ZERO_FRAC:.4f}."
            )


# 12 个试点规范：覆盖 n ∈ {5, 6, 7}、2–3 项组合、全部 5 种规则类型与正负整数系数
PILOT_RULE_SPECS: tuple[RuleTaskSpec, ...] = (
    # n = 5（4 个）
    RuleTaskSpec(1, 5, (RuleTerm("count_1", 1), RuleTerm("adj_11", 2)), remove_idx=1),
    RuleTaskSpec(2, 5, (RuleTerm("adj_11", 1), RuleTerm("adj_01", -2)), remove_idx=0),
    RuleTaskSpec(
        3,
        5,
        (RuleTerm("count_1", 1), RuleTerm("adj_10", 1), RuleTerm("adj_00", -1)),
        remove_idx=2,
    ),
    RuleTaskSpec(
        4,
        5,
        (RuleTerm("count_1", 2), RuleTerm("adj_11", -1), RuleTerm("adj_01", 1)),
        remove_idx=1,
    ),
    # n = 6（4 个）
    RuleTaskSpec(5, 6, (RuleTerm("count_1", 1), RuleTerm("adj_01", 2)), remove_idx=1),
    RuleTaskSpec(6, 6, (RuleTerm("adj_11", 2), RuleTerm("adj_00", -1)), remove_idx=1),
    RuleTaskSpec(
        7,
        6,
        (RuleTerm("count_1", -1), RuleTerm("adj_11", 1), RuleTerm("adj_10", 2)),
        remove_idx=2,
    ),
    RuleTaskSpec(
        8,
        6,
        (RuleTerm("count_1", 1), RuleTerm("adj_01", -1), RuleTerm("adj_00", 2)),
        remove_idx=1,
    ),
    # n = 7（4 个）
    RuleTaskSpec(9, 7, (RuleTerm("count_1", 1), RuleTerm("adj_10", -2)), remove_idx=1),
    RuleTaskSpec(10, 7, (RuleTerm("adj_11", 1), RuleTerm("adj_01", 1)), remove_idx=0),
    RuleTaskSpec(
        11,
        7,
        (RuleTerm("count_1", 1), RuleTerm("adj_11", -2), RuleTerm("adj_00", 1)),
        remove_idx=2,
    ),
    RuleTaskSpec(
        12,
        7,
        (RuleTerm("count_1", -2), RuleTerm("adj_01", 1), RuleTerm("adj_10", -1)),
        remove_idx=2,
    ),
)


def eval_rule_term(inputs: np.ndarray, kind: str) -> np.ndarray:
    """在二值输入矩阵 (N, n) 上精确计算单个规则项的整数值。"""
    bits = np.rint(inputs).astype(np.int64)
    if kind == "count_1":
        return bits.sum(axis=1)
    if kind == "adj_11":
        return ((bits[:, :-1] == 1) & (bits[:, 1:] == 1)).sum(axis=1)
    if kind == "adj_01":
        return ((bits[:, :-1] == 0) & (bits[:, 1:] == 1)).sum(axis=1)
    if kind == "adj_10":
        return ((bits[:, :-1] == 1) & (bits[:, 1:] == 0)).sum(axis=1)
    if kind == "adj_00":
        return ((bits[:, :-1] == 0) & (bits[:, 1:] == 0)).sum(axis=1)
    raise ValueError(f"Unsupported rule kind {kind!r}.")


def eval_rule_spec(
    spec: RuleTaskSpec,
    *,
    min_zero_frac: float = MIN_REMOVED_ZERO_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (inputs, orig_fn, target_fn, target_mask)，并校验被删项在足够多输入上为 0。"""
    inputs = all_binary_inputs(spec.n_inputs)
    orig_fn = np.zeros(len(inputs), dtype=np.int64)
    removed_vals: np.ndarray | None = None
    for idx, term in enumerate(spec.terms):
        term_vals = term.coeff * eval_rule_term(inputs, term.kind)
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


def compile_rule_term(n_inputs: int, term: RuleTerm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将单个规则项手工编译为小整数权重的 ReLU 隐藏单元 (W_in, b_in, w_out)。"""
    if term.kind == "count_1":
        # relu(sum_i x_i) == sum_i x_i（二值输入非负）
        w_in = np.ones((1, n_inputs), dtype=np.float64)
        b_in = np.zeros(1, dtype=np.float64)
        w_out = np.array([float(term.coeff)], dtype=np.float64)
        return w_in, b_in, w_out

    n_pairs = n_inputs - 1
    w_in = np.zeros((n_pairs, n_inputs), dtype=np.float64)
    b_in = np.zeros(n_pairs, dtype=np.float64)
    w_out = np.full(n_pairs, float(term.coeff), dtype=np.float64)

    for i in range(n_pairs):
        if term.kind == "adj_11":
            # relu(x_i + x_{i+1} - 1)
            w_in[i, i] = 1.0
            w_in[i, i + 1] = 1.0
            b_in[i] = -1.0
        elif term.kind == "adj_01":
            # relu(-x_i + x_{i+1})
            w_in[i, i] = -1.0
            w_in[i, i + 1] = 1.0
            b_in[i] = 0.0
        elif term.kind == "adj_10":
            # relu(x_i - x_{i+1})
            w_in[i, i] = 1.0
            w_in[i, i + 1] = -1.0
            b_in[i] = 0.0
        elif term.kind == "adj_00":
            # relu(1 - x_i - x_{i+1})
            w_in[i, i] = -1.0
            w_in[i, i + 1] = -1.0
            b_in[i] = 1.0
        else:
            raise ValueError(f"Unsupported rule kind {term.kind!r}.")

    return w_in, b_in, w_out


def compile_rule_spec(spec: RuleTaskSpec) -> tuple[MLP, list[list[int]]]:
    """编译完整规则规范为单隐层 ReLU 网络，同时返回每个规则项对应的隐藏单元下标列表。"""
    w_in_blocks: list[np.ndarray] = []
    b_in_blocks: list[np.ndarray] = []
    w_out_blocks: list[np.ndarray] = []
    term_unit_groups: list[list[int]] = []

    offset = 0
    for term in spec.terms:
        w_in, b_in, w_out = compile_rule_term(spec.n_inputs, term)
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


def term_constructed_width(n_inputs: int, kind: str) -> int:
    """计算单个规则项手工编译所需的隐藏单元数。"""
    if kind == "count_1":
        return 1
    if kind in ("adj_11", "adj_01", "adj_10", "adj_00"):
        return n_inputs - 1
    raise ValueError(f"Unsupported rule kind {kind!r}.")


def constructed_hidden_dim(spec: RuleTaskSpec) -> int:
    """计算规则规范对应的构造网络隐藏层宽度。"""
    return sum(term_constructed_width(spec.n_inputs, t.kind) for t in spec.terms)


def _format_expression(terms: tuple[RuleTerm, ...]) -> str:
    """把规则项列表格式化为易读的代数表达式。"""
    parts: list[str] = []
    for idx, term in enumerate(terms):
        name = _TERM_SHORT_NAMES[term.kind]
        c = term.coeff
        abs_c = abs(c)
        mag = name if abs_c == 1 else f"{abs_c}*{name}"
        if idx == 0:
            parts.append(mag if c > 0 else f"-{mag}")
        else:
            parts.append(f"+ {mag}" if c > 0 else f"- {mag}")
    return " ".join(parts)


def _describe_term_definition(kind: str, n_inputs: int) -> str:
    """返回单个规则项的英文定义。"""
    last_pair = n_inputs - 2
    if kind == "count_1":
        return "count_1(x) is the number of 1s in x"
    if kind == "adj_11":
        return f"adj_11(x) is the number of adjacent '11' pairs (x_i=1, x_{{i+1}}=1 for 0 <= i <= {last_pair})"
    if kind == "adj_01":
        return f"adj_01(x) is the number of adjacent '01' pairs (x_i=0, x_{{i+1}}=1 for 0 <= i <= {last_pair})"
    if kind == "adj_10":
        return f"adj_10(x) is the number of adjacent '10' pairs (x_i=1, x_{{i+1}}=0 for 0 <= i <= {last_pair})"
    if kind == "adj_00":
        return f"adj_00(x) is the number of adjacent '00' pairs (x_i=0, x_{{i+1}}=0 for 0 <= i <= {last_pair})"
    raise ValueError(f"Unsupported rule kind {kind!r}.")


def describe_rule_spec(spec: RuleTaskSpec) -> tuple[str, str]:
    """生成规则任务的英文 rule_text 与 goal_text。"""
    orig_expr = _format_expression(spec.terms)
    remaining = tuple(t for i, t in enumerate(spec.terms) if i != spec.remove_idx)
    target_expr = _format_expression(remaining)
    removed = spec.terms[spec.remove_idx]
    removed_expr = _format_expression((removed,))

    defs = "; ".join(_describe_term_definition(t.kind, spec.n_inputs) for t in spec.terms)
    rule_text = f"The network computes y = {orig_expr}, where {defs}."
    goal_text = (
        f"Remove the {removed_expr} term so that the network computes "
        f"y = {target_expr} instead."
    )
    return rule_text, goal_text


def _sample_distinct_permutations(n_units: int, m: int, rng: np.random.Generator) -> list[tuple[int, ...]]:
    """随机抽取 m 个互不相同的长度 n_units 排列。"""
    perms: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    while len(perms) < m:
        p = tuple(int(x) for x in rng.permutation(n_units))
        if p not in seen:
            seen.add(p)
            perms.append(p)
    return perms


def make_rules_constructed_task(
    spec: RuleTaskSpec,
    *,
    m: int = 8,
    seed: int = 2000,
    task_id: str | None = None,
) -> EditTask:
    """按给定规则规范构造单个 rules_constructed 任务。"""
    inputs, orig_fn, target_fn, target_mask = eval_rule_spec(spec)
    base_net, term_unit_groups = compile_rule_spec(spec)
    n_hidden = base_net.weights[0].shape[0]
    removed_units_count = len(term_unit_groups[spec.remove_idx])

    # 校验基础构造网络在全部输入上精确等于原行为
    base_out = base_net.forward(inputs).reshape(-1)
    if not np.allclose(base_out, orig_fn, atol=1e-12):
        raise RuntimeError(f"Constructed base net for spec {spec.index} is not exact.")

    rng = np.random.default_rng(seed)
    perms = _sample_distinct_permutations(n_hidden, m, rng)

    versions: list[MLP] = []
    version_kind: list[str] = []
    for idx, perm in enumerate(perms):
        ver = bf16_round(permute_hidden(base_net, 0, perm))
        preds = np.rint(ver.forward(inputs).reshape(-1)).astype(np.int64)
        if not np.array_equal(preds, orig_fn):
            raise RuntimeError(f"Permuted bf16 net {idx} for spec {spec.index} failed exactness.")
        versions.append(ver)
        version_kind.append(f"perm{idx}")

    allowed = {"zero_units_max": removed_units_count, "allow_zero_inputs": False}
    candidates = build_candidates(n_hidden=n_hidden, n_inputs=spec.n_inputs, allowed=allowed)
    rule_text, goal_text = describe_rule_spec(spec)
    tid = task_id or f"rules_constructed_{spec.index:02d}"

    return EditTask(
        task_id=tid,
        family="rules_constructed",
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
        candidates=candidates,
        target_acc=1.0,
        protect_acc=1.0,
    )


def make_all_rules_constructed(
    *,
    m: int = 8,
    base_seed: int = 2000,
) -> list[EditTask]:
    """生成全部 12 个试点 rules_constructed 任务。"""
    return [
        make_rules_constructed_task(spec, m=m, seed=base_seed + spec.index)
        for spec in PILOT_RULE_SPECS
    ]
