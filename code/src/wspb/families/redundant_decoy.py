"""两层冗余族中诱饵窗口的构造、规则与消融效应（DESIGN.md 5.9）。"""

from __future__ import annotations

import numpy as np

from wspb.families.patterns import (
    PATTERN_BITS,
    PatternTaskSpec,
    describe_pattern_term,
    format_pattern_expression,
)
from wspb.nets import MLP

DECOY_SCALES = ("S2", "S3")
DECOY_REDUNDANCIES = (1, 2)


class DecoyWindows:
    """按被删窗口顺序记录匹配，以及整组消融诱饵后失去的输出。"""

    def __init__(self, spec: PatternTaskSpec, removed_effects: np.ndarray) -> None:
        removed = spec.terms[spec.remove_idx]
        self.pattern = PATTERN_BITS[removed.kind]
        self.name = f"any_{self.pattern}"
        self.coeff = removed.coeff
        self.matches = removed_effects != 0
        self.full_effect = self.coeff * self.matches.any(axis=0)

    def loss(self, covered: np.ndarray) -> np.ndarray:
        """covered 的每行标记一套整组清零的诱饵窗口。"""
        # 布尔矩阵乘法对剩余窗口的匹配做「或」，保留窗口有任意一个匹配就不损失。
        remaining_matches = (~covered) @ self.matches
        return self.full_effect - self.coeff * remaining_matches

    def describe(self, spec: PatternTaskSpec) -> tuple[str, str]:
        magnitude = f"{abs(self.coeff)}*" if abs(self.coeff) != 1 else ""
        decoy_expr = f" {'+' if self.coeff > 0 else '-'} {magnitude}{self.name}(x)"
        original = format_pattern_expression(spec.terms) + decoy_expr
        retained = tuple(term for i, term in enumerate(spec.terms) if i != spec.remove_idx)
        target = format_pattern_expression(retained) + decoy_expr
        removed = format_pattern_expression((spec.terms[spec.remove_idx],))
        definitions = "; ".join(describe_pattern_term(term.kind, spec.n_inputs) for term in spec.terms)
        rule = (
            f"The network computes y = {original}, where {definitions}; "
            f"{self.name}(x) is 1 if x contains at least one '{self.pattern}' substring and 0 otherwise."
        )
        goal = f"Remove the {removed} term so that the network computes y = {target} instead."
        return rule, goal


def add_decoy_groups(
    net: MLP, removed_groups: list[tuple[int, ...]], coeff: int,
) -> tuple[MLP, list[tuple[int, ...]]]:
    """复制被删检测器，并把所有诱饵连到同一对饱和单元。"""
    w1, w2, w3 = net.weights
    b1, b2, b3 = net.biases
    source_units = [unit for group in removed_groups for unit in group]
    h, _ = net.hidden_dims
    decoy_groups = []
    start = h
    for group in removed_groups:
        stop = start + len(group)
        decoy_groups.append(tuple(range(start, stop)))
        start = stop
    expanded_w2 = np.pad(w2, ((0, 2), (0, len(source_units))))
    expanded_w2[-2:, h:] = 2
    return MLP(
        [np.vstack([w1, w1[source_units]]), expanded_w2, np.hstack([w3, [[coeff, -coeff]]])],
        [np.concatenate([b1, b1[source_units]]), np.append(b2, [0, -1]), b3],
    ), decoy_groups
