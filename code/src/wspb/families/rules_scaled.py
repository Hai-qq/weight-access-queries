"""rules_scaled 任务族（L1）：对构造网络逐单元正缩放并随机排列的等价版本。"""

from __future__ import annotations

import numpy as np

from wspb.families.rules_constructed import (
    PILOT_RULE_SPECS,
    RuleTaskSpec,
    _sample_distinct_permutations,
    compile_rule_spec,
    describe_rule_spec,
    eval_rule_spec,
)
from wspb.nets import MLP, bf16_round, permute_hidden, scale_unit
from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask, build_candidates

SCALE_MIN: float = 0.25
SCALE_MAX: float = 4.0


def make_rules_scaled_task(
    spec: RuleTaskSpec,
    *,
    m: int = 8,
    seed: int = 3000,
    task_id: str | None = None,
) -> EditTask:
    """按给定规则规范生成 L1（rules_scaled）任务：每版本独立逐单元对数均匀缩放、排列并 bf16 舍入。"""
    inputs, orig_fn, target_fn, target_mask = eval_rule_spec(spec)
    base_net, term_unit_groups = compile_rule_spec(spec)
    n_hidden = base_net.weights[0].shape[0]
    removed_old_units = set(term_unit_groups[spec.remove_idx])
    removed_units_count = len(removed_old_units)

    rng = np.random.default_rng(seed)
    perms = _sample_distinct_permutations(n_hidden, m, rng)
    log_lo = float(np.log(SCALE_MIN))
    log_hi = float(np.log(SCALE_MAX))

    versions: list[MLP] = []
    version_kind: list[str] = []
    for idx, perm in enumerate(perms):
        removed_new_units = tuple(j for j, old_u in enumerate(perm) if old_u in removed_old_units)
        ver: MLP | None = None
        for _attempt in range(64):
            scales = np.exp(rng.uniform(log_lo, log_hi, size=n_hidden))
            scaled = base_net.copy()
            for u, c in enumerate(scales):
                scaled = scale_unit(scaled, 0, u, float(c))
            candidate = bf16_round(permute_hidden(scaled, 0, perm))

            # 收下前校验整网及清零被删项后在全部输入上均精确匹配
            full_preds = np.rint(candidate.forward(inputs).reshape(-1)).astype(np.int64)
            if not np.array_equal(full_preds, orig_fn):
                continue
            patched = apply_patch(candidate, Patch(zero_units=removed_new_units))
            patched_preds = np.rint(patched.forward(inputs).reshape(-1)).astype(np.int64)
            if not np.array_equal(patched_preds, target_fn):
                continue
            ver = candidate
            break

        if ver is None:
            raise RuntimeError(
                f"Failed to sample bf16-exact scaled version {idx} for spec {spec.index}."
            )
        versions.append(ver)
        version_kind.append(f"scale+perm{idx}")

    allowed = {"zero_units_max": removed_units_count, "allow_zero_inputs": False}
    candidates = build_candidates(n_hidden=n_hidden, n_inputs=spec.n_inputs, allowed=allowed)
    rule_text, goal_text = describe_rule_spec(spec)
    tid = task_id or f"rules_scaled_{spec.index:02d}"

    return EditTask(
        task_id=tid,
        family="rules_scaled",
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


def make_all_rules_scaled(
    *,
    m: int = 8,
    base_seed: int = 3000,
) -> list[EditTask]:
    """生成全部 12 个试点 rules_scaled 任务。"""
    return [
        make_rules_scaled_task(spec, m=m, seed=base_seed + spec.index)
        for spec in PILOT_RULE_SPECS
    ]
