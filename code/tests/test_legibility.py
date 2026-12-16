"""可读性协变量 legibility_auc 及 add_legibility 增量写入的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from wspb.families.sweep import generate_sweep_specs, make_sweep_task_with_meta
from wspb.legibility import legibility_auc, task_legibility_aucs, unit_legibility_scores
from wspb.nets import MLP, permute_hidden, scale_unit
from wspb.tasks import EditTask, all_binary_inputs


def _make_synthetic_task(
    n_inputs: int,
    w0: np.ndarray,
    b0: np.ndarray,
    w1: np.ndarray,
    orig_fn: np.ndarray,
    target_fn: np.ndarray,
    solutions: list[tuple[int, ...]] | None,
) -> EditTask:
    inputs = all_binary_inputs(n_inputs)
    net = MLP(
        weights=[w0, w1[None, :]],
        biases=[b0, np.zeros(1, dtype=np.float64)],
        act="relu",
    )
    return EditTask(
        task_id="syn_legibility",
        family="synthetic",
        n_inputs=n_inputs,
        inputs=inputs,
        orig_fn=orig_fn,
        target_fn=target_fn,
        target_mask=(target_fn != orig_fn),
        versions=[net],
        version_kind=["syn"],
        goal_text="Remove term.",
        rule_text="Synthetic rule.",
        allowed={"zero_units_max": 2, "allow_zero_inputs": False},
        candidates=[],
        solutions=solutions,
    )


def test_legibility_auc_perfect_tie_reversed_and_constant_units() -> None:
    # 3 个独立输入 x0, x1, x2；被删项 = x0（与 x1, x2 相关严格为 0）
    inputs = all_binary_inputs(3)
    x0 = inputs[:, 0].astype(np.int64)
    x1 = inputs[:, 1].astype(np.int64)
    x2 = inputs[:, 2].astype(np.int64)
    orig_fn = x0 + x1 + x2
    target_fn = x1 + x2  # orig - target = x0

    # h0 复制 x0（|r|=1），h1 为常数死单元（|r|=0），h2 复制 x1（|r|=0），h3 复制 -2*x0（|r|=1）
    w0 = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    b0 = np.array([0.0, -10.0, 0.0, 0.0], dtype=np.float64)
    w1 = np.array([1.0, 5.0, 1.0, -2.0], dtype=np.float64)

    # 1. G = {0, 3} (得分 1, 1)，K = {1, 2} (得分 0, 0) -> AUC = 1.0
    t_perf = _make_synthetic_task(3, w0, b0, w1, orig_fn, target_fn, solutions=[(0, 3)])
    scores = unit_legibility_scores(t_perf, 0)
    assert scores[0] == pytest.approx(1.0, abs=1e-12)
    assert scores[1] == 0.0  # 死单元常数贡献记 0，不出现 NaN
    assert scores[2] == pytest.approx(0.0, abs=1e-12)
    assert scores[3] == pytest.approx(1.0, abs=1e-12)
    assert legibility_auc(t_perf, 0) == pytest.approx(1.0, abs=1e-12)

    # 2. G = {1, 2} (得分 0, 0)，K = {0, 3} (得分 1, 1) -> AUC = 0.0
    t_rev = _make_synthetic_task(3, w0, b0, w1, orig_fn, target_fn, solutions=[(1, 2)])
    assert legibility_auc(t_rev, 0) == pytest.approx(0.0, abs=1e-12)

    # 3. G = {0, 1} (得分 1, 0)，K = {2, 3} (得分 0, 1)：
    #    配对 (1,0)->win, (1,1)->tie, (0,0)->tie, (0,1)->loss => (1 + 0.5*2) / 4 = 0.5
    t_tie = _make_synthetic_task(3, w0, b0, w1, orig_fn, target_fn, solutions=[(0, 1)])
    assert legibility_auc(t_tie, 0) == pytest.approx(0.5, abs=1e-12)

    # 4. 全部非对称手工值验证：G={0} (1.0), K={1(0.0), 2(0.0), 3(1.0)} -> (2 + 0.5*1)/3 = 5/6
    t_part = _make_synthetic_task(3, w0, b0, w1, orig_fn, target_fn, solutions=[(0,)])
    assert legibility_auc(t_part, 0) == pytest.approx(5.0 / 6.0, abs=1e-12)


def test_legibility_auc_none_without_solutions() -> None:
    inputs = all_binary_inputs(3)
    orig_fn = inputs[:, 0].astype(np.int64)
    target_fn = np.zeros_like(orig_fn)
    w0 = np.eye(3, dtype=np.float64)
    b0 = np.zeros(3, dtype=np.float64)
    w1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    task = _make_synthetic_task(3, w0, b0, w1, orig_fn, target_fn, solutions=None)
    assert legibility_auc(task, 0) is None
    assert task_legibility_aucs(task) is None


def test_legibility_auc_invariant_to_permutation_and_positive_scaling() -> None:
    spec = generate_sweep_specs("S1")[0]
    task, _ = make_sweep_task_with_meta("S1", "L0", spec, decoy_flag=0, m=2)
    auc_v0 = legibility_auc(task, 0)
    auc_v1 = legibility_auc(task, 1)
    assert auc_v0 is not None and auc_v1 is not None
    # L0 构造网络中，G 单元是精确模式检测器，AUC 应显著高于 0.8 且不同排列完全相等
    assert auc_v0 > 0.85
    assert auc_v0 == pytest.approx(auc_v1, abs=1e-12)

    # 精确正缩放（不经过 bf16 量化）与再排列不改变各单元贡献，AUC 精确不变
    net0 = task.versions[0]
    n_h = net0.weights[0].shape[0]
    scaled = net0.copy()
    for u in range(n_h):
        scaled = scale_unit(scaled, 0, u, 0.5 + 0.3 * u)
    perm = list(reversed(range(n_h)))
    permed = permute_hidden(scaled, 0, perm)
    sol_new = tuple(sorted(n_h - 1 - u for u in task.solutions[0]))

    task2 = EditTask(
        task_id="scaled_copy",
        family=task.family,
        n_inputs=task.n_inputs,
        inputs=task.inputs,
        orig_fn=task.orig_fn,
        target_fn=task.target_fn,
        target_mask=task.target_mask,
        versions=[permed],
        version_kind=["scaled+perm"],
        goal_text=task.goal_text,
        rule_text=task.rule_text,
        allowed=task.allowed,
        candidates=[],
        solutions=[sol_new],
    )
    assert legibility_auc(task2, 0) == pytest.approx(auc_v0, abs=1e-12)


def test_add_legibility_script_only_adds_auc_field(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from add_legibility import add_legibility_to_summary

    spec = generate_sweep_specs("S1")[0]
    task, meta = make_sweep_task_with_meta("S1", "L0", spec, decoy_flag=0, m=2)
    task.save(tmp_path / f"{task.task_id}.pkl")

    orig_entry = {
        "task_id": task.task_id,
        "S": "S1",
        "L": "L0",
        "H": meta["hidden_dim"],
        "k": meta["k"],
        "custom_field": {"nested": [1, 2, 3]},
    }
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps({"n_tasks": 1, "bound_qs": [0, 1], "tasks": {task.task_id: orig_entry}}, indent=2),
        encoding="utf-8",
    )

    by_level = add_legibility_to_summary(tmp_path)
    assert "L0" in by_level and len(by_level["L0"]) == 2

    updated = json.loads(summary_path.read_text(encoding="utf-8"))
    assert updated["n_tasks"] == 1
    assert updated["bound_qs"] == [0, 1]
    new_entry = updated["tasks"][task.task_id]
    assert isinstance(new_entry["legibility_auc"], list)
    assert len(new_entry["legibility_auc"]) == 2
    for v_idx, val in enumerate(new_entry["legibility_auc"]):
        assert val == pytest.approx(legibility_auc(task, v_idx), abs=1e-12)

    # 去掉 legibility_auc 后其余全部字段与原来严格一致
    stripped = {k: v for k, v in new_entry.items() if k != "legibility_auc"}
    assert stripped == orig_entry
