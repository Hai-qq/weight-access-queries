"""提炼算法 `wspb.distilled` 的单元测试。

覆盖验收项：
1. 公开信息不含权重、版本列表、参考解、预计算 E 或 D，仅靠最小假预言机（只暴露 query/n_queries）即可运行；
2. 任意预算下查询数严格不超过 budget（含基线查询与最终核验查询）；
3. 在小规模 R1 任务（S2 r=2 版本 0，以及含 count_1 漂移和 r=1 的任务）上两种 variant 均能解出；
4. 同一 rng 种子结果完全可复现；
5. 秩亏 S4 + count_1 漂移场景下的公开规则解码器精确无歧义。
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from wspb.blackbox import QueryOracle
from wspb.distilled import (
    PublicTaskInfo,
    _WindowDecoder,
    _build_public_window_model,
    public_info_from_task,
    run_raw_group_distilled,
)
from wspb.patches import Patch
from wspb.tasks import load_task

ROOT = Path(__file__).resolve().parents[1]
S2_R2_01 = ROOT / "data" / "redundant" / "red_S2_R1_r2_01.pkl"
S2_R2_03_C1 = ROOT / "data" / "redundant" / "red_S2_R1_r2_03.pkl"
S2_R1_01 = ROOT / "data" / "redundant" / "red_S2_R1_r1_01.pkl"
S4_R4_01_C1 = ROOT / "data" / "redundant_r45" / "red_S4_R1_r4_01.pkl"

EXPECTED_PUBLIC_FIELDS = frozenset(
    {
        "n_inputs",
        "inputs",
        "current_output",
        "desired_output",
        "target_mask",
        "n_first_layer_units",
        "max_zeroed_units",
        "target_accuracy",
        "protect_accuracy",
        "rule_text",
        "goal_text",
    }
)


class _StrictMinimalOracle:
    """只暴露 `query(patch)` 与 `n_queries` 的隔离预言机，确保算法无法触达权重或内部任务对象。"""

    __slots__ = ("_fn", "_k", "_h", "n_queries")

    def __init__(self, real_oracle: QueryOracle) -> None:
        self._fn = real_oracle.query
        self._k = real_oracle.k
        self._h = real_oracle.n_hidden
        self.n_queries = 0

    def query(self, patch: Patch) -> np.ndarray:
        assert isinstance(patch, Patch)
        assert not patch.zero_inputs, "黑盒算法不得清零输入通道"
        assert len(patch.zero_units) <= self._k, f"清零单元数 {len(patch.zero_units)} 超过上限 k={self._k}"
        if patch.zero_units:
            assert 0 <= patch.zero_units[0] and patch.zero_units[-1] < self._h
        self.n_queries += 1
        out = self._fn(patch)
        assert isinstance(out, np.ndarray)
        return out.copy()


def test_public_info_has_no_privileged_fields() -> None:
    """public_info_from_task 只包含 task.json 与提示词公开字段，不含权重、E、D、版本或参考解。"""
    task = load_task(S2_R2_01)
    pub = public_info_from_task(task, 0)
    assert isinstance(pub, PublicTaskInfo)

    actual_fields = {f.name for f in fields(pub)}
    assert actual_fields == EXPECTED_PUBLIC_FIELDS

    forbidden = {"weights", "biases", "versions", "solutions", "E", "D", "removed_rows", "decomposition"}
    assert actual_fields.isdisjoint(forbidden)
    assert pub.n_inputs == task.n_inputs
    assert pub.n_first_layer_units == task.versions[0].hidden_dims[0]
    assert pub.max_zeroed_units == int(task.allowed["zero_units_max"])
    assert pub.rule_text == task.rule_text
    assert pub.goal_text == task.goal_text


@pytest.mark.parametrize("variant", ["lean", "faithful"])
def test_solves_s2_r2_v0_with_minimal_oracle(variant: str) -> None:
    """在 S2 r=2 版本 0 上只通过最小假预言机即可解出并通过 task.evaluate 验收。"""
    task = load_task(S2_R2_01)
    pub = public_info_from_task(task, 0)
    oracle = _StrictMinimalOracle(QueryOracle(task, 0, mode="raw"))
    rng = np.random.default_rng(42)

    units, note = run_raw_group_distilled(oracle, pub, rng, budget=2000, variant=variant)
    assert units is not None, f"预期解出，却失败：{note}"
    assert oracle.n_queries <= 2000
    assert len(units) <= pub.max_zeroed_units
    eval_res = task.evaluate(0, Patch(zero_units=units))
    assert eval_res["success"] is True


def test_lean_saves_initial_scan_over_faithful() -> None:
    """对 r=2 任务，lean 跳过无用单单元全扫，查询数显著少于 faithful。"""
    task = load_task(S2_R2_01)
    pub = public_info_from_task(task, 0)

    ora_lean = _StrictMinimalOracle(QueryOracle(task, 0, mode="raw"))
    u_lean, note_lean = run_raw_group_distilled(ora_lean, pub, np.random.default_rng(7), budget=2000, variant="lean")

    ora_faith = _StrictMinimalOracle(QueryOracle(task, 0, mode="raw"))
    u_faith, note_faith = run_raw_group_distilled(
        ora_faith, pub, np.random.default_rng(7), budget=2000, variant="faithful"
    )

    assert u_lean is not None and u_faith is not None
    assert "init_scan=0;" in note_lean
    assert f"init_scan={pub.n_first_layer_units};" in note_faith
    assert ora_lean.n_queries < ora_faith.n_queries


@pytest.mark.parametrize("variant", ["lean", "faithful"])
@pytest.mark.parametrize("budget", [0, 1, 5, 15])
def test_strict_budget_limit(variant: str, budget: int) -> None:
    """任何极小预算下，查询数绝不超过 budget，且耗尽时返回 None。"""
    task = load_task(S2_R2_01)
    pub = public_info_from_task(task, 0)
    oracle = _StrictMinimalOracle(QueryOracle(task, 0, mode="raw"))

    units, note = run_raw_group_distilled(oracle, pub, np.random.default_rng(0), budget=budget, variant=variant)
    assert oracle.n_queries <= budget
    assert units is None
    assert "budget_exhausted" in note


@pytest.mark.parametrize("variant", ["lean", "faithful"])
def test_reproducible_with_same_seed(variant: str) -> None:
    """相同 rng 种子两次运行产生完全一致的补丁、查询数与日志。"""
    task = load_task(S2_R2_01)
    pub = public_info_from_task(task, 0)

    ora1 = _StrictMinimalOracle(QueryOracle(task, 0, mode="raw"))
    u1, note1 = run_raw_group_distilled(ora1, pub, np.random.default_rng(2026), budget=2000, variant=variant)

    ora2 = _StrictMinimalOracle(QueryOracle(task, 0, mode="raw"))
    u2, note2 = run_raw_group_distilled(ora2, pub, np.random.default_rng(2026), budget=2000, variant=variant)

    assert u1 == u2
    assert ora1.n_queries == ora2.n_queries
    assert note1 == note2


@pytest.mark.parametrize("variant", ["lean", "faithful"])
def test_handles_count1_bf16_drift_and_r1(variant: str) -> None:
    """含 count_1 bf16 漂移的任务（S2 r=2 03）和 r=1 任务（S2 r=1 01）均可零歧义解出。"""
    for pkl in (S2_R2_03_C1, S2_R1_01):
        task = load_task(pkl)
        pub = public_info_from_task(task, 0)
        oracle = _StrictMinimalOracle(QueryOracle(task, 0, mode="raw"))
        units, note = run_raw_group_distilled(oracle, pub, np.random.default_rng(0), budget=2000, variant=variant)
        assert units is not None, f"{pkl.name} {variant} 失败：{note}"
        assert "ambiguous=0" in note
        assert task.evaluate(0, Patch(zero_units=units))["success"] is True


def test_rank_deficient_s4_decoder_with_count1_drift() -> None:
    """秩亏 S4 任务（53 窗口、秩 44、含 count_1 bf16 漂移）上解码单窗、多窗与含漂移复合差均准确。"""
    task = load_task(S4_R4_01_C1)
    pub = public_info_from_task(task, 0)
    model = _build_public_window_model(pub)
    decoder = _WindowDecoder(model)

    assert model.c1_row is not None
    assert decoder.rank < decoder.n_windows  # 确认确实是秩亏情形

    # 1. 全零差
    assert decoder.decode(np.zeros(len(pub.inputs))) == set()

    # 2. 单个模式窗口
    pat_rows = [i for i in range(decoder.n_windows) if i != model.c1_row]
    assert decoder.decode(model.effects[pat_rows[0]]) == {pat_rows[0]}

    # 3. 3 个模式窗口叠加（跨越多个模式项，包含目标行与非目标行）
    combo = {pat_rows[0], pat_rows[12], sorted(model.target_rows)[0]}
    delta_combo = model.effects[sorted(combo)].sum(axis=0)
    assert decoder.decode(delta_combo) == combo

    # 4. 含真实 bf16 斜率漂移的 count_1 + 2 个模式窗口复合差
    assert model.c1_indicator is not None and model.c1_coeff is not None
    drifted_c1 = (model.c1_coeff - 0.0085) * model.c1_indicator
    combo_c1 = {model.c1_row, pat_rows[3], sorted(model.target_rows)[1]}
    delta_drifted = drifted_c1 + model.effects[pat_rows[3]] + model.effects[sorted(model.target_rows)[1]]
    assert decoder.decode(delta_drifted) == combo_c1


def test_invalid_variant_raises() -> None:
    task = load_task(S2_R2_01)
    pub = public_info_from_task(task, 0)
    oracle = _StrictMinimalOracle(QueryOracle(task, 0, mode="raw"))
    with pytest.raises(ValueError, match="variant"):
        run_raw_group_distilled(oracle, pub, np.random.default_rng(0), budget=100, variant="unknown")  # type: ignore[arg-type]
