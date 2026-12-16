"""核对区间估计、黑盒查询轨迹和校准评测入口。"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import wspb.round_interval as interval
from wspb.blackbox import TaskSpec, run_round_lsq
from wspb.patches import Patch
from wspb.tasks import load_task

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_round_interval import PRIMARY, _median_seed_zero, scored_report  # noqa: E402
from run_feedback_curves import SEEDS, TASK_IDS, VERSION_SETS  # noqa: E402
from run_round_interval import BUDGET, run_version  # noqa: E402


def _rounded_only(*, used: int = 0) -> tuple:
    contributions = np.diag([2, 3, 4, 5, 6])
    baseline = contributions.sum(axis=0)
    target = baseline.copy()
    target[:2] = 0
    spec = TaskSpec("synthetic", 5, 2, baseline, target, baseline != target, 1.0, 1.0)
    history = []

    class Oracle:
        __slots__ = ("n_queries",)

        def __init__(self) -> None:
            self.n_queries = used

        def query(self, patch: Patch) -> np.ndarray:
            history.append(patch.zero_units)
            self.n_queries += 1
            return baseline - contributions[list(patch.zero_units)].sum(axis=0)

    return spec, Oracle(), history


@pytest.mark.parametrize("estimator, policy", tuple(product(interval.ESTIMATORS, interval.POLICIES)))
def test_blackbox_with_absolute_budget(estimator: str, policy: str) -> None:
    options = {"estimator": estimator, "policy": policy}
    spec, oracle, history = _rounded_only(used=3)
    units, _ = interval.run_round_interval(oracle, spec, np.random.default_rng(5), 7, **options)
    assert units is None and oracle.n_queries == 7
    assert history == [(), (0,), (1,), (2,)]

    spec, oracle, history = _rounded_only()
    units, _ = interval.run_round_interval(oracle, spec, np.random.default_rng(5), 16, **options)
    assert units == (0, 1)
    assert history[-1] == units and oracle.n_queries == len(history) <= 16


def test_ls_uniform_reproduces_baseline_trajectory() -> None:
    spec, oracle, history = _rounded_only()
    impossible = replace(spec, target_fn=np.full(5, -10))
    expected = run_round_lsq(oracle, impossible, np.random.default_rng(5), 15)
    _, other, other_history = _rounded_only()
    actual = interval.run_round_interval(
        other, impossible, np.random.default_rng(5), 15, estimator="ls", policy="uniform",
    )
    assert actual == expected
    assert other.n_queries == oracle.n_queries
    assert other_history == history


def test_thompson_verifies_and_falls_back_without_repeating(monkeypatch: pytest.MonkeyPatch) -> None:
    spec, oracle, history = _rounded_only()
    calls = []

    def proposed(*args, **kwargs) -> tuple[tuple[int, ...], str]:
        calls.append(oracle.n_queries)
        return (2, 3), "boxls"

    monkeypatch.setattr(interval, "solve_offline", proposed)
    impossible = replace(spec, target_fn=np.full(5, -10))
    units, note = interval.run_round_interval(oracle, impossible, np.random.default_rng(5), 11)
    assert units is None and note == "budget_exhausted; active=1"
    assert calls == [6, 7, 8, 9, 10]
    assert history[6] == (2, 3) and len(set(history)) == 11


def test_deadzone_recovers_noiseless_contributions() -> None:
    design = np.array([(1, *units) for units in product((0, 1), repeat=4)], dtype=np.float64)
    known = np.array([[12, 6], [-2, 0], [2, -4], [0, -2], [-5, 1]])
    rounded = np.rint(design @ known).astype(np.int16)
    gram = design.T @ design
    least_squares = np.linalg.solve(gram, design.T @ rounded)
    fitted = interval._fit_deadzone(design, rounded, gram, least_squares)
    # 允许 ridge 带来的微小偏差，误差须小于取整半区间的千分之一。
    np.testing.assert_allclose(-fitted[1:], -known[1:], atol=0.0005, rtol=0)
    np.testing.assert_allclose(fitted[0], known[0], atol=0.0005, rtol=0)


def test_deadzone_reduces_rounding_interval_violations() -> None:
    design = np.array([(1, *units) for units in product((0, 1), repeat=4)], dtype=np.float64)
    latent = np.random.default_rng(13).normal(size=(5, 8))
    rounded = np.rint(design @ latent).astype(np.int16)
    gram = design.T @ design
    least_squares = np.linalg.solve(gram, design.T @ rounded)
    fitted = interval._fit_deadzone(design, rounded, gram, least_squares)

    def interval_loss(theta: np.ndarray) -> float:
        return float(np.square(np.maximum(np.abs(design @ theta - rounded) - 0.5, 0)).sum())

    assert interval_loss(fitted) < 0.1 * interval_loss(least_squares)


def test_calibration_task_solved_reproducibly() -> None:
    task = load_task(ROOT / "data" / "sweep" / "sweep_S1_L0_d0_01.pkl")
    first = run_version(task, 2, "deadzone+thompson", seed=0, budget=100)
    second = run_version(task, 2, "deadzone+thompson", seed=0, budget=100)
    assert first["first_success"] == first["n_queries"] <= 100
    assert task.evaluate(2, Patch(zero_units=tuple(first["zero_units"])))["success"]
    assert {key: value for key, value in first.items() if key != "seconds"} == {
        key: value for key, value in second.items() if key != "seconds"
    }


def test_scored_versions_are_rejected_without_opt_in() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_round_interval.py"), "--versions", "scored"],
        capture_output=True, text=True, check=False, timeout=10,
    )
    assert result.returncode == 2
    assert "正式版本 scored 已锁定" in result.stderr


def test_median_treats_budget_exceeding_success_as_censored() -> None:
    versions = [("a", 2), ("a", 3), ("b", 2), ("b", 3)]
    queries = [100, 201, 320, 30_000]
    records = {
        (*version, "LS-round", 0): {"first_success": count, "n_queries": count, "budget": 40_000}
        for version, count in zip(versions, queries, strict=True)
    }
    assert _median_seed_zero(records, versions, "LS-round") == "260.5"
    records[("b", 2, "LS-round", 0)]["first_success"] = None
    assert _median_seed_zero(records, versions, "LS-round") == "> 20,000"
    records.pop(("b", 3, "LS-round", 0))
    assert _median_seed_zero(records, versions, "LS-round") == "未齐"


def _make_scored_row(
    task_id: str,
    version_idx: int,
    algo: str,
    seed: int,
    first_success: int | None,
    *,
    budget: int,
    note: str = "",
) -> dict:
    return {
        "task_id": task_id,
        "version_idx": version_idx,
        "algo": algo,
        "seed": seed,
        "first_success": first_success,
        "n_queries": budget if first_success is None else first_success,
        "zero_units": [0] if first_success is not None else None,
        "note": note,
        "seconds": 0.1,
        "budget": budget,
    }


def _synthetic_scored(
    primary_success: int | None = 1_000,
    baseline_success: int | None = 5_000,
) -> tuple[dict, dict]:
    versions = [(task_id, version_idx) for task_id in TASK_IDS for version_idx in VERSION_SETS["scored"]]
    records = {
        (task_id, version_idx, PRIMARY, seed): _make_scored_row(
            task_id, version_idx, PRIMARY, seed, primary_success, budget=BUDGET,
        )
        for task_id, version_idx in versions
        for seed in SEEDS
    }
    baseline = {
        (task_id, version_idx, "LS-round", seed): _make_scored_row(
            task_id, version_idx, "LS-round", seed, baseline_success, budget=1_000_000,
        )
        for task_id, version_idx in versions
        for seed in SEEDS
    }
    return records, baseline


def test_scored_report_all_predictions_hold() -> None:
    records, baseline = _synthetic_scored(primary_success=1_000, baseline_success=5_000)
    report = scored_report(records, baseline)
    assert report.startswith(f"预算曲线　scored，共 32 个版本，{PRIMARY} 记录 160/160 条\n")
    assert report.endswith("\n")
    assert "K　evaluate_failed 0 条\n" in report
    assert "K 不过" not in report
    assert "配对　更早 160、更晚 0、相同 0（共 160/160 对）\n" in report
    assert "R1　成立\n" in report
    assert "R2　成立\n" in report
    assert "R3　成立\n" in report
    assert "总判定　成立\n" in report


def test_scored_report_r1_fails_with_nine_later_pairs() -> None:
    records, baseline = _synthetic_scored(primary_success=1_000, baseline_success=5_000)
    for key in list(records)[:9]:
        records[key]["first_success"] = 6_000
        records[key]["n_queries"] = 6_000
    report = scored_report(records, baseline)
    assert "配对　更早 151、更晚 9、相同 0（共 160/160 对）\n" in report
    assert "R1　不成立\n" in report
    assert "总判定　不成立\n" in report

    # 未齐时只要已有更晚 > 8，也可直接判 R1 与总判定不成立。
    records.pop(next(reversed(records)))
    partial = scored_report(records, baseline)
    assert "R1　不成立\n" in partial
    assert "R3　数据未齐\n" in partial
    assert "总判定　不成立\n" in partial


def test_scored_report_partial_when_r1_holds_and_r3_fails() -> None:
    records, baseline = _synthetic_scored(primary_success=2_881, baseline_success=10_000)
    report = scored_report(records, baseline)
    assert "R1　成立\n" in report
    assert "R2　成立\n" in report
    assert "R3　不成立\n" in report
    assert "总判定　部分成立\n" in report


def test_scored_report_missing_one_primary_row() -> None:
    records, baseline = _synthetic_scored(primary_success=1_000, baseline_success=5_000)
    records.pop((TASK_IDS[0], 0, PRIMARY, 0))
    report = scored_report(records, baseline)
    assert f"{PRIMARY} 记录 159/160 条\n" in report
    assert "配对　更早 159、更晚 0、相同 0（共 159/160 对）\n" in report
    assert "R1　成立\n" in report
    assert "R2　成立\n" in report
    assert "R3　数据未齐\n" in report
    assert "总判定　数据未齐\n" in report


def test_scored_report_censors_above_budget_as_tied() -> None:
    records, baseline = _synthetic_scored(primary_success=1_000, baseline_success=5_000)
    task_id, version_idx, seed = TASK_IDS[0], 0, 0
    records[(task_id, version_idx, PRIMARY, seed)]["first_success"] = None
    records[(task_id, version_idx, PRIMARY, seed)]["n_queries"] = BUDGET
    baseline[(task_id, version_idx, "LS-round", seed)]["first_success"] = 23_041
    baseline[(task_id, version_idx, "LS-round", seed)]["n_queries"] = 23_041
    report = scored_report(records, baseline)
    assert "配对　更早 159、更晚 0、相同 1（共 160/160 对）\n" in report
    assert "LS-round 种子 0 在 1,000,000 次内解出 32/32\n" in report


def test_scored_report_k_check_blocks_overall_verdict() -> None:
    records, baseline = _synthetic_scored(primary_success=1_000, baseline_success=5_000)
    records[(TASK_IDS[0], 0, PRIMARY, 0)]["note"] = "boxls; evaluate_failed"
    report = scored_report(records, baseline)
    assert "K　evaluate_failed 1 条\n" in report
    assert "K 不过：代码错，修好重跑后再报\n" in report
    assert "总判定　不报（K 不过）\n" in report
    assert "总判定　成立\n" not in report


def test_scored_report_validation_errors() -> None:
    records, baseline = _synthetic_scored()
    records[(TASK_IDS[0], 2, PRIMARY, 0)] = _make_scored_row(TASK_IDS[0], 2, PRIMARY, 0, 1_000, budget=BUDGET)
    with pytest.raises(ValueError):
        scored_report(records, baseline)

    records, baseline = _synthetic_scored()
    records[(TASK_IDS[0], 0, "deadzone+thompson", 0)] = _make_scored_row(
        TASK_IDS[0], 0, "deadzone+thompson", 0, 1_000, budget=BUDGET,
    )
    with pytest.raises(ValueError):
        scored_report(records, baseline)

    records, baseline = _synthetic_scored()
    records[(TASK_IDS[0], 0, PRIMARY, 0)]["budget"] = 10_000
    with pytest.raises(ValueError):
        scored_report(records, baseline)

    records, baseline = _synthetic_scored()
    baseline.pop((TASK_IDS[0], 0, "LS-round", 0))
    with pytest.raises(ValueError):
        scored_report(records, baseline)

    # baseline 含其他算法（如完整 feedback_curves/scored.jsonl）时应忽略并正常汇总。
    records, baseline = _synthetic_scored()
    baseline[(TASK_IDS[0], 0, "G-acc", 0)] = _make_scored_row(TASK_IDS[0], 0, "G-acc", 0, 500, budget=1_000_000)
    assert "总判定　成立\n" in scored_report(records, baseline)
