"""用合成任务核对取整最小二乘、预算前缀和读数口径。"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

import wspb.blackbox as blackbox
from wspb.blackbox import QueryOracle, TaskSpec, run_acc_greedy, run_acc_regress, run_round_lsq, run_round_regress
from wspb.nets import MLP
from wspb.patches import Patch
from wspb.tasks import EditTask, all_binary_inputs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_feedback_curves as analyze  # noqa: E402
from run_feedback_curves import RoundedAccuracyOracle, run_version  # noqa: E402


class RecordingOracle:
    def __init__(self, inner: QueryOracle):
        self.inner = inner
        self.history = []
        self.responses = []

    @property
    def n_queries(self) -> int:
        return self.inner.n_queries

    def query(self, patch: Patch) -> np.ndarray | dict:
        response = self.inner.query(patch)
        self.history.append(patch.zero_units)
        self.responses.append(response)
        return response


def _isolated_task(n_inputs: int, k: int) -> EditTask:
    inputs = all_binary_inputs(n_inputs)
    contributions = np.arange(len(inputs)) / 2 + 0.75
    contributions[-1] = 2.5
    net = MLP(
        [2 * inputs - 1, contributions[None, :]],
        [1 - inputs.sum(axis=1), np.zeros(1)],
    )
    orig = np.rint(net.forward(inputs).ravel()).astype(int)
    target = orig.copy()
    target[:k] = 0
    return EditTask(
        "synthetic", "synthetic", n_inputs, inputs, orig, target, orig != target, [net],
        ["identity"], "", "", {"zero_units_max": k}, [], solutions=[tuple(range(k))],
    )


def test_ls_round_solves_and_counts_verification() -> None:
    task = _isolated_task(n_inputs=2, k=2)
    spec = TaskSpec.from_task(task, 0)
    oracle = RecordingOracle(QueryOracle(task, 0, "round"))
    units, note = run_round_lsq(oracle, spec, np.random.default_rng(91), budget=50)
    assert units == (0, 1)
    assert note == "stage=boxls; verify=1"
    assert oracle.n_queries == spec.n_hidden + 2
    assert oracle.history == [(), (0,), (1,), (2,), (3,), (0, 1)]
    assert task.evaluate(0, Patch(zero_units=units))["success"]
    assert blackbox.METHOD_MODES["round_lsq"] == "round"


@pytest.mark.parametrize("budget", [0, 3, 5])
def test_ls_round_respects_query_budget(budget: int) -> None:
    task = _isolated_task(n_inputs=2, k=2)
    oracle = QueryOracle(task, 0, "round")
    assert run_round_lsq(oracle, TaskSpec.from_task(task, 0), np.random.default_rng(81), budget) == (
        None, "budget_exhausted",
    )
    assert oracle.n_queries == budget


def test_ls_round_refits_with_failed_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    task = _isolated_task(n_inputs=2, k=2)
    task.versions[0] = MLP([np.zeros((4, 2)), np.full((1, 4), 0.4)], [np.ones(4), np.zeros(1)])
    task.orig_fn[:] = 2
    task.target_fn[:] = -1
    task.target_mask[:] = True
    spec = TaskSpec.from_task(task, 0)
    oracle = RecordingOracle(QueryOracle(task, 0, "round"))
    fit_at = []

    def offline(a_hat, f0, _spec, _k, _rng, *, exclude):
        if oracle.n_queries == 6:
            assert exclude == {(0, 1)}
            return None, "none"
        fit_at.append(oracle.n_queries)
        if oracle.n_queries == 5:
            return (0, 1), "boxls"

        design = np.zeros((oracle.n_queries, spec.n_hidden + 1))
        design[:, 0] = 1
        for index, units in enumerate(oracle.history):
            design[index, np.array(units, dtype=int) + 1] = 1
        coefficients, *_ = np.linalg.lstsq(design, np.stack(oracle.responses), rcond=None)
        np.testing.assert_allclose(coefficients, np.vstack([f0, -a_hat.T]), atol=1e-12)
        return None, "none"

    monkeypatch.setattr(blackbox, "solve_offline", offline)
    assert run_round_lsq(oracle, spec, np.random.default_rng(31), budget=11) == (None, "budget_exhausted")
    assert fit_at == [5, 10]
    assert oracle.history[5] == (0, 1)
    assert oracle.n_queries == 11
    assert len(set(oracle.history[5:])) == 6


@pytest.mark.parametrize(
    "run, mode",
    [(run_acc_greedy, "acc"), (run_acc_regress, "acc"), (run_round_regress, "round")],
)
def test_long_and_short_runs_follow_same_prefix(run, mode: str) -> None:
    task = _isolated_task(n_inputs=4, k=3)
    spec = TaskSpec.from_task(task, 0)
    short = RecordingOracle(QueryOracle(task, 0, mode))
    long = RecordingOracle(QueryOracle(task, 0, mode))
    options = {} if run == run_acc_greedy else {"fixed_phase1": True}
    units_short, _ = run(short, spec, np.random.default_rng(61), budget=5000)
    units_long, _ = run(long, spec, np.random.default_rng(61), budget=50000, **options)
    assert units_short == units_long == (0, 1, 2)
    assert short.n_queries == long.n_queries
    assert short.history == long.history


@pytest.mark.parametrize("run, mode", [(run_acc_regress, "acc"), (run_round_regress, "round")])
def test_fixed_sampling_stage_respects_shorter_prefix(run, mode: str) -> None:
    task = _isolated_task(n_inputs=4, k=3)
    spec = TaskSpec.from_task(task, 0)
    short = RecordingOracle(QueryOracle(task, 0, mode))
    long = RecordingOracle(QueryOracle(task, 0, mode))
    units_short, note = run(short, spec, np.random.default_rng(61), budget=11, fixed_phase1=True)
    units_long, _ = run(long, spec, np.random.default_rng(61), budget=5000, fixed_phase1=True)
    assert units_short is None and "phase1=160" in note
    assert units_long == (0, 1, 2)
    assert short.n_queries == 11 < long.n_queries
    assert short.history == long.history[:11]


def test_rounded_wrapper_has_same_feedback_and_first_success() -> None:
    task = _isolated_task(n_inputs=2, k=2)
    spec = TaskSpec.from_task(task, 0)
    acc = QueryOracle(task, 0, "acc")
    wrapped = RoundedAccuracyOracle(QueryOracle(task, 0, "round"), spec)
    for size in range(spec.k + 1):
        for units in combinations(range(spec.n_hidden), size):
            patch = Patch(zero_units=units)
            assert acc.query(patch) == wrapped.query(patch)
            assert acc.n_queries == wrapped.n_queries
    for seed in range(5):
        a = run_version(task, 0, "G-acc", seed, 5000)
        r = run_version(task, 0, "G-round", seed, 5000)
        assert a["first_success"] == r["first_success"] is not None
        assert a["n_queries"] == r["n_queries"]
        assert a["zero_units"] == r["zero_units"] == [0, 1]


def test_k1_compares_failure_query_counts_and_k2_reports_differences(tmp_path: Path) -> None:
    versions = [("synthetic", 0), ("synthetic", 1)]
    baseline = tmp_path / "old.jsonl"
    baseline.write_text("\n".join([
        json.dumps(dict(task_id="synthetic", version_idx=0, method="acc_greedy", success=True, n_queries=1000)),
        json.dumps(dict(task_id="synthetic", version_idx=1, method="acc_greedy", success=False, n_queries=4900)),
    ]), encoding="utf-8")
    records = {
        ("synthetic", 0, "G-acc", 0): {"first_success": 1000, "n_queries": 1000, "budget": 50000},
        ("synthetic", 0, "G-round", 0): {"first_success": 1001, "n_queries": 1001, "budget": 50000},
        ("synthetic", 1, "G-acc", 0): {"first_success": 6000, "n_queries": 6000, "budget": 50000},
    }
    k1 = "\n".join(analyze.k1_report(records, versions, baseline))
    assert "synthetic v0，1000 次" in k1
    assert "不一致 1" in k1 and "长跑截取 False/5000，旧结果 False/4900" in k1
    k2 = "\n".join(analyze.k2_report(records, versions))
    assert "已对照 1/10，不一致 1" in k2 and "G-acc=1000，G-round=1001" in k2


def test_tier_uses_best_algorithm_without_union(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analyze, "TASK_IDS", ("synthetic",))
    monkeypatch.setattr(analyze, "PREDICTIONS", dict.fromkeys(analyze.PREDICTIONS))
    records = {
        ("synthetic", v, algo, seed): {
            "first_success": 1000 if algo == ("G-round", "LS-round")[v - 2] else None,
            "n_queries": 1000 if algo == ("G-round", "LS-round")[v - 2] else 1_000_000,
            "budget": 1_000_000,
        }
        for v in (2, 3) for algo in analyze.ALGORITHMS for seed in analyze.SEEDS
    }
    report = analyze.analyze(records, "calib")
    rounded = report.split("rounded 档")[1]
    assert "1,000　1/2" in rounded
    assert "五种子平均解出比例" in report and "50.00%" in report
    assert report.count("预测未填") == 4


def test_prediction_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analyze, "PREDICTIONS", {"F1": True, "F2": (5, 18), "F3": 10, "F4": (20_000, 100_000)})
    accuracy = {b: (11, 11) for b in analyze.READOUTS}
    rounded = {b: (15, 15) if b < 20_000 else (18, 18) for b in analyze.READOUTS}
    lines = analyze.prediction_report({"LS-round": rounded}, {"accuracy": accuracy, "rounded": rounded})
    assert lines == ["F1　成立", "F2　成立", "F3　不成立", "F4　成立"]


def test_capped_regression_counts_as_lower_bound_beyond_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    # 回归基线只跑到 2 万次：更大的读数点按 2 万次时的解出数计，不能因为没跑满就变成「未齐」。
    from run_feedback_curves import BUDGET_CAPS, algo_budget

    assert algo_budget("Reg-acc", 1_000_000) == algo_budget("Reg-round", 1_000_000) == 20_000
    assert algo_budget("G-acc", 1_000_000) == algo_budget("LS-round", 1_000_000) == 1_000_000
    assert algo_budget("Reg-acc", 5_000) == 5_000
    monkeypatch.setattr(analyze, "TASK_IDS", ("synthetic",))
    records = {}
    for v in (2, 3):
        for algo in analyze.ALGORITHMS:
            budget = algo_budget(algo, 1_000_000)
            solved = algo == "Reg-acc" and v == 2
            for seed in analyze.SEEDS:
                records[("synthetic", v, algo, seed)] = {
                    "first_success": 15_000 if solved else None,
                    "n_queries": 15_000 if solved else budget,
                    "budget": budget,
                }
    report = analyze.analyze(records, "calib")
    assert "未齐" not in report
    accuracy = report.split("accuracy 档")[1].split("rounded 档")[0]
    assert "1,000,000　1/2" in accuracy and "10,000　0/2" in accuracy
    assert "只跑到 20,000，按 20,000 计" in report.split("Reg-acc")[1]
    assert set(BUDGET_CAPS) == {"Reg-acc", "Reg-round"}


def test_predictions_are_filled_before_scoring() -> None:
    # 预注册第二部分：预测在看过校准、没看计分版本时写定，计分分析不能带着空预测跑。
    assert set(analyze.PREDICTIONS) == {"F1", "F2", "F3", "F4"}
    assert all(value is not None for value in analyze.PREDICTIONS.values())
