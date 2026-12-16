"""检查 accuracy 搜索的查询边界、复核和计分锁。"""

from __future__ import annotations

import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from wspb.acc_search import ALGOS, run_acc_search
from wspb.blackbox import QueryOracle, TaskSpec
from wspb.families.toy_sum4 import make_toy_sum4
from wspb.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_acc_search as runner
from analyze_acc_search import _order_statistics, _paired


def _synthetic(*, used: int = 0, success_at: int | None = None) -> tuple:
    n, k = 14, 4
    original = np.ones(n, dtype=int)
    desired = original.copy()
    desired[:6] = 0
    spec = TaskSpec("synthetic", n, k, original, desired, original != desired, 1.0, 1.0)
    history = []

    class Oracle:
        __slots__ = ("n_queries",)

        def __init__(self) -> None:
            self.n_queries = used

        def query(self, patch: Patch) -> dict:
            units = patch.zero_units
            assert not patch.zero_inputs and len(units) <= k and all(0 <= unit < n for unit in units)
            history.append(units)
            self.n_queries += 1
            return {
                "target_acc": sum(unit < 6 for unit in units) / 6,
                "protect_acc": 1 - sum(unit >= 6 for unit in units) / 8,
                "success": self.n_queries == success_at,
            }

    return spec, Oracle(), history


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("budget", (0, 3, 17, 650))
def test_budget_and_legal_patches(algo: str, budget: int) -> None:
    spec, oracle, history = _synthetic(used=min(budget, 3))
    units, note = run_acc_search(oracle, spec, np.random.default_rng(0), budget, algo=algo)
    assert units is None and note.startswith("budget_exhausted")
    assert oracle.n_queries == budget
    assert len(history) == len(set(history)) == max(0, budget - 3)
    if history:
        assert history[0] == ()


@pytest.mark.parametrize("algo", ALGOS)
def test_reproducible_trajectory_and_stop_at_first_success(algo: str) -> None:
    def run() -> tuple:
        spec, oracle, history = _synthetic(success_at=220)
        units, note = run_acc_search(oracle, spec, np.random.default_rng(19), 500, algo=algo)
        assert units == history[-1] and note == "" and oracle.n_queries == 220
        return units, history

    assert run() == run()


def test_public_oracle_and_real_evaluation() -> None:
    task = make_toy_sum4()
    version = 2
    underlying = QueryOracle(task, version, "acc")

    class PublicOracle:
        __slots__ = ()

        @property
        def n_queries(self) -> int:
            return underlying.n_queries

        def query(self, patch: Patch) -> dict:
            return underlying.query(patch)

    units, _ = run_acc_search(PublicOracle(), TaskSpec.from_task(task, version), np.random.default_rng(0), 5)
    assert units is not None and task.evaluate(version, Patch(zero_units=units))["success"]
    row = runner.run_version(task, version, runner.DEFAULT_ALGO, seed=0, budget=5)
    assert row["first_success"] == row["n_queries"] <= 5
    assert set(row) == {
        "task_id", "version_idx", "algo", "seed", "first_success", "n_queries", "zero_units", "note", "seconds", "budget",
    }


def test_failed_evaluation_is_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    task = make_toy_sum4()
    monkeypatch.setattr(runner, "run_acc_search", lambda *args, **kwargs: ((), ""))
    row = runner.run_version(task, 2, runner.DEFAULT_ALGO, seed=0, budget=5)
    assert row["first_success"] is None and row["note"] == "evaluate_failed"


def test_exhausts_finite_search_space() -> None:
    spec, oracle, history = _synthetic()
    units, note = run_acc_search(oracle, replace(spec, k=0), np.random.default_rng(0), 100)
    assert units is None and note == "search_space_exhausted" and history == [()]


def test_budget_prefix_after_cached_generations() -> None:
    spec, _, _ = _synthetic()
    spec = replace(spec, n_hidden=32, k=2)

    class Oracle:
        n_queries = 0

        def query(self, patch: Patch) -> dict:
            self.n_queries += 1
            return {"target_acc": 0.0, "protect_acc": 1.0, "success": patch.zero_units == (0, 2)}

    class ScriptedRng:
        generation = 0

        def gumbel(self, *, size: tuple[int, int]) -> np.ndarray:
            self.generation += 1
            draws = np.zeros(size)
            units = (30, 31) if self.generation <= 3 else (0, 2)
            draws[:, units] = 100
            return draws

        def integers(self, low: int, high: int, *, size: int) -> np.ndarray:
            return np.full(size, 2)

    for budget in (35, 1_000_000):
        oracle = Oracle()
        assert run_acc_search(oracle, spec, ScriptedRng(), budget, algo="cem") == ((0, 2), "")
        assert oracle.n_queries == 35


@pytest.mark.parametrize("extra, message", (([], "正式版本 scored 已锁定"), (["--allow-s"], "unrecognized arguments")))
def test_scored_lock_creates_no_file(
    extra: list[str], message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    output = runner.RUN_DIR / "lock_test"
    before = output.exists()
    # 让回归测试即使锁失灵也无法发现真实任务。
    monkeypatch.setattr(runner, "TASK_DIR", output / "missing_tasks")
    monkeypatch.setattr(runner, "RUN_DIR", output)
    monkeypatch.setattr(sys, "argv", ["run_acc_search.py", "--versions", "scored", *extra])
    with pytest.raises(SystemExit) as stopped:
        runner.main()
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err
    assert output.exists() == before


@pytest.mark.parametrize("tail, repaired", ((b'{"task_id":', True), (b'{"task_id":"b"}', False)))
def test_resume_repairs_only_unterminated_tail(tail: bytes, repaired: bool) -> None:
    complete = b'{"task_id":"a"}\n'
    stream = BytesIO(complete + tail)
    assert runner._repair_tail(stream) == repaired
    assert stream.getvalue() == complete + (b"" if repaired else tail + b"\n")


def test_summary_censors_unresolved_and_pairs_observed_records() -> None:
    def row(first: int | None) -> dict:
        return {"first_success": first, "n_queries": first or runner.BUDGET, "budget": runner.BUDGET}

    assert _order_statistics([row(i) for i in range(1, 17)] + [row(None)] * 16) == (float("inf"), 16)
    assert _order_statistics([None] + [row(1_000)] * 31) == (None, None)
    assert _paired([row(2), row(None), row(None), None], [row(4), row(1), row(None), row(1)]) == (
        "1 / 1 / 1（3/4 对），比值 Q1 / Q2 / Q3 0.500 / 0.500 / 0.500（1 对）"
    )


def _fake_row(first: int | None, *, budget: int = 1_000_000, note: str = "") -> dict:
    return {"first_success": first, "n_queries": first if first is not None else budget, "budget": budget, "note": note}


def _fake_pooled(new: list, base: list) -> dict:
    from analyze_acc_search import BASELINE, SCORED_ALGO

    return {SCORED_ALGO: new, BASELINE: base}


def test_scored_verdicts_mechanical():
    """计分判定：T1 看解出数差、T2 看配对符号检验，总判定只看这两条。"""
    from analyze_acc_search import verdicts

    n = 160
    # 新算法全部解出、早于基线；基线 20 个未解出 → T1、T2 都成立。
    new = [_fake_row(100) for _ in range(n)]
    base = [_fake_row(200) for _ in range(n - 20)] + [_fake_row(None) for _ in range(20)]
    lines = verdicts({}, _fake_pooled(new, base))
    assert any(line.startswith("T1 成立") for line in lines)
    assert any(line.startswith("T2 成立") for line in lines)
    assert lines[-1].startswith("总判定 成立")

    # 解出数一样、配对全是平局 → T1、T2 都不成立。
    same = [_fake_row(100) for _ in range(n)]
    lines = verdicts({}, _fake_pooled(same, list(same)))
    assert any(line.startswith("T1 不成立") for line in lines)
    assert any(line.startswith("T2 不成立") for line in lines)
    assert lines[-1].startswith("总判定 不成立")

    # 多解出 3 个（不到 8）、配对更早略多但不显著 → 部分成立。
    new = [_fake_row(100) for _ in range(n)]
    base = [_fake_row(100) for _ in range(n - 3)] + [_fake_row(None) for _ in range(3)]
    lines = verdicts({}, _fake_pooled(new, base))
    assert any(line.startswith("T1 部分成立") for line in lines)
    assert any(line.startswith("T2 部分成立") for line in lines)
    assert lines[-1].startswith("总判定 部分成立")

    # 复核失败 → K 不过，不报判定。
    bad = [_fake_row(100, note="evaluate_failed")] + [_fake_row(100) for _ in range(n - 1)]
    lines = verdicts({}, _fake_pooled(bad, list(same)))
    assert lines[-1] == "K 未通过，不报判定"

    # 缺记录 → 数据未齐。
    lines = verdicts({}, _fake_pooled(new[:-1] + [None], base))
    assert "数据未齐" in lines[-1]
