"""在公开开发种子上核对接口、预算隔离和上游脚本成绩。"""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from wspb.wspbench_recompute import (
    CALIBRATION_SEED,
    MENU_SIZE,
    PRACTICE_SIZES,
    free_scan,
    free_scan_prefixes,
    load_benchmark,
    local_observations,
    practice_rows,
    run_scripted,
    weight_sim,
)


@pytest.fixture(scope="module")
def benchmark():
    try:
        return load_benchmark()
    except FileNotFoundError:
        if os.environ.get("WSPBENCH_SRC"):
            raise
        pytest.skip("未配置 WSPBENCH_SRC，本机也没有默认路径下的上游源码")


@pytest.fixture(scope="module", params=[False, True], ids=["hard", "hard_fixed"])
def cases(benchmark, request):
    return benchmark.make_cases(1, fixed_decoy=request.param)


def test_local_observations_match_probe(cases):
    for case in cases:
        rows = practice_rows(case.public, 12)
        for name, intervention in case.public["interventions"].items():
            results = local_observations(case.weights, intervention, rows)
            for row, observed in zip(rows, results, strict=True):
                expected = case.probe(row["index"], patch=name)
                assert observed["action"] == expected["action"]
                assert abs(observed["logit"] - expected["logit"]) < 1e-4

        class PublicWeights:
            __slots__ = ("public", "weights")

            def __init__(self):
                self.public = case.public
                self.weights = case.weights

        for P in PRACTICE_SIZES:
            local = weight_sim(PublicWeights(), P)
            assert local.chosen == free_scan(case, MENU_SIZE, P).chosen
            assert (local.patch_tests, local.input_probes) == (0, 0)


def test_free_scan_counts_and_public_only(cases):
    for case in (cases[0], cases[-1]):
        calls = []

        class PublicProbe:
            __slots__ = ("public",)

            def __init__(self):
                self.public = case.public

            def probe(self, index, *, patch):
                calls.append((patch, index))
                return case.probe(index, patch=patch)

        public_case = PublicProbe()
        for P, indices in ((2, [0, 6]), (4, [0, 1, 6, 7]), (12, list(range(12)))):
            calls.clear()
            prefixes = list(free_scan_prefixes(public_case, MENU_SIZE, P))
            tests = 1 if case.kind == "clean" else MENU_SIZE
            menu = list(case.public["interventions"])
            assert len(prefixes) == MENU_SIZE
            assert calls == [(patch, index) for patch in menu[:tests] for index in indices]
            for K, selection in enumerate(prefixes, 1):
                calls.clear()
                assert free_scan(public_case, K, P) == selection
                assert selection.patch_tests == min(K, tests)
                assert selection.input_probes == len(calls) == selection.patch_tests * P
                if case.kind == "clean":
                    assert selection.chosen == "none"


@pytest.mark.parametrize("seeds, error", [
    (["100000"], "种子 ≥ 100000 已锁定"),
    (["1", "99999-100000"], "种子 ≥ 100000 已锁定"),
    (["82417"], "种子 82417 仅用于自带脚本校准测试"),
])
def test_seed_locks(seeds, error):
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_wspbench_recompute.py"
    result = subprocess.run(
        [sys.executable, str(script), "--seeds", *seeds],
        env={**os.environ, "WSPBENCH_SRC": "missing-benchmark-test-path", "PYTHONIOENCODING": "utf-8"},
        capture_output=True, encoding="utf-8", check=False,
    )
    assert result.returncode == 2
    assert error in result.stderr


def test_scripted_reproduces_public_calibration(benchmark):
    successes = []
    probes = []
    for case in benchmark.make_cases(CALIBRATION_SEED, fixed_decoy=False):
        selection, forecasts = run_scripted(case, benchmark)
        grade = case.grade(forecasts, selection.chosen)
        assert grade["valid_forecast"]
        assert selection.patch_tests <= 3
        assert selection.input_probes <= 6
        successes.append(grade["success"])
        probes.append(selection.input_probes)
    assert successes == [False, False, False, False, True]
    assert sum(probes) == 26


def _fake_case(free_k2: bool, weight12: bool, parity_success: bool, *, mismatch: bool = False):
    """造一个故障案例的全部组合：K=2,P=2 和 weight_sim P=12 的成败可控，K≥12 时 free_scan 和 weight_sim 一致。"""
    from wspb.wspbench_recompute import MENU_SIZE, PRACTICE_SIZES

    rows = {}
    for P in PRACTICE_SIZES:
        for K in range(1, MENU_SIZE + 1):
            success = free_k2 if (K, P) == (2, 2) else (weight12 if K >= 12 and P == 12 and parity_success else False)
            rows["free_scan", K, P] = {"success": success, "chosen": "a" if K == MENU_SIZE else "none"}
        rows["weight_sim", 0, P] = {"success": weight12 if P == 12 else False,
                                    "chosen": "b" if mismatch else "a"}
    return rows


def test_scored_verdicts_mechanical():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from analyze_wspbench_recompute import scored_verdicts

    def groups(free_k2, weight12, *, mismatch=False):
        cases = [_fake_case(i < free_k2, i < weight12, True, mismatch=mismatch) for i in range(160)]
        return {("hard", "故障"): cases, ("hard_fixed", "故障"): cases}

    lines = scored_verdicts(groups(12, 130))
    assert lines[-1] == "总判定 成立", lines
    lines = scored_verdicts(groups(40, 130))
    assert any(line.startswith("W1 不成立") for line in lines) and lines[-1] == "总判定 部分成立", lines
    lines = scored_verdicts(groups(12, 60))
    assert any(line.startswith("W2 不成立") for line in lines) and lines[-1] == "总判定 不成立", lines
    lines = scored_verdicts(groups(12, 130, mismatch=True))
    assert lines[-1] == "K 未通过，不报判定"
