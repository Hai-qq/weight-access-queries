"""使用假数据检查批次 B 的检验、配对、取整与 stdout 掩码。"""

from __future__ import annotations

import sys
from math import inf
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_batch_b import fpe_coverage, markov_upper, pair_outcome, sign_p
from replay_gpt2_white_fpe import compare_stdout


@pytest.mark.parametrize(("wins", "losses", "expected"), [
    (0, 0, 1.0), (5, 0, 0.0625), (0, 5, 0.0625), (3, 1, 0.625), (2, 2, 1.0),
])
def test_sign_p(wins, losses, expected):
    assert sign_p(wins, losses) == expected


@pytest.mark.parametrize(("left", "right", "expected"), [
    (11, 15, 1), (26, 9, -1), (7, 7, 0), (50, inf, 1), (inf, 50, -1), (inf, inf, 0),
])
def test_pair_outcome(left, right, expected):
    assert pair_outcome(left, right) == expected


@pytest.mark.parametrize(("expected_upper", "budget"), [(4, 7), (4.5, 8), (4.51, 9)])
def test_markov_upper(expected_upper, budget):
    assert markov_upper(expected_upper) == budget


def test_stdout_exact():
    assert compare_stdout("TIME 1\nanswer\n", "TIME 1\nanswer\n") == {"status": "exact"}


@pytest.mark.parametrize("timing", [
    "Time 1", "ELAPSED 1", "took 1", "one SEC", "wall 1", "CPU 1", "10 IT/S", "score 2.5 s",
])
def test_stdout_masks_whole_timing_lines(timing):
    assert compare_stdout(f"answer A\n{timing}\nanswer B\n", "answer A\nanswer B\n") == {"status": "masked"}


def test_stdout_counts_changed_and_extra_lines():
    assert compare_stdout("TIME 1\nanswer A\n", "answer B\nextra\n") == {
        "status": "differ", "different_lines": 2, "original_retained_lines": 1, "replay_retained_lines": 2,
    }


def test_stdout_keeps_unmasked_line_endings():
    assert compare_stdout("answer", "answer\n")["status"] == "differ"


CLEAN = {"partial_runs": [], "timed_out_runs": [], "known_uncounted_subprocess_runs": [],
         "exit_code_mismatch_runs": []}
COUNTED = {"snapshot_available": True, "flops": 1}


def test_fpe_complete_only_when_every_run_counted():
    assert fpe_coverage(CLEAN, [COUNTED, COUNTED]) == (0, False)


@pytest.mark.parametrize(("summary", "counters", "missing"), [
    # 缺快照的运行按 0 累计，不能当完整总量（12-07 Codex 审查必修）
    (CLEAN, [COUNTED, {"snapshot_available": False, "flops": None}], 1),
    ({**CLEAN, "partial_runs": ["00002"]}, [COUNTED, COUNTED], 0),
    ({**CLEAN, "timed_out_runs": ["00005"]}, [COUNTED], 0),
    ({**CLEAN, "known_uncounted_subprocess_runs": ["00005"]}, [COUNTED], 0),
    # 只有一次运行退出码和原实验不同、其余运行都齐全且有最终快照，也要标缺口（12-07 Codex 第二轮审查）
    ({**CLEAN, "exit_code_mismatch_runs": ["00006"]}, [COUNTED, {"snapshot_available": True, "flops": 0}], 0),
])
def test_fpe_known_gap_when_any_run_diverges(summary, counters, missing):
    assert fpe_coverage(summary, counters) == (missing, True)
