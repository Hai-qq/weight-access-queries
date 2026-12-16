"""单元测试：冗余族双侧界（analyze_tight_bounds）的公式，手算小例子和退化情形。"""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_tight_bounds as atb  # noqa: E402


@pytest.mark.parametrize("U,r,d,s,T", [(18, 2, 6, 12, 0), (61, 5, 10, 50, 300), (4, 3, 1, 3, 7)])
def test_genie_m1_equals_first_signal(U, r, d, s, T):
    """m = 1 时定理 L 退回首信号界（C(0, d) = 0，d >= 1）。"""
    Hp = r * U
    expected = (T + 1) * U * math.comb(s, r) / math.comb(Hp, r)
    assert atb.bound_genie_m(U, r, d, Hp, s, T, 1) == pytest.approx(expected, rel=1e-9)
    assert atb.bound_first_signal(U, r, Hp, s, T) == pytest.approx(min(1.0, expected), rel=1e-9)


def test_genie_bound_monotone_and_not_above_first_signal():
    U, r, d, s = 61, 5, 10, 50
    Hp = r * U
    prev = 0.0
    for T in (0, 10, 100, 300, 682, 1000, 3000):
        value, m = atb.bound_genie(U, r, d, Hp, s, T)
        assert value >= prev - 1e-15
        assert value <= atb.bound_first_signal(U, r, Hp, s, T) + 1e-15
        assert 1 <= m <= U
        prev = value


def test_hit_probability_small_cases():
    assert atb.hit_probability(1, 3, 3) == 1
    # 4 个单元分成 2 组，均匀抽 2 个：恰好抽中某一组的概率 2 / C(4,2)
    assert atb.hit_probability(2, 2, 2) == Fraction(1, 3)
    # 池子不大于 s 时整池都被抽中
    assert atb.hit_probability(3, 2, 10) == 1


def test_upper_bound_hand_example():
    """U=2, r=2, d=1, s=2：采样 1/(1/3) + (1/2)/1 = 3.5；定位 2*1*(1*3/2) = 3。"""
    sampling, localization = atb.upper_bound_parts(2, 2, 1, 2)
    assert sampling == pytest.approx(3.5)
    assert localization == pytest.approx(3.0)


def test_exact_small_instance_respects_lower_bound():
    """U=2, r=2, d=1, s=2 的最优成功概率（手算：1/6, 1/2, 5/6, 1）不超过定理 L。"""
    optimal = [Fraction(1, 6), Fraction(1, 2), Fraction(5, 6), Fraction(1)]
    for n, p in enumerate(optimal, start=1):
        value, _ = atb.bound_genie(2, 2, 1, 4, 2, n - 1)
        assert float(p) <= value + 1e-12
    # 手算 BL(0) = 1/3、BL(1) = 2/3、BL(2) = 1，所以 LB_E = 2/3 + 1/3 = 1（漏掉 T=0 项会变成 1/3）；
    # 它不超过最优期望（成功前查询数 = 0*1/6 + 1*1/3 + 2*1/3 + 3*1/6 = 1.5）
    assert atb.bound_genie(2, 2, 1, 4, 2, 0)[0] == pytest.approx(1 / 3)
    assert atb.bound_genie(2, 2, 1, 4, 2, 1)[0] == pytest.approx(2 / 3)
    assert atb.lower_bound_expected(2, 2, 1, 4, 2) == pytest.approx(1.0)
    assert atb.lower_bound_expected(2, 2, 1, 4, 2) <= 1.5 + 1e-12


def test_lower_bound_tau_is_a_bound_not_the_optimum():
    """LB(τ) 只是下界：τ=0.9 时界在 T=2 就到 1，但最优算法 T=2 时成功率只有 5/6，要到 T=3。"""
    optimal_by_T = [Fraction(1, 6), Fraction(1, 2), Fraction(5, 6), Fraction(1)]
    actual = next(T for T, p in enumerate(optimal_by_T) if p >= Fraction(9, 10))
    lb = atb.lower_bound_tau(2, 2, 1, 4, 2, 0.9)
    assert (lb, actual) == (2, 3)
    assert lb <= actual


def test_lower_bound_tau_is_first_crossing():
    U, r, d, s = 61, 5, 10, 50
    Hp = r * U
    t = atb.lower_bound_tau(U, r, d, Hp, s, 0.5)
    assert atb.bound_genie(U, r, d, Hp, s, t)[0] >= 0.5
    assert t == 0 or atb.bound_genie(U, r, d, Hp, s, t - 1)[0] < 0.5


def test_zero_sum_and_distinct_checks():
    assert atb.zero_sum_free([[1, 0, 2], [0, 1, 0]])
    assert not atb.zero_sum_free([[1, 0, 2], [-1, 0, -2]])
    assert not atb.zero_sum_free([[1, 1, 0], [-1, 0, 0], [0, -1, 0]])
    assert atb.distinct_nonzero_rows([[1, 0], [0, 1]])
    assert not atb.distinct_nonzero_rows([[1, 0], [1, 0]])
    assert not atb.distinct_nonzero_rows([[0, 0], [0, 1]])


def _render_row(family: str, ok: bool, total: float | None) -> dict:
    return {
        "S": "S2", "R": family, "r": 2, "dataset": "redundant", "U": 4, "d": 1, "Hp": 8, "s": 2,
        "prop1_tau_half": 0.0, "lb_half": 1, "lb_0.9": 2, "lb_expected": 1.0, "mean_field": 3.0,
        "ub_sampling": None if total is None else total / 2, "ub_localization": None if total is None else total / 2,
        "ub_total": total, "theorem_u_ok": ok, "E_rank": 4, "E_rows": 4, "grouped_rank": 4, "n_grouped": 4,
    }


def test_upper_bound_only_from_tasks_meeting_premise():
    """定理 U 的前提不成立的任务不算上界、不进中位；整格都不成立时写明。"""
    rows = [_render_row("R1", True, 10.0), _render_row("R1", False, None), _render_row("R0", False, None)]
    text = atb.render(rows, {})
    r1 = next(line for line in text.splitlines() if line.startswith("S2 R1 r=2"))
    r0 = next(line for line in text.splitlines() if line.startswith("S2 R0 r=2"))
    assert "5 / 5 / 10 [10, 10]（1/2 个任务）" in r1
    assert "—（前提不成立）" in r0
    assert "E 满秩" not in text and "满行秩：3/3" in text


def test_both_constructed_families_are_covered():
    assert atb.FAMILIES == ("R0", "R1")
