"""单元测试：陷阱自然发生率（analyze_trap_incidence），合成数据为主，另用本地真实数据守住已报告的计数。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_trap_incidence as ati  # noqa: E402


def _win(weakest: float, score: float) -> dict:
    return {
        "window": "pat_011@0",
        "weakest_true": weakest,
        "impostor": 9,
        "impostor_score": score,
        "margin": round(score - weakest, 4),
    }


def _cand(task_id: str, i: int, *, ok: bool = True, disguised: int = 0, kept: int = 0,
          windows_detail: list[dict] | None = None) -> dict:
    rec = {"task_id": task_id, "i": i, "width": 1.0, "seed": i, "ok": ok, "sec": 1}
    if not ok:
        rec["err"] = "training failed"
        return rec
    detail = windows_detail or [_win(0.95, 0.3)]
    rec.update(file=f"{task_id}_s{i}.pkl", auc=1.0, windows=len(detail), disguised=disguised,
               kept_impostor=kept, decoy_impostor=0,
               max_impostor_margin=max(w["margin"] for w in detail), windows_detail=detail)
    return rec


def test_wilson_known_values():
    lo, hi = ati.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = ati.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    assert all(x != x for x in ati.wilson(0, 0))  # n=0 返回 nan


def test_candidate_flags_separate_tied_and_strong():
    clean = _cand("red_S2_RT_r1_01", 0)
    camo = _cand("red_S2_RT_r2_01", 1, disguised=1, windows_detail=[_win(0.2, 0.6)])
    tied_weak = _cand("red_S2_RT_r1_01", 2, kept=1, windows_detail=[_win(0.6, 0.65)])
    strong = _cand("red_S2_RT_r1_01", 3, kept=1, windows_detail=[_win(0.6, 0.75)])

    assert not any(ati.candidate_flags(clean, 0.1).values())
    f = ati.candidate_flags(camo, 0.1)
    # 伪装窗口里最弱真副本 < 0.5，不算强冒充
    assert f["camouflage"] and f["any_trap"] and not f["strong_impostor"]
    f = ati.candidate_flags(tied_weak, 0.1)
    assert f["tied_impostor"] and f["any_trap"] and not f["strong_impostor"]
    assert ati.candidate_flags(tied_weak, 0.0)["strong_impostor"]
    assert ati.candidate_flags(strong, 0.1)["strong_impostor"]


def test_summary_counts_failed_rows_and_weights_specs_equally():
    rows = (
        [_cand("red_S2_RT_r1_01", i, disguised=int(i < 1)) for i in range(10)]  # 规格 01：1/10 伪装
        + [_cand("red_S2_RT_r1_02", i, disguised=int(i < 1)) for i in range(2)]  # 规格 02：1/2 伪装
        + [_cand("red_S2_RT_r1_02", 99, ok=False)]
    )
    ok = [r for r in rows if r.get("ok")]
    out = ati.summarize_candidates(rows, ok, 0.1)
    assert out["cells"][(1, 2)]["n_trained"] == 3 and out["cells"][(1, 2)]["n_ok"] == 2
    by_r = out["by_r"][1]
    assert by_r["pooled"]["camouflage"]["k"] == 2 and by_r["pooled"]["camouflage"]["n"] == 12
    assert by_r["spec_equal"]["camouflage"]["p"] == pytest.approx((0.1 + 0.5) / 2)


def test_duplicate_key_rejected(tmp_path):
    path = tmp_path / "c.jsonl"
    rec = _cand("red_S2_RT_r1_01", 0)
    path.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        ati.load_candidates(path)


def test_main_writes_outputs_without_standard(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text("\n".join(json.dumps(_cand("red_S2_RT_r2_03", i)) for i in range(3)) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    ati.main(["--cand", str(path), "--out", str(out), "--no-standard"])
    payload = json.loads((out / "incidence.json").read_text(encoding="utf-8"))
    assert payload["n_ok"] == 3 and payload["standard"] is None
    assert "r=2 规格 03" in (out / "summary.txt").read_text(encoding="utf-8")


@pytest.mark.skipif(not ati.DEFAULT_CAND.is_file(), reason="本地没有候选清单")
def test_real_candidate_pool_counts():
    """守住 12-03 报告的候选池计数（661 个通过验证；r=1 宽口径 64/597，r=2 伪装 8/64）。"""
    rows, ok = ati.load_candidates(ati.DEFAULT_CAND)
    assert len(rows) == 803 and len(ok) == 661
    by_r = ati.summarize_candidates(rows, ok, 0.1)["by_r"]
    assert (by_r[1]["pooled"]["any_trap"]["k"], by_r[1]["n_ok"]) == (64, 597)
    assert (by_r[1]["pooled"]["strong_impostor"]["k"]) == 13
    assert (by_r[2]["pooled"]["camouflage"]["k"], by_r[2]["n_ok"]) == (8, 64)


@pytest.mark.skipif(not (ROOT / "data/redundant/summary.json").is_file(), reason="本地没有标准集")
def test_standard_set_reproduces_21_of_80():
    std = ati.summarize_standard(ati.standard_set_flags(0.1))
    assert (std["all"]["any_trap"]["k"], std["all"]["n_versions"]) == (21, 80)
    assert std["all"]["natural_any"]["k"] == 9
    assert std["all"]["decoy_impostor_versions"] == 12


def test_negative_zero_margin_is_not_a_strong_impostor(tmp_path):
    """12-03 审查：候选 red_S2_RT_r1_01 i=354 的一个窗口冒充者略低于最弱真副本，四舍五入后存成 -0.0。"""
    win = {"window": "pat_011@1", "weakest_true": 0.6474, "impostor": 17, "impostor_score": 0.6474, "margin": -0.0}
    path = tmp_path / "c.jsonl"
    path.write_text(json.dumps(_cand("red_S2_RT_r1_01", 354, windows_detail=[win])) + "\n", encoding="utf-8")
    assert '"margin": -0.0' in path.read_text(encoding="utf-8")
    rows, ok = ati.load_candidates(path)
    assert ok[0]["windows_detail"][0]["margin"] < 0
    assert not ati.candidate_flags(ok[0], 0.0)["strong_impostor"]
    cell = ati.summarize_candidates(rows, ok, 0.1)["cells"][(1, 1)]
    assert cell["strong_by_margin"]["0"]["k"] == 0
    assert cell["batch_classes"] == {"clean": 1}
    # 真正的 0（冒充者和最弱真副本相等）仍算
    tie = {**win, "margin": 0.0}
    assert ati.fix_negative_zero([tie])[0]["margin"] == 0.0


def test_candidate_file_must_be_s2_rt(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text(json.dumps(_cand("red_S4_RT_r1_03", 0)) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="S2 RT"):
        ati.load_candidates(path)


def test_equal_weight_interval_hand_example():
    """两格 1/10 和 1/2：等权 0.3；方差 [(3/14)(11/14)/14 + (3/6)(3/6)/6] / 4。"""
    p, lo, hi = ati.equal_weight_interval([(1, 10), (1, 2)])
    var = ((3 / 14) * (11 / 14) / 14 + 0.25 / 6) / 4
    assert p == pytest.approx(0.3)
    assert lo == pytest.approx(max(0.0, 0.3 - ati.Z95 * var ** 0.5))
    assert hi == pytest.approx(0.3 + ati.Z95 * var ** 0.5)
    # 全是 0 的格子区间不退化成一个点
    p, lo, hi = ati.equal_weight_interval([(0, 20), (0, 30)])
    assert p == 0.0 and lo == 0.0 and hi > 0.0
