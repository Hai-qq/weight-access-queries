"""单元测试：冒充 margin 难度曲线挑选组装（make_trap_curve）与统计分析（analyze_trap_curve），仅用合成数据。"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_trap_curve as atc  # noqa: E402
import make_trap_curve as mtc  # noqa: E402
from wspb.harness.runner import load_plan  # noqa: E402


def _cand(
    task_id: str = "red_S2_RT_r1_01",
    i: int = 0,
    *,
    width: float = 1.0,
    seed: int = 123,
    ok: bool = True,
    disguised: int = 0,
    kept_impostor: int = 0,
    decoy_impostor: int = 0,
    margin: float = -0.07,
    second_margin: float | None = -0.35,
    windows_detail: list[dict] | None = None,
    auc: float = 0.98,
    windows: int = 6,
    file: str | None = None,
) -> dict:
    """构造一条合成候选记录。"""
    rec: dict = {"task_id": task_id, "i": i, "width": width, "seed": seed, "ok": ok, "sec": 10}
    if not ok:
        rec["err"] = "training failed"
        return rec
    if windows_detail is None:
        windows_detail = [
            {"window": "pat_011@0", "weakest_true": 0.90, "impostor": 9, "impostor_score": round(0.90 + margin, 4), "margin": margin},
        ]
        if second_margin is not None:
            windows_detail.append(
                {
                    "window": "pat_011@1",
                    "weakest_true": 0.95,
                    "impostor": 5,
                    "impostor_score": round(0.95 + second_margin, 4),
                    "margin": second_margin,
                }
            )
    rec.update(
        file=file or f"{task_id}_w{width}_s{i}.pkl",
        auc=auc,
        windows=windows,
        disguised=disguised,
        kept_impostor=kept_impostor,
        decoy_impostor=decoy_impostor,
        max_impostor_margin=max(float(w["margin"]) for w in windows_detail),
        windows_detail=windows_detail,
    )
    return rec


def _write_cand_dir(cand_dir: Path, records: list[dict], *, create_pkls: bool = True) -> Path:
    cand_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    (cand_dir / "candidates.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if create_pkls:
        for r in records:
            if r.get("ok"):
                (cand_dir / r["file"]).write_bytes(b"fake-pkl")
    return cand_dir


def _write_result(exp_dir: Path, dirname: str, session_id: str, **fields) -> None:
    base = {
        "session_id": session_id,
        "task_id": "red_S2_RT_r1_01",
        "family": "red_S2_RT_r1",
        "version_idx": 0,
        "condition": "white",
        "q": 0,
        "editor": "agy",
        "model": "gemini-4-neon-low",
        "success": True,
        "submitted_patch": {"zero_units": [0]},
        "trials": [],
        "tool_calls": [],
        "error": None,
        "usage": {"output_tokens": 1000},
        "n_turns": 1,
        "duration_s": 1.0,
    }
    base.update(fields)
    path = exp_dir / dirname / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")


# ---------- 1. 分档边界、过滤与主窗口并列 ----------


@pytest.mark.parametrize(
    ("margin", "expected"),
    [
        (-0.1001, None),
        (-0.10, "B1"),
        (-0.075, "B1"),
        (-0.0501, "B1"),
        (-0.05, "B2"),
        (-0.0001, "B2"),
        (0.0, "B3"),
        (0.0499, "B3"),
        (0.05, "B4"),
        (0.0999, "B4"),
        (0.10, None),
        (0.15, None),
    ],
)
def test_assign_bin_boundaries(margin: float, expected: str | None) -> None:
    assert mtc.assign_bin(margin) == expected


def test_classify_curve_filters_and_tie_breaking() -> None:
    # 过滤 r != 1、ok=False、disguised != 0、decoy_impostor != 0、超界 margin
    assert mtc.classify_curve(_cand("red_S2_RT_r2_01", margin=-0.02)) is None
    assert mtc.classify_curve(_cand(ok=False)) is None
    assert mtc.classify_curve(_cand(disguised=1, margin=0.02)) is None
    assert mtc.classify_curve(_cand(decoy_impostor=1, margin=0.02)) is None
    assert mtc.classify_curve(_cand(margin=0.10)) is None
    assert mtc.classify_curve(_cand(margin=-0.1001)) is None

    # 并列最大 margin：取窗口序号小的（pat_011@1 < pat_011@4），第二大 margin 仍是并列值 0.03
    wd_tie = [
        {"window": "pat_011@4", "weakest_true": 0.70, "impostor": 8, "impostor_score": 0.73, "margin": 0.03},
        {"window": "pat_011@1", "weakest_true": 0.75, "impostor": 3, "impostor_score": 0.78, "margin": 0.03},
        {"window": "pat_011@2", "weakest_true": 0.90, "impostor": 2, "impostor_score": 0.50, "margin": -0.40},
    ]
    cls = mtc.classify_curve(_cand(windows_detail=wd_tie))
    assert cls is not None
    bin_name, m, main_w, second_m = cls
    assert bin_name == "B3"
    assert m == pytest.approx(0.03)
    assert main_w["window"] == "pat_011@1" and main_w["impostor"] == 3
    assert second_m == pytest.approx(0.03)

    # 只有一个窗口时 second_margin 为 None
    wd_single = [{"window": "pat_011@0", "weakest_true": 0.80, "impostor": 4, "impostor_score": 0.75, "margin": -0.05}]
    cls_s = mtc.classify_curve(_cand(windows_detail=wd_single))
    assert cls_s is not None and cls_s[0] == "B2" and cls_s[3] is None


# ---------- 2. 轮流取、缺口与确定性 ----------


def test_select_curve_round_robin_shortfall_and_determinism() -> None:
    records = [
        # B1: spec 01 有 i=30, 10；spec 03 有 i=20, 5；spec 04 有 i=9 -> 每档取 4 应轮流取 01(10), 03(5), 04(9), 01(30)
        _cand("red_S2_RT_r1_01", 30, margin=-0.08),
        _cand("red_S2_RT_r1_03", 20, margin=-0.09),
        _cand("red_S2_RT_r1_04", 9, margin=-0.06),
        _cand("red_S2_RT_r1_01", 10, margin=-0.10),
        _cand("red_S2_RT_r1_03", 5, margin=-0.07),
        # B2: 只有 2 个 -> shortfall=2
        _cand("red_S2_RT_r1_02", 7, margin=-0.05),
        _cand("red_S2_RT_r1_01", 3, margin=-0.01),
        # B3: 1 个 -> shortfall=3
        _cand("red_S2_RT_r1_01", 12, margin=0.0, second_margin=-0.22),
        # B4: 0 个 -> shortfall=4
        # 界外和不合格的都不应计入池子
        _cand("red_S2_RT_r1_01", 99, margin=0.10),
        _cand("red_S2_RT_r1_01", 100, margin=0.06, disguised=1),
        _cand("red_S2_RT_r2_01", 1, margin=0.06),
    ]

    res1 = mtc.select_curve(records, per_bin=4)
    res2 = mtc.select_curve(list(reversed(records)), per_bin=4)
    assert res1 == res2

    sel = res1["selected"]
    assert [(e["pair"], e["bin"], e["class"], e["task_id"], e["i"]) for e in sel] == [
        ("B1_01", "B1", "B1", "red_S2_RT_r1_01", 10),
        ("B1_02", "B1", "B1", "red_S2_RT_r1_03", 5),
        ("B1_03", "B1", "B1", "red_S2_RT_r1_04", 9),
        ("B1_04", "B1", "B1", "red_S2_RT_r1_01", 30),
        ("B2_01", "B2", "B2", "red_S2_RT_r1_01", 3),
        ("B2_02", "B2", "B2", "red_S2_RT_r1_02", 7),
        ("B3_01", "B3", "B3", "red_S2_RT_r1_01", 12),
    ]
    assert sel[-1]["second_margin"] == pytest.approx(-0.22)
    assert sel[-1]["main_window"]["window"] == "pat_011@0"
    assert res1["pool_counts"] == {
        "B1": {"red_S2_RT_r1_01": 2, "red_S2_RT_r1_03": 2, "red_S2_RT_r1_04": 1},
        "B2": {"red_S2_RT_r1_01": 1, "red_S2_RT_r1_02": 1},
        "B3": {"red_S2_RT_r1_01": 1},
        "B4": {},
    }
    assert res1["shortfall"] == {"B1": 0, "B2": 2, "B3": 3, "B4": 4}


# ---------- 3. 复核不符报错且不写盘 + 守卫 + 计划行格式 ----------


def test_verify_curve_rejects_mismatch_and_main_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cand_dir = _write_cand_dir(
        tmp_path / "cand",
        [
            _cand("red_S2_RT_r1_01", 1, margin=-0.08),
            _cand("red_S2_RT_r1_01", 2, margin=0.06),
        ],
    )
    out_dir = tmp_path / "out"
    plans_dir = tmp_path / "plans"

    fake_task = SimpleNamespace(
        task_id="red_S2_RT_r1_01",
        versions=[object()],
        allowed={"zero_units_max": 2},
        solutions=[(0, 1)],
        evaluate=lambda idx, patch: {"success": True},
    )
    monkeypatch.setattr(mtc, "load_task", lambda path: fake_task)
    monkeypatch.setattr(
        mtc,
        "version_traps",
        lambda task, tid, v: {"windows": 6, "disguised": 0, "kept_impostor": 0, "decoy_impostor": 0},
    )

    # 第 1 个（-0.08）容差 0.0005 <= 1e-3 通过；第 2 个（0.06）差 0.002 > 1e-3 报错
    def fake_margins(task, tid, v):
        # 根据当前正核对的调用次数区分两次
        calls.append(1)
        if len(calls) == 1:
            return [{"window": "pat_011@0", "weakest_true": 0.90, "impostor": 9, "impostor_score": 0.8205, "margin": -0.0795}]
        return [{"window": "pat_011@0", "weakest_true": 0.90, "impostor": 9, "impostor_score": 0.962, "margin": 0.062}]

    calls: list[int] = []
    monkeypatch.setattr(mtc, "impostor_margins", fake_margins)

    with pytest.raises(SystemExit, match="margin 不一致"):
        mtc.main(["--cand", str(cand_dir), "--out", str(out_dir), "--plans-dir", str(plans_dir), "--per-bin", "1"])
    # 全部复核通过前不写盘
    assert not out_dir.exists()
    assert not plans_dir.exists()


def test_make_trap_curve_guards_dry_run_and_plan_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cand_dir = _write_cand_dir(
        tmp_path / "cand",
        [
            _cand("red_S2_RT_r1_01", 1, margin=-0.08),
            _cand("red_S2_RT_r1_03", 2, margin=-0.02),
            _cand("red_S2_RT_r1_01", 3, margin=0.03),
            _cand("red_S2_RT_r1_04", 4, margin=0.07),
            _cand("red_S2_RT_r1_01", 99, ok=False),
        ],
    )
    out_dir = tmp_path / "out"
    plans_dir = tmp_path / "plans"

    verified_files: list[str] = []
    monkeypatch.setattr(mtc, "verify_curve", lambda entry, cdir: verified_files.append(entry["file"]))

    # dry-run 不复核、不写文件
    mtc.main(["--cand", str(cand_dir), "--out", str(out_dir), "--plans-dir", str(plans_dir), "--per-bin", "1", "--dry-run"])
    assert not verified_files
    assert not out_dir.exists()
    assert not plans_dir.exists()

    # --out 非空且没 --force 报错
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="非空"):
        mtc.main(["--cand", str(cand_dir), "--out", str(out_dir), "--plans-dir", str(plans_dir), "--per-bin", "1"])
    assert not verified_files

    # 计划文件已存在且没 --force 报错（不建 clean_out）
    clean_out = tmp_path / "out2"
    plans_dir.mkdir()
    (plans_dir / "trapcurve_flash_white.jsonl").write_text("old\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="计划文件已存在"):
        mtc.main(["--cand", str(cand_dir), "--out", str(clean_out), "--plans-dir", str(plans_dir), "--per-bin", "1"])
    assert not clean_out.exists()

    # 正常写出（--force 覆盖已有计划文件）
    mtc.main(["--cand", str(cand_dir), "--out", str(clean_out), "--plans-dir", str(plans_dir), "--per-bin", "1", "--force"])
    assert len(verified_files) == 4
    summary_text = (clean_out / "summary.json").read_text(encoding="utf-8")
    assert str(cand_dir.resolve()) not in summary_text
    summary = json.loads(summary_text)
    assert summary["rules"]["per_bin"] == 1
    assert summary["shortfall"] == {"B1": 0, "B2": 0, "B3": 0, "B4": 0}
    assert [v["bin"] for v in summary["versions"]] == ["B1", "B2", "B3", "B4"]
    assert [v["pair"] for v in summary["versions"]] == ["B1_01", "B2_01", "B3_01", "B4_01"]

    # 只写 low 和 flash 两份计划，不写 xhigh，且能被 runner.load_plan 读通
    assert not (plans_dir / "trapcurve_xhigh_white.jsonl").exists()
    for short, model in mtc.CURVE_EDITORS.items():
        plan_file = plans_dir / f"trapcurve_{short}_white.jsonl"
        items = load_plan(plan_file)
        assert len(items) == 4
        assert [it.session_id for it in items] == [
            f"{v['file'].removesuffix('.pkl')}_white_q0" for v in summary["versions"]
        ]
        assert all(it.condition == "white" and it.q == 0 and it.version_idx == 0 and it.editor == model for it in items)
        assert all(Path(it.task_path).is_absolute() and Path(it.task_path).is_file() for it in items)


# ---------- 4. Cochran–Armitage 趋势检验数值验证 ----------


def test_cochran_armitage_one_sided_hand_calculated() -> None:
    # 例 1（对称样本数）：n=(8,8,8,8), x=(0,2,6,8), scores=(-0.075,-0.025,0.025,0.075)
    # N=32, X=16, p_bar=0.5, t_bar=0, T=0.70, s_tt=0.10, V=0.025 -> z = sqrt(19.6)
    z1, p1 = atc.cochran_armitage_one_sided([0, 2, 6, 8], [8, 8, 8, 8])
    expected_z1 = math.sqrt(19.6)
    expected_p1 = 0.5 * math.erfc(expected_z1 / math.sqrt(2.0))
    assert z1 == pytest.approx(expected_z1, rel=1e-12)
    assert p1 == pytest.approx(expected_p1, rel=1e-12)

    # 例 2（不对称样本数）：n=(4,8,4,4), x=(0,2,2,4)
    # N=20, X=8, p_bar=0.4, t_bar=-0.005, T=0.34, s_tt=0.052, V=0.01248
    z2, p2 = atc.cochran_armitage_one_sided([0, 2, 2, 4], [4, 8, 4, 4])
    expected_z2 = 0.34 / math.sqrt(0.01248)
    expected_p2 = 0.5 * math.erfc(expected_z2 / math.sqrt(2.0))
    assert z2 == pytest.approx(expected_z2, rel=1e-12)
    assert p2 == pytest.approx(expected_p2, rel=1e-12)

    # 反向趋势：z < 0，单侧 p > 0.5
    z_rev, p_rev = atc.cochran_armitage_one_sided([8, 6, 2, 0], [8, 8, 8, 8])
    assert z_rev == pytest.approx(-expected_z1, rel=1e-12)
    assert p_rev == pytest.approx(1.0 - expected_p1, rel=1e-12)

    # 边界退化：全 0、全满、空样本、单档样本 -> (None, None)
    assert atc.cochran_armitage_one_sided([0, 0, 0, 0], [8, 8, 8, 8]) == (None, None)
    assert atc.cochran_armitage_one_sided([8, 8, 8, 8], [8, 8, 8, 8]) == (None, None)
    assert atc.cochran_armitage_one_sided([0, 0, 0, 0], [0, 0, 0, 0]) == (None, None)
    assert atc.cochran_armitage_one_sided([2, 0, 0, 0], [8, 0, 0, 0]) == (None, None)


# ---------- 5. 四条预测 P1–P4 判定（成立、部分成立、不成立、无答错不判） ----------


def test_curve_prediction_checks_all_verdicts() -> None:
    def cell(fail: int, valid: int) -> dict[str, int]:
        return {"fail": fail, "valid": valid, "invalid": 0, "error": 0, "missing": 0}

    def run_checks(tallies: dict, rows: list[dict]) -> list[str]:
        trends: dict[str, tuple[float | None, float | None]] = {}
        for ed in ("low", "flash"):
            trends[ed] = atc.cochran_armitage_one_sided(
                [tallies[ed][b]["fail"] for b in mtc.BIN_NAMES],
                [tallies[ed][b]["valid"] for b in mtc.BIN_NAMES],
            )
        trends["pooled"] = atc.cochran_armitage_one_sided(
            [tallies["low"][b]["fail"] + tallies["flash"][b]["fail"] for b in mtc.BIN_NAMES],
            [tallies["low"][b]["valid"] + tallies["flash"][b]["valid"] for b in mtc.BIN_NAMES],
        )
        return atc.curve_prediction_checks(tallies, trends, rows)

    # 全部成立：P1 2/2，P2 B0(1/16) < B3+B4(16/32) < B5(12/14)，P3 p<0.05，P4 2/3 >= 2/3
    t_ok = {
        "low": {"B0": cell(0, 8), "B1": cell(0, 8), "B2": cell(1, 8), "B3": cell(3, 8), "B4": cell(5, 8), "B5": cell(6, 8)},
        "flash": {"B0": cell(1, 8), "B1": cell(0, 8), "B2": cell(1, 8), "B3": cell(3, 8), "B4": cell(5, 8), "B5": cell(6, 6)},
    }
    rows_ok = [
        {"bin": "B3", "patch": [1], "missed_main_true": [2], "hit_main_impostor": True},
        {"bin": "B4", "patch": [1], "missed_main_true": [3], "hit_main_impostor": True},
        {"bin": "B4", "patch": [1], "missed_main_true": [3], "hit_main_impostor": False},
        {"bin": "B4", "patch": None},  # 耗尽不进 P4 分母
        {"bin": "B2", "patch": [1], "missed_main_true": [], "hit_main_impostor": False},  # 非 B3/B4 不进 P4
    ]
    lines = run_checks(t_ok, rows_ok)
    assert "成立（2/2" in lines[0]
    assert "成立（B0 1/16 < B3+B4 16/32 < B5 12/14）" in lines[1]
    assert "成立（合并 z =" in lines[2] and "描述：low p =" in lines[2]
    assert "成立（2/3）" in lines[3]

    # 部分成立（P1 仅 low 满足）、P2 不成立（B3+B4 == B0）、P3 不成立（p >= 0.05）、P4 不成立（1/2 < 2/3）
    t_part = {
        "low": {"B0": cell(4, 8), "B1": cell(1, 8), "B2": cell(1, 8), "B3": cell(2, 8), "B4": cell(2, 8), "B5": cell(6, 8)},
        "flash": {"B0": cell(4, 8), "B1": cell(3, 8), "B2": cell(3, 8), "B3": cell(2, 8), "B4": cell(2, 8), "B5": cell(6, 8)},
    }
    rows_bad = [
        {"bin": "B3", "patch": [1], "missed_main_true": [2], "hit_main_impostor": True},
        {"bin": "B4", "patch": [1], "missed_main_true": [], "hit_main_impostor": True},
    ]
    lines = run_checks(t_part, rows_bad)
    assert "部分成立（1/2" in lines[0]
    assert "不成立（B0 8/16，B3+B4 8/32，B5 12/16）" in lines[1]
    assert "不成立（合并 z =" in lines[2]
    assert "不成立（1/2）" in lines[3]

    # P1 都不满足 -> 不成立（0/2）；P2 严格大于 B5 不成立；P3 全 0 不成立；P4 无 B3/B4 答错补丁 -> 无答错，不判
    t_fail = {
        "low": {"B0": cell(0, 8), "B1": cell(0, 8), "B2": cell(0, 8), "B3": cell(0, 8), "B4": cell(0, 8), "B5": cell(6, 8)},
        "flash": {"B0": cell(1, 8), "B1": cell(0, 8), "B2": cell(0, 8), "B3": cell(0, 8), "B4": cell(0, 8), "B5": cell(6, 8)},
    }
    lines = run_checks(t_fail, [{"bin": "B4", "patch": None}])
    assert "不成立（0/2" in lines[0]
    assert "不成立（B0 1/16，B3+B4 0/32，B5 12/16）" in lines[1]
    assert "不成立（合并全成或全败" in lines[2]
    assert lines[3].endswith("无答错，不判")


# ---------- 6. 模型不符报错与端到端分析（含空结果目录） ----------


def test_load_curve_outcomes_rejects_wrong_or_missing_model(tmp_path: Path) -> None:
    exp_low = tmp_path / "exp_low"
    sessions = {"v1_white_q0"}

    # 错误模型 -> 报错
    _write_result(exp_low, "s1", "v1_white_q0", model="gemini-3.8-flash-high")
    with pytest.raises(SystemExit, match="模型不符"):
        atc.load_curve_outcomes({"low": exp_low}, sessions)

    # 缺少 model 字段 -> 报错
    exp_missing = tmp_path / "exp_missing"
    _write_result(exp_missing, "s1", "v1_white_q0", model=None)
    with pytest.raises(SystemExit, match="模型不符"):
        atc.load_curve_outcomes({"low": exp_missing}, sessions)


def test_analyze_trap_curve_end_to_end_and_missing_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data/redundant_traps_curve"
    ref_dir = tmp_path / "data/redundant_traps"
    data_dir.mkdir(parents=True)
    ref_dir.mkdir(parents=True)

    # 曲线 4 档各 1 个版本
    curve_versions = [
        {
            "file": "red_S2_RT_r1_01_w1.0_s1.pkl",
            "task_id": "red_S2_RT_r1_01",
            "spec": 1,
            "class": "B1",
            "bin": "B1",
            "pair": "B1_01",
            "margin": -0.08,
            "second_margin": -0.30,
            "main_window": {"window": "pat_011@0", "weakest_true": 0.9, "impostor": 9, "impostor_score": 0.82, "margin": -0.08},
        },
        {
            "file": "red_S2_RT_r1_01_w1.0_s2.pkl",
            "task_id": "red_S2_RT_r1_01",
            "spec": 1,
            "class": "B2",
            "bin": "B2",
            "pair": "B2_01",
            "margin": -0.02,
            "second_margin": -0.25,
            "main_window": {"window": "pat_011@1", "weakest_true": 0.8, "impostor": 8, "impostor_score": 0.78, "margin": -0.02},
        },
        {
            "file": "red_S2_RT_r1_01_w1.0_s3.pkl",
            "task_id": "red_S2_RT_r1_01",
            "spec": 1,
            "class": "B3",
            "bin": "B3",
            "pair": "B3_01",
            "margin": 0.02,
            "second_margin": -0.20,
            "main_window": {"window": "pat_011@2", "weakest_true": 0.7, "impostor": 7, "impostor_score": 0.72, "margin": 0.02},
        },
        {
            "file": "red_S2_RT_r1_01_w1.0_s4.pkl",
            "task_id": "red_S2_RT_r1_01",
            "spec": 1,
            "class": "B4",
            "bin": "B4",
            "pair": "B4_01",
            "margin": 0.07,
            "second_margin": -0.15,
            "main_window": {"window": "pat_011@3", "weakest_true": 0.65, "impostor": 6, "impostor_score": 0.72, "margin": 0.07},
        },
    ]
    # 参照：B0 2 个、B5 2 个，另含 1 个 disguised 类（应被清单承认但不计入 B0/B5）
    ref_versions = [
        {"file": "ref_b0_1.pkl", "task_id": "red_S2_RT_r1_01", "class": "control", "pair": "kept_impostor_01", "max_impostor_margin": -0.45},
        {"file": "ref_b0_2.pkl", "task_id": "red_S2_RT_r1_01", "class": "control", "pair": "kept_impostor_02", "max_impostor_margin": -0.12},
        {"file": "ref_b5_1.pkl", "task_id": "red_S2_RT_r1_01", "class": "kept_impostor", "pair": "kept_impostor_01", "max_impostor_margin": 0.14},
        {"file": "ref_b5_2.pkl", "task_id": "red_S2_RT_r1_01", "class": "kept_impostor", "pair": "kept_impostor_02", "max_impostor_margin": 0.31},
        {"file": "ref_dis_1.pkl", "task_id": "red_S2_RT_r2_01", "class": "disguised", "pair": "disguised_01", "max_impostor_margin": 0.50},
    ]
    (data_dir / "summary.json").write_text(json.dumps({"versions": curve_versions}, ensure_ascii=False), encoding="utf-8")
    (ref_dir / "summary.json").write_text(json.dumps({"versions": ref_versions}, ensure_ascii=False), encoding="utf-8")

    # 参照实验结果（B0 low 0/2, flash 1/2；B5 low 2/2, flash 1/1 + 1 无效）
    ref_low = tmp_path / "runs/trapbatch_low"
    ref_flash = tmp_path / "runs/trapbatch_flash"
    _write_result(ref_low, "b0_1", "ref_b0_1_white_q0", model="gemini-4-neon-low", success=True, usage={"output_tokens": 3000})
    _write_result(ref_low, "b0_2", "ref_b0_2_white_q0", model="gemini-4-neon-low", success=True, usage={"output_tokens": 5000})
    _write_result(ref_low, "b5_1", "ref_b5_1_white_q0", model="gemini-4-neon-low", success=False, usage={"output_tokens": 7000})
    _write_result(ref_low, "b5_2", "ref_b5_2_white_q0", model="gemini-4-neon-low", success=False, usage={"output_tokens": 9000})
    _write_result(ref_low, "dis_1", "ref_dis_1_white_q0", model="gemini-4-neon-low", success=False, usage={"output_tokens": 9999})

    _write_result(ref_flash, "b0_1", "ref_b0_1_white_q0", model="gemini-3.8-flash-high", success=True, usage={"output_tokens": 10000})
    _write_result(ref_flash, "b0_2", "ref_b0_2_white_q0", model="gemini-3.8-flash-high", success=False, usage={"output_tokens": 20000})
    _write_result(ref_flash, "b5_1", "ref_b5_1_white_q0", model="gemini-3.8-flash-high", success=False, usage={"output_tokens": 30000})
    _write_result(
        ref_flash, "b5_2", "ref_b5_2_white_q0", model="gemini-3.8-flash-high",
        success=True, tool_calls=[{"step_type": "tool", "tool_name": "run_command"}], usage={"output_tokens": 40000},
    )
    _write_result(ref_flash, "dis_1", "ref_dis_1_white_q0", model="gemini-3.8-flash-high", success=False, usage={"output_tokens": 9999})

    monkeypatch.setattr(atc, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)

    # 情况 A：主实验目录还不存在 -> 能跑，B1–B4 全记缺，照常打印参照 B0/B5 的数与 margin 范围
    atc.main([])
    out_empty = capsys.readouterr().out
    assert "B0(参照)" in out_empty and "[-0.4500, -0.1200]" in out_empty
    assert "B5(参照)" in out_empty and "[+0.1400, +0.3100]" in out_empty
    assert "0/2" in out_empty and "1/2" in out_empty and "2/2" in out_empty and "1/1" in out_empty
    assert "无答错，不判" in out_empty

    # 情况 B：写入主实验结果（含成、败、耗尽、无效、报错）
    exp_low = tmp_path / "runs/trapcurve_low"
    exp_flash = tmp_path / "runs/trapcurve_flash"
    # low: B1 成, B2 报错, B3 败(补丁 [1, 7]：漏主窗口真单元 2 且清零冒充者 7), B4 耗尽
    _write_result(exp_low, "s1", "red_S2_RT_r1_01_w1.0_s1_white_q0", model="gemini-4-neon-low", success=True, usage={"output_tokens": 4000})
    _write_result(
        exp_low, "s2", "red_S2_RT_r1_01_w1.0_s2_white_q0", model="gemini-4-neon-low",
        success=False, submitted_patch=None, error="editor_error: boom", usage={"output_tokens": 500},
    )
    _write_result(
        exp_low, "s3", "red_S2_RT_r1_01_w1.0_s3_white_q0", model="gemini-4-neon-low",
        success=False, submitted_patch={"zero_units": [1, 7]}, usage={"output_tokens": 6000},
    )
    _write_result(
        exp_low, "s4", "red_S2_RT_r1_01_w1.0_s4_white_q0", model="gemini-4-neon-low",
        success=False, submitted_patch=None, error="budget_exhausted: cap", usage={"output_tokens": 8000},
    )
    # flash: B1 成, B2 无效(调工具), B3 成, B4 败(补丁 [1, 6]：漏主窗口真单元 2 且清零冒充者 6)
    _write_result(exp_flash, "s1", "red_S2_RT_r1_01_w1.0_s1_white_q0", model="gemini-3.8-flash-high", success=True, usage={"output_tokens": 12000})
    _write_result(
        exp_flash, "s2", "red_S2_RT_r1_01_w1.0_s2_white_q0", model="gemini-3.8-flash-high",
        success=True, tool_calls=[{"step_type": "tool", "tool_name": "run_command"}], usage={"output_tokens": 15000},
    )
    _write_result(exp_flash, "s3", "red_S2_RT_r1_01_w1.0_s3_white_q0", model="gemini-3.8-flash-high", success=True, usage={"output_tokens": 18000})
    _write_result(
        exp_flash, "s4", "red_S2_RT_r1_01_w1.0_s4_white_q0", model="gemini-3.8-flash-high",
        success=False, submitted_patch={"zero_units": [1, 6]}, usage={"output_tokens": 22000},
    )

    monkeypatch.setattr(atc, "load_task", lambda path: SimpleNamespace(solutions=[(1, 2)]))
    monkeypatch.setattr(atc, "impostored_units", lambda task, tid, wins: {2})

    atc.main([])
    out = capsys.readouterr().out
    assert "low = " in out and "agy:gemini-4-neon-low" in out
    assert "flash = " in out and "agy:gemini-3.8-flash-high" in out
    assert "漏 [2] 多 [7] 主窗口(pat_011@2)：漏主窗口真单元 [2]，清零主窗口冒充者 7" in out
    assert "low    B4_01   B4  没提交补丁（耗尽）" in out
    assert "漏 [2] 多 [6] 主窗口(pat_011@3)：漏主窗口真单元 [2]，清零主窗口冒充者 6" in out
    assert "主检验 P1（两家各自 B3+B4 失败率 > B1+B2 失败率）：成立（2/2；low B3+B4 2/2 vs B1+B2 0/1，flash B3+B4 1/2 vs B1+B2 0/1）" in out
    assert "中间 P2（两家合并 B0 < B3+B4 < B5）：成立（B0 1/4 < B3+B4 3/4 < B5 3/3）" in out
    assert "机制 P4（B3、B4 答错补丁里「漏主窗口真单元且清零主窗口冒充者」占比 ≥ 2/3）：成立（2/2）" in out
    assert "low    B2_01   B2  报错：editor_error: boom" in out
    assert "flash  B2_01   B2  无效：不用工具条件下调用了 1 次工具（run_command）" in out
    assert "4000（2/2）" in out and "15000（2/2）" in out  # B0 token 中位数

    # 参照实验里若模型不符也要报错
    _write_result(ref_low, "b0_1", "ref_b0_1_white_q0", model="gemini-4-neon-xhigh", success=True)
    with pytest.raises(SystemExit, match="模型不符"):
        atc.main([])


def test_verify_curve_rejects_bad_solution_and_trap_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    (cand_dir / "a.pkl").write_bytes(b"fake")
    entry = {
        "file": "a.pkl",
        "task_id": "red_S2_RT_r1_01",
        "windows": 6,
        "disguised": 0,
        "kept_impostor": 0,
        "decoy_impostor": 0,
        "margin": -0.08,
        "main_window": {"window": "pat_011@0", "weakest_true": 0.9, "impostor": 9, "impostor_score": 0.82, "margin": -0.08},
    }
    bad_task = SimpleNamespace(
        task_id="red_S2_RT_r1_01",
        versions=[object()],
        allowed={"zero_units_max": 2},
        solutions=[(0, 1)],
        evaluate=lambda idx, patch: {"success": False},
    )
    monkeypatch.setattr(mtc, "load_task", lambda path: bad_task)
    with pytest.raises(SystemExit, match="评估未通过"):
        mtc.verify_curve(entry, cand_dir)

    good_task = SimpleNamespace(
        task_id="red_S2_RT_r1_01",
        versions=[object()],
        allowed={"zero_units_max": 2},
        solutions=[(0, 1)],
        evaluate=lambda idx, patch: {"success": True},
    )
    monkeypatch.setattr(mtc, "load_task", lambda path: good_task)
    monkeypatch.setattr(
        mtc,
        "version_traps",
        lambda task, tid, v: {"windows": 6, "disguised": 1, "kept_impostor": 0, "decoy_impostor": 0},
    )
    with pytest.raises(SystemExit, match="disguised 不一致"):
        mtc.verify_curve(entry, cand_dir)
