"""单元测试：陷阱剂量试点挑选组装（make_trap_dose）与统计分析（analyze_trap_dose），仅用合成数据。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_trap_batch as atb  # noqa: E402
import analyze_trap_dose as atd  # noqa: E402
import make_trap_dose as mtd  # noqa: E402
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
    windows_detail: list[dict] | None = None,
    auc: float = 0.95,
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
            {"window": "pat_011@0", "weakest_true": 0.95, "impostor": 9, "impostor_score": 0.3, "margin": -0.65}
        ]
    rec.update(
        file=file or f"{task_id}_w{width}_s{i}.pkl",
        auc=auc,
        windows=windows,
        disguised=disguised,
        kept_impostor=kept_impostor,
        decoy_impostor=decoy_impostor,
        max_impostor_margin=max(w["margin"] for w in windows_detail),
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


def _write_result(runs: Path, exp: str, dirname: str, session_id: str, **fields) -> None:
    base = {
        "session_id": session_id,
        "task_id": "red_S2_RT_r1_01",
        "family": "redundant",
        "version_idx": 0,
        "condition": "white",
        "q": 0,
        "success": False,
        "submitted_patch": {"zero_units": [0]},
        "trials": [],
        "tool_calls": [],
        "error": None,
        "usage": None,
        "n_turns": 1,
        "duration_s": 1.0,
    }
    base.update(fields)
    path = runs / exp / dirname / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")


# ---------- 1. classify_dose ----------


def test_classify_dose_all_cases() -> None:
    strong_1 = [{"window": "pat@0", "weakest_true": 0.6, "impostor": 3, "impostor_score": 0.75, "margin": 0.15}]
    strong_2 = [
        {"window": "pat@0", "weakest_true": 0.6, "impostor": 3, "impostor_score": 0.75, "margin": 0.15},
        {"window": "pat@1", "weakest_true": 0.55, "impostor": 4, "impostor_score": 0.70, "margin": 0.15},
    ]
    weak_margin = [{"window": "pat@0", "weakest_true": 0.6, "impostor": 3, "impostor_score": 0.68, "margin": 0.08}]
    in_disguised_w = [{"window": "pat@1", "weakest_true": 0.2, "impostor": 5, "impostor_score": 0.7, "margin": 0.5}]

    # r=2 -> None
    assert mtd.classify_dose(_cand("red_S2_RT_r2_01", disguised=1), 0.1) is None
    assert mtd.classify_dose(_cand("red_S2_RT_r2_01", disguised=2), 0.1) is None
    # decoy > 0 -> None
    assert mtd.classify_dose(_cand(disguised=1, decoy_impostor=1), 0.1) is None
    assert mtd.classify_dose(_cand(disguised=2, decoy_impostor=1), 0.1) is None
    # 伪装 1 无强窗口 -> dose_single
    assert mtd.classify_dose(_cand(disguised=1), 0.1) == "dose_single"
    # 伪装 1 且冒充只在伪装窗口（weakest_true < 0.5，不算强窗口）-> dose_single
    assert mtd.classify_dose(_cand(disguised=1, kept_impostor=1, windows_detail=in_disguised_w), 0.1) == "dose_single"
    # 伪装 1 加强窗口 1 -> dose_multi
    assert mtd.classify_dose(_cand(disguised=1, kept_impostor=1, windows_detail=strong_1), 0.1) == "dose_multi"
    # 伪装 2（无强窗口）-> dose_multi
    assert mtd.classify_dose(_cand(disguised=2), 0.1) == "dose_multi"
    # 伪装 0 强窗口 2 -> None（必须至少有一个伪装）
    assert mtd.classify_dose(_cand(disguised=0, kept_impostor=2, windows_detail=strong_2), 0.1) is None
    # 伪装 1 但冒充 margin < 0.1（不算强）-> dose_single
    assert mtd.classify_dose(_cand(disguised=1, kept_impostor=1, windows_detail=weak_margin), 0.1) == "dose_single"
    # 干净 -> None
    assert mtd.classify_dose(_cand(disguised=0), 0.1) is None


# ---------- 2. select_dose ----------


def test_select_dose_round_robin_multi_sort_pair_and_shortfall() -> None:
    strong_1 = [{"window": "pat@0", "weakest_true": 0.6, "impostor": 3, "impostor_score": 0.75, "margin": 0.15}]
    records = [
        # dose_single：故意打乱顺序；spec 01 有 i=32, 12；spec 03 有 i=55, 33
        _cand("red_S2_RT_r1_01", 32, disguised=1),
        _cand("red_S2_RT_r1_03", 55, disguised=1),
        _cand("red_S2_RT_r1_01", 12, disguised=1),
        _cand("red_S2_RT_r1_03", 33, disguised=1),
        # r=2 不应入选
        _cand("red_S2_RT_r2_01", 1, disguised=1),
        # dose_multi：3 个，故意倒序，按 (spec, i) 应排为 r1_01 s184 -> r1_01 s363 -> r1_03 s188
        _cand("red_S2_RT_r1_03", 188, disguised=1, kept_impostor=1, windows_detail=strong_1),
        _cand("red_S2_RT_r1_01", 363, disguised=2),
        _cand("red_S2_RT_r1_01", 184, disguised=1, kept_impostor=1, windows_detail=strong_1),
    ]

    res1 = mtd.select_dose(records, n_single=6, margin=0.1)
    res2 = mtd.select_dose(list(reversed(records)), n_single=6, margin=0.1)
    assert res1 == res2

    sel = res1["selected"]
    assert [(e["pair"], e["class"], e["task_id"], e["i"], e["n_traps"]) for e in sel] == [
        ("dose_single_01", "dose_single", "red_S2_RT_r1_01", 12, 1),
        ("dose_single_02", "dose_single", "red_S2_RT_r1_03", 33, 1),
        ("dose_single_03", "dose_single", "red_S2_RT_r1_01", 32, 1),
        ("dose_single_04", "dose_single", "red_S2_RT_r1_03", 55, 1),
        ("dose_multi_01", "dose_multi", "red_S2_RT_r1_01", 184, 2),
        ("dose_multi_02", "dose_multi", "red_S2_RT_r1_01", 363, 2),
        ("dose_multi_03", "dose_multi", "red_S2_RT_r1_03", 188, 2),
    ]
    assert all(e["r"] == 1 and e["matched_spec"] is None for e in sel)
    assert res1["pool_counts"] == {
        "dose_single": {"red_S2_RT_r1_01": 2, "red_S2_RT_r1_03": 2},
        "dose_multi": {"red_S2_RT_r1_01": 2, "red_S2_RT_r1_03": 1},
    }
    assert res1["shortfall"] == {"dose_single": 2}

    # n_single=2 时只轮流取前 2 个，shortfall=0，dose_multi 依然全取
    res_cap = mtd.select_dose(records, n_single=2, margin=0.1)
    assert [(e["pair"], e["task_id"], e["i"]) for e in res_cap["selected"]] == [
        ("dose_single_01", "red_S2_RT_r1_01", 12),
        ("dose_single_02", "red_S2_RT_r1_03", 33),
        ("dose_multi_01", "red_S2_RT_r1_01", 184),
        ("dose_multi_02", "red_S2_RT_r1_01", 363),
        ("dose_multi_03", "red_S2_RT_r1_03", 188),
    ]
    assert res_cap["shortfall"] == {"dose_single": 0}


# ---------- 3. make_trap_dose.main 守卫、dry-run 与计划格式 ----------


def test_make_trap_dose_guards_dry_run_and_plan_readable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strong_1 = [{"window": "pat@0", "weakest_true": 0.6, "impostor": 3, "impostor_score": 0.75, "margin": 0.15}]
    cand_dir = _write_cand_dir(
        tmp_path / "cand",
        [
            _cand("red_S2_RT_r1_01", 12, disguised=1),
            _cand("red_S2_RT_r1_03", 33, disguised=1),
            _cand("red_S2_RT_r1_01", 184, disguised=1, kept_impostor=1, windows_detail=strong_1),
            _cand("red_S2_RT_r1_01", 99, ok=False),
        ],
    )
    out_dir = tmp_path / "out"
    plans_dir = tmp_path / "plans"

    verified_files: list[str] = []
    monkeypatch.setattr(mtd, "verify", lambda entry, cdir: verified_files.append(entry["file"]))

    # dry-run 不复核、不写文件
    mtd.main(["--cand", str(cand_dir), "--out", str(out_dir), "--plans-dir", str(plans_dir), "--n-single", "2", "--dry-run"])
    assert not verified_files
    assert not out_dir.exists()
    assert not plans_dir.exists()

    # --out 非空且没 --force 报错
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="非空"):
        mtd.main(["--cand", str(cand_dir), "--out", str(out_dir), "--plans-dir", str(plans_dir), "--n-single", "2"])
    assert not verified_files

    # 计划文件已存在且没 --force 报错（且不建 out）
    clean_out = tmp_path / "out2"
    plans_dir.mkdir()
    (plans_dir / "trapdose_low_white.jsonl").write_text("old\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="计划文件已存在"):
        mtd.main(["--cand", str(cand_dir), "--out", str(clean_out), "--plans-dir", str(plans_dir), "--n-single", "2"])
    assert not clean_out.exists()

    # 正常写出（--force 覆盖已有计划文件）
    mtd.main(["--cand", str(cand_dir), "--out", str(clean_out), "--plans-dir", str(plans_dir), "--n-single", "2", "--force"])
    assert len(verified_files) == 3
    summary_text = (clean_out / "summary.json").read_text(encoding="utf-8")
    assert str(cand_dir.resolve()) not in summary_text
    summary = json.loads(summary_text)
    assert summary["rules"] == {"n_single": 2, "margin": 0.1, "r": 1, "disguise_max": 0.5}
    assert summary["n_ok_candidates"] == 3
    assert summary["shortfall"] == {"dose_single": 0}
    assert len(summary["versions"]) == 3
    assert [v["n_traps"] for v in summary["versions"]] == [1, 1, 2]

    # 三份计划都能被 runner.load_plan 读回且字段齐全
    for short, model in mtd.EDITORS.items():
        plan_file = plans_dir / f"trapdose_{short}_white.jsonl"
        items = load_plan(plan_file)
        assert len(items) == 3
        assert [it.session_id for it in items] == [
            f"{v['file'].removesuffix('.pkl')}_white_q0" for v in summary["versions"]
        ]
        assert all(it.condition == "white" and it.q == 0 and it.version_idx == 0 and it.editor == model for it in items)
        assert all(Path(it.task_path).is_absolute() and Path(it.task_path).is_file() for it in items)


# ---------- 4. class_median_tokens ----------


def test_class_median_tokens_even_odd_filter_and_missing() -> None:
    versions = [
        {"file": "s0.pkl", "class": "dose_single"},
        {"file": "s1.pkl", "class": "dose_single"},
        {"file": "s2.pkl", "class": "dose_single"},
        {"file": "m0.pkl", "class": "dose_multi"},
    ]
    outcomes = {
        ("xhigh", "s0_white_q0"): "成",
        ("xhigh", "s1_white_q0"): "败",
        ("xhigh", "s2_white_q0"): "无效",  # 不进分母
        ("xhigh", "m0_white_q0"): "成",
    }
    tokens = {
        ("xhigh", "s0_white_q0"): 100,
        ("xhigh", "s1_white_q0"): 7,
        ("xhigh", "m0_white_q0"): 999,
    }
    # 偶数个取平均：(7 + 100) / 2 = 53.5；m0 不在 dose_single 里被过滤
    assert atd.class_median_tokens(versions, outcomes, tokens, "xhigh", {"dose_single"}) == (53.5, 2, 2)
    # 奇数个取中间值
    assert atd.class_median_tokens(versions, outcomes, tokens, "xhigh", {"dose_single", "dose_multi"}) == (100.0, 3, 3)
    # 任一有效会话缺 token 返回 None
    del tokens[("xhigh", "s1_white_q0")]
    assert atd.class_median_tokens(versions, outcomes, tokens, "xhigh", {"dose_single"}) == (None, 1, 2)
    # 没有有效会话返回 (None, 0, 0)
    assert atd.class_median_tokens(versions, outcomes, tokens, "low", {"dose_single"}) == (None, 0, 0)


# ---------- 5. dose_prediction_checks ----------


def test_dose_prediction_checks_all_verdicts() -> None:
    def cell(fail: int, valid: int) -> dict[str, int]:
        return {"fail": fail, "valid": valid, "invalid": 0, "error": 0, "missing": 0}

    editors = ["xhigh", "low", "flash"]

    # 全部成立（含描述：xhigh 错在 dose_multi 1 个）
    t_ok = {
        "xhigh": {"dose_single": cell(0, 8), "dose_multi": cell(1, 3)},
        "low": {"dose_single": cell(6, 8), "dose_multi": cell(3, 3)},
        "flash": {"dose_single": cell(7, 8), "dose_multi": cell(2, 2)},
    }
    rows_ok = [
        {"patch": [1], "missed_disguised": [5]},
        {"patch": [2], "missed_disguised": [6]},
        {"patch": None},  # 耗尽不进机制分母
    ]
    lines = atd.dose_prediction_checks(t_ok, (12000.0, 8000.0), rows_ok, editors)
    assert "成立（错 1/有效 11）" in lines[0]
    assert "成立（12000 vs 8000）" in lines[1]
    assert "成立（4/4）" in lines[2]
    assert "成立（2/2）" in lines[3]
    assert "xhigh 答错：dose_single 0 个、dose_multi 1 个" in lines[4]

    # 主问题错 3 个 -> 不成立；代价不成立；参照部分成立（2/4）；机制部分成立（1/2）
    t_mix = {
        "xhigh": {"dose_single": cell(1, 8), "dose_multi": cell(2, 3)},  # 共错 3 个
        "low": {"dose_single": cell(5, 8), "dose_multi": cell(3, 3)},    # 5/8 不满足，3/3 满足
        "flash": {"dose_single": cell(6, 8), "dose_multi": cell(2, 3)},  # 6/8 满足，2/3 不满足
    }
    rows_mix = [
        {"patch": [1], "missed_disguised": [5]},
        {"patch": [2], "missed_disguised": []},
    ]
    lines = atd.dose_prediction_checks(t_mix, (7000.0, 8000.0), rows_mix, editors)
    assert "不成立（错 3/有效 11）" in lines[0]
    assert "不成立（7000 vs 8000）" in lines[1]
    assert "部分成立（2/4）" in lines[2]
    assert "部分成立（1/2）" in lines[3]
    assert "xhigh 答错：dose_single 1 个、dose_multi 2 个" in lines[4]

    # 参照全部不满足 -> 不成立；机制全部没漏 -> 不成立；xhigh 0 错 -> xhigh 没有答错
    t_bad = {
        "xhigh": {"dose_single": cell(0, 8), "dose_multi": cell(0, 3)},
        "low": {"dose_single": cell(1, 8), "dose_multi": cell(1, 3)},
        "flash": {"dose_single": cell(2, 8), "dose_multi": cell(0, 3)},
    }
    lines = atd.dose_prediction_checks(t_bad, (8000.0, 8000.0), [{"patch": [1], "missed_disguised": []}], editors)
    assert "成立（错 0/有效 11）" in lines[0]
    assert "不成立（8000 vs 8000）" in lines[1]
    assert "不成立（0/4）" in lines[2]
    assert "不成立（0/1）" in lines[3]
    assert "xhigh 没有答错" in lines[4]

    # 无从判定：主问题有效 0、代价缺 token、参照缺格、没有答错的补丁（仅耗尽也不算）
    t_empty = {
        "xhigh": {"dose_single": cell(0, 0), "dose_multi": cell(0, 0)},
        "low": {"dose_single": cell(6, 8), "dose_multi": cell(0, 0)},
    }
    lines = atd.dose_prediction_checks(t_empty, (None, 8000.0), [{"patch": None}], ["xhigh", "low"])
    assert "无从判定" in lines[0]
    assert "无从判定" in lines[1] and "dose_single" in lines[1]
    assert "无从判定" in lines[2] and "low/dose_multi" in lines[2] and "flash" in lines[2]
    assert "无从判定（没有答错的补丁）" in lines[3]


# ---------- 6. analyze_trap_dose.main 端到端 ----------


def test_analyze_trap_dose_main_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    dose_dir = tmp_path / "data/redundant_traps_dose"
    ref_dir = tmp_path / "data/redundant_traps"
    dose_dir.mkdir(parents=True)
    ref_dir.mkdir(parents=True)
    runs = tmp_path / "runs"

    dose_versions = [
        {
            "file": "red_S2_RT_r1_01_w1.0_s12.pkl",
            "task_id": "red_S2_RT_r1_01",
            "r": 1,
            "spec": 1,
            "width": 1.0,
            "i": 12,
            "seed": 1,
            "class": "dose_single",
            "pair": "dose_single_01",
            "matched_spec": None,
            "auc": 0.94,
            "windows": 6,
            "disguised": 1,
            "kept_impostor": 0,
            "decoy_impostor": 0,
            "max_impostor_margin": -0.2,
            "strong_windows": [],
            "n_traps": 1,
        },
        {
            "file": "red_S2_RT_r1_01_w1.0_s184.pkl",
            "task_id": "red_S2_RT_r1_01",
            "r": 1,
            "spec": 1,
            "width": 1.0,
            "i": 184,
            "seed": 2,
            "class": "dose_multi",
            "pair": "dose_multi_01",
            "matched_spec": None,
            "auc": 0.91,
            "windows": 6,
            "disguised": 1,
            "kept_impostor": 1,
            "decoy_impostor": 0,
            "max_impostor_margin": 0.25,
            "strong_windows": [{"window": "pat_011@3", "weakest_true": 0.7, "impostor": 7, "impostor_score": 0.95, "margin": 0.25}],
            "n_traps": 2,
        },
    ]
    ref_versions = [
        {
            "file": "red_S2_RT_r2_01_w2.0_s7.pkl",
            "task_id": "red_S2_RT_r2_01",
            "r": 2,
            "spec": 1,
            "class": "disguised",
            "pair": "disguised_01",
            "disguised": 1,
            "strong_windows": [],
        },
        {
            "file": "red_S2_RT_r1_01_w1.0_s1.pkl",
            "task_id": "red_S2_RT_r1_01",
            "r": 1,
            "spec": 1,
            "class": "control",
            "pair": "kept_impostor_01",
            "disguised": 0,
            "strong_windows": [],
        },
    ]
    (dose_dir / "summary.json").write_text(json.dumps({"versions": dose_versions}, ensure_ascii=False), encoding="utf-8")
    (ref_dir / "summary.json").write_text(json.dumps({"versions": ref_versions}, ensure_ascii=False), encoding="utf-8")

    # 剂量试点结果
    # xhigh: dose_single 成 (15000 tok), dose_multi 败（答错补丁漏伪装副本 2、选了冒充者 7、漏被冒充真副本 4）
    _write_result(
        runs, "dose_x", "s12", "red_S2_RT_r1_01_w1.0_s12_white_q0",
        success=True, submitted_patch={"zero_units": [2, 4]},
        usage={"output_tokens": 15000}, editor="agy", model="gemini-4-neon-xhigh",
    )
    _write_result(
        runs, "dose_x", "s184", "red_S2_RT_r1_01_w1.0_s184_white_q0",
        success=False, submitted_patch={"zero_units": [7]},
        usage={"output_tokens": 20000}, editor="agy", model="gemini-4-neon-xhigh",
    )
    # low: dose_single 败（耗尽）, dose_multi 败（补丁漏伪装副本 2）
    _write_result(
        runs, "dose_l", "s12", "red_S2_RT_r1_01_w1.0_s12_white_q0",
        success=False, submitted_patch=None, error="budget_exhausted: cap",
        usage={"output_tokens": 5000}, editor="agy", model="gemini-4-neon-low",
    )
    _write_result(
        runs, "dose_l", "s184", "red_S2_RT_r1_01_w1.0_s184_white_q0",
        success=False, submitted_patch={"zero_units": [4]},
        usage={"output_tokens": 6000}, editor="agy", model="gemini-4-neon-low",
    )
    # flash: dose_single 无效（调工具，不进分母），dose_multi 败（补丁 [4]）
    _write_result(
        runs, "dose_f", "s12", "red_S2_RT_r1_01_w1.0_s12_white_q0",
        success=True, tool_calls=[{"step_type": "tool", "tool_name": "run_command"}],
        usage={"output_tokens": 9000}, editor="agy", model="gemini-3.8-flash-high",
    )
    _write_result(
        runs, "dose_f", "s184", "red_S2_RT_r1_01_w1.0_s184_white_q0",
        success=False, submitted_patch={"zero_units": [4]},
        usage={"output_tokens": 11000}, editor="agy", model="gemini-3.8-flash-high",
    )

    # 参照实验结果（陷阱批）
    for ed, exp, model, dis_ok, tok in (
        ("xhigh", "ref_x", "gemini-4-neon-xhigh", True, 9000),
        ("low", "ref_l", "gemini-4-neon-low", False, 7000),
        ("flash", "ref_f", "gemini-3.8-flash-high", False, 40000),
    ):
        _write_result(
            runs, exp, "d1", "red_S2_RT_r2_01_w2.0_s7_white_q0",
            success=dis_ok, usage={"output_tokens": tok}, editor="agy", model=model,
        )
        _write_result(
            runs, exp, "c1", "red_S2_RT_r1_01_w1.0_s1_white_q0",
            success=True, usage={"output_tokens": 3000}, editor="agy", model=model,
        )

    monkeypatch.setattr(atd, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(atb, "load_task", lambda path: SimpleNamespace(solutions=[(2, 4)]))
    monkeypatch.setattr(atb, "disguised_units", lambda task, task_id: {2})
    monkeypatch.setattr(atb, "impostored_units", lambda task, task_id, strong: {4})

    atd.main([
        "--data", "data/redundant_traps_dose",
        "--exps", "xhigh=dose_x", "low=dose_l", "flash=dose_f",
        "--ref-data", "data/redundant_traps",
        "--ref-exps", "xhigh=ref_x", "low=ref_l", "flash=ref_f",
    ])
    out = capsys.readouterr().out
    assert "不用工具 white，q=0" in out
    assert "无效、报错不进分母，耗尽算失败" in out
    assert "xhigh = runs/dose_x（模型：agy:gemini-4-neon-xhigh）" in out
    assert "参照 xhigh = runs/ref_x（模型：agy:gemini-4-neon-xhigh）" in out
    assert "dose_single_01" in out and "15000" in out
    assert "dose_multi_01" in out and "20000" in out
    assert "参照：陷阱批 r=2 伪装类" in out and "参照：陷阱批 r=1 对照" in out
    assert "low      dose_single_01   dose_single  没提交补丁（耗尽）" in out
    assert "漏 [2, 4] 多 [7] 漏伪装副本 [2]，含冒充者 [7]，漏被冒充窗口的真副本 [4]" in out
    assert "15000（1/1）" in out and "9000（1/1）" in out
    assert "主问题（xhigh 在全部剂量版本上错 ≤ 2 个）：成立（错 1/有效 2）" in out
    assert "代价（xhigh 在 dose_single 上的输出 token 中位数高于参照 r=2 伪装类）：成立（15000 vs 9000）" in out
    assert "无从判定（缺 flash/dose_single）" in out
    assert "机制（三家答错的补丁都漏伪装副本）：成立（3/3）" in out
    assert "xhigh 答错：dose_single 0 个、dose_multi 1 个" in out
    assert "flash    dose_single_01   dose_single  无效：不用工具条件下调用了 1 次工具（run_command）" in out

    # 参照数据目录或参照实验不存在时报错退出
    with pytest.raises(SystemExit, match="参照数据目录"):
        atd.main(["--data", "data/redundant_traps_dose", "--ref-data", "data/no_such_ref"])
    with pytest.raises(SystemExit, match="参照实验目录"):
        atd.main([
            "--data", "data/redundant_traps_dose",
            "--ref-data", "data/redundant_traps",
            "--ref-exps", "xhigh=no_such_exp",
        ])
