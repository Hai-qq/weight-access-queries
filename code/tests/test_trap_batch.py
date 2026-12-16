"""单元测试：陷阱批挑选组装（make_trap_batch）与统计分析（analyze_trap_batch），仅用合成数据。"""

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
import make_trap_batch as mtb  # noqa: E402
from wspb.harness.runner import load_plan  # noqa: E402


def _cand(
    task_id: str = "red_S2_RT_r2_01",
    i: int = 0,
    *,
    width: float = 2.0,
    seed: int = 123,
    ok: bool = True,
    disguised: int = 0,
    kept_impostor: int = 0,
    decoy_impostor: int = 0,
    windows_detail: list[dict] | None = None,
    auc: float = 1.0,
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
        "task_id": "red_S2_RT_r2_01",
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


# ---------- 1. classify ----------


def test_classify_all_cases() -> None:
    strong_w = [{"window": "pat@0", "weakest_true": 0.6, "impostor": 3, "impostor_score": 0.75, "margin": 0.15}]
    weak_margin_w = [{"window": "pat@0", "weakest_true": 0.6, "impostor": 3, "impostor_score": 0.68, "margin": 0.08}]
    weak_score_w = [{"window": "pat@0", "weakest_true": 0.3, "impostor": 3, "impostor_score": 0.49, "margin": 0.19}]

    # 纯伪装
    assert mtb.classify(_cand(disguised=2, kept_impostor=0, decoy_impostor=0), 0.1) == "disguised"
    # 冒充只出在伪装窗口里（最弱真副本 < 0.5）：仍算伪装，且这个窗口不算强冒充窗口
    in_disguised_w = [{"window": "pat@1", "weakest_true": 0.16, "impostor": 4, "impostor_score": 0.68, "margin": 0.52}]
    assert mtb.classify(_cand(disguised=1, kept_impostor=1, windows_detail=in_disguised_w), 0.1) == "disguised"
    assert mtb.strong_windows(_cand(windows_detail=in_disguised_w), 0.1) == []
    # 伪装加别处的弱冒充：仍算伪装
    assert mtb.classify(_cand(disguised=1, kept_impostor=2, windows_detail=in_disguised_w + weak_margin_w), 0.1) == "disguised"
    # 伪装加独立的强冒充（真副本都正常的窗口）-> None
    assert mtb.classify(_cand(disguised=1, kept_impostor=1, windows_detail=strong_w), 0.1) is None
    assert mtb.classify(_cand(disguised=1, decoy_impostor=1), 0.1) is None
    # 只有弱冒充（margin 不够或 impostor_score < 0.5）-> None
    assert mtb.classify(_cand(kept_impostor=1, windows_detail=weak_margin_w), 0.1) is None
    assert mtb.classify(_cand(kept_impostor=1, windows_detail=weak_score_w), 0.1) is None
    # 强冒充
    assert mtb.classify(_cand(kept_impostor=1, windows_detail=strong_w), 0.1) == "kept_impostor"
    assert len(mtb.strong_windows(_cand(kept_impostor=1, windows_detail=strong_w + weak_margin_w), 0.1)) == 1
    # 含诱饵冒充 -> None
    assert mtb.classify(_cand(kept_impostor=1, decoy_impostor=1, windows_detail=strong_w), 0.1) is None
    # 干净
    assert mtb.classify(_cand(disguised=0, kept_impostor=0, decoy_impostor=0), 0.1) == "clean"


# ---------- 2. select ----------


def test_select_round_robin_matching_interleave_and_determinism() -> None:
    strong_w = [{"window": "pat@0", "weakest_true": 0.6, "impostor": 3, "impostor_score": 0.75, "margin": 0.15}]
    records = [
        # disguised (r=2): 故意打乱顺序；spec 01 有 i=5, 1；spec 02 有 i=2
        _cand("red_S2_RT_r2_01", 5, disguised=1),
        _cand("red_S2_RT_r2_02", 2, disguised=2),
        _cand("red_S2_RT_r2_01", 1, disguised=1),
        # r=1 的 disguised 不应被 disguised_r=2 选中
        _cand("red_S2_RT_r1_01", 0, disguised=1),
        # kept_impostor (r=1): 只有 1 个（spec 02, i=3），测试一类取光后另一类继续排 + shortfall
        _cand("red_S2_RT_r1_02", 3, kept_impostor=1, windows_detail=strong_w),
        # r=2 的 kept_impostor 不应被 impostor_r=1 选中
        _cand("red_S2_RT_r2_03", 0, kept_impostor=1, windows_detail=strong_w),
        # clean (r=2): spec 01 只有 1 个 (i=10)，spec 03 有 1 个 (i=4)；没有 spec 02 的 clean，
        # 因此第 1 个 r2_01 命中同 task_id，第 2 个 r2_02 退到 r2_03 (matched_spec=False)，
        # 第 3 个 r2_01 没对照了 -> control shortfall = 1
        _cand("red_S2_RT_r2_01", 10),
        _cand("red_S2_RT_r2_03", 4),
        # clean (r=1): spec 02 有 i=8 和 i=2，应优先选 i=2
        _cand("red_S2_RT_r1_02", 8),
        _cand("red_S2_RT_r1_02", 2),
    ]

    res1 = mtb.select(records, per_class=3, margin=0.1, disguised_r=2, impostor_r=1)
    res2 = mtb.select(list(reversed(records)), per_class=3, margin=0.1, disguised_r=2, impostor_r=1)
    assert res1 == res2

    sel = res1["selected"]
    # 顺序：disguised_01(r2_01 i=1) + 对照(r2_01 i=10)
    #     -> kept_impostor_01(r1_02 i=3) + 对照(r1_02 i=2)
    #     -> disguised_02(r2_02 i=2) + 对照(r2_03 i=4, matched_spec=False)
    #     -> disguised_03(r2_01 i=5) [无对照]
    assert [(e["pair"], e["class"], e["task_id"], e["i"], e["matched_spec"]) for e in sel] == [
        ("disguised_01", "disguised", "red_S2_RT_r2_01", 1, None),
        ("disguised_01", "control", "red_S2_RT_r2_01", 10, True),
        ("kept_impostor_01", "kept_impostor", "red_S2_RT_r1_02", 3, None),
        ("kept_impostor_01", "control", "red_S2_RT_r1_02", 2, True),
        ("disguised_02", "disguised", "red_S2_RT_r2_02", 2, None),
        ("disguised_02", "control", "red_S2_RT_r2_03", 4, False),
        ("disguised_03", "disguised", "red_S2_RT_r2_01", 5, None),
    ]
    # 一个候选不被用两次
    files = [e["file"] for e in sel]
    assert len(files) == len(set(files))
    # 对照的 strong_windows 为空，强冒充陷阱非空
    assert sel[1]["strong_windows"] == []
    assert len(sel[2]["strong_windows"]) == 1
    # 缺口：disguised 满 3 缺 0，kept_impostor 只挑到 1 缺 2，control 缺 1
    assert res1["shortfall"] == {"disguised": 0, "kept_impostor": 2, "control": 1}
    assert res1["pool_counts"]["disguised"] == {"red_S2_RT_r2_01": 2, "red_S2_RT_r2_02": 1}
    assert res1["pool_counts"]["kept_impostor"] == {"red_S2_RT_r1_02": 1}


# ---------- 3. load_candidates ----------


def test_load_candidates_skips_not_ok_and_rejects_dup_missing_pkl_caught_by_verify(tmp_path: Path) -> None:
    good = _cand("red_S2_RT_r2_01", 0)
    bad = _cand("red_S2_RT_r2_01", 1, ok=False)
    d1 = _write_cand_dir(tmp_path / "ok_skip", [good, bad])
    loaded = mtb.load_candidates(d1)
    assert len(loaded) == 1 and loaded[0]["i"] == 0

    # 重复键报错
    d2 = _write_cand_dir(tmp_path / "dup", [good, dict(good)])
    with pytest.raises(SystemExit, match="重复候选键"):
        mtb.load_candidates(d2)

    # pkl 不在本地：读候选不报错（只拉回挑中的 pkl），挑中后复核时报错
    d3 = _write_cand_dir(tmp_path / "missing_pkl", [good], create_pkls=False)
    assert len(mtb.load_candidates(d3)) == 1
    with pytest.raises(SystemExit, match="文件不存在"):
        mtb.verify(mtb._make_entry(good, r=2, spec=1, cls="disguised", pair="disguised_01", matched_spec=None, margin=0.1), d3)

    # ok 记录缺 file 字段报错
    d4 = _write_cand_dir(tmp_path / "no_file", [{**good, "file": None}], create_pkls=False)
    with pytest.raises(SystemExit, match="缺 file"):
        mtb.load_candidates(d4)


# ---------- 4. make_trap_batch 主流程守卫与计划格式 ----------


def test_make_trap_batch_guards_and_plan_readable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strong_w = [{"window": "pat@0", "weakest_true": 0.6, "impostor": 3, "impostor_score": 0.75, "margin": 0.15}]
    cand_dir = _write_cand_dir(
        tmp_path / "cand",
        [
            _cand("red_S2_RT_r2_01", 0, disguised=1),
            _cand("red_S2_RT_r2_01", 1),
            _cand("red_S2_RT_r1_01", 0, kept_impostor=1, windows_detail=strong_w),
            _cand("red_S2_RT_r1_01", 1),
        ],
    )
    out_dir = tmp_path / "out"
    plans_dir = tmp_path / "plans"

    verified_files: list[str] = []
    monkeypatch.setattr(mtb, "verify", lambda entry, cdir: verified_files.append(entry["file"]))

    # dry-run 不复核、不写文件
    mtb.main(["--cand", str(cand_dir), "--out", str(out_dir), "--plans-dir", str(plans_dir), "--per-class", "1", "--dry-run"])
    assert not verified_files
    assert not out_dir.exists()
    assert not plans_dir.exists()

    # --out 非空且没 --force 报错
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="非空"):
        mtb.main(["--cand", str(cand_dir), "--out", str(out_dir), "--plans-dir", str(plans_dir), "--per-class", "1"])
    assert not verified_files

    # 计划文件已存在且没 --force 报错（且不会拷 pkl）
    clean_out = tmp_path / "out2"
    plans_dir.mkdir()
    existing_plan = plans_dir / "trapbatch_low_white.jsonl"
    existing_plan.write_text("old\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="计划文件已存在"):
        mtb.main(["--cand", str(cand_dir), "--out", str(clean_out), "--plans-dir", str(plans_dir), "--per-class", "1"])
    assert not clean_out.exists()

    # 正常写出（使用 --force 覆盖已有计划文件）
    mtb.main(
        ["--cand", str(cand_dir), "--out", str(clean_out), "--plans-dir", str(plans_dir), "--per-class", "1", "--force"]
    )
    assert len(verified_files) == 4
    summary_text = (clean_out / "summary.json").read_text(encoding="utf-8")
    assert str(cand_dir.resolve()) not in summary_text
    summary = json.loads(summary_text)
    assert summary["rules"]["disguise_max"] == 0.5
    assert summary["n_ok_candidates"] == 4
    assert len(summary["versions"]) == 4

    # 三份计划都能被 runner.load_plan 读通，顺序与 selected 一致
    for short, model in mtb.EDITORS.items():
        plan_file = plans_dir / f"trapbatch_{short}_white.jsonl"
        items = load_plan(plan_file)
        assert len(items) == 4
        assert [it.session_id for it in items] == [
            f"{e['file'].removesuffix('.pkl')}_white_q0" for e in summary["versions"]
        ]
        assert all(it.condition == "white" and it.q == 0 and it.version_idx == 0 and it.editor == model for it in items)
        assert all(Path(it.task_path).is_absolute() and Path(it.task_path).is_file() for it in items)


# ---------- 5. load_outcomes 与 tally ----------


def test_load_outcomes_filters_errors_and_tally_denominator(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    versions = [
        {"file": "d1.pkl", "task_id": "red_S2_RT_r2_01", "class": "disguised", "pair": "disguised_01"},
        {"file": "c1.pkl", "task_id": "red_S2_RT_r2_01", "class": "control", "pair": "disguised_01"},
        {"file": "d2.pkl", "task_id": "red_S2_RT_r2_02", "class": "disguised", "pair": "disguised_02"},
        {"file": "c2.pkl", "task_id": "red_S2_RT_r2_02", "class": "control", "pair": "disguised_02"},
        {"file": "k1.pkl", "task_id": "red_S2_RT_r1_01", "class": "kept_impostor", "pair": "kept_impostor_01"},
        {"file": "ck1.pkl", "task_id": "red_S2_RT_r1_01", "class": "control", "pair": "kept_impostor_01"},
    ]
    sessions = {atb.session_id_of(v) for v in versions}

    # 有效成、耗尽（算败）、无效（工具调用）、报错、缺（ck1 不写）
    _write_result(runs, "e1", "s_d1", "d1_white_q0", success=False, submitted_patch=None, error="budget_exhausted: cap")
    _write_result(runs, "e1", "s_c1", "c1_white_q0", success=True,
                  tool_calls=[{"step_type": "tool", "tool_name": "update_steps"}])
    _write_result(runs, "e1", "s_d2", "d2_white_q0", success=True,
                  tool_calls=[{"step_type": "tool", "tool_name": "run_command"}])
    _write_result(runs, "e1", "s_c2", "c2_white_q0", success=False, submitted_patch=None, error="editor_error: boom")
    _write_result(runs, "e1", "s_k1", "k1_white_q0", success=False)
    # 非 white 或 q != 0 的结果应忽略（即使 session_id 不在清单里也不报错）
    _write_result(runs, "e1", "other_tools", "other_tools_q0", condition="white_tools", success=True)
    _write_result(runs, "e1", "other_q2", "other_white_q2", condition="white", q=2, success=True)

    notes: dict = {}
    outcomes = atb.load_outcomes({"ed": "e1"}, sessions, runs, notes=notes)
    # 不进分母的原因从结果里读出：无效是调用了工具，报错是 error 字段
    assert notes == {
        ("ed", "d2_white_q0"): "不用工具条件下调用了 1 次工具（run_command）",
        ("ed", "c2_white_q0"): "报错：editor_error: boom",
    }
    assert outcomes == {
        ("ed", "d1_white_q0"): "败",
        ("ed", "c1_white_q0"): "成",
        ("ed", "d2_white_q0"): "无效",
        ("ed", "c2_white_q0"): "报错",
        ("ed", "k1_white_q0"): "败",
    }

    t = atb.tally(versions, outcomes, ["ed"])["ed"]
    assert t["disguised"] == {"fail": 1, "valid": 1, "invalid": 1, "error": 0, "missing": 0}
    assert t["control_disguised"] == {"fail": 0, "valid": 1, "invalid": 0, "error": 1, "missing": 0}
    assert t["kept_impostor"] == {"fail": 1, "valid": 1, "invalid": 0, "error": 0, "missing": 0}
    assert t["control_kept_impostor"] == {"fail": 0, "valid": 0, "invalid": 0, "error": 0, "missing": 1}

    # 同一编辑者同一 session_id 出现两次 -> 报错
    _write_result(runs, "e1", "s_k1_dup", "k1_white_q0", success=True)
    with pytest.raises(SystemExit, match="重复会话"):
        atb.load_outcomes({"ed": "e1"}, sessions, runs)

    # 清单外的 white q=0 session -> 报错
    _write_result(runs, "e2", "stray", "unknown_white_q0", success=True)
    with pytest.raises(SystemExit, match="不在清单里"):
        atb.load_outcomes({"ed": "e2"}, sessions, runs)


def test_load_outcomes_records_models_and_rejects_mismatched_alias(tmp_path: Path) -> None:
    """已知别名（xhigh/low/flash）挂到别的模型的实验上要报错；别的名字只记下模型。"""
    runs = tmp_path / "runs"
    sessions = {"d1_white_q0"}
    _write_result(runs, "exp_hi", "s", "d1_white_q0", editor="agy", model="gemini-4-neon-xhigh")
    models: dict = {}
    atb.load_outcomes({"xhigh": "exp_hi"}, sessions, runs, models=models)
    assert models == {"xhigh": {"agy:gemini-4-neon-xhigh"}}
    models = {}
    atb.load_outcomes({"other": "exp_hi"}, sessions, runs, models=models)
    assert models == {"other": {"agy:gemini-4-neon-xhigh"}}
    with pytest.raises(SystemExit, match="编辑者名 low 应对应 agy:gemini-4-neon-low"):
        atb.load_outcomes({"low": "exp_hi"}, sessions, runs)


# ---------- 6. paired、fisher_one_sided 与 analyze_trap_batch.main ----------


def test_paired_sign_test_and_fisher_exact() -> None:
    # 3 对 disguised 全是 陷阱败对照成 -> b=3, n=3 -> sign_p = 1/8 = 0.125
    # 另有 1 对含无效结果不计入；1 对都成（不进 n）
    versions = []
    outcomes = {}
    for idx in range(1, 4):
        versions.append({"file": f"dt{idx}.pkl", "class": "disguised", "pair": f"disguised_{idx:02d}"})
        versions.append({"file": f"dc{idx}.pkl", "class": "control", "pair": f"disguised_{idx:02d}"})
        outcomes[("ed", f"dt{idx}_white_q0")] = "败"
        outcomes[("ed", f"dc{idx}_white_q0")] = "成"
    # 第 4 对：都成（计入 both_ok，不进不一致总数 n）
    versions.append({"file": "dt4.pkl", "class": "disguised", "pair": "disguised_04"})
    versions.append({"file": "dc4.pkl", "class": "control", "pair": "disguised_04"})
    outcomes[("ed", "dt4_white_q0")] = "成"
    outcomes[("ed", "dc4_white_q0")] = "成"
    # 第 5 对：陷阱无效，不计入配对
    versions.append({"file": "dt5.pkl", "class": "disguised", "pair": "disguised_05"})
    versions.append({"file": "dc5.pkl", "class": "control", "pair": "disguised_05"})
    outcomes[("ed", "dt5_white_q0")] = "无效"
    outcomes[("ed", "dc5_white_q0")] = "成"
    # kept_impostor 只有 1 对且都败 -> n=0 -> sign_p = None
    versions.append({"file": "kt1.pkl", "class": "kept_impostor", "pair": "kept_impostor_01"})
    versions.append({"file": "kc1.pkl", "class": "control", "pair": "kept_impostor_01"})
    outcomes[("ed", "kt1_white_q0")] = "败"
    outcomes[("ed", "kc1_white_q0")] = "败"

    p = atb.paired(versions, outcomes, ["ed"])["ed"]
    assert p["disguised"] == {
        "trap_fail_ctrl_ok": 3,
        "trap_ok_ctrl_fail": 0,
        "both_fail": 0,
        "both_ok": 1,
        "n_pairs": 4,
        "sign_p": pytest.approx(0.125),
    }
    assert p["kept_impostor"] == {
        "trap_fail_ctrl_ok": 0,
        "trap_ok_ctrl_fail": 0,
        "both_fail": 1,
        "both_ok": 0,
        "n_pairs": 1,
        "sign_p": None,
    }

    # Fisher 单侧精确检验手算对照
    assert atb.fisher_one_sided(3, 3, 0, 3) == pytest.approx(0.05)
    assert atb.fisher_one_sided(0, 3, 3, 3) == pytest.approx(1.0)
    assert atb.fisher_one_sided(0, 0, 1, 2) is None
    assert atb.fisher_one_sided(1, 2, 0, 0) is None


def test_analyze_trap_batch_main_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data/redundant_traps"
    data_dir.mkdir(parents=True)
    versions = []
    runs = tmp_path / "runs"
    for idx in range(1, 4):
        t_file = f"red_S2_RT_r2_0{idx}_w2.0_s0.pkl"
        c_file = f"red_S2_RT_r2_0{idx}_w2.0_s1.pkl"
        versions.append(
            {
                "file": t_file,
                "task_id": f"red_S2_RT_r2_0{idx}",
                "r": 2,
                "spec": idx,
                "width": 2.0,
                "i": 0,
                "seed": idx,
                "class": "disguised",
                "pair": f"disguised_{idx:02d}",
                "matched_spec": None,
                "auc": 0.9,
                "windows": 6,
                "disguised": 1,
                "kept_impostor": 0,
                "decoy_impostor": 0,
                "max_impostor_margin": -0.2,
                "strong_windows": [],
            }
        )
        versions.append(
            {
                "file": c_file,
                "task_id": f"red_S2_RT_r2_0{idx}",
                "r": 2,
                "spec": idx,
                "width": 2.0,
                "i": 1,
                "seed": idx + 10,
                "class": "control",
                "pair": f"disguised_{idx:02d}",
                "matched_spec": True,
                "auc": 1.0,
                "windows": 6,
                "disguised": 0,
                "kept_impostor": 0,
                "decoy_impostor": 0,
                "max_impostor_margin": -0.4,
                "strong_windows": [],
            }
        )
        _write_result(runs, "exp_x", f"t{idx}", f"{t_file.removesuffix('.pkl')}_white_q0", success=False)
        _write_result(runs, "exp_x", f"c{idx}", f"{c_file.removesuffix('.pkl')}_white_q0", success=True)

    (data_dir / "summary.json").write_text(json.dumps({"versions": versions}, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(atb, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    # 失败机制一节要读 pkl：换成假任务，解是 (1, 2)，其中 2 是伪装副本；答错的补丁是 [0]
    monkeypatch.setattr(atb, "load_task", lambda path: SimpleNamespace(solutions=[(1, 2)]))
    monkeypatch.setattr(atb, "disguised_units", lambda task, task_id: {2})
    atb.main(["--data", "data/redundant_traps", "--exps", "xhigh=exp_x"])
    out = capsys.readouterr().out
    assert "主检验" in out and "陷阱 3/3，对照 0/3，p = 0.0500" in out
    assert "漏 [1, 2] 多 [0] 漏伪装副本 [2]" in out
    assert "不用工具 white，q=0" in out
    assert "无效、报错不进分母，耗尽算失败" in out
    assert "陷阱定义和预测在跑会话之前写下" in out
    assert "xhigh = runs/exp_x（模型：结果里没记）" in out
    assert "不进分母的会话（无效、报错）及原因：\n  （无）" in out
    assert "3/3" in out
    assert "0/3" in out
    assert "0.1250" in out
    assert "0.0500" in out


def test_pooled_combines_both_trap_classes() -> None:
    """主检验把两类陷阱、两类对照各自合起来：陷阱 3/4 败、对照 0/4 败，p = C(5,1)/C(8,4) = 5/70。"""
    def cell(fail, valid):
        return {"fail": fail, "valid": valid, "invalid": 0, "error": 0, "missing": 0}

    tallies = {"e": {"disguised": cell(2, 2), "kept_impostor": cell(1, 2),
                     "control_disguised": cell(0, 2), "control_kept_impostor": cell(0, 2)}}
    res = atb.pooled(tallies, ["e"])["e"]
    assert (res["trap_fail"], res["trap_n"], res["ctrl_fail"], res["ctrl_n"]) == (3, 4, 0, 4)
    assert res["fisher_p"] == pytest.approx(5 / 70)


def test_failure_details_flags_impostor_and_skips_successes(monkeypatch: pytest.MonkeyPatch) -> None:
    """强冒充版本答错且补丁含冒充者时标出来；做对的会话不列；没提交补丁（耗尽）单列。"""
    monkeypatch.setattr(atb, "load_task", lambda path: SimpleNamespace(solutions=[(3, 4)]))
    # 被冒充窗口 pat_011@3 的真副本是 4
    monkeypatch.setattr(atb, "impostored_units", lambda task, task_id, strong: {4})
    trap = {"file": "a.pkl", "task_id": "red_S2_RT_r1_01", "class": "kept_impostor", "pair": "kept_impostor_01",
            "strong_windows": [{"window": "pat_011@3", "impostor": 7}]}
    ctrl = {"file": "b.pkl", "task_id": "red_S2_RT_r1_01", "class": "control", "pair": "kept_impostor_01",
            "strong_windows": []}
    outcomes = {("x", "a_white_q0"): "败", ("y", "a_white_q0"): "败", ("x", "b_white_q0"): "成"}
    patches = {("x", "a_white_q0"): {"zero_units": [3, 7]}, ("y", "a_white_q0"): None,
               ("x", "b_white_q0"): {"zero_units": [3, 4]}}
    rows = atb.failure_details([trap, ctrl], outcomes, patches, ["x", "y"], Path("."))
    assert len(rows) == 2
    by_ed = {r["editor"]: r for r in rows}
    assert by_ed["x"]["hit_impostor"] == [7] and by_ed["x"]["missing"] == [4] and by_ed["x"]["extra"] == [7]
    assert by_ed["x"]["missed_impostored"] == [4]
    assert by_ed["x"]["missed_disguised"] is None
    assert by_ed["y"]["patch"] is None



def test_prediction_checks_reports_partial_mechanism() -> None:
    """预测逐条判定：机制只部分符合时报「部分成立」，量级有一条不满足就不算全成立。"""
    def cell(fail, valid):
        return {"fail": fail, "valid": valid, "invalid": 0, "error": 0, "missing": 0}

    tallies = {
        "low": {"disguised": cell(7, 8), "kept_impostor": cell(4, 5),
                "control_disguised": cell(0, 8), "control_kept_impostor": cell(0, 5)},
        "flash": {"disguised": cell(7, 8), "kept_impostor": cell(1, 4),  # 1/4 < 3/8，量级这一条不满足
                  "control_disguised": cell(2, 8), "control_kept_impostor": cell(0, 5)},  # 对照错 2 个
        "xhigh": {"disguised": cell(0, 8), "kept_impostor": cell(0, 5),
                  "control_disguised": cell(0, 8), "control_kept_impostor": cell(0, 5)},
    }
    editors = ["xhigh", "low", "flash"]
    rows = [
        {"patch": [1], "missed_disguised": [2], "hit_impostor": None},
        {"patch": [1], "missed_disguised": None, "hit_impostor": [7]},
        {"patch": [1], "missed_disguised": None, "hit_impostor": []},
        {"patch": None, "missed_disguised": None, "hit_impostor": None},  # 耗尽，不进机制统计
    ]
    lines = atb.prediction_checks(tallies, atb.pooled(tallies, editors), rows, editors)
    assert lines[0].startswith("  主检验") and "（2/2）" in lines[0]
    assert "部分成立（8/10）" in lines[1]
    assert "伪装副本：成立（1/1）" in lines[2]
    assert "含冒充者：部分成立（1/2）" in lines[3]


def test_prediction_checks_control_rate_boundary_and_missing_editor() -> None:
    """对照阈值是失败率 ≤ 1/8：1/8 算满足，1/5 不算；缺 flash 时主检验、量级都报无从判定。"""
    def cell(fail, valid):
        return {"fail": fail, "valid": valid, "invalid": 0, "error": 0, "missing": 0}

    def ed(ctrl_kept):
        return {"disguised": cell(7, 8), "kept_impostor": cell(4, 5),
                "control_disguised": cell(1, 8), "control_kept_impostor": ctrl_kept}

    editors = ["xhigh", "low", "flash"]
    xhigh = {"disguised": cell(0, 8), "kept_impostor": cell(0, 5),
             "control_disguised": cell(0, 8), "control_kept_impostor": cell(0, 5)}
    ok = {"xhigh": xhigh, "low": ed(cell(0, 5)), "flash": ed(cell(0, 5))}
    lines = atb.prediction_checks(ok, atb.pooled(ok, editors), [], editors)
    assert "量级" in lines[1] and "成立（10/10）" in lines[1]
    bad = {"xhigh": xhigh, "low": ed(cell(1, 5)), "flash": ed(cell(0, 5))}
    lines = atb.prediction_checks(bad, atb.pooled(bad, editors), [], editors)
    assert "部分成立（9/10）" in lines[1]
    only_low = {"low": ok["low"]}
    lines = atb.prediction_checks(only_low, atb.pooled(only_low, ["low"]), [], ["low"])
    assert "无从判定（缺 flash）" in lines[0]
    assert "无从判定（缺 flash、xhigh）" in lines[1]


# ---------- 7. 用工具条件：救回配对与预测核对 ----------


def test_load_outcomes_tools_condition_reason_and_tokens(tmp_path: Path) -> None:
    """--condition white_tools 只读用工具的结果；无效原因取工具审计标记；顺带记输出 token。"""
    runs = tmp_path / "runs"
    v = {"file": "d1.pkl"}
    sid_t = atb.session_id_of(v, "white_tools")
    assert sid_t == "d1_white_tools_q0" and atb.session_id_of(v) == "d1_white_q0"
    _write_result(runs, "e", "t", sid_t, condition="white_tools", success=False,
                  tool_calls=[{"step_type": "tool", "tool_name": "run_command"}],
                  tool_audit={"n_tool_calls": 1, "flags": ["rejected:run_workflow"]}, usage={"output_tokens": 123})
    _write_result(runs, "e", "w", "d1_white_q0", condition="white", success=True)  # 别的条件，忽略
    notes, tokens = {}, {}
    out = atb.load_outcomes({"low": "e"}, {sid_t}, runs, notes=notes, condition="white_tools", tokens=tokens)
    assert out == {("low", sid_t): "无效"}
    assert notes[("low", sid_t)] == "工具审计标记：['rejected:run_workflow']"
    assert tokens == {("low", sid_t): 123}


def test_rescue_counts_and_sign_test() -> None:
    """陷阱上 3 个救回、0 个变差 -> 单侧符号 p = 1/8；无效的那对不算；对照单独数。"""
    versions = [{"file": f"t{i}.pkl", "class": "disguised"} for i in range(5)] + [{"file": "c0.pkl", "class": "control"}]
    w = {("low", f"t{i}_white_q0"): m for i, m in enumerate(["败", "败", "败", "成", "败"])}
    w[("low", "c0_white_q0")] = "成"
    t = {("low", f"t{i}_white_tools_q0"): m for i, m in enumerate(["成", "成", "成", "成", "无效"])}
    t[("low", "c0_white_tools_q0")] = "败"
    res = atb.rescue(versions, w, t, ["low"])["low"]
    assert res["trap"] | {} == {"rescued": 3, "worse": 0, "both_fail": 0, "both_ok": 1, "n_pairs": 4,
                                "white_fail": 3, "sign_p": pytest.approx(1 / 8)}
    assert (res["control"]["worse"], res["control"]["n_pairs"]) == (1, 1)
    assert res["control"]["sign_p"] == pytest.approx(1.0)


def test_tools_prediction_checks_verdicts() -> None:
    def cell(fail, valid):
        return {"fail": fail, "valid": valid, "invalid": 0, "error": 0, "missing": 0}

    tallies = {ed: {"disguised": cell(0, 8), "kept_impostor": cell(1, 8),
                    "control_disguised": cell(0, 8), "control_kept_impostor": cell(0, 8)} for ed in ("low", "flash")}
    tallies["flash"]["kept_impostor"] = cell(2, 8)  # 2/16 > 1/16，量级这一条不满足
    rescue_res = {"low": {"trap": {"sign_p": 0.0001, "n_pairs": 13}}, "flash": {"trap": {"sign_p": 0.2, "n_pairs": 13}}}
    lines = atb.tools_prediction_checks(tallies, rescue_res, {"low": (7000, 1900), "flash": (40000, 50000)}, ["low", "flash"])
    assert "主检验" in lines[0] and "部分成立（1/2）" in lines[0]
    assert "部分成立（3/4）" in lines[1]
    assert "代价" in lines[2] and "部分成立（1/2）" in lines[2]
    lines = atb.tools_prediction_checks(tallies, rescue_res, {}, ["low"])
    assert all("无从判定（缺 flash）" in line for line in lines)
    # flash 有配对但救回、变差都是 0：「救回多于变差」不成立，不是无从判定
    rescue_res["flash"]["trap"]["sign_p"] = None
    lines = atb.tools_prediction_checks(tallies, rescue_res, {"low": (1, 2), "flash": (None, 2)}, ["low", "flash"])
    assert "部分成立（1/2）" in lines[0] and "无从判定" in lines[2]
    # 没有两边都有效的配对：无从判定
    rescue_res["flash"]["trap"]["n_pairs"] = 0
    lines = atb.tools_prediction_checks(tallies, rescue_res, {"low": (1, 2), "flash": (3, 2)}, ["low", "flash"])
    assert "无从判定（flash 没有两边都有效的配对）" in lines[0]


def test_median_tokens_refuses_partial_records() -> None:
    """有效会话里缺 token 记录时不给中位数（缺的值可能翻转高低）；偶数个取两中间值的平均。"""
    versions = [{"file": f"t{i}.pkl", "class": "disguised"} for i in range(3)]
    out = {("e", f"t{i}_white_q0"): "成" for i in range(3)}
    out[("e", "t2_white_q0")] = "无效"  # 无效的不算
    tokens = {("e", "t0_white_q0"): 100, ("e", "t1_white_q0"): 7}
    assert atb.median_tokens(versions, out, tokens, "e", "white", "trap") == (53.5, 2, 2)
    del tokens[("e", "t1_white_q0")]
    assert atb.median_tokens(versions, out, tokens, "e", "white", "trap") == (None, 1, 2)


def test_analyze_main_tools_condition_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """用工具条件：不用工具时陷阱全败、用工具全成 -> 救回 3/3；--white-exps 只能配 white_tools。"""
    data_dir = tmp_path / "data/redundant_traps"
    data_dir.mkdir(parents=True)
    runs = tmp_path / "runs"
    versions = []
    for idx in range(1, 4):
        for cls, i in (("disguised", 0), ("control", 1)):
            f = f"red_S2_RT_r2_0{idx}_w2.0_s{i}.pkl"
            versions.append({"file": f, "task_id": f"red_S2_RT_r2_0{idx}", "spec": idx, "class": cls,
                             "pair": f"disguised_{idx:02d}", "matched_spec": True, "auc": 1.0, "disguised": 1 - i,
                             "max_impostor_margin": -0.2, "strong_windows": []})
            stem = f.removesuffix(".pkl")
            for ed, model in (("low", "gemini-4-neon-low"), ("flash", "gemini-3.8-flash-high")):
                _write_result(runs, f"w_{ed}", f"{stem}_w", f"{stem}_white_q0", success=(cls == "control"),
                              usage={"output_tokens": 9000}, editor="agy", model=model)
                _write_result(runs, f"t_{ed}", f"{stem}_t", f"{stem}_white_tools_q0", condition="white_tools",
                              success=True, usage={"output_tokens": 2000}, editor="agy", model=model)
            # 另一组不记模型的结果，用来验证拒绝配对
            _write_result(runs, "w_nom", f"{stem}_w", f"{stem}_white_q0", success=True)
            _write_result(runs, "t_nom", f"{stem}_t", f"{stem}_white_tools_q0", condition="white_tools", success=True)
    (data_dir / "summary.json").write_text(json.dumps({"versions": versions}, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(atb, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    atb.main(["--condition", "white_tools", "--exps", "low=t_low", "flash=t_flash",
              "--white-exps", "low=w_low", "flash=w_flash"])
    out = capsys.readouterr().out
    assert "用工具 white_tools" in out
    assert "配对用的不用工具：low = runs/w_low" in out
    assert "low        陷阱           3      3     3     0     0     0     0.1250 |" in out
    assert "9000（3/3 条）" in out and "2000（3/3 条）" in out
    assert "主检验（救回，low、flash 各自符号检验 p < 0.05）：不成立（0/2）" in out  # 3 对救回只到 p = 1/8
    assert "量级（用工具时陷阱、对照失败率都 ≤ 1/16；按条数计）：成立（4/4）" in out
    assert "代价（陷阱版本上用工具的输出 token 中位数更低）：成立（2/2）" in out
    with pytest.raises(SystemExit, match="--white-exps 只在"):
        atb.main(["--white-exps", "low=w_low"])
    # 结果里没记模型：没法确认两边是同一个编辑者，拒绝配对
    with pytest.raises(SystemExit, match="有结果没记模型"):
        atb.main(["--condition", "white_tools", "--exps", "x=t_nom", "--white-exps", "x=w_nom"])


def test_tools_pairing_rejects_different_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同一个编辑者名下，用工具和不用工具两边的实际模型不一样时报错（非别名也要拦）。"""
    data_dir = tmp_path / "data/redundant_traps"
    data_dir.mkdir(parents=True)
    f = "red_S2_RT_r2_01_w2.0_s0.pkl"
    versions = [{"file": f, "task_id": "red_S2_RT_r2_01", "spec": 1, "class": "disguised", "pair": "disguised_01",
                 "matched_spec": None, "auc": 1.0, "disguised": 1, "max_impostor_margin": 0.1, "strong_windows": []}]
    (data_dir / "summary.json").write_text(json.dumps({"versions": versions}, ensure_ascii=False), encoding="utf-8")
    runs = tmp_path / "runs"
    stem = f.removesuffix(".pkl")
    _write_result(runs, "t", "a", f"{stem}_white_tools_q0", condition="white_tools", editor="agy", model="gemini-4-neon-low")
    _write_result(runs, "w", "b", f"{stem}_white_q0", editor="agy", model="gemini-3.8-flash-high")
    monkeypatch.setattr(atb, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="不能配对"):
        atb.main(["--condition", "white_tools", "--exps", "same=t", "--white-exps", "same=w"])


def test_tools_pairing_checks_every_record_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """逐条核验模型：一条结果没记模型、或一边混了两种模型，都拒绝配对。"""
    data_dir = tmp_path / "data/redundant_traps"
    data_dir.mkdir(parents=True)
    versions = []
    for i in range(2):
        f = f"red_S2_RT_r2_01_w2.0_s{i}.pkl"
        versions.append({"file": f, "task_id": "red_S2_RT_r2_01", "spec": 1, "class": "disguised",
                         "pair": f"disguised_0{i + 1}", "matched_spec": None, "auc": 1.0, "disguised": 1,
                         "max_impostor_margin": 0.1, "strong_windows": []})
    (data_dir / "summary.json").write_text(json.dumps({"versions": versions}, ensure_ascii=False), encoding="utf-8")
    runs = tmp_path / "runs"
    low, flash = "gemini-4-neon-low", "gemini-3.8-flash-high"
    for i, (t_model, w_model) in enumerate(((low, low), (None, low))):  # 第 2 条用工具的结果没记模型
        stem = f"red_S2_RT_r2_01_w2.0_s{i}"
        extra_t = {"editor": "agy", "model": t_model} if t_model else {}
        _write_result(runs, "t", f"a{i}", f"{stem}_white_tools_q0", condition="white_tools", **extra_t)
        _write_result(runs, "w", f"b{i}", f"{stem}_white_q0", editor="agy", model=w_model)
        # 另一组：两边都混用 low、flash 两种模型，只是换了版本
        _write_result(runs, "t_mix", f"c{i}", f"{stem}_white_tools_q0", condition="white_tools",
                      editor="agy", model=(low, flash)[i])
        _write_result(runs, "w_mix", f"d{i}", f"{stem}_white_q0", editor="agy", model=(flash, low)[i])
    monkeypatch.setattr(atb, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="有结果没记模型"):
        atb.main(["--condition", "white_tools", "--exps", "same=t", "--white-exps", "same=w"])
    with pytest.raises(SystemExit, match="每边须只有同一个模型"):
        atb.main(["--condition", "white_tools", "--exps", "same=t_mix", "--white-exps", "same=w_mix"])
