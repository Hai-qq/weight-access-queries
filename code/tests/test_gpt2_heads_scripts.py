"""在合成结果上验证预注册规则、扫描和留出锁，不加载模型。"""

from __future__ import annotations

import csv
import io
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_gpt2_heads_llm as analyze
import audit_gpt2_heads_scripts as audit
import heldout_gpt2_heads_llm as heldout
import make_gpt2_heads_plan as plan

THRESHOLDS = {"delta_star": 0.9, "r_star": 0.8, "dce_threshold": 0.2}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def put_result(exp, row, *, success=True, n=300, error=None, invalid=False, retry=False, evaluation=None):
    sid = row["session_id"] + ("_retry1" if retry else "")
    evaluation = {
        "success": success, "size_ok": True, "real_heads": ["5.1", "0.2"],
        **THRESHOLDS, "delta": 0.95 if success else 0.5, "corr": 0.9, "delta_ce": 0.1,
        "target_acc": 0.95 if success else 0.5, "pass_e": success, "pass_f": True, "pass_pr": True,
        **(evaluation or {}),
    }
    data = {
        "condition": row["condition"], "success": success, "error": error,
        "submitted_patch": None if error else {"heads": ["1.1"]},
        "tool_audit": {"flags": ["test"] if invalid else [], "n_tool_calls": 4},
        "duration_s": 12, "usage": {"output_tokens": 100},
        "remote_compute": {"n_runs": 2, "cpu_s_total": 7.5},
    }
    if row["arm"] == "black":
        data.update(n_queries=n, n_queries_rejected=2, query_log="queries.jsonl")
    if error is None:
        data["evaluation"] = evaluation
    write_json(exp / sid / "result.json", data)
    return exp / sid


def group(rows, design, arm):
    return [row for row in rows if (row["design_condition"], row["arm"]) == (design, arm)]


def report_line(report, name):
    return next(line for line in report.splitlines() if line.startswith(name + " "))


@pytest.fixture
def rows():
    return plan.main_rows()


def test_main_and_smoke_plans(tmp_path, rows):
    assert len(rows) == len({row["session_id"] for row in rows}) == 30
    assert [row["version_idx"] for row in rows] == list(range(30))
    assert all(a["circuit"] != b["circuit"] for a, b in zip(rows, rows[1:]))
    counts = Counter((r["circuit"], r["design_condition"], r["arm"], r["editor_key"]) for r in rows)
    expected = {
        (circuit, "main", arm, editor): count
        for circuit in ("gt", "ioi") for arm in ("black", "white")
        for editor, count in (("eg", 4), ("ec", 2))
    }
    expected.update({
        (circuit, "plain", "black", editor): count
        for circuit in ("gt", "ioi") for editor, count in (("eg", 2), ("ec", 1))
    })
    assert counts == expected
    for key, count in counts.items():
        assert {
            row["rep"] for row in rows
            if (row["circuit"], row["design_condition"], row["arm"], row["editor_key"]) == key
        } == set("abcd"[:count])

    plan.main(["--runs-dir", str(tmp_path)])
    main_plan = tmp_path / plan.EXP / "plan.jsonl"
    assert analyze.read_jsonl(main_plan) == rows
    assert b"\r" not in main_plan.read_bytes()
    plan.main(["--runs-dir", str(tmp_path), "--smoke"])
    smoke = analyze.read_jsonl(tmp_path / plan.SMOKE_EXP / "plan.jsonl")
    assert {(r["circuit"], r["arm"], r["editor_key"]) for r in smoke} == {
        ("gt", "black", "eg"), ("gt", "white", "ec"), ("ioi", "black", "ec"), ("ioi", "white", "eg"),
    }
    assert [row["version_idx"] for row in smoke] == list(range(4))
    assert len({row["session_id"] for row in smoke}) == 4
    for row in rows + smoke:
        circuit, design, arm, editor, rep = (row[key] for key in
                                             ("circuit", "design_condition", "arm", "editor_key", "rep"))
        assert row["session_id"] == f"g2h_{circuit}_{design}_{arm}_{editor}_{rep}"
        assert row["condition"] == arm + "_tools"
        assert row["editor"] == {"eg": "agy:gemini-4-neon-xhigh", "ec": "claude:claude-opus-5-5:max"}[editor]
        assert row["q"] == 0
        assert "query_budget" not in row
        assert row["task_path"] == (
            f"data/gpt2_heads/{circuit}_" + {"main": "eval.json", "plain": "eval_plain.json",
                                            "smoke": "calib_full.json"}[design]
        )
        task = json.loads((plan.ROOT / row["task_path"]).read_text(encoding="utf-8"))
        protect = [0, 256] if design == "smoke" else [512, 768] if circuit == "gt" else [256, 512]
        # eval 两份带冒烟实测的每次查询用时（12-05 冒烟：GT 提示集中位 5.7 s，IOI 11.2 s，保护集 28.1 s）
        timings = {} if design == "smoke" else {
            "approx_prompt_query_s": 6 if circuit == "gt" else 11, "approx_protect_query_s": 30,
        }
        assert task == {
            "kind": "gpt2_heads", "circuit": circuit, "prompt_split": "calib" if design == "smoke" else "eval",
            "protect_range": protect, "s_max": 7 if circuit == "gt" else 11,
            "renumber": design != "plain", "query_budget": 1000, **timings,
        }


def test_retry_only_once_for_errors(tmp_path, rows):
    plan.main(["--runs-dir", str(tmp_path)])
    exp = tmp_path / plan.EXP
    put_result(exp, rows[0], error="remote_error")
    put_result(exp, rows[1], error="timeout")
    put_result(exp, rows[2], error="budget_exhausted")
    put_result(exp, rows[3], error="remote_error", invalid=True)
    put_result(exp, rows[4], error="remote_error")
    put_result(exp, rows[4], error="remote_error", retry=True)
    put_result(exp, rows[5], success=False)
    plan.main(["--runs-dir", str(tmp_path), "--retry"])
    assert analyze.read_jsonl(exp / "plan_retry.jsonl") == [
        {**rows[0], "session_id": rows[0]["session_id"] + "_retry1"}
    ]


@pytest.mark.parametrize(
    "black_pass,white_pass,h1,h3",
    [(12, 12, "成立", "成立"), (10, 9, "成立", "成立"), (9, 8, "部分成立", "部分成立"),
     (7, 6, "部分成立", "部分成立"), (6, 5, "不成立", "不成立")],
)
def test_h1_and_h3_boundaries(tmp_path, rows, black_pass, white_pass, h1, h3):
    exp = tmp_path / plan.EXP
    for arm, passes in (("black", black_pass), ("white", white_pass)):
        for index, row in enumerate(group(rows, "main", arm)):
            put_result(exp, row, success=index < passes)
    for row in group(rows, "plain", "black"):
        put_result(exp, row)
    report = analyze.build_report(tmp_path)
    assert report_line(report, "H1") == f"H1 {h1}（主条件不读权重成功 {black_pass}/12）"
    assert report_line(report, "H3") == f"H3 {h3}（主条件读权重成功 {white_pass}/12）"
    assert "运行数与预注册不符" not in report


@pytest.mark.parametrize(
    "queries,verdict,n",
    [([299, 301], "成立", "300"), ([300, 301], "部分成立", "300.5"),
     ([1000], "部分成立", "1000"), ([], "不成立", "—")],
)
def test_h2_success_median_boundaries(tmp_path, rows, queries, verdict, n):
    exp = tmp_path / plan.EXP
    for index, row in enumerate(group(rows, "main", "black")):
        if index < len(queries):
            put_result(exp, row, n=queries[index])
        else:
            put_result(exp, row, error="timeout")
    result = report_line(analyze.build_report(tmp_path), "H2")
    assert result == f"H2 {verdict}（主条件不读权重成功会话 N 中位 {n}，成功 {len(queries)}）"


@pytest.mark.parametrize(
    "control,main,verdict,ratio",
    [
        ([50] * 6, [100] * 12, "成立", "0.5"),
        ([51] * 6, [100] * 12, "部分成立", "0.51"),
        ([100] * 6, [100] * 12, "部分成立", "1"),
        ([101] * 6, [100] * 12, "不成立", "1.01"),
        ([50] * 6, [100] * 6 + [None] * 6, "成立", "0"),
        ([100] * 3 + [None] * 3, [100] * 12, "不成立", "+∞"),
        ([None] * 6, [None] * 12, "未定", "—"),
        ([0] * 6, [0] * 12, "成立", "—"),
    ],
)
def test_h5_boundaries_and_infinite_medians(tmp_path, rows, control, main, verdict, ratio):
    exp = tmp_path / plan.EXP
    for design, values in (("plain", control), ("main", main)):
        for row, n in zip(group(rows, design, "black"), values, strict=True):
            put_result(exp, row, success=n is not None, n=n if n is not None else 1000)
    result = report_line(analyze.build_report(tmp_path), "H5")
    assert result.startswith(f"H5 {verdict}（")
    assert f"比值 {ratio}，" in result


def test_h4_selects_discordant_pairs_and_reports_exact_p(tmp_path, rows):
    exp = tmp_path / plan.EXP
    keys = list(dict.fromkeys((r["circuit"], r["editor_key"], r["rep"]) for r in group(rows, "main", "black")))
    for row in rows:
        key = row["circuit"], row["editor_key"], row["rep"]
        index = keys.index(key)
        succeeds = index in ({0, 1, 2, 3, 6, 7} if row["arm"] == "white" else {4, 6, 7})
        put_result(exp, row, success=succeeds, n=100 + index, invalid=index == 3 and row["arm"] == "black")
    report = analyze.build_report(tmp_path)
    assert report_line(report, "H4") == (
        "H4 只读权重成 3，只不读权重成 1，有效 11/12 对，双侧精确符号检验 p=0.625，"
        "两臂都成 2 对的黑臂 N 中位 106.5"
    )


def test_effective_attempt_exclusions_and_count_mismatch(tmp_path, rows, capsys):
    exp = tmp_path / plan.EXP
    black = group(rows, "main", "black")
    put_result(exp, black[0], error="remote_error")
    put_result(exp, black[0], retry=True, n=22)
    put_result(exp, black[1], error="remote_error")
    put_result(exp, black[1], retry=True, n=15)
    put_result(exp, black[2], invalid=True)
    put_result(exp, black[3], error="remote_error")
    put_result(exp, black[3], error="remote_error", retry=True)
    put_result(exp, black[4], error="timeout")
    put_result(exp, black[5], error="remote_error")
    (exp / "leaks.txt").write_text(f"{black[1]['session_id']}_retry1\t合成泄漏\n", encoding="utf-8")
    analyze.main(["--runs-dir", str(tmp_path)])
    report = capsys.readouterr().out
    assert (exp / "summary.txt").read_text(encoding="utf-8") == report
    assert "运行数与预注册不符" in report
    assert "| 成功（重跑） | 22 |" in report
    assert f"泄漏 1：{black[1]['session_id']}（合成泄漏）" in report
    assert f"无效 1：{black[2]['session_id']}" in report
    assert f"报错 1：{black[3]['session_id']}" in report
    assert f"报错（待重跑） 1：{black[5]['session_id']}" in report
    assert "成功 1/2" in report_line(report, "H1")
    assert "N 中位 22" in report_line(report, "H2")


def test_threshold_flips_both_circuits_and_query_description(tmp_path, rows):
    exp = tmp_path / plan.EXP
    gt, ioi = (next(r for r in group(rows, "main", "black") if r["circuit"] == circuit)
               for circuit in ("gt", "ioi"))
    put_result(exp, gt, evaluation={"delta_star": 0.8, "delta": 0.9})
    put_result(exp, ioi, evaluation={"corr": None, "pass_f": False, "success": False})
    write_json(tmp_path / analyze.REFERENCE_PATHS["gt"], {**THRESHOLDS, "delta_star": 0.900002})
    write_json(tmp_path / analyze.REFERENCE_PATHS["ioi"], {**THRESHOLDS, "r_star": 0.81})
    plain = next(r for r in group(rows, "plain", "black") if r["circuit"] == "gt")
    session = put_result(exp, plain, n=2)
    write_jsonl(session / "queries.jsonl", [
        {"accepted": False, "kind": "prompt", "heads": ["5.1"], "real_heads": ["5.1"]},
        {"accepted": True, "kind": "prompt", "heads": ["5.1", "0.2"], "real_heads": ["5.1", "0.2"]},
        {"accepted": True, "kind": "protect", "heads": ["5.1"], "real_heads": ["5.1"]},
    ])
    report = analyze.build_report(tmp_path)
    assert f"gt 翻转会话：{gt['session_id']}（通过→未通过）" in report
    assert "ioi 翻转会话：无" in report
    assert "delta_star=0.100002" in report
    line = next(line for line in report.splitlines() if line.startswith("| " + plain["session_id"]))
    assert "| 成功 | 2 | 1 | 1 | 2 | 4 | 100 | 12 | 2 | 7.5 | 5.1, 0.2 | 1 |" in line
    assert line.endswith("| 2 | 1 | 否（0/144） |")


def test_threshold_difference_at_most_tolerance_does_not_print_flips(tmp_path, rows):
    gt = rows[0]
    exp = tmp_path / plan.EXP
    put_result(exp, gt, evaluation={"delta": 0.9})
    write_json(tmp_path / analyze.REFERENCE_PATHS["gt"], {**THRESHOLDS, "delta_star": 0.9000005})
    report = analyze.build_report(tmp_path)
    line = next(line for line in report.splitlines() if line.startswith("gt 核对 "))
    measured = float(line.split("delta_star=")[1].split("，")[0])
    assert measured == pytest.approx(5e-7, abs=1e-12)
    assert "翻转会话" not in report


def test_successful_algorithm_medians_use_eval_data(tmp_path, rows):
    for circuit, n in (("gt", 100), ("ioi", 208)):
        row = next(r for r in group(rows, "main", "black") if r["circuit"] == circuit)
        put_result(tmp_path / plan.EXP, row, n=n)
    write_jsonl(tmp_path / "gt_formal/search/results_shard_0_of_2.jsonl", [
        {"method": "group_split", "s": 14, "seed": 0, "success": True, "total_billed": 40},
        {"method": "group_split", "s": 14, "seed": 1, "success": True, "total_billed": 60},
        {"method": "group_split", "s": 14, "seed": 2, "success": False, "total_billed": 1000},
    ])
    write_jsonl(tmp_path / "ioi_step4/part3.jsonl", [
        {"method": "group_split", "s": 11, "seed": 0, "success": True, "total_billed": 104},
    ])
    report = analyze.build_report(tmp_path)
    assert "group_split s=14 算法中位 50（2/3），比值 2" in report
    assert "group_split s=11 算法中位 104（1/1），比值 2" in report


def test_audit_scans_tar_and_inline_commands(tmp_path, capsys):
    exp, pc = tmp_path / "runs", tmp_path / "pc"
    run = pc / "gt-session/log/runs/00001"
    write_json(run / "request.json", {"argv": ["-c", "import CTYPES\nctypes.CDLL('example')"]})
    with tarfile.open(run / "input.tar", "w") as archive:
        data = b"print('hello')\nfrom transformers import AutoModel\npath = r'..\\LOG\\queries.jsonl'\n"
        member = tarfile.TarInfo("scripts/editor.py")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    write_json(pc / "gt-session/log/runs/00002/request.json", {"argv": ["-"]})
    write_json(exp / "local-only/run_index.json", [{"run": 1, "argv": ["-c", "print(os.environ)"]}])
    path = audit.write_audit(exp, pc)
    with path.open(encoding="utf-8", newline="") as file:
        hits = list(csv.DictReader(file, delimiter="\t"))
    assert [(h["会话"], h["行号"], h["模式"]) for h in hits] == [
        ("gt-session", "1", "ctypes"), ("gt-session", "2", "ctypes"), ("gt-session", "2", "cdll"),
        ("gt-session", "2", "transformers"), ("gt-session", "3", "queries.jsonl"), ("gt-session", "3", "..\\log"),
        ("local-only", "1", "os.environ"),
    ]
    assert hits[3]["文件"] == "log/runs/00001/input.tar!scripts/editor.py"
    assert hits[3]["原文"] == "from transformers import AutoModel"
    assert hits[0]["原文"] == "import CTYPES"
    out = capsys.readouterr().out
    assert "gt-session 6 处命中" in out and "local-only 1 处命中" in out
    assert "缺标准输入脚本留档：00002" in out
    assert len(list(audit.scan_lines("s", "p.py", "safe_open " + "x" * 250))[0][-1]) == 200


def test_audit_scans_stdin_scripts_and_local_transcripts(tmp_path, capsys):
    exp, pc = tmp_path / "runs", tmp_path / "pc"
    run = pc / "s1/log/runs/00001"
    write_json(run / "request.json", {"argv": ["-"]})
    (run / "input.tar").write_bytes(b"")
    (run / "stdin.txt").write_text("import safetensors\nprint('ok')\n", encoding="utf-8")
    turns = exp / "s1/turns"
    turns.mkdir(parents=True)
    write_json(exp / "s1/run_index.json", [{"run": 1, "argv": ["-"]}])
    filler = "x" * 300
    (turns / "turn_01_raw.jsonl").write_text(
        json.dumps({"cmd": filler + " pip install transformers " + filler}) + "\n"
        + json.dumps({"text": "a secondary check"}) + "\n",
        encoding="utf-8",
    )
    path = audit.write_audit(exp, pc)
    with path.open(encoding="utf-8", newline="") as file:
        hits = list(csv.DictReader(file, delimiter="\t"))
    assert [(h["文件"], h["行号"], h["模式"]) for h in hits] == [
        ("log/runs/00001/stdin.txt", "1", "safetensors"),
        ("turns/turn_01_raw.jsonl", "1", "transformers"),
        ("turns/turn_01_raw.jsonl", "1", "pip install"),
    ]
    # 本机记录截取命中处前后各 100 字，长行里的命中也看得到。
    assert "pip install transformers" in hits[2]["原文"] and len(hits[2]["原文"]) <= 211
    out = capsys.readouterr().out
    assert "缺标准输入脚本留档" not in out and "s1 3 处命中" in out


def test_heldout_requires_opt_in_before_io_or_model(tmp_path, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("未解锁时不应读取会话或加载模型")

    monkeypatch.setattr(heldout, "build_jobs", unexpected)
    monkeypatch.setattr(heldout, "load_evaluation", unexpected)
    with pytest.raises(SystemExit) as err:
        heldout.main(["--runs-dir", str(tmp_path / "absent")])
    assert err.value.code == 2
    assert "--allow-scored" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_heldout_uses_real_heads_and_reports_by_arm(tmp_path, rows, monkeypatch):
    exp = tmp_path / plan.EXP
    gt_black = rows[0]
    gt_white = next(r for r in group(rows, "main", "white") if r["circuit"] == "gt")
    put_result(exp, gt_black, error="remote_error")
    put_result(exp, gt_black, retry=True)
    put_result(exp, gt_white)
    put_result(exp, rows[1])
    evaluation = object()

    def fake_load(reference_path, *, threads):
        assert reference_path == tmp_path / "gt_formal/heldout/reference.json"
        assert threads is None
        return evaluation, fake_reevaluate

    def fake_reevaluate(job, actual_evaluation):
        assert actual_evaluation is evaluation
        assert job["heads"] == ["5.1", "0.2"]
        return {"heads": job["heads"], "corr": float("nan"), "pass_s2c": job["arm"] == "black"}

    monkeypatch.setattr(heldout, "load_evaluation", fake_load)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    heldout.main(["--runs-dir", str(tmp_path), "--allow-scored"])
    contents = analyze.read_jsonl(exp / "heldout_gt.jsonl")
    assert contents == [
        {"heads": ["5.1", "0.2"], "corr": None, "pass_s2c": row["arm"] == "black",
         "session_id": row["session_id"],
         "source_session_id": row["session_id"] + ("_retry1" if row["arm"] == "black" else ""),
         "arm": row["arm"], "design_condition": "main", "real_heads": ["5.1", "0.2"],
         "prompt_split": "query", "protect_range": [768, 1024], "n_prompts": 200}
        for row in (gt_black, gt_white)
    ]
    report = analyze.build_report(tmp_path)
    assert "black S2C 通过 1/1" in report and "white S2C 通过 0/1" in report


@pytest.mark.parametrize("stored", [False, True])
def test_heldout_reuses_formal_reference_and_consistency_check(tmp_path, monkeypatch, stored):
    path = tmp_path / "reference.json"
    wiki = tmp_path / "wiki.txt"
    reference = {"split": "query", "protect_range": [768, 1024], "n_prompts": 200,
                 "dce_g": 0.1, "delta_ce_g_positive": True, "threads": 3}
    if stored:
        reference["run_config"] = {"part": "heldout"}
        write_json(path, reference)
    setup = SimpleNamespace(reference=reference)
    calls = []

    def fake_setup(split, protect_range, *, allow_scored, wikitext_path):
        assert (split, protect_range, allow_scored, wikitext_path) == ("query", (768, 1024), True, wiki)
        return setup

    def fake_verify(part, actual_setup, actual_reference):
        calls.append((part, actual_setup, actual_reference))

    formal = SimpleNamespace(
        SPLIT_RANGES={"heldout": ("query", (768, 1024))}, WIKITEXT_PATH=wiki,
        GTEvaluation=lambda *args: args, GTSplitSetup=fake_setup, _verify_shard_reference=fake_verify,
        reevaluate=object(), torch=SimpleNamespace(set_num_threads=calls.append),
    )
    monkeypatch.setitem(sys.modules, "run_gt_formal", formal)
    assert heldout.load_evaluation(path, threads=None) == ((setup, reference), formal.reevaluate)
    assert calls == ([3, ("heldout", setup, reference)] if stored else [2])
    assert path.exists() == stored
