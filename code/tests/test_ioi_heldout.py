"""IOI 留出复评预注册的判定边界、冻结锁和搜索计费回归，不载入 GPT-2。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_ioi_heldout as analysis
import run_ioi_heldout as runner
from wspb.ioi.data import build_ioi_dataset


@pytest.mark.parametrize("n_pass,expected", [(24, "成立"), (23, "部分成立"), (16, "部分成立"), (15, "不成立")])
def test_ih1_boundaries(n_pass, expected):
    assert analysis.check_ih(True, n_pass, 32, analysis.IH1_LIMITS)["verdict"] == expected


@pytest.mark.parametrize("n_pass,expected", [(16, "成立"), (15, "部分成立"), (8, "部分成立"), (7, "不成立")])
def test_ih2_boundaries(n_pass, expected):
    assert analysis.check_ih(True, n_pass, 32, analysis.IH2_LIMITS)["verdict"] == expected


@pytest.mark.parametrize("c0,dce,passed", [(0.3, 1, True), (0.299, 1, False), (0.3, 0, False), (0.3, -1, False)])
def test_ih0_boundaries(c0, dce, passed):
    ih0 = analysis.check_ih0({"ld_empty_mean": 1.0, "delta_g_mean": c0, "dce_g": dce})
    assert ih0["passed"] is passed
    if not passed:
        for limits in (analysis.IH1_LIMITS, analysis.IH2_LIMITS):
            assert analysis.check_ih(False, 32, 32, limits)["verdict"] == "前提不满足，不判"


def test_missing_ih_data():
    assert analysis.check_ih0(None)["verdict"] == "缺数据"
    assert analysis.check_ih(None, 32, 32, analysis.IH1_LIMITS)["verdict"] == "缺数据"
    assert analysis.check_ih(True, 31, 31, analysis.IH1_LIMITS)["verdict"] == "缺数据"


def _ir_rows(value, field):
    low, high = math.floor(value), math.ceil(value)
    rows = [{"first_o_draw": 12, "total_billed": 83, "censored": False} for _ in range(30)]
    for index, row in enumerate(rows):
        row[field] = low if index < 15 else high
    return rows


@pytest.mark.parametrize("value,expected", [
    (7, "成立"), (20, "成立"), (6, "部分成立"), (23, "部分成立"),
    (6.5, "部分成立"), (20.5, "部分成立"), (23.5, "不成立"), (5.5, "不成立"),
])
def test_ir1_boundaries(value, expected):
    verdict, _ = analysis.check_ir(_ir_rows(value, "first_o_draw"))
    assert verdict["median_draw"] == value
    assert verdict["verdict"] == expected


@pytest.mark.parametrize("value,expected", [
    (48, "成立"), (132, "成立"), (31, "部分成立"), (210, "部分成立"),
    (47.5, "部分成立"), (132.5, "部分成立"), (30.5, "不成立"), (210.5, "不成立"),
])
def test_ir2_boundaries(value, expected):
    _, verdict = analysis.check_ir(_ir_rows(value, "total_billed"))
    assert verdict["median_billed"] == value
    assert verdict["median_billed_plus_one"] == value + 1
    assert verdict["verdict"] == expected


def test_censored_median():
    assert analysis.censored_median([1, 2, 3, 4]) == 2.5
    assert analysis.censored_median([1, None, 7, 10]) == 8.5
    assert analysis.censored_median([None, 4]) == math.inf
    assert analysis.censored_median([None, None]) == math.inf


def test_ir_right_censoring_and_incomplete_runs():
    rows = _ir_rows(83, "total_billed")
    for row in rows[:15]:
        row.update(first_o_draw=None, censored=True, total_billed=1000)
    ir1, ir2 = analysis.check_ir(rows)
    assert ir1["median_draw"] == ir2["median_billed"] == "+∞"
    assert ir1["verdict"] == ir2["verdict"] == "不成立"
    rows[0].update(first_o_draw=10, censored=False, total_billed=83)
    ir1, ir2 = analysis.check_ir(rows)
    assert ir1["median_draw"] == 12
    assert ir2["median_billed"] == 83
    ir1, ir2 = analysis.check_ir(rows[:-1])
    assert ir1["verdict"] == ir2["verdict"] == "缺数据"


@pytest.mark.parametrize("command", [
    ["prepare", "--split", "H"], ["prepare", "--split", "Hprime"],
    ["reeval", "--split", "H"], ["reeval", "--split", "Hprime"], ["random"],
])
@pytest.mark.parametrize("allow_scored", [False, True])
def test_scored_lock_precedes_model_and_writes(command, allow_scored, tmp_path, monkeypatch, capsys):
    prereg = tmp_path / "test_prereg.md"
    prereg.write_text("## 七、文件哈希\n| `example.py` | （冻结前填） |\n", encoding="utf-8")
    monkeypatch.setattr(runner, "PREREG_PATH", prereg)

    def unexpected(*_args, **_kwargs):
        pytest.fail("冻结锁应先于模型载入和目录初始化执行")

    for name in ("load_gpt2", "_run_prepare", "_run_reeval", "_run_random"):
        monkeypatch.setattr(runner, name, unexpected)
    out = tmp_path / "forbidden"
    args = [*command, "--out", str(out)]
    if allow_scored:
        args.append("--allow-scored")
    with pytest.raises(SystemExit) as exc:
        runner.main(args)
    assert exc.value.code == 2
    assert not out.exists()
    assert list(tmp_path.iterdir()) == [prereg]
    expected = "哈希没填" if allow_scored else "必须显式传入 --allow-scored"
    assert expected in capsys.readouterr().err


def test_seed_keys_and_smoke_path(tmp_path, monkeypatch):
    assert runner.seed_tag(3, smoke=True) == "ioi_random_search:smoke:3"
    assert runner.seed_tag(3, smoke=False) == "ioi_random_search:step4:3"
    calls = []
    monkeypatch.setattr(runner.torch, "set_num_threads", lambda _threads: None)
    monkeypatch.setattr(runner.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(runner, "_run_random", calls.append)

    def unexpected(*_args, **_kwargs):
        pytest.fail("冒烟模式不得执行正式冻结校验")

    monkeypatch.setattr(runner, "verify_frozen", unexpected)
    runner.main(["random", "--smoke", "--out", str(tmp_path / "smoke"), "--allow-scored"])
    assert len(calls) == 1
    assert calls[0].smoke
    with pytest.raises(SystemExit) as exc:
        runner.main(["random", "--smoke", "--out", str(runner.DEFAULT_OUT)])
    assert exc.value.code == 2
    assert len(calls) == 1


def test_frozen_wikitext_override_must_match_hash(tmp_path, monkeypatch, capsys):
    alternate = tmp_path / "other_wikitext.txt"
    alternate.write_text("合成保护文本", encoding="utf-8")
    monkeypatch.setattr(runner, "verify_frozen", lambda _path, **_kwargs: [("data/wikitext2/test.txt", "0" * 64)])
    out = tmp_path / "unwritten"
    with pytest.raises(SystemExit) as exc:
        runner.main(["prepare", "--split", "H", "--allow-scored", "--wikitext", str(alternate), "--out", str(out)])
    assert exc.value.code == 2
    assert not out.exists()
    assert "与冻结表的 SHA-256 不一致" in capsys.readouterr().err


class FakeOracle:
    n_layers = n_heads = 12
    s_max = 11

    def __init__(self, vectors):
        self.vectors = iter(vectors)
        self.queries = []

    def query(self, heads):
        assert len(heads) == 11
        self.queries.append(heads)
        return np.array(next(self.vectors), dtype=np.float64)


REF = {"ld_empty": [4, 4, 4], "delta_g": [1, 2, 3], "delta_star": 1.8, "r_star": 0.5, "dce_g": 1}


def _search(vectors, *, budget, protect_dce=lambda _heads: 0.5, seed=0):
    oracle = FakeOracle(vectors)
    result = runner._run_random_search(oracle, REF, protect_dce, seed=seed, smoke=True, budget=budget)
    return result, oracle


def test_random_stops_at_first_pass_and_counts_e_f_independently():
    protections = iter([3, 0.5])
    result, oracle = _search(
        [[4, 4, 4], [1, 2, 3], [3, 2, 1], [3, 2, 1]],
        budget=10, protect_dce=lambda _heads: next(protections),
    )
    assert result["success"] and not result["censored"]
    assert result["n_draws"] == result["n_prompt_queries"] == len(oracle.queries) == 4
    assert result["total_billed"] == 6
    assert result["n_protect_queries"] == result["n_ef_pass"] == 2
    assert result["first_o_draw"] == result["first_o_billed"] == 2
    assert [draw["total_billed"] for draw in result["draws"]] == [1, 2, 4, 6]
    assert [draw["pass_pr"] for draw in result["draws"]] == [None, None, False, True]
    assert result["final_set"] == result["draws"][-1]["heads"]
    assert analysis.check_k1([result])["verdict"] == "通过"


def test_random_budget_exhausted_without_ef():
    result, _ = _search([[4, 4, 4]] * 3, budget=3)
    assert not result["success"] and result["censored"]
    assert result["n_draws"] == result["total_billed"] == 3
    assert result["n_protect_queries"] == result["n_ef_pass"] == 0
    assert result["first_o_draw"] is None and result["first_o_billed"] is None
    assert result["final_set"] == result["draws"][-1]["heads"]
    assert analysis.check_k1([result])["verdict"] == "通过"


def test_random_protect_refused_at_budget():
    def unexpected(_heads):
        pytest.fail("预算用尽后不得前向保护集")

    result, _ = _search([[4, 4, 4], [3, 2, 1]], budget=2, protect_dce=unexpected)
    assert not result["success"] and result["censored"]
    assert result["protect_refused_at_budget"]
    assert result["n_protect_queries"] == 0
    assert result["n_ef_pass"] == 1
    assert result["total_billed"] == result["first_o_billed"] == 2
    assert result["draws"][-1]["pass_pr"] is None
    assert result["final_delta_ce"] is None
    assert analysis.check_k1([result])["verdict"] == "通过"
    assert analysis.check_k1([{**result, "protect_refused_at_budget": False}])["verdict"] == "未通过"


def test_random_success_on_final_billed_call():
    result, _ = _search([[3, 2, 1]], budget=2)
    assert result["success"] and not result["censored"]
    assert result["total_billed"] == 2
    assert result["first_o_billed"] == 1
    assert analysis.check_k1([result])["verdict"] == "通过"


def test_random_reproducibility():
    first, _ = _search([[4, 4, 4]] * 12, budget=12, seed=7)
    second, _ = _search([[4, 4, 4]] * 12, budget=12, seed=7)
    assert first["seed_tag"] == "ioi_random_search:smoke:7"
    assert [row["heads"] for row in first["draws"]] == [row["heads"] for row in second["draws"]]
    for row in first["draws"]:
        heads = row["heads"]
        assert heads == runner.canonical_heads(heads)
        assert len(set(heads)) == 11


def test_k1_budget_and_billing_errors():
    original, _ = _search([[4, 4, 4]] * 2, budget=2)
    assert analysis.check_k1([{**original, "total_billed": 1}])["verdict"] == "未通过"
    row = {**original, "budget": 1001, "total_billed": 1001, "n_prompt_queries": 1001}
    assert analysis.check_k1([row])["verdict"] == "未通过"
    row = {**original, "budget": 3, "total_billed": 3, "n_prompt_queries": 3, "n_draws": 3}
    assert analysis.check_k1([row])["verdict"] == "未通过"


def test_k1_protection_must_align_with_ef_draw():
    row, _ = _search([[1, 2, 3], [3, 2, 1]], budget=3)
    assert analysis.check_k1([row])["verdict"] == "通过"
    first, second = row["draws"]
    mixed = [{**first, "pass_pr": True, "total_billed": 2}, {**second, "pass_pr": None}]
    assert analysis.check_k1([{**row, "draws": mixed}])["verdict"] == "未通过"


def test_k2_compares_each_run_and_accepts_inclusive_tolerance():
    key, heads = "0.0", ["0.0"]
    previous = {"heads": heads, "delta": 0.0, "corr": 0.0, "delta_ce": 0.0, "pass_s2c": True}
    current = {**previous, "delta": 1e-4, "corr": 1e-4, "delta_ce": 1e-4}
    runs = [
        {"run_id": str(index), "final_set": heads, "success": True, "judgments": [previous]}
        for index in range(32)
    ]
    main = [{"run_id": row["run_id"], "set_key": key} for row in runs]
    exact = analysis.check_k2(main, {key: current}, runs)
    assert exact["verdict"] == "通过" and exact["n_checked"] == 32
    for field in ("delta", "corr", "delta_ce"):
        bad = analysis.check_k2(main, {key: {**current, field: 1.0001e-4}}, runs)
        assert bad["verdict"] == "未通过"
        assert len(bad["failures"]) == 32
    only_last_mismatches = {
        **runs[-1], "judgments": [{**previous, "pass_s2c": False}],
    }
    bad = analysis.check_k2(main, {key: current}, [*runs[:-1], only_last_mismatches])
    assert bad["failures"] == ["31"]
    duplicates = analysis.check_k2([main[0]] * 32, {key: current}, runs)
    assert duplicates["verdict"] == "未通过"
    extra_run = analysis.check_k2(main, {key: current}, [*runs, {**runs[0], "run_id": "extra"}])
    assert extra_run["verdict"] == "未通过"


def test_reeval_rejects_mixed_or_changed_references():
    heldout = {"r_star": 0.5}
    hashes = {"H": runner.reference_sha256(heldout), "seed200": "旧参考量"}
    rows = {"H": {"key": {"split": "H", "reference_sha256": hashes}}}
    analysis._verify_reeval_references(rows, {"H": heldout})
    with pytest.raises(ValueError, match="与当前 prepare 参考量不一致"):
        analysis._verify_reeval_references(rows, {"H": {"r_star": 0.4}})
    rows["H"]["key2"] = {"split": "H", "reference_sha256": {**hashes, "seed200": "另一份参考量"}}
    with pytest.raises(ValueError, match="混用了 seed200 的不同参考量"):
        analysis._verify_reeval_references(rows, {"H": heldout})


def test_object_counts_from_step4():
    step4 = runner.STEP4_DIR
    paths = [step4 / f"part{part}_shard_{i}_of_8.jsonl" for part in (2, 3) for i in range(8)]
    if not all(path.is_file() for path in [step4 / "part1.jsonl", *paths]):
        pytest.skip("缺少第 4 步结果")
    objects = runner.build_objects()
    counts = Counter(row["category"] for row in objects)
    assert counts["main"] == 32
    assert len({row["set_key"] for row in objects if row["category"] == "main"}) == 20
    assert counts["random_s2c"] == 17
    assert counts["reference"] == 13


def test_holdout_excludes_exact_collisions_and_counts_them(monkeypatch):
    vocabulary = {"names": ["Ann", "Bob", "Cam"], "places": ["inn"], "objects": ["pen"]}
    templates = ("{N1} {N2} {N3} {PLACE} {OBJECT}",)
    tokens = {word: index for index, word in enumerate(["Ann", "Bob", "Cam", "inn", "pen"], 1)}

    def encode(text):
        return [tokens[word] for word in text.split()]

    seed = 42
    original = build_ioi_dataset(encode, 0, seed=seed, per_cell=1, templates=templates, **vocabulary)
    excluded = {original[0].text}
    sources = [{"source": "合成提示", "seed": seed, "n_prompts": 1}]
    monkeypatch.setattr(runner, "_vocab", lambda _encode, heldout: vocabulary)
    monkeypatch.setattr(runner, "_exclusions", lambda _split, _encode, _bos: (excluded, sources))
    monkeypatch.setitem(runner.SPLITS, "H", (seed, 43, 1, 1, 1024, templates))
    prompts, abc, _, actual_sources, rejected = runner._heldout_prompts("H", encode, 0)
    assert rejected >= 1
    assert excluded.isdisjoint(prompt.text for prompt in prompts)
    assert [prompt.order for prompt in prompts] == ["ABBA", "BABA"]
    assert len(abc) == 1
    assert actual_sources == sources


def test_smoke_summary_reports_missing_formal_verdicts(tmp_path):
    row, _ = _search([[3, 2, 1]], budget=30)
    path = tmp_path / "random_shard_0_of_1.jsonl"
    with path.open("wb") as handle:
        runner._append_jsonl_row(handle, row)
    analysis.main(["--dir", str(tmp_path)])
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["verdicts"]["IR2"] == {
        "verdict": "缺数据", "median_billed": None, "median_billed_plus_one": None,
    }
    assert summary["mechanical_checks"]["K1"]["verdict"] == "通过"
    assert summary["mechanical_checks"]["K2"]["verdict"] == "缺数据"
    assert not summary["verdicts_valid"]
    assert "缺：正式随机搜索运行" in (tmp_path / "summary.txt").read_text(encoding="utf-8")


def test_invalid_inputs_invalidate_previous_summary(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text('{"verdicts":{"IR2":{"verdict":"成立","median_billed":83}}}', encoding="utf-8")
    (tmp_path / "random_shard_0_of_1.jsonl").write_text("{", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        analysis.main(["--out", str(tmp_path)])
    assert exc.value.code == 2
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["verdicts"]["IR2"] == {"verdict": "缺数据", "median_billed": None}
    assert not summary["verdicts_valid"]


def test_scored_lock_pins_required_files(tmp_path, monkeypatch):
    seen = {}

    def refuse(_path, **kwargs):
        seen.update(kwargs)
        raise runner.NotFrozenError("没冻结")

    monkeypatch.setattr(runner, "verify_frozen", refuse)
    with pytest.raises(SystemExit):
        runner.main(["prepare", "--split", "H", "--allow-scored", "--out", str(tmp_path / "out")])
    assert tuple(seen["required"]) == runner.REQUIRED_FILES
    for rel in ("scripts/run_ioi_heldout.py", "scripts/analyze_ioi_heldout.py", "data/wikitext2/test.txt",
                "runs/ioi_step4/part3_shard_7_of_8.jsonl", "scripts/run_ioi_step4.py", "scripts/run_ioi.py",
                "scripts/feas_greater_than.py", "scripts/analyze_gpt2_heads_llm.py", "scripts/analyze_ioi_step4.py",
                "src/wspb/ioi/__init__.py", "src/wspb/ioi/methods.py", "src/wspb/ioi/verdicts.py"):
        assert rel in runner.REQUIRED_FILES, rel
    assert not (tmp_path / "out").exists()


def test_scored_reeval_requires_pinned_objects(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_load_reference", lambda *_a, **_k: pytest.fail("应先核对对象清单"))
    monkeypatch.setattr(runner, "build_objects", lambda *_a, **_k: [{"id": "x"}])
    pin = tmp_path / "objects.json"
    monkeypatch.setattr(runner, "OBJECTS_PIN", pin)
    args = argparse.Namespace(split="H", out=tmp_path / "out", shard=(0, 1))
    with pytest.raises(ValueError, match="缺少钉住的对象清单"):
        runner._run_reeval(args)
    pin.write_text(json.dumps({"objects": [{"id": "y"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        runner._run_reeval(args)
    assert not (tmp_path / "out").exists()


def test_prepare_refuses_concurrent_run(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    lock = (out / "prepare_H.lock").open("a+b")
    runner._lock_exclusive(lock)
    monkeypatch.setattr(runner, "_run_prepare_locked", lambda _args: pytest.fail("锁被占时不应开始计算"))
    try:
        with pytest.raises(SystemExit, match="正由另一进程计算"):
            runner._run_prepare(argparse.Namespace(split="H", out=out))
    finally:
        lock.close()
