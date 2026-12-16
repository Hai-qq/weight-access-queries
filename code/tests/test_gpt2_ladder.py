"""GPT-2 反馈阶梯的合成验证与已有结果的只读回归。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from wspb.ioi.criterion import STEP4_BUDGET, BilledOracle, BillingCounter, TwoRegionJudge
from wspb.ioi.methods import SyntheticOracle, group_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_gpt2_ladder as analysis  # noqa: E402
import run_gpt2_ladder as ladder  # noqa: E402


def _sha256_int(tag):
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest(), "big")


def _synthetic(budget, *, fn=None, n_layers=1, n_heads=2, k=1):
    oracle = SyntheticOracle(
        fn or (lambda heads: -0.26 if heads else 0.0),
        n_layers=n_layers, n_heads=n_heads, s_max=k, budget=budget,
    )
    counter = BillingCounter(budget)
    return BilledOracle(oracle, counter=counter), counter


@pytest.mark.parametrize("g", [0.1, 0.5])
def test_k3_rounded_view_only_exposes_grid(g):
    billed, counter = _synthetic(20)
    view = ladder.RoundedView(ladder._EvaluationChannel(billed, [0.0], 1.0, g))
    assert {name for name in dir(view) if not name.startswith("_")} == {
        "query", "n_queries", "budget", "s_max", "n_layers", "n_heads", "log",
    }
    with pytest.raises(TypeError):
        vars(view)
    with pytest.raises(AttributeError):
        view.__dict__
    assert not any(hasattr(view, name) for name in ("_channel", "_billed", "_baseline", "_delta_g", "_last_vector"))

    result = group_split(view, 0.9, s=1, seed=0, k=1)
    assert result.query_log == view.log
    assert counter.total == len(view.log)
    assert view.log[0] == {"heads": [], "mean_ld": 0.0}
    for query in result.query_log:
        assert query.keys() == {"heads", "mean_ld"}
        assert ladder.on_grid(query["mean_ld"], g)
        if query["heads"]:
            assert query["mean_ld"] == pytest.approx(-0.3 if g == 0.1 else -0.5)
            assert query["mean_ld"] != -0.26
    assert billed.log[-1]["mean_ld"] == -0.26


@pytest.mark.parametrize("scaled, expected", [(0.5, 0.5), (1.5, 1.0), (-0.5, 0.0), (-1.5, -0.5)])
def test_round_half_grid(scaled, expected):
    billed, _ = _synthetic(3, fn=lambda heads: -0.5 * scaled)
    view = ladder.RoundedView(ladder._EvaluationChannel(billed, [0.0], 1.0, 0.5))
    np.testing.assert_array_equal(view.query([(0, 0)]), [-expected])
    np.testing.assert_array_equal(view.query(()), [0.0])
    assert view.n_queries == 2


@pytest.mark.parametrize(
    "circuit, split, tier, seed, attempt, expected",
    [
        ("gt", "eval", "raw", 0, 0, _sha256_int("gt_group_split:search:7:0")),
        ("gt", "calib", "r0.5", 1, 0, _sha256_int("gt_group_split:7:1")),
        ("ioi", "seed200", "r0.1", 1, 0, int(1)),
        ("gt", "eval", "r0.1", 0, 0, _sha256_int("gt_group_split:search:7:0")),
        ("gt", "eval", "r0.5", 0, 0, _sha256_int("gt_group_split:search:7:0")),
        ("ioi", "seed0", "raw", 0, 1, _sha256_int("gpt2_ladder:ioi:seed0:raw:0:1")),
        ("ioi", "seed0", "r0.5", 0, 1, _sha256_int("gpt2_ladder:ioi:seed0:0.5:0:1")),
    ],
)
def test_search_seed(circuit, split, tier, seed, attempt, expected):
    assert ladder.attempt_seed(circuit, split, tier, seed, attempt) == expected


def test_restarts_bill_queries_across_attempts():
    billed, counter = _synthetic(7)
    judge = TwoRegionJudge([0.0], [1.0], 0.5, 1.0, lambda heads: 0.0, counter=counter, max_heads=1)
    row = ladder.run_search(billed, judge, "ioi", "seed0", "r0.1", 5, ["0.0"], {}, {})
    restart = _sha256_int("gpt2_ladder:ioi:seed0:0.1:5:1")
    assert row["attempt_seeds"] == [5, restart]
    assert row["n_restarts"] == 1
    assert row["trace"][0]["trace"][-1]["n_queries"] == 4
    assert row["trace"][1]["trace"][0]["n_queries"] == 5
    assert row["n_prompt_queries"] == row["total_billed"] == 7
    assert row["n_protect_queries"] == 0
    assert row["censored"] and not row["success"]


class VectorOracle(SyntheticOracle):
    """保留合成预言机的计数和日志，在返回通道提供有相关性的逐提示向量。"""

    def query(self, heads):
        value = super().query(heads)[0]
        return np.array([0.8 * value, 1.2 * value])


def test_accept_uses_true_vector_even_when_rounded_value_looks_sufficient():
    counter = BillingCounter(3)
    oracle = VectorOracle(lambda heads: -0.88 if heads else 0.0, n_layers=1, n_heads=1, s_max=1)
    judge = TwoRegionJudge([0.0, 0.0], [0.8, 1.2], 0.5, 1.0, lambda heads: 0.0, counter=counter, max_heads=1)
    row = ladder.run_search(BilledOracle(oracle, counter), judge, "ioi", "seed0", "r0.1", 0, ["0.0"], {}, {})
    assert row["shown_values"][-1] == pytest.approx(0.9)
    assert row["final_delta_ratio"] == pytest.approx(0.88)
    assert row["final_corr"] == pytest.approx(1.0)
    assert not row["judgments"][0]["pass_e"]
    assert row["n_protect_queries"] == 0
    assert row["censored"]


def test_accept_asserts_matching_last_heads():
    billed, _ = _synthetic(2)
    channel = ladder._EvaluationChannel(billed, [0.0], 1.0, 0.1)
    view = ladder.RoundedView(channel)
    shown = view.query([(0, 0)])
    with pytest.raises(AssertionError):
        channel._accept(lambda *_: pytest.fail("头集不匹配不应交给判据。"))([(0, 1)], shown)


def _binary(success_at, budget):
    calls = 0

    def response(heads):
        nonlocal calls
        calls += 1
        return -1.0 if calls >= success_at else -0.1

    counter = BillingCounter(budget)
    billed = BilledOracle(VectorOracle(response, s_max=7), counter)
    judge = TwoRegionJudge(
        [0.0, 0.0], [0.8, 1.2], 0.5, 1.0, lambda heads: 0.75, counter=counter, max_heads=7,
    )
    return ladder.run_search(billed, judge, "gt", "calib", "binary", 17, [], {}, {})


def test_binary_returns_bits_stops_at_first_success_and_repeats_seed():
    row = _binary(success_at=3, budget=9)
    seeded_again = _binary(success_at=3, budget=9)
    seed = _sha256_int("gpt2_ladder:gt:calib:binary:17")
    rng = np.random.default_rng(seed)
    assert row["attempt_seeds"] == [seed]
    assert row["trace"] == seeded_again["trace"]
    assert [step["heads"] for step in row["trace"]] == [
        [f"{index // 12}.{index % 12}" for index in sorted(rng.choice(144, size=7, replace=False))]
        for _ in range(3)
    ]
    assert [step["shown"] for step in row["trace"]] == [0, 0, 1]
    assert row["shown_values"] == [0, 1] and row["shown_on_grid"] is True
    assert row["success"] and not row["censored"]
    assert row["n_prompt_queries"] == 3
    assert row["n_protect_queries"] == 1
    assert row["first_o_billed"] == 3


def test_binary_censors_when_protection_budget_is_exhausted():
    row = _binary(success_at=3, budget=3)
    assert row["censored"] and not row["success"]
    assert row["total_billed"] == row["n_prompt_queries"] == 3
    assert row["n_protect_queries"] == 0
    assert row["first_o_billed"] == 3
    assert row["shown_values"] == [0]
    assert row["judgments"][-1]["budget_exhausted_at_protect"]


@pytest.mark.parametrize(
    "label, n, successes, middle, expected",
    [
        ("LG1", 10, 3, 198, "成立"), ("LG1", 10, 4, 198, "部分成立"),
        ("LG1", 10, 7, 198, "部分成立"), ("LG1", 10, 8, 198, "不成立"),
        ("LG1", 10, 8, 199, "部分成立"),
        ("LG2", 10, 0, None, "成立"), ("LG2", 10, 1, None, "部分成立"),
        ("LG2", 10, 2, None, "部分成立"), ("LG2", 10, 3, None, "不成立"),
        ("LG3", 10, 8, 208, "成立"), ("LG3", 10, 8, 209, "部分成立"),
        ("LG3", 10, 6, 208, "部分成立"), ("LG3", 10, 5, 208, "不成立"),
        ("LG4", 10, 3, None, "成立"), ("LG4", 10, 2, None, "部分成立"),
        ("LG4", 10, 1, None, "部分成立"), ("LG4", 10, 0, None, "不成立"),
        ("LG5", 10, 0, None, "成立"), ("LG5", 10, 1, None, "部分成立"),
        ("LG5", 10, 2, None, "不成立"), ("LG5", 3, 0, None, "成立"),
        ("LG5", 0, 0, None, "缺数据"),
        ("LG6", 10, 5, None, "成立"), ("LG6", 10, 4, None, "部分成立"),
        ("LG6", 10, 2, None, "部分成立"), ("LG6", 10, 1, None, "不成立"),
        ("LG1", 9, 3, 198, "缺数据"), ("LG2", 11, 0, None, "运行数超出"),
        ("LG3", 9, 8, 208, "缺数据"), ("LG4", 9, 6, None, "缺数据"),
        ("LG6", 9, 5, None, "缺数据"),
    ],
)
def test_verdict_boundaries(label, n, successes, middle, expected):
    assert analysis.verdict(label, n, successes, middle) == expected


@pytest.fixture
def fake_prereg(tmp_path, monkeypatch):
    prereg = tmp_path / "fake.md"
    prereg.write_text("## 七、文件哈希\n| `scripts/runner.py` | 待填 |\n", encoding="utf-8")
    monkeypatch.setattr(ladder, "PREREG_PATH", prereg)
    return prereg


@pytest.mark.parametrize(
    "circuit, split, mode",
    [
        ("gt", "eval", ["--tiers", "r0.1", "--seeds", "0"]),
        ("gt", "eval", ["--tiers", "r0.5", "--seeds", "0"]),
        ("gt", "eval", ["--tiers", "binary", "--seeds", "0"]),
        ("gt", "eval", ["--tiers", "raw", "r0.1", "--seeds", "0"]),
        ("ioi", "seed200", ["--tiers", "r0.1", "--seeds", "0"]),
        ("ioi", "seed200", ["--tiers", "r0.5", "--seeds", "0"]),
        ("gt", "eval", ["--reeval-heldout"]),
        ("ioi", "seed200", ["--reeval-heldout"]),
    ],
)
@pytest.mark.parametrize("allow", [False, True])
def test_scored_lock_before_any_output(circuit, split, mode, allow, fake_prereg, monkeypatch, capsys):
    root = fake_prereg.parent
    output = root / "out"

    def unexpected(*args, **kwargs):
        pytest.fail("拒绝作业必须先于分片执行、模型加载和输出。")

    for name in ("GTSplitSetup", "load_gpt2", "write_atomic", "_run_shard", "_reeval_heldout"):
        monkeypatch.setattr(ladder, name, unexpected)
    args = ["--circuit", circuit, "--split", split, "--out", str(output), *mode]
    if allow:
        args.append("--allow-scored")
    before = set(root.iterdir())
    with pytest.raises(SystemExit) as error:
        ladder.main(args)
    assert error.value.code != 0
    expected = "fake.md 没有冻结" if allow else "必须显式传 --allow-scored"
    assert expected in capsys.readouterr().err
    assert set(root.iterdir()) == before
    assert not output.exists()


@pytest.mark.parametrize(
    "circuit, split, extra, reason",
    [
        ("gt", "eval", [], "必须显式传 --allow-scored"),
        ("ioi", "seed200", [], "必须显式传 --allow-scored"),
        ("gt", "calib", ["--budget", "25"], "只有 --smoke 可改小预算"),
        ("gt", "eval", ["--allow-scored", "--smoke"], "--smoke 只允许 calib 或 seed0"),
        ("gt", "calib", ["--smoke", "--out", str(ladder.DEFAULT_OUT)], "--smoke 只允许写入"),
    ],
)
def test_invalid_raw_stops_before_launch(circuit, split, extra, reason, tmp_path, monkeypatch, capsys):
    output = tmp_path / "out"
    monkeypatch.setattr(ladder, "_run_shard", lambda _: pytest.fail("非法作业启动了。"))
    with pytest.raises(SystemExit) as error:
        ladder.main(["--circuit", circuit, "--split", split, "--out", str(output), "--tiers", "raw", "--seeds", "0", *extra])
    assert error.value.code != 0
    assert reason in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    "circuit, split, tier, extra",
    [
        ("gt", "calib", "r0.1", ["--smoke", "--budget", "25"]),
        ("ioi", "seed0", "r0.5", []),
        ("gt", "eval", "raw", ["--allow-scored"]),
        ("ioi", "seed200", "raw", ["--allow-scored"]),
    ],
)
def test_calib_and_explicit_raw_do_not_check_freeze(circuit, split, tier, extra, tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "ROOT", tmp_path / "project")
    monkeypatch.setattr(ladder.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(ladder, "verify_frozen", lambda *_args, **_kwargs: pytest.fail("这个作业不查冻结。"))
    monkeypatch.setattr(ladder.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(ladder.torch, "set_num_interop_threads", lambda _: None)
    seen = []
    monkeypatch.setattr(ladder, "_run_shard", seen.append)
    ladder.main([
        "--circuit", circuit, "--split", split, "--tiers", tier, "--seeds", "0",
        "--out", str(tmp_path / "out"), *extra,
    ])
    assert len(seen) == 1 and seen[0].split == split


def test_existing_results_can_be_described_without_model(tmp_path):
    runs = ladder.RUNS
    if not all((
        any((runs / "gt_formal/search").glob("results_*.jsonl")),
        any((runs / "ioi_step4").glob("part3_*.jsonl")),
        (runs / "ioi/methods.jsonl").is_file(),
        (runs / "ioi/reference.json").is_file(),
    )):
        pytest.skip("缺少已有运行结果。")
    report = analysis.analyze(tmp_path)
    assert report["descriptions"]["gt/raw"]["successes"] == 10
    assert report["descriptions"]["ioi/raw"]["successes"] == 10
    assert report["descriptions"]["gt/binary"]["n"] == 3
    assert report["gt_binary_rate"]["historical_samples"] == 3000
    assert report["visibility"]["ioi"]["delta_g"] == pytest.approx(1.8813, abs=1e-3)
    assert report["K1"]["verdict"] == "通过"
    assert report["K2"]["verdict"] == "缺数据"
    assert report["LG0"]["verdict"] == "不满足"
    assert report["verdicts"]["LG1"]["verdict"] == "仅描述"


def test_k1_checks_attempt_trace_even_when_the_value_summary_is_on_grid():
    row = {
        "run_id": "r0.5_seed0", "n_prompt_queries": 3, "n_protect_queries": 1, "total_billed": 4,
        "shown_on_grid": True, "shown_values": [0.0, 0.5],
        "trace": [{"trace": [{"event": "baseline", "mean_ld": 0.0}, {"event": "verify", "delta": 0.6}]}],
    }
    check = analysis.check_k1([("gt", "eval", "r0.5", row)])
    assert check["verdict"] == "不通过"
    assert check["failed"] == ["gt/eval/r0.5_seed0"]


def test_k2_compares_sets_without_order_and_requires_both_seeds():
    old = {"seed": 0, "final_set": ["0.0", "0.1"], "total_billed": 10}
    new = {**old, "final_set": ["0.1", "0.0"]}
    scored = {("gt", "raw"): [old], ("ioi", "raw"): [old]}
    partial = analysis.check_k2({"gt": [new], "ioi": [new]}, scored)
    assert partial["verdict"] == "缺数据"
    assert [item["match"] for item in partial["details"]] == [True, None, True, None]
    failed = analysis.check_k2({"gt": [{**new, "total_billed": 11}], "ioi": [new]}, scored)
    assert failed["verdict"] == "不通过"


def test_scored_lock_pins_required_files(tmp_path, monkeypatch):
    seen = {}

    def refuse(_path, **kwargs):
        seen.update(kwargs)
        raise ladder.NotFrozenError("没冻结")

    monkeypatch.setattr(ladder, "verify_frozen", refuse)
    with pytest.raises(SystemExit):
        ladder.main(["--circuit", "gt", "--split", "eval", "--tiers", "r0.1", "--seeds", "0",
                     "--allow-scored", "--out", str(tmp_path / "out")])
    assert tuple(seen["required"]) == ladder.REQUIRED_FILES
    for rel in ("scripts/run_gpt2_ladder.py", "scripts/analyze_gpt2_ladder.py", "src/wspb/ioi/methods.py",
                "src/wspb/greater_than/__init__.py", "src/wspb/greater_than/oracle.py", "src/wspb/greater_than/runner.py",
                "src/wspb/ioi/model.py", "src/wspb/ioi/__init__.py", "scripts/run_gt_formal.py"):
        assert rel in ladder.REQUIRED_FILES, rel
    assert not (tmp_path / "out").exists()


def test_scored_analysis_reads_only_pinned_records(tmp_path, monkeypatch):
    """计分汇总读的已有记录都要钉在 REQUIRED_FILES（预注册第七节）里；(a) 的正式输出由 (a) 自己的冻结锁和逐行检查管。"""
    if not (ladder.RUNS / "gt_formal/search").is_dir() or not (ladder.RUNS / "ioi_step4").is_dir():
        pytest.skip("这台机器没有已有记录（runs/ 只在 PC 上齐全）")
    seen = []
    real_jsonl, real_json = analysis.read_jsonl, analysis.read_json

    def spy_jsonl(paths):
        paths = list(paths)
        seen.extend(paths)
        return real_jsonl(paths)

    def spy_json(path):
        seen.append(path)
        return real_json(path)

    monkeypatch.setattr(analysis, "read_jsonl", spy_jsonl)
    monkeypatch.setattr(analysis, "read_json", spy_json)
    out = (tmp_path / "out").resolve()
    out.mkdir()
    analysis.analyze(out)
    a_outputs = (ladder.RUNS / "ioi_heldout").resolve()
    read = {
        Path(path).resolve().relative_to(ladder.ROOT).as_posix()
        for path in seen
        if not Path(path).resolve().is_relative_to(out) and not Path(path).resolve().is_relative_to(a_outputs)
    }
    unpinned = sorted(read - set(ladder.REQUIRED_FILES))
    assert not unpinned, f"计分汇总读了没钉住的文件 {unpinned}：加进 run_gpt2_ladder.LEGACY_DATA，再更新预注册第七节。"
    assert set(ladder.LEGACY_DATA) <= read, f"LEGACY_DATA 里有计分汇总不读的文件：{sorted(set(ladder.LEGACY_DATA) - read)}"


@pytest.mark.parametrize("tier, seed", [("r0.1", 10), ("r0.5", 10), ("binary", 7), ("raw", 2)])
def test_scored_seed_range_per_tier(tier, seed, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ladder, "verify_frozen", lambda *_a, **_k: [])
    monkeypatch.setattr(ladder, "_run_shard", lambda _: pytest.fail("越界种子的作业启动了。"))
    with pytest.raises(SystemExit):
        ladder.main(["--circuit", "gt", "--split", "eval", "--tiers", tier, "--seeds", str(seed),
                     "--allow-scored", "--out", str(tmp_path / "out")])
    error = capsys.readouterr().err
    assert ("只重跑 K2 种子" if tier == "raw" else "只许种子") in error
    assert not (tmp_path / "out").exists()


def test_resume_refuses_smoke_or_other_budget_results(tmp_path):
    destination = tmp_path / "gt_calib"
    destination.mkdir()
    (destination / "r0.1_seed0.json").write_text(json.dumps({"budget": 25, "smoke": True}), encoding="utf-8")
    args = argparse.Namespace(
        circuit="gt", split="calib", tiers=["r0.1"], seeds=[0], shard=(0, 1), out=tmp_path,
        budget=1000, smoke=False,
    )
    with pytest.raises(SystemExit, match="预算或冒烟标记和本次不同"):
        ladder._run_shard(args)


def test_calib_mode_only_describes(tmp_path):
    report = analysis.analyze(tmp_path, runs=tmp_path / "no_runs", calib=True)
    assert {item["verdict"] for item in report["verdicts"].values()} == {"仅描述"}


def test_smoke_rows_fail_k1():
    row = {"run_id": "raw_seed0", "n_prompt_queries": 25, "n_protect_queries": 0, "total_billed": 25,
           "budget": 25, "smoke": True}
    assert analysis.check_k1([("gt", "calib", "raw", row)])["verdict"] == "不通过"


def _a_row(seed, *, success=False, final_set=(), **fields):
    """(a) 第二部分正式随机运行的一行，计费轨迹自洽、能过 (a) 的 K1：成功的第一抽就过；失败的抽满预算都没过 (E)(F)。"""
    if success:
        draws = [{"pass_e": True, "pass_f": True, "pass_o": True, "pass_pr": True, "pass_s2c": True,
                  "total_billed": 2, "prompt_query": 1}]
        counts = {"n_prompt_queries": 1, "n_protect_queries": 1, "total_billed": 2, "n_ef_pass": 1,
                  "first_o_draw": 1, "first_o_billed": 1}
    else:
        draws = [{"pass_e": False, "pass_f": False, "pass_o": False, "pass_pr": None, "pass_s2c": False,
                  "total_billed": index, "prompt_query": index} for index in range(1, STEP4_BUDGET + 1)]
        counts = {"n_prompt_queries": STEP4_BUDGET, "n_protect_queries": 0, "total_billed": STEP4_BUDGET, "n_ef_pass": 0,
                  "first_o_draw": None, "first_o_billed": None}
    return {"run_id": f"random_seed{seed}", "seed": seed, "seed_tag": f"ioi_random_search:step4:{seed}",
            "budget": STEP4_BUDGET, "metadata": {"smoke": False}, "success": success, "censored": not success,
            "n_draws": len(draws), "protect_refused_at_budget": False, "draws": draws, "final_set": list(final_set),
            **counts, **fields}


def test_ioi_binary_rows_come_from_prereg_a(tmp_path):
    shard = tmp_path / "ioi_heldout" / "random_shard_0_of_1.jsonl"
    shard.parent.mkdir()
    rows = [
        _a_row(0, success=True, final_set=["9.9", "10.0", "0.1"]),
        _a_row(1),
    ]
    shard.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    loaded = analysis._ioi_binary_from_a(tmp_path)
    assert [row["run_id"] for row in loaded] == ["binary_random_seed0", "binary_random_seed1"]
    assert loaded[0]["overlap_with_G"] == 2 and loaded[0]["source"] == "预注册 (a) 第二部分"
    assert analysis.describe(loaded)["successes"] == 1


@pytest.mark.parametrize("bad, message", [
    (_a_row(1, metadata={"smoke": True}), "metadata.smoke"),
    (_a_row(1, metadata={}), "metadata.smoke"),
    (_a_row(1, budget=25), "预算"),
    (_a_row(1, seed_tag="ioi_random_search:smoke:1"), "seed_tag"),
    (_a_row(30, run_id="random_seed30", seed_tag="ioi_random_search:step4:30"), "不在 0–29"),
    (_a_row(1, run_id="random_seed2"), "对不上"),
    (_a_row(0), "重复出现"),
    (_a_row(1, total_billed=STEP4_BUDGET - 1), "K1"),
])
def test_ioi_binary_from_a_refuses_non_formal_rows(tmp_path, bad, message):
    shard = tmp_path / "ioi_heldout" / "random_shard_0_of_1.jsonl"
    shard.parent.mkdir()
    shard.write_text("".join(json.dumps(row) + "\n" for row in (_a_row(0), bad)), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        analysis._ioi_binary_from_a(tmp_path)


def _write_a_summary(runs, valid, ir2=None):
    path = runs / "ioi_heldout" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    ir2 = {"verdict": "成立", "median_billed": 90} if ir2 is None else ir2
    path.write_text(json.dumps({"verdicts_valid": valid, "verdicts": {"IR2": ir2}}), encoding="utf-8")


def test_ioi_ir2_read_only_when_scored_and_valid(tmp_path):
    assert analysis._ioi_ir2(tmp_path, calib=False)["verdict"] == "待 (a)"
    _write_a_summary(tmp_path, valid=False)
    assert analysis._ioi_ir2(tmp_path, calib=False) == {"verdict": "(a) 判定无效或缺 IR2", "median_billed": None}
    (tmp_path / "ioi_heldout" / "summary.json").write_text(json.dumps({"verdicts_valid": False, "verdicts": None}), encoding="utf-8")
    assert analysis._ioi_ir2(tmp_path, calib=False)["verdict"] == "(a) 判定无效或缺 IR2"
    _write_a_summary(tmp_path, valid=True)
    assert analysis._ioi_ir2(tmp_path, calib=False)["verdict"] == "(a) 随机运行读到 0/30 个，不引用"
    rows = [_a_row(seed, success=seed < 20) for seed in range(30)]
    shard = tmp_path / "ioi_heldout" / "random_shard_0_of_1.jsonl"
    shard.write_text("".join(json.dumps(row) + "\n" for row in rows[:29]), encoding="utf-8")
    assert analysis._ioi_ir2(tmp_path, calib=False)["verdict"] == "(a) 随机运行读到 29/30 个，不引用"
    shard.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _, now = analysis.check_a_ir(rows)
    current = {"verdict": now["verdict"], "median_billed": now["median_billed"]}
    assert current != {"verdict": "成立", "median_billed": 90}
    assert analysis._ioi_ir2(tmp_path, calib=False)["verdict"] == "(a) 汇总的 IR2 和当前记录重算的不一致，不引用"
    other_verdict = "不成立" if current["verdict"] != "不成立" else "成立"
    for wrong in ({**current, "verdict": other_verdict}, {**current, "median_billed": 12345}):  # 只错一项也拒绝
        _write_a_summary(tmp_path, valid=True, ir2=wrong)
        assert analysis._ioi_ir2(tmp_path, calib=False)["verdict"] == "(a) 汇总的 IR2 和当前记录重算的不一致，不引用"
    _write_a_summary(tmp_path, valid=True, ir2=current)
    assert analysis._ioi_ir2(tmp_path, calib=False) == current
    # 正式汇总把读过一次的记录传进来时，以传入的为准（不再读第二遍）
    assert analysis._ioi_ir2(tmp_path, calib=False, a_rows=rows[:29])["verdict"] == "(a) 随机运行读到 29/30 个，不引用"
    assert analysis._ioi_ir2(tmp_path, calib=True)["median_billed"] is None


def test_calib_report_ignores_a_summary(tmp_path):
    runs = tmp_path / "runs"
    _write_a_summary(runs, valid=True)
    report = analysis.analyze(tmp_path, runs=runs, calib=True)
    assert report["verdicts"]["LG5"]["ioi_ir2"] == {"verdict": "校准模式不读", "median_billed": None}


def _full_scored(circuit):
    rows = [{"run_id": f"r{index}", "success": False} for index in range(analysis.EXPECTED_RUNS)]
    scored = {(circuit, "raw"): [], (circuit, "r0.1"): list(rows), (circuit, "r0.5"): list(rows)}
    if circuit == "gt":
        scored[circuit, "binary"] = [{"source": "旧随机抽样"}] * 5 + [{}] * analysis.BINARY_NEW_RUNS
    else:
        scored[circuit, "binary"] = [{"source": "预注册 (a) 第二部分"}] * 30
    return scored


def test_scored_runs_missing_counts_each_tier():
    for circuit in ("gt", "ioi"):
        assert analysis.scored_runs_missing(_full_scored(circuit)) == {}
    ioi = _full_scored("ioi")
    ioi["ioi", "binary"] = ioi["ioi", "binary"][:29]
    ioi["ioi", "r0.5"] = ioi["ioi", "r0.5"][:7]
    assert analysis.scored_runs_missing(ioi) == {"ioi/r0.5": 3, "ioi/binary": 1}
    gt = _full_scored("gt")
    gt["gt", "binary"] = [row for row in gt["gt", "binary"] if row]  # 只剩旧抽样，新跑的 7 个都缺
    assert analysis.scored_runs_missing(gt) == {"gt/binary": analysis.BINARY_NEW_RUNS}


def test_reeval_refuses_incomplete_scored_runs(tmp_path, monkeypatch):
    scored = _full_scored("ioi")
    scored["ioi", "binary"] = scored["ioi", "binary"][:29]  # (a) 的一个分片暂时缺失，少了 1 个种子
    monkeypatch.setattr(analysis, "load_scored_runs", lambda *args, **kwargs: scored)
    monkeypatch.setattr(ladder, "_open_ioi", lambda *args, **kwargs: pytest.fail("没齐不应加载模型"))
    args = argparse.Namespace(out=tmp_path, circuit="ioi", split="seed200")
    with pytest.raises(ValueError, match="还没齐"):
        ladder._reeval_heldout(args)
    assert not (tmp_path / "ioi_heldout_reeval.jsonl").exists()


def _fake_legacy_runs(runs):
    for rel in ladder.LEGACY_DATA:
        path = runs / Path(rel).relative_to("runs")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


def test_scored_reads_exactly_the_pinned_legacy_shards(tmp_path):
    runs = tmp_path / "runs"
    _fake_legacy_runs(runs)
    names = [path.name for path in analysis._pinned_paths(runs, "gt_formal/search", "results_*.jsonl")]
    assert names == [f"results_shard_{i}_of_4.jsonl" for i in range(4)]
    assert len(analysis._pinned_paths(runs, "ioi_step4", "part3_*.jsonl")) == 8
    extra = runs / "gt_formal/search/results_backup.jsonl"
    extra.write_text("", encoding="utf-8")
    for read_scored in (
        lambda: analysis.analyze(tmp_path / "out", runs=runs),  # 正式汇总
        lambda: analysis.load_scored_runs(tmp_path / "out", runs, circuit="gt"),  # 留出复评读的计分运行
    ):
        with pytest.raises(ValueError, match="钉住"):
            read_scored()
    with pytest.raises(ValueError, match="钉住"):
        analysis._gt_history(runs, "search", pinned=True)
    assert analysis._gt_history(runs, "search") == []  # 校准和描述不受这条限制
    extra.unlink()
    (runs / "ioi_step4/part3_shard_7_of_8.jsonl").unlink()
    with pytest.raises(ValueError, match="钉住"):
        analysis.load_scored_runs(tmp_path / "out", runs, circuit="ioi")


def test_scored_analysis_entry_checks_freeze_before_reading(tmp_path, monkeypatch):
    def not_frozen(_path, **kwargs):
        assert tuple(kwargs["required"]) == ladder.REQUIRED_FILES
        raise analysis.NotFrozenError("没冻结")

    def must_not_read(*_args, **_kwargs):
        raise AssertionError("冻结核对没过就读了输入")

    monkeypatch.setattr(analysis, "verify_frozen", not_frozen)
    monkeypatch.setattr(analysis, "analyze", must_not_read)
    with pytest.raises(SystemExit):
        analysis.main(["--dir", str(tmp_path)])
    assert not any(tmp_path.iterdir())

    class Reached(Exception):
        pass

    def reached(*_args, **_kwargs):
        raise Reached

    monkeypatch.setattr(analysis, "verify_frozen", must_not_read)
    monkeypatch.setattr(analysis, "analyze", reached)
    with pytest.raises(Reached):
        analysis.main(["--dir", str(tmp_path), "--calib"])


def test_scored_and_heldout_references_are_pinned(tmp_path, monkeypatch):
    """计分和留出复评打开的参考量都要钉在 REQUIRED_FILES 里（在加载模型之前读）。"""
    seen = []

    class Stop(Exception):
        pass

    def record(path):
        seen.append(Path(path).resolve().relative_to(ladder.ROOT).as_posix())
        raise Stop

    monkeypatch.setattr(ladder, "read_json", record)
    for part in ("search", "heldout"):
        with pytest.raises(Stop):
            ladder._open_gt(part, True)
    for split in ("seed200", "heldout"):
        with pytest.raises(Stop):
            ladder._open_ioi(split, tmp_path)
    assert seen == [
        "runs/gt_formal/search/reference.json", "runs/gt_formal/heldout/reference.json",
        "runs/ioi_step4/fresh_reference.json", "runs/ioi_heldout/prepare_H.json",
    ]
    assert set(seen) <= set(ladder.REQUIRED_FILES)
