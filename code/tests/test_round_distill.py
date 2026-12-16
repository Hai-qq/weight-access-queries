"""用合成取整任务覆盖 scanfit，并验证冻结锁和预注册的判定边界。

测试口径见 docs/round_distill_strategy.md 和 prereg/2026-12-08_round_distill.md。
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import wspb.round_distill as scanfit
from wspb.blackbox import TaskSpec, _raw_matches_spec
from wspb.patches import Patch
from wspb.prereg_lock import hash_table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_round_distill as analysis  # noqa: E402
import run_round_distill as runner  # noqa: E402


def _rounded_task(contributions: np.ndarray, base: list[float], target: list[int], k: int) -> tuple:
    baseline = np.asarray(base)
    wanted = np.asarray(target)
    orig = np.rint(baseline).astype(int)
    spec = TaskSpec("synthetic", len(contributions), k, orig, wanted, orig != wanted, 1.0, 1.0,
                    inputs=np.zeros((len(orig), 1)))
    history: list[tuple[int, ...]] = []

    class Oracle:
        n_queries = 0

        def query(self, patch: Patch) -> np.ndarray:
            assert not patch.zero_inputs
            assert len(patch.zero_units) <= spec.k
            assert patch.zero_units not in history
            history.append(patch.zero_units)
            self.n_queries += 1
            return np.rint(baseline - contributions[list(patch.zero_units)].sum(axis=0)).astype(int)

    return spec, Oracle(), history


def _exact_task() -> tuple:
    return _rounded_task(np.diag([2, 3, 4, 5, 6]), [2, 3, 4, 5, 6], [0, 0, 4, 5, 6], 2)


class _PublicOnly:
    def __init__(self, value, allowed: set[str]) -> None:
        self._value = value
        self._allowed = allowed

    def __getattribute__(self, name: str):
        if name not in object.__getattribute__(self, "_allowed"):
            raise AssertionError(f"访问了未公开字段 {name}")
        return getattr(object.__getattribute__(self, "_value"), name)


@pytest.mark.parametrize("denoise", ["none", "relu_lp"])
def test_exact_solution_and_public_only(denoise: str) -> None:
    snapshots = []
    for _ in range(2):
        spec, oracle, history = _exact_task()
        public_spec = _PublicOnly(spec, {
            "n_hidden", "k", "orig_fn", "target_fn", "target_mask", "target_acc", "protect_acc", "inputs",
        })
        public_oracle = _PublicOnly(oracle, {"query", "n_queries"})
        stats: dict = {}
        result = scanfit.run_scanfit(
            public_oracle, public_spec, np.random.default_rng(42), 20,
            config=replace(scanfit.DEFAULT_CONFIG, denoise=denoise), stats=stats,
        )
        assert result == ((0, 1), "stage=verify; rank=1")
        assert oracle.n_queries == spec.n_hidden + 2
        assert history == [(), (0,), (1,), (2,), (3,), (4,), (0, 1)]
        assert stats["queries"] == {"scan": 6, "verify": 1, "complete": 0, "regress_sample": 0, "regress_verify": 0}
        assert stats["candidate_pool_size"] >= 1 and stats["refits"] == 0
        assert stats["b4_calls"] == (2 if denoise == "relu_lp" else 1)
        assert stats["b5_failed"] == 0
        snapshots.append(json.dumps((result, history, stats)))
    assert snapshots[0] == snapshots[1]


def test_completion_changes_first_failed_candidate() -> None:
    spec, oracle, history = _rounded_task(np.array([[1.8], [1.0], [1.8]]), [3.49], [0], 2)
    config = replace(scanfit.DEFAULT_CONFIG, m1=1)
    result = scanfit.run_scanfit(oracle, spec, np.random.default_rng(0), 20, config=config)
    assert result == ((0, 2), "stage=complete; j=1")
    assert history == [(), (0,), (1,), (2,), (0, 1), (0, 2)]


def test_regression_refits_after_uniform_sample() -> None:
    # 两个贡献较小的单元单独看也使取整输出下降 1。两者同查提供可区分的观测。
    spec, oracle, history = _rounded_task(np.array([[1.8], [0.991], [1.8], [0.991]]), [3.49], [0], 2)
    for seed in range(100):
        probe = np.random.default_rng(seed)
        probe.choice(1, size=1, replace=False)  # B4 的单个输入抽样
        if sorted(probe.choice(4, size=2, replace=False)) == [1, 3]:
            break
    else:
        pytest.fail("合成任务未找到让第一次均匀抽样命中指定失败补丁的种子")
    config = replace(scanfit.DEFAULT_CONFIG, m1=1, complete_limit=0, refit_every=1)
    stats: dict = {}
    result = scanfit.run_scanfit(oracle, spec, np.random.default_rng(seed), 20, config=config, stats=stats)
    assert result == ((0, 2), "stage=regress; refit=1; rank=1")
    assert history == [(), (0,), (1,), (2,), (3,), (0, 1), (1, 3), (0, 2)]
    assert stats["refits"] == 1 and stats["b4_calls"] == 2


@pytest.mark.parametrize("estimator", ["ls", "deadzone"])
def test_budget_no_repeats_and_refit_schedule(estimator: str) -> None:
    snapshots = []
    for _ in range(2):
        spec, oracle, history = _rounded_task(np.eye(8), [1] * 8, [-2] * 8, 4)
        config = replace(scanfit.DEFAULT_CONFIG, m1=1, complete_limit=0, estimator=estimator, refit_every=1)
        stats: dict = {}
        result = scanfit.run_scanfit(oracle, spec, np.random.default_rng(17), 23, config=config, stats=stats)
        assert result == (None, "budget_exhausted")
        assert oracle.n_queries == len(set(history)) == 23
        assert sum(stats["queries"].values()) == oracle.n_queries
        assert stats["refits"] >= 4
        assert stats["b4_calls"] == 1 + stats["refits"].bit_length()
        snapshots.append(json.dumps((result, history, stats)))
    assert snapshots[0] == snapshots[1]


def test_scan_obeys_absolute_budget() -> None:
    spec, oracle, history = _exact_task()
    oracle.n_queries = 5
    stats: dict = {}
    assert scanfit.run_scanfit(
        oracle, spec, np.random.default_rng(6), 8, config=scanfit.DEFAULT_CONFIG, stats=stats,
    ) == (None, "budget_exhausted")
    assert history == [(), (0,), (1,)]
    assert oracle.n_queries == 8 and stats["b4_calls"] == 0


def test_success_during_scan_stops_at_budget() -> None:
    spec, oracle, history = _rounded_task(np.eye(3), [1, 1, 1], [0, 1, 1], 2)
    result = scanfit.run_scanfit(oracle, spec, np.random.default_rng(0), 2, config=scanfit.DEFAULT_CONFIG)
    assert result == ((0,), "stage=scan") and history == [(), (0,)]


def test_b1_thresholds_and_k_truncation() -> None:
    weights = np.array([1.4, 0.92, 0.38, 0.48, 0.56, 0.0])
    assert scanfit._ls_candidates(np.eye(6), weights, 5) == {(0, 1, 2, 3, 4), (0, 1, 3, 4), (0, 1, 4), (1,)}
    assert scanfit._ls_candidates(np.eye(6), weights, 2) == {(0, 1), (1,)}


def test_b2_keeps_all_prefixes() -> None:
    assert scanfit._greedy_prefixes(np.eye(4), np.array([0.0, 3.0, 2.0, -1.0]), 3) == [(1,), (1, 2), (0, 1, 2)]


def test_b3_keeps_local_endpoint_that_only_real_query_accepts() -> None:
    spec, oracle, _ = _rounded_task(np.array([[1.8], [1.8], [0.1]]), [3.49], [0], 2)
    baseline = oracle.query(Patch())
    differences = np.array([baseline - oracle.query(Patch(zero_units=(i,))) for i in range(3)], dtype=float)
    target = baseline - spec.target_fn
    solution = scanfit._local_search(differences @ differences.T, differences @ target, 2, (0,))
    assert solution == (0, 1)
    assert not _raw_matches_spec(baseline - differences[list(solution)].sum(axis=0), spec)
    assert _raw_matches_spec(oracle.query(Patch(zero_units=solution)), spec)


def test_b4_solution_and_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    solve = scanfit.milp
    limits = []

    def checked_milp(**kwargs):
        limits.append(kwargs["options"]["time_limit"])
        return solve(**kwargs)

    monkeypatch.setattr(scanfit, "milp", checked_milp)
    rng = np.random.default_rng(4)
    solved, timed_out = scanfit._milp_candidate(np.eye(4), np.array([0, 1, 1, 0]), 2, rng, n_sub=4, time_limit=2.5)
    assert solved == (1, 2) and not timed_out
    _, timed_out = scanfit._milp_candidate(
        rng.normal(size=(25, 40)), rng.normal(size=40), 12, rng, n_sub=40, time_limit=1e-9,
    )
    assert timed_out and limits == [2.5, 1e-9]


@pytest.mark.parametrize("sign", [-1, 1])
def test_b5_recovers_rounded_relu_interval(sign: int) -> None:
    inputs = np.array(list(product((0, 1), repeat=2)))
    true_relu = sign * np.maximum(0.0, inputs @ np.array([1.2, 0.7]) - 0.1)
    difference = np.rint(true_relu)
    denoised = scanfit._denoise_relu(np.stack((difference, np.zeros_like(difference))), inputs)
    assert np.max(np.abs(denoised[0] - difference)) <= 0.5 + 1e-8
    assert np.all(sign * denoised[0] >= 0) and np.all(denoised[1] == 0)


@pytest.mark.parametrize("fail_at", [1, 2])
@pytest.mark.parametrize("task", ["exact", "refits"])
def test_b5_failure_skips_denoise_like_none(monkeypatch: pytest.MonkeyPatch, task: str, fail_at: int) -> None:
    # 补充说明 2：任一单元的去噪线性规划没求解成功，这次运行整个跳过 B5（已解单元的结果也丢弃），不抛错；
    # 随机数流与 denoise="none" 相同，B4 不超时时结果、查询历史、最终随机数状态和其余统计逐项一致。
    class Failed:
        success = False
        status = 4
        message = "(HiGHS Status 0: Not Set)"
        x = None

    solve = scanfit.linprog
    calls: list[int] = []

    def flaky(*args, **kwargs):
        calls.append(1)
        return Failed() if len(calls) == fail_at else solve(*args, **kwargs)

    def run(denoise: str) -> tuple:
        if task == "exact":
            spec, oracle, history = _exact_task()
            budget = 20
        else:
            spec, oracle, history = _rounded_task(np.eye(8), [1] * 8, [-2] * 8, 4)
            budget = 23
        assert scanfit.FROZEN_CONFIG is not None
        config = replace(scanfit.FROZEN_CONFIG, denoise=denoise, refit_every=1)
        stats: dict = {}
        rng = np.random.default_rng(17)
        result = scanfit.run_scanfit(oracle, spec, rng, budget, config=config, stats=stats)
        return result, history, stats, rng.bit_generator.state

    monkeypatch.setattr(scanfit, "linprog", flaky)
    assert scanfit._denoise_relu(np.array([[1.0, 0.0], [0.0, 2.0]]), np.eye(2)) is None
    assert len(calls) == fail_at  # 失败的那个单元之后不再求解
    calls.clear()
    skipped = run("relu_lp")
    assert len(calls) == fail_at
    expected = run("none")
    assert len(calls) == fail_at  # denoise="none" 不调用 linprog
    assert skipped[2].pop("b5_failed") == 1 and expected[2].pop("b5_failed") == 0
    assert json.dumps(skipped) == json.dumps(expected)
    if task == "refits":
        assert skipped[0] == (None, "budget_exhausted") and skipped[2]["refits"] >= 2 and len(skipped[1]) == 23


def test_b5_failures_reported_in_summary() -> None:
    rows = [
        {"first_success": 9, "note": "stage=verify; rank=1", "stats": {"b5_failed": 1}},
        {"first_success": None, "note": "budget_exhausted", "stats": {"b5_failed": 1}},  # 没解出的也要计
        {"first_success": None, "note": "budget_exhausted", "stats": {"b5_failed": 0}},
        {"first_success": 7, "note": "stage=scan", "stats": {}},  # 12-08 冻结版的行没有这个字段
    ]
    stages = analysis._stages(rows)  # 汇总 JSON 的 stages 就是这个字典
    assert stages["b5_failed"] == 2
    assert any("B5 去噪求解失败、整次跳过 B5 的运行 2 个" in line for line in analysis._stages_text(stages, 4))


def test_ranking_all_four_tie_breaks() -> None:
    differences = np.array([
        [1.75, 0.25, 0.25, 0.25, 0], [1, 1, 1, 0.5, 0],
        [1.5, 0.5, 0.5, 0.5, 0.5], [1.5, 0.5, 0.5, 0.5, 0.5], [0.75, 0.75, 0, 0, 0],
    ])
    baseline = expected = np.zeros(5)
    candidates = {(unit,) for unit in range(5)}
    assert scanfit._rank_candidates(candidates, differences, baseline, expected) == [(4,), (2,), (3,), (0,), (1,)]


@pytest.mark.parametrize(
    "extra, prereg, error",
    [
        (["--versions", "scored2"], "not_read", "须显式传入 --allow-scored"),
        (["--versions", "scored2", "--allow-scored"], "unfrozen", "哈希没填"),
        (["--versions", "scored2", "--allow-scored"], "frozen", "FROZEN_CONFIG 未填"),
        (["--versions", "scored2", "--allow-scored"], "frozen_config", "阈值未填"),
        (["--versions", "explore", "--arms", "interval"], "not_read", "explore 只允许 scanfit"),
        (["--versions", "explore", "--budget", "25"], "not_read", "只有 --smoke 可以调小"),
        (["--versions", "explore", "--smoke"], "not_read", "--smoke 只允许写入"),
    ],
)
def test_runner_rejects_before_loading_or_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, extra: list[str], prereg: str, error: str,
) -> None:
    out = tmp_path / "new_output"
    fake_prereg = tmp_path / "test_prereg.md"
    monkeypatch.setattr(runner, "PREREG_PATH", fake_prereg)
    monkeypatch.setattr(runner, "FROZEN_CONFIG", None)
    monkeypatch.setattr(runner, "TASK_DIR", tmp_path / "missing_tasks")
    monkeypatch.setattr(runner, "SMOKE_DIR", tmp_path / "allowed_smoke")

    def forbidden(*args, **kwargs):
        pytest.fail("拒绝请求前不应读取冻结状态或加载任务")

    monkeypatch.setattr(runner, "load_task", forbidden)
    if prereg == "unfrozen":
        fake_prereg.write_text("## 七、文件哈希\n\n| `fake.py` | （冻结前填） |\n", encoding="utf-8")
    elif prereg in ("frozen", "frozen_config"):
        monkeypatch.setattr(runner, "verify_frozen", lambda path, **kwargs: [(path.name, "0" * 64)])
        if prereg == "frozen_config":
            monkeypatch.setattr(runner, "FROZEN_CONFIG", scanfit.DEFAULT_CONFIG)
            monkeypatch.setattr(analysis, "THRESHOLDS", dict.fromkeys(analysis.THRESHOLDS))
    else:
        monkeypatch.setattr(runner, "verify_frozen", forbidden)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(SystemExit) as raised:
        runner.main(["--out", str(out), *extra])
    assert raised.value.code == 2 and error in capsys.readouterr().err
    assert not out.exists()
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


def _result(key: analysis.PairKey, first_success: int | None, arm: str, **extra) -> dict:
    task, version, seed = key
    return dict({
        "task_id": task, "version_idx": version, "seed": seed, "arm": arm,
        "first_success": first_success, "n_queries": runner.BUDGET if first_success is None else first_success,
        "n_hidden": 90 + version, "k": 12, "max_units_per_query": 12, "budget": runner.BUDGET,
        "note": "stage=verify; rank=1" if first_success is not None else "budget_exhausted",
    }, **extra)


@pytest.fixture
def scored_data() -> tuple[dict, dict, dict, analysis.PairKey]:
    left, right = {}, {}
    more = (next(task for task in runner.TASK_IDS if task.endswith("c3")), 2, 0)
    equal = (runner.TASK_IDS[0], 3, 0)
    for key in sorted(analysis.expected_keys("scored2")):
        task, version, _ = key
        if task.endswith("c3"):
            count = 90 + version + (3 if key == more else 2)
        else:
            count = 200 if task.endswith("c1") else 300
        left[key] = _result(key, count, "scanfit")
        right[key] = _result(key, count + (-1 if key == more else 0 if key == equal else 1), "interval")
    return left, right, {"a": 158, "b": 1, "c": 59, "m": 1, "d1": 200, "d2": 300}, more


@pytest.mark.parametrize(
    "change, failed, verdict",
    [({}, None, "成立"), ({"a": 159}, "DR1", "不成立"), ({"b": 0}, "DR1", "不成立"),
     ({"c": 60}, "DR2", "部分成立"), ({"m": 0}, "DR2", "部分成立"),
     ({"d1": 199}, "DR3", "部分成立"), ({"d2": 299}, "DR3", "部分成立")],
)
def test_scored_threshold_edges(scored_data: tuple, change: dict, failed: str | None, verdict: str) -> None:
    left, right, thresholds, _ = scored_data
    result = analysis.judge_predictions(left, right, thresholds | change)
    assert result["verdict"] == verdict
    assert result["predictions"] == {name: name != failed for name in ("DR1", "DR2", "DR3", "DR4")}


def test_dr4_and_thresholds_unfilled(scored_data: tuple) -> None:
    left, right, thresholds, more = scored_data
    left[more] = _result(more, None, "scanfit")
    result = analysis.judge_predictions(left, right, thresholds)
    assert not result["predictions"]["DR4"] and result["solved"] == 159
    assert result["verdict"] == "部分成立"
    result = analysis.judge_predictions(left, right, thresholds | {"m": None})
    assert result["status"].startswith("阈值未填") and result["status"].endswith("（第二次批准后填）")
    assert result["predictions"] is None and result["verdict"] is None


def test_infinite_queries_in_median_and_both_failed_pairs() -> None:
    left, right = {}, {}
    for seed, (scan_q, interval_q) in enumerate([(10, 50), (20_001, 20_004), (None, 20_000), (None, None)]):
        key = (runner.TASK_IDS[0], 0, seed)
        left[key], right[key] = _result(key, scan_q, "scanfit"), _result(key, interval_q, "interval")
    assert analysis.summarize(left.values())["median"] == math.inf
    assert analysis.paired_counts(left, right) == {"less": 1, "more": 1, "equal": 2, "pairs": 4}
    assert analysis.summarize(right.values())["within"][20_000] == 2


def test_k1_and_k2_detect_errors_and_suppress_verdict(scored_data: tuple) -> None:
    left, right, thresholds, more = scored_data
    rows = [*left.values(), *right.values()]
    _, clean = analysis.scored_report(rows, right, {}, thresholds)
    assert clean["checks"]["K1"]["passed"] and clean["checks"]["K2"]["passed"]
    assert clean["decision"]["verdict"] == "成立"
    left[more].update(note="evaluate_failed", max_units_per_query=13, n_queries=20_001)
    report, bad = analysis.scored_report(rows, right | {more: _result(more, None, "interval")}, {}, thresholds)
    assert [bad["checks"]["K1"][name] for name in ("evaluate_failed", "units_over", "queries_over")] == [1, 1, 1]
    assert bad["checks"]["K2"]["different"] == [more]
    assert bad["decision"]["verdict"] is None and "总判定" not in report


def test_explore_tie_breaks() -> None:
    values = {
        "中位较大": (30, 160, 10), "解出较少": (20, 158, 10), "平均较大": (20, 160, 30),
        "文件靠前": (20, 160, 25), "文件靠后": (20, 160, 25),
    }
    summaries = {name: dict(median=m, solved=s, mean=a) for name, (m, s, a) in values.items()}
    assert analysis.pick_winner(summaries, values) == "文件靠前"

def _grid_rows(config_sets: list[dict[str, dict]], counts: dict[str, int]) -> list[dict]:
    keys = sorted(analysis.expected_keys("explore"))
    configs = {name: config for config_set in config_sets for name, config in config_set.items()}
    return [
        _result(key, counts.get(name, 100), "scanfit", config_name=name, config=config)
        for name, config in configs.items() for key in keys
    ]


def test_explore_e1_e2_follow_predefined_grids_and_file_order() -> None:
    e1 = {f"e1_{index}": config for index, config in enumerate(analysis.E1_GRID)}
    assert len(e1) == 12 and analysis.E1_GRID[0] == asdict(replace(scanfit.DEFAULT_CONFIG, m1=1, complete_limit=0))
    # 全部同分时取 E1 文件里靠前的；E2 网格固定 E1 胜者的扫描参数，原参数那组沿用 E1 的名字。
    e2 = {("e1_0" if config == e1["e1_0"] else f"e2_{index}"): config
          for index, config in enumerate(analysis.e2_grid(e1["e1_0"]))}
    assert len(e2) == 12 and "e1_0" in e2
    rows = _grid_rows([e1, e2], {"e2_7": 90})
    report, data = analysis.explore_report(rows, {}, {}, [e1, e2])
    assert data["E1"]["winner"] == "e1_0" and data["E2"]["winner"] == "e2_7"
    assert "E1 胜者 e1_0" in report and "E2 胜者 e2_7" in report
    _, data = analysis.explore_report(rows[:-1], {}, {}, [e1, e2])
    assert data["E2"]["winner"] is None and data["E2"]["status"] == "数据未齐或预算不足"


@pytest.mark.parametrize("damage", ["missing", "reordered", "changed_b4", "no_file"])
def test_explore_refuses_incomplete_or_reordered_grid(damage: str) -> None:
    e1 = {f"e1_{index}": config for index, config in enumerate(analysis.E1_GRID)}
    if damage == "missing":
        e1.pop("e1_5")
    elif damage == "reordered":
        e1 = dict(reversed(tuple(e1.items())))
    elif damage == "changed_b4":
        e1["e1_3"] = dict(e1["e1_3"], n_sub=200)
    config_sets = [] if damage == "no_file" else [e1]
    _, data = analysis.explore_report(_grid_rows([e1], {}), {}, {}, config_sets)
    assert data["E1"]["winner"] is None and data["E2"]["winner"] is None
    expected = "没给 E1 配置文件" if damage == "no_file" else "不是预定的 12 组"
    assert expected in data["E1"]["status"]


def test_code_version_must_be_single_and_present() -> None:
    row = {"code_sha256": "a" * 64}
    assert analysis.check_code_version([row, dict(row)]) == "a" * 64
    for rows in ([row, {"code_sha256": "b" * 64}], [row, {}], [], [{"code_sha256": "A" * 64}], [{"code_sha256": "unknown"}],
                 [{"code_sha256": ""}]):
        with pytest.raises(ValueError, match="算法版本"):
            analysis.check_code_version(rows)


def test_scored_lock_pins_required_files(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, tmp_path: Path) -> None:
    seen = {}

    def refuse(path, **kwargs):
        seen.update(kwargs, path=path)
        raise runner.NotFrozenError("没冻结")

    monkeypatch.setattr(runner, "verify_frozen", refuse)
    with pytest.raises(SystemExit):
        runner.main(["--versions", "scored2", "--allow-scored", "--out", str(tmp_path / "out")])
    assert tuple(seen["required"]) == runner.REQUIRED_FILES
    for rel in ("src/wspb/round_distill.py", "docs/round_distill_strategy.md", "scripts/run_round_interval.py",
                "src/wspb/round_interval.py", "src/wspb/blackbox.py", "src/wspb/tasks.py", "scripts/run_blackbox.py",
                "scripts/run_feedback_curves.py", "src/wspb/prereg_lock.py", "runs/round_interval/calib.jsonl",
                "runs/round_distill/configs_e2.json", "runs/round_distill/explore_summary.json",
                "runs/l25_midtier/summary.txt", "prereg/2026-12-08_round_distill.md",
                "prereg/2026-12-08_supp_round_distill.md", "prereg/2026-12-09_supp2_round_distill.diff",
                *(f"data/sweep/{task_id}.pkl" for task_id in runner.TASK_IDS)):
        assert rel in runner.REQUIRED_FILES, rel
    # 补充说明 2 重新冻结后，冻结锁核对的是它的第七节（它钉住原预注册）。
    assert Path(seen["path"]).resolve() == (runner.ROOT / "prereg/2026-12-09_supp2_round_distill.md").resolve()
    assert not (tmp_path / "out").exists()


def test_supp2_table_is_required_files_plus_two_tests() -> None:
    # verify_frozen 只查必需文件都在表里；这里再钉住表里不多不少（必需清单 + 两份测试）。
    table = [path for path, _ in hash_table(runner.PREREG_PATH)]
    assert len(table) == len(set(table))
    assert set(runner.REQUIRED_FILES) <= set(table)
    assert set(table) - set(runner.REQUIRED_FILES) == {"tests/test_prereg_lock.py", "tests/test_round_distill.py"}


def test_frozen_config_and_thresholds_match_exploration(tmp_path: Path) -> None:
    """FROZEN_CONFIG 必须等于按挑选规则从 E2 重新选出的胜者，阈值必须逐项等于补充说明第三节。抄错就在这里拦下。"""
    summary = json.loads((ROOT / "runs/round_distill/explore_summary.json").read_text(encoding="utf-8"))
    configs = runner.read_configs(ROOT / "runs/round_distill/configs_e2.json")
    stats = summary["configs"]
    for name, config in configs.items():
        assert stats[name]["runs"] == 160 and stats[name]["missing"] == 0, name
        assert stats[name]["config"] == asdict(config), name
    winner = analysis.pick_winner(stats, list(configs))  # 中位 → 解出数 → 平均 → 配置文件顺序
    assert winner == summary["E2"]["winner"] == "e2_deadzone_B32_m23"
    assert scanfit.FROZEN_CONFIG == configs[winner], f"FROZEN_CONFIG 应改成 E2 胜者 {winner} 的参数"
    assert analysis.THRESHOLDS == {"a": 144, "b": 8, "c": 40, "m": 1, "d1": 240, "d2": 191}
    assert analysis.threshold_problem(analysis.THRESHOLDS) is None
    # 正式汇总并列的 LLM N 只来自钉住的 summary.txt：单独拷一份也能读全 16 个规格，不会退到未钉住的 result.json。
    (tmp_path / "summary.txt").write_bytes((ROOT / "runs/l25_midtier/summary.txt").read_bytes())
    counts = analysis._llm_counts(tmp_path)
    assert set(counts) == set(runner.TASK_IDS) and counts["sweep_S4_L25_d0_05c3"] == 95


def test_resume_refuses_rows_from_another_algorithm_version(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, tmp_path: Path,
) -> None:
    task_id = runner.TASK_IDS[0]
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / f"{task_id}.pkl").write_bytes(b"")
    monkeypatch.setattr(runner, "TASK_DIR", tasks)
    monkeypatch.setattr(runner, "load_task", lambda *args: pytest.fail("不应开始新运行"))
    out = tmp_path / "out"
    out.mkdir()
    old = dict(_result((task_id, 0, 0), 100, "scanfit"), config_name="default",
               config=asdict(scanfit.DEFAULT_CONFIG), code_sha256="0" * 64)
    (out / "explore.jsonl").write_text(json.dumps(old, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        runner.main(["--versions", "explore", "--only", task_id, "--seeds", "0", "--out", str(out)])
    assert "另一版 round_distill.py" in capsys.readouterr().err


def test_threshold_problem_requires_exactly_six_finite_numbers() -> None:
    good = {"a": 30, "b": 5, "c": 2, "m": 500, "d1": 1500.0, "d2": 800}
    assert analysis.threshold_problem(good) is None
    assert analysis.threshold_problem(dict(good, d2=10**400)) is None
    cases = {
        "缺键": {key: value for key, value in good.items() if key != "d2"},
        "多键": dict(good, e=1),
        "未填": dict(good, a=None),
        "布尔": dict(good, b=True),
        "字符串": dict(good, c="2"),
        "无穷": dict(good, m=math.inf),
        "非数": dict(good, d1=math.nan),
        "不是字典": [30, 5, 2, 500, 1500, 800],
    }
    for name, thresholds in cases.items():
        assert analysis.threshold_problem(thresholds) is not None, name
        assert analysis.judge_predictions({}, {}, thresholds)["verdict"] is None, name


def test_scored_refuses_partial_thresholds(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, tmp_path: Path) -> None:
    monkeypatch.setattr(runner, "verify_frozen", lambda path, **kwargs: [(path.name, "0" * 64)])
    monkeypatch.setattr(runner, "FROZEN_CONFIG", scanfit.DEFAULT_CONFIG)
    monkeypatch.setattr(analysis, "THRESHOLDS", {"a": 30, "b": 5, "c": 2, "m": 500, "d1": 1500})
    with pytest.raises(SystemExit):
        runner.main(["--versions", "scored2", "--allow-scored", "--out", str(tmp_path / "out")])
    assert "阈值的键必须恰好是" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
