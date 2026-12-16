"""黑盒抽取基线与预言机单元测试。"""

from __future__ import annotations

import inspect
import io
import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import wspb.blackbox as blackbox
from wspb.blackbox import (
    QueryOracle,
    TaskSpec,
    acc_greedy,
    acc_regress,
    compute_unit_contributions,
    decompose_window_effects,
    raw_attrib,
    raw_group_decomp,
    raw_group_test,
    raw_scan,
    round_regress,
    run_acc_greedy,
    run_acc_regress,
    run_raw_group_decomp,
    run_raw_group_test,
    run_raw_scan,
    run_round_regress,
    solve_offline,
    white_algo,
    white_sim,
)
from wspb.families.patterns import PatternTaskSpec, PatternTerm
from wspb.families.redundant import make_redundant_task_with_meta, window_effect_matrix
from wspb.families.sweep import generate_sweep_specs
from wspb.nets import MLP
from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask, all_binary_inputs, load_task

ROOT = Path(__file__).resolve().parents[1]
SWEEP_DIR = ROOT / "data" / "sweep"

sys.path.insert(0, str(ROOT / "scripts"))
import analyze_blackbox  # noqa: E402
import analyze_s_scan  # noqa: E402
import make_redundant_tasks  # noqa: E402
from make_redundant_tasks import update_summary  # noqa: E402
import run_blackbox  # noqa: E402
import run_s_scan  # noqa: E402


class _StrictOracleWrapper:
    """只暴露 query 和 n_queries 的最小包装预言机，用于验证算法不碰内部权重与任务版本。"""

    def __init__(self, inner: QueryOracle) -> None:
        self.__inner = inner
        self.n_queries: int = 0
        self.history: list[Patch] = []

    def query(self, patch: Patch) -> dict | np.ndarray:
        out = self.__inner.query(patch)
        self.n_queries = self.__inner.n_queries
        self.history.append(patch)
        return out


def _isolated_relu_task(n_inputs: int = 4, n_hidden: int = 8, k: int = 3) -> EditTask:
    """各单元分别在一个偶校验顶点激活，每个贡献可以单独辨认。"""
    inputs = all_binary_inputs(n_inputs)
    vertices = inputs[inputs.sum(axis=1) % 2 == 0][:n_hidden]
    output_weights = np.arange(1, n_hidden + 1, dtype=np.float64)
    output_weights[1::2] *= -1
    output_weights[0] = 1.00000031
    net = MLP(
        weights=[2 * vertices - 1, output_weights[None, :]],
        biases=[1 - vertices.sum(axis=1), np.zeros(1)],
    )
    original = np.rint(net.forward(inputs).ravel()).astype(np.int64)
    target_mask = np.all(inputs == vertices[0], axis=1)
    target = np.where(target_mask, 0, original)
    return EditTask(
        task_id="isolated_relu", family="test", n_inputs=n_inputs, inputs=inputs,
        orig_fn=original, target_fn=target, target_mask=target_mask,
        versions=[net], version_kind=["identity"], goal_text="", rule_text="",
        allowed={"zero_units_max": k, "allow_zero_inputs": True}, candidates=[],
    )


@pytest.mark.parametrize("n_hidden_layers", [1, 2, 3])
def test_round_oracle_returns_ints_and_counts_only_legal_queries(n_hidden_layers: int) -> None:
    task = _isolated_relu_task()
    net = task.versions[0]
    identities = [np.eye(8) for _ in range(n_hidden_layers - 1)]
    biases = [np.zeros(8) for _ in identities]
    net = MLP(
        weights=[net.weights[0], *identities, net.weights[1]],
        biases=[net.biases[0], *biases, np.array([0.5000001])],
    )
    task = replace(task, versions=[net])
    oracle = QueryOracle(task, 0, mode="round")
    for n_queries, patch in enumerate([Patch(), Patch(zero_units=(0, 1))], start=1):
        actual = oracle.query(patch)
        expected = np.rint(apply_patch(net, patch).forward(task.inputs).ravel()).astype(np.int64)
        assert actual.dtype == np.int64
        # 先保留六位小数会把这一项舍到不同的整数。
        assert expected[1] == 1
        np.testing.assert_array_equal(actual, expected)
        assert oracle.n_queries == n_queries
    for bad in (Patch(zero_units=(0, 1, 2, 3)), Patch(zero_units=(8,)), Patch(zero_inputs=(0,))):
        with pytest.raises(ValueError):
            oracle.query(bad)
    assert oracle.n_queries == 2


@pytest.mark.parametrize("task_name", ["sweep_S1_L0_d0_01", "sweep_S2_L25_d0_01"])
def test_oracle_matches_evaluate_and_forward_and_validates(task_name: str) -> None:
    task = load_task(SWEEP_DIR / f"{task_name}.pkl")
    v = 0
    net = task.versions[v]
    n_hidden = net.weights[0].shape[0]
    k = int(task.allowed["zero_units_max"])

    ora_acc = QueryOracle(task, v, mode="acc")
    ora_raw = QueryOracle(task, v, mode="raw")
    rng = np.random.default_rng(42)

    # 覆盖空补丁、已知解以及若干随机合法补丁
    patches: list[Patch] = [Patch()]
    if task.solutions is not None:
        patches.append(Patch(zero_units=task.solutions[v]))
    for _ in range(25):
        r = int(rng.integers(1, k + 1))
        units = tuple(sorted(int(u) for u in rng.choice(n_hidden, size=r, replace=False)))
        patches.append(Patch(zero_units=units))

    for idx, patch in enumerate(patches, start=1):
        acc_res = ora_acc.query(patch)
        eval_res = task.evaluate(v, patch)
        assert acc_res == eval_res
        assert ora_acc.n_queries == idx

        raw_res = ora_raw.query(patch)
        expected_raw = apply_patch(net, patch).forward(task.inputs).reshape(-1)
        assert isinstance(raw_res, np.ndarray)
        assert raw_res.shape == expected_raw.shape
        assert np.array_equal(raw_res, np.round(raw_res, 6))
        assert float(np.max(np.abs(raw_res - expected_raw))) <= 1e-6
        assert ora_raw.n_queries == idx

        # 修改返回值不应污染预言机内部状态
        raw_res[:] = -999.0

    # 再次查空补丁确认未被污染
    f0_again = ora_raw.query(Patch())
    assert float(np.max(np.abs(f0_again - net.forward(task.inputs).reshape(-1)))) <= 1e-6
    prev_acc_q = ora_acc.n_queries
    prev_raw_q = ora_raw.n_queries

    # 超过 k 个单元、清零输入、下标越界均应抛 ValueError 且不计数
    over_k = Patch(zero_units=tuple(range(k + 1)))
    bad_in = Patch(zero_inputs=(0,))
    bad_idx = Patch(zero_units=(n_hidden,))
    for bad_patch in (over_k, bad_in, bad_idx):
        with pytest.raises(ValueError):
            ora_acc.query(bad_patch)
        with pytest.raises(ValueError):
            ora_raw.query(bad_patch)

    assert ora_acc.n_queries == prev_acc_q
    assert ora_raw.n_queries == prev_raw_q


@pytest.mark.parametrize("task_name", ["sweep_S2_L0_d0_01", "sweep_S2_L25_d0_01"])
def test_raw_scan_and_white_algo_on_s2(task_name: str) -> None:
    task = load_task(SWEEP_DIR / f"{task_name}.pkl")
    v = 0
    n_hidden = task.versions[v].weights[0].shape[0]

    res_raw = raw_scan(task, v, np.random.default_rng(101))
    assert res_raw.method == "raw_scan"
    assert res_raw.success is True
    assert res_raw.n_queries == n_hidden + 2
    assert res_raw.zero_units is not None
    assert task.evaluate(v, Patch(zero_units=res_raw.zero_units))["success"] is True

    res_white = white_algo(task, v, np.random.default_rng(101))
    assert res_white.method == "white_algo"
    assert res_white.success is True
    assert res_white.n_queries == 0
    assert res_white.zero_units is not None
    assert task.evaluate(v, Patch(zero_units=res_white.zero_units))["success"] is True


def test_acc_greedy_succeeds_on_s1_and_respects_small_budget() -> None:
    task = load_task(SWEEP_DIR / "sweep_S1_L0_d0_01.pkl")
    v = 0

    res = acc_greedy(task, v, np.random.default_rng(7), budget=500)
    assert res.method == "acc_greedy"
    assert res.success is True
    assert 1 <= res.n_queries <= 500
    assert res.zero_units is not None
    assert task.evaluate(v, Patch(zero_units=res.zero_units))["success"] is True

    # 预算仅为 3（小于 k=4 且首轮只试单单元）时必须失败且不超预算
    res_tiny = acc_greedy(task, v, np.random.default_rng(7), budget=3)
    assert res_tiny.success is False
    assert res_tiny.n_queries <= 3
    assert res_tiny.zero_units is None


def test_blackbox_algorithms_only_use_oracle_and_non_weight_spec() -> None:
    # 校验核心黑盒函数签名不接收网络权重或 EditTask，TaskSpec 不含版本或参考解
    for fn in (run_raw_scan, run_acc_greedy, run_acc_regress, run_round_regress, run_raw_group_decomp):
        params = list(inspect.signature(fn).parameters.keys())
        assert "task" not in params
        assert "versions" not in params
        assert "weights" not in params
    spec_fields = set(TaskSpec.__dataclass_fields__.keys())
    assert "versions" not in spec_fields
    assert "solutions" not in spec_fields
    assert "weights" not in spec_fields

    # 用最小包装预言机验证实际查询计数与算法汇报完全一致
    task = load_task(SWEEP_DIR / "sweep_S1_L0_d0_01.pkl")
    v = 0

    raw_wrap = _StrictOracleWrapper(QueryOracle(task, v, mode="raw"))
    res_raw = raw_scan(task, v, np.random.default_rng(11), oracle=raw_wrap)
    assert res_raw.success is True
    assert res_raw.n_queries == raw_wrap.n_queries == len(raw_wrap.history)

    acc_wrap = _StrictOracleWrapper(QueryOracle(task, v, mode="acc"))
    res_acc = acc_greedy(task, v, np.random.default_rng(11), budget=500, oracle=acc_wrap)
    assert res_acc.success is True
    assert res_acc.n_queries == acc_wrap.n_queries == len(acc_wrap.history)


@pytest.mark.parametrize("task_id", ["sweep_S1_L0_d0_01", "sweep_S2_L25_d0_01"])
@pytest.mark.parametrize("method, mode", [(acc_regress, "acc"), (round_regress, "round"), (raw_group_decomp, "raw")])
def test_new_blackbox_methods_succeed_using_minimal_oracle(task_id, method, mode: str) -> None:
    task = load_task(SWEEP_DIR / f"{task_id}.pkl")
    oracle = _StrictOracleWrapper(QueryOracle(task, 0, mode=mode))
    seed = run_blackbox.derive_seed(0, task_id, 0, method.__name__)
    result = method(task, 0, np.random.default_rng(seed), oracle=oracle)
    assert (result.method, result.success) == (method.__name__, True)
    assert result.n_queries == len(oracle.history) == oracle.n_queries
    if mode in ("acc", "round"):
        assert result.n_queries <= 5000
        assert result.note.startswith(f"phase1={10 * task.versions[0].hidden_dims[0]}; restarts=")


def test_regression_runner_applies_budget_to_both_modes(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "sweep.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "run_blackbox.py", "--methods", "acc_regress", "round_regress", "--only", "sweep_S1_L0_d0_01",
        "--versions", "0", "--budget", "1", "--out", str(output),
    ])
    run_blackbox.main()
    rows = analyze_blackbox.load_blackbox_results(output)
    assert [(row["method"], row["mode"], row["n_queries"]) for row in rows] == [
        ("acc_regress", "acc", 1), ("round_regress", "round", 1),
    ]


def _group_note(note: str) -> dict[str, str]:
    return dict(field.split("=", 1) for field in note.split("; ") if "=" in field)


def test_raw_group_decomp_recovers_contributions_with_fewer_queries(monkeypatch) -> None:
    task = _isolated_relu_task(n_inputs=8, n_hidden=48, k=16)
    monkeypatch.setattr(blackbox, "_RAW_GROUP_SIZE", 3)
    solve = Mock(wraps=solve_offline)
    monkeypatch.setattr(blackbox, "solve_offline", solve)
    oracle = _StrictOracleWrapper(QueryOracle(task, 0, mode="raw"))
    result = raw_group_decomp(task, 0, np.random.default_rng(4), oracle=oracle)
    assert result.success and result.n_queries == len(oracle.history) == 20 < (48 + 2) / 2
    note = _group_note(result.note)
    assert (note["rows"], note["assign_queries"], note["fallback_units"]) == ("16", "2", "0")
    assert float(note["a_err"]) <= float(note["tol"])
    assert [len(patch.zero_units) for patch in oracle.history[:-1]] == [0, *([3] * 16), 16, 16]
    recovered, recovered_f0 = solve.call_args.args[:2]
    truth, f0 = compute_unit_contributions(task, 0)
    np.testing.assert_allclose(recovered, truth, rtol=0, atol=blackbox._RAW_GROUP_TOL)
    np.testing.assert_allclose(recovered_f0, f0, rtol=0, atol=blackbox._RAW_GROUP_TOL)


def test_raw_group_decomp_regression_s2_decoy_version_one() -> None:
    task_id = "sweep_S2_L0_d1_02"
    task = load_task(SWEEP_DIR / f"{task_id}.pkl")
    seed = run_blackbox.derive_seed(0, task_id, 1, "raw_group_decomp")
    result = raw_group_decomp(task, 1, np.random.default_rng(seed))
    note = _group_note(result.note)
    assert result.success
    assert float(note["a_err"]) <= float(note["tol"])


def test_raw_group_decomp_queries_singletons_after_failed_fit(monkeypatch) -> None:
    task = _isolated_relu_task()
    monkeypatch.setattr(blackbox, "_RAW_GROUP_SIZE", 3)
    fit = Mock(return_value=None)
    monkeypatch.setattr(blackbox, "_decompose_relu_group", fit)
    oracle = _StrictOracleWrapper(QueryOracle(task, 0, mode="raw"))
    result = raw_group_decomp(task, 0, np.random.default_rng(4), oracle=oracle)
    assert result.success and result.n_queries == 15
    assert fit.call_count == 3
    assert _group_note(result.note)["fallback_units"] == "8"
    assert sorted(patch.zero_units for patch in oracle.history[4:12]) == [(unit,) for unit in range(8)]


@pytest.mark.parametrize("corruption", ["coefficients", "reconstruction"])
def test_raw_group_decomp_rejects_wrong_parts_that_preserve_the_row_sum(monkeypatch, corruption: str) -> None:
    task = _isolated_relu_task()
    seed = 0
    order = np.random.default_rng(seed).permutation(8)
    truth, _ = compute_unit_contributions(task, 0)
    parts = [truth[:, order[start : start + 3]].T.copy() for start in range(0, len(order), 3)]
    if corruption == "coefficients":
        # 混合两个分量，行和仍正确，但块查询给出非 0/1 系数。
        parts[0][:2] = np.array([[0.75, 0.25], [0.25, 0.75]]) @ parts[0][:2]
        expected_fallback = 3
    else:
        # 在所有单元均不激活的输入上加减误差，系数仍接近 0/1，但整块重建超出容差。
        parts[0][:2, 1] += [1e-4, -1e-4]
        expected_fallback = 8
    monkeypatch.setattr(blackbox, "_RAW_GROUP_SIZE", 3)
    monkeypatch.setattr(blackbox, "_decompose_relu_group", Mock(side_effect=parts))
    solve = Mock(wraps=solve_offline)
    monkeypatch.setattr(blackbox, "solve_offline", solve)
    oracle = _StrictOracleWrapper(QueryOracle(task, 0, mode="raw"))
    result = raw_group_decomp(task, 0, np.random.default_rng(seed), oracle=oracle)
    assert result.success
    assert int(_group_note(result.note)["fallback_units"]) == expected_fallback
    assert [patch.zero_units for patch in oracle.history[5:8]] == [(unit,) for unit in order[:3]]
    np.testing.assert_allclose(solve.call_args.args[0], truth, rtol=0, atol=1e-6)


def test_raw_group_decomp_falls_back_for_rank_deficient_assignment(monkeypatch) -> None:
    task = _isolated_relu_task()
    seed = 0
    order = np.random.default_rng(seed).permutation(8)
    source, duplicate = order[[1, 4]]
    net = task.versions[0]
    net.weights[0][duplicate] = net.weights[0][source]
    net.biases[0][duplicate] = net.biases[0][source]
    net.weights[1][0, duplicate] = net.weights[1][0, source]
    task.orig_fn = np.rint(net.forward(task.inputs).ravel()).astype(np.int64)
    task.target_fn = np.where(task.target_mask, 0, task.orig_fn)
    truth, _ = compute_unit_contributions(task, 0)
    parts = [truth[:, order[start : start + 3]].T for start in range(0, len(order), 3)]
    monkeypatch.setattr(blackbox, "_RAW_GROUP_SIZE", 3)
    monkeypatch.setattr(blackbox, "_decompose_relu_group", Mock(side_effect=parts))
    solve = Mock(wraps=solve_offline)
    monkeypatch.setattr(blackbox, "solve_offline", solve)
    oracle = _StrictOracleWrapper(QueryOracle(task, 0, mode="raw"))
    result = raw_group_decomp(task, 0, np.random.default_rng(seed), oracle=oracle)
    assert result.success
    # 重复分量在首块都未被选中，仍须在下一次块查询前回退两行。
    assert _group_note(result.note)["fallback_units"] == "6"
    assert [patch.zero_units for patch in oracle.history[5:11]] == [(unit,) for unit in order[:6]]
    np.testing.assert_allclose(solve.call_args.args[0], truth, rtol=0, atol=1e-6)


def test_raw_group_decomp_chunks_assignments_when_rows_exceed_k() -> None:
    task = _isolated_relu_task(k=2)
    oracle = _StrictOracleWrapper(QueryOracle(task, 0, mode="raw"))
    units, note = run_raw_group_decomp(oracle, TaskSpec.from_task(task, 0), np.random.default_rng(4), group_size=4)
    assert units is not None and task.evaluate(0, Patch(zero_units=units))["success"]
    assert [len(patch.zero_units) for patch in oracle.history[:-1]] == [0, 2, 2, 2, 2, 2, 2]
    note_fields = _group_note(note)
    assert (note_fields["s"], note_fields["rows"], note_fields["assign_queries"]) == ("2", "4", "2")
    assert note_fields["fallback_units"] == "0"


def test_raw_group_decomp_resolves_one_row_without_querying_its_last_unit() -> None:
    task = _isolated_relu_task(n_hidden=3, k=3)
    oracle = _StrictOracleWrapper(QueryOracle(task, 0, mode="raw"))
    units, note = run_raw_group_decomp(oracle, TaskSpec.from_task(task, 0), np.random.default_rng(4), group_size=3)
    assert units is not None and task.evaluate(0, Patch(zero_units=units))["success"]
    assert [len(patch.zero_units) for patch in oracle.history[:-1]] == [0, 3, 1, 1]
    assert _group_note(note)["fallback_units"] == "0"


def test_derive_seed_is_deterministic_and_analyze_uses_classify_result(tmp_path: Path) -> None:
    s1 = run_blackbox.derive_seed(0, "sweep_S1_L0_d0_01", 0, "acc_greedy")
    s2 = run_blackbox.derive_seed(0, "sweep_S1_L0_d0_01", 0, "acc_greedy")
    s3 = run_blackbox.derive_seed(0, "sweep_S1_L0_d0_01", 1, "acc_greedy")
    assert s1 == s2
    assert s1 != s3

    # 验证 analyze_blackbox 排除 invalid/error、把 exhausted 计为失败
    by_task = {
        "sweep_S4_L25_d0_05c1": {
            "task_id": "sweep_S4_L25_d0_05c1",
            "family": "sweep_S4_L25_d0",
            "S": "S4",
            "L": "L25",
            "d_flag": 0,
            "H": 80,
            "k": 12,
        }
    }
    llm_dir = tmp_path / "sweep_neon"
    cases = [
        ("ok", {"success": True, "submitted_patch": {"zero_units": [0]}, "tool_calls": [], "error": None}),
        ("exh", {"success": False, "submitted_patch": None, "tool_calls": [], "error": "budget_exhausted: cap"}),
        ("inv", {"success": True, "submitted_patch": {"zero_units": [0]}, "tool_calls": [{"step_type": "run_command"}], "error": None}),
        ("err", {"success": False, "submitted_patch": None, "tool_calls": [], "error": "editor_error: boom"}),
    ]
    for sid, extra in cases:
        p = llm_dir / sid / "result.json"
        p.parent.mkdir(parents=True)
        rec = {"session_id": sid, "task_id": "sweep_S4_L25_d0_05c1", "version_idx": 0}
        rec.update(extra)
        p.write_text(json.dumps(rec), encoding="utf-8")

    by_cell, invalid, errored = analyze_blackbox.load_llm_results(llm_dir, by_task)
    assert sorted(by_cell[("S4", "L25", "d0")]) == [False, True]
    assert invalid == ["inv"]
    assert [sid for sid, _ in errored] == ["err"]


def test_sweep_report_preserves_legacy_columns_and_counts_success_within_budget() -> None:
    task_id = "sweep_S1_L0_d0_01"
    tasks = {task_id: {"family": "sweep_S1_L0_d0", "H": 8, "k": 4}}
    methods = {
        "raw_scan": [(True, 10, "stage=boxls"), (False, 11, "stage=none")],
        "acc_greedy": [(True, 100, ""), (False, 5000, "")],
        "white_algo": [(True, 0, "stage=boxls"), (True, 0, "stage=milp")],
        "acc_regress": [(True, 300, ""), (True, 5000, ""), (True, 3000, "")],
        "round_regress": [(True, 1000, ""), (False, 3000, "")],
        "raw_group_decomp": [(True, 10, ""), (True, 9, "")],
    }
    rows = [
        dict(task_id=task_id, version_idx=version, method=method, success=success, n_queries=queries, note=note)
        for method, results in methods.items()
        for version, (success, queries, note) in enumerate(results)
    ]
    lines = analyze_blackbox.format_report(tasks, rows, {("S1", "L0", "d0"): [True, False]}, [], []).splitlines()

    legacy_header = "cell           n        H      k     log10C  LLM_q0  raw_ok  raw_q50  acc_ok  acc_q50  acc_qmax  white_ok"
    width = len(legacy_header)
    assert [line[:width] for line in lines[2:7]] == [
        legacy_header,
        "-" * width,
        "S1_L0_d0       2      8-8    4-4    1.8-1.8    0.50    0.50     10.5    0.50     2550      5000      1.00",
        "-" * width,
        "ALL            2      8-8    4-4    1.8-1.8    0.50    0.50     10.5    0.50     2550      5000      1.00",
    ]
    assert lines[2][width:].split() == ["acc_regress", "round_regress", "raw_group_decomp"]
    assert lines[4][width:].split() == lines[6][width:].split() == ["1.00/3000/5000", "0.50/2000/3000", "1.00/9.5/10"]
    assert lines[8] == (
        "stage 计数: raw_scan(boxls=1, milp=0, local=0, none=1) | white_algo(boxls=1, milp=1, local=0, none=0)"
    )
    budget = lines.index("acc、round 模式的预算曲线")
    assert lines[budget + 2].split() == ["cell", "method", "100", "300", "1000", "3000", "5000"]
    assert [line.split() for line in lines[budget + 3 :]] == [
        ["S1_L0_d0", "acc_greedy", "1/2", "1/2", "1/2", "1/2", "1/2"],
        ["S1_L0_d0", "acc_regress", "0/3", "1/3", "1/3", "2/3", "3/3"],
        ["S1_L0_d0", "round_regress", "0/2", "0/2", "1/2", "1/2", "1/2"],
    ]


@pytest.mark.parametrize(
    ("directory_name", "results_name"),
    [("redundant", "redundant.jsonl"), ("renamed", "renamed.jsonl")],
)
def test_redundant_runner_and_report_share_default_results(
    tmp_path: Path, monkeypatch, capsys, directory_name: str, results_name: str
) -> None:
    spec = PatternTaskSpec(1, 3, (PatternTerm("count_1", 1), PatternTerm("pat_110", 2)), 1)
    task, entry = make_redundant_task_with_meta("S2", "R0", 1, spec, m=1)
    directory = tmp_path / "data" / directory_name
    task.save(directory / f"{task.task_id}.pkl")
    (directory / "summary.json").write_text(json.dumps({"tasks": {task.task_id: entry}}))
    monkeypatch.setattr(run_blackbox, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_blackbox.py", "--task-dir", str(directory), "--versions", "0",
        "--methods", "raw_group_test", "white_algo", "acc_regress", "round_regress", "raw_group_decomp",
        "--group-budget", "1",
    ])

    run_blackbox.main()
    first_run = capsys.readouterr().out
    for method in ("white_algo", "acc_regress", "round_regress", "raw_group_decomp"):
        assert f"Skip {task.task_id} {method}" in first_run
    results = tmp_path / "runs" / "blackbox" / results_name
    (row,) = analyze_blackbox.load_blackbox_results(results)
    assert row["method"] == "raw_group_test" and row["mode"] == "raw"
    assert row["n_queries"] == 1 and row["success"] is False
    assert "budget_exhausted" in row["note"]
    run_blackbox.main()
    assert analyze_blackbox.load_blackbox_results(results) == [row]
    monkeypatch.setattr(analyze_blackbox, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_blackbox.py", "--task-dir", str(directory)])
    analyze_blackbox.main()
    assert "冗余族黑盒记录 1 条" in capsys.readouterr().out
    # 守卫：报表按任务目录名落盘，别的目录不能写到 data/redundant 的报表上（11-26 曾覆盖过）。
    assert (results.parent / f"summary_{directory_name}.txt").is_file()
    if directory_name != "redundant":
        assert not (results.parent / "summary_redundant.txt").exists()
        assert not (results.parent / "results.jsonl").exists()
    # 守卫（11-27 审查）：用别的结果文件出报表、又没给 --out，会覆盖默认报表，直接报错
    report = (results.parent / f"summary_{directory_name}.txt").read_bytes()
    other = results.parent / "other_budget.jsonl"
    other.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["analyze_blackbox.py", "--task-dir", str(directory), "--results", str(other)])
    with pytest.raises(SystemExit):
        analyze_blackbox.main()
    assert (results.parent / f"summary_{directory_name}.txt").read_bytes() == report


def test_default_results_name_keeps_task_families_apart(tmp_path: Path) -> None:
    # 单隐层主扫描沿用 results.jsonl，data/ 下其他任务目录各写各的文件。
    data = tmp_path / "data"
    assert analyze_blackbox.default_results_name(data / "sweep", tmp_path) == "results.jsonl"
    assert analyze_blackbox.default_results_name(data / "redundant", tmp_path) == "redundant.jsonl"
    assert analyze_blackbox.default_results_name(data / "redundant_r45", tmp_path) == "redundant_r45.jsonl"
    assert run_blackbox.default_results_name is analyze_blackbox.default_results_name
    # 守卫（11-26 审查）：项目外的同名目录、名叫 results 的目录会撞上已有文件，必须显式给路径。
    outside = (tmp_path / "export" / "sweep", tmp_path / "export" / "redundant")
    taken = (data / "results", data / "RESULTS", data / "results.v1", data / "s_scan", data / "Group_Size_Pilot")
    for directory in (*outside, *taken):
        with pytest.raises(ValueError, match="相撞"):
            analyze_blackbox.default_results_name(directory, tmp_path)
    # 本机文件系统不区分大小写：data/SWEEP 和 data/sweep 是同一个目录，用同一个结果文件。
    assert analyze_blackbox.default_results_name(data / "SWEEP", tmp_path) == "results.jsonl"
    # runs/blackbox/ 下现有文件的主干，要么是 data/ 下的任务目录名，要么已登记为占用名。
    blackbox_runs = analyze_blackbox.ROOT / "runs" / "blackbox"
    data_names = {path.name.lower() for path in (analyze_blackbox.ROOT / "data").iterdir()} | {"results"}
    for path in blackbox_runs.glob("*.jsonl"):
        stem = path.name.split(".")[0].lower()
        assert stem in data_names or stem in analyze_blackbox.RESERVED_STEMS, f"{path.name} 的主干没登记"


def _redundant_task_dir(directory: Path) -> str:
    spec = PatternTaskSpec(1, 3, (PatternTerm("count_1", 1), PatternTerm("pat_110", 2)), 1)
    task, entry = make_redundant_task_with_meta("S2", "R0", 1, spec, m=1)
    task.save(directory / f"{task.task_id}.pkl")
    (directory / "summary.json").write_text(json.dumps({"tasks": {task.task_id: entry}}))
    return task.task_id


def test_outside_task_dir_requires_explicit_paths(tmp_path: Path, monkeypatch) -> None:
    # 守卫（11-26 审查）：别处的 sweep、redundant 不能默认续写、读取项目里同名任务族的结果。
    outside = tmp_path / "export" / "redundant"
    _redundant_task_dir(outside)
    monkeypatch.setattr(run_blackbox, "ROOT", tmp_path)
    monkeypatch.setattr(analyze_blackbox, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_blackbox.py", "--task-dir", str(outside), "--methods", "raw_group_test"])
    with pytest.raises(SystemExit):
        run_blackbox.main()
    for argv in (["--task-dir", str(outside)], ["--summary", str(outside / "summary.json")]):
        monkeypatch.setattr(sys, "argv", ["analyze_blackbox.py", *argv])
        with pytest.raises(SystemExit):
            analyze_blackbox.main()
    assert not (tmp_path / "runs").exists()


def test_task_dir_names_report_when_summary_lives_elsewhere(tmp_path: Path, monkeypatch, capsys) -> None:
    # 守卫（11-26 审查）：--summary 放在别处时，默认文件仍按 --task-dir 取，不按 summary 所在目录。
    directory = tmp_path / "data" / "fam_a"
    task_id = _redundant_task_dir(directory)
    elsewhere = tmp_path / "elsewhere" / "redundant"
    elsewhere.mkdir(parents=True)
    (elsewhere / "fam_a_summary.json").write_text((directory / "summary.json").read_text())
    blackbox_dir = tmp_path / "runs" / "blackbox"
    blackbox_dir.mkdir(parents=True)
    row = {"task_id": task_id, "version_idx": 0, "method": "raw_group_test", "mode": "raw",
           "success": True, "n_queries": 3, "zero_units": [0], "seconds": 0.0, "note": ""}
    (blackbox_dir / "fam_a.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(analyze_blackbox, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "analyze_blackbox.py", "--task-dir", str(directory), "--summary", str(elsewhere / "fam_a_summary.json"),
    ])
    analyze_blackbox.main()
    assert "冗余族黑盒记录 1 条" in capsys.readouterr().out
    assert (blackbox_dir / "summary_fam_a.txt").is_file()
    assert not (blackbox_dir / "summary_redundant.txt").exists()


@pytest.mark.parametrize("level", ["D1", "DT"])
def test_decoy_runner_options_and_report_cell(tmp_path: Path, monkeypatch, level: str) -> None:
    spec = PatternTaskSpec(1, 3, (PatternTerm("count_1", 1), PatternTerm("adj_11", 2)), 1)
    task, entry = make_redundant_task_with_meta("S2", "D1", 1, spec, m=1)
    # 借用构造网络测试 DT 的路由，实际训练由训练测试覆盖。
    task.task_id = task.task_id.replace("D1", level)
    entry.update(R=level, task_id=task.task_id)
    task.save(tmp_path / f"{task.task_id}.pkl")
    (tmp_path / "summary.json").write_text(json.dumps({"tasks": {task.task_id: entry}}))
    out = tmp_path / "blackbox.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "run_blackbox.py", "--task-dir", str(tmp_path), "--versions", "0",
        "--methods", "raw_group_test", "white_sim", "--group-budget", "1", "--out", str(out),
    ])
    original = run_blackbox.run_one

    def check_options(task, version_idx, method, **kwargs):
        assert kwargs["adaptive_size"] is True
        assert kwargs["round_delta"] is (level == "DT")
        decomposition = kwargs["decomposition"]
        effects, removed_rows, _ = window_effect_matrix(spec, task.inputs)
        np.testing.assert_array_equal(decomposition.E, effects[removed_rows])
        oracle = QueryOracle(task, version_idx, mode="raw")
        delta = oracle.query(Patch()) - oracle.query(Patch(zero_units=task.decoy_groups[0][0]))
        assert decompose_window_effects(decomposition, delta, round_delta=kwargs["round_delta"]) is None
        return original(task, version_idx, method, **kwargs)

    monkeypatch.setattr(run_blackbox, "run_one", check_options)
    run_blackbox.main()
    rows = analyze_blackbox.load_blackbox_results(out)
    assert {row["method"] for row in rows} == {"raw_group_test", "white_sim"}
    assert all("final_s=2" in row["note"] for row in rows)
    report = analyze_blackbox.format_redundant_report({task.task_id: entry}, rows)
    assert f"S2_{level}_r1" in report


def test_redundant_report_counts_only_eligible_q0_and_uses_simulated_queries(tmp_path: Path) -> None:
    task_id = "red_S2_R1_r2_01"
    tasks = {task_id: {"S": "S2", "R": "R1", "r": 2, "H": 22, "H2": 20, "k": 6,
                       "log10_C_H_k": 4.0, "log10_ref": 1.2}}
    rows = [
        {"task_id": task_id, "method": "raw_group_test", "success": True, "n_queries": 21},
        {"task_id": task_id, "method": "white_sim", "success": True, "n_queries": 0,
         "note": "first_cover=4;ambiguous=0;sim_queries=19"},
    ]
    cases = [
        {"condition": "white", "success": True},
        {"condition": "white", "success": True, "q": 2},
        {"condition": "white", "error": "budget_exhausted: cap"},
        {"condition": "white", "error": "editor_error: boom"},
        {"condition": "black", "success": True},
        {"condition": "white_tools", "success": True, "tool_calls": [{"step_type": "run_command"}]},
        {"condition": "white_tools", "success": True, "tool_audit": {"flags": ["out of workdir"]}},
    ]
    llm_dir = tmp_path / "experiment"
    for i, case in enumerate(cases):
        path = llm_dir / str(i) / "result.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"task_id": task_id, "q": 0, **case}))
    report = analyze_blackbox.format_redundant_report(tasks, rows, llm_dir)
    expected = ["1", "22", "20", "6", "4", "1.2", "-", "-", "1.00/21/21", "-", "1.00/19", "1/2", "1/1"]
    assert report.splitlines()[5].split() == ["S2_R1_r2", *expected]
    assert report.splitlines()[-1].split() == ["ALL", *expected]
    no_llm = analyze_blackbox.format_redundant_report(tasks, rows, tmp_path / "missing")
    assert no_llm.splitlines()[-1].split()[-2:] == ["-", "-"]


@pytest.mark.parametrize("r, success", [(1, True), (2, False), (3, False)])
def test_raw_attrib_counts_queries_on_constructed_redundancy(r: int, success: bool) -> None:
    spec = generate_sweep_specs("S2")[1]
    task, meta = make_redundant_task_with_meta("S2", "R0", r, spec, m=1)
    oracle = _StrictOracleWrapper(QueryOracle(task, 0, "raw"))
    res = raw_attrib(task, 0, np.random.default_rng(0), oracle=oracle)
    assert res.success is success
    assert oracle.history[:meta["H"] + 1] == [Patch(), *(Patch(zero_units=(u,)) for u in range(meta["H"]))]
    assert res.n_queries == len(oracle.history) == meta["H"] + 2 + (0 if success else min(30, meta["H"] - meta["k"]))
    assert res.zero_units == (task.solutions[0] if success else None)


def test_group_test_defaults_preserve_r1_results() -> None:
    task_dir = ROOT / "data" / "redundant"
    task_id = "red_S2_R1_r3_03"
    task = load_task(task_dir / f"{task_id}.pkl")
    entries = json.loads((task_dir / "summary.json").read_text())["tasks"]
    decomposition = run_blackbox.build_decomposition(task, entries[task_id])
    seed = run_blackbox.derive_seed(0, task_id, 0, "raw_group_test")
    for options in ({}, {"round_delta": False, "adaptive_size": False}):
        res = raw_group_test(task, 0, decomposition, np.random.default_rng(seed), **options)
        assert res.success and res.n_queries == 166
        assert res.zero_units == (0, 1, 2, 5, 6, 7, 10, 12, 14, 16, 23, 24, 25, 28, 30, 33, 34, 35)
        assert res.note == "first_cover=32,7,70,151,122,32;ambiguous=44"
        simulated = white_sim(task, 0, decomposition, np.random.default_rng(seed), **options)
        assert simulated.success and simulated.zero_units == res.zero_units and simulated.n_queries == 0
        assert simulated.note == f"{res.note};sim_queries=166"


@pytest.mark.parametrize("budget, final_size", [(12, 2), (22, 4)])
def test_adaptive_group_test_resizes_rt_samples_after_streaks(budget: int, final_size: int) -> None:
    spec = PatternTaskSpec(1, 3, (PatternTerm("count_1", 1), PatternTerm("adj_11", 2)), 1)
    task, entry = make_redundant_task_with_meta("S2", "R0", 2, spec, m=1)
    task.task_id = task.task_id.replace("_R0_", "_RT_")
    entry["R"] = "RT"
    net = task.versions[0]
    solution = task.solutions[0]
    kept = next(unit for unit in range(entry["H"]) if unit not in solution)
    # 增加一个只在 count_1 被整组清掉时激活的单元，让该查询无法分解。
    count_output = np.flatnonzero(net.weights[1][:, kept]).item()
    net.biases[0][kept] += 1
    net.biases[1][count_output] -= 1
    extra = np.zeros(entry["H"])
    extra[kept] = -1
    net.weights[1] = np.vstack([net.weights[1], extra])
    net.biases[1] = np.append(net.biases[1], 1)
    net.weights[2] = np.column_stack([net.weights[2], [0.75]])

    window_units = [np.flatnonzero(net.weights[0][:, col] == 2) for col in (0, 2)]
    no_cover = tuple(units[0] for units in window_units)
    invalid = (kept, *solution[:3])
    rng = Mock(spec=np.random.Generator)
    rng.choice.side_effect = [invalid] * 10 + [no_cover] * 10 + [invalid]
    oracle = _StrictOracleWrapper(QueryOracle(task, 0, "raw"))
    _, note = run_raw_group_test(
        oracle, TaskSpec.from_task(task, 0), run_blackbox.build_decomposition(task, entry), rng,
        budget=budget, round_delta=True, adaptive_size=True,
    )
    sample_sizes = [call.kwargs["size"] for call in rng.choice.call_args_list]
    assert sample_sizes == ([4] * 10 + [2] * 10 + [4])[:budget - 1]
    assert oracle.n_queries == budget
    assert f";ambiguous={10 + (budget == 22)};final_s={final_size};budget_exhausted" in note


def test_rt_runner_enables_group_options_and_reports_attribution(tmp_path: Path, monkeypatch) -> None:
    spec = PatternTaskSpec(1, 3, (PatternTerm("count_1", 1), PatternTerm("pat_110", 2)), 1)
    task, entry = make_redundant_task_with_meta("S2", "R0", 1, spec, m=1)
    task.task_id = task.task_id.replace("_R0_", "_RT_")
    task.versions[0].weights[-1] *= 1.01
    entry.update(task_id=task.task_id, R="RT")
    task.save(tmp_path / f"{task.task_id}.pkl")
    tasks = {task.task_id: entry}
    (tmp_path / "summary.json").write_text(json.dumps({"tasks": tasks}))
    out_path = tmp_path / "blackbox.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "run_blackbox.py", "--task-dir", str(tmp_path), "--versions", "0", "--out", str(out_path),
    ])
    run_blackbox.main()
    rows = analyze_blackbox.load_blackbox_results(out_path)
    assert [row["method"] for row in rows] == ["raw_scan", "acc_greedy", "raw_group_test", "raw_attrib", "white_sim"]
    assert rows[2]["success"] and rows[4]["success"]
    assert all(";final_s=1" in rows[idx]["note"] for idx in (2, 4))
    report = analyze_blackbox.format_redundant_report(tasks, rows)
    assert "S2_RT_r1" in report and "raw_attrib" in report


def test_generation_and_auc_backfill_merge_summary_in_selected_directory(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "selected"
    out_dir.mkdir()
    path = out_dir / "summary.json"
    r1, rt = "red_S2_R1_r2_01", "red_S2_RT_r2_01"
    spec = PatternTaskSpec(1, 3, (PatternTerm("count_1", 1), PatternTerm("pat_110", 2)), 1)
    task, entry = make_redundant_task_with_meta("S2", "R0", 2, spec, m=1)
    task.task_id = rt
    entry.update(task_id=rt, R="RT")
    update_summary(path, {rt: entry}, task=task)
    monkeypatch.setattr(make_redundant_tasks, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "make_redundant_tasks.py", "--only", "S2", "--levels", "R1", "--rs", "2",
        "--task-ids", r1, "--out-dir", str(out_dir),
    ])
    make_redundant_tasks.main()
    assert update_summary(path, {r1: {"legibility_auc_act": [1.0]}}) == 2
    summary = json.loads(path.read_text())
    assert summary["n_tasks"] == 2 and set(summary["tasks"]) == {r1, rt}
    assert summary["tasks"][r1]["legibility_auc_act"] == [1.0]
    assert summary["tasks"][r1]["gen_seconds"] >= 0
    assert summary["tasks"][rt] == entry
    assert {file.stem for file in out_dir.glob("*.pkl")} == {r1, rt}
    assert len(load_task(out_dir / f"{r1}.pkl").versions) == 4
    assert not (tmp_path / "data").exists()


def test_redundant_generation_defaults_to_r0_r1(tmp_path: Path, monkeypatch) -> None:
    spec = PatternTaskSpec(1, 3, (PatternTerm("count_1", 1), PatternTerm("adj_11", 2)), 1)

    def fake_specs(scale, *, n_tasks):
        assert (scale, n_tasks) == ("S2", 4)
        return [spec]

    monkeypatch.setattr(make_redundant_tasks, "generate_sweep_specs", fake_specs)
    monkeypatch.setattr(sys, "argv", [
        "make_redundant_tasks.py", "--only", "S2", "--rs", "1", "--out-dir", str(tmp_path),
    ])
    make_redundant_tasks.main()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert {entry["R"] for entry in summary["tasks"].values()} == {"R0", "R1"}


@pytest.mark.parametrize("level", ["D1", "DT"])
def test_redundant_generation_rejects_decoy_r3(tmp_path: Path, monkeypatch, capsys, level: str) -> None:
    monkeypatch.setattr(sys, "argv", [
        "make_redundant_tasks.py", "--levels", level, "--rs", "3", "--out-dir", str(tmp_path),
    ])
    with pytest.raises(SystemExit) as error:
        make_redundant_tasks.main()
    assert error.value.code == 2
    assert "only support --rs 1 2" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_white_algo_on_s4_l2_d1_02_and_s4_l25_d0_10c3() -> None:
    task_l2 = load_task(SWEEP_DIR / "sweep_S4_L2_d1_02.pkl")
    res_l2 = white_algo(task_l2, 0, np.random.default_rng(0))
    assert res_l2.success is True
    assert res_l2.n_queries == 0
    assert res_l2.zero_units is not None
    assert task_l2.evaluate(0, Patch(zero_units=res_l2.zero_units))["success"] is True
    assert analyze_blackbox._extract_stage(res_l2.note) in {"milp", "boxls"}
    assert analyze_blackbox._extract_stage(res_l2.note) == "milp"

    task_l25 = load_task(SWEEP_DIR / "sweep_S4_L25_d0_10c3.pkl")
    res_l25 = white_algo(task_l25, 0, np.random.default_rng(0))
    assert res_l25.success is True
    assert res_l25.n_queries == 0
    assert res_l25.zero_units is not None
    assert task_l25.evaluate(0, Patch(zero_units=res_l25.zero_units))["success"] is True
    assert analyze_blackbox._extract_stage(res_l25.note) in {"boxls", "milp", "local"}


def test_solve_offline_nogood_excludes_true_solution() -> None:
    # 1. 在含精确共线诱饵的任务上排除参考真解，验证不会返回被排除的解
    task = load_task(SWEEP_DIR / "sweep_S4_L2_d1_02.pkl")
    assert task.solutions is not None
    true_sol = tuple(sorted(int(u) for u in task.solutions[0]))
    a_mat, f0 = compute_unit_contributions(task, 0)
    k = int(task.allowed["zero_units_max"])

    sol, stage = solve_offline(
        a_mat, f0, task, k, np.random.default_rng(0), max_restarts=10, exclude={true_sol}
    )
    assert stage in {"boxls", "milp", "local", "none"}
    assert sol != true_sol
    if sol is not None:
        assert len(sol) <= k
        assert task.evaluate(0, Patch(zero_units=sol))["success"] is True

    # 2. 在小型任务上同样验证排除真解后绝不返回该真解
    task_s1 = load_task(SWEEP_DIR / "sweep_S1_L0_d0_01.pkl")
    assert task_s1.solutions is not None
    s1_true = tuple(sorted(int(u) for u in task_s1.solutions[0]))
    a1, f1 = compute_unit_contributions(task_s1, 0)
    k1 = int(task_s1.allowed["zero_units_max"])

    sol1, stage1 = solve_offline(
        a1, f1, task_s1, k1, np.random.default_rng(0), max_restarts=10, exclude={s1_true}
    )
    assert stage1 in {"boxls", "milp", "local", "none"}
    assert sol1 != s1_true
    if sol1 is not None:
        assert len(sol1) <= k1
        assert task_s1.evaluate(0, Patch(zero_units=sol1))["success"] is True


def _s_scan_task(level: str, redundancy: int) -> tuple[EditTask, dict]:
    spec = PatternTaskSpec(
        1, 5,
        (PatternTerm("adj_11", 2), PatternTerm("pat_000", -1),
         PatternTerm("pat_101", 3), PatternTerm("pat_010", -3)),
        0,
    )
    return make_redundant_task_with_meta("S2", level, redundancy, spec, m=1)


@pytest.mark.parametrize("n_hidden_layers", [1, 2])
def test_query_oracle_expanded_patch_limit_and_raw_forward(n_hidden_layers: int) -> None:
    task = _isolated_relu_task() if n_hidden_layers == 1 else _s_scan_task("R1", 3)[0]
    net = task.versions[0]
    spec = TaskSpec.from_task(task, 0)
    limit = spec.n_hidden - 1
    patch = Patch(zero_units=tuple(range(limit)))
    default_oracle = QueryOracle(task, 0, "raw")
    with pytest.raises(ValueError, match="at most"):
        default_oracle.query(patch)
    assert default_oracle.n_queries == 0

    oracle = QueryOracle(task, 0, "raw", max_units=limit)
    for size in (spec.k + 1, limit):
        large_patch = Patch(zero_units=tuple(range(size)))
        actual = oracle.query(large_patch)
        expected = np.round(apply_patch(net, large_patch).forward(task.inputs).reshape(-1), 6)
        np.testing.assert_array_equal(actual, expected)
    for bad_patch in (
        Patch(zero_units=tuple(range(limit + 1))),
        Patch(zero_units=(spec.n_hidden,)),
        Patch(zero_inputs=(0,)),
    ):
        with pytest.raises(ValueError):
            oracle.query(bad_patch)
    assert oracle.n_queries == 2


@pytest.mark.parametrize("n_hidden_layers", [1, 3])
def test_query_oracle_expanded_acc_handles_exact_forward_fallback(n_hidden_layers: int) -> None:
    task = _isolated_relu_task()
    net = task.versions[0]
    identities = [np.eye(8) for _ in range(n_hidden_layers - 1)]
    network = MLP(
        weights=[net.weights[0], *identities, net.weights[1]],
        biases=[net.biases[0], *(np.zeros(8) for _ in identities), np.array([0.5])],
    )
    task = replace(task, versions=[network])
    patch = Patch(zero_units=tuple(range(7)))
    oracle = QueryOracle(task, 0, "acc", max_units=7)
    allowed_task = replace(task, allowed={**task.allowed, "zero_units_max": 7})
    assert oracle.query(patch) == allowed_task.evaluate(0, patch)
    assert oracle.n_queries == 1


def test_raw_group_test_query_size_none_preserves_patch_count_and_note() -> None:
    task, entry = _s_scan_task("R1", 3)
    decomposition = run_blackbox.build_decomposition(task, entry)
    implicit = raw_group_test(task, 0, decomposition, np.random.default_rng(7))
    explicit = raw_group_test(task, 0, decomposition, np.random.default_rng(7), query_size=None)
    assert implicit.success and explicit.success
    assert implicit.zero_units == explicit.zero_units == task.solutions[0]
    assert implicit.n_queries == explicit.n_queries == 110
    assert implicit.note == explicit.note == "first_cover=30,3,48,95;ambiguous=0"


def test_raw_group_test_adaptive_size_can_grow_above_k(monkeypatch) -> None:
    task, entry = _s_scan_task("R1", 3)
    spec = TaskSpec.from_task(task, 0)
    decomposition = run_blackbox.build_decomposition(task, entry)
    monkeypatch.setattr(
        blackbox, "decompose_window_effects",
        Mock(side_effect=[None] * 10 + [set()] * 10 + [None]),
    )
    oracle = _StrictOracleWrapper(QueryOracle(task, 0, "raw", max_units=2 * spec.k))
    _, note = run_raw_group_test(
        oracle, spec, decomposition, np.random.default_rng(7),
        budget=22, adaptive_size=True, query_size=2 * spec.k,
    )
    assert [len(patch.zero_units) for patch in oracle.history[1:]] == [2 * spec.k] * 10 + [spec.k] * 10 + [2 * spec.k]
    assert oracle.n_queries == 22
    assert note.endswith(f";s={2 * spec.k};final_s={2 * spec.k};budget_exhausted")


def test_complement_scan_recovers_all_r1_r3_replicas_in_h_plus_two_queries() -> None:
    task, entry = _s_scan_task("R1", 3)
    decomposition = run_blackbox.build_decomposition(task, entry)
    result = blackbox.complement_scan(task, 0, decomposition)
    assert result.success and result.zero_units == task.solutions[0]
    assert result.n_queries == entry["H"] + 2
    assert result.note == f"s={entry['H'] - 1};undecided=0;ambiguous=0"


def test_complement_pair_distinguishes_small_d1_r2_decoys() -> None:
    task, entry = _s_scan_task("D1", 2)
    decomposition = run_blackbox.build_decomposition(task, entry)
    scan = blackbox.complement_scan(task, 0, decomposition)
    pair = blackbox.complement_pair(task, 0, decomposition)
    assert not scan.success
    assert pair.success and pair.zero_units == task.solutions[0]
    assert pair.n_queries <= 2 * entry["H"]
    fields = dict(part.split("=", 1) for part in pair.note.split(";"))
    assert int(fields["first_pair_queries"]) >= 1


@pytest.mark.parametrize("redundancy", [1, 2])
def test_complement_pair_v2_distinguishes_small_d1_decoys(redundancy: int) -> None:
    task, entry = _s_scan_task("D1", redundancy)
    decomposition = run_blackbox.build_decomposition(task, entry)
    result = blackbox.complement_pair_v2(task, 0, decomposition)
    assert result.success and result.zero_units == task.solutions[0]
    assert result.n_queries <= 2 * entry["H"]


def test_complement_pair_v2_selects_exact_r_windows_without_pair_queries() -> None:
    task, entry = _s_scan_task("R1", 3)
    decomposition = run_blackbox.build_decomposition(task, entry)
    result = blackbox.complement_pair_v2(task, 0, decomposition)
    assert result.success and result.zero_units == task.solutions[0]
    assert result.n_queries == entry["H"] + 2
    fields = dict(part.split("=", 1) for part in result.note.split(";"))
    assert fields["anchor_queries"] == fields["first_pair_queries"] == "0"


@pytest.mark.parametrize("redundancy", [1, 2])
def test_complement_pair_v2_propagates_anchors_for_nonoverlapping_adjacent_windows(redundancy: int) -> None:
    spec = generate_sweep_specs("S2")[1]
    assert spec.terms[spec.remove_idx].kind == "pat_010"
    task, entry = make_redundant_task_with_meta("S2", "D1", redundancy, spec, m=1)
    decomposition = run_blackbox.build_decomposition(task, entry)
    v1 = blackbox.complement_pair(task, 0, decomposition)
    v2 = blackbox.complement_pair_v2(task, 0, decomposition)
    assert not v1.success
    assert v1.note.endswith(";verify_failed")
    v1_fields = dict(part.split("=", 1) for part in v1.note.split(";") if "=" in part)
    assert int(v1_fields["nonoverlap"]) > 0
    assert v2.success and v2.zero_units == task.solutions[0]
    v2_fields = dict(part.split("=", 1) for part in v2.note.split(";"))
    assert int(v2_fields["anchors"]) == entry["k"]
    assert v2_fields["unresolved"] == v2_fields["no_anchor"] == "0"


def test_complement_pair_v2_uses_scalar_mode_for_s2_spec_04() -> None:
    spec = generate_sweep_specs("S2")[3]
    task, entry = make_redundant_task_with_meta("S2", "D1", 1, spec, m=1)
    assert task.task_id == "red_S2_D1_r1_04"
    decomposition = run_blackbox.build_decomposition(task, entry)
    v1 = blackbox.complement_pair(task, 0, decomposition)
    v2 = blackbox.complement_pair_v2(task, 0, decomposition)
    assert not v1.success
    assert ";mode_nonzero=1;" in v1.note
    assert v1.note.endswith(";insufficient_candidates")
    assert v2.success and v2.zero_units == task.solutions[0]
    assert ";base=0.000000;" in v2.note


@pytest.mark.parametrize("method", ["raw_group_test", "complement_scan", "complement_pair", "complement_pair_v2"])
def test_s_scan_algorithms_use_only_public_spec_and_oracle(monkeypatch, method: str) -> None:
    task, entry = (
        _s_scan_task("D1", 2) if method in ("complement_pair", "complement_pair_v2") else _s_scan_task("R1", 3)
    )
    decomposition = run_blackbox.build_decomposition(task, entry)
    algorithm_name = f"run_{method}"
    algorithm = getattr(blackbox, algorithm_name)
    evaluate = Mock(wraps=task.evaluate)
    monkeypatch.setattr(task, "evaluate", evaluate)

    def forbidden(_task):
        raise AssertionError("算法阶段不能读版本、参考解或 task.evaluate")

    def guarded_run(oracle, spec, public_decomposition, **options):
        public_oracle = _StrictOracleWrapper(oracle)
        with monkeypatch.context() as guard:
            for field in ("versions", "solutions", "evaluate"):
                guard.setattr(EditTask, field, property(forbidden), raising=False)
            return algorithm(public_oracle, spec, public_decomposition, **options)

    monkeypatch.setattr(blackbox, algorithm_name, guarded_run)
    if method == "raw_group_test":
        result = raw_group_test(
            task, 0, decomposition, np.random.default_rng(7), query_size=2 * entry["k"],
        )
    else:
        result = getattr(blackbox, method)(task, 0, decomposition)
    assert result.success and result.zero_units == task.solutions[0]
    evaluate.assert_called_once_with(0, Patch(zero_units=result.zero_units))


@pytest.mark.parametrize(("options", "message"), [
    (["--out", str(run_s_scan.DEFAULT_OUT.parent / ".." / "blackbox" / "s_scan.jsonl")],
     "探索性方法只能写进单独的文件，不能写进预注册结果 s_scan.jsonl"),
    (["complement_pair"], "探索性方法和预注册方法不能混着选"),
])
def test_s_scan_runner_rejects_exploratory_results_in_prereg_scan(monkeypatch, capsys, options, message) -> None:
    monkeypatch.setattr(sys, "argv", ["run_s_scan.py", "--methods", "complement_pair_v2", *options])
    load_tasks = Mock()
    monkeypatch.setattr(run_s_scan, "load_scan_tasks", load_tasks)
    with pytest.raises(SystemExit) as error:
        run_s_scan.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    load_tasks.assert_not_called()


@pytest.mark.parametrize(("redundancy", "expanded", "locates_kept"), [
    (2, False, False),
    (5, False, True),
    (5, True, False),
])
def test_raw_group_shrink_locates_windows_when_worthwhile(
    redundancy: int, expanded: bool, locates_kept: bool,
) -> None:
    task, entry = _s_scan_task("R1", redundancy)
    decomposition = run_blackbox.build_decomposition(task, entry)
    query_size = entry["H"] if expanded else None
    results = [
        blackbox.raw_group_shrink(task, 0, decomposition, np.random.default_rng(7), query_size=query_size)
        for _ in range(2)
    ]
    first, second = results
    assert first.method == "raw_group_shrink"
    assert first.success and first.zero_units == task.solutions[0]
    assert replace(first, seconds=0) == replace(second, seconds=0)
    fields = dict(part.split("=", 1) for part in first.note.split(";"))
    assert (int(fields["kept_located"]) > 0) is locates_kept


def test_raw_group_shrink_cli_passes_group_budget(tmp_path: Path, monkeypatch) -> None:
    task, entry = _s_scan_task("R1", 2)
    task.save(tmp_path / f"{task.task_id}.pkl")
    (tmp_path / "summary.json").write_text(json.dumps({"tasks": {task.task_id: entry}}), encoding="utf-8")
    out = tmp_path / "results.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "run_blackbox.py", "--task-dir", str(tmp_path), "--methods", "raw_group_shrink",
        "--versions", "0", "--group-budget", "2", "--out", str(out),
    ])
    run_blackbox.main()
    row = json.loads(out.read_text(encoding="utf-8"))
    assert (row["method"], row["mode"], row["success"], row["n_queries"]) == ("raw_group_shrink", "raw", False, 2)
    assert row["zero_units"] is None
    assert row["note"].endswith(";kept_located=0;budget_exhausted")


def test_s_scan_runner_rejects_alias_of_prereg_scan(tmp_path: Path, monkeypatch, capsys) -> None:
    preregistered = tmp_path / "s_scan.jsonl"
    preregistered.touch()
    alias = tmp_path / "alias.jsonl"
    alias.hardlink_to(preregistered)
    monkeypatch.setattr(run_s_scan, "DEFAULT_OUT", preregistered)
    monkeypatch.setattr(sys, "argv", ["run_s_scan.py", "--methods", "complement_pair_v2", "--out", str(alias)])
    with pytest.raises(SystemExit) as error:
        run_s_scan.main()
    assert error.value.code == 2
    assert "不能写进预注册结果 s_scan.jsonl" in capsys.readouterr().err


def test_s_scan_runner_defaults_v2_to_separate_output(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run_s_scan.py", "--methods", "complement_pair_v2"])
    monkeypatch.setattr(run_s_scan, "load_scan_tasks", Mock(return_value={}))
    load_records = Mock(return_value={})
    monkeypatch.setattr(run_s_scan, "load_scan_records", load_records)
    monkeypatch.setattr(Path, "mkdir", Mock())

    def open_output(path: Path, mode: str, *, encoding: str) -> io.StringIO:
        assert path == run_s_scan.DEFAULT_V2_OUT
        assert mode == "a" and encoding == "utf-8"
        return io.StringIO()

    monkeypatch.setattr(Path, "open", open_output)
    run_s_scan.main()
    load_records.assert_called_once_with(run_s_scan.DEFAULT_V2_OUT)


def test_s_scan_analyzer_without_v2_preserves_prereg_report(monkeypatch, capsysbinary) -> None:
    results = run_s_scan.DEFAULT_OUT
    summary = results.with_name("summary_s_scan.txt")
    if not results.is_file() or not summary.is_file():
        pytest.skip("缺少预注册扫描结果或报表")
    monkeypatch.setattr(sys, "argv", ["analyze_s_scan.py"])
    analyze_s_scan.main()
    assert capsysbinary.readouterr().out == summary.read_bytes()
