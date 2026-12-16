"""覆盖两层任务构造、提示词、查询和分组抽取。"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wspb.blackbox import (
    QueryOracle,
    RuleDecomposition,
    TaskSpec,
    decompose_window_effects,
    raw_group_test,
    run_raw_group_test,
    white_algo,
    white_sim,
)
from wspb.families import redundant
from wspb.families.patterns import PatternTaskSpec, PatternTerm, eval_pattern_spec
from wspb.families.redundant import compile_redundant_spec, make_redundant_task_with_meta, window_effect_matrix
from wspb.families.sweep import generate_sweep_specs
from wspb.nets import bf16_round, to_text
from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask, load_task

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def pattern_spec() -> PatternTaskSpec:
    return PatternTaskSpec(
        index=1,
        n_inputs=4,
        terms=(PatternTerm("count_1", 2), PatternTerm("pat_011", -3), PatternTerm("adj_01", 1)),
        remove_idx=1,
    )


@pytest.fixture
def two_layer_task(pattern_spec: PatternTaskSpec) -> EditTask:
    task, _ = make_redundant_task_with_meta("S2", "R1", 2, pattern_spec, m=1)
    return task


def test_window_effects_and_margin_detector(pattern_spec: PatternTaskSpec) -> None:
    inputs, orig_fn, target_fn, _ = eval_pattern_spec(pattern_spec)
    effects, removed, labels = window_effect_matrix(pattern_spec, inputs)
    assert labels == [
        ("count_1", None),
        ("pat_011", 0),
        ("pat_011", 1),
        ("adj_01", 0),
        ("adj_01", 1),
        ("adj_01", 2),
    ]
    assert removed == [1, 2]
    assert effects.shape == (6, len(inputs))
    np.testing.assert_array_equal(effects[0], 2 * inputs.sum(axis=1))
    np.testing.assert_array_equal(effects.sum(axis=0), orig_fn)
    np.testing.assert_array_equal(effects[removed].sum(axis=0), orig_fn - target_fn)

    net, first, second = compile_redundant_spec(pattern_spec, 3)
    assert net.hidden_dims == [16, 11]
    assert len(first[0]) == len(second[0]) == 1
    np.testing.assert_array_equal(net.forward(inputs).ravel(), orig_fn)
    pre = inputs @ net.weights[0].T + net.biases[0]
    for row in range(1, len(labels)):
        assert len(first[row]) == 3 and len(second[row]) == 2
        matches = effects[row] != 0
        assert np.all(pre[:, first[row]][matches] == 1)
        assert np.all(pre[:, first[row]][~matches] <= -1)


@pytest.mark.parametrize("level", ["R0", "R1"])
def test_generation_verifies_versions_and_reports_metadata(pattern_spec: PatternTaskSpec, level: str) -> None:
    task, meta = make_redundant_task_with_meta("S2", level, 3, pattern_spec, m=2)
    assert task.task_id == f"red_S2_{level}_r3_01"
    assert task.family == f"red_S2_{level}_r3"
    assert task.allowed == {"zero_units_max": 6, "allow_zero_inputs": False}
    assert task.version_kind == (["perm0", "perm1"] if level == "R0" else ["scale+perm0", "scale+perm1"])
    assert task.solutions is not None
    for version, (net, solution) in enumerate(zip(task.versions, task.solutions, strict=True)):
        assert len(solution) == 6 and tuple(sorted(solution)) == solution
        assert task.evaluate(version, Patch(zero_units=solution))["success"]
        assert not task.evaluate(version, Patch(zero_units=solution[:-1]))["success"]
        params = net.weights + net.biases
        if level == "R0":
            assert all(np.array_equal(param, np.rint(param)) for param in params)
        else:
            rounded = bf16_round(net)
            for actual, expected in zip(params, rounded.weights + rounded.biases, strict=True):
                np.testing.assert_array_equal(actual, expected)
    assert meta["oracle"] == 1
    assert meta["H"] == 16 and meta["H2"] == 11 and meta["k"] == 6
    assert meta["n_windows"] == 6 and meta["n_removed_windows"] == 2 and meta["remove_idx"] == 1
    assert meta["white_tools_prompt_chars"] == len(task.render_prompt("white_tools", 0, 0))
    assert meta["log10_ref"] == pytest.approx(math.log10(math.comb(16, 3) / math.comb(6, 3)))
    assert set(meta["blind_bound"]) == {"0", "1", "10", "100"}
    assert len(meta["resamples"]) == 2


def test_r1_resamples_the_failed_version_only(pattern_spec: PatternTaskSpec, monkeypatch) -> None:
    before, _ = make_redundant_task_with_meta("S2", "R1", 2, pattern_spec, m=2)
    verify = redundant._verify_version
    calls = 0

    def fail_second_version_once(*args):
        nonlocal calls
        calls += 1
        return "test failure" if calls == 2 else verify(*args)

    monkeypatch.setattr(redundant, "_verify_version", fail_second_version_once)
    task, meta = make_redundant_task_with_meta("S2", "R1", 2, pattern_spec, m=2)
    assert calls == 3 and meta["resamples"] == [0, 1]
    assert task.solutions[0] == before.solutions[0]
    for actual, expected in zip(task.versions[0].weights, before.versions[0].weights, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_r1_regenerates_existing_pickle_byte_for_byte(tmp_path: Path) -> None:
    task, _ = make_redundant_task_with_meta("S2", "R1", 2, generate_sweep_specs("S2")[1])
    generated = tmp_path / f"{task.task_id}.pkl"
    task.save(generated)
    assert generated.read_bytes() == (ROOT / "data" / "redundant" / generated.name).read_bytes()


def test_small_sweep_prompt_hashes_match_prechange_snapshot() -> None:
    task = load_task(ROOT / "data/sweep/sweep_S1_L0_d0_01.pkl")
    original = {
        "white": (
            "21147d8d0702460e90c36d77996bb523ea282a30faaeb636bb385b276cb97e91",
            "5baae66bf9b6e3e5984a432c539024481c914f44198e938b13e009401302511d",
        ),
        "black": (
            "991e743a059c8d68c68d1a150db4a96e23b9fd74e27a378bee2a3396c8ffa4ec",
            "a0aa2b07e2533f6d480a170b400d04ccd7d25bcb56266c70a584115bc49c1b45",
        ),
        "white_tools": (
            "8aff7c4e1f01154d22403feeddc790bdcf2c30f6bd636ff97cc96860e433c29d",
            "138c914a61fa6450e13f85a2a9a3b6ccfc99a07315053ff6b3fdab75df7d8587",
        ),
    }
    for condition, hashes in original.items():
        for q, expected in zip((0, 2), hashes, strict=True):
            assert hashlib.sha256(task.render_prompt(condition, 0, q).encode()).hexdigest() == expected


def test_two_layer_prompt_weights_match_net_json(two_layer_task: EditTask) -> None:
    task = two_layer_task
    white = task.render_prompt("white", 0, 0)
    black = task.render_prompt("black", 0, 0)
    tools = task.render_prompt("white_tools", 0, 0)
    assert (
        "- Hidden layers: 2 layers with relu activation. "
        "First hidden layer: 11 units (h0 to h10), reading the inputs. "
        "Second hidden layer: 11 units (g0 to g10), reading the first-layer units. "
        "Units within each layer are indexed in an arbitrary order."
    ) in white
    assert "ordered [x0, x1, x2, x3]) and bias b." in white
    assert "(ordered h0 to h10), bias b, and output weight w_out" in white
    assert "outgoing weights of at most 4 first-layer hidden unit(s)" in white
    assert "Second-layer units (g) cannot be edited." in white
    assert "the number after `h` for first-layer units" in white
    assert "## Network Weights" not in black
    assert "`W1` (11×4, rows = first-layer units h0.." in tools
    assert "`W2` (11×11, rows = second-layer units g0.., columns = first-layer units h0..)" in tools
    assert "`W3` (1×11), and `b3` (1)." in tools
    weights = white.split("## Network Weights\n", 1)[1].split("\n\n## Edit Goal", 1)[0]
    assert weights in tools

    net_json = task.net_json(0)
    assert list(net_json) == ["W1", "b1", "W2", "b2", "W3", "b3"]
    _, first_header, *lines = weights.splitlines()
    assert first_header == "# First hidden layer (relu): 11 units"
    for unit, line in enumerate(lines[:11]):
        match = re.fullmatch(rf"h{unit}: w_in=(\[.*\]), b=([^,]+)", line)
        assert match is not None
        assert json.loads(match[1]) == net_json["W1"][unit]
        assert float(match[2]) == net_json["b1"][unit]
    assert lines[11] == "# Second hidden layer (relu): 11 units"
    for unit, line in enumerate(lines[12:23]):
        match = re.fullmatch(rf"g{unit}: w_in=(\[.*\]), b=([^,]+), w_out=(.+)", line)
        assert match is not None
        assert json.loads(match[1]) == net_json["W2"][unit]
        assert float(match[2]) == net_json["b2"][unit]
        assert float(match[3]) == net_json["W3"][0][unit]
    assert [float(lines[23].removeprefix("b_out="))] == net_json["b3"]
    net = task.versions[0]
    assert "# Second hidden layer (tanh):" in to_text(replace(net, act="tanh"))


def test_deep_text_and_json_reject_but_raw_slow_path_rounds(two_layer_task: EditTask) -> None:
    net = two_layer_task.versions[0]
    deep = replace(net, weights=[*net.weights, np.array([[0.123456789]])], biases=[*net.biases, np.zeros(1)])
    task = replace(two_layer_task, versions=[deep])
    with pytest.raises(ValueError, match="two hidden layers"):
        to_text(deep)
    with pytest.raises(ValueError, match="two hidden layers"):
        task.net_json(0)
    patch = Patch(zero_units=(0, 1))
    expected = apply_patch(deep, patch).forward(task.inputs).ravel()
    np.testing.assert_array_equal(QueryOracle(task, 0, "raw").query(patch), np.round(expected, 6))
    assert QueryOracle(task, 0, "acc").query(patch) == task.evaluate(0, patch)


@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_two_layer_fast_oracle_matches_forward(two_layer_task: EditTask, monkeypatch, act: str) -> None:
    net = replace(two_layer_task.versions[0], act=act)
    task = replace(two_layer_task, versions=[net])
    raw, acc = QueryOracle(task, 0, "raw"), QueryOracle(task, 0, "acc")
    rng = np.random.default_rng(42)
    patches = [Patch(), Patch(zero_units=task.solutions[0])]
    for _ in range(25):
        size = int(rng.integers(1, task.allowed["zero_units_max"] + 1))
        units = tuple(rng.choice(net.hidden_dims[0], size=size, replace=False))
        patches.append(Patch(zero_units=units))
    expected = [(apply_patch(net, p).forward(task.inputs).ravel(), task.evaluate(0, p)) for p in patches]

    def reject_slow_path(*args):
        pytest.fail("随机补丁应走两层快速路径")

    monkeypatch.setattr(net, "forward", reject_slow_path)
    monkeypatch.setattr(task, "evaluate", reject_slow_path)
    monkeypatch.setattr("wspb.blackbox.apply_patch", reject_slow_path)
    for patch, (expected_raw, expected_acc) in zip(patches, expected, strict=True):
        result = raw.query(patch)
        assert np.max(np.abs(result - expected_raw)) <= 1e-6
        np.testing.assert_array_equal(result, np.round(result, 6))
        assert acc.query(patch) == expected_acc
    assert raw.n_queries == acc.n_queries == len(patches)


def test_two_layer_acc_oracle_rechecks_half_integer_boundary(two_layer_task: EditTask, monkeypatch) -> None:
    task = two_layer_task
    task.versions[0].weights[-1].fill(0)
    task.versions[0].biases[-1].fill(0.5)
    oracle = QueryOracle(task, 0, "acc")
    evaluate = task.evaluate
    patch = Patch(zero_units=(1,))
    calls = []

    def count_evaluate(version, queried_patch):
        calls.append(queried_patch)
        return evaluate(version, queried_patch)

    monkeypatch.setattr(task, "evaluate", count_evaluate)
    assert oracle.query(patch) == evaluate(0, patch)
    assert calls == [patch] and oracle.n_queries == 1


def test_decomposition_residual_and_removed_window_ambiguity() -> None:
    independent = RuleDecomposition(np.eye(2), [0])
    assert decompose_window_effects(independent, np.array([1e-6, -1e-6])) == set()
    assert decompose_window_effects(independent, np.array([1.0005, 0])) == {0}
    assert decompose_window_effects(independent, np.array([1.002, 0])) is None
    assert decompose_window_effects(independent, np.array([1.31, -0.18]), round_delta=True) == {0}
    dependent = np.array([[1, 0], [0, 1], [0, 1]])
    delta = np.array([1, 1])
    assert decompose_window_effects(RuleDecomposition(dependent, [1]), delta) is None
    covered = decompose_window_effects(RuleDecomposition(dependent, [0]), delta)
    assert covered in ({0, 1}, {0, 2})


def test_group_test_only_needs_query_interface_and_respects_budget(pattern_spec: PatternTaskSpec) -> None:
    task, _ = make_redundant_task_with_meta("S2", "R0", 2, pattern_spec, m=1)
    effects, removed, _ = window_effect_matrix(pattern_spec, task.inputs)
    decomposition = RuleDecomposition(effects, removed)
    spec = TaskSpec.from_task(task, 0)
    oracle = QueryOracle(task, 0, "raw")

    class QueryRecorder:
        """仅提供查询接口和计数，并记录查询顺序。"""

        n_queries = 0

        def __init__(self):
            self.patches = []

        def query(self, patch):
            self.patches.append(patch)
            self.n_queries += 1
            return oracle.query(patch)

    recorder = QueryRecorder()
    units, note = run_raw_group_test(recorder, spec, decomposition, np.random.default_rng(42))
    assert units == task.solutions[0]
    assert recorder.patches[0] == Patch() and all(p.zero_units for p in recorder.patches[1:])
    assert recorder.patches[-1].zero_units == units
    first_cover = [int(value) for value in note.split(";")[0].removeprefix("first_cover=").split(",")]
    assert all(1 < index < recorder.n_queries for index in first_cover)
    assert "ambiguous=0" in note

    limited = QueryRecorder()
    assert run_raw_group_test(limited, spec, decomposition, np.random.default_rng(42), budget=1) == (
        None,
        "first_cover=-1,-1;ambiguous=0;budget_exhausted",
    )
    assert limited.patches == [Patch()]

    raw = raw_group_test(task, 0, decomposition, np.random.default_rng(42))
    simulated = white_sim(task, 0, decomposition, np.random.default_rng(42))
    assert raw.success and simulated.success and raw.zero_units == simulated.zero_units == units
    assert raw.n_queries == recorder.n_queries and simulated.n_queries == 0
    assert simulated.note == f"{raw.note};sim_queries={raw.n_queries}"
    with pytest.raises(ValueError, match="single-hidden-layer"):
        white_algo(task, 0, np.random.default_rng(42))
