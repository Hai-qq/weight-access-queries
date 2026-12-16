"""greater-than 正式实验的合成验证与 calib 真实模型重排验证。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wspb.greater_than import K_GT, REFERENCE_SET, head_str, parse_head
from wspb.greater_than import oracle as gt_oracle
from wspb.greater_than.data import build_greater_than_splits, get_two_digit_tokens
from wspb.greater_than.oracle import GTQueryOracle, GTSplitSetup, SPLIT_SEED
from wspb.greater_than.runner import GreaterThanRunner
from wspb.head_permute import map_heads, permute_heads_within_layer, random_within_layer_perms
from wspb.ioi.methods import _all_heads
from wspb.ioi.model import load_gpt2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_gt_formal  # noqa: E402
import run_gt_formal as gt  # noqa: E402


class SyntheticRunner:
    """仿照 SyntheticOracle，从逐提示向量构造已知效果与忠实度的回放。"""

    n_layers = n_heads = 12

    def __init__(self) -> None:
        self.clean_pd = np.array([0.82, 0.89, 0.75, 0.96])
        self.delta_g = np.array([0.7, 1.2, 0.95, 1.3])
        self.prompts = [SimpleNamespace(token_ids=(0, year)) for year in (15, 21, 27, 52)]
        self.ref_prompts = [SimpleNamespace(token_ids=(0, 1)) for _ in self.prompts]
        self.n_forwards = 0
        self.n_mean_forwards = 0
        self.responses: dict[frozenset, np.ndarray] = {}
        self.cache: dict[frozenset, np.ndarray] = {}

    def run(self, heads, *, use_cache=True) -> np.ndarray:
        head_set = frozenset(heads)
        if use_cache and head_set in self.cache:
            return self.cache[head_set].copy()
        vector = self.responses.get(head_set)
        if vector is None:
            fraction = len(head_set.intersection(REFERENCE_SET)) / K_GT
            vector = self.clean_pd - fraction * self.delta_g
        self.n_forwards += 1
        if head_set and not self.n_mean_forwards:
            self.n_mean_forwards = 1
        if use_cache:
            self.cache[head_set] = vector.copy()
        return vector


class SyntheticProtect:
    def __init__(self) -> None:
        self.chunks = torch.tensor([[0, 10, 20], [0, 30, 40]], dtype=torch.long)
        self.n_passes = 0
        self.calls: list[frozenset] = []
        self.cache: dict[frozenset, float] = {}

    def ce(self, heads) -> float:
        units = frozenset(heads)
        self.calls.append(units)
        if units not in self.cache:
            self.n_passes += 1
            self.cache[units] = 4.0 + len(units) * 0.01
        return self.cache[units]


@pytest.fixture
def setup() -> GTSplitSetup:
    synthetic = GTSplitSetup.__new__(GTSplitSetup)
    synthetic.split = "calib"
    synthetic.protect_range = (0, 256)
    synthetic.runner = SyntheticRunner()
    synthetic.protect_runner = SyntheticProtect()
    return synthetic


@pytest.fixture
def evaluation(setup) -> gt.GTEvaluation:
    return gt.GTEvaluation(setup, setup.reference)


def test_reference_vectors_and_thresholds(setup):
    reference = setup.reference
    assert np.array_equal(reference["pd_empty"], setup.runner.clean_pd)
    assert np.allclose(reference["delta_g"], setup.runner.delta_g)
    assert len(reference["loo"]) == K_GT
    for row in reference["loo"]:
        assert np.allclose(row["delta_vector"], setup.runner.delta_g * (K_GT - 1) / K_GT)
    assert reference["r_star"] == pytest.approx(1)
    assert reference["delta_star"] == pytest.approx(0.9 * setup.runner.delta_g.mean())
    assert reference["dce_g"] == pytest.approx(0.07)
    assert reference["delta_ce_g_positive"] is True
    assert reference["dce_threshold"] == pytest.approx(0.14)
    assert reference["c0"] == pytest.approx(setup.runner.delta_g.mean() / setup.runner.clean_pd.mean())
    assert (reference["prompt_forwards"], reference["mean_forwards"], reference["protect_forwards"]) == (9, 1, 2)


@pytest.mark.parametrize(
    "method,s,seed",
    [
        ("scan_topk", 7, None), ("scan_greedy", 7, None), ("group_split", 7, 0),
        ("group_split", 14, 0), ("group_split", 28, 0), ("layer_prior", 7, 0),
        ("literature", 7, None),
    ],
)
def test_search_methods_stop_and_bill_first_s2c(evaluation, method, s, seed):
    # 合成数据去一相关接近 1，给浮点舍入留一点余量。
    evaluation.r_star = 0.99
    record = gt.run_method(gt._job(method, s, seed), evaluation, part="calib")
    assert record["success"]
    assert set(map(parse_head, record["final_set"])) == set(REFERENCE_SET)
    assert sum(row["pass_s2c"] for row in record["judgments"]) == 1
    assert record["n_protect_queries"] == 1
    assert record["n_prompt_queries"] == record["first_o_query"]
    assert record["total_billed"] == record["first_o_query"] + 1 <= 1000
    assert record["total_billed"] == record["judgments"][-1]["total_billed"]
    assert evaluation.setup.protect_runner.calls[-1] == frozenset(REFERENCE_SET)
    if method == "layer_prior":
        assert record["query_layers"] == [5, 6, 7, 8, 9]
        assert all(0 <= layer < 5 for layer, _ in map(parse_head, record["final_queried_set"]))


def test_budget_can_end_between_prompt_and_protect(evaluation, monkeypatch):
    monkeypatch.setattr(gt, "STEP4_BUDGET", 146)
    record = gt.run_method(gt._job("scan_topk"), evaluation, part="calib")
    assert record["first_o_query"] == record["total_billed"] == 146
    assert record["n_protect_queries"] == 0 and not record["success"]
    assert record["final_judgment"]["budget_exhausted_at_protect"]


@pytest.mark.parametrize("pass_f,protect_bill", [(True, 1), (False, 0)])
def test_search_continues_after_rejected_candidate(evaluation, pass_f, protect_bill):
    setup = evaluation.setup
    runner = setup.runner
    runner.n_layers, runner.n_heads = 1, 3
    first, second = frozenset({(0, 0)}), frozenset({(0, 1)})
    runner.responses[first] = runner.clean_pd - (runner.delta_g if pass_f else runner.delta_g.mean())
    runner.responses[second] = runner.clean_pd - runner.delta_g
    setup.protect_runner.cache[first] = 4.2
    calls_before = len(setup.protect_runner.calls)

    record = gt.run_method(gt._job("scan_greedy"), evaluation, part="calib")

    rejected, accepted = record["judgments"]
    assert rejected["pass_e"] and rejected["pass_f"] is pass_f
    assert rejected["pass_pr"] is (False if pass_f else None)
    assert rejected["total_billed"] == 2 + protect_bill
    assert not rejected["pass_s2c"] and accepted["pass_s2c"]
    assert record["success"] and record["final_set"] == ["0.1"]
    assert record["first_o_query"] == 2 and record["n_prompt_queries"] == 3
    assert record["n_protect_queries"] == 1 + protect_bill
    assert record["total_billed"] == 4 + protect_bill == accepted["total_billed"]
    requested = [heads for heads in setup.protect_runner.calls[calls_before:] if heads]
    assert requested == ([first, second] if pass_f else [second])


def test_random_short_circuit_and_diagnostic_sample(evaluation):
    setup = evaluation.setup
    heads = tuple((0, i) for i in range(K_GT))
    # 效果够大，但逐提示降幅恒定，忠实度失败。
    setup.runner.responses[frozenset(heads)] = setup.runner.clean_pd - 1.05
    random_job = {**gt._job("random"), "heads": list(map(head_str, heads)), "in_protect_sample": False}
    calls_before = len(setup.protect_runner.calls)
    failure = gt.run_method(random_job, evaluation, part="calib")
    assert failure["first_o_query"] == 1
    assert not failure["final_judgment"]["pass_f"]
    assert failure["total_billed"] == 1 and not failure["success"]
    assert len(setup.protect_runner.calls) == calls_before
    sampled = gt.run_method({**random_job, "in_protect_sample": True}, evaluation, part="calib")
    assert sampled["sample_only_delta_ce"] == pytest.approx(0.07)
    assert sampled["n_protect_queries"] == 0 and not sampled["success"]

    passing = gt.run_method(
        {**random_job, "heads": list(map(head_str, REFERENCE_SET)), "in_protect_sample": True},
        evaluation, part="calib",
    )
    assert passing["success"] and passing["total_billed"] == 2
    assert "sample_only_delta_ce" not in passing
    assert passing["final_judgment"]["delta_ce"] == pytest.approx(0.07)


def test_whitebox_repairs_locally_then_verifies(evaluation):
    profile = gt.single_head_profile(evaluation)
    assert len(profile["ranking"]) == 144
    protect_passes = evaluation.setup.protect_runner.n_passes
    record = gt.run_method(gt._job("whitebox_attr"), evaluation, profile, part="calib")
    assert not record["initial"]["pass_s2c"]
    assert record["local_success"] and record["success"]
    assert record["local_prompt_forwards"] == 9
    assert record["profile_prompt_forwards"] == 145
    assert record["local_protect_forwards"] == 1
    assert evaluation.setup.protect_runner.n_passes == protect_passes
    assert len(record["local_steps"]) == 1
    assert record["local_steps"][0]["removed"] == "10.7"
    assert record["local_steps"][0]["added"] == "5.1"
    assert record["n_prompt_queries"] == 1 and record["n_protect_queries"] == 1


def test_permuted_literature_and_compact_pool(evaluation):
    record = gt.run_method(gt._job("literature", seed=0), evaluation, part="calib")
    perms = random_within_layer_perms(12, 12, np.random.default_rng(record["permutation_seed"]))
    real = tuple(map(parse_head, record["final_set"]))
    assert map_heads(real, perms) == frozenset(REFERENCE_SET)
    assert record["delta_ratio"] == pytest.approx(len(set(real).intersection(REFERENCE_SET)) / K_GT)

    oracle = GTQueryOracle(evaluation.setup.runner, s_max=7, perms=perms, layers=gt.LITERATURE_LAYERS)
    all_heads = _all_heads(oracle)
    assert len(all_heads) == 60
    assert oracle.to_real_heads(all_heads) == {
        (layer, head) for layer in range(5, 10) for head in range(12)
    }
    assert oracle.to_real_heads([(0, perms[5][1])]) == {(5, 1)}
    with pytest.raises(ValueError, match="超出暴露"):
        oracle.query([(5, 0)])


@pytest.mark.parametrize("split,start", [("query", 768), ("eval", 512), ("calib", 256)])
def test_split_and_protect_lock_before_loading(split, start, monkeypatch):
    def unexpected_load():
        pytest.fail("锁定份尝试载入模型")

    monkeypatch.setattr(gt_oracle, "load_gpt2", unexpected_load)
    with pytest.raises(PermissionError, match="allow_scored=True"):
        GTSplitSetup(split, (start, start + 256))


@pytest.mark.parametrize("part", ["search", "heldout"])
def test_cli_lock_before_output(part, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gt, "RUN_ROOT", tmp_path / "runs")
    with pytest.raises(SystemExit) as error:
        gt.main(["--part", part])
    assert error.value.code == 2
    assert "--allow-scored" in capsys.readouterr().err
    assert not gt.RUN_ROOT.exists()


@pytest.mark.parametrize("part", ["search", "heldout"])
def test_run_part_lock_before_output(part, tmp_path, monkeypatch):
    monkeypatch.setattr(gt, "RUN_ROOT", tmp_path / "runs")
    with pytest.raises(PermissionError, match="allow_scored=True"):
        gt.run_part(part, (0, 1))
    assert not gt.RUN_ROOT.exists()


def test_split_ranges_and_reduced_calib_schedule_hash():
    assert gt.SPLIT_RANGES == {
        "calib": ("calib", (0, 256)), "search": ("eval", (512, 768)), "heldout": ("query", (768, 1024))
    }
    jobs = gt.build_search_jobs("calib", reduced_calib=True)
    assert len(jobs) == 522
    assert hashlib.sha256(json.dumps(jobs, sort_keys=True).encode("utf-8")).hexdigest() == (
        "c66fd4789af708637d9fb44e06718dca9986e960464e56d765cf19e9fd2d1fe3"
    )


@pytest.mark.parametrize(
    "part,expected_keys",
    [
        ("calib", ["gt_group_split:14:2", "gt_head_permute:2", "gt_layer_prior:7:2", "gt_head_permute:2"]),
        ("search", ["gt_group_split:search:14:2", "gt_head_permute:search:2",
                    "gt_layer_prior:search:7:2", "gt_head_permute:search:2"]),
    ],
)
def test_seed_keys(part, expected_keys, evaluation, monkeypatch):
    keys = []
    sha256_int = gt._sha256_int

    def record_key(key):
        keys.append(key)
        return sha256_int(key)

    monkeypatch.setattr(gt, "_sha256_int", record_key)
    for method, size in [("group_split", 14), ("layer_prior", 7), ("literature", 7)]:
        gt.run_method(gt._job(method, size, 2), evaluation, part=part)
    assert keys == expected_keys


@pytest.mark.parametrize(
    "part,reduced,group_runs,layer_runs,random_runs,protect_sample",
    [("calib", False, 15, 5, 1000, 100), ("calib", True, 9, 3, 500, 100),
     ("search", False, 30, 10, 3000, 200)],
)
def test_schedule_and_shards(part, reduced, group_runs, layer_runs, random_runs, protect_sample):
    jobs = gt.build_search_jobs(part, reduced_calib=reduced)
    assert sum(job["method"] == "group_split" for job in jobs) == group_runs
    assert sum(job["method"] == "layer_prior" for job in jobs) == layer_runs
    assert sum(job["method"] == "literature" for job in jobs) == (6 if part == "calib" else 11)
    assert sum(job["method"] == "random" for job in jobs) == random_runs
    assert sum(job.get("in_protect_sample", False) for job in jobs) == protect_sample
    assert set(job["run_id"] for job in jobs) == {
        job["run_id"] for index in range(4) for job in gt.jobs_for_shard(jobs, part, (index, 4))
    }
    assert sum(len(gt.jobs_for_shard(jobs, part, (index, 4))) for index in range(4)) == len(jobs)


def test_reference_metadata_fingerprints_ordered_token_ids(setup):
    reference = setup.reference
    assert reference["prompts_sha256"] == hashlib.sha256(b"[[0,15],[0,21],[0,27],[0,52]]").hexdigest()
    assert reference["ref_prompts_sha256"] == hashlib.sha256(b"[[0,1],[0,1],[0,1],[0,1]]").hexdigest()
    assert reference["protect_chunks_sha256"] == hashlib.sha256(
        setup.protect_runner.chunks.numpy().tobytes()
    ).hexdigest()
    assert reference["revision"] == gt_oracle.GPT2_REVISION
    assert reference["torch_version"] == torch.__version__
    assert reference["transformers_version"] == gt_oracle.transformers.__version__
    assert reference["numpy_version"] == np.__version__
    assert reference["threads"] == torch.get_num_threads()


@pytest.mark.parametrize(
    "part,mismatch",
    [
        ("search", "protect_chunks_sha256"), ("search", "prompts_sha256"),
        ("search", "ref_prompts_sha256"), ("search", "revision"), ("search", "torch_version"),
        ("search", "transformers_version"), ("search", "numpy_version"), ("search", "threads"),
        ("search", "PD"), ("search", "PD 形状"), ("search", "缺少"), ("heldout", "缺少"),
    ],
)
def test_shard_rejects_bad_reference_before_opening_results(tmp_path, setup, monkeypatch, part, mismatch):
    monkeypatch.setattr(gt, "RUN_ROOT", tmp_path)
    monkeypatch.setattr(gt, "GTSplitSetup", lambda *args, **kwargs: setup)
    job = gt._job("literature")
    monkeypatch.setattr(gt, "build_search_jobs", lambda *args, **kwargs: [job])
    monkeypatch.setattr(gt, "build_heldout_jobs", lambda *args, **kwargs: [job])
    config = {
        "part": part, "reduced_calib": False, "shard_sizes": [1],
        "schedule_sha256": hashlib.sha256(json.dumps([job], sort_keys=True).encode("utf-8")).hexdigest(),
    }
    reference = {**setup.reference, "run_config": config}
    if mismatch == "缺少":
        del reference["protect_chunks_sha256"]
    elif mismatch == "PD":
        reference["pd_empty"] = [setup.runner.clean_pd[0] + 2e-5, *setup.runner.clean_pd[1:]]
    elif mismatch == "PD 形状":
        reference["pd_empty"] = reference["pd_empty"][:1]
    else:
        reference[mismatch] = "不一致"
    directory = tmp_path / part
    directory.mkdir()
    (directory / "reference.json").write_text(json.dumps(reference), encoding="utf-8")
    result = gt._shard_jsonl_path(directory, "results", (0, 1))
    result.write_bytes(b'{"run_id":')
    with pytest.raises(ValueError, match="形状" if mismatch == "PD 形状" else mismatch):
        gt.run_part(part, (0, 1), allow_scored=True)
    assert result.read_bytes() == b'{"run_id":'


def test_old_calib_reference_warns_and_still_checks_clean_pd(setup, capsys):
    old_reference = {"revision": gt_oracle.GPT2_REVISION, "pd_empty": (setup.runner.clean_pd + 9e-6).tolist()}
    gt._verify_shard_reference("calib", setup, old_reference)
    assert "旧参考量，未核对" in capsys.readouterr().out
    assert setup.runner.n_forwards == 1
    old_reference["pd_empty"][0] += 2e-5
    with pytest.raises(ValueError, match="逐提示最大绝对差"):
        gt._verify_shard_reference("calib", setup, old_reference)


@pytest.mark.parametrize("part,dce", [("search", 0.0), ("heldout", -0.01)])
def test_nonpositive_dce_records_reference_and_stops_before_method(tmp_path, setup, monkeypatch, part, dce):
    monkeypatch.setattr(gt, "RUN_ROOT", tmp_path)
    monkeypatch.setattr(gt, "GTSplitSetup", lambda *args, **kwargs: setup)
    monkeypatch.setattr(gt, "build_search_jobs", lambda *args, **kwargs: [gt._job("literature")])
    monkeypatch.setattr(gt, "build_heldout_jobs", lambda *args, **kwargs: [gt._job("literature")])
    setup.protect_runner.cache[frozenset(REFERENCE_SET)] = 4.0 + dce
    with pytest.raises(ValueError, match="前提 ΔCE"):
        gt.run_part(part, (0, 1), allow_scored=True)
    directory = tmp_path / part
    reference = json.loads((directory / "reference.json").read_text(encoding="utf-8"))
    assert reference["delta_ce_g_positive"] is False
    assert reference["dce_g"] == pytest.approx(dce)
    assert not list(directory.glob("results*.jsonl"))
    report = analyze_gt_formal._reference_lines(part, reference, [])
    assert "前提 ΔCE(G) > 0：不成立" in report


def test_heldout_reads_final_real_heads_and_completed_shards(tmp_path, evaluation):
    search = tmp_path / "search"
    search.mkdir()
    (search / "reference.json").write_text(
        json.dumps({"run_config": {"part": "search", "shard_sizes": [2, 2]}}), encoding="utf-8"
    )
    first = search / "results_shard_0_of_2.jsonl"
    second = search / "results_shard_1_of_2.jsonl"
    final = [head_str(head) for head in REFERENCE_SET]
    first.write_text("\n".join(map(json.dumps, [
        {"run_id": "layer_prior_s7_seed2", "method": "layer_prior", "s": 7, "seed": 2,
         "final_set": final, "final_queried_set": ["0.0"], "success": False},
        {"run_id": "single_head_profile", "method": "single_head_profile"},
    ])), encoding="utf-8")
    with pytest.raises(ValueError, match="分片不完整"):
        gt.build_heldout_jobs(search)
    second.write_text("\n".join(map(json.dumps, [
        {"run_id": "random_0000", "method": "random", "s": 7, "final_set": final, "success": True},
        {"run_id": "random_0001", "method": "random", "s": 7, "final_set": ["3.3"], "success": False},
    ])), encoding="utf-8")
    jobs = gt.build_heldout_jobs(search)
    by_id = {job["run_id"]: job for job in jobs}
    assert len(by_id) == 12 and "random_0001" not in by_id
    assert by_id["layer_prior_s7_seed2"]["heads"] == final
    empty = gt.reevaluate(by_id["reference_empty"], evaluation)
    assert empty["delta_ce"] == 0 and empty["pass_pr"] and not empty["pass_s2c"]
    assert gt.reevaluate(by_id["random_0000"], evaluation)["pass_s2c"]
    rows = [{**job, **gt.reevaluate(job, evaluation)} for job in jobs]
    report = analyze_gt_formal._heldout_lines(rows)
    assert "搜索成功的最终头集  1/1" in report and "  random  1/1" in report
    assert "搜索失败的最终头集  1/1" in report and "  layer_prior  1/1" in report
    assert "  G  1/1" in report and "  ∅  0/1" in report
    assert "  G 去一子集  0/7" in report and "  可行性前 7 名  0/1" in report


def test_shard_report_medians_wilson_and_i4_4(tmp_path, evaluation):
    counts = {"prompt_forwards": 0, "mean_forwards": 0, "protect_forwards": 0}
    profile = {**counts, **gt._job("single_head_profile"), **gt.single_head_profile(evaluation)}
    profile["prompt_forwards"] = 145
    whitebox_job = gt._job("whitebox_attr")
    whitebox = {**counts, **whitebox_job, **gt.run_method(whitebox_job, evaluation, profile, part="calib")}
    runs = []
    for seed, success, billed, first_o, protect in [
        (0, True, 10, 8, 1), (1, True, 20, 12, 3), (2, False, 100, 1, 0),
    ]:
        runs.append({**counts, **gt._job("group_split", 7, seed), "success": success,
                     "total_billed": billed, "first_o_query": first_o,
                     "n_prompt_queries": billed - protect, "n_protect_queries": protect})
    samples = []
    for idx in range(4):
        samples.append({
            **counts, **gt._job("random", seed=idx), "success": idx == 0,
            "total_billed": 2 if idx < 2 else 1, "first_o_query": 1 if idx < 3 else None,
            "n_prompt_queries": 1, "n_protect_queries": int(idx < 2),
            "final_judgment": {"pass_o": idx < 3, "pass_e": idx < 3, "pass_f": idx < 2,
                               "delta_ce": 0.07 if idx < 2 else None},
            "in_protect_sample": False, "delta_ratio": idx / 4,
        })
    config = {"part": "calib", "reduced_calib": True, "shard_sizes": [5, 4], "schedule_sha256": "abc"}
    (tmp_path / "reference.json").write_text(
        json.dumps({**evaluation.setup.reference, "run_config": config}), encoding="utf-8"
    )
    for index, rows in enumerate(([profile, whitebox, *runs], samples)):
        path = gt._shard_jsonl_path(tmp_path, "results", (index, 2))
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    reference, rows = gt.read_completed_part(tmp_path, "calib")
    report = analyze_gt_formal.format_report("calib", reference, rows)
    assert report.startswith("run_config  part=calib  减量=是  分片大小=[5, 4]  排程 sha256=abc\n")
    assert "前提 ΔCE(G) > 0：成立" in report
    assert "group_split s=7 | 3 | 2 | 15（10–20） | 13/2 | 20 | 8（3） | 5（2–8）［2］" in report
    assert "O  3/4  75.000%（30.064%–95.441%）" in report
    assert "E&F  2/4  50.000%（15.004%–84.996%）" in report
    assert "S2C  1/4  25.000%（4.559%–69.936%）" in report
    assert "ΔCE 抽样 n=0  无" in report
    assert "保护请求 1  单头剖面提示前向 145" in report
    assert analyze_gt_formal.PREREG_TITLE not in report
    search_report = analyze_gt_formal.format_report("search", reference, rows)
    assert "G1  随机 7 头集合 S2C 通过 1/4（预注册 3000 个）  → 成立" in search_report


def test_resume_partial_jsonl_and_summarize(tmp_path, setup, monkeypatch):
    monkeypatch.setattr(gt, "RUN_ROOT", tmp_path)
    monkeypatch.setattr(gt, "GTSplitSetup", lambda *args, **kwargs: setup)
    all_jobs = gt.build_search_jobs("calib")
    jobs = all_jobs[:3] + [next(row for row in all_jobs if row.get("in_protect_sample"))]
    monkeypatch.setattr(gt, "build_search_jobs", lambda *args, **kwargs: jobs)
    gt.run_part("calib", (0, 2))
    gt.run_part("calib", (1, 2))
    calib = tmp_path / "calib"
    path = calib / "results_shard_0_of_2.jsonl"
    with path.open("rb+") as handle:
        contents = handle.readlines()
        handle.seek(0)
        handle.write(contents[0] + b'{"run_id":')
        handle.truncate()
    gt.run_part("calib", (0, 2))
    reference, rows = gt.read_completed_part(calib, "calib")
    assert rows[0]["ranking"] == json.loads(contents[0])["ranking"]
    report = analyze_gt_formal.format_report("calib", reference, rows)
    assert "单头剖面前 15 名" in report and "ΔCE 抽样 n=1" in report


def test_real_calib_oracle_matches_physically_permuted_model():
    torch.set_num_threads(2)
    model, tokenizer = load_gpt2()

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    data = build_greater_than_splits(encode, tokenizer.bos_token_id, seed=SPLIT_SEED)["calib"]
    prompts, refs = data["prompts"][:8], data["ref_prompts"][:8]
    two_digits = get_two_digit_tokens(encode)
    perms = random_within_layer_perms(12, 12, np.random.default_rng(123))
    original = GreaterThanRunner(model, prompts, refs, two_digit_tokens=two_digits)
    permuted = GreaterThanRunner(
        permute_heads_within_layer(model, perms), prompts, refs, two_digit_tokens=two_digits
    )
    query = GTQueryOracle(original, s_max=K_GT, perms=perms)
    for heads in (map_heads(REFERENCE_SET, perms), ((5, 1), (7, 10), (8, 11))):
        actual = query.query(heads)
        expected = permuted.run(heads)
        assert actual.shape == (8,) and actual.dtype == np.float64
        assert np.max(np.abs(actual - expected)) < 1e-4
    assert query.n_queries == len(query.log) == 2


def _verdict(lines: list[str], key: str) -> str:
    return next(line for line in lines if line.startswith(key)).rsplit("→ ", 1)[1]


def _gt_search_rows(random_pass, s14, s28, lit_pass, prior, extra=1):
    """s14、s28、prior 是成功运行的计费，每组补失败运行到 10 个；随机集 3,000 个。"""
    rows = [{"method": "random", "s": 7, "seed": i, "success": i < random_pass,
             "total_billed": 1, "first_o_query": None} for i in range(3000)]
    for method, s, billed in [("group_split", 14, s14), ("group_split", 28, s28),
                              ("layer_prior", 7, prior)]:
        for seed in range(10):
            ok = seed < len(billed)
            total = billed[seed] if ok else 1000
            rows.append({"method": method, "s": s, "seed": seed, "success": ok,
                         "total_billed": total, "first_o_query": total - extra if ok else None})
    rows += [{"method": "literature", "s": 7, "seed": seed, "success": seed < lit_pass,
              "total_billed": 2, "first_o_query": 1} for seed in range(10)]
    # 原编号那次成功不进 G3。
    rows.append({"method": "literature", "s": 7, "seed": None, "success": True,
                 "total_billed": 2, "first_o_query": 1})
    return rows


@pytest.mark.parametrize("kwargs, expected", [
    (dict(random_pass=3, s14=[60] * 7, s28=[65] * 7, lit_pass=1, prior=[40] * 8),
     dict(G1="成立", G2="成立", G3="成立", G4="成立", G5="成立")),
    # 边界：比值恰为 0.8、差恰为 2 仍成立；13 个成功、4 个随机通过、2 个重排成功是部分成立。
    (dict(random_pass=4, s14=[65] * 7, s28=[65] * 6, lit_pass=2, prior=[52] * 8, extra=2),
     dict(G1="部分成立", G2="部分成立", G3="部分成立", G4="成立", G5="成立")),
    (dict(random_pass=30, s14=[151] * 7, s28=[151] * 7, lit_pass=3, prior=[151] * 8, extra=3),
     dict(G1="部分成立", G2="部分成立", G3="部分成立", G4="部分成立", G5="部分成立")),
    (dict(random_pass=31, s14=[401] * 7, s28=[401] * 7, lit_pass=4, prior=[402] * 8, extra=20),
     dict(G1="不成立", G2="不成立", G3="不成立", G4="不成立", G5="不成立")),
    # 中位 150.5 落在 (150, 400]；s=14 无成功时 G4 未定；layer_prior 不足 8 个时先判不成立。
    (dict(random_pass=0, s14=[150] * 7, s28=[151] * 7, lit_pass=0, prior=[40] * 8),
     dict(G2="部分成立", G4="成立")),
    (dict(random_pass=0, s14=[], s28=[65] * 10, lit_pass=0, prior=[40] * 8),
     dict(G2="部分成立", G4="未定")),
    (dict(random_pass=0, s14=[], s28=[65] * 7, lit_pass=0, prior=[40] * 7),
     dict(G2="不成立", G4="不成立")),
])
def test_search_verdicts_follow_prereg_thresholds(kwargs, expected):
    lines = analyze_gt_formal._search_verdicts({"c0": 1.69, "dce_g": 0.0369}, _gt_search_rows(**kwargs))
    assert _verdict(lines, "G0") == "成立"
    assert {key: _verdict(lines, key) for key in expected} == expected


def test_search_verdicts_withheld_when_g0_fails():
    rows = _gt_search_rows(0, [60] * 7, [65] * 7, 0, [40] * 8)
    for reference in ({"c0": 0.29, "dce_g": 0.04}, {"c0": 1.7, "dce_g": 0.0}):
        lines = analyze_gt_formal._search_verdicts(reference, rows)
        assert _verdict(lines, "G0") == "不成立"
        assert lines[-1] == "G0 不成立：G1–G5 不判定，只报上面的描述。"
        assert not any(line.startswith("G1") for line in lines)


def test_heldout_verdict_counts_only_listed_search_successes():
    g = sorted(analyze_gt_formal.G_REAL)
    swap = [head for head in g if head != "5.1"] + ["10.7"]
    rows = [
        {"method": "group_split", "seed": 0, "search_success": True, "heads": g, "pass_s2c": True},
        {"method": "layer_prior", "seed": 0, "search_success": True, "heads": swap, "pass_s2c": True},
        {"method": "whitebox_attr", "seed": None, "search_success": True, "heads": swap, "pass_s2c": False},
        {"method": "literature", "seed": None, "search_success": True, "heads": g, "pass_s2c": True},
        # 下面这些不进 G6 的分母：重排 literature、随机集、搜索失败、参照组。
        {"method": "literature", "seed": 3, "search_success": True, "heads": swap, "pass_s2c": False},
        {"method": "random", "seed": 1, "search_success": True, "heads": swap, "pass_s2c": False},
        {"method": "group_split", "seed": 1, "search_success": False, "heads": swap, "pass_s2c": False},
        {"method": "reference", "heads": g, "pass_s2c": True},
    ]
    ok = {"c0": 1.7, "dce_g": 0.04}
    lines = analyze_gt_formal._heldout_verdicts(rows, ok)
    assert "G6  搜索成功的最终头集在 query 份 S2C 通过 3/4（75.0%）  → 部分成立" in lines
    assert "    其中 最终头集 = G：2/2；≠ G：1/2" in lines
    rows[2]["pass_s2c"] = True
    assert _verdict(analyze_gt_formal._heldout_verdicts(rows, ok), "G6") == "成立"
    rows[1]["pass_s2c"] = rows[2]["pass_s2c"] = False
    assert _verdict(analyze_gt_formal._heldout_verdicts(rows, ok), "G6") == "部分成立"
    rows[0]["pass_s2c"] = False
    assert _verdict(analyze_gt_formal._heldout_verdicts(rows, ok), "G6") == "不成立"
    assert _verdict(analyze_gt_formal._heldout_verdicts([], ok), "G6") == "未定"
    lines = analyze_gt_formal._heldout_verdicts(rows, {"c0": 1.7, "dce_g": 0.0})
    assert lines[-1] == "G0 不成立：G6 不判定，只报上面的描述。"
    assert analyze_gt_formal._heldout_verdicts(rows, None)[2].startswith("G0（search 份）  缺 search 份参考量")
