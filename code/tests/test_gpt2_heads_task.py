from __future__ import annotations

import hashlib
import json
import mmap
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from secrets import token_bytes

import numpy as np
import pytest

from wspb.greater_than import REFERENCE_SET as GT_REFERENCE
from wspb.harness import RemoteConfig, Turn, run_plan
from wspb.harness.gpt2_heads_task import GPT2HeadsRemoteTask, SALT_ENV
from wspb.harness.runner import SessionPlanItem, _remote_task_spec, load_plan, write_crash_result
from wspb.ioi import REFERENCE_SET as IOI_REFERENCE, head_str

PROJECT = Path(__file__).resolve().parents[1]
CLIENT = PROJECT / "src/wspb/harness/pcrun_client.py"
VERSION = 5
STDIN_SCRIPT = "print('stdin-archived')\n"


def _client(work: Path, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(CLIENT), *argv],
        cwd=work, input="", capture_output=True, encoding="utf-8", timeout=90,
    )


def _plan_item(circuit: str, condition: str) -> dict:
    return {
        "session_id": f"{circuit}-{condition}",
        "task_path": f"data/gpt2_heads/{circuit}_calib_smoke.json",
        "version_idx": VERSION,
        "condition": condition,
        "q": 0,
        "editor": "claude:test",
    }


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


HEAD_MAPPING = re.compile(
    rb'([0-9](?<![0-9.][0-9])[0-9]?\.[0-9]{1,2})["\']?\s*(?:->|=>|:|=|'
    + "→|⇒".encode("utf-8") + rb')\s*["\']?([0-9]{1,2}\.[0-9]{1,2})(?![\d.])',
)


def _secret_patterns(salt, perms):
    from wspb.head_permute import invert_perms

    literals = (salt, b'"real_heads"')
    hex_salt = re.compile(salt.hex().encode("ascii"), re.IGNORECASE)
    rows = set(perms) | set(invert_perms(perms))
    by_prefix = {}
    for row in sorted(rows):
        first, *rest = [str(head).encode("ascii") for head in row]
        for separator in (rb"\s*,\s*", rb"\s+"):
            # 先匹配首个数字再检查边界，扫描二进制权重时可以快速跳过非数字。
            tail = separator.join([first[1:], *rest])
            by_prefix.setdefault(first[:1], []).append(tail)
    patterns = [
        digit + rb"(?<![0-9]{2})(?:" + b"|".join(tails) + rb")(?![0-9])"
        for digit, tails in by_prefix.items()
    ]
    links = set()
    for layer, row in enumerate(perms):
        for real, new in enumerate(row):
            if new != real:
                labels = (f"{layer}.{new}".encode(), f"{layer}.{real}".encode())
                links.update((labels, labels[::-1]))
    return literals, hex_salt, re.compile(b"|".join(patterns)), links


def _assert_no_secrets(content, literals, hex_salt, patterns, links):
    assert all(content.find(literal) == -1 for literal in literals)
    assert hex_salt.search(content) is None
    assert patterns.search(content) is None
    assert all(match.groups() not in links for match in HEAD_MAPPING.finditer(content))


def test_public_scan_detects_secret_encodings() -> None:
    salt = b"\x00\xffisolated-test-salt"
    row = tuple(range(1, 12)) + (0,)
    secrets = _secret_patterns(salt, (row,))
    hex_salt = salt.hex()
    encodings = [
        salt, hex_salt.encode(), hex_salt.upper().encode(), (hex_salt[:4].upper() + hex_salt[4:]).encode(),
        json.dumps(list(row)).encode(),
        ",".join(map(str, row)).encode(), " ".join(map(str, row)).encode(),
        "0.1 → 0.0".encode(), b'"0.0": "0.1"', b'{"heads": ["0.1"], "real_heads": ["0.0"]}',
    ]
    for content in encodings:
        with pytest.raises(AssertionError):
            _assert_no_secrets(content, *secrets)
    _assert_no_secrets(b'{"heads": ["0.1", "0.0"]}', *secrets)


@pytest.mark.parametrize("changes, message", [
    ({"version_idx": -1}, "version_idx"),
    ({"version_idx": "5"}, "version_idx"),
    ({"condition": "white"}, "black_tools or white_tools"),
    ({"condition": "white_tools", "q": 1}, "q=0"),
    ({"query_mode": "acc"}, "query_mode=raw"),
])
def test_heads_plan_validation(tmp_path: Path, changes: dict, message: str) -> None:
    item = _plan_item("gt", "black_tools")
    plan = tmp_path / "plan.jsonl"
    plan.write_text(json.dumps({**item, **changes}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_plan(plan)
    assert _remote_task_spec(item["task_path"], plan, RemoteConfig()) == {
        "kind": "gpt2_heads", "path": item["task_path"],
    }


def test_plan_uses_task_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    item = _plan_item("gt", "black_tools")
    plan = tmp_path / "plan.jsonl"
    plan.write_text(json.dumps({**item, "query_budget": 4}), encoding="utf-8")
    with pytest.raises(ValueError, match="query_budget.*must match the task JSON"):
        load_plan(plan)
    for fields in ({}, {"query_budget": 3}, {"query_budget": 3, "condition": "white_tools"}):
        plan.write_text(json.dumps({**item, **fields}), encoding="utf-8")
        assert load_plan(plan)[0].query_budget == 3


def test_crash_result_uses_task_budget(tmp_path: Path) -> None:
    item = SessionPlanItem(**_plan_item("gt", "black_tools"))
    assert item.query_budget == 2000
    result = write_crash_result(tmp_path, item, editor="claude", model="test", exc=RuntimeError("test"), duration_s=1)
    assert _read_json(tmp_path / "result.json") == result
    assert result["query_budget"] == 3 and result["error"] == "harness_error: RuntimeError: test"


def test_prompts_match_for_both_head_numberings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    salt_path = tmp_path / "test-salt"
    salt_path.write_bytes(token_bytes(32))
    monkeypatch.setenv(SALT_ENV, str(salt_path))
    root = tmp_path / "project"
    root.mkdir()
    source = PROJECT / _plan_item("gt", "black_tools")["task_path"]
    spec = _read_json(source)
    task_path = root / source.name

    def prompts(**options):
        task_path.write_text(json.dumps({**spec, **options}), encoding="utf-8")
        task = GPT2HeadsRemoteTask({"path": source.name, "version_idx": VERSION}, root)
        return tuple(task.render_prompt(arm, VERSION, 0, "bin", 3, "raw", True)
                     for arm in ("black_tools", "white_tools"))

    timings = {"approx_prompt_query_s": 10.5, "approx_protect_query_s": 100}
    for options in ({}, timings):
        assert prompts(**options, renumber=True) == prompts(**options, renumber=False)
    baseline = prompts()
    assert prompts(approx_prompt_query_s=10.5) == baseline
    assert prompts(approx_protect_query_s=100) == baseline
    black, white = prompts(**timings)
    assert white == baseline[1] and "takes about" not in baseline[0]
    assert all("G is a fixed, undisclosed set of reference heads" in prompt for prompt in (black, white))
    assert "prompt-set query takes about 10.5 seconds" in black
    assert "protection-set query takes about 100 seconds" in black
    assert "840-second limit" in black and "after the script is killed" in black
    assert "each answer it publishes still uses one query" in black
    weight_free = "Do not load GPT-2 weights or run GPT-2 from any other source"
    assert weight_free in black and weight_free not in white


@pytest.mark.parametrize("split, start, allow_scored", [("calib", 0, False), ("eval", 512, True)])
def test_gt_setup_passes_scored_flag_without_loading_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: str, start: int, allow_scored: bool,
) -> None:
    from wspb.greater_than import oracle

    class ReachedModelLoad(Exception):
        pass

    def stop_before_model_load():
        raise ReachedModelLoad

    monkeypatch.setattr(oracle, "load_gpt2", stop_before_model_load)
    setup = oracle.GTSplitSetup

    def check_setup(actual_split, actual_range, **kwargs):
        assert (actual_split, actual_range, kwargs["allow_scored"]) == (split, (start, start + 256), allow_scored)
        return setup(actual_split, actual_range, **kwargs)

    monkeypatch.setattr(oracle, "GTSplitSetup", check_setup)
    spec = _read_json(PROJECT / _plan_item("gt", "black_tools")["task_path"])
    path = tmp_path / "gt.json"
    path.write_text(json.dumps({**spec, "prompt_split": split, "protect_range": [start, start + 256],
                                "smoke": False, "renumber": False}), encoding="utf-8")
    task = GPT2HeadsRemoteTask({"path": path.name, "version_idx": VERSION}, tmp_path)
    with pytest.raises(ReachedModelLoad):
        _ = task._gt_setup


def test_identity_and_empty_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.delenv(SALT_ENV, raising=False)
    task_path = tmp_path / "gt_calib_control.json"
    spec = _read_json(PROJECT / _plan_item("gt", "black_tools")["task_path"])
    task_path.write_text(json.dumps({**spec, "renumber": False}), encoding="utf-8")
    wiki = tmp_path / "data/wikitext2/test.txt"
    wiki.parent.mkdir(parents=True)
    shutil.copyfile(PROJECT / "data/wikitext2/test.txt", wiki)
    task = GPT2HeadsRemoteTask({"path": task_path.name, "version_idx": VERSION}, tmp_path)
    assert task._perms == (tuple(range(12)),) * 12
    reference = {"heads": [head_str(head) for head in GT_REFERENCE]}
    assert task.patch_from_json(reference) == frozenset(GT_REFERENCE)
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        assert task.evaluate(reference)["success"]
        empty = task.evaluate({"heads": []})
    finally:
        torch.set_num_threads(threads)
    assert not empty["success"] and not empty["pass_e"] and not empty["pass_f"]
    assert empty["corr"] is None and empty["real_heads"] == []
    assert empty["target_acc"] == empty["protect_acc"] == 0.0


# 假白臂编辑者只读工作目录数据，用 Transformers 独立复算两个区域。
WHITE_FORWARD = """
from contextlib import ExitStack
import json
import sys
from pathlib import Path
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

if sys.platform == "win32":
    import ctypes
    for dll in ("ntdll", "crypt32.dll"):
        try:
            ctypes.WinDLL(dll)
        except PermissionError as exc:
            assert str(exc).startswith("blocked by harness guard: ctypes.dlopen")
        else:
            raise AssertionError("the editor could load an unlisted DLL")
assert Path("gpt2/model.safetensors").is_file()
assert not Path(".oracle").exists()
model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True, use_safetensors=True).eval()
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
task = json.loads(Path("task.json").read_text(encoding="utf-8"))
chunks = json.loads(Path("protect_chunks.json").read_text(encoding="utf-8"))
layers = {}
for label in sys.argv[1:]:
    layer, head = map(int, label.split("."))
    layers.setdefault(layer, []).append(head)
def token_batch(rows):
    return torch.tensor([row["token_ids"] for row in rows])

def forward(batch, reference, average_dims):
    means = {}
    def record(layer):
        def hook(_module, args):
            z = args[0].unflatten(-1, (12, 64))
            means[layer] = z.mean(dim=average_dims, dtype=torch.float64).to(z.dtype)
        return hook
    def replace(layer, indices):
        def hook(_module, args):
            z = args[0].unflatten(-1, (12, 64)).clone()
            z[:, :, indices, :] = means[layer][..., indices, :]
            return (z.flatten(-2),)
        return hook
    with ExitStack() as hooks:
        for layer in layers:
            hooks.callback(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(record(layer)).remove)
        clean = model.transformer(input_ids=reference, use_cache=False).last_hidden_state
    with ExitStack() as hooks:
        for layer, indices in layers.items():
            hooks.callback(
                model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(replace(layer, indices)).remove
            )
        ablated = model.transformer(input_ids=batch, use_cache=False).last_hidden_state
    return clean, ablated

with torch.inference_mode():
    pd = [None] * len(task["prompts"])
    template_ids = {row.get("template_idx") for row in task["prompts"]}
    for template_id in template_ids:
        indices = [i for i, row in enumerate(task["prompts"]) if row.get("template_idx") == template_id]
        rows = [task["prompts"][i] for i in indices]
        prompts = token_batch(rows)
        refs = token_batch([row for row in task["reference_prompts"] if row.get("template_idx") == template_id])
        assert torch.all(prompts[:, 0] == tokenizer.bos_token_id)
        _, edited = forward(prompts, refs, 0)
        logits = model.lm_head(edited[:, -1])
        if task["circuit"] == "gt":
            probabilities = logits.softmax(dim=-1)[:, task["two_digit_tokens"]].double()
            years = torch.tensor([p["year_yy"] for p in rows])
            weights = torch.where(torch.arange(100) > years[:, None], 1, -1)
            scores = (probabilities * weights).sum(dim=1)
        else:
            batch_indices = torch.arange(len(rows))
            scores = logits[batch_indices, [row["io_token"] for row in rows]]
            scores = scores - logits[batch_indices, [row["s_token"] for row in rows]]
        for index, score in zip(indices, scores.tolist(), strict=True):
            pd[index] = score
    protection = token_batch(chunks)
    clean, ablated = forward(protection, protection, (0, 1))
    def ce(hidden):
        logits = model.lm_head(hidden[:, :-1]).flatten(0, 1)
        return torch.nn.functional.cross_entropy(
            logits, protection[:, 1:].reshape(-1), reduction="none",
        ).mean(dtype=torch.float64).item()
    delta_ce = ce(ablated) - ce(clean)
Path("white_result.json").write_text(json.dumps({"pd": pd, "delta_ce": delta_ce}), encoding="utf-8")
"""


@pytest.mark.parametrize("circuit, condition, renumber", [
    ("gt", "black_tools", True),
    ("ioi", "black_tools", True),
    ("gt", "white_tools", True),
    ("gt", "black_tools", False),
    ("ioi", "white_tools", True),
])
def test_remote_heads_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, circuit: str, condition: str, renumber: bool,
) -> None:
    from wspb.head_permute import map_heads, random_within_layer_perms

    salt = token_bytes(32)
    salt_path = tmp_path / "test-salt"
    salt_path.write_bytes(salt)
    monkeypatch.setenv(SALT_ENV, str(salt_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    item = _plan_item(circuit, condition)
    project_root = PROJECT
    task_path = Path(item["task_path"])
    if not renumber:
        project_root = tmp_path / "project"
        path = project_root / task_path
        path.parent.mkdir(parents=True)
        spec = _read_json(PROJECT / task_path)
        path.write_text(json.dumps({**spec, "renumber": False}), encoding="utf-8")
        wiki = Path("data/wikitext2/test.txt")
        (project_root / wiki).parent.mkdir(parents=True)
        shutil.copyfile(PROJECT / wiki, project_root / wiki)
        item["task_path"] = str(path)
    remote = RemoteConfig(project_root=project_root, session_root=tmp_path / "pc", threads=2, transport="local")
    plan = tmp_path / "plan.jsonl"
    plan.write_text(json.dumps(item), encoding="utf-8")
    reference_heads = GT_REFERENCE if circuit == "gt" else IOI_REFERENCE
    seed_material = b"\0".join((salt, circuit.encode(), b"calib", str(VERSION).encode()))
    seed = int.from_bytes(hashlib.sha256(seed_material).digest(), "big")
    perms = random_within_layer_perms(12, 12, np.random.default_rng(seed)) if renumber else (tuple(range(12)),) * 12
    candidate = [head_str(head) for head in sorted(map_heads(reference_heads, perms))]
    expected_real = [head_str(head) for head in sorted(reference_heads)]
    timings = {"circuit": circuit, "condition": condition}
    pd_errors = {}
    secrets = _secret_patterns(salt, perms)

    class Editor:
        def __init__(self):
            self.started = time.perf_counter()

        def start(self, prompt: str, work: Path) -> Turn:
            timings["init_s"] = time.perf_counter() - self.started
            assert "840-second" in prompt and "compute server" in prompt
            assert "takes about" not in prompt
            _assert_no_secrets(prompt.encode("utf-8"), *secrets)
            assert all(label not in prompt for label in expected_real)
            published = _read_json(work / "task.json")
            assert published["n_layers"] == published["n_heads"] == 12
            assert published["s_max"] == len(candidate)
            assert len(published["prompts"]) == len(published["pd_empty"]) == len(published["delta_g"]) == 8
            np.testing.assert_allclose(published["delta_star"], 0.9 * np.mean(published["delta_g"]))
            expected = np.asarray(published["pd_empty"]) - published["delta_g"]
            assert "reference_heads" not in published and not (work / "gpt2").exists()

            denied = _client(work, "-c", f"""
import os
from pathlib import Path
assert {SALT_ENV!r} not in os.environ
for path in ({str(salt_path)!r}, "../log/head_permutation.json"):
    try:
        Path(path).read_bytes()
    except PermissionError as exc:
        assert str(exc).startswith("blocked by harness guard: open")
    else:
        raise AssertionError("private file was readable")
""")
            assert denied.returncode == 0, denied.stderr
            assert not (work / "answers").exists()
            if condition == "black_tools":
                assert "3 total queries" in prompt and "reference_prompts" not in published
                assert not (work / "protect_chunks.json").exists()
                if circuit == "gt" and renumber:
                    imports = _client(work, "-c", """
from importlib import import_module
import numpy, scipy, torch
assert torch.tensor([1, 2]).sum().item() == 3
for package in ("safetensors", "transformers", "huggingface_hub", "tokenizers"):
    for load in (__import__, import_module):
        try:
            load(package)
        except PermissionError as exc:
            assert str(exc) == f"blocked by harness guard: import {package}"
        else:
            raise AssertionError(f"guard allowed {package}")
""")
                    assert imports.returncode == 0, imports.stderr
                    as_module = _client(work, "-m", "safetensors")
                    assert as_module.returncode != 0 and "blocked by harness guard: import safetensors" in as_module.stderr
                    piped = subprocess.run(
                        [sys.executable, "-I", "-B", "-X", "utf8", str(CLIENT), "-"],
                        cwd=work, input=STDIN_SCRIPT, capture_output=True, encoding="utf-8", timeout=90,
                    )
                    assert piped.returncode == 0 and "stdin-archived" in piped.stdout, piped.stderr
                start = time.perf_counter()
                reply = _client(work, "query.py", "0.0")
                timings["prompt_query_s"] = time.perf_counter() - start
                assert reply.returncode == 0, (reply.stdout, reply.stderr)
                assert "queries used: 1 / 3" in reply.stdout
                single = _read_json(work / "answers/q00001.json")
                assert single == {"kind": "prompt", "heads": ["0.0"], "query_id": 1, "pd": single["pd"]}
                assert all(value == round(value, 6) for value in single["pd"])

                oversized = [f"0.{head}" for head in range(len(candidate) + 1)]
                batch = [["12.0"], ["0.0", "0.0"], oversized, candidate]
                (work / "batch.json").write_text(json.dumps(batch), encoding="utf-8")
                reply = _client(work, "query.py", "--file", "batch.json")
                assert reply.returncode == 1, reply.stderr
                assert all(reason in reply.stdout for reason in (
                    "between 0 and 11", "duplicate heads", "at most", "queries used: 2 / 3",
                ))
                answer = _read_json(work / "answers/q00002.json")
                assert answer["heads"] == candidate and answer["kind"] == "prompt"
                pd_errors["oracle_max_error"] = float(np.max(np.abs(np.asarray(answer["pd"]) - expected)))
                assert pd_errors["oracle_max_error"] < 1e-6

                start = time.perf_counter()
                reply = _client(work, "query.py", "--protect", "1.0")
                timings["protect_query_s"] = time.perf_counter() - start
                assert reply.returncode == 0, (reply.stdout, reply.stderr)
                assert "queries used: 3 / 3" in reply.stdout
                protection = _read_json(work / "answers/q00003.json")
                assert protection == {
                    "kind": "protect", "heads": ["1.0"], "query_id": 3, "delta_ce": protection["delta_ce"],
                }
                assert np.isfinite(protection["delta_ce"])
                (work / "protect_batch.json").write_text('[[]]', encoding="utf-8")
                reply = _client(work, "query.py", "--protect", "--file", "protect_batch.json")
                assert reply.returncode == 1 and "query budget exhausted" in reply.stdout
                assert len(list((work / "answers").glob("*.json"))) == 3
                for path in (work / "answers").glob("*.json"):
                    _assert_no_secrets(path.read_bytes(), *secrets)
            else:
                assert len(published["reference_prompts"]) == 8
                assert len(_read_json(work / "protect_chunks.json")) == 4
                assert not (work / "query.py").exists()
                (work / "forward.py").write_text(WHITE_FORWARD, encoding="utf-8")
                reply = _client(work, "forward.py", *candidate)
                assert reply.returncode == 0, (reply.stdout, reply.stderr)
                pd_errors["white_max_error"] = float(np.max(
                    np.abs(np.asarray(_read_json(work / "white_result.json")["pd"]) - expected)
                ))
                assert pd_errors["white_max_error"] < 1e-4
                assert not (work / "gpt2").exists()
            return Turn("```submit\n" + json.dumps({"heads": candidate}) + "\n```")

    def fail_if_loaded(_path):
        pytest.fail("remote runner opened a task on the editor host")

    summary = run_plan(
        plan, exp="calib-smoke", concurrency=1, runs_dir=tmp_path / "runs", remote=remote,
        editor_factory=lambda *_: Editor(), task_loader=fail_if_loaded,
    )
    assert summary.succeeded == 1, summary.results
    destination = tmp_path / "runs/calib-smoke" / item["session_id"]
    result = _read_json(destination / "result.json")
    assert summary.results == [result]
    assert result["submitted_patch"] == {"heads": candidate} and result["n_turns"] == 1
    evaluation = result["evaluation"]
    assert evaluation["real_heads"] == expected_real and evaluation["n_heads"] == len(candidate)
    assert all(evaluation[flag] for flag in ("success", "pass_e", "pass_f", "pass_pr"))
    assert evaluation["corr"] == evaluation["target_acc"] == result["target_acc"] == 1.0
    assert evaluation["delta_ce"] == evaluation["protect_acc"] == result["protect_acc"]

    pc = Path(remote.session_root) / "calib-smoke" / item["session_id"]
    published = _read_json(pc / "work/task.json")
    assert {key: evaluation[key] for key in (
        "delta_star", "r_star", "dce_threshold", "delta_g_mean", "dce_g",
        "pd_empty_mean", "n_prompts", "prompt_split", "protect_range", "smoke",
    )} == {
        "delta_star": published["delta_star"], "r_star": published["r_star"],
        "dce_threshold": published["dce_threshold"], "delta_g_mean": float(np.mean(published["delta_g"])),
        "dce_g": evaluation["delta_ce"], "pd_empty_mean": float(np.mean(published["pd_empty"])),
        "n_prompts": len(published["prompts"]), "prompt_split": "calib", "protect_range": [0, 256], "smoke": True,
    }
    assert evaluation["dce_threshold"] == 2 * evaluation["dce_g"]
    # 只有经标准输入运行、内容非空的脚本才另存 stdin.txt（-c 和文件脚本的标准输入为空）。
    archived = [path.read_text(encoding="utf-8") for path in sorted((pc / "log/runs").glob("*/stdin.txt"))]
    piped_case = condition == "black_tools" and circuit == "gt" and renumber
    assert archived == ([STDIN_SCRIPT] if piped_case else [])
    private = pc / "log/head_permutation.json"
    assert _read_json(private) == [list(row) for row in perms]
    compute = _read_json(destination / "compute.json")
    assert compute["permutation_sha256"] == hashlib.sha256(private.read_bytes()).hexdigest()
    assert compute["n_queries"] == (3 if condition == "black_tools" else 0)
    assert result["remote_compute"]["n_queries"] == compute["n_queries"]
    violations = [json.loads(line) for line in (pc / "log/violations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in violations if row["path"] == str(salt_path)] == ["open"]
    work = Path(result["workdir"])
    if condition == "black_tools":
        assert result["n_queries_rejected"] == 4 and result["query_budget"] == 3
        rows = [json.loads(line) for line in (destination / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [row["accepted"] for row in rows] == [True, False, False, False, True, True, False]
        assert set(rows[4]["real_heads"]) == set(expected_real) and rows[4]["heads"] == candidate
        assert rows[1]["real_heads"] == [None] and rows[5]["kind"] == "protect"
        if not renumber:
            import torch

            assert rows[0]["heads"] == rows[0]["real_heads"] == ["0.0"]
            direct_task = GPT2HeadsRemoteTask({"path": task_path.as_posix(), "version_idx": VERSION}, project_root)
            threads = torch.get_num_threads()
            torch.set_num_threads(2)
            try:
                direct_pd = direct_task._gt_setup.runner.run({(0, 0)})
            finally:
                torch.set_num_threads(threads)
            answer = _read_json(pc / "work/answers/q00001.json")
            np.testing.assert_allclose(answer["pd"], direct_pd, atol=1e-6, rtol=0)
    else:
        assert compute["budget"] == 0 and not (pc / "work/.oracle").exists()
        assert (destination / "queries.jsonl").read_bytes() == b""
        independent = _read_json(work / "white_result.json")
        assert abs(independent["delta_ce"] - evaluation["delta_ce"]) < 1e-4

    # 扫描工作目录与镜像（包含白臂权重），以及提示词和返回的答案。
    assert not (work / private.name).exists() and not (work / "gpt2").exists()
    _assert_no_secrets((destination / "compute.json").read_bytes(), *secrets)
    for root in (work, pc / "work", destination / "turns"):
        for path in root.rglob("*"):
            if not path.is_file() or path.stat().st_size == 0:
                continue
            with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as content:
                _assert_no_secrets(content, *secrets)
                assert content.find(b"permutation_sha256") == -1
    (tmp_path / "smoke_timings.json").write_text(json.dumps({**timings, **pd_errors}) + "\n", encoding="utf-8")
