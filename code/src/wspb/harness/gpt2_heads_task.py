"""远程 GPT-2 small 注意力头任务、秘编号及 S2C 评测。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import threading
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wspb.greater_than import K_GT
from wspb.harness.gpt2_heads_prompts import (
    CIRCUIT_NAMES, PD_DEFINITIONS, PROMPT_MEANS, PROTECT_MEANS, render_heads_prompt,
)
from wspb.harness.query_oracle import HEAD_QUERY_CLIENT
from wspb.harness.remote import checked_path, write_json
from wspb.ioi import GPT2_REPO, GPT2_REVISION, K, head_str, parse_head

if TYPE_CHECKING:
    from transformers import GPT2TokenizerFast

    from wspb.greater_than.oracle import GTSplitSetup
    from wspb.greater_than.runner import GreaterThanRunner
    from wspb.ioi.model import IOIRunner
    from wspb.ioi.protect import ProtectRunner

N_LAYERS = N_HEADS = 12
HEAD_LABEL = re.compile(r"[0-9]{1,2}\.[0-9]{1,2}")
SALT_ENV = "WSPB_GPT2_HEADS_SALT"
SMOKE_N_PROMPTS = 8
SMOKE_N_CHUNKS = 4

Head = tuple[int, int]


@dataclass(frozen=True)
class _Reference:
    pd_empty: np.ndarray
    delta_g: np.ndarray
    delta_star: float
    r_star: float
    dce_g: float

    @property
    def delta_g_mean(self) -> float:
        return float(self.delta_g.mean())

    @property
    def dce_threshold(self) -> float:
        from wspb.ioi.criterion import PROTECT_RATIO_MAX

        return PROTECT_RATIO_MAX * self.dce_g


class GPT2HeadsRemoteTask:
    def __init__(self, config: dict, project_root: Path) -> None:
        path = checked_path(project_root, config["path"])
        spec = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(spec, dict) or spec.get("kind") != "gpt2_heads":
            raise ValueError("expected a task JSON with kind=gpt2_heads")
        self._task_id = path.stem
        self._circuit = spec.get("circuit")
        if self._circuit not in ("gt", "ioi"):
            raise ValueError("circuit must be gt or ioi")
        self._split = spec.get("prompt_split")
        splits = ("calib", "query", "eval") if self._circuit == "gt" else ("calib", "eval")
        if self._split not in splits:
            raise ValueError(f"prompt_split must be one of {splits} for {self._circuit}")
        bounds = spec.get("protect_range")
        if (
            not isinstance(bounds, list) or len(bounds) != 2
            or any(type(index) is not int for index in bounds)
            or bounds[0] < 0 or bounds[1] - bounds[0] != 256
        ):
            raise ValueError("protect_range must be [start, stop) spanning 256 chunks")
        self._protect_range = tuple(bounds)
        self._s_max = K_GT if self._circuit == "gt" else K
        if type(spec.get("s_max")) is not int or spec["s_max"] != self._s_max:
            raise ValueError(f"s_max must be {self._s_max} for {self._circuit}")
        self.query_budget = spec.get("query_budget")
        if type(self.query_budget) is not int or self.query_budget < 1:
            raise ValueError("query_budget must be a positive integer in the task JSON")
        self._query_timings = {}
        for name in ("approx_prompt_query_s", "approx_protect_query_s"):
            if name in spec:
                seconds = spec[name]
                if type(seconds) not in (int, float) or seconds <= 0 or not math.isfinite(seconds):
                    raise ValueError(f"{name} must be a positive finite number of seconds")
                self._query_timings[name] = seconds
        self._renumber = spec.get("renumber")
        self._smoke = spec.get("smoke", False)
        if type(self._renumber) is not bool or type(self._smoke) is not bool:
            raise ValueError("renumber and smoke must be booleans")
        if self._smoke and self._split != "calib":
            raise ValueError("smoke is only available for calib")
        self._version = config["version_idx"]
        if type(self._version) is not int or self._version < 0:
            raise ValueError("version_idx must be a non-negative integer")
        self._wiki_path = checked_path(project_root, "data/wikitext2/test.txt")
        self._forward_lock = threading.Lock()
        self._seed = None
        if self._renumber:
            salt = self._read_salt(project_root, config.get("session_root"))
            fields = (salt, self._circuit.encode(), self._split.encode(), str(self._version).encode())
            self._seed = int.from_bytes(hashlib.sha256(b"\0".join(fields)).digest(), "big")

    @staticmethod
    def _read_salt(project_root: Path, session_root: Path | None) -> bytes:
        name = os.environ.get(SALT_ENV)
        if not name:
            raise ValueError(f"configure {SALT_ENV} on the PC worker")
        try:
            path = Path(name).resolve(strict=True)
            roots = [project_root, Path(sys.prefix), Path(sys.base_prefix)]
            if session_root is not None:
                roots.append(session_root)
            if any(path.is_relative_to(root.resolve()) for root in roots):
                raise ValueError(f"{SALT_ENV} must point outside the project, session and Python directories")
            salt = path.read_bytes()
        except OSError:
            raise ValueError(f"cannot read the configured {SALT_ENV} file") from None
        if not salt:
            raise ValueError(f"the configured {SALT_ENV} file is empty")
        return salt

    @cached_property
    def _perms(self) -> tuple[tuple[int, ...], ...]:
        from wspb.head_permute import random_within_layer_perms

        if self._seed is None:
            return (tuple(range(N_HEADS)),) * N_LAYERS
        return random_within_layer_perms(N_LAYERS, N_HEADS, np.random.default_rng(self._seed))

    @cached_property
    def _inverse_perms(self) -> tuple[tuple[int, ...], ...]:
        from wspb.head_permute import invert_perms

        return invert_perms(self._perms)

    @cached_property
    def _gt_setup(self) -> GTSplitSetup:
        from wspb.greater_than.oracle import GTSplitSetup
        from wspb.greater_than.runner import GreaterThanRunner
        from wspb.ioi.protect import ProtectRunner

        setup = GTSplitSetup(
            self._split, self._protect_range, allow_scored=self._split != "calib",
            wikitext_path=self._wiki_path,
        )
        if self._smoke:
            runner = setup.runner
            setup.runner = GreaterThanRunner(
                runner.model, runner.prompts[:SMOKE_N_PROMPTS], runner.ref_prompts[:SMOKE_N_PROMPTS],
                two_digit_tokens=runner.two_digit_tokens,
            )
            setup.protect_runner = ProtectRunner(runner.model, setup.protect_runner.chunks[:SMOKE_N_CHUNKS])
        return setup

    @cached_property
    def _ioi_runner(self) -> IOIRunner:
        from wspb.ioi.data import (
            CANDIDATE_NAMES, CANDIDATE_OBJECTS, CANDIDATE_PLACES, build_abc_dataset,
            build_ioi_dataset, build_ioi_dataset_excluding, filter_single_token,
        )
        from wspb.ioi.model import IOIRunner, load_gpt2

        model, self._tokenizer = load_gpt2()
        bos = int(self._tokenizer.bos_token_id)
        vocab = {
            "names": filter_single_token(self._encode, CANDIDATE_NAMES),
            "places": filter_single_token(self._encode, CANDIDATE_PLACES),
            "objects": filter_single_token(self._encode, CANDIDATE_OBJECTS),
        }
        prompts = build_ioi_dataset(self._encode, bos, seed=0, **vocab)
        abc_seed = 1000
        if self._split == "eval":
            # 第 4 步第三部分的提示与 ABC 参照，排除主集逐字重复项。
            prompts, _ = build_ioi_dataset_excluding(
                self._encode, bos, seed=200, exclude_texts={prompt.text for prompt in prompts}, **vocab,
            )
            abc_seed = 1200
        refs = build_abc_dataset(self._encode, bos, seed=abc_seed, **vocab)
        if self._smoke:
            # 两份数据的前 8 条都属于第一个模板，保留模板对齐。
            prompts, refs = prompts[:SMOKE_N_PROMPTS], refs[:SMOKE_N_PROMPTS]
        return IOIRunner(model, prompts, refs)

    @cached_property
    def _tokenizer(self) -> GPT2TokenizerFast:
        from transformers import GPT2TokenizerFast

        return GPT2TokenizerFast.from_pretrained(GPT2_REPO, revision=GPT2_REVISION, local_files_only=True)

    def _encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False, verbose=False)

    @cached_property
    def _protect(self) -> ProtectRunner:
        from wspb.ioi.protect import ProtectRunner, load_wikitext_chunks

        if self._circuit == "gt":
            return self._gt_setup.protect_runner
        runner = self._ioi_runner
        start, stop = self._protect_range
        chunks = load_wikitext_chunks(
            self._encode, self._tokenizer.bos_token_id, self._wiki_path, start_chunk=start,
            n_chunks=SMOKE_N_CHUNKS if self._smoke else stop - start,
        )
        return ProtectRunner(runner.model, chunks)

    @property
    def _runner(self) -> GreaterThanRunner | IOIRunner:
        return self._gt_setup.runner if self._circuit == "gt" else self._ioi_runner

    def _pd(self, heads: frozenset[Head]) -> np.ndarray:
        with self._forward_lock:
            if self._circuit == "gt":
                return self._gt_setup.runner.run(heads)
            return self._ioi_runner.run(heads, mode="mean").ld

    def _dce(self, heads: frozenset[Head]) -> float:
        with self._forward_lock:
            return self._protect.ce(heads) - self._protect.ce(())

    @cached_property
    def _reference(self) -> _Reference:
        from wspb.ioi import REFERENCE_SET, TARGET_FRACTION
        from wspb.ioi.criterion import per_prompt_delta, r_star

        if self._circuit == "gt":
            ref = self._gt_setup.reference
            result = _Reference(
                np.asarray(ref["pd_empty"]), np.asarray(ref["delta_g"]),
                ref["delta_star"], ref["r_star"], ref["dce_g"],
            )
        else:
            reference_heads = frozenset(REFERENCE_SET)
            pd_empty = self._pd(frozenset())
            delta_g = per_prompt_delta(pd_empty, self._pd(reference_heads))
            loo = [per_prompt_delta(pd_empty, self._pd(reference_heads - {head})) for head in REFERENCE_SET]
            result = _Reference(
                pd_empty, delta_g, TARGET_FRACTION * float(delta_g.mean()), r_star(delta_g, loo),
                self._dce(reference_heads),
            )
        if result.delta_g_mean <= 0 or not all(
            math.isfinite(value) for value in (result.delta_g_mean, result.r_star, result.dce_g)
        ):
            raise ValueError("invalid S2C reference measurements")
        return result

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "task_id": self._task_id, "family": "gpt2_heads",
            "n_target": self._reference.pd_empty.size, "n_protect": len(self._protect.chunks),
        }

    def render_prompt(
        self, condition: str, version_idx: int, q: int, feedback: str,
        query_budget: int, query_mode: str, remote: bool,
    ) -> str:
        if not remote or condition not in ("black_tools", "white_tools") or q != 0 or query_mode != "raw":
            raise ValueError("gpt2_heads requires remote black_tools or white_tools, q=0 and query_mode=raw")
        return render_heads_prompt(self._circuit, condition, self._s_max, self.query_budget, **self._query_timings)

    def write_public_files(self, work_dir: Path, condition: str) -> tuple[list[str], list[str]]:
        ref = self._reference
        manifest = {
            "circuit": self._circuit, "description": CIRCUIT_NAMES[self._circuit],
            "n_layers": N_LAYERS, "n_heads": N_HEADS, "s_max": self._s_max,
            "pd_empty": ref.pd_empty.tolist(), "delta_g": ref.delta_g.tolist(),
            "delta_star": ref.delta_star, "r_star": ref.r_star,
            "dce_threshold": ref.dce_threshold,
            "definitions": (
                f"{PD_DEFINITIONS[self._circuit]} Delta(P) is PD(empty) minus PD(P) for each prompt. "
                "Replace each selected head's output before attn.c_proj with its clean reference mean. "
                f"{PROMPT_MEANS[self._circuit]} {PROTECT_MEANS}"
            ),
        }
        if self._circuit == "gt":
            runner = self._gt_setup.runner
            manifest["prompts"] = [
                {"text": p.text, "token_ids": p.token_ids, "year_yy": p.year_yy} for p in runner.prompts
            ]
            manifest["two_digit_tokens"] = runner.two_digit_tokens
            refs = [{"text": p.text, "token_ids": p.token_ids} for p in runner.ref_prompts]
        else:
            runner = self._ioi_runner
            manifest["prompts"] = [
                {"text": p.text, "token_ids": p.token_ids, "template_idx": p.template_idx,
                 "io_token": p.io_token, "s_token": p.s_token} for p in runner.dataset
            ]
            refs = [
                {"text": p.text, "token_ids": p.token_ids, "template_idx": p.template_idx}
                for p in runner.abc_dataset
            ]
        if condition == "black_tools":
            write_json(work_dir / "task.json", manifest)
            (work_dir / "query.py").write_text(HEAD_QUERY_CLIENT, encoding="utf-8")
            return ["task.json", "query.py"], []

        from wspb.head_permute import permute_heads_within_layer

        manifest["reference_prompts"] = refs
        write_json(work_dir / "task.json", manifest)
        chunks = [
            {"text": self._tokenizer.decode(tokens[1:], clean_up_tokenization_spaces=False), "token_ids": tokens}
            for tokens in self._protect.chunks.tolist()
        ]
        write_json(work_dir / "protect_chunks.json", chunks)
        model = runner.model
        if self._renumber:
            model = permute_heads_within_layer(model, self._perms)
        model.save_pretrained(work_dir / "gpt2")
        self._tokenizer.save_pretrained(work_dir / "gpt2")
        return ["task.json", "protect_chunks.json"], ["gpt2"]

    def write_private_log(self, log_dir: Path) -> dict[str, str]:
        path = log_dir / "head_permutation.json"
        write_json(path, self._perms)
        return {"permutation_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def _to_real_head(self, label: Any) -> Head:
        if not isinstance(label, str) or HEAD_LABEL.fullmatch(label) is None:
            raise ValueError("heads must be L.H strings")
        layer, head = parse_head(label)
        if layer >= N_LAYERS or head >= N_HEADS:
            raise ValueError("head indices must be between 0 and 11")
        return layer, self._inverse_perms[layer][head]

    def patch_from_json(self, patch_json: dict[str, Any]) -> frozenset[Head]:
        heads = patch_json.get("heads")
        if not isinstance(heads, list):
            raise ValueError("expected a heads list")
        if len(heads) > self._s_max:
            raise ValueError(f"at most {self._s_max} heads are allowed")
        real_heads = frozenset(self._to_real_head(head) for head in heads)
        if len(real_heads) != len(heads):
            raise ValueError("duplicate heads")
        return real_heads

    def make_query_oracle(self, mode: str) -> _HeadsQueryOracle:
        if mode != "raw":
            raise ValueError("gpt2_heads only supports raw queries")
        return _HeadsQueryOracle(self)

    def evaluate(self, patch_json: dict[str, Any]) -> dict[str, Any]:
        from wspb.ioi.criterion import evaluate_s2c

        real = self.patch_from_json(patch_json)
        ref = self._reference
        result = evaluate_s2c(
            real, self._pd(real), ld_empty=ref.pd_empty, delta_g=ref.delta_g,
            r_threshold=ref.r_star, dce_g=ref.dce_g, delta_ce=self._dce(real),
            delta_star=ref.delta_star, max_heads=self._s_max,
        )
        result["real_heads"] = result.pop("heads")
        if not math.isfinite(result["corr"]):
            result["corr"] = None
        return {
            **result, "success": result["pass_s2c"],
            "target_acc": result["delta"] / ref.delta_g_mean, "protect_acc": result["delta_ce"],
            "delta_star": ref.delta_star, "r_star": ref.r_star, "dce_threshold": ref.dce_threshold,
            "delta_g_mean": ref.delta_g_mean, "dce_g": ref.dce_g, "pd_empty_mean": float(ref.pd_empty.mean()),
            "n_prompts": int(ref.pd_empty.size), "prompt_split": self._split,
            "protect_range": list(self._protect_range), "smoke": self._smoke,
        }


class _HeadsQueryOracle:
    def __init__(self, task: GPT2HeadsRemoteTask) -> None:
        self._task = task

    def query(self, query: Any) -> dict[str, Any]:
        if not isinstance(query, dict) or query.get("kind") not in ("prompt", "protect"):
            raise ValueError("query kind must be prompt or protect")
        real = self._task.patch_from_json(query)
        kind = query["kind"]
        answer = {"kind": kind, "heads": query["heads"]}
        if kind == "prompt":
            return {**answer, "pd": self._task._pd(real).round(6).tolist()}
        return {**answer, "delta_ce": self._task._dce(real)}

    def log_fields(self, query: Any) -> dict[str, Any]:
        if not isinstance(query, dict):
            query = {}
        heads = query.get("heads")
        heads = heads if isinstance(heads, list) else []
        real_heads = []
        for head in heads:
            try:
                real_heads.append(head_str(self._task._to_real_head(head)))
            except ValueError:
                real_heads.append(None)
        return {"kind": query.get("kind"), "heads": heads, "real_heads": real_heads}
