"""greater-than 正式实验的分份、参考量和逐提示查询接口。"""

from __future__ import annotations

import hashlib
import json
import math
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
import transformers

from wspb.greater_than import K_GT, REFERENCE_SET, TARGET_FRACTION, head_str
from wspb.greater_than.data import build_greater_than_splits, get_two_digit_tokens
from wspb.greater_than.runner import GreaterThanRunner
from wspb.head_permute import invert_perms, map_heads
from wspb.ioi import GPT2_REPO, GPT2_REVISION
from wspb.ioi.criterion import PROTECT_RATIO_MAX, fidelity_corr, per_prompt_delta, r_star
from wspb.ioi.model import load_gpt2
from wspb.ioi.protect import ProtectRunner, load_wikitext_chunks

Head = tuple[int, int]

# 与可行性测量的 derive_seed(0, "gt_feas_data", 0, "splits") 相同。
SPLIT_SEED = 9959574701009614645
PROTECT_N_CHUNKS = 256
PROTECT_CHUNK_LEN = 128


class GTSplitSetup:
    """建立一份 PD 和对应保护文本的执行器，首次读取 reference 时计算参考量。"""

    def __init__(
        self,
        split: str,
        protect_range: tuple[int, int],
        *,
        allow_scored: bool = False,
        wikitext_path: str | Path = "data/wikitext2/test.txt",
    ) -> None:
        if split not in ("calib", "query", "eval"):
            raise ValueError(f"未知提示数据份 {split!r}。")
        if split != "calib" and allow_scored is not True:
            raise PermissionError(f"{split} 份已锁定，必须显式设置 allow_scored=True。")
        start, stop = protect_range
        if start < 0 or stop - start != PROTECT_N_CHUNKS:
            raise ValueError(f"保护文本必须从非负段号起连续取 {PROTECT_N_CHUNKS} 段。")
        if start >= PROTECT_N_CHUNKS and allow_scored is not True:
            raise PermissionError(f"保护段 [{start}, {stop}) 已锁定，必须显式设置 allow_scored=True。")

        model, tokenizer = load_gpt2()

        def encode(text: str) -> list[int]:
            return tokenizer.encode(text, add_special_tokens=False, verbose=False)

        bos_id = int(tokenizer.bos_token_id)
        chunks = load_wikitext_chunks(
            encode, bos_id, wikitext_path,
            n_chunks=PROTECT_N_CHUNKS, chunk_len=PROTECT_CHUNK_LEN, start_chunk=start,
        )
        data = build_greater_than_splits(encode, bos_id, seed=SPLIT_SEED)[split]
        self.split = split
        self.protect_range = protect_range
        self.runner = GreaterThanRunner(
            model, data["prompts"], data["ref_prompts"], two_digit_tokens=get_two_digit_tokens(encode)
        )
        self.protect_runner = ProtectRunner(model, chunks)

    @cached_property
    def reference_metadata(self) -> dict[str, Any]:
        """按输入顺序为本进程使用的 token 和运行环境留指纹。"""
        chunks = self.protect_runner.chunks.cpu().numpy()
        metadata = {
            "protect_chunks_sha256": hashlib.sha256(chunks.tobytes()).hexdigest(),
            "revision": GPT2_REVISION,
            "torch_version": str(torch.__version__),
            "transformers_version": transformers.__version__,
            "numpy_version": np.__version__,
            "threads": torch.get_num_threads(),
        }
        for key, prompts in (("prompts_sha256", self.runner.prompts),
                             ("ref_prompts_sha256", self.runner.ref_prompts)):
            token_ids = json.dumps([prompt.token_ids for prompt in prompts], separators=(",", ":"))
            metadata[key] = hashlib.sha256(token_ids.encode("utf-8")).hexdigest()
        return metadata

    def protect_delta_ce(self, heads: Iterable[Head]) -> float:
        clean_ce = self.protect_runner.ce(())
        return self.protect_runner.ce(heads) - clean_ce

    @cached_property
    def reference(self) -> dict[str, Any]:
        prompt_before = self.runner.n_forwards
        means_before = self.runner.n_mean_forwards
        protect_before = self.protect_runner.n_passes
        pd_empty = self.runner.run(())
        delta_g = per_prompt_delta(pd_empty, self.runner.run(REFERENCE_SET))
        loo = []
        loo_deltas = []
        for dropped in REFERENCE_SET:
            remaining = tuple(head for head in REFERENCE_SET if head != dropped)
            delta = per_prompt_delta(pd_empty, self.runner.run(remaining))
            loo_deltas.append(delta)
            loo.append({
                "dropped": head_str(dropped),
                "delta_vector": delta.tolist(),
                "delta": float(delta.mean()),
                "corr": fidelity_corr(delta, delta_g),
            })
        delta_g_mean = float(delta_g.mean())
        pd_empty_mean = float(pd_empty.mean())
        r_threshold = r_star(delta_g, loo_deltas)
        dce_g = self.protect_delta_ce(REFERENCE_SET)
        if pd_empty_mean == 0 or not all(
            math.isfinite(value) for value in (pd_empty_mean, delta_g_mean, r_threshold, dce_g)
        ):
            raise ValueError("参考量无效，无法计算忠实度阈值或 C0。")
        for row in loo:
            row["delta_ratio"] = row["delta"] / delta_g_mean if delta_g_mean else None
        return {
            **self.reference_metadata,
            "repo": GPT2_REPO,
            "split": self.split,
            "split_seed": SPLIT_SEED,
            "n_prompts": len(pd_empty),
            "protect_range": list(self.protect_range),
            "protect_chunk_len": PROTECT_CHUNK_LEN,
            "reference_heads": [head_str(head) for head in REFERENCE_SET],
            "pd_empty": pd_empty.tolist(),
            "pd_empty_mean": pd_empty_mean,
            "delta_g": delta_g.tolist(),
            "delta_g_mean": delta_g_mean,
            "delta_star": TARGET_FRACTION * delta_g_mean,
            "r_star": r_threshold,
            "dce_g": dce_g,
            "delta_ce_g_positive": dce_g > 0,
            "dce_threshold": PROTECT_RATIO_MAX * dce_g,
            "ce_clean": self.protect_runner.ce(()),
            "c0": delta_g_mean / pd_empty_mean,
            "loo": loo,
            "prompt_forwards": self.runner.n_forwards - prompt_before,
            "mean_forwards": self.runner.n_mean_forwards - means_before,
            "protect_forwards": self.protect_runner.n_passes - protect_before,
        }


class GTQueryOracle:
    """把调用方的头编号转到真实模型，返回 float64 的逐提示 PD。"""

    def __init__(
        self,
        runner: GreaterThanRunner,
        *,
        s_max: int = K_GT,
        perms: Sequence[Sequence[int]] | None = None,
        layers: Sequence[int] | None = None,
        on_query: Callable[[int], None] | None = None,
    ) -> None:
        if s_max < 0:
            raise ValueError("s_max 不能为负。")
        self.runner = runner
        self.s_max = s_max
        # 层先验把文献的层号压成 0..4，供 group_split 枚举矩形头池。
        self.layers = tuple(range(runner.n_layers) if layers is None else layers)
        if (
            not self.layers
            or len(set(self.layers)) != len(self.layers)
            or any(not 0 <= layer < runner.n_layers for layer in self.layers)
        ):
            raise ValueError("暴露的层号必须非空、互异且在模型范围内。")
        self.n_layers = len(self.layers)
        self.n_heads = runner.n_heads
        self.n_queries = 0
        self.log: list[dict[str, Any]] = []
        self.on_query = on_query
        self.inverse_perms = None
        if perms is not None:
            if len(perms) != runner.n_layers or any(len(row) != self.n_heads for row in perms):
                raise ValueError("perms 的形状必须与模型的层数和每层头数一致。")
            self.inverse_perms = invert_perms(perms)

    def to_real_heads(self, heads: Iterable[Head]) -> frozenset[Head]:
        mapped = set()
        for layer, head in heads:
            if not (0 <= layer < self.n_layers and 0 <= head < self.n_heads):
                raise ValueError(f"头 ({layer}, {head}) 超出暴露的头池。")
            mapped.add((self.layers[layer], head))
        # 新编号 perms[l][h] 对应原编号 h，因此这里用逆置换。
        if self.inverse_perms is not None:
            return map_heads(mapped, self.inverse_perms)
        return frozenset(mapped)

    def query(self, heads: Iterable[Head]) -> np.ndarray:
        head_set = frozenset(heads)
        if len(head_set) > self.s_max:
            raise ValueError(f"查询头数 {len(head_set)} 超过上限 s_max={self.s_max}。")
        pd = np.asarray(self.runner.run(self.to_real_heads(head_set)), dtype=np.float64)
        self.n_queries += 1
        self.log.append({
            "i": self.n_queries,
            "heads": [head_str(head) for head in sorted(head_set)],
            "mean_pd": float(pd.mean()),
        })
        if self.on_query is not None:
            self.on_query(self.n_queries)
        return pd
