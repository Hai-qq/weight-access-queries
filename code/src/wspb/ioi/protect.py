"""WikiText-2 保护区的均值消融和下一词交叉熵（DESIGN.md 5.19 节）。"""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Callable, Iterable

import torch
from torch.nn.functional import cross_entropy
from transformers import GPT2LMHeadModel


def load_wikitext_chunks(
    encode: Callable[[str], list[int]],
    bos_id: int,
    path: str | Path,
    n_chunks: int = 256,
    chunk_len: int = 128,
    start_chunk: int = 0,
) -> torch.LongTensor:
    """整篇编码后按顺序切取从 start_chunk 起的 n_chunks 段，每段前加 BOS。"""
    if n_chunks < 1 or chunk_len < 1:
        raise ValueError("段数和段长必须为正整数。")
    if start_chunk < 0:
        raise ValueError("起始段号 start_chunk 不能为负。")
    tokens = encode(Path(path).read_text(encoding="utf-8"))
    start_tok = start_chunk * chunk_len
    end_tok = (start_chunk + n_chunks) * chunk_len
    if len(tokens) < end_tok:
        raise ValueError(f"保护集需要 {end_tok} 个 token，实际只有 {len(tokens)} 个。")
    chunks = torch.empty((n_chunks, chunk_len + 1), dtype=torch.long)
    chunks[:, 0] = bos_id
    chunks[:, 1:] = torch.tensor(tokens[start_tok:end_tok], dtype=torch.long).reshape(n_chunks, chunk_len)
    return chunks


class ProtectRunner:
    """在保护集上缓存按头均值和交叉熵，分别计数模型调用和整套保护集前向。"""

    def __init__(
        self,
        model: GPT2LMHeadModel,
        chunks: torch.LongTensor,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        if chunks.ndim != 2 or not chunks.shape[0] or chunks.shape[1] < 2:
            raise ValueError("保护集需要至少一段，每段含 BOS 和至少一个 token。")
        if batch_size < 1:
            raise ValueError("batch_size 必须为正整数。")
        self.model = model.eval()
        self.chunks = chunks
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.n_heads = int(model.config.n_head)
        self.d_head = int(model.config.n_embd) // self.n_heads
        self.means: tuple[torch.Tensor, ...] | None = None
        self.n_forwards = 0
        self.n_passes = 0
        self._cache: dict[frozenset[tuple[int, int]], float] = {}

    def _forward_ce(self) -> float:
        """运行当前钩子下的整套保护集，按实际预测位置数归一化。"""
        total = 0.0
        with torch.inference_mode():
            for batch in self.chunks.split(self.batch_size):
                tokens = batch.to(self.device)
                hidden = self.model.transformer(input_ids=tokens, use_cache=False).last_hidden_state
                self.n_forwards += 1
                logits = self.model.lm_head(hidden[:, :-1]).flatten(0, 1)
                losses = cross_entropy(logits, tokens[:, 1:].reshape(-1), reduction="none")
                total += float(losses.cpu().sum(dtype=torch.float64))
                del logits
        self.n_passes += 1
        return total / (self.chunks.shape[0] * (self.chunks.shape[1] - 1))

    @torch.inference_mode()
    def compute_means(self) -> tuple[torch.Tensor, ...]:
        """在同一次干净前向中计算干净 CE 以及各层各头的全位置均值。"""
        if self.means is not None:
            return self.means
        sums = torch.zeros((len(self.model.transformer.h), self.n_heads, self.d_head), dtype=torch.float64)

        def make_hook(layer: int):
            def hook(_module, args):
                z = args[0].unflatten(-1, (self.n_heads, self.d_head))
                sums[layer].add_(z.cpu().sum(dim=(0, 1), dtype=torch.float64))

            return hook

        with ExitStack() as hooks:
            for layer, block in enumerate(self.model.transformer.h):
                handle = block.attn.c_proj.register_forward_pre_hook(make_hook(layer))
                hooks.callback(handle.remove)
            clean_ce = self._forward_ce()
        means = sums / self.chunks.numel()
        self.means = tuple(means.to(device=self.device, dtype=self.model.lm_head.weight.dtype))
        self._cache[frozenset()] = clean_ce
        return self.means

    @torch.inference_mode()
    def ce(self, heads: Iterable[tuple[int, int]]) -> float:
        """将选中头的每个位置换成干净均值，返回平均交叉熵（nats）。"""
        head_set = frozenset(heads)
        if head_set in self._cache:
            return self._cache[head_set]

        by_layer: dict[int, list[int]] = defaultdict(list)
        for layer, head in sorted(head_set):
            if not (0 <= layer < len(self.model.transformer.h) and 0 <= head < self.n_heads):
                raise ValueError(f"头 ({layer}, {head}) 超出模型范围。")
            by_layer[layer].append(head)
        means = self.compute_means()
        if not head_set:
            return self._cache[head_set]

        def make_hook(layer: int, layer_heads: list[int]):
            def hook(_module, args):
                z = args[0].clone().unflatten(-1, (self.n_heads, self.d_head))
                z[:, :, layer_heads, :] = means[layer][layer_heads, :]
                return (z.flatten(-2),)

            return hook

        with ExitStack() as hooks:
            for layer, layer_heads in by_layer.items():
                projection = self.model.transformer.h[layer].attn.c_proj
                handle = projection.register_forward_pre_hook(make_hook(layer, layer_heads))
                hooks.callback(handle.remove)
            result = self._forward_ce()
        self._cache[head_set] = result
        return result
