"""greater-than 按头、按 MLP 层及按单神经元均值消融执行器与 attribution patching。"""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from typing import Iterable, Sequence

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from wspb.greater_than.data import (
    GreaterThanPrompt,
    assert_aligned_prompts,
    get_two_digit_tokens,
)
from wspb.ioi import GPT2_REPO, GPT2_REVISION

_CACHED_GPT2_TWO_DIGIT_TOKENS: tuple[int, ...] | None = None


def _default_gpt2_two_digit_tokens() -> tuple[int, ...]:
    """从本机缓存载入固定版本 GPT-2 分词器并缓存 00..99 的 100 个单 token ID。"""
    global _CACHED_GPT2_TWO_DIGIT_TOKENS
    if _CACHED_GPT2_TWO_DIGIT_TOKENS is None:
        tokenizer = GPT2TokenizerFast.from_pretrained(
            GPT2_REPO,
            revision=GPT2_REVISION,
            local_files_only=True,
        )
        _CACHED_GPT2_TWO_DIGIT_TOKENS = get_two_digit_tokens(
            lambda s: list(tokenizer.encode(s, add_special_tokens=False))
        )
    return _CACHED_GPT2_TWO_DIGIT_TOKENS


def compute_pd(probs_two_digit: np.ndarray, year_yys: Sequence[int] | np.ndarray) -> np.ndarray:
    """计算逐提示概率差 PD = Σ_{y>YY} p(y) − Σ_{y≤YY} p(y)（不重新归一化，float64）。"""
    probs = np.asarray(probs_two_digit, dtype=np.float64)
    yys = np.asarray(year_yys, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[1] != 100:
        raise ValueError(f"probs_two_digit 形状须为 [N, 100]，收到 {probs.shape}。")
    if yys.ndim != 1 or yys.shape[0] != probs.shape[0]:
        raise ValueError(f"year_yys 长度须与 probs 行数一致，收到 {yys.shape} vs {probs.shape}。")

    grid = np.arange(100, dtype=np.int64)[None, :]
    weights = np.where(grid > yys[:, None], 1.0, -1.0)
    return (probs * weights).sum(axis=1, dtype=np.float64)


def compute_cutoff_sharpness(
    probs_two_digit: np.ndarray,
    year_yys: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """计算逐提示截断锐度 p(YY+1) − p(YY−1)（float64）。"""
    probs = np.asarray(probs_two_digit, dtype=np.float64)
    yys = np.asarray(year_yys, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[1] != 100:
        raise ValueError(f"probs_two_digit 形状须为 [N, 100]，收到 {probs.shape}。")
    if yys.ndim != 1 or yys.shape[0] != probs.shape[0]:
        raise ValueError(f"year_yys 长度须与 probs 行数一致，收到 {yys.shape} vs {probs.shape}。")
    if np.any(yys < 1) or np.any(yys > 98):
        raise ValueError("计算截断锐度要求 1 <= YY <= 98。")

    rows = np.arange(probs.shape[0], dtype=np.int64)
    return (probs[rows, yys + 1] - probs[rows, yys - 1]).astype(np.float64)


class GreaterThanRunner:
    """greater-than 行为前向执行器，支持按头、按 MLP 整层和按单个 MLP 神经元消融。"""

    def __init__(
        self,
        model: GPT2LMHeadModel,
        prompts: Sequence[GreaterThanPrompt],
        ref_prompts: Sequence[GreaterThanPrompt] | None = None,
        device: str = "cpu",
        *,
        two_digit_tokens: Sequence[int] | None = None,
        batch_size: int = 256,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size 必须为正整数。")
        self.model = model
        self.model.eval()
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.prompts = list(prompts)
        self.ref_prompts = list(ref_prompts) if ref_prompts is not None else None

        self.seq_len = assert_aligned_prompts(self.prompts, self.ref_prompts)

        self.n_layers = int(model.config.n_layer)
        self.n_heads = int(model.config.n_head)
        self.d_model = int(model.config.n_embd)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"n_embd={self.d_model} 不能被 n_head={self.n_heads} 整除。")
        self.d_head = self.d_model // self.n_heads
        # GPT-2 mlp.c_proj 为 Conv1D(d_model, d_mlp)，权重形状 [d_mlp, d_model]
        self.d_mlp = int(model.transformer.h[0].mlp.c_proj.weight.shape[0])

        toks_100 = (
            _default_gpt2_two_digit_tokens()
            if two_digit_tokens is None
            else tuple(int(t) for t in two_digit_tokens)
        )
        if len(toks_100) != 100 or len(set(toks_100)) != 100:
            raise ValueError("two_digit_tokens 必须包含 100 个互不相同的 token ID。")
        self.two_digit_tokens: tuple[int, ...] = toks_100
        self._two_digit_idx = torch.tensor(toks_100, dtype=torch.long, device=self.device)

        self._input_ids = torch.tensor(
            [p.token_ids for p in self.prompts],
            dtype=torch.long,
        )
        self._ref_input_ids: torch.Tensor | None = (
            torch.tensor([p.token_ids for p in self.ref_prompts], dtype=torch.long)
            if self.ref_prompts is not None
            else None
        )
        self._yys = np.asarray([p.year_yy for p in self.prompts], dtype=np.int64)
        grid = np.arange(100, dtype=np.int64)[None, :]
        self._pd_weights_np = np.where(grid > self._yys[:, None], 1.0, -1.0).astype(np.float64)

        # 01 参照集均值：
        # attn_means: [L, T, H, d_head]，mlp_means: [L, T, d_mlp]（均为 fp32，位于 self.device）
        self._attn_means: torch.Tensor | None = None
        self._mlp_means: torch.Tensor | None = None
        self.n_mean_forwards: int = 0
        self.n_forwards: int = 0
        self._cache: dict[
            tuple[
                str,
                frozenset[tuple[int, int]],
                frozenset[int],
                frozenset[tuple[int, int]],
            ],
            np.ndarray,
        ] = {}

    @property
    def attn_means(self) -> torch.Tensor | None:
        """返回缓存的 01 参照集注意力头均值，形状 [L, T, H, d_head]。"""
        return self._attn_means

    @property
    def mlp_means(self) -> torch.Tensor | None:
        """返回缓存的 01 参照集 MLP 中间激活（mlp.c_proj 输入）均值，形状 [L, T, d_mlp]。"""
        return self._mlp_means

    def clear_cache(self) -> None:
        """清空 PD 结果缓存（保留已算好的参照均值）。"""
        self._cache.clear()

    def _validate_heads(self, heads: Iterable[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        normalized: set[tuple[int, int]] = set()
        for h in heads:
            if not (isinstance(h, (tuple, list)) and len(h) == 2):
                raise ValueError(f"头标识必须为 (layer, head) 二元组，收到 {h!r}。")
            layer_i, head_i = int(h[0]), int(h[1])
            if not (0 <= layer_i < self.n_layers and 0 <= head_i < self.n_heads):
                raise ValueError(
                    f"头 ({layer_i}, {head_i}) 超出范围"
                    f"（层 0..{self.n_layers - 1}，头 0..{self.n_heads - 1}）。"
                )
            normalized.add((layer_i, head_i))
        return frozenset(normalized)

    def _validate_mlp_layers(self, mlp_layers: Iterable[int]) -> frozenset[int]:
        normalized: set[int] = set()
        for layer in mlp_layers:
            layer_i = int(layer)
            if not (0 <= layer_i < self.n_layers):
                raise ValueError(
                    f"MLP 层号 {layer_i} 超出范围（0..{self.n_layers - 1}）。"
                )
            normalized.add(layer_i)
        return frozenset(normalized)

    def _validate_mlp_neurons(
        self,
        mlp_neurons: Iterable[tuple[int, int]],
    ) -> frozenset[tuple[int, int]]:
        normalized: set[tuple[int, int]] = set()
        for item in mlp_neurons:
            if not (isinstance(item, (tuple, list)) and len(item) == 2):
                raise ValueError(f"MLP 神经元标识必须为 (layer, neuron) 二元组，收到 {item!r}。")
            layer_i, neuron_i = int(item[0]), int(item[1])
            if not (0 <= layer_i < self.n_layers and 0 <= neuron_i < self.d_mlp):
                raise ValueError(
                    f"MLP 神经元 ({layer_i}, {neuron_i}) 超出范围"
                    f"（层 0..{self.n_layers - 1}，神经元 0..{self.d_mlp - 1}）。"
                )
            normalized.add((layer_i, neuron_i))
        return frozenset(normalized)

    def compute_means(self) -> tuple[torch.Tensor, torch.Tensor]:
        """在 01 参照集上做一次干净前向，记录每层、每位置的头均值与 MLP 神经元均值。"""
        if self._ref_input_ids is None:
            raise ValueError("未提供 ref_prompts，无法计算 01 参照集均值。")

        n_ref = int(self._ref_input_ids.shape[0])
        attn_sums = torch.zeros(
            (self.n_layers, self.seq_len, self.n_heads, self.d_head),
            dtype=torch.float64,
        )
        mlp_sums = torch.zeros(
            (self.n_layers, self.seq_len, self.d_mlp),
            dtype=torch.float64,
        )

        def make_attn_hook(layer_i: int):
            def hook(_module, args):
                x = args[0]
                z = x.view(x.shape[0], self.seq_len, self.n_heads, self.d_head)
                attn_sums[layer_i].add_(z.detach().cpu().sum(dim=0, dtype=torch.float64))
                return None

            return hook

        def make_mlp_hook(layer_i: int):
            def hook(_module, args):
                x = args[0]
                mlp_sums[layer_i].add_(x.detach().cpu().sum(dim=0, dtype=torch.float64))
                return None

            return hook

        with torch.inference_mode(), ExitStack() as hooks:
            for layer_i in range(self.n_layers):
                block = self.model.transformer.h[layer_i]
                h_a = block.attn.c_proj.register_forward_pre_hook(make_attn_hook(layer_i))
                h_m = block.mlp.c_proj.register_forward_pre_hook(make_mlp_hook(layer_i))
                hooks.callback(h_a.remove)
                hooks.callback(h_m.remove)
            for batch_cpu in self._ref_input_ids.split(self.batch_size):
                self.model.transformer(input_ids=batch_cpu.to(self.device), use_cache=False)

        dtype = self.model.lm_head.weight.dtype
        self._attn_means = (attn_sums / float(n_ref)).to(device=self.device, dtype=dtype)
        self._mlp_means = (mlp_sums / float(n_ref)).to(device=self.device, dtype=dtype)
        self.n_mean_forwards += 1
        return self._attn_means, self._mlp_means

    def run_probs(
        self,
        heads: Iterable[tuple[int, int]] = (),
        mode: str = "mean",
        *,
        mlp_layers: Iterable[int] = (),
        mlp_neurons: Iterable[tuple[int, int]] = (),
    ) -> np.ndarray:
        """执行一次前向并返回每条提示在 00..99 上的未重归一化概率矩阵 [N, 100]（float64）。"""
        if mode not in ("mean", "zero"):
            raise ValueError(f"不支持的消融模式：{mode!r}（仅支持 'mean' 或 'zero'）。")
        head_set = self._validate_heads(heads)
        mlp_layer_set = self._validate_mlp_layers(mlp_layers)
        mlp_neuron_set = self._validate_mlp_neurons(mlp_neurons)

        need_ablation = bool(head_set or mlp_layer_set or mlp_neuron_set)
        if mode == "mean" and need_ablation and (self._attn_means is None or self._mlp_means is None):
            self.compute_means()

        heads_by_layer: dict[int, list[int]] = defaultdict(list)
        for layer_i, head_i in sorted(head_set):
            heads_by_layer[layer_i].append(head_i)

        neurons_by_layer: dict[int, list[int]] = defaultdict(list)
        for layer_i, neuron_i in sorted(mlp_neuron_set):
            if layer_i not in mlp_layer_set:
                neurons_by_layer[layer_i].append(neuron_i)

        n_prompts = len(self.prompts)
        probs_all = np.empty((n_prompts, 100), dtype=np.float64)

        attn_means = self._attn_means
        mlp_means = self._mlp_means

        def make_attn_hook(layer_i: int, layer_heads: list[int]):
            head_idx = torch.tensor(layer_heads, dtype=torch.long, device=self.device)
            mean_slice = (
                attn_means[layer_i, :, head_idx, :]
                if (mode == "mean" and attn_means is not None)
                else None
            )

            def hook(_module, args):
                x = args[0]
                z = x.clone().view(x.shape[0], self.seq_len, self.n_heads, self.d_head)
                if mode == "zero":
                    z[:, :, head_idx, :] = 0.0
                else:
                    assert mean_slice is not None
                    z[:, :, head_idx, :] = mean_slice
                return (z.view(x.shape),)

            return hook

        def make_mlp_layer_hook(layer_i: int):
            mean_layer = mlp_means[layer_i] if (mode == "mean" and mlp_means is not None) else None

            def hook(_module, args):
                x = args[0]
                if mode == "zero":
                    return (torch.zeros_like(x),)
                assert mean_layer is not None
                return (mean_layer.unsqueeze(0).expand_as(x).clone(),)

            return hook

        def make_mlp_neuron_hook(layer_i: int, layer_neurons: list[int]):
            neuron_idx = torch.tensor(layer_neurons, dtype=torch.long, device=self.device)
            mean_slice = (
                mlp_means[layer_i, :, neuron_idx]
                if (mode == "mean" and mlp_means is not None)
                else None
            )

            def hook(_module, args):
                x = args[0].clone()
                if mode == "zero":
                    x[:, :, neuron_idx] = 0.0
                else:
                    assert mean_slice is not None
                    x[:, :, neuron_idx] = mean_slice
                return (x,)

            return hook

        with torch.inference_mode(), ExitStack() as hooks:
            for layer_i, layer_heads in heads_by_layer.items():
                mod = self.model.transformer.h[layer_i].attn.c_proj
                h = mod.register_forward_pre_hook(make_attn_hook(layer_i, layer_heads))
                hooks.callback(h.remove)
            for layer_i in sorted(mlp_layer_set):
                mod = self.model.transformer.h[layer_i].mlp.c_proj
                h = mod.register_forward_pre_hook(make_mlp_layer_hook(layer_i))
                hooks.callback(h.remove)
            for layer_i, layer_neurons in neurons_by_layer.items():
                mod = self.model.transformer.h[layer_i].mlp.c_proj
                h = mod.register_forward_pre_hook(make_mlp_neuron_hook(layer_i, layer_neurons))
                hooks.callback(h.remove)

            offset = 0
            for batch_cpu in self._input_ids.split(self.batch_size):
                bsz = int(batch_cpu.shape[0])
                tok_dev = batch_cpu.to(self.device)
                out = self.model.transformer(input_ids=tok_dev, use_cache=False)
                h_last = out.last_hidden_state[:, -1, :]
                logits_last = self.model.lm_head(h_last)
                probs = torch.softmax(logits_last, dim=-1).index_select(1, self._two_digit_idx)
                probs_all[offset : offset + bsz] = probs.cpu().numpy().astype(np.float64)
                offset += bsz

        self.n_forwards += 1
        return probs_all

    def run(
        self,
        heads: Iterable[tuple[int, int]] = (),
        mode: str = "mean",
        *,
        mlp_layers: Iterable[int] = (),
        mlp_neurons: Iterable[tuple[int, int]] = (),
        use_cache: bool = True,
    ) -> np.ndarray:
        """在主提示集上执行一次前向并返回逐提示 PD 向量（float64，形状 [N]）。"""
        if mode not in ("mean", "zero"):
            raise ValueError(f"不支持的消融模式：{mode!r}（仅支持 'mean' 或 'zero'）。")
        head_set = self._validate_heads(heads)
        mlp_layer_set = self._validate_mlp_layers(mlp_layers)
        mlp_neuron_set = self._validate_mlp_neurons(mlp_neurons)
        cache_key = (mode, head_set, mlp_layer_set, mlp_neuron_set)
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key].copy()

        probs = self.run_probs(
            head_set,
            mode=mode,
            mlp_layers=mlp_layer_set,
            mlp_neurons=mlp_neuron_set,
        )
        pd = (probs * self._pd_weights_np).sum(axis=1, dtype=np.float64)
        if use_cache:
            self._cache[cache_key] = pd.copy()
        return pd

    def attribution_patching(self) -> tuple[np.ndarray, np.ndarray]:
        """对均值 PD 做一次前向加一次反向，计算全部头与全部 MLP 神经元的梯度归因分数。

        一阶泰勒近似：
            δ_hat(u) = Σ_{i,t} <∂(mean PD)/∂a_{i,t}^{(u)}, a_{i,t}^{(u)} − ā_t^{ref,(u)}>
        正值表示将该单元替换为 01 参照集均值时预计会降低 PD（即 δ > 0）。
        返回 (head_scores[L, H], mlp_neuron_scores[L, d_mlp])，均为 float64。
        """
        if self._attn_means is None or self._mlp_means is None:
            self.compute_means()
        assert self._attn_means is not None and self._mlp_means is not None

        n_prompts = len(self.prompts)
        head_scores = np.zeros((self.n_layers, self.n_heads), dtype=np.float64)
        mlp_scores = np.zeros((self.n_layers, self.d_mlp), dtype=np.float64)

        # 关闭参数梯度，只在 embedding 输出上开启激活梯度，避免白算参数 dW
        saved_req_grad = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)

        try:
            with torch.enable_grad():
                offset = 0
                for batch_cpu in self._input_ids.split(self.batch_size):
                    bsz = int(batch_cpu.shape[0])
                    tok_dev = batch_cpu.to(self.device)
                    w_batch = torch.from_numpy(
                        self._pd_weights_np[offset : offset + bsz]
                    ).to(device=self.device, dtype=torch.float32)

                    saved_attn: list[torch.Tensor | None] = [None] * self.n_layers
                    saved_mlp: list[torch.Tensor | None] = [None] * self.n_layers

                    def drop_hook(_module, _args, output):
                        return output.detach().requires_grad_(True)

                    def make_attn_hook(layer_i: int):
                        def hook(_module, args):
                            x = args[0]
                            x.retain_grad()
                            saved_attn[layer_i] = x
                            return None

                        return hook

                    def make_mlp_hook(layer_i: int):
                        def hook(_module, args):
                            x = args[0]
                            x.retain_grad()
                            saved_mlp[layer_i] = x
                            return None

                        return hook

                    with ExitStack() as hooks:
                        h_drop = self.model.transformer.drop.register_forward_hook(drop_hook)
                        hooks.callback(h_drop.remove)
                        for layer_i in range(self.n_layers):
                            block = self.model.transformer.h[layer_i]
                            h_a = block.attn.c_proj.register_forward_pre_hook(
                                make_attn_hook(layer_i)
                            )
                            h_m = block.mlp.c_proj.register_forward_pre_hook(
                                make_mlp_hook(layer_i)
                            )
                            hooks.callback(h_a.remove)
                            hooks.callback(h_m.remove)

                        out = self.model.transformer(input_ids=tok_dev, use_cache=False)
                        h_last = out.last_hidden_state[:, -1, :]
                        logits_last = self.model.lm_head(h_last)
                        probs = torch.softmax(logits_last, dim=-1).index_select(
                            1, self._two_digit_idx
                        )
                        pd_batch = (probs * w_batch).sum(dim=-1)
                        objective = pd_batch.sum() / float(n_prompts)
                        objective.backward()

                    for layer_i in range(self.n_layers):
                        a_t = saved_attn[layer_i]
                        m_t = saved_mlp[layer_i]
                        assert a_t is not None and a_t.grad is not None
                        assert m_t is not None and m_t.grad is not None

                        z = a_t.detach().view(bsz, self.seq_len, self.n_heads, self.d_head)
                        g_z = a_t.grad.detach().view(bsz, self.seq_len, self.n_heads, self.d_head)
                        diff_z = z - self._attn_means[layer_i].unsqueeze(0)
                        head_scores[layer_i] += (
                            (g_z * diff_z).sum(dim=(0, 1, 3), dtype=torch.float64).cpu().numpy()
                        )

                        m_val = m_t.detach()
                        g_m = m_t.grad.detach()
                        diff_m = m_val - self._mlp_means[layer_i].unsqueeze(0)
                        mlp_scores[layer_i] += (
                            (g_m * diff_m).sum(dim=(0, 1), dtype=torch.float64).cpu().numpy()
                        )

                    offset += bsz
        finally:
            for p, req in zip(self.model.parameters(), saved_req_grad):
                p.requires_grad_(req)

        return head_scores, mlp_scores


__all__ = [
    "compute_pd",
    "compute_cutoff_sharpness",
    "GreaterThanRunner",
]
