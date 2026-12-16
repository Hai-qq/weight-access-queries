"""GPT-2 模型载入、按头消融前向执行器（IOIRunner）与直接 logit 归因（DLA）。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from wspb.ioi import GPT2_REPO, GPT2_REVISION
from wspb.ioi.data import IOIPrompt, assert_aligned_templates, group_by_template


@dataclass
class RunResult:
    """单次数据集前向的输出。"""

    ld: np.ndarray
    z_last: np.ndarray | None = None
    resid_last: np.ndarray | None = None


def load_gpt2(device: str = "cpu") -> tuple[GPT2LMHeadModel, GPT2TokenizerFast]:
    """仅从本机 Hugging Face 缓存以 fp32 载入固定版本的 GPT-2 small。"""
    tokenizer = GPT2TokenizerFast.from_pretrained(
        GPT2_REPO,
        revision=GPT2_REVISION,
        local_files_only=True,
    )
    model = GPT2LMHeadModel.from_pretrained(
        GPT2_REPO,
        revision=GPT2_REVISION,
        local_files_only=True,
        dtype=torch.float32,
    )
    model.eval()
    model.to(device)
    return model, tokenizer


class IOIRunner:
    """按模板分批执行 GPT-2 前向，支持按头均值消融、清零消融与激活捕获。"""

    def __init__(
        self,
        model: GPT2LMHeadModel,
        dataset: list[IOIPrompt],
        abc_dataset: list[IOIPrompt] | None = None,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.model.eval()
        self.device = torch.device(device)
        self.dataset = list(dataset)
        self.abc_dataset = list(abc_dataset) if abc_dataset is not None else None

        self.n_layers = int(model.config.n_layer)
        self.n_heads = int(model.config.n_head)
        self.d_model = int(model.config.n_embd)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"n_embd={self.d_model} 不能被 n_head={self.n_heads} 整除。")
        self.d_head = self.d_model // self.n_heads

        if self.abc_dataset is not None and self.dataset:
            assert_aligned_templates(self.dataset, self.abc_dataset)

        # 按模板预打包 token 张量与下标，避免每次查询重复构造
        self._groups = group_by_template(self.dataset)
        self._batches: dict[int, tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for t_idx, idxs in self._groups.items():
            toks = torch.tensor([self.dataset[i].token_ids for i in idxs], dtype=torch.long)
            ios = torch.tensor([self.dataset[i].io_token for i in idxs], dtype=torch.long)
            ss = torch.tensor([self.dataset[i].s_token for i in idxs], dtype=torch.long)
            self._batches[t_idx] = (idxs, toks, ios, ss)

        self._abc_batches: dict[int, torch.Tensor] = {}
        if self.abc_dataset is not None:
            for t_idx, idxs in group_by_template(self.abc_dataset).items():
                self._abc_batches[t_idx] = torch.tensor(
                    [self.abc_dataset[i].token_ids for i in idxs],
                    dtype=torch.long,
                )

        # 参照集均值：{template_idx: Tensor[L, T, H, d_head]}（存放于 self.device，fp32）
        self._means: dict[int, torch.Tensor] | None = None
        self.n_mean_forwards: int = 0
        self.n_forwards: int = 0
        # 结果缓存：(mode, frozenset(heads)) -> ld (float64, [N])，不缓存 capture 的中间态
        self._cache: dict[tuple[str, frozenset[tuple[int, int]]], np.ndarray] = {}

    @property
    def means(self) -> dict[int, torch.Tensor] | None:
        """返回已缓存的参照集均值字典（每模板形状 [L, T, H, d_head]）。"""
        return self._means

    def clear_cache(self) -> None:
        """清空 LD 结果缓存（不影响参照集均值）。"""
        self._cache.clear()

    def _validate_heads(self, heads: Iterable[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        normalized: set[tuple[int, int]] = set()
        for h in heads:
            if not (isinstance(h, tuple) and len(h) == 2):
                raise ValueError(f"头标识必须为 (layer, head) 二元组，收到 {h!r}")
            layer, head_idx = int(h[0]), int(h[1])
            if not (0 <= layer < self.n_layers and 0 <= head_idx < self.n_heads):
                raise ValueError(
                    f"头 ({layer}, {head_idx}) 超出范围（层 0..{self.n_layers - 1}，头 0..{self.n_heads - 1}）。"
                )
            normalized.add((layer, head_idx))
        return frozenset(normalized)

    def compute_means(self) -> dict[int, torch.Tensor]:
        """在 ABC 参照集上做一次干净前向，记录每模板、每层、每位置、每头的 z 均值。"""
        if self.abc_dataset is None:
            raise ValueError("未提供 abc_dataset，无法计算参照集均值。")

        means_out: dict[int, torch.Tensor] = {}
        with torch.inference_mode():
            for t_idx, tok_batch in self._abc_batches.items():
                tok_dev = tok_batch.to(self.device)
                seq_len = int(tok_dev.shape[1])
                layer_means: list[torch.Tensor | None] = [None] * self.n_layers
                handles = []

                def make_hook(layer_i: int):
                    def hook(_module, args):
                        # attn.c_proj 输入为 (batch, seq, d_model)，按头拆成 (batch, seq, H, d_head)
                        x = args[0]
                        z = x.view(x.shape[0], seq_len, self.n_heads, self.d_head)
                        layer_means[layer_i] = z.mean(dim=0, dtype=torch.float64).to(
                            dtype=torch.float32
                        )
                        return None

                    return hook

                try:
                    for layer_i in range(self.n_layers):
                        h_mod = self.model.transformer.h[layer_i].attn.c_proj
                        handles.append(h_mod.register_forward_pre_hook(make_hook(layer_i)))
                    self.model.transformer(input_ids=tok_dev, use_cache=False)
                finally:
                    for handle in handles:
                        handle.remove()

                stacked = torch.stack(
                    [m for m in layer_means if m is not None], dim=0
                ).to(self.device)
                means_out[t_idx] = stacked

        self._means = means_out
        self.n_mean_forwards += 1
        return means_out

    def run(
        self,
        heads: frozenset[tuple[int, int]] | Iterable[tuple[int, int]],
        mode: str = "mean",
        capture: bool = False,
        *,
        use_cache: bool = True,
    ) -> RunResult:
        """在主提示集上执行一次前向，按 mode 对指定头做均值消融或清零。"""
        if mode not in ("mean", "zero"):
            raise ValueError(f"不支持的消融模式: {mode!r}（仅支持 'mean' 或 'zero'）。")
        head_set = self._validate_heads(heads)
        cache_key = (mode, head_set)
        if use_cache and not capture and cache_key in self._cache:
            return RunResult(ld=self._cache[cache_key].copy())

        if mode == "mean" and head_set and self._means is None:
            if self.abc_dataset is None:
                raise ValueError("均值消融需要提供 abc_dataset 并计算均值。")
            self.compute_means()

        by_layer: dict[int, list[int]] = defaultdict(list)
        for layer_i, head_i in head_set:
            by_layer[layer_i].append(head_i)

        n_prompts = len(self.dataset)
        ld_all = np.empty(n_prompts, dtype=np.float64)
        z_last_all = (
            np.empty((n_prompts, self.n_layers, self.n_heads, self.d_head), dtype=np.float32)
            if capture
            else None
        )
        resid_last_all = (
            np.empty((n_prompts, self.d_model), dtype=np.float32) if capture else None
        )

        lm_weight = self.model.lm_head.weight  # [vocab, d_model]，即 W_U^T

        with torch.inference_mode():
            for t_idx, (idxs, tok_cpu, io_cpu, s_cpu) in self._batches.items():
                tok_dev = tok_cpu.to(self.device)
                io_dev = io_cpu.to(self.device)
                s_dev = s_cpu.to(self.device)
                batch_size, seq_len = int(tok_dev.shape[0]), int(tok_dev.shape[1])

                batch_z_last: list[torch.Tensor | None] = [None] * self.n_layers
                batch_resid_last: list[torch.Tensor] = []
                template_mean = self._means[t_idx] if (self._means is not None and mode == "mean") else None
                handles = []

                def make_attn_hook(layer_i: int):
                    layer_heads = by_layer.get(layer_i, [])

                    def hook(_module, args):
                        x = args[0]
                        if layer_heads:
                            z = x.clone().view(batch_size, seq_len, self.n_heads, self.d_head)
                            if mode == "zero":
                                for head_i in layer_heads:
                                    z[:, :, head_i, :] = 0.0
                            else:
                                assert template_mean is not None
                                for head_i in layer_heads:
                                    z[:, :, head_i, :] = template_mean[layer_i, :, head_i, :]
                            if capture:
                                batch_z_last[layer_i] = z[:, -1, :, :].detach().cpu()
                            return (z.view(batch_size, seq_len, self.d_model),)
                        if capture:
                            z = x.view(batch_size, seq_len, self.n_heads, self.d_head)
                            batch_z_last[layer_i] = z[:, -1, :, :].detach().cpu()
                        return None

                    return hook

                def ln_f_hook(_module, args):
                    batch_resid_last.append(args[0][:, -1, :].detach().cpu())
                    return None

                try:
                    # 只挂 attn.c_proj，不碰 mlp.c_proj
                    for layer_i in range(self.n_layers):
                        h_mod = self.model.transformer.h[layer_i].attn.c_proj
                        handles.append(h_mod.register_forward_pre_hook(make_attn_hook(layer_i)))
                    if capture:
                        handles.append(self.model.transformer.ln_f.register_forward_pre_hook(ln_f_hook))

                    out = self.model.transformer(input_ids=tok_dev, use_cache=False)
                finally:
                    for handle in handles:
                        handle.remove()

                # 只算最后位置的 IO 与 S logit 差，不计算全词表 logits
                h_last = out.last_hidden_state[:, -1, :]  # [B, d_model]
                w_diff = lm_weight[io_dev] - lm_weight[s_dev]  # [B, d_model]
                ld_batch = (h_last * w_diff).sum(dim=-1, dtype=torch.float64).detach().cpu().numpy()

                idx_arr = np.asarray(idxs, dtype=np.int64)
                ld_all[idx_arr] = ld_batch
                if capture:
                    assert z_last_all is not None and resid_last_all is not None
                    for layer_i in range(self.n_layers):
                        z_layer = batch_z_last[layer_i]
                        assert z_layer is not None
                        z_last_all[idx_arr, layer_i] = z_layer.numpy()
                    resid_last_all[idx_arr] = batch_resid_last[0].numpy()

        self.n_forwards += 1
        if use_cache:
            self._cache[cache_key] = ld_all.copy()
        return RunResult(ld=ld_all, z_last=z_last_all, resid_last=resid_last_all)


def head_dla(
    model: GPT2LMHeadModel,
    z_last: np.ndarray | torch.Tensor,
    resid_last: np.ndarray | torch.Tensor,
    io_tokens: Sequence[int] | np.ndarray,
    s_tokens: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """计算各头在最后位置对 LD 的直接 logit 归因，返回 [N, L, H]（float64）。

    按本次前向自己的 ln_f 尺度 sigma = sqrt(var(resid_last) + eps)（有偏方差）缩放：
      o_{l,h} = z_{l,h} @ W_O^{l,h}
      DLA_{l,h} = (((o_{l,h} - mean(o_{l,h})) / sigma) * gamma_f) · (W_U[:, io] - W_U[:, s])
    """
    n_layers = int(model.config.n_layer)
    n_heads = int(model.config.n_head)
    d_model = int(model.config.n_embd)
    d_head = d_model // n_heads

    z_arr = np.asarray(z_last, dtype=np.float64)
    resid_arr = np.asarray(resid_last, dtype=np.float64)
    io_arr = np.asarray(io_tokens, dtype=np.int64)
    s_arr = np.asarray(s_tokens, dtype=np.int64)

    eps = float(model.transformer.ln_f.eps)
    gamma_f = model.transformer.ln_f.weight.detach().cpu().numpy().astype(np.float64)
    lm_w = model.lm_head.weight.detach().cpu().numpy().astype(np.float64)  # [V, d_model]

    # 与 nn.LayerNorm 一致，使用有偏方差 ddof=0
    resid_var = np.var(resid_arr, axis=-1, keepdims=True)  # [N, 1]
    sigma = np.sqrt(resid_var + eps)  # [N, 1]

    # 预先把 (W_U[:, io] - W_U[:, s]) * gamma_f / sigma 合并，等价于先缩放再点乘
    w_diff = lm_w[io_arr] - lm_w[s_arr]  # [N, d_model]
    proj = (w_diff * gamma_f[None, :]) / sigma  # [N, d_model]

    n_prompts = z_arr.shape[0]
    out = np.empty((n_prompts, n_layers, n_heads), dtype=np.float64)
    for layer_i in range(n_layers):
        # Conv1D 权重形状为 (d_model, d_model)，头 h 占第 [h*d_head : (h+1)*d_head, :] 行
        w_o = (
            model.transformer.h[layer_i]
            .attn.c_proj.weight.detach()
            .cpu()
            .numpy()
            .astype(np.float64)
            .reshape(n_heads, d_head, d_model)
        )
        # o: [N, H, d_model]
        o = np.einsum("nhd,hdm->nhm", z_arr[:, layer_i, :, :], w_o)
        o_centered = o - o.mean(axis=-1, keepdims=True)
        out[:, layer_i, :] = np.einsum("nhm,nm->nh", o_centered, proj)
    return out


def mean_dla(
    model: GPT2LMHeadModel,
    runner: IOIRunner,
    resid_last_clean: np.ndarray | torch.Tensor,
    io_tokens: Sequence[int] | np.ndarray | None = None,
    s_tokens: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """用参照集各模板最后位置的均值 z 和干净前向的 ln_f 尺度计算 DLA，形状 [N, L, H]。"""
    if runner.means is None:
        runner.compute_means()
    assert runner.means is not None

    n_prompts = len(runner.dataset)
    z_mean_last = np.empty(
        (n_prompts, runner.n_layers, runner.n_heads, runner.d_head),
        dtype=np.float64,
    )
    mean_last_by_template = {
        t_idx: tensor[:, -1, :, :].detach().cpu().numpy().astype(np.float64)
        for t_idx, tensor in runner.means.items()
    }
    for i, prompt in enumerate(runner.dataset):
        z_mean_last[i] = mean_last_by_template[prompt.template_idx]

    if io_tokens is None:
        io_tokens = [p.io_token for p in runner.dataset]
    if s_tokens is None:
        s_tokens = [p.s_token for p in runner.dataset]
    return head_dla(model, z_mean_last, resid_last_clean, io_tokens, s_tokens)


__all__ = [
    "RunResult",
    "load_gpt2",
    "IOIRunner",
    "head_dla",
    "mean_dla",
]
