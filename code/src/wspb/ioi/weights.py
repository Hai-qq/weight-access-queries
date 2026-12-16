"""只读权重的 OV 复制分和 Q 组合分（DESIGN.md 5.18、5.19 节，0 次查询）。"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from transformers import GPT2LMHeadModel

COPY_NORM_EPS = 1e-5


def _no_affine_norm(x: torch.Tensor, eps: float = COPY_NORM_EPS) -> torch.Tensor:
    """不带仿射参数的层归一化：减均值、除有偏标准差。"""
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + eps)


def copy_scores(
    model: GPT2LMHeadModel,
    name_token_ids: Sequence[int],
    top: int = 5,
) -> dict[str, np.ndarray]:
    """计算全部头在给定名字表上的 OV 复制分、margin 与负复制分。

    公式（DESIGN.md 5.18 节）：
      x_t = e_t + MLP0(LN2_0(e_t))（LN2_0 与 MLP0 用模型原模块，含 γ/β/偏置）
      v = norm(x_t) * γ1_l @ W_V^h @ W_O^h（norm 不带仿射，不加 b_V、β）
      logits = norm(v) * γ_f @ W_U（不加 β_f）
      score = t 落在全词表 logits 前 top 的比例
      margin = (logit_t - 名字表上全部名字 logit 的均值) 对 t 取平均
      neg_score = 用 -v 算出的前 top 命中比例
    """
    if not name_token_ids:
        raise ValueError("name_token_ids 不能为空。")
    if top <= 0:
        raise ValueError(f"top 必须为正整数，收到 {top}。")

    model.eval()
    device = next(model.parameters()).device
    n_layers = int(model.config.n_layer)
    n_heads = int(model.config.n_head)
    d_model = int(model.config.n_embd)
    d_head = d_model // n_heads
    vocab_size = int(model.config.vocab_size)
    top_k = min(int(top), vocab_size)

    name_ids = torch.tensor(list(name_token_ids), dtype=torch.long, device=device)
    n_names = int(name_ids.shape[0])
    diag_idx = torch.arange(n_names, device=device)

    score_arr = np.empty((n_layers, n_heads), dtype=np.float64)
    margin_arr = np.empty((n_layers, n_heads), dtype=np.float64)
    neg_score_arr = np.empty((n_layers, n_heads), dtype=np.float64)

    with torch.inference_mode():
        # 扩展嵌入：e_t + MLP0(LN2_0(e_t))，不加位置嵌入、跳过第 0 层注意力
        e_t = model.transformer.wte(name_ids)  # [N_names, d_model]
        block0 = model.transformer.h[0]
        x_t = e_t + block0.mlp(block0.ln_2(e_t))  # [N_names, d_model]
        x_norm = _no_affine_norm(x_t, eps=COPY_NORM_EPS)  # [N_names, d_model]

        gamma_f = model.transformer.ln_f.weight  # [d_model]
        w_u = model.lm_head.weight.T  # [d_model, vocab_size]

        for layer_i in range(n_layers):
            block = model.transformer.h[layer_i]
            gamma1 = block.ln_1.weight  # [d_model]
            x_scaled = x_norm * gamma1  # [N_names, d_model]

            # c_attn.weight 形状 (d_model, 3*d_model)，Q、K、V 依次各占 d_model 列
            w_v_all = block.attn.c_attn.weight[:, 2 * d_model : 3 * d_model]
            # c_proj.weight 形状 (d_model, d_model)，头 h 占第 [h*d_head:(h+1)*d_head, :] 行
            w_o_all = block.attn.c_proj.weight

            for head_i in range(n_heads):
                col0, col1 = head_i * d_head, (head_i + 1) * d_head
                w_v_h = w_v_all[:, col0:col1]  # [d_model, d_head]
                w_o_h = w_o_all[col0:col1, :]  # [d_head, d_model]

                v = (x_scaled @ w_v_h) @ w_o_h  # [N_names, d_model]
                v_norm = _no_affine_norm(v, eps=COPY_NORM_EPS)
                logits = (v_norm * gamma_f) @ w_u  # [N_names, vocab_size]

                topk_pos = torch.topk(logits, k=top_k, dim=-1).indices
                hit_pos = (topk_pos == name_ids.unsqueeze(-1)).any(dim=-1)
                score_arr[layer_i, head_i] = float(hit_pos.to(torch.float64).mean().item())

                name_logits = logits[:, name_ids]  # [N_names, N_names]
                self_logits = name_logits[diag_idx, diag_idx]
                mean_name_logits = name_logits.mean(dim=-1)
                margin_arr[layer_i, head_i] = float(
                    (self_logits - mean_name_logits).to(torch.float64).mean().item()
                )

                # 负复制分：用 -v（norm(-v) = -norm(v)，无偏置时 logits_neg = -logits）
                v_neg_norm = _no_affine_norm(-v, eps=COPY_NORM_EPS)
                logits_neg = (v_neg_norm * gamma_f) @ w_u
                topk_neg = torch.topk(logits_neg, k=top_k, dim=-1).indices
                hit_neg = (topk_neg == name_ids.unsqueeze(-1)).any(dim=-1)
                neg_score_arr[layer_i, head_i] = float(hit_neg.to(torch.float64).mean().item())

    return {
        "score": score_arr,
        "margin": margin_arr,
        "neg_score": neg_score_arr,
    }


def rank_heads(scores: dict[str, np.ndarray]) -> list[tuple[int, int]]:
    """按复制分降序、margin 降序、(layer, head) 升序排列全部头。"""
    score_arr = np.asarray(scores["score"], dtype=np.float64)
    margin_arr = np.asarray(scores["margin"], dtype=np.float64)
    if score_arr.shape != margin_arr.shape or score_arr.ndim != 2:
        raise ValueError(f"scores 形状非法: score={score_arr.shape}, margin={margin_arr.shape}")
    n_layers, n_heads = score_arr.shape
    all_heads = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    all_heads.sort(
        key=lambda lh: (-float(score_arr[lh[0], lh[1]]), -float(margin_arr[lh[0], lh[1]]), lh[0], lh[1])
    )
    return all_heads


def _composition_factors(
    model: GPT2LMHeadModel, head: tuple[int, int], *, reader: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """取 M_A 或 M_B 的低秩因子以及乘积的 Frobenius 范数。"""
    layer, head_idx = head
    block = model.transformer.h[layer]
    d_head = model.config.n_embd // model.config.n_head
    cols = slice(head_idx * d_head, (head_idx + 1) * d_head)
    q, k, v = block.attn.c_attn.weight.chunk(3, dim=1)
    gamma = block.ln_1.weight[:, None]
    if reader:
        q = gamma * q[:, cols]
        k = gamma * k[:, cols]
        # C 左乘矩阵等价于按列减均值；右边的 K 因子再转置。
        left = q - q.mean(dim=0, keepdim=True)
        right = (k - k.mean(dim=0, keepdim=True)).T
    else:
        left = gamma * v[:, cols]
        right = block.attn.c_proj.weight[cols, :]
    return left, right, torch.linalg.matrix_norm(left @ right)


def _composition_score(
    writer: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    reader: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    a_left, a_right, a_norm = writer
    b_left, b_right, b_norm = reader
    product = a_left @ (a_right @ b_left) @ b_right
    return torch.linalg.matrix_norm(product) / (a_norm * b_norm)


@torch.inference_mode()
def composition_matrix(
    model: GPT2LMHeadModel, a: tuple[int, int], b: tuple[int, int],
) -> float:
    """返回头 A 到读者 B 的 CQ，偏置均不参与。"""
    return float(_composition_score(
        _composition_factors(model, a, reader=False),
        _composition_factors(model, b, reader=True),
    ))


@torch.inference_mode()
def q_composition_scores(
    model: GPT2LMHeadModel, readers: Sequence[tuple[int, int]],
) -> np.ndarray:
    """各头只对更晚层的读者取 CQ 均值；无更晚读者的头记为 NaN。"""
    scores = np.full((model.config.n_layer, model.config.n_head), np.nan)
    reader_factors = [(b[0], _composition_factors(model, b, reader=True)) for b in readers]
    for layer in range(model.config.n_layer):
        later_readers = [factors for reader_layer, factors in reader_factors if reader_layer > layer]
        if not later_readers:
            continue
        for head in range(model.config.n_head):
            writer = _composition_factors(model, (layer, head), reader=False)
            scores[layer, head] = float(torch.stack([
                _composition_score(writer, reader) for reader in later_readers
            ]).mean())
    return scores


def rank_heads_qcomp(
    q_scores: np.ndarray, copy_scores: dict[str, np.ndarray],
) -> list[tuple[int, int]]:
    """先按 Q 组合分降序，再把 NaN 头按 OV 复制分顺序附在末尾。"""
    copy_ranking = rank_heads(copy_scores)
    if q_scores.shape != np.asarray(copy_scores["score"]).shape:
        raise ValueError("Q 组合分与 OV 复制分的形状须一致。")
    finite_heads = sorted(
        (head for head in copy_ranking if not np.isnan(q_scores[head])),
        key=lambda head: (-q_scores[head], head),
    )
    return finite_heads + [head for head in copy_ranking if np.isnan(q_scores[head])]


__all__ = [
    "COPY_NORM_EPS",
    "copy_scores",
    "rank_heads",
    "composition_matrix",
    "q_composition_scores",
    "rank_heads_qcomp",
]
