"""IOI 诊断模块：D1 部分消融曲线、D2 备份补位、D3 清零敏感性（DESIGN.md 5.18 节）。"""

from __future__ import annotations

import itertools
import math
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from wspb.ioi import K, REFERENCE_SET, WANG_CLASSES, head_str
from wspb.ioi.model import IOIRunner, head_dla, mean_dla


def partial_curve(
    runner: IOIRunner,
    reference_set: Sequence[tuple[int, int]] = REFERENCE_SET,
    *,
    seed: int = 20261127,
    max_subsets: int = 50,
    mode: str = "mean",
    nm_heads: Sequence[tuple[int, int]] | None = None,
) -> dict:
    """D1 部分消融曲线：对参考集 G 中大小为 j=1..|G| 的子集测 Δ 与 ρ = Δ/Δ(G)。"""
    ref_list = [tuple(h) for h in reference_set]
    if not ref_list:
        raise ValueError("reference_set 不能为空。")
    forwards_before = runner.n_forwards

    ld_clean = float(runner.run(frozenset(), mode=mode).ld.mean())
    ld_g = float(runner.run(frozenset(ref_list), mode=mode).ld.mean())
    delta_g = ld_clean - ld_g

    rng = np.random.default_rng(seed)
    by_j: dict[str, dict] = {}
    single_heads: list[dict] = []

    for j in range(1, len(ref_list) + 1):
        all_combos = list(itertools.combinations(ref_list, j))
        n_total = len(all_combos)
        if j == 1 or n_total <= max_subsets:
            chosen = all_combos
        else:
            idxs = sorted(int(i) for i in rng.choice(n_total, size=max_subsets, replace=False))
            chosen = [all_combos[i] for i in idxs]

        sub_records: list[dict] = []
        deltas: list[float] = []
        rhos: list[float] = []
        for sub in chosen:
            ld_sub = float(runner.run(frozenset(sub), mode=mode).ld.mean())
            delta = ld_clean - ld_sub
            rho = float(delta / delta_g) if delta_g != 0 else float("nan")
            sub_records.append(
                {
                    "heads": [head_str(h) for h in sub],
                    "delta": float(delta),
                    "rho": rho,
                }
            )
            deltas.append(float(delta))
            rhos.append(rho)
            if j == 1:
                single_heads.append(
                    {
                        "head": head_str(sub[0]),
                        "delta": float(delta),
                        "rho": rho,
                    }
                )

        by_j[str(j)] = {
            "j": j,
            "n_subsets": len(chosen),
            "n_total": n_total,
            "delta_median": float(np.median(deltas)),
            "delta_min": float(np.min(deltas)),
            "delta_max": float(np.max(deltas)),
            "rho_median": float(np.median(rhos)),
            "rho_min": float(np.min(rhos)),
            "rho_max": float(np.max(rhos)),
            "subsets": sub_records,
        }

    sum_single_delta = float(sum(item["delta"] for item in single_heads))
    additivity_ratio = float(sum_single_delta / delta_g) if delta_g != 0 else float("nan")

    # NM 三个头的全部 7 个非空子集（自动校验是否在模型维度内）
    if nm_heads is None:
        default_nm = WANG_CLASSES["name_mover"]
        valid_nm = [
            h
            for h in default_nm
            if 0 <= h[0] < runner.n_layers and 0 <= h[1] < runner.n_heads
        ]
        nm_list = valid_nm if len(valid_nm) == len(default_nm) else []
    else:
        nm_list = [tuple(h) for h in nm_heads]

    nm_subsets: list[dict] = []
    for r in range(1, len(nm_list) + 1):
        for sub in itertools.combinations(nm_list, r):
            ld_sub = float(runner.run(frozenset(sub), mode=mode).ld.mean())
            delta = ld_clean - ld_sub
            rho = float(delta / delta_g) if delta_g != 0 else float("nan")
            nm_subsets.append(
                {
                    "heads": [head_str(h) for h in sub],
                    "delta": float(delta),
                    "rho": rho,
                }
            )

    return {
        "mode": mode,
        "seed": int(seed),
        "max_subsets": int(max_subsets),
        "reference_set": [head_str(h) for h in ref_list],
        "ld_clean": ld_clean,
        "ld_g": ld_g,
        "delta_g": delta_g,
        "single_heads": single_heads,
        "sum_single_delta": sum_single_delta,
        "additivity_ratio": additivity_ratio,
        "by_j": by_j,
        "nm_subsets": nm_subsets,
        "n_forwards": int(runner.n_forwards - forwards_before),
    }


def backup_compensation(
    runner: IOIRunner,
    mode: str = "mean",
    *,
    nm_heads: Sequence[tuple[int, int]] = WANG_CLASSES["name_mover"],
    backup_heads: Sequence[tuple[int, int]] = WANG_CLASSES["backup_name_mover"],
    neg_heads: Sequence[tuple[int, int]] = WANG_CLASSES["negative_name_mover"],
) -> dict:
    """D2 备份补位诊断：按 ABBA / BABA 两半计算 Δ(NM)、DE(NM)、R 与逐头 DLA。"""
    if mode not in ("mean", "zero"):
        raise ValueError(f"不支持的消融模式: {mode!r}")

    nm_list = [tuple(h) for h in nm_heads]
    backup_list = [tuple(h) for h in backup_heads]
    neg_list = [tuple(h) for h in neg_heads]

    forwards_before = runner.n_forwards
    clean_res = runner.run(frozenset(), mode=mode, capture=True)
    nm_res = runner.run(frozenset(nm_list), mode=mode, capture=True)
    assert clean_res.z_last is not None and clean_res.resid_last is not None
    assert nm_res.z_last is not None and nm_res.resid_last is not None

    io_tokens = [p.io_token for p in runner.dataset]
    s_tokens = [p.s_token for p in runner.dataset]

    dla_clean = head_dla(runner.model, clean_res.z_last, clean_res.resid_last, io_tokens, s_tokens)
    dla_nm = head_dla(runner.model, nm_res.z_last, nm_res.resid_last, io_tokens, s_tokens)
    if mode == "mean":
        dla_ref = mean_dla(runner.model, runner, clean_res.resid_last, io_tokens, s_tokens)
    else:
        # 清零模式下参照 DLA 为 0，即 DE(NM) = sum_{h in NM} DLA_h(干净)
        dla_ref = np.zeros_like(dla_clean)

    split_indices: dict[str, list[int]] = {
        "ABBA": [i for i, p in enumerate(runner.dataset) if p.order == "ABBA"],
        "BABA": [i for i, p in enumerate(runner.dataset) if p.order == "BABA"],
    }

    tracked: list[tuple[str, tuple[int, int]]] = [
        *[("name_mover", h) for h in nm_list],
        *[("backup_name_mover", h) for h in backup_list],
        *[("negative_name_mover", h) for h in neg_list],
    ]

    splits_out: dict[str, dict] = {}
    for split_name, idxs in split_indices.items():
        if not idxs:
            continue
        idx_arr = np.asarray(idxs, dtype=np.int64)
        ld_clean_val = float(clean_res.ld[idx_arr].mean())
        ld_nm_val = float(nm_res.ld[idx_arr].mean())
        delta_nm = ld_clean_val - ld_nm_val
        de_nm = float(
            sum(
                float((dla_clean[idx_arr, l, h] - dla_ref[idx_arr, l, h]).mean())
                for l, h in nm_list
            )
        )
        r_comp = float(1.0 - delta_nm / de_nm) if de_nm != 0 else float("nan")
        backup_gain = float(
            sum(
                float((dla_nm[idx_arr, l, h] - dla_clean[idx_arr, l, h]).mean())
                for l, h in backup_list
            )
        )
        per_head = []
        for role, (l, h) in tracked:
            d_c = float(dla_clean[idx_arr, l, h].mean())
            d_a = float(dla_nm[idx_arr, l, h].mean())
            d_r = float(dla_ref[idx_arr, l, h].mean())
            per_head.append(
                {
                    "head": head_str((l, h)),
                    "role": role,
                    "dla_clean": d_c,
                    "dla_after_nm": d_a,
                    "dla_ref": d_r,
                    "dla_diff": d_a - d_c,
                }
            )
        splits_out[split_name] = {
            "n_prompts": len(idxs),
            "ld_clean": ld_clean_val,
            "ld_nm": ld_nm_val,
            "delta_nm": delta_nm,
            "de_nm": de_nm,
            "R": r_comp,
            "backup_dla_gain": backup_gain,
            "per_head": per_head,
        }

    return {
        "mode": mode,
        "splits": splits_out,
        "n_forwards": int(runner.n_forwards - forwards_before),
    }


def zero_sensitivity(
    runner: IOIRunner,
    mean_single_deltas: Mapping[tuple[int, int], float] | None = None,
    *,
    reference_set: Sequence[tuple[int, int]] = REFERENCE_SET,
    k: int = K,
    include_backup: bool = True,
    nm_heads: Sequence[tuple[int, int]] = WANG_CLASSES["name_mover"],
    backup_heads: Sequence[tuple[int, int]] = WANG_CLASSES["backup_name_mover"],
    neg_heads: Sequence[tuple[int, int]] = WANG_CLASSES["negative_name_mover"],
) -> dict:
    """D3 清零敏感性：清零单头扫描、Δ(G)、与均值版的秩相关与前 k 重合、清零版 D2。"""
    forwards_before = runner.n_forwards
    all_heads = [(l, h) for l in range(runner.n_layers) for h in range(runner.n_heads)]
    k_eff = min(int(k), len(all_heads))

    # 若需要清零版 D2，先跑以复用其空集合基线缓存（不重复跑干净前向）
    backup_zero: dict | None = None
    if include_backup:
        valid_d2 = all(
            0 <= l < runner.n_layers and 0 <= h < runner.n_heads
            for l, h in (*nm_heads, *backup_heads, *neg_heads)
        )
        if valid_d2:
            backup_zero = backup_compensation(
                runner,
                mode="zero",
                nm_heads=nm_heads,
                backup_heads=backup_heads,
                neg_heads=neg_heads,
            )

    ld_clean = float(runner.run(frozenset(), mode="zero").ld.mean())
    zero_deltas: dict[tuple[int, int], float] = {}
    for h in all_heads:
        ld_h = float(runner.run(frozenset((h,)), mode="zero").ld.mean())
        zero_deltas[h] = ld_clean - ld_h

    ref_list = [tuple(h) for h in reference_set]
    ld_g_zero = float(runner.run(frozenset(ref_list), mode="zero").ld.mean())
    delta_g_zero = ld_clean - ld_g_zero

    # 均值版单头降幅优先取传入值，不重复前向
    if mean_single_deltas is None:
        ld_clean_mean = float(runner.run(frozenset(), mode="mean").ld.mean())
        mean_deltas = {
            h: ld_clean_mean - float(runner.run(frozenset((h,)), mode="mean").ld.mean())
            for h in all_heads
        }
    else:
        mean_deltas = {h: float(mean_single_deltas[h]) for h in all_heads}

    zero_vec = np.array([zero_deltas[h] for h in all_heads], dtype=np.float64)
    mean_vec = np.array([mean_deltas[h] for h in all_heads], dtype=np.float64)
    sp = spearmanr(zero_vec, mean_vec)
    spearman_rho = float(sp.statistic) if not math.isnan(float(sp.statistic)) else float("nan")
    spearman_p = float(sp.pvalue) if not math.isnan(float(sp.pvalue)) else float("nan")

    top_k_zero = sorted(all_heads, key=lambda h: (-zero_deltas[h], h[0], h[1]))[:k_eff]
    top_k_mean = sorted(all_heads, key=lambda h: (-mean_deltas[h], h[0], h[1]))[:k_eff]
    common = sorted(set(top_k_zero) & set(top_k_mean))

    return {
        "mode": "zero",
        "ld_clean": ld_clean,
        "ld_g_zero": ld_g_zero,
        "delta_g_zero": delta_g_zero,
        "single_deltas_zero": {head_str(h): float(zero_deltas[h]) for h in all_heads},
        "spearman_rho": spearman_rho,
        "spearman_pvalue": spearman_p,
        "k": k_eff,
        "top_k_zero": [head_str(h) for h in top_k_zero],
        "top_k_mean": [head_str(h) for h in top_k_mean],
        "top_k_overlap": len(common),
        "top_k_common": [head_str(h) for h in common],
        "backup_zero": backup_zero,
        "n_forwards": int(runner.n_forwards - forwards_before),
    }


__all__ = [
    "partial_curve",
    "backup_compensation",
    "zero_sensitivity",
]
