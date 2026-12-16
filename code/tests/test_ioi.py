"""GPT-2 small IOI 找头子包与脚本的单元测试（不加载真实 GPT-2 权重）。"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from wspb.ioi import (
    H,
    K,
    REFERENCE_SET,
    WANG_CLASSES,
    head_str,
    head_wang_class,
    parse_head,
)
from wspb.ioi.data import (
    CANDIDATE_NAMES,
    CANDIDATE_OBJECTS,
    CANDIDATE_PLACES,
    TEMPLATES,
    assert_aligned_templates,
    build_abc_dataset,
    build_ioi_dataset,
    filter_single_token,
    group_by_template,
)
from wspb.ioi.diagnostics import backup_compensation, partial_curve, zero_sensitivity
from wspb.ioi.methods import (
    BudgetExhausted,
    IOIOracle,
    SyntheticOracle,
    group_split,
    scan_greedy,
    scan_topk,
    weight_score,
)
from wspb.ioi.model import IOIRunner, head_dla, mean_dla
from wspb.ioi.verdicts import (
    PAPER_BRANCH_FAIL,
    PAPER_BRANCH_HOLD,
    PAPER_BRANCH_PARTIAL,
    PAPER_BRANCH_UNKNOWN,
    PREREG_SHA256,
    check_c0,
    check_i1,
    check_i2,
    check_m1,
    check_m2,
    check_m3,
    check_m4,
    paper_wording_branch,
)
from wspb.ioi.weights import COPY_NORM_EPS, copy_scores, rank_heads

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_ioi  # noqa: E402
import run_ioi  # noqa: E402


# ---- 桩分词器与随机初始化小模型 ----


class StubTokenizer:
    """按词和标点切分的确定性桩分词器；可把指定词故意拆成多 token。"""

    def __init__(self, multi_token_words: set[str] | None = None) -> None:
        self.multi_token_words = set(multi_token_words or ())
        self.bos_id = 0
        self._vocab: dict[str, int] = {"<bos>": 0, "<unk>": 1}
        # 预先注册模板词、标点与全部候选词
        fixed_words = set()
        for tmpl in TEMPLATES:
            cleaned = re.sub(r"\{[A-Z0-9_]+\}", " ", tmpl)
            for tok in re.findall(r"[A-Za-z]+|[.,]", cleaned):
                fixed_words.add(tok)
        all_words = sorted(fixed_words) + list(CANDIDATE_NAMES) + list(CANDIDATE_PLACES) + list(CANDIDATE_OBJECTS)
        for w in all_words:
            if w in self.multi_token_words:
                self._add(w + "_p1")
                self._add(w + "_p2")
            else:
                self._add(w)

    def _add(self, token: str) -> int:
        if token not in self._vocab:
            self._vocab[token] = len(self._vocab)
        return self._vocab[token]

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for tok in re.findall(r"[A-Za-z]+|[.,]", text):
            if tok in self.multi_token_words:
                ids.append(self._vocab[tok + "_p1"])
                ids.append(self._vocab[tok + "_p2"])
            else:
                ids.append(self._vocab.get(tok, 1))
        return ids


@pytest.fixture(scope="module")
def tiny_env():
    """固定随机种子的 2 层 × 4 头 × 32 维小 GPT-2 模型、桩分词器与小型数据集。"""
    tok = StubTokenizer(multi_token_words={"Victoria", "restaurant", "basketball"})
    names = filter_single_token(tok.encode, CANDIDATE_NAMES)[:12]
    places = filter_single_token(tok.encode, CANDIDATE_PLACES)[:6]
    objects = filter_single_token(tok.encode, CANDIDATE_OBJECTS)[:6]

    torch.manual_seed(12345)
    config = GPT2Config(
        vocab_size=tok.vocab_size,
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=4,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = GPT2LMHeadModel(config)
    # 给各偏置与 ln_f 参数赋非零随机值，严格考验 DLA 分解与无偏置复制分公式
    with torch.no_grad():
        model.transformer.ln_f.weight.uniform_(0.6, 1.4)
        model.transformer.ln_f.bias.normal_(0.0, 0.3)
        for block in model.transformer.h:
            block.ln_1.weight.uniform_(0.6, 1.4)
            block.ln_1.bias.normal_(0.0, 0.2)
            block.ln_2.weight.uniform_(0.6, 1.4)
            block.ln_2.bias.normal_(0.0, 0.2)
            block.attn.c_proj.bias.normal_(0.0, 0.2)
            block.attn.c_attn.bias.normal_(0.0, 0.2)
            block.mlp.c_fc.bias.normal_(0.0, 0.2)
            block.mlp.c_proj.bias.normal_(0.0, 0.2)
    model.eval()

    ioi_prompts = build_ioi_dataset(
        tok.encode, tok.bos_id, seed=0, per_cell=2, names=names, places=places, objects=objects
    )
    abc_prompts = build_abc_dataset(
        tok.encode, tok.bos_id, seed=1000, per_template=4, names=names, places=places, objects=objects
    )
    return model, tok, names, places, objects, ioi_prompts, abc_prompts


# ---- 1. 常量与数据 ----


def test_constants_and_head_helpers() -> None:
    assert H == 144
    assert K == 11
    assert len(REFERENCE_SET) == 11
    assert REFERENCE_SET == WANG_CLASSES["name_mover"] + WANG_CLASSES["backup_name_mover"]
    # Wang 7 类互不重叠
    all_wang = [h for heads in WANG_CLASSES.values() for h in heads]
    assert len(all_wang) == len(set(all_wang)) == 26
    assert head_str((9, 9)) == "9.9"
    assert parse_head("10.0") == (10, 0)
    assert head_wang_class((9, 9)) == "name_mover"
    assert head_wang_class((0, 0)) is None
    with pytest.raises(ValueError):
        parse_head("bad")
    with pytest.raises(ValueError):
        parse_head("-1.0")


def test_data_generation_and_invariants() -> None:
    tok = StubTokenizer(multi_token_words={"Victoria", "Rebecca", "restaurant", "basketball"})
    names = filter_single_token(tok.encode, CANDIDATE_NAMES)
    places = filter_single_token(tok.encode, CANDIDATE_PLACES)
    objects = filter_single_token(tok.encode, CANDIDATE_OBJECTS)

    # filter_single_token 剔除多 token 词并保留原序
    assert "Victoria" not in names and "Rebecca" not in names
    assert len(names) == len(CANDIDATE_NAMES) - 2
    assert names[:3] == ["Mary", "John", "Tom"]
    assert "restaurant" not in places and len(places) == len(CANDIDATE_PLACES) - 1
    assert "basketball" not in objects and len(objects) == len(CANDIDATE_OBJECTS) - 1

    # 未传入筛选清单时报错
    with pytest.raises(ValueError, match="filter_single_token"):
        build_ioi_dataset(tok.encode, tok.bos_id, seed=0)
    with pytest.raises(ValueError, match="filter_single_token"):
        build_abc_dataset(tok.encode, tok.bos_id, seed=1000, names=names)

    ioi = build_ioi_dataset(
        tok.encode, tok.bos_id, seed=0, per_cell=32, names=names, places=places, objects=objects
    )
    abc = build_abc_dataset(
        tok.encode, tok.bos_id, seed=1000, per_template=64, names=names, places=places, objects=objects
    )
    assert len(ioi) == 512
    assert len(abc) == 512

    # 同模板长度在 ABBA、BABA、ABC 间严格对齐
    lengths = assert_aligned_templates(ioi, abc)
    assert set(lengths.keys()) == set(range(8))

    # 每模板 × 顺序恰好 32 条；名字位置与 IO、S 严格对应
    counts: dict[tuple[int, str], int] = {}
    for p in ioi:
        counts[(p.template_idx, p.order)] = counts.get((p.template_idx, p.order), 0) + 1
        assert p.token_ids[0] == tok.bos_id
        assert p.io_name != p.s_name
        assert p.c_name is None
        assert p.io_token == tok.encode(" " + p.io_name)[0]
        assert p.s_token == tok.encode(" " + p.s_name)[0]
        if p.order == "ABBA":
            assert f"{p.io_name} and {p.s_name}" in p.text
            assert p.text.count(p.s_name) >= 2
        else:
            assert p.order == "BABA"
            assert f"{p.s_name} and {p.io_name}" in p.text
            assert p.text.count(p.s_name) >= 2
    assert len(counts) == 16
    assert all(c == 32 for c in counts.values())

    # ABC 三名互异且每模板 64 条
    abc_groups = group_by_template(abc)
    assert len(abc_groups) == 8
    assert all(len(idxs) == 64 for idxs in abc_groups.values())
    for p in abc:
        assert p.order == "ABC"
        assert p.c_name is not None
        assert len({p.io_name, p.s_name, p.c_name}) == 3
        assert f"{p.io_name} and {p.s_name}" in p.text

    # 固定种子可复现，换种子有差异
    ioi_again = build_ioi_dataset(
        tok.encode, tok.bos_id, seed=0, per_cell=32, names=names, places=places, objects=objects
    )
    ioi_other = build_ioi_dataset(
        tok.encode, tok.bos_id, seed=1, per_cell=32, names=names, places=places, objects=objects
    )
    assert ioi == ioi_again
    assert ioi != ioi_other


# ---- 2. 钩子与前向 ----


def _direct_model_ld(model: GPT2LMHeadModel, prompts) -> np.ndarray:
    out_ld = np.empty(len(prompts), dtype=np.float64)
    with torch.inference_mode():
        for i, p in enumerate(prompts):
            ids = torch.tensor([p.token_ids], dtype=torch.long)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1]
            out_ld[i] = float((logits[p.io_token] - logits[p.s_token]).item())
    return out_ld


def test_hooks_mean_zero_cleanup_and_target_module(tiny_env) -> None:
    model, _tok, _names, _places, _objects, ioi_prompts, abc_prompts = tiny_env

    ld_direct_before = _direct_model_ld(model, ioi_prompts)
    runner = IOIRunner(model, ioi_prompts, abc_prompts, device="cpu")
    means = runner.compute_means()
    assert runner.n_mean_forwards == 1
    assert set(means.keys()) == set(range(8))
    for t_idx, m in means.items():
        t_len = len(ioi_prompts[group_by_template(ioi_prompts)[t_idx][0]].token_ids)
        assert tuple(m.shape) == (2, t_len, 4, 8)

    # 空集合 run 与不挂钩前向 LD 一致（< 1e-5）
    clean_res = runner.run(frozenset(), mode="mean", capture=True)
    assert np.max(np.abs(clean_res.ld - ld_direct_before)) < 1e-5
    assert clean_res.z_last is not None and clean_res.resid_last is not None
    assert clean_res.z_last.shape == (len(ioi_prompts), 2, 4, 8)
    assert clean_res.resid_last.shape == (len(ioi_prompts), 32)

    # 均值消融层 0 头 2：被消融头 z 等于模板均值，同层其他头 z 不变
    mean_res = runner.run(frozenset([(0, 2)]), mode="mean", capture=True)
    assert mean_res.z_last is not None
    for i, p in enumerate(ioi_prompts):
        expected_z = means[p.template_idx][0, -1, 2, :].cpu().numpy()
        assert np.allclose(mean_res.z_last[i, 0, 2, :], expected_z, atol=1e-5)
    for other_h in (0, 1, 3):
        assert np.allclose(
            mean_res.z_last[:, 0, other_h, :], clean_res.z_last[:, 0, other_h, :], atol=1e-5
        )
    # 消融第 0 层头会影响最终 LD
    assert not np.allclose(mean_res.ld, clean_res.ld, atol=1e-6)

    # 清零消融层 1 头 1：该头 z 为 0，同层其他头 z 不变
    zero_res = runner.run(frozenset([(1, 1)]), mode="zero", capture=True)
    assert zero_res.z_last is not None
    assert np.allclose(zero_res.z_last[:, 1, 1, :], 0.0, atol=1e-6)
    for other_h in (0, 2, 3):
        assert np.allclose(
            zero_res.z_last[:, 1, other_h, :], clean_res.z_last[:, 1, other_h, :], atol=1e-5
        )

    # 仅挂 attn.c_proj、不挂 mlp.c_proj（通过前向期间的观察钩子验证）
    observed: list[tuple[int, int]] = []

    def spy_mlp(_module, _args, _out):
        for blk in model.transformer.h:
            # 观察期只检查 pre-hook 计数（本 spy 挂在 forward_hook 上）
            observed.append((len(blk.attn.c_proj._forward_pre_hooks), len(blk.mlp.c_proj._forward_pre_hooks)))

    spy_handle = model.transformer.h[0].mlp.c_proj.register_forward_hook(spy_mlp)
    try:
        runner.run(frozenset([(0, 0)]), mode="zero", capture=False, use_cache=False)
    finally:
        spy_handle.remove()
    assert observed and all(attn_n == 1 and mlp_n == 0 for attn_n, mlp_n in observed)

    # 钩子摘干净且之后干净前向与最初完全一致
    for blk in model.transformer.h:
        assert len(blk.attn.c_proj._forward_pre_hooks) == 0
        assert len(blk.attn.c_proj._forward_hooks) == 0
        assert len(blk.mlp.c_proj._forward_pre_hooks) == 0
        assert len(blk.mlp.c_proj._forward_hooks) == 0
    assert len(model.transformer.ln_f._forward_pre_hooks) == 0
    ld_direct_after = _direct_model_ld(model, ioi_prompts)
    assert np.max(np.abs(ld_direct_after - ld_direct_before)) < 1e-6

    # 缓存命中不增加 n_forwards，且返回副本不污染缓存
    fw_before = runner.n_forwards
    r1 = runner.run(frozenset([(0, 2)]), mode="mean", capture=False)
    fw_mid = runner.n_forwards
    r1.ld[:] = -999.0
    r2 = runner.run(frozenset([(0, 2)]), mode="mean", capture=False)
    assert fw_mid == fw_before  # 先前 capture=True 已缓存
    assert runner.n_forwards == fw_mid
    assert np.allclose(r2.ld, mean_res.ld)


# ---- 3. DLA 精确分解与诊断 ----


def test_dla_exact_decomposition_and_diagnostics(tiny_env) -> None:
    model, _tok, _names, _places, _objects, ioi_prompts, abc_prompts = tiny_env
    runner = IOIRunner(model, ioi_prompts, abc_prompts, device="cpu")
    runner.compute_means()

    # 捕获各非头残差贡献（wte+wpe、每层 attn.c_proj.bias、每层 MLP 输出）
    n_prompts = len(ioi_prompts)
    d_model = int(model.config.n_embd)
    embed_last = np.empty((n_prompts, d_model), dtype=np.float64)
    mlp_last = np.zeros((n_prompts, d_model), dtype=np.float64)

    with torch.inference_mode():
        for _t_idx, idxs in group_by_template(ioi_prompts).items():
            toks = torch.tensor([ioi_prompts[i].token_ids for i in idxs], dtype=torch.long)
            pos = torch.arange(toks.shape[1], dtype=torch.long).unsqueeze(0)
            emb = model.transformer.wte(toks) + model.transformer.wpe(pos)
            idx_arr = np.asarray(idxs, dtype=np.int64)
            embed_last[idx_arr] = emb[:, -1, :].numpy().astype(np.float64)

            batch_mlp = [torch.zeros((len(idxs), d_model))]
            handles = []

            def make_mlp_hook():
                def hook(_mod, _inp, out):
                    batch_mlp[0] = batch_mlp[0] + out[:, -1, :].detach().cpu()

                return hook

            try:
                for blk in model.transformer.h:
                    handles.append(blk.mlp.register_forward_hook(make_mlp_hook()))
                model.transformer(input_ids=toks, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            mlp_last[idx_arr] = batch_mlp[0].numpy().astype(np.float64)

    clean = runner.run(frozenset(), mode="mean", capture=True)
    assert clean.z_last is not None and clean.resid_last is not None
    io_tokens = [p.io_token for p in ioi_prompts]
    s_tokens = [p.s_token for p in ioi_prompts]

    dla_heads = head_dla(model, clean.z_last, clean.resid_last, io_tokens, s_tokens)
    assert dla_heads.shape == (n_prompts, 2, 4)

    # 非头部分 DLA（共用同一次前向的 ln_f 尺度 sigma）
    resid_arr = clean.resid_last.astype(np.float64)
    eps = float(model.transformer.ln_f.eps)
    sigma = np.sqrt(np.var(resid_arr, axis=-1, keepdims=True) + eps)
    gamma_f = model.transformer.ln_f.weight.detach().numpy().astype(np.float64)
    beta_f = model.transformer.ln_f.bias.detach().numpy().astype(np.float64)
    lm_w = model.lm_head.weight.detach().numpy().astype(np.float64)
    w_diff = lm_w[np.asarray(io_tokens)] - lm_w[np.asarray(s_tokens)]
    proj = (w_diff * gamma_f[None, :]) / sigma

    def vec_dla(v: np.ndarray) -> np.ndarray:
        return np.einsum("nm,nm->n", v - v.mean(axis=-1, keepdims=True), proj)

    attn_bias_sum = sum(
        blk.attn.c_proj.bias.detach().numpy().astype(np.float64)
        for blk in model.transformer.h
    )
    attn_bias_mat = np.broadcast_to(attn_bias_sum[None, :], (n_prompts, d_model))

    non_head_dla = (
        vec_dla(embed_last)
        + vec_dla(attn_bias_mat)
        + vec_dla(mlp_last)
        + np.einsum("m,nm->n", beta_f, w_diff)
    )
    reconstructed_ld = dla_heads.sum(axis=(1, 2)) + non_head_dla
    assert np.max(np.abs(reconstructed_ld - clean.ld)) < 1e-4

    # mean_dla 与把参照集均值直接送入 head_dla 一致
    m_dla = mean_dla(model, runner, clean.resid_last)
    assert m_dla.shape == (n_prompts, 2, 4)
    # 均值消融层 1 头 3 后，在干净 sigma 下该头 DLA 应等于 mean_dla[:, 1, 3]
    ab_res = runner.run(frozenset([(1, 3)]), mode="mean", capture=True)
    assert ab_res.z_last is not None
    dla_with_clean_sigma = head_dla(model, ab_res.z_last, clean.resid_last, io_tokens, s_tokens)
    assert np.allclose(dla_with_clean_sigma[:, 1, 3], m_dla[:, 1, 3], atol=1e-5)

    # 诊断模块（D1、D2 mean/zero、D3）在小模型上跑通
    small_ref = [(0, 0), (0, 1), (1, 0), (1, 1)]
    d1 = partial_curve(runner, small_ref, seed=20261127, max_subsets=5, mode="mean", nm_heads=[(1, 0), (1, 1)])
    assert set(d1["by_j"].keys()) == {"1", "2", "3", "4"}
    assert len(d1["nm_subsets"]) == 3  # 2^2 - 1

    d2_mean = backup_compensation(
        runner, mode="mean", nm_heads=[(1, 0)], backup_heads=[(1, 1), (1, 2)], neg_heads=[(1, 3)]
    )
    assert set(d2_mean["splits"].keys()) == {"ABBA", "BABA"}
    d2_zero = backup_compensation(
        runner, mode="zero", nm_heads=[(1, 0)], backup_heads=[(1, 1), (1, 2)], neg_heads=[(1, 3)]
    )
    # 清零模式下 DE(NM) = sum DLA_h(干净)
    abba_z = d2_zero["splits"]["ABBA"]
    nm_row = [r for r in abba_z["per_head"] if r["role"] == "name_mover"][0]
    assert np.isclose(abba_z["de_nm"], nm_row["dla_clean"], atol=1e-6)

    # D3 传入均值单头降幅时不额外触发 mean 前向
    mean_singles = {(l, h): float(l * 4 + h) * 0.1 for l in range(2) for h in range(4)}
    d3 = zero_sensitivity(
        runner,
        mean_single_deltas=mean_singles,
        reference_set=small_ref,
        k=3,
        include_backup=True,
        nm_heads=[(1, 0)],
        backup_heads=[(1, 1)],
        neg_heads=[(1, 3)],
    )
    assert d3["k"] == 3
    assert 0 <= d3["top_k_overlap"] <= 3
    assert d3["backup_zero"] is not None


# ---- 4. 预言机计数 ----


def test_oracle_counting_synthetic_and_ioi(tiny_env) -> None:
    model, _tok, _names, _places, _objects, ioi_prompts, abc_prompts = tiny_env

    # (a) SyntheticOracle 计数规则
    syn = SyntheticOracle(lambda s: 5.0 - float(len(s)), n_layers=2, n_heads=4, s_max=2, budget=3)
    syn.query(())
    syn.query([(0, 1), (0, 0)])
    # 重复查询照计
    syn.query([(0, 0), (0, 1)])
    assert syn.n_queries == 3
    assert syn.log[1]["heads"] == ["0.0", "0.1"]  # 已按 (layer, head) 排序

    # 超过 s_max 抛 ValueError 且不计数（先用新 oracle 验证）
    syn2 = SyntheticOracle(lambda s: 1.0, n_layers=2, n_heads=4, s_max=2, budget=5)
    with pytest.raises(ValueError):
        syn2.query([(0, 0), (0, 1), (0, 2)])
    with pytest.raises(ValueError):
        syn2.query([(9, 0)])  # 越界头
    assert syn2.n_queries == 0
    assert syn2.log == []

    # 预算用完抛 BudgetExhausted，方法捕获并记失败且 n_queries == budget
    syn_small = SyntheticOracle(lambda s: 1.0, n_layers=2, n_heads=4, s_max=2, budget=4)
    res_exhausted = scan_topk(syn_small, delta_star=0.5, k=2)
    assert res_exhausted.success is False
    assert res_exhausted.n_queries == 4
    assert len(res_exhausted.query_log) == 4

    # (b) 小模型上的 IOIOracle 计数规则
    runner = IOIRunner(model, ioi_prompts, abc_prompts, device="cpu")
    runner.compute_means()
    oracle = IOIOracle(runner, mode="mean", s_max=2, budget=3)
    fw0 = runner.n_forwards
    oracle.query(())
    oracle.query(())  # 缓存命中，但查询计数照加
    assert oracle.n_queries == 2
    assert runner.n_forwards == fw0 + 1

    with pytest.raises(ValueError):
        oracle.query([(0, 0), (0, 1), (0, 2)])
    assert oracle.n_queries == 2  # 未计入

    oracle.query([(1, 0), (0, 3)])
    assert oracle.n_queries == 3
    assert oracle.log[-1]["heads"] == ["0.3", "1.0"]

    with pytest.raises(BudgetExhausted):
        oracle.query(())
    assert oracle.n_queries == 3


# ---- 5. 四个找头方法（12×12 SyntheticOracle） ----


def test_methods_additive_sparse() -> None:
    targets = set(REFERENCE_SET)  # 11 个头
    weights = {h: 0.4 + 0.05 * i for i, h in enumerate(REFERENCE_SET)}

    def fn(ab: frozenset[tuple[int, int]]) -> float:
        return 10.0 - sum(weights[h] for h in ab if h in targets)

    delta_g = 10.0 - fn(frozenset(targets))
    delta_star = 0.9 * delta_g

    # scan_topk 成功且恰好 146 次查询
    o_topk = SyntheticOracle(fn, n_layers=12, n_heads=12, s_max=K, budget=2000)
    r_topk = scan_topk(o_topk, delta_star, k=K)
    assert r_topk.success is True
    assert r_topk.n_queries == 146
    assert len(r_topk.final_set) == K
    assert {parse_head(h) for h in r_topk.final_set} == targets

    # group_split 在 s = 11、22、44 均成功，且单次查询绝不超 s、最终集合 ≤ k
    for s_val in (11, 22, 44):
        o_gs = SyntheticOracle(fn, n_layers=12, n_heads=12, s_max=s_val, budget=2000)
        r_gs = group_split(o_gs, delta_star, s=s_val, seed=0, k=K)
        assert r_gs.success is True
        assert len(r_gs.final_set) <= K
        assert r_gs.final_delta is not None and r_gs.final_delta >= delta_star
        assert all(len(entry["heads"]) <= s_val for entry in r_gs.query_log)
        assert r_gs.n_queries == len(r_gs.query_log)


def test_methods_pure_redundancy_group_only() -> None:
    # 只有 4 个头全部同时消融时 LD 才降 5.0，否则毫无信号
    red_group = frozenset([(9, 9), (9, 6), (10, 0), (10, 1)])

    def fn(ab: frozenset[tuple[int, int]]) -> float:
        return 0.0 if red_group.issubset(ab) else 5.0

    delta_star = 4.5

    o_topk = SyntheticOracle(fn, n_layers=12, n_heads=12, s_max=K, budget=2000)
    r_topk = scan_topk(o_topk, delta_star, k=K)
    assert r_topk.success is False
    assert r_topk.n_queries == 146

    o_greedy = SyntheticOracle(fn, n_layers=12, n_heads=12, s_max=K, budget=2000)
    r_greedy = scan_greedy(o_greedy, delta_star, k=K)
    assert r_greedy.success is False
    # 每轮全 0 降幅，同降幅取 (layer, head) 升序最前者，依次选中 (0,0)..(0,10)
    assert r_greedy.final_set == [f"0.{i}" for i in range(K)]
    expected_q = 1 + sum(144 - r for r in range(K))
    assert r_greedy.n_queries == expected_q
    assert all(len(entry["heads"]) <= K for entry in r_greedy.query_log)


def test_methods_backup_compensation_greedy_wins() -> None:
    # 主头 m1、m2，备份头 b1、b2；仅当消融了主头后，备份头的效应才显露出来
    m1, m2 = (9, 9), (9, 6)
    b1, b2 = (10, 1), (10, 2)
    decoys = [(0, i) for i in range(11)]  # 11 个轻微正效应的干扰头

    def fn(ab: frozenset[tuple[int, int]]) -> float:
        ld = 10.0
        # 干扰头各 0.35（11 个合计 3.85 < delta_star=7.0）
        for d in decoys:
            if d in ab:
                ld -= 0.35
        # 主头 m1、m2 单独消融时被备份头补回，各自只显露 0.2（低于干扰头 0.35）
        if m1 in ab:
            ld -= 0.2
        if m2 in ab:
            ld -= 0.2
        # 当 m1、m2 都被消融后，同时消融 b1 或 b2 才露出巨大降幅；全部四个消融共降 8.0
        if m1 in ab and b1 in ab:
            ld -= 3.8
        if m2 in ab and b2 in ab:
            ld -= 3.8
        return ld

    # 调整：让 m1 单独降 0.5（超过干扰头 0.35），消融 m1 后 b1 露出 3.8，再 m2 露出 0.5，再 b2 露出 3.8
    def fn_backup(ab: frozenset[tuple[int, int]]) -> float:
        ld = 10.0
        for d in decoys:
            if d in ab:
                ld -= 0.35
        if m1 in ab:
            ld -= 0.5
        if m2 in ab:
            ld -= 0.5
        if m1 in ab and b1 in ab:
            ld -= 3.5
        if m2 in ab and b2 in ab:
            ld -= 3.5
        return ld

    delta_star = 7.2

    # scan_topk 只能看到单头降幅：选中 m1, m2 和 9 个 decoy（不含 b1, b2），总降幅 = 1.0 + 3.15 = 4.15 < 7.2
    o_topk = SyntheticOracle(fn_backup, n_layers=12, n_heads=12, s_max=K, budget=2000)
    r_topk = scan_topk(o_topk, delta_star, k=K)
    assert r_topk.success is False
    assert r_topk.n_queries == 146

    # scan_greedy 第 1 轮选 m1，第 2 轮 b1 立刻露出 +3.5 降幅，第 3 轮选 m2，第 4 轮选 b2 达 8.0 >= 7.2
    o_greedy = SyntheticOracle(fn_backup, n_layers=12, n_heads=12, s_max=K, budget=2000)
    r_greedy = scan_greedy(o_greedy, delta_star, k=K)
    assert r_greedy.success is True
    assert len(r_greedy.final_set) <= K
    assert r_greedy.final_delta is not None and r_greedy.final_delta >= delta_star
    assert {m1, m2, b1, b2}.issubset({parse_head(h) for h in r_greedy.final_set})


def test_weight_score_all_four_outcomes() -> None:
    all_heads = [(l, h) for l in range(12) for h in range(12)]
    ranking = list(all_heads)  # 前 11 个是 (0,0)..(0,10)，第 12..22 个是 (0,11)..(1,9)

    # 1) 排名前 k 正好够 -> 2 次、stage W1
    top_k = set(ranking[:K])
    o1 = SyntheticOracle(
        lambda ab: 10.0 - sum(1.0 for h in ab if h in top_k),
        n_layers=12,
        n_heads=12,
        s_max=K,
        budget=2000,
    )
    r1 = weight_score(o1, delta_star=9.9, ranking=ranking, k=K)
    assert r1.success is True
    assert r1.n_queries == 2
    assert r1.stage == "W1"

    # 2) 前 22 里有、前 k 不够 -> 25 次、stage W2
    in_22 = set(ranking[K : 2 * K])
    o2 = SyntheticOracle(
        lambda ab: 10.0 - sum(1.0 for h in ab if h in in_22),
        n_layers=12,
        n_heads=12,
        s_max=K,
        budget=2000,
    )
    r2 = weight_score(o2, delta_star=9.9, ranking=ranking, k=K)
    assert r2.success is True
    assert r2.n_queries == 25
    assert r2.stage == "W2"

    # 3) 要在前 22 候选里逐个加头（补位）-> stage W3、次数 <= 190
    m = ranking[0]
    b = ranking[15]
    others = set(ranking[1:12])  # 11 个微弱干扰头

    def fn_w3(ab: frozenset[tuple[int, int]]) -> float:
        ld = 10.0
        for d in others:
            if d in ab:
                ld -= 0.1
        if m in ab:
            ld -= 0.5
        if m in ab and b in ab:
            ld -= 8.0
        return ld

    o3 = SyntheticOracle(fn_w3, n_layers=12, n_heads=12, s_max=K, budget=2000)
    r3 = weight_score(o3, delta_star=8.0, ranking=ranking, k=K)
    assert r3.success is True
    assert r3.stage == "W3"
    assert 25 < r3.n_queries <= 190
    assert {head_str(m), head_str(b)}.issubset(set(r3.final_set))

    # 3b) W3 第 1 轮直接用 W2 单头结果（某单头本身 >= delta_star，而 W2 前 k 因负干扰头没过）-> 25 次、W3
    star = ranking[0]
    neg_heads = set(ranking[1:11])

    def fn_w3_round1(ab: frozenset[tuple[int, int]]) -> float:
        ld = 10.0
        if star in ab:
            ld -= 9.0
        # 若同时消融其他候选，抵消掉效应，导致 W1 与 W2 核实均不过
        if len(ab) > 1 and (ab & neg_heads):
            ld += 5.0
        return ld

    o3b = SyntheticOracle(fn_w3_round1, n_layers=12, n_heads=12, s_max=K, budget=2000)
    r3b = weight_score(o3b, delta_star=8.5, ranking=ranking, k=K)
    assert r3b.success is True
    assert r3b.stage == "W3"
    assert r3b.n_queries == 25
    assert r3b.final_set == [head_str(star)]

    # 4) 候选前 22 里根本没有目标头 -> 失败、stage fail、190 次
    far_targets = set(ranking[50 : 50 + K])
    o4 = SyntheticOracle(
        lambda ab: 10.0 - sum(1.0 for h in ab if h in far_targets),
        n_layers=12,
        n_heads=12,
        s_max=K,
        budget=2000,
    )
    r4 = weight_score(o4, delta_star=5.0, ranking=ranking, k=K)
    assert r4.success is False
    assert r4.stage == "fail"
    assert r4.n_queries == 190


# ---- 6. 复制分 ----


def test_copy_scores_and_ranking(tiny_env) -> None:
    model, tok, names, _places, _objects, _ioi, _abc = tiny_env
    name_ids = [tok.encode(" " + w)[0] for w in names]
    res = copy_scores(model, name_ids, top=5)

    for key in ("score", "margin", "neg_score"):
        assert res[key].shape == (2, 4)
    assert np.all((res["score"] >= 0.0) & (res["score"] <= 1.0))
    assert np.all((res["neg_score"] >= 0.0) & (res["neg_score"] <= 1.0))

    # 独立手算头 (1, 2) 的 logits、score、margin、neg_score
    layer_i, head_i = 1, 2
    d_model = int(model.config.n_embd)
    d_head = d_model // int(model.config.n_head)
    with torch.inference_mode():
        t_ids = torch.tensor(name_ids, dtype=torch.long)
        e_t = model.transformer.wte(t_ids)
        x_t = e_t + model.transformer.h[0].mlp(model.transformer.h[0].ln_2(e_t))

        def manual_norm(mat: torch.Tensor) -> torch.Tensor:
            mu = mat.mean(dim=-1, keepdim=True)
            var = ((mat - mu) ** 2).mean(dim=-1, keepdim=True)
            return (mat - mu) / torch.sqrt(var + COPY_NORM_EPS)

        blk = model.transformer.h[layer_i]
        gamma1 = blk.ln_1.weight
        w_v = blk.attn.c_attn.weight[:, 2 * d_model + head_i * d_head : 2 * d_model + (head_i + 1) * d_head]
        w_o = blk.attn.c_proj.weight[head_i * d_head : (head_i + 1) * d_head, :]
        v = (manual_norm(x_t) * gamma1) @ w_v @ w_o
        gamma_f = model.transformer.ln_f.weight
        w_u = model.lm_head.weight.T
        logits = (manual_norm(v) * gamma_f) @ w_u

        hits = []
        margins = []
        neg_hits = []
        logits_neg = (manual_norm(-v) * gamma_f) @ w_u
        for idx, tid in enumerate(name_ids):
            top5 = torch.topk(logits[idx], k=5).indices.tolist()
            hits.append(1.0 if tid in top5 else 0.0)
            margins.append(float(logits[idx, tid].item() - logits[idx, t_ids].mean().item()))
            top5_neg = torch.topk(logits_neg[idx], k=5).indices.tolist()
            neg_hits.append(1.0 if tid in top5_neg else 0.0)

    assert np.isclose(res["score"][layer_i, head_i], float(np.mean(hits)), atol=1e-7)
    assert np.isclose(res["margin"][layer_i, head_i], float(np.mean(margins)), atol=1e-6)
    assert np.isclose(res["neg_score"][layer_i, head_i], float(np.mean(neg_hits)), atol=1e-7)

    # rank_heads 同分按 margin 降序，再按 (layer, head) 升序
    fake_scores = {
        "score": np.array([[0.5, 0.5, 0.8], [0.5, 0.5, 0.2]]),
        "margin": np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 5.0]]),
    }
    ranked = rank_heads(fake_scores)
    assert ranked == [(0, 2), (0, 1), (1, 0), (0, 0), (1, 1), (1, 2)]


# ---- 7. 预注册判定（verdicts.py） ----


def test_verdicts_all_states_and_boundaries() -> None:
    # C0：边界 Δ(G) == 0.3 * LD̄(∅) 成立；小于不成立且含原话；缺数无法判定
    assert check_c0(0.3, 1.0).status == "成立"
    v_c0_fail = check_c0(0.2999, 1.0)
    assert v_c0_fail.status == "不成立"
    assert "参考集只削掉不到三成" in v_c0_fail.reason
    assert check_c0(0.5, 0.0).status == "不成立"
    assert check_c0(None, 1.0).status == "无法判定"

    # I1：边界 0.05、0.2；四种状态
    assert check_i1(0.05, 0.2).status == "成立"
    assert check_i1(0.05, 0.1999).status == "部分成立"
    assert check_i1(0.0499, 0.2).status == "部分成立"
    assert check_i1(0.0499, 0.1999).status == "不成立"
    assert check_i1(None, 0.5).status == "无法判定"
    assert check_i1(0.1, float("nan")).status == "无法判定"

    # I2：12 格全满成立，9-11 部分成立，<=8 不成立；R >= 0.2 且 gain > 0（严格大于）
    ok_cell = (0.2, 1e-6)  # 正好 R=0.2、正增益 -> 满足
    bad_zero_gain = (0.5, 0.0)  # gain == 0 不满足 > 0
    bad_r = (0.1999, 0.5)
    assert check_i2([ok_cell] * 12).status == "成立"
    assert check_i2([ok_cell] * 11 + [bad_zero_gain]).status == "部分成立"
    assert check_i2([ok_cell] * 9 + [bad_r] * 3).status == "部分成立"
    assert check_i2([ok_cell] * 8 + [bad_r] * 4).status == "不成立"
    assert check_i2([ok_cell] * 11).status == "无法判定"
    assert check_i2([ok_cell] * 11 + [(None, 0.1)]).status == "无法判定"

    # M1
    assert check_m1(True, 146).status == "成立"
    assert check_m1(False, 146).status == "不成立"
    assert check_m1(None, None).status == "无法判定"

    # M2：成功 >= 9 且中位 <= 146
    assert check_m2(9, 10, 146.0).status == "成立"
    assert check_m2(9, 10, 146.5).status == "部分成立"
    assert check_m2(8, 10, 146.0).status == "部分成立"
    assert check_m2(8, 10, 150.0).status == "不成立"
    assert check_m2(0, 10, None).status == "不成立"
    assert check_m2(5, 5, 100.0).status == "无法判定"

    # M3：<= 25 成立，> 25 部分成立，失败不成立
    assert check_m3(True, 2).status == "成立"
    assert check_m3(True, 25).status == "成立"
    assert check_m3(True, 26).status == "部分成立"
    assert check_m3(False, 190).status == "不成立"
    assert check_m3(None, None).status == "无法判定"
    assert check_m3(True, None).status == "无法判定"

    # M4：两档均 >= 5/10 成功且 median_4k / median_k >= 0.5
    assert check_m4(5, 100.0, 5, 50.0).status == "成立"
    assert check_m4(10, 100.0, 10, 49.9).status == "不成立"
    assert check_m4(4, 100.0, 10, 80.0).status == "无法判定"
    assert check_m4(10, 100.0, 4, 80.0).status == "无法判定"
    assert check_m4(10, 100.0, 10, 80.0, n_runs_k=9, n_runs_4k=10).status == "无法判定"

    # 写稿口径三支
    assert paper_wording_branch(check_i1(0.1, 0.3)) == PAPER_BRANCH_HOLD
    assert paper_wording_branch("部分成立") == PAPER_BRANCH_PARTIAL
    assert paper_wording_branch("不成立") == PAPER_BRANCH_FAIL
    assert paper_wording_branch("无法判定") == PAPER_BRANCH_UNKNOWN


# ---- 8. analyze_ioi.py 报表测试 ----


def test_analyze_ioi_generates_full_report(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs_ioi"
    runs_dir.mkdir()
    out_path = tmp_path / "ioi_summary.txt"

    # 造假 reference.json
    (runs_dir / "reference.json").write_text(
        json.dumps(
            {
                "repo": "openai-community/gpt2",
                "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
                "device": "cpu",
                "torch_version": "2.6.0",
                "transformers_version": "5.24.1",
                "H": 144,
                "k": 11,
                "N": 512,
                "target_fraction": 0.9,
                "query_budget": 2000,
                "n_names": 80,
                "n_places": 20,
                "n_objects": 20,
                "ld_clean": 3.5,
                "io_beats_s_rate": 0.99,
                "ld_g": 0.5,
                "delta_g": 3.0,
                "delta_star": 2.7,
                "single_query_seconds": 1.23,
                "n_mean_forwards": 1,
                "mean_forward_seconds": 1.20,
            }
        ),
        encoding="utf-8",
    )

    # 造假 copy_scores.json
    all_heads = [(l, h) for l in range(12) for h in range(12)]
    ordered = list(REFERENCE_SET) + [h for h in all_heads if h not in set(REFERENCE_SET)]
    (runs_dir / "copy_scores.json").write_text(
        json.dumps(
            {
                "name_count": 80,
                "top": 5,
                "ranking": [head_str(h) for h in ordered],
                "heads": [
                    {
                        "rank": i + 1,
                        "head": head_str(h),
                        "layer": h[0],
                        "head_idx": h[1],
                        "score": max(0.0, 0.95 - 0.03 * i),
                        "margin": 2.0 - 0.05 * i,
                        "neg_score": 0.01,
                        "wang_class": head_wang_class(h),
                    }
                    for i, h in enumerate(ordered)
                ],
            }
        ),
        encoding="utf-8",
    )

    # 造假 methods.jsonl
    ref_strs = [head_str(h) for h in REFERENCE_SET]
    method_rows = [
        {
            "method": "scan_topk",
            "s": 11,
            "seed": None,
            "success": True,
            "n_queries": 146,
            "final_set": ref_strs,
            "final_delta": 2.85,
            "stage": None,
        },
        {
            "method": "scan_greedy",
            "s": 11,
            "seed": None,
            "success": True,
            "n_queries": 420,
            "final_set": ref_strs[:8],
            "final_delta": 2.75,
            "stage": None,
        },
        {
            "method": "weight_score",
            "s": 11,
            "seed": None,
            "success": True,
            "n_queries": 25,
            "final_set": ref_strs,
            "final_delta": 2.80,
            "stage": "W2",
        },
    ]
    for s_val, q_base in ((11, 120), (22, 100), (44, 80)):
        for seed in range(10):
            method_rows.append(
                {
                    "method": "group_split",
                    "s": s_val,
                    "seed": seed,
                    "success": True,
                    "n_queries": q_base + seed,
                    "final_set": ref_strs,
                    "final_delta": 2.78,
                    "stage": None,
                }
            )
    (runs_dir / "methods.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in method_rows), encoding="utf-8"
    )

    # 造假 partial.json (D1)
    (runs_dir / "partial.json").write_text(
        json.dumps(
            {
                "delta_g": 3.0,
                "sum_single_delta": 2.4,
                "additivity_ratio": 0.8,
                "n_forwards": 200,
                "single_heads": [
                    {"head": head_str(h), "delta": 0.6 if i == 0 else 0.18, "rho": 0.2 if i == 0 else 0.06}
                    for i, h in enumerate(REFERENCE_SET)
                ],
                "by_j": {
                    str(j): {
                        "j": j,
                        "n_subsets": min(50, 11 if j in (1, 10) else (1 if j == 11 else 50)),
                        "n_total": 11 if j in (1, 10) else (1 if j == 11 else 55),
                        "rho_median": j / 11.0,
                        "rho_min": max(0.0, (j - 1) / 11.0),
                        "rho_max": min(1.0, (j + 1) / 11.0),
                        "delta_median": 3.0 * j / 11.0,
                    }
                    for j in range(1, 12)
                },
                "nm_subsets": [
                    {"heads": ["9.9"], "delta": 0.6, "rho": 0.2},
                    {"heads": ["9.9", "9.6", "10.0"], "delta": 1.5, "rho": 0.5},
                ],
            }
        ),
        encoding="utf-8",
    )

    # 造假 backup.json (D2，12 格全达标)
    per_head_sample = [
        {"head": head_str(h), "role": "name_mover", "dla_clean": 1.0, "dla_after_nm": 0.0, "dla_ref": 0.0, "dla_diff": -1.0}
        for h in WANG_CLASSES["name_mover"]
    ] + [
        {"head": head_str(h), "role": "backup_name_mover", "dla_clean": 0.1, "dla_after_nm": 0.25, "dla_ref": 0.0, "dla_diff": 0.15}
        for h in WANG_CLASSES["backup_name_mover"]
    ] + [
        {"head": head_str(h), "role": "negative_name_mover", "dla_clean": -0.3, "dla_after_nm": -0.2, "dla_ref": 0.0, "dla_diff": 0.1}
        for h in WANG_CLASSES["negative_name_mover"]
    ]
    by_seed = {}
    for s_seed in range(6):
        by_seed[str(s_seed)] = {
            "seed": s_seed,
            "splits": {
                order: {
                    "n_prompts": 256,
                    "ld_clean": 3.5,
                    "ld_nm": 2.0,
                    "delta_nm": 1.5,
                    "de_nm": 2.5,
                    "R": 0.4,
                    "backup_dla_gain": 0.8,
                    "per_head": per_head_sample,
                }
                for order in ("ABBA", "BABA")
            },
            "n_forwards": 2,
        }
    (runs_dir / "backup.json").write_text(
        json.dumps(
            {
                "mode": "mean",
                "seeds": [0, 1, 2, 3, 4, 5],
                "by_seed": by_seed,
                "total_n_forwards": 12,
                "total_n_mean_forwards": 5,
            }
        ),
        encoding="utf-8",
    )

    # 造假 zero.json (D3)
    (runs_dir / "zero.json").write_text(
        json.dumps(
            {
                "mode": "zero",
                "ld_clean": 3.5,
                "ld_g_zero": 0.4,
                "delta_g_zero": 3.1,
                "spearman_rho": 0.88,
                "spearman_pvalue": 1e-12,
                "k": 11,
                "top_k_zero": ref_strs,
                "top_k_mean": ref_strs,
                "top_k_overlap": 11,
                "top_k_common": ref_strs,
                "backup_zero": {
                    "splits": {
                        "ABBA": {"ld_clean": 3.5, "delta_nm": 1.6, "de_nm": 2.6, "R": 0.38, "backup_dla_gain": 0.7},
                        "BABA": {"ld_clean": 3.5, "delta_nm": 1.5, "de_nm": 2.5, "R": 0.40, "backup_dla_gain": 0.75},
                    }
                },
                "n_forwards": 147,
            }
        ),
        encoding="utf-8",
    )

    analyze_ioi.main(["--runs", str(runs_dir), "--out", str(out_path)])
    text = out_path.read_text(encoding="utf-8")
    for heading in (
        "== 0. 设置与 C0 检查 ==",
        "== 1. 方法对比 ==",
        "== 2. D1 部分消融曲线 ==",
        "== 3. D2 备份补位 ==",
        "== 4. D3 清零敏感性 ==",
        "== 5. 复制分前 22 个头 ==",
        "== 6. 预注册判定 ==",
        "== 7. 预注册文件 sha256 校验 ==",
    ):
        assert heading in text
    for expected_line in ("C0 成立", "I1 成立", "I2 成立", "M1 成立", "M2 成立", "M3 成立", "M4 成立"):
        assert expected_line in text
    assert PREREG_SHA256 in text
    assert "结论：一致" in text
    assert "I1 成立：正文写" in text

    # 空目录也不崩溃，各项判定标「无法判定」
    empty_dir = tmp_path / "empty_runs"
    empty_dir.mkdir()
    empty_report = analyze_ioi.format_report(empty_dir)
    for code in ("C0", "I1", "I2", "M1", "M2", "M3", "M4"):
        assert f"{code} 无法判定" in empty_report


def test_run_ioi_method_filter_schedule() -> None:
    # 默认全部：3 个单次方法 + group_split 3 档 s × 种子
    full = run_ioi.build_method_schedule([0, 1])
    assert full[:3] == [("scan_topk", K, None), ("scan_greedy", K, None), ("weight_score", K, None)]
    assert [x for x in full if x[0] == "group_split"] == [
        ("group_split", s, seed) for s in (K, 2 * K, 4 * K) for seed in (0, 1)
    ]
    # 并行拆分：只跑 group_split 时不能混进扫描和读权重（否则会重复跑、合并时出重复行）
    only_group = run_ioi.build_method_schedule([5, 6], ["group_split"])
    assert {x[0] for x in only_group} == {"group_split"}
    assert len(only_group) == 6
    assert run_ioi.build_method_schedule([0], ["scan_topk"]) == [("scan_topk", K, None)]
    with pytest.raises(ValueError):
        run_ioi.build_method_schedule([0], ["nope"])


def test_run_ioi_resume_and_mean_delta_extraction(tmp_path: Path, tiny_env) -> None:
    model, _tok, _names, _places, _objects, ioi_prompts, abc_prompts = tiny_env
    runner = IOIRunner(model, ioi_prompts, abc_prompts, device="cpu")

    # _sanitize_json 处理 NaN / Inf / numpy 标量
    sanitized = run_ioi._sanitize_json(
        {"a": float("nan"), "b": float("inf"), "c": np.float64(1.5), "d": np.int64(3)}
    )
    assert sanitized == {"a": None, "b": None, "c": 1.5, "d": 3}

    # 从 scan_topk 日志提取均值单头降幅（不触发额外前向）
    methods_path = tmp_path / "methods.jsonl"
    qlog = [{"i": 1, "heads": [], "mean_ld": 4.0}]
    for idx, (l, h) in enumerate([(l, h) for l in range(2) for h in range(4)], start=2):
        qlog.append({"i": idx, "heads": [head_str((l, h))], "mean_ld": 4.0 - 0.1 * (l * 4 + h)})
    rows = [
        {"method": "scan_topk", "s": 4, "seed": None, "query_log": qlog},
        {"method": "group_split", "s": 4, "seed": 0, "query_log": []},
    ]
    methods_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    done = run_ioi._load_method_done_keys(methods_path)
    assert done == {("scan_topk", 4, None), ("group_split", 4, 0)}

    fw0 = runner.n_forwards
    singles = run_ioi._extract_mean_single_deltas(methods_path, runner)
    assert runner.n_forwards == fw0
    assert singles is not None and len(singles) == 8
    assert np.isclose(singles[(1, 3)], 0.7, atol=1e-9)



# ---- 5.19 补充核对 ----


def test_heldout_lists_and_template_override() -> None:
    import hashlib
    from dataclasses import asdict

    from wspb.ioi.data import HELDOUT_NAMES, HELDOUT_OBJECTS, HELDOUT_PLACES, HELDOUT_TEMPLATES

    tok = StubTokenizer()
    for main, heldout, expected in (
        (CANDIDATE_NAMES, HELDOUT_NAMES, 60),
        (CANDIDATE_OBJECTS, HELDOUT_OBJECTS, 20),
        (CANDIDATE_PLACES, HELDOUT_PLACES, 20),
        (TEMPLATES, HELDOUT_TEMPLATES, 4),
    ):
        assert len(heldout) == len(set(heldout)) == expected
        assert set(main).isdisjoint(heldout)

    words = {
        "names": filter_single_token(tok.encode, CANDIDATE_NAMES),
        "places": filter_single_token(tok.encode, CANDIDATE_PLACES),
        "objects": filter_single_token(tok.encode, CANDIDATE_OBJECTS),
    }
    legacy_datasets = (
        (build_ioi_dataset, 0, "2125b185ca21d98b512a38966bf63fcce06a741cc4156d3ac52640c8f6e800cd"),
        (build_abc_dataset, 1000, "3c35cb3ed8f6f2e581d149e6881744680477c52c9b9e9e73ebbc0aaae305e9e6"),
    )
    for build, seed, expected_hash in legacy_datasets:
        default = build(tok.encode, tok.bos_id, seed, **words)
        explicit = build(tok.encode, tok.bos_id, seed, templates=TEMPLATES, **words)
        assert len(default) == len(explicit) == 512
        assert default == explicit
        serialized = json.dumps([asdict(row) for row in default], separators=(",", ":"))
        assert hashlib.sha256(serialized.encode()).hexdigest() == expected_hash

    heldout = {
        "names": filter_single_token(tok.encode, HELDOUT_NAMES),
        "places": filter_single_token(tok.encode, HELDOUT_PLACES),
        "objects": filter_single_token(tok.encode, HELDOUT_OBJECTS),
        "templates": HELDOUT_TEMPLATES,
    }
    ioi = build_ioi_dataset(tok.encode, tok.bos_id, 100, per_cell=64, **heldout)
    abc = build_abc_dataset(tok.encode, tok.bos_id, 1100, per_template=128, **heldout)
    assert len(ioi) == len(abc) == 512
    assert set(assert_aligned_templates(ioi, abc)) == set(range(4))
    for prompt in (ioi[0], ioi[64], abc[0]):
        io, subject = prompt.io_name, prompt.s_name
        initial = f"{subject} and {io}" if prompt.order == "BABA" else f"{io} and {subject}"
        assert prompt.text.startswith(f"Yesterday, {initial} walked")
        actor = prompt.c_name if prompt.order == "ABC" else subject
        assert f", and {actor} passed " in prompt.text


def test_load_wikitext_chunks(tmp_path: Path) -> None:
    from wspb.ioi.protect import load_wikitext_chunks

    path = tmp_path / "wikitext.txt"
    path.write_text("第一行\n\n第二行\n", encoding="utf-8")
    calls = []

    def encode(text):
        calls.append(text)
        return list(range(1, 10))

    chunks = load_wikitext_chunks(encode, 99, path, n_chunks=2, chunk_len=3)
    assert calls == ["第一行\n\n第二行\n"]
    assert chunks.dtype == torch.long
    assert chunks.tolist() == [[99, 1, 2, 3], [99, 4, 5, 6]]
    with pytest.raises(ValueError, match="需要 10 个 token，实际只有 9"):
        load_wikitext_chunks(encode, 99, path, n_chunks=2, chunk_len=5)


def test_protect_cached_ce_mean_replacement_and_hook_cleanup(tiny_env, monkeypatch) -> None:
    from contextlib import ExitStack

    from wspb.ioi.protect import ProtectRunner

    model, _, *_ = tiny_env
    chunks = torch.tensor([[0, 2, 3, 4], [0, 4, 5, 6], [0, 7, 8, 9]])
    runner = ProtectRunner(model, chunks, batch_size=2)
    projections = [block.attn.c_proj for block in model.transformer.h]

    def direct_ce():
        logits = model(input_ids=chunks, use_cache=False).logits
        return float(torch.nn.functional.cross_entropy(
            logits[:, :-1, :].flatten(0, 1), chunks[:, 1:].flatten()
        ))

    captured = []
    with torch.inference_mode(), ExitStack() as hooks:
        def capture(_module, args):
            captured.append(args[0].detach().clone())

        for projection in projections:
            hooks.callback(projection.register_forward_pre_hook(capture).remove)
        clean = direct_ce()
    direct_means = [z.unflatten(-1, (4, 8)).mean(dim=(0, 1)) for z in captured]
    means = runner.compute_means()
    for measured, expected in zip(means, direct_means, strict=True):
        torch.testing.assert_close(measured, expected)
    assert runner.ce(()) == pytest.approx(clean, abs=1e-6)
    assert runner.ce(iter(())) - runner.ce(()) == 0.0
    assert runner.compute_means() is means
    assert (runner.n_forwards, runner.n_passes) == (2, 1)

    heads = [(0, 2), (0, 3), (1, 1)]
    originals = [projection.weight.detach().clone() for projection in projections]

    def add_to_output(addition):
        def hook(_module, _args, out):
            return out + addition

        return hook

    # 独立算法：干预 W_O 的行，并在各层输出端补回固定的均值贡献。
    try:
        with torch.no_grad(), ExitStack() as hooks:
            for layer, head in heads:
                projection = projections[layer]
                rows = slice(head * 8, (head + 1) * 8)
                addition = direct_means[layer][head] @ originals[layer][rows, :]
                projection.weight[rows, :].zero_()
                hooks.callback(projection.register_forward_hook(add_to_output(addition)).remove)
            expected_ce = direct_ce()
    finally:
        with torch.no_grad():
            for projection, original in zip(projections, originals, strict=True):
                projection.weight.copy_(original)

    assert runner.ce(heads) == pytest.approx(expected_ce, abs=1e-6)
    assert runner.ce(reversed(heads)) == runner.ce(heads)
    assert (runner.n_forwards, runner.n_passes) == (4, 2)

    def fail(*_args, **_kwargs):
        raise RuntimeError("前向失败")

    with monkeypatch.context() as patch:
        patch.setattr(model.transformer, "forward", fail)
        with pytest.raises(RuntimeError, match="前向失败"):
            runner.ce([(0, 1)])
        with pytest.raises(RuntimeError, match="前向失败"):
            ProtectRunner(model, chunks).compute_means()
    assert all(not p._forward_pre_hooks and not p._forward_hooks for p in projections)
    with torch.inference_mode():
        assert direct_ce() == clean


def test_q_composition_matches_matrix_formula_and_nan_ranking(tiny_env) -> None:
    from wspb.ioi.weights import composition_matrix, q_composition_scores, rank_heads_qcomp

    model, _, *_ = tiny_env
    writer, reader = model.transformer.h
    c = torch.eye(32, dtype=torch.float64) - torch.ones((32, 32), dtype=torch.float64) / 32
    with torch.inference_mode():
        gamma_a = torch.diag(writer.ln_1.weight.double())
        gamma_b = torch.diag(reader.ln_1.weight.double())
        v_a = writer.attn.c_attn.weight[:, 64 + 8:64 + 16].double()
        o_a = writer.attn.c_proj.weight[8:16, :].double()
        q_b = reader.attn.c_attn.weight[:, 24:32].double()
        k_b = reader.attn.c_attn.weight[:, 32 + 24:32 + 32].double()
        m_a = gamma_a @ v_a @ o_a
        m_b = c @ gamma_b @ q_b @ k_b.T @ gamma_b @ c
        norm = torch.linalg.matrix_norm
        expected = float(norm(m_a @ m_b) / (norm(m_a) * norm(m_b)))

    assert composition_matrix(model, (0, 1), (1, 3)) == pytest.approx(expected, rel=1e-6)
    qs = q_composition_scores(model, [(0, 0), (1, 3), (1, 1)])
    expected_average = (expected + composition_matrix(model, (0, 1), (1, 1))) / 2
    assert qs.shape == (2, 4)
    assert qs[0, 1] == pytest.approx(expected_average, rel=1e-6)
    assert np.isnan(qs[1]).all()
    copy = {
        "score": np.array([[0, 0, 0, 0], [1, 4, 1, 2]]),
        "margin": np.array([[0, 0, 0, 0], [-1, 0, 1, 0]]),
    }
    ranked = rank_heads_qcomp(qs, copy)
    assert all(layer == 0 for layer, _ in ranked[:4])
    assert [qs[h] for h in ranked[:4]] == sorted(qs[0], reverse=True)
    assert ranked[4:] == [(1, 1), (1, 3), (1, 2), (1, 0)]


def test_pair_items_shard_partition_and_resume(tmp_path: Path, tiny_env) -> None:
    import fcntl
    from collections import Counter

    from wspb.ioi.pairs import pair_items, shard_items

    all_items = pair_items()
    expected_heads = [(i // 12, i % 12) for i in range(144)]
    assert all_items[:145] == [(), *((head,) for head in expected_heads)]
    assert all_items[145] == ((0, 0), (0, 1))
    assert all_items[-1] == ((11, 10), (11, 11))
    assert len(set(all_items)) == len(all_items) == 10_441
    counts = Counter()
    for index in range(7):
        part = shard_items(all_items, index, 7)
        assert part == [item for j, item in enumerate(all_items) if j % 7 == index]
        counts.update(part)
    assert counts == dict.fromkeys(all_items, 1)
    with pytest.raises(ValueError, match="分片"):
        shard_items(all_items, 7, 7)

    model, _, _, _, _, prompts, abc = tiny_env
    runner = IOIRunner(model, prompts, abc)
    path = tmp_path / "shard_0_of_1.jsonl"
    metadata = {"revision": "测试 revision", "smoke": True}
    run_ioi._run_pairs(runner, path, (0, 1), metadata, smoke=True, force=False)
    first_run = path.read_text(encoding="utf-8").splitlines(keepends=True)
    records = [json.loads(line) for line in first_run]
    assert [row["heads"] for row in records] == [[], ["0.0"], ["0.1"], ["0.2"], ["0.3"]]
    for row in records:
        assert row["ld"] == pytest.approx((row["ld_abba"] + row["ld_baba"]) / 2)
        assert row["revision"] == metadata["revision"]

    # 最后一条记录只写了一半，续跑应保留已完整写出的四条。
    path.write_text("".join(first_run[:-1]) + first_run[-1][:10], encoding="utf-8")
    run_ioi._run_pairs(runner, path, (0, 1), metadata, smoke=True, force=False)
    assert path.read_text(encoding="utf-8").splitlines(keepends=True) == first_run
    assert runner.n_forwards == 6
    run_ioi._run_pairs(runner, path, (0, 1), metadata, smoke=True, force=False)
    assert runner.n_forwards == 6
    # 末行的 JSON 完整但缺换行时，下一条需另起一行。
    path.write_text("".join(first_run[:-1]).rstrip("\n"), encoding="utf-8")
    run_ioi._run_pairs(runner, path, (0, 1), metadata, smoke=True, force=False)
    assert path.read_text(encoding="utf-8").splitlines(keepends=True) == first_run
    assert runner.n_forwards == 7
    with path.open("rb") as other_writer:
        fcntl.flock(other_writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="已有进程正在写入分片"):
            run_ioi._run_pairs(runner, path, (0, 1), metadata, smoke=True, force=True)
    assert path.read_text(encoding="utf-8").splitlines(keepends=True) == first_run
    double_path = tmp_path / "shard_145_of_10441.jsonl"
    run_ioi._run_pairs(runner, double_path, (145, 10_441), {"smoke": False}, smoke=False, force=False)
    double_row = json.loads(double_path.read_text(encoding="utf-8"))
    assert double_row["heads"] == ["0.0", "0.1"]
    assert runner.n_forwards == 8


def test_k1_k2_k3_m5_verdicts_all_states_and_boundaries() -> None:
    from wspb.ioi.verdicts import (
        K1_PREDICTED_GROUPS, check_k1, check_k2, check_k3a, check_k3b, check_m5, protect_category,
    )

    assert protect_category(0.5) == "不比随机更伤"
    assert protect_category(np.nextafter(0.5, 1)) == "略伤"
    assert protect_category(0.9) == "略伤"
    assert protect_category(np.nextafter(0.9, 1)) == "比随机更伤"
    assert protect_category(None) == protect_category(float("nan")) == "无从判定"
    assert check_k1({}).status == "无从判定"
    for n, expected in ((0, "不成立"), (2, "不成立"), (3, "部分成立"), (4, "部分成立"), (5, "成立")):
        group_medians = {group: 0.91 if i < n else 0.9 for i, group in enumerate(K1_PREDICTED_GROUPS)}
        group_medians[("weight_score", 11)] = 1.0
        assert check_k1(group_medians).status == expected

    for proportion, expected in (
        (0, "不成立"), (np.nextafter(0.5, 0), "不成立"), (0.5, "部分成立"),
        (np.nextafter(0.9, 0), "部分成立"), (0.9, "成立"), (1, "成立"),
    ):
        assert check_k2(3.0, 10.0, proportion).status == expected
        assert check_k3a(proportion).status == expected
    assert check_k2(np.nextafter(3.0, 0), 10.0, 1.0).status == "无从判定"
    assert check_k2(3.0, 10.0, None).status == "无从判定"
    assert check_k2(None, 10.0, 1.0).status == "无从判定"
    assert check_k2(0.0, 0.0, 1.0).status == "成立"

    assert check_k3a(None).status == "无从判定"
    assert check_k3b(None).status == "无从判定"
    assert check_k3b(-0.01).status == check_k3b(0).status == "不成立"
    assert check_k3b(np.nextafter(0.0, 1)).status == "成立"
    assert check_m5(None, None).status == check_m5(True, None).status == "无从判定"
    assert check_m5(False, None).status == check_m5(False, 25).status == "不成立"
    assert check_m5(True, 2).status == check_m5(True, 25).status == "成立"
    assert check_m5(True, 26).status == "部分成立"


def test_supplemental_cli_default_and_review_sources(tmp_path: Path) -> None:
    args = run_ioi.build_parser().parse_args([])
    assert tuple(args.parts) == ("reference", "copy", "methods", "partial", "backup", "zero")
    assert args.threads == 3
    assert args.pair_shard == (0, 1)
    args = run_ioi.build_parser().parse_args(["--parts", "qcomp", "pairs", "--pair-shard", "3/7"])
    assert args.parts == ["qcomp", "pairs"]
    assert args.pair_shard == (3, 7)

    methods = tmp_path / "methods.jsonl"
    rows = [
        {"method": method, "s": s, "seed": seed, "final_set": ["8.6", "3.0"]}
        for method, s, seed in run_ioi.build_method_schedule(list(range(10)))
    ]
    methods.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert len(run_ioi._review_sets(methods, {"result": None})) == 36
    review = run_ioi._review_sets(methods, {"result": {"final_set": ["9.9"]}})
    assert len(review) == 37
    assert review[0]["heads"] == review[1]["heads"] == ["3.0", "8.6"]
    assert review[0]["method"] != review[1]["method"]
    assert review[-1] == {"label": "M5", "describe_only": True, "heads": ["9.9"]}


def test_analyze_supplemental_sections_and_byte_exact_legacy_report(tmp_path: Path, monkeypatch) -> None:
    import hashlib

    from wspb.ioi.pairs import pair_items, shard_items

    runs = tmp_path / "runs"
    runs.mkdir()
    prereg = tmp_path / "prereg.md"
    cpu = tmp_path / "cpu.md"
    cpu.write_text("补充核对的测试预注册\n", encoding="utf-8")
    monkeypatch.setattr(analyze_ioi, "PREREG_CPU_SHA256", hashlib.sha256(cpu.read_bytes()).hexdigest())
    report = analyze_ioi.format_report(runs, prereg, cpu)
    assert "结论：一致" in report.split("== 0.")[0]
    assert report.count("未运行") == 4
    legacy = report[report.index("== 0.") : report.index("\n== 8.")]
    normalized = legacy.replace(str(prereg), "/private/tmp/ioi-nonexistent-prereg")
    assert hashlib.sha256(normalized.encode()).hexdigest() == (
        "f03aa863c44d6e47f56ef9a80d6993cfc05f9aa90a728f8099a15190f37471eb"
    )

    def write(name, payload):
        (runs / name).write_text(json.dumps(payload), encoding="utf-8")

    schedule = run_ioi.build_method_schedule(list(range(10)))
    control = [
        {"label": "G", "delta_ce": 0.3, "percentile": 0.5, "delta_ce_over_g": 1.0},
        {"label": "NM", "delta_ce": 0.1, "percentile": None, "delta_ce_over_g": 1 / 3},
        {"label": "M5", "describe_only": True, "delta_ce": 0.7, "percentile": 1.0},
    ]
    protect_rows = [
        {
            "method": method, "s": s, "seed": seed, "delta_ce_over_g": 2.0,
            "heads": ["8.6"], "delta_ce": 0.6,
            "percentile": {"weight_score": 0.5, "scan_greedy": 0.9}.get(method, 0.95),
        }
        for method, s, seed in schedule
    ]
    write("protect.json", {"ce_clean": 4.0, "review_sets": protect_rows + control})
    write("heldout.json", {
        "ld_clean": 10.0, "delta_g": 3.0, "delta_star": 2.7,
        "review_sets": [
            {**row, "heads": ["8.6"], "retained": i >= 3, "delta": 2.7 if i >= 3 else 2.6}
            for i, row in enumerate(protect_rows)
        ] + [{"label": "M5", "describe_only": True, "heads": ["9.9"], "retained": False, "delta": 0.5}],
    })
    write("qcomp.json", {
        "readers": ["9.9", "8.11", "7.10"], "ranking": ["8.6", "5.5", "3.0"],
        "result": {"stage": "W2", "success": True, "n_queries": 25, "final_delta": 1.5, "final_set": ["8.6"]},
    })
    write("reference.json", {"ld_clean": 4.0, "delta_star": 1.5})

    all_items = pair_items()
    g = set(REFERENCE_SET)
    pairs_dir = runs / "pairs"
    pairs_dir.mkdir()
    for index in (0, 1):
        rows = []
        for heads in shard_items(all_items, index, 2):
            if heads == ((3, 0), (8, 6)):
                delta = 2.0
            elif heads == ((0, 0), (7, 3)):
                delta = 1.5
            elif len(heads) == 2 and g.issuperset(heads):
                delta = 1.0
            else:
                delta = len(heads) * 0.25
            row = {"heads": list(map(head_str, heads)), "ld": 4 - delta, "ld_abba": 4 - delta, "ld_baba": 4 - delta}
            rows.append(json.dumps(row) + "\n")
        (pairs_dir / f"shard_{index}_of_2.jsonl").write_text("".join(rows), encoding="utf-8")

    report = analyze_ioi.format_report(runs, prereg, cpu)
    assert "scan_greedy | 11 | 0.9000 | 略伤 | 2.0000" in report
    assert "weight_score | 11 | 0.5000 | 不比随机更伤" in report
    assert "NM | ΔCE=+0.1000 nats | 分位=—（无同大小随机参照）" in report
    assert "scan_greedy s=11 seed=None | [8.6] | +0.6000 | 0.9000 | 2.0000" in report
    assert "K1 部分成立" in report
    assert "C0 通过" in report
    assert "原方法运行达标数：30/33" in report
    assert "K2 成立" in report
    assert "10441/10441 个应有项 | 缺项 0 | 重复 0" in report
    assert "Δ ≥ Δ*=1.5000 的头对 2 个 | 含 S 抑制头 2/2" in report
    assert "0.0, 7.3 | 1.5000 | +1.0000" in report
    assert "{8.6, 3.0} 名次 1/10296" in report
    assert "G 内部 55 对的交互 | 中位=+0.5000" in report
    assert "name_mover | +0.5000 | +0.5000 | +0.0000" in report
    assert "K3a 成立" in report and "K3b 成立" in report
    assert "S 抑制头 1 个 | 归纳头 1 个" in report and "M5 成立" in report

    # 补跑结果可放在独立目录，K3a 仍能使用已有主提示集的 Δ*。
    pair_reference = tmp_path / "reference.json"
    (runs / "reference.json").rename(pair_reference)
    analyze_ioi.main([
        "--runs", str(runs), "--pair-reference", str(pair_reference),
        "--prereg", str(prereg), "--prereg-cpu", str(cpu),
    ])
    assert "K3a 成立" in (runs / "ioi_summary.txt").read_text(encoding="utf-8")

    # 总行数未变，但移除一项、重复另一项，两种问题都必须单独报告。
    shard = pairs_dir / "shard_0_of_2.jsonl"
    rows = shard.read_text(encoding="utf-8").splitlines(keepends=True)
    altered = {**json.loads(rows[1]), "revision": "异版本"}
    shard.write_text("".join([rows[0], json.dumps(altered) + "\n", *rows[2:]]), encoding="utf-8")
    mixed = analyze_ioi.format_report(runs, prereg, cpu, pair_reference_path=pair_reference)
    assert "1 条记录与首条记录的运行元数据不一致" in mixed
    assert "K3a 无从判定" in mixed and "K3b 无从判定" in mixed

    shard.write_text("".join([*rows[1:], rows[1]]), encoding="utf-8")
    incomplete = analyze_ioi.format_report(runs, prereg, cpu)
    assert "缺项 1 | 重复 1" in incomplete
    assert "K3a 无从判定" in incomplete and "K3b 无从判定" in incomplete
    cpu.write_text("改变预注册内容\n", encoding="utf-8")
    assert "结论：不一致" in analyze_ioi.format_report(runs, prereg, cpu).split("== 0.")[0]


def test_protect_controls_use_strict_percentile_and_cover_m5_size(monkeypatch) -> None:
    class FakeProtectRunner:
        n_forwards = 0
        n_passes = 0

        def __init__(self, model, chunks, device):
            pass

        def ce(self, heads):
            return 4.0 + len(heads) / 8

    monkeypatch.setattr(run_ioi, "ProtectRunner", FakeProtectRunner)
    monkeypatch.setattr(
        run_ioi, "load_wikitext_chunks",
        lambda _encode, _bos_id, _path, n_chunks: torch.zeros((n_chunks, 129), dtype=torch.long),
    )
    review = [
        {"method": "scan_greedy", "heads": ["3.0", "8.6"]},
        {"method": "scan_topk", "heads": list(map(head_str, REFERENCE_SET))},
        {"label": "G", "heads": list(map(head_str, REFERENCE_SET))},
        {"label": "M5", "describe_only": True, "heads": ["9.9"]},
    ]
    result = run_ioi._run_protect(None, None, 0, "cpu", review, smoke=False)
    assert result["ce_clean"] == 4.0
    assert result["n_chunks"] == 256
    assert list(result["random_sets"]) == [2, 11, 1]
    assert all(len(rows) == 100 for rows in result["random_sets"].values())
    rng = np.random.default_rng(20261128)
    for size, controls in result["random_sets"].items():
        for control in controls:
            expected = sorted(divmod(int(i), 12) for i in rng.choice(144, size=size, replace=False))
            assert control["heads"] == list(map(head_str, expected))
    assert [row["percentile"] for row in result["review_sets"]] == [0.0, 0.0, 0.0, 0.0]


def test_run_qcomp_reuses_weight_score_with_original_delta_and_budget(tmp_path: Path, tiny_env, monkeypatch) -> None:
    from wspb.ioi import QUERY_BUDGET
    from wspb.ioi.methods import MethodResult
    from wspb.ioi.weights import q_composition_scores, rank_heads_qcomp

    model, stub, *_ = tiny_env

    class Tokenizer:
        bos_token_id = stub.bos_id

        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return stub.encode(text)

    source = tmp_path / "source"
    source.mkdir()
    copy_data = {
        "score": [[0, 0, 0, 0], [1, 4, 1, 2]],
        "margin": [[0, 0, 0, 0], [-1, 0, 1, 0]],
        "ranking": ["0.0", "0.1", "0.2"],  # 机械从 score/margin 重排，不能信任此字段。
    }
    (source / "copy_scores.json").write_text(json.dumps(copy_data), encoding="utf-8")
    (source / "reference.json").write_text(json.dumps({"delta_star": 1.625}), encoding="utf-8")

    def verify(oracle, delta_star, ranking, *, k):
        assert (oracle.s_max, oracle.budget, oracle.mode, k) == (K, QUERY_BUDGET, "mean", K)
        assert oracle.runner.n_mean_forwards == 1
        assert delta_star == 1.625
        readers = [(1, 1), (1, 3), (1, 2)]
        expected = rank_heads_qcomp(q_composition_scores(model, readers), copy_data)
        assert ranking == expected
        oracle.query(())
        return MethodResult("weight_score", K, None, True, 1, [head_str(ranking[0])], 2.0, "W1")

    monkeypatch.setattr(run_ioi, "load_gpt2", lambda device: (model, Tokenizer()))
    monkeypatch.setattr(run_ioi, "weight_score", verify)
    out = tmp_path / "out"
    run_ioi.run_supplemental(
        out, "cpu", ["qcomp"], smoke=False, force=False, pair_shard=(0, 1), source_dir=source
    )
    qcomp = json.loads((out / "qcomp.json").read_text(encoding="utf-8"))
    assert qcomp["readers"] == ["1.1", "1.3", "1.2"]
    assert qcomp["scores"][1] == [None] * 4
    assert qcomp["result"]["n_queries"] == 1
    assert qcomp["result"]["method"] == "weight_score"
    assert qcomp["delta_star"] == 1.625
