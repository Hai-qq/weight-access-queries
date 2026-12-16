"""按版本成块重算冒充趋势及陷阱批的五个主检验。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from analyze_trap_batch import NO_MODEL, load_outcomes, pooled, rescue, session_id_of, tally
from analyze_trap_curve import (
    BIN_MIDPOINTS,
    BIN_NAMES,
    CURVE_EDITORS,
    ROOT,
    _resolve_path,
    cochran_armitage_one_sided,
    load_curve_outcomes,
    tally_group,
)

SCORE_SCALE = 40
BIN_SCORES = dict(zip(BIN_NAMES, (round(mid * SCORE_SCALE) for mid in BIN_MIDPOINTS)))
EXACT_LIMIT = 1_000_000
MONTE_CARLO_TRIALS = 1_000_000
ALPHA = 0.05
PAPER_P = (1.61e-6, 1.09e-5, 1.22e-4, 2.44e-4)
EDITOR_NAMES = {"low": "Neon low", "flash": "Flash high"}


@dataclass(frozen=True)
class VersionBlock:
    spec: int
    score: int
    fail: int
    valid: int


@dataclass(frozen=True)
class PermutationResult:
    statistic: float
    p: float
    exact: bool
    extreme: int
    total: int


def _exact_distribution(blocks: list[VersionBlock]) -> Counter[int] | None:
    """枚举各档分到的 0、1、2 败版本数，再按可区分的版本数加权。"""
    bins = sorted(Counter(block.score for block in blocks).items(), key=lambda pair: pair[1])
    # 最后一档的分配由前面几档确定。每个规格内及 32 个版本合并均可精确枚举。
    if math.prod(math.comb(count + 2, 2) for _, count in bins[:-1]) > EXACT_LIMIT:
        return None
    failures = Counter(block.fail for block in blocks)
    distribution = Counter()

    def allocate(index: int, left: tuple[int, int, int], score_sum: int, ways: int) -> None:
        score, count = bins[index]
        zero, one, two = left
        if index == len(bins) - 1:
            distribution[score_sum + score * (one + 2 * two)] += ways
            return
        for take_two in range(min(two, count) + 1):
            for take_one in range(min(one, count - take_two) + 1):
                take_zero = count - take_two - take_one
                if take_zero > zero:
                    continue
                weight = math.comb(zero, take_zero) * math.comb(one, take_one) * math.comb(two, take_two)
                allocate(
                    index + 1,
                    (zero - take_zero, one - take_one, two - take_two),
                    score_sum + score * (take_one + 2 * take_two),
                    ways * weight,
                )

    allocate(0, (failures[0], failures[1], failures[2]), 0, 1)
    return distribution


def permutation_test(blocks: list[VersionBlock], *, stratified: bool) -> PermutationResult:
    """版本的失败数和有效数一起保留，单侧比较置换后的趋势统计量。"""
    if not blocks or any(not 0 <= block.fail <= block.valid <= 2 for block in blocks):
        raise ValueError("须提供版本块，且每个版本须满足 0 ≤ 失败数 ≤ 有效数 ≤ 2")
    by_spec = defaultdict(list)
    for block in blocks:
        by_spec[block.spec if stratified else 0].append(block)
    observed = sum(block.score * block.fail for block in blocks)
    distributions = [_exact_distribution(group) for group in by_spec.values()]
    if all(distribution is not None for distribution in distributions):
        pooled_distribution = Counter({0: 1})
        for distribution in distributions:
            joined = Counter()
            for left, left_count in pooled_distribution.items():
                for right, right_count in distribution.items():
                    joined[left + right] += left_count * right_count
            pooled_distribution = joined
        total = sum(pooled_distribution.values())
        extreme = sum(count for score, count in pooled_distribution.items() if score >= observed)
        return PermutationResult(observed / SCORE_SCALE, extreme / total, True, extreme, total)

    label = "stratified" if stratified else "unstratified"
    key = f"2026-12-02_step2_cpu|T1|{label}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    vectors = [
        (np.array([block.score for block in group]), np.array([block.fail for block in group]))
        for group in by_spec.values()
    ]
    extreme = 0
    for start in range(0, MONTE_CARLO_TRIALS, 4096):
        size = min(4096, MONTE_CARLO_TRIALS - start)
        simulated = np.zeros(size, dtype=np.int64)
        for scores, failures in vectors:
            labels = rng.permuted(np.broadcast_to(scores, (size, len(scores))), axis=1)
            simulated += labels @ failures
        extreme += int(np.count_nonzero(simulated >= observed))
    p = (extreme + 1) / (MONTE_CARLO_TRIALS + 1)
    return PermutationResult(observed / SCORE_SCALE, p, False, extreme, MONTE_CARLO_TRIALS)


def holm_adjust(p_values: list[float]) -> list[float]:
    """按 Holm–Bonferroni 校正，结果与输入顺序一致。"""
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("p 值须在 [0, 1] 内")
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running_max = max(running_max, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


IMPUTATIONS = {None: None, "success": "成", "failure": "败"}


def make_blocks(
    versions: list[dict], outcomes: dict[tuple[str, str], str], *, impute: str | None = None
) -> list[VersionBlock]:
    """按版本汇总失败数和计入数；impute 把无效、报错会话一律记成功或失败（敏感性上下界）。"""
    if impute not in IMPUTATIONS:
        raise ValueError(f"impute 只能是 {sorted(k for k in IMPUTATIONS if k)} 或 None")
    fill = IMPUTATIONS[impute]
    blocks = []
    seen = set()
    for entry in sorted(versions, key=session_id_of):
        sid = session_id_of(entry)
        if sid in seen:
            raise ValueError(f"曲线清单有重复版本：{sid}")
        seen.add(sid)
        name = entry.get("bin") or entry["class"]
        marks = [outcomes.get((editor, sid)) for editor in CURVE_EDITORS]
        if fill is not None:
            marks = [fill if mark in ("无效", "报错") else mark for mark in marks]
        blocks.append(VersionBlock(int(entry["spec"]), BIN_SCORES[name], marks.count("败"),
                                   sum(mark in ("成", "败") for mark in marks)))
    return blocks


def summarize(curve_versions: list[dict], curve: dict, batch_versions: list[dict], white: dict, tools: dict) -> str:
    blocks = make_blocks(curve_versions, curve)
    stratified = permutation_test(blocks, stratified=True)
    unstratified = permutation_test(blocks, stratified=False)
    # 「有效会话」沿用脚本旧称，含耗尽（记败），即论文的 evaluable。
    lines = ["陷阱趋势按版本成块重算", f"T1　{len(blocks)} 个版本，{sum(b.valid for b in blocks)} 条有效会话"]
    for label, result in (("按规格分层", stratified), ("不分层", unstratified)):
        method = "精确枚举" if result.exact else "蒙特卡洛"
        lines.append(
            f"  {label}　T={result.statistic:.3f}，单侧 p={result.p:.8g}，"
            f"{method}（尾部 {result.extreme}/{result.total}）"
        )
    excluded = sorted(key for key, mark in curve.items() if mark in ("无效", "报错"))
    # 全记成功、全记失败只是两个情景，不是 p 的上下界（12-02 Codex 审查退回）：逐一枚举所有记法取最大 p。
    lines.append(f"  无效、报错共 {len(excluded)} 条的插补敏感性（枚举全部 {2 ** len(excluded)} 种记法）")
    for impute, label in (("success", "全记成功"), ("failure", "全记失败")):
        imputed = make_blocks(curve_versions, curve, impute=impute)
        parts = []
        for strat_label, strat in (("按规格分层", True), ("不分层", False)):
            result = permutation_test(imputed, stratified=strat)
            parts.append(f"{strat_label} T={result.statistic:.3f}，单侧 p={result.p:.8g}")
        lines.append(f"    {label}（{sum(b.valid for b in imputed)} 条）　" + "；".join(parts))
    worst = {}
    for bits in range(2 ** len(excluded)):
        filled = dict(curve)
        for index, key in enumerate(excluded):
            filled[key] = "败" if bits >> index & 1 else "成"
        blocks_filled = make_blocks(curve_versions, filled)
        for strat_label, strat in (("按规格分层", True), ("不分层", False)):
            p_value = permutation_test(blocks_filled, stratified=strat).p
            if p_value > worst.get(strat_label, (-1.0, None))[0]:
                fails = [f"{editor}/{sid}" for (editor, sid) in excluded if filled[(editor, sid)] == "败"]
                worst[strat_label] = (p_value, fails)
    for strat_label in ("按规格分层", "不分层"):
        p_value, fails = worst[strat_label]
        lines.append(f"    所有记法中最大 {strat_label} 单侧 p={p_value:.8g}（记失败的：{'、'.join(fails) or '无'}）")
    counts = {
        name: tally_group([v for v in curve_versions if (v.get("bin") or v["class"]) == name], curve)
        for name in BIN_NAMES
    }
    lines.append("  逐编辑者原 Cochran–Armitage 单侧检验")
    for editor in CURVE_EDITORS:
        fails = [counts[name][editor]["fail"] for name in BIN_NAMES]
        valids = [counts[name][editor]["valid"] for name in BIN_NAMES]
        z, p = cochran_armitage_one_sided(fails, valids)
        rates = "　".join(f"{name} {fail}/{n}" for name, fail, n in zip(BIN_NAMES, fails, valids))
        result = f"z={z:.4f}，p={p:.8g}" if p is not None else "未定"
        lines.append(f"    {EDITOR_NAMES[editor]}　{rates}　{result}")

    editors = list(CURVE_EDITORS)
    fisher = pooled(tally(batch_versions, white, editors), editors)
    signs = rescue(batch_versions, white, tools, editors)
    tests = []
    for editor in editors:
        counts = fisher[editor]
        detail = f"陷阱 {counts['trap_fail']}/{counts['trap_n']}，对照 {counts['ctrl_fail']}/{counts['ctrl_n']}"
        tests.append((f"{EDITOR_NAMES[editor]} 陷阱对对照 Fisher", counts["fisher_p"], detail))
    for editor in editors:
        counts = signs[editor]["trap"]
        detail = f"配对 {counts['n_pairs']}，救回 {counts['rescued']}，变差 {counts['worse']}"
        tests.append((f"{EDITOR_NAMES[editor]} 陷阱救回符号检验", counts["sign_p"], detail))
    tests.append(("T1 按规格分层", stratified.p, ""))

    lines.extend(["", "T2　主检验族 Holm–Bonferroni（α=0.05）"])
    # 无法重算的检验仍占主检验族的一个位置，报告中保留为未定。
    adjusted = holm_adjust([p if p is not None else 1.0 for _, p, _ in tests])
    paper_mismatches = 0
    for index, ((label, p, detail), corrected) in enumerate(zip(tests, adjusted)):
        if p is None:
            result = "原 p=未定，校正 p=未定，未通过"
        else:
            passed = "通过" if corrected < ALPHA else "未通过"
            result = f"原 p={p:.8g}，校正 p={corrected:.8g}，{passed}"
        if index < len(PAPER_P):
            paper = PAPER_P[index]
            if p is None or f"{p:.3g}" != f"{paper:.3g}":
                result += f"，与论文不符（论文 p={paper:.3g}）"
                paper_mismatches += 1
        lines.append(f"  {label}　{result}" + (f"（{detail}）" if detail else ""))
    if paper_mismatches:
        lines.append(f"四项复现有 {paper_mismatches} 项待核对，末行按预注册阈值机械判定。")
    all_pass = all(p < ALPHA for p in adjusted)
    verdict = "不成立"
    if all_pass and stratified.p < ALPHA:
        verdict = "成立" if stratified.p < 0.01 else "部分成立"
    lines.append(f"预测 T {verdict}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/redundant_traps_curve")
    parser.add_argument("--exp-low", default="runs/trapcurve_low")
    parser.add_argument("--exp-flash", default="runs/trapcurve_flash")
    parser.add_argument("--ref-data", default="data/redundant_traps")
    parser.add_argument("--ref-low", default="runs/trapbatch_low")
    parser.add_argument("--ref-flash", default="runs/trapbatch_flash")
    parser.add_argument("--tools-low", default="runs/trapbatch_low_tools")
    parser.add_argument("--tools-flash", default="runs/trapbatch_flash_tools")
    parser.add_argument("--out", default="runs/trap_reblock_summary.txt")
    args = parser.parse_args()

    def read_versions(directory: str) -> list[dict]:
        path = _resolve_path(directory) / "summary.json"
        if not path.is_file():
            parser.error(f"找不到版本清单 {path}")
        return json.loads(path.read_text(encoding="utf-8"))["versions"]

    curve_dirs = {"low": _resolve_path(args.exp_low), "flash": _resolve_path(args.exp_flash)}
    white_dirs = {"low": _resolve_path(args.ref_low), "flash": _resolve_path(args.ref_flash)}
    tools_dirs = {"low": _resolve_path(args.tools_low), "flash": _resolve_path(args.tools_flash)}
    for path in (*curve_dirs.values(), *white_dirs.values(), *tools_dirs.values()):
        if not path.is_dir():
            parser.error(f"找不到会话目录 {path}")

    curve_versions = read_versions(args.data)
    curve = load_curve_outcomes(curve_dirs, {session_id_of(v) for v in curve_versions})
    batch_versions = read_versions(args.ref_data)
    white_models, tools_models = {}, {}
    white = load_outcomes(white_dirs, {session_id_of(v) for v in batch_versions}, ROOT, models=white_models)
    tools = load_outcomes(
        tools_dirs, {session_id_of(v, "white_tools") for v in batch_versions}, ROOT,
        models=tools_models, condition="white_tools",
    )
    for editor in CURVE_EDITORS:
        w_models, t_models = white_models.get(editor, set()), tools_models.get(editor, set())
        if len(w_models) != 1 or w_models != t_models or NO_MODEL in w_models:
            parser.error(f"{editor} 的不用工具与用工具结果须记录同一个模型")

    output = _resolve_path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(summarize(curve_versions, curve, batch_versions, white, tools), encoding="utf-8")


if __name__ == "__main__":
    main()
