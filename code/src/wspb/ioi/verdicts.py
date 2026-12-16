"""预注册判定纯函数（与 IOI 的两份预注册逐条对应）。"""

from __future__ import annotations

import math
from typing import Mapping, NamedTuple, Sequence

from wspb.ioi import K

# 预注册文件 sha256 与各条判定阈值常量
PREREG_SHA256 = "17df26c28facfa486433b65d8219d5cf9b47c05d0f3df5229483cc7628ce767d"
PREREG_CPU_SHA256 = "51045af044848a9b1226474342a9b7f6d70bb2bf4f807a86490884ab6ec8d197"

C0_RATIO_MIN = 0.3

I1_SINGLE_RHO_MIN = 0.05
I1_RHO6_MEDIAN_MIN = 0.2

I2_R_MIN = 0.2
I2_BACKUP_GAIN_MIN = 0.0
I2_TOTAL_CELLS = 12
I2_PARTIAL_MIN_CELLS = 9

M1_EXPECTED_QUERIES = 146

M2_TOTAL_SEEDS = 10
M2_MIN_SUCCESS = 9
M2_MEDIAN_MAX = 146

M3_W2_MAX_QUERIES = 25

M4_TOTAL_SEEDS = 10
M4_MIN_SUCCESS_EACH = 5
M4_RATIO_MIN = 0.5

K1_PREDICTED_GROUPS = (
    ("scan_topk", K), ("scan_greedy", K),
    ("group_split", K), ("group_split", 2 * K), ("group_split", 4 * K),
)
K2_N_RUNS = 33

# 预注册「写稿时 s 怎么说」三支原文
PAPER_BRANCH_HOLD = (
    "I1 成立：正文写「在 GPT-2 small 的 IOI 回路上，名字搬运头组的部分消融有信号"
    "（单头最大 ρ = …，ρ_6 中位 …），命题 1 的前提不成立；逐头扫描 H + 2 = 146 次前向"
    "就能找到满足判据的头集，读权重把它降到 … 次」，并把 C2 的「s 受限的下界」限定在构造冗余上。"
)
PAPER_BRANCH_FAIL = (
    "I1 不成立：正文写「IOI 的名字搬运头组近似满足部分消融看不到」，"
    "按命题 1 报 s = k 时的下界量级，并报三种方法的实测数。"
)
PAPER_BRANCH_PARTIAL = (
    "I1 部分成立：正文只报部分消融曲线和三种方法的实测数，不套命题 1，也不说它不适用。"
)
PAPER_BRANCH_UNKNOWN = "I1 无法判定：暂不选定写稿口径。"


class Verdict(NamedTuple):
    """单条预注册判定的结果（状态 + 依据）。"""

    status: str
    reason: str


def _is_finite(val: float | int | None) -> bool:
    return val is not None and not math.isnan(float(val)) and not math.isinf(float(val))


def check_c0(delta_g: float | None, ld_clean: float | None) -> Verdict:
    """C0 检查：Δ(G) ≥ 0.3·LD̄(∅)。不满足时标「参考集只削掉不到三成」。"""
    if not _is_finite(delta_g) or not _is_finite(ld_clean):
        return Verdict("无法判定", "缺少 Δ(G) 或 LD̄(∅)。")
    assert delta_g is not None and ld_clean is not None
    if ld_clean <= 0:
        return Verdict(
            "不成立",
            f"参考集只削掉不到三成（LD̄(∅)={ld_clean:.4f} ≤ 0，模型未表现出正向 IO 偏好）。",
        )
    ratio = delta_g / ld_clean
    if delta_g >= C0_RATIO_MIN * ld_clean:
        return Verdict(
            "成立",
            f"Δ(G)={delta_g:.4f} ≥ 0.3·LD̄(∅)={C0_RATIO_MIN * ld_clean:.4f}（比例 {ratio:.4f}）。",
        )
    return Verdict(
        "不成立",
        f"参考集只削掉不到三成：Δ(G)={delta_g:.4f} < 0.3·LD̄(∅)={C0_RATIO_MIN * ld_clean:.4f}（比例 {ratio:.4f}）。",
    )


def check_i1(max_single_rho: float | None, rho6_median: float | None) -> Verdict:
    """I1 主检验：(a) 单头最大 ρ ≥ 0.05；(b) j=6 子集 ρ_6 中位 ≥ 0.2。"""
    if not _is_finite(max_single_rho) or not _is_finite(rho6_median):
        return Verdict("无法判定", "缺少单头最大 ρ 或 ρ_6 中位。")
    assert max_single_rho is not None and rho6_median is not None
    cond_a = max_single_rho >= I1_SINGLE_RHO_MIN
    cond_b = rho6_median >= I1_RHO6_MEDIAN_MIN
    detail = (
        f"(a) 单头最大 ρ={max_single_rho:.4f}（阈值 ≥ {I1_SINGLE_RHO_MIN}，{'满足' if cond_a else '不满足'}）；"
        f"(b) ρ_6 中位={rho6_median:.4f}（阈值 ≥ {I1_RHO6_MEDIAN_MIN}，{'满足' if cond_b else '不满足'}）。"
    )
    if cond_a and cond_b:
        return Verdict("成立", detail)
    if cond_a or cond_b:
        return Verdict("部分成立", detail)
    return Verdict("不成立", detail)


def check_i2(cells: Sequence[tuple[float | None, float | None]] | None) -> Verdict:
    """I2 备份补位：12 格中 R ≥ 0.2 且备份头 DLA 增量之和 > 0 的格数（12 成立，9–11 部分成立，≤ 8 不成立）。"""
    if cells is None or len(cells) != I2_TOTAL_CELLS:
        n_got = 0 if cells is None else len(cells)
        return Verdict("无法判定", f"需要 {I2_TOTAL_CELLS} 格 D2 数据，实际只有 {n_got} 格。")
    for idx, (r_val, gain) in enumerate(cells):
        if not _is_finite(r_val) or not _is_finite(gain):
            return Verdict("无法判定", f"第 {idx + 1} 格缺少有效的 R 或备份头 DLA 增量。")

    n_ok = sum(
        1
        for r_val, gain in cells
        if r_val is not None
        and gain is not None
        and r_val >= I2_R_MIN
        and gain > I2_BACKUP_GAIN_MIN
    )
    detail = f"满足 R ≥ {I2_R_MIN} 且备份头 DLA 增量 > 0 的格数为 {n_ok}/{I2_TOTAL_CELLS}。"
    if n_ok == I2_TOTAL_CELLS:
        return Verdict("成立", detail)
    if n_ok >= I2_PARTIAL_MIN_CELLS:
        return Verdict("部分成立", detail)
    return Verdict("不成立", detail)


def check_m1(success: bool | None, n_queries: int | None = None) -> Verdict:
    """M1：scan_topk 成功（146 次查询）。"""
    if success is None:
        return Verdict("无法判定", "缺少 scan_topk 运行结果。")
    q_text = "" if n_queries is None else f"，查询数={n_queries}（预期 {M1_EXPECTED_QUERIES}）"
    if success:
        return Verdict("成立", f"scan_topk 成功{q_text}。")
    return Verdict("不成立", f"scan_topk 失败{q_text}。")


def check_m2(
    n_success: int | None,
    n_runs: int | None,
    success_median_queries: float | None,
) -> Verdict:
    """M2：group_split 在 s=k 时 10 种子成功 ≥ 9 且成功查询数中位 ≤ 146。"""
    if n_success is None or n_runs is None or n_runs < M2_TOTAL_SEEDS:
        return Verdict(
            "无法判定",
            f"group_split (s=k) 需完成 {M2_TOTAL_SEEDS} 个种子，实际已跑 {n_runs} 个。",
        )
    if n_success > 0 and not _is_finite(success_median_queries):
        return Verdict("无法判定", "有成功运行但缺少成功查询数中位。")

    cond_rate = n_success >= M2_MIN_SUCCESS
    cond_med = (
        n_success > 0
        and success_median_queries is not None
        and success_median_queries <= M2_MEDIAN_MAX
    )
    med_str = "-" if success_median_queries is None else f"{success_median_queries:.4g}"
    detail = (
        f"成功 {n_success}/{n_runs}（阈值 ≥ {M2_MIN_SUCCESS}，{'满足' if cond_rate else '不满足'}）；"
        f"成功查询数中位={med_str}（阈值 ≤ {M2_MEDIAN_MAX}，{'满足' if cond_med else '不满足'}）。"
    )
    if cond_rate and cond_med:
        return Verdict("成立", detail)
    if cond_rate or cond_med:
        return Verdict("部分成立", detail)
    return Verdict("不成立", detail)


def check_m3(success: bool | None, n_queries: int | None) -> Verdict:
    """M3：weight_score 成功且查询数 ≤ 25 算成立；成功但 > 25 算部分成立；失败算不成立。"""
    if success is None:
        return Verdict("无法判定", "缺少 weight_score 运行结果。")
    if not success:
        q_text = "" if n_queries is None else f"（查询数={n_queries}）"
        return Verdict("不成立", f"weight_score 失败{q_text}。")
    if n_queries is None:
        return Verdict("无法判定", "weight_score 成功但缺少查询数。")
    if n_queries <= M3_W2_MAX_QUERIES:
        return Verdict("成立", f"weight_score 成功且查询数={n_queries} ≤ {M3_W2_MAX_QUERIES}（W2 或更早）。")
    return Verdict(
        "部分成立",
        f"weight_score 成功但查询数={n_queries} > {M3_W2_MAX_QUERIES}（进入 W3）。",
    )


def check_m4(
    n_success_k: int | None,
    median_k: float | None,
    n_success_4k: int | None,
    median_4k: float | None,
    *,
    n_runs_k: int = M4_TOTAL_SEEDS,
    n_runs_4k: int = M4_TOTAL_SEEDS,
) -> Verdict:
    """M4：group_split 在 s=4k 与 s=k 的成功查询数中位之比 ≥ 0.5（两档均需至少 5/10 成功）。"""
    if (
        n_success_k is None
        or n_success_4k is None
        or n_runs_k < M4_TOTAL_SEEDS
        or n_runs_4k < M4_TOTAL_SEEDS
    ):
        return Verdict(
            "无法判定",
            f"缺少完整的 s=k（{n_runs_k}/{M4_TOTAL_SEEDS}）或 s=4k（{n_runs_4k}/{M4_TOTAL_SEEDS}）运行结果。",
        )
    if n_success_k < M4_MIN_SUCCESS_EACH or n_success_4k < M4_MIN_SUCCESS_EACH:
        return Verdict(
            "无法判定",
            f"两档均需至少 {M4_MIN_SUCCESS_EACH}/{M4_TOTAL_SEEDS} 成功，"
            f"实际 s=k 成功 {n_success_k}/{n_runs_k}，s=4k 成功 {n_success_4k}/{n_runs_4k}。",
        )
    if not _is_finite(median_k) or not _is_finite(median_4k):
        return Verdict("无法判定", "缺少 s=k 或 s=4k 的成功查询数中位。")
    assert median_k is not None and median_4k is not None
    if median_k <= 0:
        return Verdict("无法判定", f"s=k 中位={median_k} ≤ 0，无法计算比值。")

    ratio = median_4k / median_k
    detail = (
        f"s=4k 中位={median_4k:.4g} / s=k 中位={median_k:.4g} = {ratio:.4f}"
        f"（阈值 ≥ {M4_RATIO_MIN}；成功数 {n_success_4k}/{n_runs_4k} 对 {n_success_k}/{n_runs_k}）。"
    )
    if ratio >= M4_RATIO_MIN:
        return Verdict("成立", detail)
    return Verdict("不成立", detail)


def paper_wording_branch(i1_verdict: str | Verdict) -> str:
    """根据 I1 判定返回预注册「写稿时 s 怎么说」对应的支路文案。"""
    status = i1_verdict.status if isinstance(i1_verdict, Verdict) else str(i1_verdict)
    if status == "成立":
        return PAPER_BRANCH_HOLD
    if status == "不成立":
        return PAPER_BRANCH_FAIL
    if status == "部分成立":
        return PAPER_BRANCH_PARTIAL
    if status == "无法判定":
        return PAPER_BRANCH_UNKNOWN
    raise ValueError(f"未知的 I1 判定状态: {status!r}")


def protect_category(percentile: float | None) -> str:
    """按同大小随机集合的分位归类，0.5 和 0.9 属于较轻的一档。"""
    if percentile is None or not _is_finite(percentile):
        return "无从判定"
    if percentile <= 0.5:
        return "不比随机更伤"
    if percentile <= 0.9:
        return "略伤"
    return "比随机更伤"


def check_k1(group_medians: Mapping[tuple[str, int], float | None]) -> Verdict:
    """五个有预测的方法组中，5 组、3–4 组、至多 2 组落入「比随机更伤」。"""
    categories = [protect_category(group_medians.get(group)) for group in K1_PREDICTED_GROUPS]
    if "无从判定" in categories:
        return Verdict("无从判定", "缺少有预测的方法组的有效分位中位。")
    n_correct = categories.count("比随机更伤")
    reason = f"{n_correct}/5 个有预测的方法组属于「比随机更伤」。"
    if n_correct == 5:
        return Verdict("成立", reason)
    if n_correct >= 3:
        return Verdict("部分成立", reason)
    return Verdict("不成立", reason)


def check_k2(
    delta_g: float | None, ld_clean: float | None, retained_fraction: float | None,
) -> Verdict:
    """留出 C0 过线后，按 33 次运行中仍达标的比例判定。"""
    if delta_g is None or ld_clean is None or not (_is_finite(delta_g) and _is_finite(ld_clean)):
        return Verdict("无从判定", "缺少留出 C0 所需数据。")
    if delta_g < C0_RATIO_MIN * ld_clean:
        return Verdict("无从判定", "留出 C0 未过线，Δ_留出(G) < 0.3·LD̄_留出(∅)。")
    if retained_fraction is None or not _is_finite(retained_fraction):
        return Verdict("无从判定", f"缺少完整的 {K2_N_RUNS} 次方法运行的留出结果。")
    reason = f"原方法运行的留出达标比例为 {retained_fraction:.2%}。"
    if retained_fraction >= 0.9:
        return Verdict("成立", reason)
    if retained_fraction >= 0.5:
        return Verdict("部分成立", reason)
    return Verdict("不成立", reason)


def check_k3a(s_inhibition_fraction: float | None) -> Verdict:
    """按满足 Δ ≥ Δ* 的头对中含 S 抑制头的比例判定。"""
    if s_inhibition_fraction is None or not _is_finite(s_inhibition_fraction):
        return Verdict("无从判定", "没有满足 Δ ≥ Δ* 的头对，或穷举数据不完整。")
    reason = f"达标头对中含 S 抑制头的比例为 {s_inhibition_fraction:.2%}。"
    if s_inhibition_fraction >= 0.9:
        return Verdict("成立", reason)
    if s_inhibition_fraction >= 0.5:
        return Verdict("部分成立", reason)
    return Verdict("不成立", reason)


def check_k3b(g_pair_median: float | None) -> Verdict:
    """G 内部 55 对的交互中位严格大于 0 时成立。"""
    if g_pair_median is None or not _is_finite(g_pair_median):
        return Verdict("无从判定", "缺少 G 内部 55 对的交互中位。")
    return Verdict(
        "成立" if g_pair_median > 0 else "不成立",
        f"G 内部 55 对的交互中位为 {g_pair_median:.6g}（阈值 > 0）。",
    )


def check_m5(success: bool | None, n_queries: int | None) -> Verdict:
    """Q 组合分读权重沿用 M3 的查询数阈值。"""
    verdict = check_m3(success, n_queries)
    status = "无从判定" if verdict.status == "无法判定" else verdict.status
    return Verdict(status, verdict.reason.replace("weight_score", "Q 组合分验证"))


__all__ = [
    "PREREG_SHA256",
    "PREREG_CPU_SHA256",
    "C0_RATIO_MIN",
    "I1_SINGLE_RHO_MIN",
    "I1_RHO6_MEDIAN_MIN",
    "I2_R_MIN",
    "I2_BACKUP_GAIN_MIN",
    "I2_TOTAL_CELLS",
    "I2_PARTIAL_MIN_CELLS",
    "M1_EXPECTED_QUERIES",
    "M2_TOTAL_SEEDS",
    "M2_MIN_SUCCESS",
    "M2_MEDIAN_MAX",
    "M3_W2_MAX_QUERIES",
    "M4_TOTAL_SEEDS",
    "M4_MIN_SUCCESS_EACH",
    "M4_RATIO_MIN",
    "PAPER_BRANCH_HOLD",
    "PAPER_BRANCH_FAIL",
    "PAPER_BRANCH_PARTIAL",
    "PAPER_BRANCH_UNKNOWN",
    "Verdict",
    "check_c0",
    "check_i1",
    "check_i2",
    "check_m1",
    "check_m2",
    "check_m3",
    "check_m4",
    "protect_category",
    "check_k1",
    "check_k2",
    "check_k3a",
    "check_k3b",
    "check_m5",
    "paper_wording_branch",
]
