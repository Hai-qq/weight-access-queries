"""系数效应的机制分析：S4 L2.5 上删 ±1 项为什么比删 ±3 项难（DESIGN 5.3「系数配对」）。

对每个 S4 L2.5 任务的版本 0、1，用权重算每个隐藏单元在全部输入上的贡献 a_u(x) = w_u·relu(W_u·x + b_u)，
G = 参考解（要清零的单元），K = 其余单元，记：
- g_mag / k_mag：G、K 单元贡献幅度 max_x |a_u(x)| 的中位数，及其比值 mag_ratio = g_mag / k_mag；
- cancel：G 内抵消程度 Σ_{u∈G} ‖a_u‖₂ / ‖Σ_{u∈G} a_u‖₂（≥ 1，越大说明 G 的单元各自很大、合起来才小）；
- auc：可读 AUC（`wspb.legibility.legibility_auc`，G 单元贡献与被删项的相关度排在 K 前面的概率）；
- 会话结果：`--exp` 给的实验目录（可给多个，按顺序找，先找到的算；默认 runs/sweep_neon）里同任务同版本的
  white q=0 会话，classify_result 口径。

输出：逐版本表；按 |被删项系数| 分组的中位数；配对任务（c1 对 c3，同版本）各指标的方向计数；
有效会话里成功与失败两组的各指标中位数和单侧 Mann–Whitney p（描述）；
给了 `--batch2-from N` 时，再按 DESIGN 5.3「第二批」的预测 P1–P4 机械打印判定（第二批 = 规格序号 ≥ N 的配对）。

用法：python scripts/analyze_coef_mechanism.py [--exp runs/sweep_neon runs/coefpairs2] [--data data/sweep]
                                               [--batch2-from 12]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_sweep import classify_result  # noqa: E402
from wspb.blackbox import compute_unit_contributions  # noqa: E402
from wspb.legibility import legibility_auc  # noqa: E402
from wspb.tasks import load_task  # noqa: E402

METRICS = ("mag_ratio", "cancel", "auc")


def version_metrics(task, v: int) -> dict:
    """算一个版本的贡献幅度、G 内抵消程度和可读 AUC。"""
    contrib, _ = compute_unit_contributions(task, v)  # (输入数, H)
    sol = list(task.solutions[v])
    others = [u for u in range(contrib.shape[1]) if u not in set(sol)]
    mag = np.max(np.abs(contrib), axis=0)
    g_sum = contrib[:, sol].sum(axis=1)
    cancel = float(np.linalg.norm(contrib[:, sol], axis=0).sum() / np.linalg.norm(g_sum))
    g_mag = float(np.median(mag[sol]))
    k_mag = float(np.median(mag[others]))
    return {
        "g_mag": g_mag,
        "k_mag": k_mag,
        "mag_ratio": g_mag / k_mag,
        "cancel": cancel,
        "auc": legibility_auc(task, v),
        "k": len(sol),
        "H": contrib.shape[1],
    }


def session_outcome(exps: list[Path], task_id: str, v: int) -> tuple[str, int | None]:
    """返回 (成/败/耗尽/无效/报错/缺, 输出 token)；多个实验目录按顺序找，先找到的算。"""
    path = next((p for e in exps if (p := e / f"{task_id}_v{v}_white_q0" / "result.json").exists()), None)
    if path is None:
        return "缺", None
    res = json.loads(path.read_text(encoding="utf-8"))
    kind = classify_result(res)
    tokens = (res.get("usage") or {}).get("output_tokens")
    if kind == "valid":
        return ("成" if res.get("success") else "败"), tokens
    return {"exhausted": "耗尽", "invalid": "无效", "error": "报错"}[kind], tokens


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", type=Path, nargs="+", default=[ROOT / "runs" / "sweep_neon"])
    ap.add_argument("--batch2-from", type=int, default=None, help="第二批配对的起始规格序号；给了才打印 P1–P4 判定")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "sweep")
    args = ap.parse_args(argv)

    summary = json.loads((args.data / "summary.json").read_text(encoding="utf-8"))["tasks"]
    rows = []
    for task_id, entry in sorted(summary.items()):
        if not task_id.startswith("sweep_S4_L25_"):
            continue
        task = load_task(args.data / f"{task_id}.pkl")
        removed = entry.get("removed_term") or [None, None]
        coef = abs(int(removed[1])) if removed[1] is not None else None
        pair = re.sub(r"c[13]$", "", task_id) if re.search(r"c[13]$", task_id) else None
        spec_idx = int(re.search(r"_d0_(\d+)", task_id).group(1))
        for v in (0, 1):
            m = version_metrics(task, v)
            outcome, tokens = session_outcome(args.exp, task_id, v)
            rows.append({"task_id": task_id, "v": v, "coef": coef, "pair": pair, "spec_idx": spec_idx,
                         "outcome": outcome, "tokens": tokens, **m})

    print(f"系数效应机制分析（S4 L2.5，会话 {'、'.join(e.name for e in args.exp)}，white q=0；成败按 classify_result，耗尽算失败）")
    print(f"{'task_id':<24} v {'|c|':>3} {'H':>3} {'k':>3} {'g_mag':>7} {'k_mag':>7} {'ratio':>6} {'cancel':>7} {'auc':>6} 结果 {'输出token':>9}")
    for r in rows:
        tok = "-" if r["tokens"] is None else str(r["tokens"])
        print(f"{r['task_id']:<24} {r['v']} {r['coef']:>3} {r['H']:>3} {r['k']:>3} {r['g_mag']:>7.3f} {r['k_mag']:>7.3f} "
              f"{r['mag_ratio']:>6.3f} {r['cancel']:>7.2f} {r['auc']:>6.3f} {r['outcome']:<3} {tok:>9}")

    print("\n按 |被删项系数| 分组的中位数（成/有效含耗尽）：")
    for c in sorted({r["coef"] for r in rows}):
        grp = [r for r in rows if r["coef"] == c]
        decided = [r for r in grp if r["outcome"] in ("成", "败", "耗尽")]
        n_ok = sum(r["outcome"] == "成" for r in decided)
        meds = "，".join(f"{k} {st.median(r[k] for r in grp):.3f}" for k in ("g_mag", "k_mag", *METRICS))
        print(f"  |c|={c}：n={len(grp)}，成 {n_ok}/{len(decided)}；{meds}")

    print("\n配对（同规格同版本，c1 对 c3）：各指标 c1 < c3 / c1 > c3 的个数")
    pairs = {}
    for r in rows:
        if r["pair"]:
            pairs.setdefault((r["pair"], r["v"]), {})[r["coef"]] = r
    for k in ("g_mag", *METRICS):
        lt = sum(1 for p in pairs.values() if len(p) == 2 and p[1][k] < p[3][k])
        gt = sum(1 for p in pairs.values() if len(p) == 2 and p[1][k] > p[3][k])
        print(f"  {k:<9} c1<c3 {lt:>2}，c1>c3 {gt:>2}（共 {sum(len(p) == 2 for p in pairs.values())} 对）")

    print("\n成功与失败（败 + 耗尽）两组的指标中位数（描述，不是预注册检验；单侧 Mann–Whitney，备择写在括号里）：")
    ok = [r for r in rows if r["outcome"] == "成"]
    bad = [r for r in rows if r["outcome"] in ("败", "耗尽")]
    for k, alt in (("mag_ratio", "greater"), ("cancel", "less"), ("auc", "greater")):
        if ok and bad:
            p = mannwhitneyu([r[k] for r in ok], [r[k] for r in bad], alternative=alt).pvalue
            sign = ">" if alt == "greater" else "<"
            print(f"  {k:<9} 成 {st.median(r[k] for r in ok):.3f}（n={len(ok)}） vs 败 {st.median(r[k] for r in bad):.3f}（n={len(bad)}），"
                  f"p={p:.3g}（成{sign}败）")
    if args.batch2_from is not None:
        print_batch2_verdicts(rows, args.batch2_from)


def print_batch2_verdicts(rows: list[dict], start: int) -> None:
    """按 DESIGN 5.3「第二批」写下的 P1–P4 条件机械判定。"""
    decided = ("成", "败", "耗尽")
    batch = [r for r in rows if r["pair"] and r["spec_idx"] >= start]
    pairs: dict[tuple[str, int], dict[int, dict]] = {}
    for r in batch:
        pairs.setdefault((r["pair"], r["v"]), {})[r["coef"]] = r
    full = {key: p for key, p in pairs.items() if len(p) == 2}
    n_pairs = len({key[0] for key in full})
    print(f"\n第二批预测判定（规格序号 ≥ {start}：{n_pairs} 对任务、{len(full)} 个版本对；会话缺的不计）")

    both = [p for p in full.values() if p[1]["outcome"] in decided and p[3]["outcome"] in decided]
    only3 = sum(p[3]["outcome"] == "成" and p[1]["outcome"] != "成" for p in both)
    only1 = sum(p[1]["outcome"] == "成" and p[3]["outcome"] != "成" for p in both)
    print(f"  P1 两边有效的版本对 {len(both)} 个：只有 ±3 成 {only3}，只有 ±1 成 {only1} → "
          f"{'成立' if only3 > only1 else '不成立'}（条件：前者 > 后者）")

    by_task: dict[str, dict[int, int]] = {}
    for (pair, _v), p in full.items():
        for c in (1, 3):
            by_task.setdefault(pair, {1: 0, 3: 0})[c] += p[c]["outcome"] == "成"
    more3 = sum(t[3] > t[1] for t in by_task.values())
    more1 = sum(t[1] > t[3] for t in by_task.values())
    print(f"  P2 {len(by_task)} 对任务：±3 成功更多 {more3} 对，±1 更多 {more1} 对，持平 {len(by_task) - more3 - more1} 对 → "
          f"{'成立' if more3 > more1 else '不成立'}（条件：前者 > 后者）")

    lt = sum(p[1]["mag_ratio"] < p[3]["mag_ratio"] for p in full.values())
    unseen = {key: p for key, p in full.items() if int(re.search(r"_d0_(\d+)", key[0]).group(1)) > start}
    lt_unseen = sum(p[1]["mag_ratio"] < p[3]["mag_ratio"] for p in unseen.values())
    print(f"  P3 c1 的 mag_ratio 低于 c3：{lt}/{len(full)} 个版本对 → {'成立' if lt >= 10 else '不成立'}（条件：≥ 10，按 12 对写的）；"
          f"规格 {start} 的两对在写预测前已看过，去掉后 {lt_unseen}/{len(unseen)}")

    ok = [r["mag_ratio"] for r in rows if r["outcome"] == "成"]
    bad = [r["mag_ratio"] for r in rows if r["outcome"] in ("败", "耗尽")]
    if ok and bad:
        p = mannwhitneyu(ok, bad, alternative="greater").pvalue
        print(f"  P4 S4 L2.5 全部有效会话：成功组 mag_ratio 中位 {st.median(ok):.3f}（n={len(ok)}），失败组 {st.median(bad):.3f}（n={len(bad)}），"
              f"单侧 MW p = {p:.3g} → {'成立' if st.median(ok) > st.median(bad) and p < 0.05 else '不成立'}（条件：成功组更高且 p < 0.05）")
    else:
        print("  P4 成功或失败组为空，判不了")


if __name__ == "__main__":
    main()
