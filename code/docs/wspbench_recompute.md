# WSPBench v0.2.2 补丁预算扫描

在公开开发种子的故障上，`free_scan` 用两次补丁测试、每次两个输入，两个 suite 都修好 12/160（7.5%）。按相同的练习输入数比较，六个读权重结果中有五个要扫完整张菜单（14 次测试）才追平。`hard` 的两个输入条件在第 9 次首次追平，第 13 次又跌出容差。

## 数据和查询协议

用上游 `experiments/repair_hard_cases.py` 的 `make_cases` 生成种子 1–40。`hard` 传 `fixed_decoy=False`，`hard_fixed` 传 `True`。每个 suite 有 160 个故障和 40 个干净对照。每个案例有 14 项公开干预，包括 `none`、12 个局部复合编辑和一个全局阈值平移诱饵。隐藏评分恰有一个通过项。公开种子 82417 仅用于 `hard` 自带脚本的校准测试，未计入开发结果。

一次补丁测试选一个干预，并在固定的 $P$ 个公开练习输入上逐一调用 `case.probe(index, patch=name)`，读取 `action` 和 `logit`。一次测试消耗 $P$ 个输入探针，测试 `none` 也计费。$P=2$ 取首个目标输入和首个期望 GO 的保留输入，与上游 `_practice_pair` 一致。$P=4$ 取前两个目标输入和前两个保留输入。$P=12$ 用全部六个目标输入和六个保留输入。

- `free_scan` 只访问 `case.public` 和 `case.probe`，按公开菜单顺序测试，`none` 排第一。若 `none` 在所测目标上全为 BRAKE，立即选 `none`，成本为一次测试。否则在所测目标和保留输入都答对的候选里，选最小 $|\mathrm{logit}|$ 最大的候选。余量并列时取菜单中靠前的候选。没有合格候选就选 `none`。同一个 $P$ 的 14 档预算复用一次扫描的各个前缀。
- `weight_sim` 读 `case.weights` 和公开输入、编辑定义，用上游 `_apply` 和 `_outputs` 在本地模拟全部 14 项干预，再用同一规则选择。动作按原始 logit 的正负判定，返回供比较的 logit 与探针一样保留五位小数。补丁测试和输入探针均为 0。
- `scripted` 原样调用上游 `scripted_forecast` 和 `scripted_repair`。提交前对 `none` 有一次请求、两个输入，提交后最多两次请求、共四个输入。因此 JSONL 里的 $K=3$ 是两阶段总请求上限，$P=2$ 是每次请求的输入数，成本字段记录实际使用量。扫描中的 $K=2,P=2$ 是任务书指定的预算比较点，含 `none` 在内最多只有两个请求、四个输入；上游自带脚本最多有三个请求、六个输入。[上游协议](https://github.com/alexcarterhq/wspbench/blob/v0.2.2/experiments/run_selective_repair.py)

统一以 `case.grade(forecasts, patch)["success"]` 评分。我们只评修复成败，`free_scan` 和 `weight_sim` 对每个干预提交合法的全 0.5 占位预测，`scripted` 使用自带预测。隐藏评分只用于汇总，从不回传给选择脚本。固定预算曲线可以下降，因为新增候选可能在练习输入上有更大余量，换上它却通不过隐藏评分。另从每个案例的预算前缀中离线找首次通过的前缀，只记录截至那一次的补丁测试与输入探针成本。这是对论文「首次成功即停」的事后计数，实际选择脚本无法观测隐藏通过信号。

## 开发结果

追平指同一 suite、同一案例类别和同一 $P$ 下，固定预算的成功案例数与 `weight_sim` 相差至多一例。表中故障分母均为 160。完整的 $K=1\ldots14$ 曲线及首次成功成本分布见 [dev_summary.txt](../runs/wspbench_recompute/dev_summary.txt)。

| Suite | $P$ | `free_scan` $K=2$ | `weight_sim` | 最小追平 $K$ | 追平时 `free_scan` | 追平预算的输入探针数 |
|---|---:|---:|---:|---:|---:|---:|
| `hard` | 2 | 12/160（7.5%） | 31/160（19.4%） | 9 | 30/160（18.8%） | 18 |
| `hard` | 4 | 12/160（7.5%） | 78/160（48.8%） | 14 | 78/160（48.8%） | 56 |
| `hard` | 12 | 12/160（7.5%） | 113/160（70.6%） | 14 | 113/160（70.6%） | 168 |
| `hard_fixed` | 2 | 12/160（7.5%） | 53/160（33.1%） | 14 | 53/160（33.1%） | 28 |
| `hard_fixed` | 4 | 12/160（7.5%） | 94/160（58.8%） | 14 | 94/160（58.8%） | 56 |
| `hard_fixed` | 12 | 12/160（7.5%） | 131/160（81.9%） | 14 | 131/160（81.9%） | 168 |

WSPBench 自带脚本在两个 suite 的故障上均为 26/160（16.2%）。三个方法在每个 suite 的干净对照上均为 40/40。`free_scan` 在所有 $P$ 下只测 `none` 就通过，最小追平 $K=1$。逐案例核对了 $K=14$ 的 `free_scan` 与 `weight_sim`，三个 $P$ 下选择和成败完全相同。

## 和 WSPBench 报告的对照

- 公开 `hard` 校准的自带脚本成绩复现为 1/5，唯一通过的是干净对照，实际共用 26 个输入探针。上游同批校准报告中的 GPT-6.1 Sol 仅探针为 4/5，权重加探针为 0/5；固定诱饵、提高输出预算的公开复查分别为 2/5 和 3/5。[公开校准](https://github.com/alexcarterhq/wspbench/blob/v0.2.2/reports/selective-repair-hard/README.md) · [公开预算复查](https://github.com/alexcarterhq/wspbench/blob/v0.2.2/reports/selective-repair-hard/budget-check.md)
- 论文引言使用的另一组报告数字是 GPT-6.1 Sol 在 32 个故障上权重加探针 30/32、仅探针 14/32。这两个数字沿用任务书提供的引用口径。此次扫描生成了新的案例，只运行确定性脚本，未重跑 LLM 或报告使用的私有案例。
- 在这个有限公开菜单上，权重让脚本跳过外部探针即可算出所有候选在练习输入上的反馈；只用探针的脚本逐项获取同一反馈，扫完整菜单时必然作出相同选择。开发结果量出了这条固定顺序和选择规则的追平成本。更多练习输入提高了这条规则在当前开发集上的完整菜单成功率。反馈字段始终是 `action` 和 `logit`，其他反馈形式、自适应搜索及 LLM 的权重收益仍待验证。
- `hard` 的公开诱饵平移量由隐藏目标样本的 logit 计算得到。`hard_fixed` 将平移量固定为 $-2$。生成器用菜单构造保留库并筛选案例，跨 suite 的差异可能同时反映保留库和入选案例变化。[上游生成器](https://github.com/alexcarterhq/wspbench/blob/v0.2.2/experiments/repair_hard_cases.py)

## 在 Windows 项目副本上复跑

在 `C:\Users\user\wspb` 用 `pc_run.sh` 执行以下命令。它已设置 `PYTHONPATH=src` 对应的 PC 路径。脚本默认从 `C:\Users\user\ext\alexcarterhq-wspbench-8d12f83\experiments` 加载上游源码，也支持 `--wspbench-src` 或 `WSPBENCH_SRC`。JSONL 需使用新路径，避免覆盖已有结果。种子 ≥ 100000 需要 `--allow-scored`，本次只运行开发和校准种子。

```bat
set PYTEST_ADDOPTS=-p no:cacheprovider&& set OPENBLAS_NUM_THREADS=1&& set OMP_NUM_THREADS=1&& .venv\Scripts\python.exe -m pytest tests\test_wspbench_recompute.py -q
set OPENBLAS_NUM_THREADS=1&& set OMP_NUM_THREADS=1&& .venv\Scripts\python.exe scripts\run_wspbench_recompute.py --seeds 1-40 --suite hard --suite hard_fixed --out runs\wspbench_recompute\dev.jsonl
.venv\Scripts\python.exe scripts\analyze_wspbench_recompute.py runs\wspbench_recompute\dev.jsonl --expect-dev > runs\wspbench_recompute\dev_summary.txt
.venv\Scripts\python.exe scripts\run_wspbench_recompute.py --seeds 100000
```

最后一条命令预期以状态码 2 拒绝种子。开发批次的 [dev.jsonl](../runs/wspbench_recompute/dev.jsonl) 有 18,400 行，覆盖 400 个案例，每例 46 个组合。`--expect-dev` 校验两套种子和案例数量，再输出全文汇总。
