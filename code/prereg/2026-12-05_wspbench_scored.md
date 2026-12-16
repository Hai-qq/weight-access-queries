# 预注册：WSPBench v0.2.2 选择性修复任务按本文查询协议复算，计分种子（2026-12-05，计分计算之前写）

写完算 sha256，提交 OpenTimestamps 时间戳，和时间一起记进 `../../进度.md`，之后不改；要改就另写一份带哈希的补充说明，并在论文里写明。冻结要用户批准。

来由：论文引言用 WSPBench 立题（读权重加探针修好的故障远多于只有探针）。本文主张权重值多少取决于反馈和查询预算；WSPBench 只给每个案例提交前 2 个输入、提交后最多 2 次补丁测试。第二批第 1 步含「WSPBench 按本文协议复算」，用户 12-04 回「照推荐开工」。

## 写之前看过什么、做过什么

- 开发种子 1–40（`hard`、`hard_fixed` 两个 suite 各 160 个故障、40 个干净对照）上的全部结果：`runs/wspbench_recompute/dev.jsonl`、`dev_summary.txt`、文档 `docs/wspbench_recompute.md`。要点：WSPBench 预算点（`free_scan` K=2、P=2）两个 suite 都是 12/160（7.5%）；`weight_sim` P=12 是 113/160（70.6%）、131/160（81.9%）；P=12 下 `free_scan` 要 K=14（扫完整张菜单）才追平，K=14 时两个脚本逐案例选同一个补丁；WSPBench 自带脚本 26/160；公开校准种子 82417 上自带脚本复现 1/5。
- 脚本和选择规则是看开发结果之前在任务书里定的，开发结果出来后没改。
- **计分种子 100000–100039 一次都没跑过**：`run_wspbench_recompute.py` 对种子 ≥ 100000 不带 `--allow-scored` 直接拒绝（PC 上测过）。

判定由跑之前写好的脚本（`scripts/analyze_wspbench_recompute.py --expect-scored` 末尾「预注册判定」一节，函数 `scored_verdicts`）机械打印，结果照记，不改判定。计算在远程 PC 上跑。

## 评测什么

- **案例：** WSPBench 公开生成器 `experiments/repair_hard_cases.py` 的 `make_cases(seed, fixed_decoy=...)`，种子 100000–100039，`hard`（`fixed_decoy=False`）和 `hard_fixed`（`True`）两个 suite，各 160 个故障、40 个干净对照。WSPBench 源码不改（PC 上 `C:\Users\12252\ext\alexcarterhq-wspbench-8d12f83`，v0.2.2）。
- **方法（和开发一样，代码哈希见文末）：** `free_scan`（不读权重，按公开菜单顺序逐项做补丁测试，K = 1..14，每次在固定 P ∈ {2, 4, 12} 个公开练习输入上读 `action`、`logit`）；`weight_sim`（读权重，在同样 P 个练习输入上本地模拟全部 14 项干预，0 次补丁测试）；WSPBench 自带脚本。选择规则两边相同。只评修复成败（`case.grade(...)["success"]`）。
- **命令（远程 PC）：**
```
.venv\Scripts\python.exe scripts\run_wspbench_recompute.py --seeds 100000-100039 --suite hard --suite hard_fixed --allow-scored --out runs\wspbench_recompute\scored.jsonl
.venv\Scripts\python.exe scripts\analyze_wspbench_recompute.py runs\wspbench_recompute\scored.jsonl --expect-scored > runs\wspbench_recompute\scored_summary.txt
```

## 机械检查（不是预测）

- K：两个 suite、三个 P 下，K=14 的 `free_scan` 和 `weight_sim` 逐案例选同一个补丁（两者看到的是同一份反馈，这是实现正确性的检查）。不过就是代码错，修好重跑后再报。

## 预测（只看故障案例）

- **W1：** 两个 suite 的 `free_scan` K=2、P=2 成功率都 ≤ 15%。（开发：7.5%、7.5%。）
- **W2：** `weight_sim` P=12 成功率 `hard` ≥ 60%、`hard_fixed` ≥ 70%。（开发：70.6%、81.9%。）
- **W3：** 两个 suite 在 P=12 下的最小追平 K（`free_scan` 成功数和 `weight_sim` 相差 ≤ 1 个案例的最小 K）都 ≥ 12。（开发：14、14。）
- **总判定：** 三条都成立 → 成立；W2 不成立或三条都不成立 → 不成立；其余 → 部分成立。

## 描述（不判定）

`analyze_wspbench_recompute.py` 的其余输出：两个 suite 故障和干净对照的完整 K × P 曲线、WSPBench 自带脚本成功率、三个 P 的最小追平 K、首次成功成本分布。

## 写稿

- **成立：** 引言（或讨论）加一句：在 WSPBench 公开生成器的新案例上，把每个菜单项在 12 个公开练习输入上都测一遍（14 次补丁测试、168 个输入探针），不读权重的脚本就和读权重的模拟脚本逐案例选同一个补丁；WSPBench 的预算（2 次补丁测试、每次 2 个输入）下前者 a%、后者 b%。并写明局限：读权重脚本只模拟公开练习输入，比 WSPBench 里读权重的 LLM 弱；没有重跑 LLM，案例是新生成的。附录 `app_prereg.tex` 加文件表一行和判定原样输出。
- **部分成立、不成立：** 照实报数，不写「扫完菜单就追平」这句的一般化说法。
- 引言里引用的 WSPBench 报告数字，写稿前对照 v0.2.2 公开报告逐个核对出处（开发文档发现公开校准报告里的数和引言口径不同）。

## 代码的文件哈希（sha256，冻结前本机和远程 PC 两份逐个核对）

- `src/wspb/wspbench_recompute.py`：`eb8da26e16840d9252a7d4dfdffdf900f0c60fbec9cb29434fc1e51ad328ae4c`
- `scripts/run_wspbench_recompute.py`：`a01d3ccd93d845df1c97025bbb1d823819b570037c29e4f5d95d82afcfdec3d7`
- `scripts/analyze_wspbench_recompute.py`：`c5038f3bf2ef76287091de873c8e58fe1bb6f74be1eb02d9a4664a8e41d178d7`
- WSPBench 源码包 `C:\Users\12252\ext\wspbench-v0.2.2.tar.gz`：`558a730fde03e7be9a0afe435e462e502fde3995219ff04c1647bea52c735190`
