# 预注册：从 LLM 会话提炼的不读权重脚本（lean）在 R1 留出版本上的评测（2026-12-05，计分计算之前写）

写完算 sha256，提交 OpenTimestamps 时间戳，和时间一起记进 `../../进度.md`，之后不改；要改就另写一份带哈希的补充说明，并在论文里写明。冻结要用户批准。

来由：12-03 MultiPlan 满分方案改法 4「把我们试过的最好算法做硬」（`../../论文/审阅/12-03_MultiPlan_满分/汇总建议.md`）；12-04 三家模拟审稿仍把「中间档和冗余档的价格只是自写算法的上界、不读权重的 LLM 在 r=4 比脚本还省（715 对 1,572）」列为共识弱点（`../../论文/审阅/12-04_MultiPlan/`）。用户 12-04 回「照推荐开工」，第二批第 1 步含「lean 提炼脚本写预注册，冻结后在计分版本上正式跑，替换表 1 的脚本基线」。

## 写之前看过什么、做过什么

看过的结果：
- `runs/distilled/results.jsonl`、`summary.txt`：提炼算法两个变体在全部 R1 任务**版本 0、1**、种子 0 上的探索性运行（12-03，288/288 成功）；`docs/distilled_strategy.md`（提炼过程和逐格结果）。
- `runs/blackbox/redundant_shrink.jsonl`、`redundant_r5new.jsonl`、`redundant_r45*.jsonl`、`redundant.jsonl`：`raw_group_shrink`（improved GT）和 `raw_group_test`（GT）在版本 0、1 上的结果。
- `runs/r45pair/`、`runs/r45pair_b20k/`、`runs/black_tools/`：不读权重 LLM 会话（版本 0）。
- `runs/tight_bounds/summary.txt`：定理 L、U 的逐任务数值。

冻结前做过的计算，只有：上面这些已有结果；12-05 在远程 PC 上把探索性结果和 improved GT 按（任务, 版本）配对算了一遍（12 格 r=2..5，104 对里 lean 更少 102 对、更多 2 对，2 对都在 S4 r=5，比值最大 1.13）。

**版本 2、3 从没跑过任何查询算法**：12-05 在远程 PC 上扫过 `runs/` 下全部 jsonl，R1 任务版本 2、3 只出现在 `runs/window_cert.jsonl`（窗口证书的机器检查，不是查询算法）。本机同样没有。

判定由跑之前写好的脚本（`scripts/analyze_distilled_scored.py`）机械打印，结果照记，不改判定。计算都在远程 PC 上跑。

## 评测什么

**算法：** `src/wspb/distilled.py` 的 `run_raw_group_distilled(..., variant="lean")`，即 `docs/distilled_strategy.md` §6 的 lean 变体：只用 `public_info_from_task` 给出的 11 个公开字段（`task.json` 的 9 个字段加提示词里的规则和目标两段文字），自己从规则重建窗口效应矩阵、由 $k/d$ 推出 $r$；不读权重、不拿预计算的 $E$、$D$。代码 12-03 写成后没改过（哈希见文末）。

**对照（同版本、同种子）：**
- `raw_group_shrink`（论文表 1 的 improved GT，另给 $E$、$D$）；
- `raw_group_test`（GT，另给 $E$、$D$）。只作描述。

**版本：** `data/redundant`、`data/redundant_r45`、`data/redundant_r5new` 里全部 R1 任务的**版本 2、3**。主分析是 S2–S4 × $r=2,3,4,5$ 共 12 格（每格 4 个规格，S4 $r=5$ 是规格 01–08 共 8 个），每格 8 个版本（S4 $r=5$ 16 个）。$r=1$ 的任务一起跑，只作描述。

**种子：** 0–4，`derive_seed(seed, task_id, version_idx, method_key)`；lean 的 `method_key` 照 `scripts/run_distilled.py` 写作 `raw_group_distilled_lean`，两个对照照 `scripts/run_blackbox.py` 写作方法名。三种算法的种子各自派生，互不相关。

**查询模型和计数：** 和论文表 1、`run_raw_group_test` 一致。raw 反馈、$s=k$，每次调用预言机计 1 次（含开头的空集查询和最后的核验查询），首次查到成功补丁即停，返回的补丁再用 `task.evaluate` 复核。

**预算：** 每个运行 20,000 次；S4 $r=5$ 的格另以 100,000 次跑一遍（只用来报 20,000 次内没解出的运行）。探索性运行里 lean 最多用了 4,407 次。

**命令（远程 PC，副本 `C:\Users\12252\wspb`）：**
```
.venv\Scripts\python.exe scripts\run_distilled_scored.py --allow-scored --seeds 0 1 2 3 4 --jobs 8
.venv\Scripts\python.exe scripts\analyze_distilled_scored.py
```
结果写 `runs/distilled_scored/scored.jsonl`，判定写 `runs/distilled_scored/scored_summary.txt`。`run_distilled_scored.py` 不带 `--allow-scored` 直接报错退出、不写文件。

## 机械检查（不是预测，过不了就是代码错，修好重跑后再报）

- K1：lean 的运行里 `note` 含 `evaluate_failed` 的为 0 条，`ambiguous` 计数全为 0。
- K2：每个运行的查询数不超过预算，每次查询清零的单元数不超过 $k$（运行脚本用计数包装器记录）。

## 预测（看过版本 0、1 的探索性结果、没看版本 2、3 时写）

记号：一个运行的查询数，没在预算内解出记为无穷。「五种子中位」= 一个格里全部（版本 × 种子）运行的查询数中位。配对 = 同一任务、同一版本、同一种子号的 lean 和 `raw_group_shrink`。主分析只算 $r=2..5$ 的 12 格，预算 20,000。

- **D1（主预测）：** 12 格里每一格，lean 的五种子中位都小于 `raw_group_shrink` 的五种子中位。
  - 探索性：12/12，比值 0.29–0.76（S4 $r=5$ 0.74）。
- **D2（配对）：** 12 格合计的全部配对里，lean 查询更少的 ≥ 90%；S4 $r=5$ 一格单独 ≥ 70%。
  - 探索性：102/104 = 98%；S4 $r=5$ 14/16 = 87.5%。S4 $r=5$ 单次运行的随机波动约 600–800 次，和两者中位差（约 935）同量级，所以只要求 70%。
- **D3（和 LLM 比）：** S4 $r=4$ 一格 lean 的五种子中位 ≤ 715（不读权重 Gemini 4 Neon 在同规格版本 0 上 4 个会话的中位）。
  - 探索性：654（版本 0 686.5，版本 1 650）。余量约 9%，换版本后可能不成立。
- **D4（不失败）：** lean 的全部运行（12 格，5 个种子）都在 20,000 次内解出。
  - 探索性：288/288（含 $r=1$），最多 4,407 次。

**判定：**
- D1、D2、D4 都成立 → **成立**；
- D1 成立，D2 或 D4 不成立 → **部分成立**；
- D1 不成立（10–11 格成立也算不成立）→ **不成立**。
- D3 单独判定、单独报，不进总判定：它只决定能不能说「脚本追平了 LLM」。

## 描述（跑完后算，不进判定）

- 每格 lean、`raw_group_shrink`、`raw_group_test` 的五种子中位、四分位、最大值，各在 20,000 次内的解出数；S4 $r=5$ 另报 100,000 次的。
- 每格 lean ÷ shrink 的配对比值四分位；版本 2 和版本 3 分开的中位。
- 每格 lean 中位和定理 L 的期望下界、定理 U（SL 算法）的期望上界（`runs/tight_bounds/per_task.jsonl` 的逐任务数取格中位）并排列出。定理 L 对任何算法都成立，不是预测；定理 U 是另一个算法的上界，lean 落在它上面或下面都不说明问题。
- $r=1$ 三格的同样统计。

## 写稿

- **成立：** 表 1 R1 各行「不读权重脚本」一栏换成 lean 在留出版本 2–3 上的五种子中位，括号里并列同版本 `raw_group_shrink` 的中位，题注写明「distilled from weight-free LLM sessions on version 0, evaluated on held-out versions 2–3, preregistered」，并写明 lean 不拿 $E$、$D$。正文 C2 一句：不读权重的 LLM 比脚本省，是因为它的查询策略更好，把策略写成脚本后脚本也一样省；表 1 题注里「the weight-free LLM undercuts improved GT」那句随之改写。附录 `app_algorithms.tex` 加一段 lean 的算法说明（取自 `docs/distilled_strategy.md` §6），`app_prereg.tex` 加文件表一行和 `scored_summary.txt` 原样输出。
- **D3 成立：** 可以写「the distilled script matches the weight-free LLM at $r=4$ (X vs. 715)」。D3 不成立：只写两者的数，不说追平。
- **部分成立：** 照实报 D1–D4；表 1 换成 lean 的数，但 D2 或 D4 不成立的格在题注里标明。
- **不成立：** 表 1 不换，附录照实报这次的结果和探索性结果的差别。
- 不论结果，`scored_summary.txt` 的原样输出和这份文件的哈希写进附录 `app_prereg.tex`。

## 代码的文件哈希（sha256，冻结前本机和远程 PC 两份逐个核对）

算法和判定：
- `src/wspb/distilled.py`：`29079828667d18f90634ece28376661c6ed29799c41a5a31b417ea4060be5ed4`
- `scripts/run_distilled_scored.py`：`35e8404c870012a008db574fcdc811400eab56a68c7602608943d73d55ee0866`
- `scripts/analyze_distilled_scored.py`：`d02297d975885eabb72bd881d79c3949d09dc4cb8a45741ce66259b8e3e40aa5`

它们依赖的已有代码：
- `src/wspb/blackbox.py`：`7aef5d1894b3c5c06e5785ef376da4824230b27fe06276a46cdae926e921886c`
- `src/wspb/tasks.py`：`6f979cfb59cce6c6ffa15b6e7fce0921be0f1036667b6b77ddc627f4a5e781dc`
- `src/wspb/patches.py`：`920be93cc2f91590e31f2f05a0348a31b10606cdcd416a0bebf753a57bec3ecf`
- `scripts/run_blackbox.py`：`de0d94c2aa6bde918013d37fa79c08081735093c902c863001ec633d42159e5d`
- `scripts/run_distilled.py`：`450352d35c06ecfb7e8b95f6f670d1ddfb3b01ed079d31152d601946cbf0d473`
