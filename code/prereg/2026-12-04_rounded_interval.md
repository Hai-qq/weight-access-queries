# 预注册：rounded 档区间估计（deadzone+uniform）在计分版本上的评测（2026-12-04，计分计算之前写）

写完算 sha256，提交 OpenTimestamps 时间戳，和时间一起记进 `../../进度.md`，之后不改；要改就另写一份带哈希的补充说明，并在论文里写明。用户 12-04 回「冻结并开跑」。

来由：12-03 MultiPlan 满分方案的改法 4「把我们试过的最好算法做硬」里的 rounded 一项（`../../论文/审阅/12-03_MultiPlan_满分/汇总建议.md`）：每个取整观测给出 $\pm 0.5$ 的区间约束，不再当噪声做最小二乘。用户 12-03 回「先做第一批」。

## 写之前看过什么、做过什么

看过的结果：
- `runs/round_interval/calib.jsonl`、`calib_summary.txt`：四个组合在校准版本上的结果（见下）。
- `runs/feedback_curves/scored.jsonl`、`scored_summary.txt`：12-02 预注册（`2026-12-02_step2_cpu.md`）的计分结果，含 LS-round 在计分版本上五个种子的首次成功查询数；这些已经写进论文（表 1「least squares 2,945; 31/32 by $10^6$」）。
- `runs/feedback_curves/calib.jsonl`：LS-round 在校准版本上的结果。

冻结前做过的计算，只有：单元测试；四个组合在校准版本（版本 2、3）上的运行（uniform 两组种子 0–4，Thompson 两组只有种子 0），以及校准汇总和配对比较。新算法在计分版本（版本 0、1）上一次都没跑过：`scripts/run_round_interval.py` 对 `--versions scored` 加了锁，不带 `--allow-scored` 直接报错退出、不写文件；12-03 执行方只为测试这把锁调用过一次（不带 `--allow-scored`；执行记录只存在会话临时目录里，没有长期保存）。本机和远程 PC 上都没有 `runs/round_interval/scored.jsonl`。

判定由跑之前写好的脚本（`scripts/analyze_round_interval.py --versions scored`）机械打印，结果照记，不改判定。计算都在远程 PC 上跑。

## 评测什么

**算法：** `deadzone+uniform`，即 `src/wspb/round_interval.py` 的 `run_round_interval(oracle, spec, rng, budget, estimator="deadzone", policy="uniform")`。查询和 LS-round 完全相同（空集、$H$ 个单单元，之后均匀随机新的 $k$ 子集，查询数到 $(H+1)\cdot 2^j$ 时求解、最多核验 6 个候选），只把每个检查点上的最小二乘换成区间拟合：

$$\min_\theta\ \sum_q\sum_x \max\big(|\hat y_q(x)-y_q(x)|-0.5,\ 0\big)^2+\lambda\|\theta\|^2,$$

$\hat y_q(x)$ 是 $f_0(x)-\sum_{u\in S_q}a_u(x)$ 的估计，$y_q(x)$ 是取整后的观测，$\theta$ 是每个输入的 $f_0(x)$ 和 $a_u(x)$。以最小二乘解热启动，带预条件和动量的投影迭代，$\lambda=10^{-6}$，最多 24 步，系数最大变化 < $10^{-6}$ 提前停。这些参数写代码时一次定下，没有在校准版本上扫过。

**版本：** 计分 = S4 L2.5 主批 32 个版本，即 `sweep_S4_L25_d0_{01,02,03,04,05c1,05c3,06c1,06c3,08c1,08c3,09c1,09c3,10c1,10c3,11c1,11c3}` 的版本 0、1，和 `fig:feedback`、12-02 第二部分相同。

**查询模型和计数：** 和 12-02 第二部分相同。s = k = 12，每次调用预言机计 1 次（含空集、单单元和核验查询），首次查到成功补丁即停，返回的补丁再用 `task.evaluate` 复核。预算 20,000 次。

**种子：** 0–4，`derive_seed(seed, task_id, version_idx, "round_interval_deadzone+uniform")`。五个种子都计入判定（12-02 是种子 0 为主、其余描述）：这个算法单个版本只要几秒，而检查点量化让单个种子的中位数跳得厉害。

**命令（远程 PC，副本 `C:\Users\12252\wspb`）：**
```
.venv\Scripts\python.exe scripts\run_round_interval.py --versions scored --allow-scored --algos deadzone+uniform --seeds 0 1 2 3 4 --jobs 8
.venv\Scripts\python.exe scripts\analyze_round_interval.py --versions scored
```
结果写 `runs/round_interval/scored.jsonl`，判定写 `runs/round_interval/scored_summary.txt`。

**为什么不评测 Thompson：** 校准上 Thompson 查询策略只比 uniform 略好（种子 0：deadzone+thompson 对 deadzone+uniform 23 个版本更早、9 个更晚，两边都解出时比值几何平均 0.876），算力却贵约 300 倍（每个版本中位 1,675 秒对 5 秒，种子 0 合计 46.7 CPU 小时）；它的扰动尺度用的是 $\sigma\cdot[(X^\top X)^{-1}]_{uu}$ 而不是标准差 $\sigma\sqrt{[(X^\top X)^{-1}]_{uu}}$，实际扰动很小，比 uniform 好的那一点分不清来自探索还是来自更密的重拟合。Thompson 只作为校准消融写进附录，不在计分版本上跑。

**为什么预算 20,000：** 校准上 deadzone+uniform 五个种子 160 次全部在 5,953 次内解出。LS-round 在计分版本上 20,000 次以上的结果只作描述。

## 校准结果（`runs/round_interval/calib_summary.txt`，32 个校准版本）

- 种子 0 在 1,000、2,000、5,000、10,000、20,000 次内解出：deadzone+uniform 8、23、32、32、32；LS-round 5、13、24、29、31；首次成功中位 1,441 对 2,849。
- 五种子平均解出比例：deadzone+uniform 21.25%、70.00%、95.62%、100%、100%；LS-round 11.88%、38.75%、76.25%、90.00%、96.88%。五种子 160 次运行的首次成功中位 1,441 对 2,881。
- 配对（同版本同种子，160 对）：deadzone+uniform 比 LS-round 更早 98、更晚 0、相同 62；两边都解出时比值几何平均 0.598，四分位 0.5 / 0.5 / 1.0，即要么提早一个检查点、要么同一个检查点。
- 种子噪声的参照：`ls+uniform` 和 LS-round 是同一份代码、只差种子派生标签，160 对里更早 33、更晚 27、相同 100。
- 提升几乎全来自估计器：deadzone+uniform 对 ls+uniform，160 对里更早 92、更晚 1、相同 67。

## 机械检查（不是预测，过不了就是代码错，修好重跑后再报）

- K：deadzone+uniform 的 160 行里，`note` 含 `evaluate_failed`（返回的补丁复核不过）的为 0 条。

## 预测（看过校准版本和 LS-round 的计分结果、没看新算法的计分结果时写）

首次成功查询数两边都在 20,000 处右删失：没解出或首次成功 > 20,000 的记为无穷，两边都是无穷算相同。

- **R1（配对，主预测）：** 计分版本 160 对（32 个版本 × 5 个种子）里，deadzone+uniform 比 LS-round 更早的 ≥ 64 对，更晚的 ≤ 8 对。校准是 98 和 0。同一版本的 5 个种子不独立，把 32 个版本当独立样本估算，98/160 的比例约有 ±14 对的标准差，64 留了约 2.5 个标准差；种子噪声单独就会给出约 27 对更晚（见上面的参照），8 远低于它。
- **R2：** 种子 0 在 5,000 次内解出 ≥ 24/32。LS-round 在计分版本上 5,000 次 18/32、10,000 次 29/32；如果全部提早一个检查点，5,000 次处约等于 LS-round 的 10,000 次处。校准上 LS-round 种子 0 在 5,000 次以后才解出的 8 个版本，deadzone+uniform 全在 5,000 次内解出，所以留 5 个版本的余量。
- **R3：** 五种子 160 次运行的首次成功中位 ≤ 2,000。LS-round 在计分版本上是 2,913（五种子）、2,945（种子 0）。因为检查点量化，这条等于说「中位至少提早一个检查点」。校准上是 1,441 对 2,881。

**判定：** R1、R2、R3 都成立 → 成立；R1 成立、R2 或 R3 不成立 → 部分成立；R1 不成立 → 不成立。K 不过时不报判定。

## 写稿

- 成立：rounded 档「最佳实测」换成 deadzone+uniform（表 1、摘要、引言、结论里的 2,945 改成它的种子 0 中位，并注明预算 20,000、五种子中位）；rounded 档曲线在 20,000 以内逐点取含它在内的最大值，20,000 以上照旧只有 LS-round 等已有算法；附录 `app_algorithms.tex` 加一段算法说明和校准消融（含 Thompson 的用时和扰动尺度问题）。正文写法：「同样的均匀随机查询，只把取整观测当成区间而不是噪声，中位就提早一个检查点」，不写「效率翻倍」。
- 部分成立：照实报三个数；正文只说配对上不比 LS-round 差、多数更早，不改「最佳实测」的中位数，除非 R3 成立。
- 不成立：正文不改，附录照实报这次的结果和校准结果的差别。
- 不论结果，`scored_summary.txt` 的原样输出和这份文件的哈希写进附录 `app_prereg.tex`。

## 代码的文件哈希（sha256，12-04 本机和远程 PC 两份逐个核过，一致）

算法和判定：
- `src/wspb/round_interval.py`：`88ad0d845595dd587aea764a440718328ca53d8aa4e69c32d38f756c363a691a`
- `scripts/run_round_interval.py`：`9482ee9302a50ab27195abfa6dbc04656a5e7b908ac01e4e8dda81f06633cbac`
- `scripts/analyze_round_interval.py`：`b3c72a73b1e9055e0319151f76e77fb33f7026d164bfcf056f22ed40446b0133`

它们依赖的已有代码：
- `src/wspb/blackbox.py`：`7aef5d1894b3c5c06e5785ef376da4824230b27fe06276a46cdae926e921886c`
- `src/wspb/tasks.py`：`6f979cfb59cce6c6ffa15b6e7fce0921be0f1036667b6b77ddc627f4a5e781dc`
- `src/wspb/patches.py`：`920be93cc2f91590e31f2f05a0348a31b10606cdcd416a0bebf753a57bec3ecf`
- `scripts/run_feedback_curves.py`：`9637ea4ee77b032882709d0a5bc03124a9bb698664d4f8c5911e258f543a9855`
- `scripts/run_blackbox.py`：`de0d94c2aa6bde918013d37fa79c08081735093c902c863001ec633d42159e5d`

判定脚本在真实的 LS-round 计分结果上空跑过一次（没有新算法的行）：LS-round 种子 0 在 1,000 到 20,000 次内依次解出 4、8、18、29、30，种子 0 中位 2,945，五种子中位 2,913，和论文现稿一致；三条预测都打印「数据未齐」。
