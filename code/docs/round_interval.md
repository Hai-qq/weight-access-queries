# rounded 反馈下的区间估计与主动查询

本文记录主基准 S4 L2.5 在 rounded 反馈档上的区间估计与主动查询消融实验，用于确定正式评测组合、说明算法实现细节，并列出目前仍拿不准的结论。

## 问题与反馈

- **基准与版本划分**：主基准 S4 L2.5 共 16 个任务（`scripts/run_feedback_curves.py` 中的 `TASK_IDS`），每个任务 4 个版本。版本 2、3 为校准版本（共 32 个），版本 0、1 为正式计分版本（共 32 个）；「校准结果」到「计算成本」几节只报校准版本，计分版本的结果见「正式评测」一节。
- **rounded 反馈与区间约束**：每次查询清零一个单元集合 $S_q$（$|S_q| \le k$），返回全部 4,096 个输入上取整后的输出：
  $$y_q(x) = \mathrm{rint}\!\left(f_0(x) - \sum_{u \in S_q} a_u(x)\right).$$
  该观测等价于关于单元贡献的线性区间约束：
  $$y_q(x) - 0.5 \le f_0(x) - \sum_{u \in S_q} a_u(x) \le y_q(x) + 0.5.$$
  所有 4,096 个输入共用同一个设计矩阵 $X$（第 $q$ 行 $= [1,\ \text{清零指示向量}]$，对应参数 $\theta_0(x) = f_0(x)$、$\theta_u(x) = -a_u(x)$），只有右端观测 $y_q(x)$ 随输入变化。
- **计数与预算口径**：查询数以 `QueryOracle` 的 `n_queries` 为准（含空集、单单元与核验查询），首次查到成功补丁即停，返回的补丁再用 `task.evaluate` 复核。单次运行预算为 20,000 次查询。
- **已有基线 `LS-round`**：实现在 `src/wspb/blackbox.py` 的 `run_round_lsq`。先查空集和 $H$ 个单单元，再均匀随机抽查新的 $k$ 子集；查询数达到 $(H+1)\cdot 2^j$ 时逐输入做最小二乘，交给离线求解器 `solve_offline` 给出最多 6 个候选并逐个核验（每个候选耗 1 次查询，核验结果同样并入回归数据）。

已有基线将取整输出直接当作点观测做最小二乘，未利用 $\pm 0.5$ 的区间约束；本实验拆分检验区间估计器与主动查询策略各自的贡献。

## 算法与参数

实现位于 `src/wspb/round_interval.py`，入口为 `run_round_interval(oracle, spec, rng, budget, *, estimator, policy)`。

### 估计器

- **`ls`**：逐输入最小二乘，在线累计充分统计量 $X^\top X$ 和 $X^\top Y$，无需留存历史查询矩阵。
- **`deadzone`**：最小化带 ridge 正则的区间死区损失：
  $$\sum_q \sum_x \max\!\left(|\hat y_q(x) - y_q(x)| - 0.5,\, 0\right)^2 + \lambda \|\theta\|^2.$$
  算法以最小二乘解热启动；每步把当前预测截断到区间 $[y - 0.5,\, y + 0.5]$ 内，再对截断后的预测做一次带 ridge 的最小二乘（等价于以 $X^\top X + \lambda I$ 为预条件的梯度步），外加 Nesterov 动量外推。输入按 256 个一块向量化处理以控制内存；观测矩阵以 `int16` 存储，超出范围时自动加宽为 `int64`。

### 查询策略

- **`uniform`**：与 `LS-round` 相同——先查空集和 $H$ 个单单元，之后均匀随机抽新的 $k$ 子集；查询数到 $(H+1)\cdot 2^j$ 时重新拟合，调用 `solve_offline` 给出最多 6 个候选逐个核验，核验结果同样加入回归数据。
- **`thompson`**：开头相同（空集和 $H$ 个单单元）；之后重拟合的时刻按「下一次 $= n + \max(16,\, \lfloor n/2 \rfloor)$」（$n$ 为本次重拟合时的已观测数，约每 1.5 倍一次）。每一步按当前估计对 $a_u$ 施加高斯扰动（尺度见下表与「拿不准的地方」第 2 条）后调用 `solve_offline`（`max_restarts=0`）得到一个候选；候选未查过就直接查询，通过即结束，不通过则将该观测加进约束；候选已查过就退回均匀随机抽一个未查过的 $k$ 子集。

### 四个组合与参数表

估计器与查询策略构成四个组合：`ls+uniform`、`deadzone+uniform`、`ls+thompson`、`deadzone+thompson`。其中 `ls+uniform` 直接调用 `run_round_lsq`，与 `LS-round` 是同一份代码，仅随机种子派生标签不同（`derive_seed(seed, task_id, version_idx, "round_interval_ls+uniform")`），因此两者差异纯属种子抽样。

下表参数全部在写代码时一次定下；12-03 的执行记录里没有在校准版本上扫参数，校准仅用于比较四个组合：

| 参数 | 值 | 作用 |
| :--- | :--- | :--- |
| `_RIDGE`（$\lambda$） | `1e-6` | 区间拟合的 ridge |
| `_FIT_STEPS` | `24` | 区间拟合最多迭代步数 |
| `_FIT_TOL` | `1e-6` | 系数最大变化小于它就提前停 |
| `_INPUT_BLOCK` | `256` | 每块同时处理的输入数（控内存） |
| `_ROUND_NOISE_STD`（$\sigma$） | $1/\sqrt{12}$ | 取整误差的标准差 |
| Thompson 重拟合间隔 | $\max(16,\, \lfloor n/2 \rfloor)$ | 下一次重拟合在 $n + \max(16,\, \lfloor n/2 \rfloor)$ |
| `uniform` 重拟合点 | $(H+1)\cdot 2^j$ | 与 `LS-round` 相同 |

## 校准结果

以下数字来自 `runs/round_interval/calib_summary.txt`（32 个校准版本，预算 20,000 次；Thompson 两组仅跑了种子 0）。

### 预算曲线与中位查询数

种子 0 解出数（1,000 / 2,000 / 5,000 / 10,000 / 20,000 次内）与首次成功查询数中位：

| 组合 | 1,000 | 2,000 | 5,000 | 10,000 | 20,000 | 首次成功中位 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ls+uniform` | 6/32 | 15/32 | 26/32 | 30/32 | 31/32 | 2,689 |
| `deadzone+uniform` | 8/32 | 23/32 | 32/32 | 32/32 | 32/32 | 1,441 |
| `ls+thompson` | 8/32 | 18/32 | 26/32 | 31/32 | 31/32 | 1,746.5 |
| `deadzone+thompson` | 8/32 | 26/32 | 32/32 | 32/32 | 32/32 | 1,413 |
| `LS-round` | 5/32 | 13/32 | 24/32 | 29/32 | 31/32 | 2,849 |

五种子平均解出比例与 160 次运行首次成功中位（仅 `uniform` 两组与 `LS-round` 五种子齐备）：

| 组合 | 1,000 | 2,000 | 5,000 | 10,000 | 20,000 | 160 次首次成功中位 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ls+uniform` | 14.37% | 40.62% | 78.75% | 91.25% | 96.88% | 2,881 |
| `deadzone+uniform` | 21.25% | 70.00% | 95.62% | 100.00% | 100.00% | 1,441 |
| `LS-round` | 11.88% | 38.75% | 76.25% | 90.00% | 96.88% | 2,881 |

五种子共 160 次运行中，`deadzone+uniform` 全部解出（最晚一次 5,953 次），2,000 次内解出比例达 70.00%（`LS-round` 为 38.75%，`ls+uniform` 为 40.62%），160 次首次成功中位从 2,881 降至 1,441。在 `sweep_S4_L25_d0_10c3` 版本 2 上，`LS-round` 五个种子均未解出（其预算曲线跑到 $10^6$ 次），而 `deadzone+uniform` 五个种子全部解出。

### 配对比较

同一版本、同一种子比较首次成功查询数，未解出记为 $+\infty$；「比值」仅在两边均解出的配对上取左比右的几何平均：

| 对比（左 vs 右） | 范围 | 更早 / 更晚 / 相同 | 几何平均比值 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| `deadzone+uniform` vs `LS-round` | 五种子（160 对） | 98 / 0 / 62 | 0.598（155 对） | 四分位 0.5 / 0.5 / 1.0；按版本五种子中位：21 更早、11 相同、0 更晚 |
| `deadzone+uniform` vs `LS-round` | 种子 0（32 对） | 20 / 0 / 12 | 0.585 | — |
| `deadzone+uniform` vs `ls+uniform` | 五种子（160 对） | 92 / 1 / 67 | 0.628（155 对） | 估计器效应（`uniform` 下） |
| `deadzone+uniform` vs `ls+uniform` | 种子 0（32 对） | 16 / 0 / 16 | 0.654 | 估计器效应（种子 0） |
| `deadzone+thompson` vs `ls+thompson` | 种子 0（32 对） | 21 / 3 / 8 | 0.689 | 估计器效应（`thompson` 下） |
| `deadzone+thompson` vs `deadzone+uniform` | 种子 0（32 对） | 23 / 9 / 0 | 0.876 | 查询策略效应（`deadzone` 下） |
| `ls+thompson` vs `ls+uniform` | 种子 0（32 对） | 20 / 11 / 1 | 0.833 | 查询策略效应（`ls` 下） |
| `ls+uniform` vs `LS-round` | 五种子（160 对） | 33 / 27 / 100 | — | 种子噪声参照（同算法不同种子） |

`deadzone+uniform` 相对 `LS-round` 在五种子 160 对上实现 98 早、0 晚、62 同（按版本中位 21 早、11 同、0 晚），表现为单边改进。作为参照，同算法换种子的 `ls+uniform` 对 `LS-round` 为 33 早、27 晚、100 同，接近对称波动，表明区间估计的收益并非种子噪声。

## 哪一部分带来了提升

- **主要提升来自 `deadzone` 估计器**：固定 `uniform` 时，将 `ls` 换为 `deadzone` 在五种子 160 对上取得 92 早、1 晚、67 同，几何平均比值 0.628，160 次中位减半（1,441 对 2,881），并在 `LS-round` 五个种子都没解出的 `sweep_S4_L25_d0_10c3` 版本 2 上五个种子都解出；固定 `thompson` 时，`deadzone` 对 `ls` 同样有 21 早、3 晚、8 同，比值 0.689。
- **`thompson` 的额外收益小且归因不清**：在种子 0 上，`thompson` 相对 `uniform` 的比值为 0.876（`deadzone` 下，中位 1,413 对 1,441）和 0.833（`ls` 下，中位 1,746.5 对 2,689）；在 `deadzone` 下，两组种子 0 均在 5,000 次内 32/32 全部解出。且该小幅增益混杂了更密重拟合与每步核验等因素（见「拿不准的地方」第 2 条）。

综上，查询效率的改善主要由利用取整区间约束的 `deadzone` 估计器贡献，查询策略 `thompson` 只带来次要且归因不纯的边际缩减。

## 计算成本

下表为单行用时（单进程单线程）；记录混了本机 Mac 与远程 Windows PC 两台机器，只看量级：

| 组合 | 统计行数 | 单行中位 | 单行最长 | 合计 CPU 时间 |
| :--- | ---: | ---: | ---: | ---: |
| `ls+uniform` | 160 行（五种子） | 4 秒 | 62 秒 | 约 1.1 CPU 小时 |
| `deadzone+uniform` | 160 行（五种子） | 5 秒 | 71 秒 | 约 1.2 CPU 小时 |
| `deadzone+thompson` | 32 行（种子 0） | 1,675 秒 | 38,931 秒 | 46.7 CPU 小时 |
| `ls+thompson` | 32 行（种子 0） | 2,596 秒 | 74,158 秒 | 81.8 CPU 小时 |

`deadzone+uniform` 相对 `ls+uniform` 几乎没有额外计算负担（单行中位 5 秒对 4 秒，五种子合计约 1.2 对 1.1 CPU 小时）。相比之下，Thompson 两组未能做到任务书要求的「单个版本 10 分钟内」，主要开销是每一步都调用 `solve_offline`（12-03 试跑时，一个较难检查点上单次调用耗时 10.5 秒）。按种子 0 耗时估算，为 Thompson 两组补跑种子 1–4 需再花约 514 CPU 小时，而它相对 `uniform` 的查询收益很小，因此未继续运行种子 1–4。

## 正式评测（计分版本，12-04）

照预注册 `prereg/2026-12-04_rounded_interval.md` 跑（冻结 sha256 `43c1b29c…a13a`，12-04 01:21:49 UTC 提交 OpenTimestamps，回执在同目录 `.ots`）。只跑 `deadzone+uniform`，16 个任务的版本 0、1 共 32 个版本，种子 0–4，预算 20,000，在远程 PC 上跑。判定由 `analyze_round_interval.py --versions scored` 机械打印，原样输出在 `runs/round_interval/scored_summary.txt`：K 通过（`evaluate_failed` 0 条），R1、R2、R3 都成立，**总判定成立**。

| | 1,000 | 2,000 | 5,000 | 10,000 | 20,000 | 种子 0 中位 | 五种子中位 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deadzone+uniform` 种子 0 | 5/32 | 16/32 | 32/32 | 32/32 | 32/32 | 1,945 | 1,489 |
| `LS-round` 种子 0 | 4/32 | 8/32 | 18/32 | 29/32 | 30/32 | 2,945 | 2,913 |
| `deadzone+uniform` 五种子平均 | 16.25% | 53.75% | 96.88% | 100.00% | 100.00% | | |
| `LS-round` 五种子平均 | 10.62% | 23.12% | 63.12% | 89.38% | 96.25% | | |

- R1（配对，160 对）：更早 108、更晚 1、相同 51（预测更早 ≥ 64、更晚 ≤ 8）。唯一更晚的是 `sweep_S4_L25_d0_09c1` 版本 1 种子 2（1,441 对 721）。
- R2：种子 0 在 5,000 次内解出 32/32（预测 ≥ 24）。
- R3：五种子 160 次运行的首次成功中位 1,489（预测 ≤ 2,000）。
- 描述（不计入判定，跑完后算的）：两边都解出时比值几何平均 0.572（154 对），四分位 0.5 / 0.5 / 1.0，和校准一样是「提早一个检查点或同一个检查点」；按版本取五种子中位，32 个版本里 25 个更早、7 个相同、0 个更晚。`LS-round` 在 20,000 次内没解出的 6 次运行（`08c1` 版本 0、`09c3` 版本 1、`10c1` 版本 1 各 2 次）`deadzone+uniform` 全部解出（1,457–2,881 次）；160 次全部解出，最晚 5,953 次。用时每行中位 11.8 秒，最长 132.9 秒，合计 0.71 CPU 小时。
- 种子 0 中位 1,945 是第 16、17 小的两个值（1,489 和 2,401）的平均，正好落在两个检查点之间；五种子中位 1,489 更稳。

## 拿不准的地方

1. **检查点量化**：`uniform` 两组只在 $(H+1)\cdot 2^j$ 处求解（各任务 $H$ 不同，检查点也不同），首次成功基本只能出现在某个检查点之后的核验查询上（随机抽样碰巧命中目标的情况可忽略）。`deadzone+uniform` 比 `LS-round` 的比值四分位是 0.5 / 0.5 / 1.0，说明它要么提早一个检查点、要么落在同一个检查点；「中位减半」就是「提早一个检查点」，不是连续意义上的两倍效率。
2. **Thompson 的扰动尺度**：实现里 `scale = σ · diag((XᵀX)⁻¹)`，照任务书字面「对角线乘噪声标准差」写成了方差量级，而后验标准差应是 $\sigma\sqrt{[(X^\top X)^{-1}]_{uu}}$。两者之比是 $\sqrt{[(X^\top X)^{-1}]_{uu}}$，在一千次左右的查询量下约小 15 倍（推断，按对角线约 $1/200$ 估算）。因此实测的 `thompson` 扰动很小，更接近「频繁重拟合 + 贪心提案」；它比 `uniform` 好的那一点，分不清来自探索、来自更密的重拟合（约 1.5 倍一次对 2 倍一次），还是来自每步都核验提案。要改成标准差须重跑校准，本次未改。
3. **Thompson 只有种子 0**：它与 `uniform` 的配对对比只有 32 对，没有五种子数据。
4. **参数未调优**：全部参数在写代码时一次定下，没有在校准版本上调过；换一组参数结果会不会更好不知道。
5. **计分版本只评测了 `deadzone+uniform`**：其他三个组合只在校准版本上跑过，它们的计分表现不知道（结果见上一节）。
6. **计时混机**：用时记录混了本机 Mac 和远程 Windows PC 两台机器，只能作量级判断。

## 复现命令

本项目的计算都在远程 Windows PC 上运行（副本目录 `C:\Users\user\wspb`，使用 `.venv\Scripts\python.exe`），本机只改文件。校准脚本支持续跑（跳过已有行），结果追加写入 `runs/round_interval/calib.jsonl`。

```bash
# 校准：uniform 两组五种子
python scripts/run_round_interval.py --versions calib --algos deadzone+uniform ls+uniform --seeds 0 1 2 3 4 --jobs 8

# 校准：thompson 两组种子 0
python scripts/run_round_interval.py --versions calib --algos deadzone+thompson ls+thompson --seeds 0

# 汇总校准结果，写 runs/round_interval/calib_summary.txt（LS-round 读 runs/feedback_curves/calib.jsonl，不重跑）
python scripts/analyze_round_interval.py
```

在远程 Windows PC 上运行时把 `python` 换成 `.venv\Scripts\python.exe`。对应测试在 `tests/test_round_interval.py`。

正式版本的评测和判定照预注册 `prereg/2026-12-04_rounded_interval.md` 的命令跑：`run_round_interval.py --versions scored --allow-scored --algos deadzone+uniform`，再用 `analyze_round_interval.py --versions scored` 写 `runs/round_interval/scored_summary.txt` 并机械打印 R1–R3。12-04 已照此跑完。
