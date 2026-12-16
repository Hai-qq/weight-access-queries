# 补充说明：计分运行期间远程 PC 上 `src/wspb/tasks.py` 被替换（2026-12-05，看任何计分结果之前写）

写完算 sha256，提交 OpenTimestamps 时间戳，和时间一起记进 `../../进度.md`，之后不改。

## 涉及的预注册

- `2026-12-05_distilled_lean.md`（lean 计分运行，PC 上约 09:44 启动）
- `2026-12-05_acc_tabu.md`（accuracy 禁忌搜索计分运行，PC 上 09:57:23 启动）
- `2026-12-05_wspbench_scored.md` 不依赖 `tasks.py`（它的冻结哈希表里也没有这个文件），列在这里只为说明已核对。

两份预注册都登记了 `src/wspb/tasks.py` 的 sha256 `6f979cfb59cce6c6ffa15b6e7fce0921be0f1036667b6b77ddc627f4a5e781dc`。

## 发生了什么

- 远程 harness 的改造（第二批第 2 步要用的 LLM 会话工具，另一个执行进程在做）给 `tasks.py` 的提示词渲染加了 `query_mode`、`remote` 两个参数和几条提示词常量，并在 PC 时间 2026-12-05 09:57:35 把改后的文件推到 PC 的运行目录。改后 sha256 `18205aea9be9d405b0a19c07dc2f12901435cee427e692f16136aa6fffb151c0`。
- 这时 lean 运行已经在跑，accuracy 运行刚在 12 秒前启动。两者的工作进程在启动时导入模块（lean 用 `ProcessPoolExecutor`、accuracy 用 `spawn` 进程池，都不设每进程任务上限），所以很可能都用的旧版；但 accuracy 进程池的子进程导入时刻离替换只有十来秒，不能排除用了新版。
- 两版的完整差异原样存在 `2026-12-05_supp_tasks_py.diff`（sha256 `2fedbaf4d4c2b17bcc81f27bacb2c644cb0050f19703799e84df89ef7f65ea85`）。旧版来自之前会话留下的备份，哈希和预注册登记的一致。

## 为什么不影响计分结果

- 差异只在 `TaskSpec.render_prompt`（生成给 LLM 的提示词文字）和新增的提示词常量；任务构造、`evaluate`、成功集合计算、读写都没改。新参数取默认值（`query_mode="raw"`、`remote=False`）时，渲染出的文字和旧版逐字相同（读差异核对，没有运行比对）。
- 计分代码不调用提示词渲染：`src/wspb/acc_search.py`、`distilled.py`、`blackbox.py`、`patches.py`，`scripts/run_acc_search.py`、`run_distilled_scored.py`、`run_distilled.py`、`run_blackbox.py`、`analyze_acc_search.py`、`analyze_distilled_scored.py` 里搜 `render_prompt`、`PROMPT_`、`QUERY_OUTPUT`、`REMOTE_`，一处都没有。
- 所以不论工作进程导入的是哪一版，计分运行的每次查询、每次复核都相同。不重跑，结果照原预注册判定。

## 其余冻结文件

PC 上逐个核对过（2026-12-05 约 10:00），和预注册登记一致：`wspbench_recompute.py`、`run_wspbench_recompute.py`、`analyze_wspbench_recompute.py`、WSPBench v0.2.2 源码包、`acc_search.py`、`run_acc_search.py`、`analyze_acc_search.py`、`blackbox.py`、`patches.py`、对照数据 `runs/feedback_curves/scored.jsonl`；lean 预注册的 `distilled.py`、`run_distilled_scored.py`、`analyze_distilled_scored.py`、`run_blackbox.py`、`run_distilled.py` 也一致。两组运行结束、跑分析之前再核一次，结果记进 `进度.md`。

## 以后怎么防

计分运行期间不往 PC 运行目录推任何被冻结文件依赖的源码；harness 等改造在本机改完，等在跑的计分运行结束后再推，或推到另一个目录。之后的 r=5、L2.5 预注册登记的是改后的这一版。
