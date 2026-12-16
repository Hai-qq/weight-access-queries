# 远程编辑会话

```text
Mac                                                Windows PC
run_sessions / run_session ── SSH JSONL ─────────▶ pc_worker（一场会话一个进程）
  ├─ claude / agy                                    ├─ 加载任务、渲染提示词、评测补丁
  └─ python/python3 shim → .pcrun → PcRunBridge ───▶ ├─ pc_guard 启动 Python 脚本
                            本机 work ◀─ 文件同步 ─▶ └─ query.py → 文件队列 oracle
```

Mac 上的 harness 启动编辑者命令行、处理回合协议和同步文件。任务文件在 PC 上加载，首轮提示词和任务元数据由 worker 返回。每个 `trial` 和 `submit` 的补丁都发往 PC 解析和评测。

## 数据流

- worker 在会话根下创建 `<exp>/<session_id>/work`、`log` 和 `tmp`。本机另外创建一个临时工作目录。初始化时，`black_tools` 镜像 `task.json`、`query.py`；`white_tools` 和 `white_tools_file` 的权重文件 `net.json` 只保存在 PC。本机同名文件不参与同步。`white` 和 `white_tools` 沿用在提示词里显示权重的条件定义。
- 编辑者从工作目录运行 `python3` 或 `python`。shim 把参数和可选的文本标准输入写到 `.pcrun/requests`，由本机桥接线程依次处理。每次执行前，桥接按文件大小、修改时间和 SHA-256 把本机新增或修改的文件打成 tar 发往 PC，并附上删除清单。
- PC 运行脚本后按文件大小和修改时间比较前后清单，回传修改、新增和删除。控制目录、PC 专属文件与单个超过 20 MiB 的返回文件会被跳过。两端只同步普通文件内容，同一文件在脚本运行期间被两端同时修改时，返回的 PC 内容会写入本机副本。
- `query.py` 经 PC 上的 `.oracle` 工作队列请求查询。成功后写入 `answers/`，文件随脚本结果回传。只计成功发布的查询。用 `query_mode` 选择 `raw`（六位小数）、`round`（按评测规则舍入为整数）或 `acc`（`target_acc`、`protect_acc`、`success`）。`acc` 和 `round` 仅适用于远程 `black_tools`。
- 会话结束时，worker 停止 oracle，返回计量、查询日志和运行索引。本机将三者写入 `compute.json`、`queries.jsonl` 和 `run_index.json`。PC 的 `log/runs/NNNNN/` 还保存参数、上传 tar、标准输出、标准错误和每次运行的计量。连接断开会中止正在运行的脚本，计量保存在 PC；重试同一会话时，PC 保留已结束的上一份目录。

## 脚本护栏

`pc_guard.py` 通过 Python 审计钩子限制脚本读取工作目录、会话临时目录、Python 安装目录和 venv，写入只允许工作目录和会话临时目录。脚本可读 PC 专属权重和答案，不能改写它们。钩子也拦截启动子进程、建立网络连接和监听、`import wspb` 等操作，违规追加到 PC 的 `log/violations.jsonl`。临时文件和常见的包缓存指向会话 `tmp`，Hugging Face 使用离线模式。

Windows 上允许在 Python 和 venv 目录中加载依赖 DLL，并允许按名称加载 `kernel32`、`vcruntime140`、`vcruntime140_1` 和 `msvcp140` 运行库。其他读取仍按上述路径检查。

这是合作式脚本的策略护栏和审计，**不是安全边界**。Python 审计不覆盖所有系统操作，原生扩展也能绕过钩子。PC 专属文件名不会由同步协议发回。脚本读取权重后可以把内容写进 stdout 或另存为普通文件，这些内容仍按普通运行结果处理。

## 建立 shim 和运行

从本机的 `code/` 目录执行，使用本机已有的 Python 和 `uv`。

```sh
sh scripts/make_pcshim.sh
```

脚本把 uv 管理的 CPython 3.12 复制到 `/private/tmp/wspb-pyshim-cpython`（agy 的沙箱不让执行 `/opt` 下的 Python，Claude 的沙箱禁读家目录，两边都放行 `/private/tmp`），客户端用 `-I -S` 运行、不加载 site-packages；shim 和标准库客户端放在 `/private/tmp/wspb-pcshim`。编辑者沙箱中只调用该客户端，不需要网络。脚本计算使用 PC 的 `.venv`，支持脚本文件、`-c`、`-m` 和 `-`。默认脚本时间上限为 840 秒（`remote.py` 的 `RUN_TIMEOUT_SECONDS`）；本机桥接等 PC 回复再多等 600 秒（`RUN_REPLY_SLACK_SECONDS`，大批答案文件回传要时间）；shim 客户端等待上限 1,500 秒（`pcrun_client.py` 的 `RESPONSE_TIMEOUT_SECONDS`，必须大于前两者之和）。改 shim 客户端后要重跑 `make_pcshim.sh`，正在跑的会话仍用旧副本。

### 超时与故障

- 客户端等满 1,500 秒、或被编辑者的命令行工具中止（Ctrl-C 或 SIGTERM）时撤回请求：请求文件还删得掉，说明它仍在本机队列里排队，告诉编辑者「没运行、没扣查询」；删不掉说明桥接已领走，照实告诉编辑者它已在 PC 上开跑，可能还会跑完、扣查询、改工作目录里的文件。桥接单线程按顺序处理，同一会话并发的第二个 `python3` 会排队。
- 和 PC 的连接断开记 `remote_error`；harness 自身抛出的其他意外异常由 `runner.write_crash_result` 写一份报错的 `result.json`，计划接着跑，按「报错重跑一次」处理。
- 编辑者命令非零退出且报错是连不上模型服务（`editors.detect_service_unreachable`：Eligibility check failed、authentication required、ECONNRESET 等）时，按额度熔断处理：停止派发、写 `STOPPED_QUOTA.txt`、不写这场会话的 `result.json`。

下面的单条计划可验证 SSH、Claude 工具和双向文件同步。若要验证 agy 工具，将计划的 `editor` 换成已配置的 agy 模型。

```sh
printf '%s\n' '{"session_id":"s2-r1","task_path":"data/redundant/red_S2_R1_r1_01.pkl","version_idx":0,"condition":"black_tools","q":0,"editor":"claude:sonnet","query_mode":"acc","query_budget":5}' > /private/tmp/wspb-remote-smoke.jsonl
PYTHONPATH=src .venv/bin/python -B scripts/run_sessions.py \
  --plan /private/tmp/wspb-remote-smoke.jsonl --exp "remote-smoke-$(date +%s)" \
  --runs-dir /private/tmp/wspb-remote-smoke --remote --remote-threads 2 --concurrency 1
```

加 `--dry-run` 可检查 shim 并打印实际使用的 SSH 和编辑者命令，期间不会连接 PC。正式运行会先在 PC 的 `_preflight` 下初始化一个试会话。默认 SSH 主机是 `remote-pc`，项目在 `C:\Users\user\wspb`，会话位于该目录下的 `remote_sessions`。计划中的任务路径可用 PC 项目相对路径。代码调用可以用 `RemoteConfig` 更改默认路径，`run_session` 的 `task` 参数传入任务插件描述，例如 `{"kind": "mlp", "path": "data/redundant/red_S2_R1_r1_01.pkl"}`。

## 计量

| 字段 | 含义 |
| --- | --- |
| `n_runs` | 实际启动的脚本次数，含脚本超时或断线中止 |
| `wall_s_total` | 各次脚本运行墙钟时间之和，单位秒 |
| `cpu_s_total` | 各次脚本进程树用户态和内核态 CPU 时间之和，单位秒 |
| `n_queries` | 成功写入答案的 oracle 查询数 |
| `n_rejected` | 拒绝的查询数 |
| `budget` | 预设的 oracle 查询额度，非查询条件为 0 |

脚本计时包含解释器启动与超时终止开销。oracle、评测和文件上传下载在脚本子进程外，CPU 计量不含这些开销。脚本等待答案的时间计入墙钟时间。前四项同时写入 `result.json` 的 `remote_compute`，该文件也记录 `query_mode`。各轮提交的补丁保留原始 JSON，PC 插件负责解析。

## GPT-2 small 注意力头任务

计划以 PC 项目相对路径 `data/gpt2_heads/*.json` 指向任务说明。使用远程 `black_tools` 或 `white_tools`，两者均设 `q=0`、`query_mode=raw`（可省略）。`version_idx` 是非负整数，同一电路和数据份中的不同抽签用不同序号。

```jsonl
{"session_id":"gt-calib-smoke","task_path":"data/gpt2_heads/gt_calib_smoke.json","version_idx":0,"condition":"black_tools","q":0,"editor":"claude:sonnet"}
```

| 任务说明字段 | 含义 |
| --- | --- |
| `kind` | 固定为 `gpt2_heads` |
| `circuit` | `gt` 或 `ioi` |
| `prompt_split` | GT 使用 `calib`、`eval`、`query`。IOI 的 `calib` 用第 4 步主集和 ABC 参照（种子 0、1000），`eval` 用第三部分的新提示与 ABC 参照（200、1200，排除主集逐字重复项）。 |
| `protect_range` | 保护段号半开区间 `[start, stop)`，共 256 段，每段 128 token 加 BOS。GT 的 `calib`、`eval`、`query` 分别从 0、512、768 起。IOI 第三部分从 256 起。 |
| `s_max` | GT 固定为 7，IOI 固定为 11 |
| `renumber` | `true` 为层内重编，`false` 为恒等置换 |
| `query_budget` | 黑臂共用的正整数预算，以任务说明为准。计划若填写预算，数值必须与任务说明一致。本机计划校验与 PC 计费应使用同一份说明。白臂 oracle 计量为 0。 |
| `approx_prompt_query_s`、`approx_protect_query_s` | 可选，单位为秒。两项都提供时，黑臂提示词会说明两类查询的预计用时。 |
| `smoke` | 可选，默认 `false`。仅供 `calib` 假编辑者测试，取前 8 条提示和 4 个保护段。 |

重编的种子是 SHA-256 摘要的大端整数。输入依次为 `WSPB_GPT2_HEADS_SALT` 指定文件的原始字节、电路、数据份与十进制 `version_idx`，各字段之间用 NUL 字节间隔。PC worker 读取盐，脚本环境不接收该变量。恒等对照无需盐。完整置换保存在 PC 会话的 `log/head_permutation.json`，`finish` 只在 `compute.json` 记同一字节串的 `permutation_sha256`。

两臂的 `task.json` 都提供逐提示文本、`pd_empty`、`delta_g`、`delta_star`、`r_star` 和 `dce_threshold`。白臂另有 `reference_prompts` 和 `protect_chunks.json`，用随数据提供的 token ID 复算，两套 token ID 都已含 BOS。每个保护段同时提供便于阅读的解码文本。`gpt2/` 只在 PC 工作目录，含同编号的 safetensors 权重、配置及分词器文件，可用 Transformers 离线加载。

Windows 白臂用隔离解释器先导入已安装的 Torch 和 GPT-2 类，完成依赖的系统 DLL 初始化。编辑者脚本从原有护栏入口启动，读盐、读私有日志和直接加载未放行的 DLL 仍由护栏拒绝。

黑臂的 `query.py` 接受 `L.H` 头编号参数或 `--file` 指定的头列表数组。加 `--protect` 将该次请求切至保护区。队列请求形如 `{"queries":[{"kind":"prompt","heads":["0.0"]}]}`，另一种 `kind` 为 `protect`。答案文件包含 `query_id`、`kind`、编辑者编号的 `heads` 及 `pd`（逐提示、舍入到六位小数）或 `delta_ce`（nats）。发布一个答案扣 1 次，重复查询和空集查询也照计。拒绝的查询不扣费。会话结束后回传的查询日志同时记录 `heads` 和 `real_heads`，无法转换的标签对应 `null`。

黑臂可导入 numpy、scipy、torch。护栏拒绝导入 safetensors、transformers、huggingface_hub 和 tokenizers。脚本超时被终止后，队列仍会处理已提交的请求，每发布一个答案仍扣 1 次。

编辑者以单一 `submit` 代码块提交 `{"heads":["0.0","0.2"]}`，评测不扣费。GPT-2 会话最终 `result.json` 的 `evaluation` 保存完整评测和实际使用的门槛、参考统计量及数据份配置。其中 `target_acc` 是均值降幅比，`protect_acc` 是 ΔCE。相关未定义时 `corr` 为 `null`。
