# (b) scanfit 重跑计分（补充说明 2 2026-12-09_supp2_round_distill.md 第五节）：等 PC 上 (c) 计分编排结束（减少 B4 墙钟超时），
# 再在空的 scored2.jsonl 上跑 scored2（两臂 320 个运行）和判定脚本。第一次计分的 8 行已改名 scored2_attempt1.jsonl 留档。
# 由 WMI 以「低于正常」优先级启动，子进程继承。
$ErrorActionPreference = "Stop"
$py = ".venv\Scripts\python.exe"
$dir = "runs\round_distill"
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" }
function Finished($path) { (Test-Path $path) -and (Select-String -Path $path -Pattern "^exit=" -Quiet) }
$wait = "runs\gpt2_ladder\scored_launch.log"
Log "waiting for (c) scoring (exit= line in $wait)"
while (-not (Finished $wait)) { Start-Sleep -Seconds 120 }
if (Test-Path "$dir\scored2.jsonl") { Log "$dir\scored2.jsonl already exists, stopping"; exit 1 }
Log "(c) finished, starting scored2 rerun"

function Run-One([string]$tag, [string[]]$argv) {
    $p = Start-Process -FilePath $py -NoNewWindow -PassThru -ArgumentList $argv `
        -RedirectStandardOutput "$dir\${tag}.out.log" -RedirectStandardError "$dir\${tag}.err.log"
    $null = $p.Handle  # keep handle so ExitCode is readable
    $p | Wait-Process
    Log "$tag pid $($p.Id) exit $($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "${tag} failed, stopping"; exit 1 }
}
Run-One "scored2_run" @("scripts\run_round_distill.py", "--versions", "scored2", "--allow-scored", "--seeds", "0", "1", "2", "3", "4", "--jobs", "8")
Run-One "scored2_analyze" @("scripts\analyze_round_distill.py")
Log "(b) rerun all done"
