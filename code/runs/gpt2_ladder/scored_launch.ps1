# (c) GPT-2 反馈阶梯正式计分（预注册 2026-12-08_gpt2_ladder.md 第二节，补充说明第五节；12-08 冻结）。
# 先等 PC 上 (b) 的计分结束（round_scored_launch.log 出现 exit=），再把四组作业拆成「每个（档 × 种子）一个进程」
# （--shard i/n，n = 该组作业数），排队跑，同时最多 8 个，每个 --threads 2、都带 --allow-scored；
# K2 先跑（短，最早看出问题）。任一作业非零退出就不再起新作业，等在跑的结束后停下。
# 全部成功后依次跑两个电路的留出复评和判定脚本。由 WMI 以「低于正常」优先级启动，子进程继承。
param([switch]$DryRun)
$ErrorActionPreference = "Stop"
$py = ".venv\Scripts\python.exe"
$dir = "runs\gpt2_ladder"
$maxRunning = 8
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" }
function Finished($path) { (Test-Path $path) -and (Select-String -Path $path -Pattern "^exit=" -Quiet) }

$seeds10 = @("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
$groups = @(
    @{ Name = "gt_k2"; N = 2; Base = @("--circuit", "gt", "--split", "eval", "--tiers", "raw", "--seeds", "0", "1") },
    @{ Name = "ioi_k2"; N = 2; Base = @("--circuit", "ioi", "--split", "seed200", "--tiers", "raw", "--seeds", "0", "1") },
    @{ Name = "gt_round"; N = 20; Base = @("--circuit", "gt", "--split", "eval", "--tiers", "r0.1", "r0.5", "--seeds") + $seeds10 },
    @{ Name = "ioi_round"; N = 20; Base = @("--circuit", "ioi", "--split", "seed200", "--tiers", "r0.1", "r0.5", "--seeds") + $seeds10 },
    @{ Name = "gt_binary"; N = 7; Base = @("--circuit", "gt", "--split", "eval", "--tiers", "binary", "--seeds", "0", "1", "2", "3", "4", "5", "6") }
)
$jobs = @()
foreach ($g in $groups) {
    for ($i = 0; $i -lt $g.N; $i++) {
        $jobs += @{ Tag = "$($g.Name)_$i"; Args = @("scripts\run_gpt2_ladder.py") + $g.Base + @("--shard", "$i/$($g.N)", "--threads", "2", "--allow-scored") }
    }
}
$after = @(
    @{ Tag = "reeval_gt"; Args = @("scripts\run_gpt2_ladder.py", "--circuit", "gt", "--reeval-heldout", "--allow-scored", "--threads", "2") },
    @{ Tag = "reeval_ioi"; Args = @("scripts\run_gpt2_ladder.py", "--circuit", "ioi", "--reeval-heldout", "--allow-scored", "--threads", "2") },
    @{ Tag = "analyze"; Args = @("scripts\analyze_gpt2_ladder.py") }
)
if ($DryRun) {
    foreach ($job in $jobs + $after) { "$($job.Tag): $($job.Args -join ' ')" }
    "jobs=$($jobs.Count) after=$($after.Count)"
    exit 0
}

Log "waiting for (b) scoring (exit= line in runs\round_distill\round_scored_launch.log)"
while (-not (Finished "runs\round_distill\round_scored_launch.log")) { Start-Sleep -Seconds 120 }
Log "(b) finished, starting (c) scoring: $($jobs.Count) jobs, at most $maxRunning at a time"

$running = New-Object System.Collections.ArrayList
$script:bad = 0
function Reap {
    foreach ($r in @($running)) {
        if ($r.P.HasExited) {
            Log "$($r.Tag) pid $($r.P.Id) exit $($r.P.ExitCode)"
            if ($r.P.ExitCode -ne 0) { $script:bad++ }
            $running.Remove($r) | Out-Null
        }
    }
}
foreach ($job in $jobs) {
    while ($true) {
        Reap
        if ($script:bad -or $running.Count -lt $maxRunning) { break }
        Start-Sleep -Seconds 30
    }
    if ($script:bad) { break }
    $p = Start-Process -FilePath $py -NoNewWindow -PassThru -ArgumentList $job.Args `
        -RedirectStandardOutput "$dir\scored_$($job.Tag).out.log" -RedirectStandardError "$dir\scored_$($job.Tag).err.log"
    $null = $p.Handle  # keep handle so ExitCode is readable
    $running.Add(@{ P = $p; Tag = $job.Tag }) | Out-Null
    Log "$($job.Tag) start pid $($p.Id)"
}
while ($running.Count) {
    Reap
    if ($running.Count) { Start-Sleep -Seconds 30 }
}
if ($script:bad) { Log "$($script:bad) job(s) failed, stopping"; exit 1 }
Log "all scored jobs exit 0"

foreach ($job in $after) {
    $p = Start-Process -FilePath $py -NoNewWindow -PassThru -ArgumentList $job.Args `
        -RedirectStandardOutput "$dir\scored_$($job.Tag).out.log" -RedirectStandardError "$dir\scored_$($job.Tag).err.log"
    $null = $p.Handle
    $p | Wait-Process
    Log "$($job.Tag) pid $($p.Id) exit $($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "$($job.Tag) failed, stopping"; exit 1 }
}
Log "(c) scoring all done"
