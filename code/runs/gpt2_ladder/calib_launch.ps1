# (c) calib 份校准：每个电路 4 个分片，每片 2 线程；raw、r0.1、r0.5 三档，种子 0–2（预注册第二节）。
param([string]$Circuit, [string]$Split)
$py = ".venv\Scripts\python.exe"
$procs = @()
foreach ($i in 0..3) {
    $log = "runs\gpt2_ladder\calib_${Circuit}_shard${i}"
    $procs += Start-Process -FilePath $py -NoNewWindow -PassThru `
        -ArgumentList @("scripts\run_gpt2_ladder.py", "--circuit", $Circuit, "--split", $Split, "--tiers", "raw", "r0.1", "r0.5", "--seeds", "0", "1", "2", "--shard", "$i/4", "--threads", "2", "--out", "runs\gpt2_ladder") `
        -RedirectStandardOutput "$log.out.log" -RedirectStandardError "$log.err.log"
}
$procs | Wait-Process
foreach ($p in $procs) { "shard pid $($p.Id) exit $($p.ExitCode)" }
