@echo off
cd /d C:\Users\user\wspb
powershell -NoProfile -Command "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $gtPath = 'runs\gt_formal\calib\results_shard_0_of_4.jsonl'; Get-Content $gtPath -Encoding UTF8 -TotalCount 3 | ForEach-Object { $row = ConvertFrom-Json $_; $row | Select-Object run_id,success,total_billed,delta_ratio,local_success,local_prompt_forwards,local_protect_forwards,seconds | ConvertTo-Json -Compress; if ($row.top7) { $row.top7 | ConvertTo-Json -Compress } }"
