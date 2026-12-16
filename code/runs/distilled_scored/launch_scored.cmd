@echo off
cd /d C:\Users\user\wspb
set PYTHONPATH=C:\Users\user\wspb\src
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
echo start %date% %time% > runs\distilled_scored\run.log
.venv\Scripts\python.exe scripts\run_distilled_scored.py --allow-scored --seeds 0 1 2 3 4 --jobs 8 >> runs\distilled_scored\run.log 2>&1
echo exit %errorlevel% %date% %time% >> runs\distilled_scored\run.log
