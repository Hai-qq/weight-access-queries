@echo off
setlocal
cd /d C:\Users\user\wspb
set "PYTHONPATH=C:\Users\user\wspb\src"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "HF_HUB_OFFLINE=1"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
set "GT_CALIB_LOG=runs\gt_formal\calib\shard_%1.log"
echo [%date% %time%] shard %1/4 started %2 >> "%GT_CALIB_LOG%"
.venv\Scripts\python.exe -u scripts\run_gt_formal.py --part calib --shard %1/4 --threads 2 %2 >> "%GT_CALIB_LOG%" 2>&1
set "GT_CALIB_EXIT=%ERRORLEVEL%"
echo [%date% %time%] shard %1/4 exit %GT_CALIB_EXIT% >> "%GT_CALIB_LOG%"
exit /b %GT_CALIB_EXIT%
