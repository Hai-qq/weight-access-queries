"""只在旧 IOI 回归测试进程中，把 fcntl 独占锁转接到真实的 Windows 文件锁。"""

import errno
import sys
from pathlib import Path
from types import ModuleType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from run_ioi_step4 import _lock_exclusive

fcntl = ModuleType("fcntl")
fcntl.LOCK_EX = 2
fcntl.LOCK_NB = 4


def flock(handle, operation):
    if operation != fcntl.LOCK_EX | fcntl.LOCK_NB:
        raise ValueError(f"验证入口只支持非阻塞独占锁，收到 {operation}。")
    try:
        _lock_exclusive(handle)
    except OSError as error:
        if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise
        raise BlockingIOError(error.errno, error.strerror) from error


fcntl.flock = flock
sys.modules["fcntl"] = fcntl
raise SystemExit(pytest.main(sys.argv[1:]))
