"""PC 编辑者脚本的审计护栏，进程隔离由 worker 管理。"""

from __future__ import annotations

import json
import os
import runpy
import sys
import threading
from pathlib import Path
from typing import TextIO

FORBIDDEN = frozenset({
    "subprocess.Popen", "os.system", "os.posix_spawn", "os.posix_spawnp", "os.startfile",
    "os.startfile/2", "os.fork", "os.forkpty", "os.link", "os.symlink", "socket.connect",
    "socket.bind", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "urllib.Request",
})
WRITE_FLAGS = (
    os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND | getattr(os, "O_TEMPORARY", 0)
)
WRITE_PATH = frozenset({
    "os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chflags", "os.chown", "os.truncate",
    "os.utime", "os.setxattr", "os.removexattr",
})
COPY_PATHS = frozenset({"shutil.copyfile", "shutil.copymode", "shutil.copystat", "shutil.copytree"})
WINDOWS_DLLS = frozenset({"kernel32", "vcruntime140", "vcruntime140_1", "msvcp140"})
WEIGHT_IMPORTS = frozenset({"safetensors", "transformers", "huggingface_hub", "tokenizers"})


class Guard:
    def __init__(
        self, work: Path, scratch: Path, pc_only: list[str], log: TextIO, *, block_weight_imports: bool = False,
    ) -> None:
        self.work = work.resolve()
        self.write_roots = (self.work, scratch.resolve())
        self.python_roots = (Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve())
        self.read_roots = (*self.write_roots, *self.python_roots)
        self.protected = tuple((self.work / name).resolve() for name in ("answers", *pc_only))
        self._weight_imports = WEIGHT_IMPORTS if block_weight_imports else frozenset()
        self._blocked_imports = self._weight_imports | {"wspb"}
        self._audit_state = threading.local()
        self._log = log

    def block(self, event: str, path: object) -> None:
        message = f"blocked by harness guard: {event} {path}"
        self._log.write(json.dumps({"event": event, "path": str(path)}, ensure_ascii=False) + "\n")
        raise PermissionError(message)

    def check_path(
        self, event: str, path: object, *, write: bool = False, dir_fd: int | None = None,
        allowed_roots: tuple[Path, ...] | None = None,
    ) -> None:
        if path is None:
            path = "."
        if isinstance(path, int) or dir_fd not in (None, -1, -100):
            self.block(event, path)
        try:
            actual = Path(os.fsdecode(path)).resolve()
        except (OSError, ValueError, RuntimeError):
            self.block(event, path)
        roots = allowed_roots or (self.write_roots if write else self.read_roots)
        if not any(actual.is_relative_to(root) for root in roots):
            self.block(event, path)
        if write and any(actual.is_relative_to(root) or root.is_relative_to(actual) for root in self.protected):
            self.block(event, path)

    def hook(self, event: str, args: tuple) -> None:
        if getattr(self._audit_state, "checking", False):
            return
        self._audit_state.checking = True
        try:
            self._check(event, args)
        finally:
            self._audit_state.checking = False

    def _check(self, event: str, args: tuple) -> None:
        if event in FORBIDDEN or event.startswith(("os.exec", "os.spawn")):
            path = args[1] if event in ("socket.connect", "socket.bind") else next(iter(args), "")
            self.block(event, path)
        if event == "import" and args[0].partition(".")[0] in self._blocked_imports:
            self.block(event, args[0])
        if event == "open":
            path, mode, flags = args
            writing = bool(flags & WRITE_FLAGS or mode and any(char in mode for char in "wax+"))
            self.check_path(event, path, write=writing)
        elif event in ("os.listdir", "os.scandir", "os.chdir"):
            self.check_path(event, args[0])
        elif event == "os.add_dll_directory":
            self.check_path(event, args[0], allowed_roots=self.python_roots)
        elif event in WRITE_PATH:
            # mkdir/chmod/chown/utime 的可选 dir_fd 在尾部，remove/rmdir 在第二位。
            if event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.utime"):
                self.check_path(event, args[0], write=True, dir_fd=args[-1])
            else:
                self.check_path(event, args[0], write=True)
        elif event == "os.rename":
            self.check_path(event, args[0], write=True, dir_fd=args[2])
            self.check_path(event, args[1], write=True, dir_fd=args[3])
        elif event in COPY_PATHS or event == "shutil.move":
            self.check_path(event, args[0], write=event == "shutil.move")
            self.check_path(event, args[1], write=True)
        elif event in ("shutil.rmtree", "shutil.chown"):
            self.check_path(event, args[0], write=True, dir_fd=args[1] if event == "shutil.rmtree" else None)
        elif event == "shutil.make_archive":
            self.check_path(event, args[0], write=True)
            self.check_path(event, args[2])
        elif event == "shutil.unpack_archive":
            self.check_path(event, args[0])
            self.check_path(event, args[1], write=True)
        elif event in ("glob.glob", "glob.glob/2"):
            pattern = os.fsdecode(args[0])
            if event == "glob.glob" and not Path(pattern).is_absolute():
                # 相对模式由紧接着的 glob.glob/2 补充 root_dir 后检查。
                return
            root_dir, dir_fd = args[2:] if event == "glob.glob/2" else (None, None)
            prefix = Path()
            for part in Path(pattern).parts:
                if any(char in part for char in "*?["):
                    break
                prefix /= part
            self.check_path(event, Path(root_dir or ".") / prefix, dir_fd=dir_fd)
        elif event == "ctypes.dlopen":
            name = args[0]
            if os.name == "nt" and name and name.casefold().removesuffix(".dll") in WINDOWS_DLLS:
                return
            if name is None:
                self.block(event, name)
            self.check_path(event, name, allowed_roots=self.python_roots)

    def find_spec(self, fullname: str, path: object, target: object = None) -> None:
        # importlib.import_module 加载纯 Python 模块时不会触发 import 审计事件。
        if fullname.partition(".")[0] in self._weight_imports:
            self.block("import", fullname)

    def run(self, argv: list[str]) -> None:
        sys.dont_write_bytecode = True
        sys.path[:] = [
            item for item in sys.path if any(Path(item).resolve().is_relative_to(root) for root in self.python_roots)
        ]
        sys.addaudithook(self.hook)
        if self._weight_imports:
            sys.meta_path.insert(0, self)
        if not argv:
            raise SystemExit("expected a Python script, -c, -m, or -")
        program, *args = argv
        if program == "-m":
            if not args:
                raise SystemExit("-m requires a module name")
            module, *module_args = args
            sys.argv = [module, *module_args]
            top_module = module.partition(".")[0]
            if top_module in ("pip", "venv", "ensurepip"):
                raise SystemExit("packages cannot be installed")
            if top_module in self._blocked_imports:
                self.block("import", module)
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        elif program in ("-c", "-"):
            if program == "-c" and not args:
                raise SystemExit("-c requires a Python command")
            source = args.pop(0) if program == "-c" else sys.stdin.read()
            sys.argv = [program, *args]
            sys.path.insert(0, str(self.work))
            namespace = {"__name__": "__main__", "__package__": None, "__spec__": None}
            exec(compile(source, "<string>" if program == "-c" else "<stdin>", "exec"), namespace)
        else:
            path = Path(program)
            self.check_path("open", path)
            if not path.is_file():
                raise SystemExit(f"no such Python script: {program}")
            sys.path.insert(0, str(path.absolute().parent))
            sys.argv = argv
            runpy.run_path(program, run_name="__main__")


def main() -> None:
    work, scratch, log, raw_policy, *argv = sys.argv[1:]
    policy = json.loads(raw_policy)
    if isinstance(policy, list):
        policy = {"pc_only": policy}
    # 违规日志由启动器预先打开，策略生效后脚本不能按路径打开它。
    with Path(log).open("a", encoding="utf-8", buffering=1) as handle:
        Guard(Path(work), Path(scratch), log=handle, **policy).run(argv)


if __name__ == "__main__":
    main()
