"""Python 壳的入口、源码插桩，以及进程级乘加计数。"""

from __future__ import annotations

import __future__
import ast
import atexit
import builtins
import functools
import importlib.abc
import importlib.machinery
import inspect
import itertools
import json
import math
import operator
import os
import shlex
import sys
import threading
from pathlib import Path
from types import ModuleType

COUNT_DIR_ENV = "WSPB_COUNT_DIR"
WORKDIR_ENV = "WSPB_REPLAY_WORKDIR"
_BOOTSTRAP = "--wspb-bootstrap"
_MATMUL = "_wspb_count_matmul"
_IMATMUL = "_wspb_count_imatmul"
_DOT = "_wspb_get_dot"
_SLICE = "_wspb_slice"


def install_shims(directory: Path, interpreter: Path) -> None:
    directory.mkdir()
    invocation = shlex.join([str(interpreter), "-B", str(Path(__file__).resolve())])
    for name in ("python3", "python"):
        shim = directory / name
        shim.write_text(f'#!/bin/sh\nexec {invocation} "$@"\n', encoding="utf-8")
        shim.chmod(0o755)


def _write_snapshot(data: dict) -> None:
    path = Path(os.environ[COUNT_DIR_ENV]) / f"{os.getpid()}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=True), encoding="utf-8")
    os.replace(temporary, path)


class Counter:
    def __init__(self) -> None:
        self.macs = 0
        self.calls: dict[str, int] = {}
        self.pending = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.flush()
        self.thread = threading.Thread(target=self._periodic_flush, daemon=True)
        self.thread.start()
        atexit.register(self.close)

    def add(self, name: str, macs: int) -> None:
        with self.lock:
            self.macs += macs
            self.calls[name] = self.calls.get(name, 0) + 1
            self.pending += 1
            if self.pending >= 10_000:
                self.flush()

    def flush(self) -> None:
        _write_snapshot({"macs": self.macs, "calls": self.calls})
        self.pending = 0

    def _periodic_flush(self) -> None:
        while not self.stop.wait(1):
            with self.lock:
                if self.pending:
                    self.flush()

    def close(self) -> None:
        self.stop.set()
        self.thread.join()
        with self.lock:
            self.flush()


def matmul_macs(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    batch = (
        b if a == 1 else a
        for a, b in itertools.zip_longest(reversed(left[:-2]), reversed(right[:-2]), fillvalue=1)
    )
    return math.prod(batch) * (left[-2] if len(left) > 1 else 1) * left[-1] * (
        right[-1] if len(right) > 1 else 1
    )


def dot_macs(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    if not left or not right:
        return math.prod(left + right)
    if len(right) == 1:
        return math.prod(left)
    return math.prod(left) * math.prod(right[:-2]) * right[-1]


def inner_macs(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    if not left or not right:
        return math.prod(left + right)
    return math.prod(left) * math.prod(right[:-1])


def tensordot_macs(left: tuple[int, ...], right: tuple[int, ...], axes) -> int:
    try:
        count = operator.index(axes)
    except TypeError:
        left_axes, right_axes = axes
        try:
            right_axes = (operator.index(right_axes),)
        except TypeError:
            pass  # NumPy 也接受右侧轴的序列。
    else:
        right_axes = range(count)
    contracted = {axis % len(right) for axis in right_axes}
    return math.prod(left) * math.prod(size for axis, size in enumerate(right) if axis not in contracted)


def einsum_macs(arguments: tuple, shape) -> int:
    if isinstance(arguments[0], str):
        terms = arguments[0].replace(" ", "").split("->", 1)[0].split(",")
        operands = arguments[1:]
        labels = [term.replace("...", "…") for term in terms]
        ellipsis = "…"
    else:
        operands = arguments[::2][: len(arguments) // 2]
        labels = arguments[1::2]
        ellipsis = Ellipsis
    dimensions = {}
    for operand, label in zip(operands, labels):
        sizes = shape(operand)
        items = list(label)
        if ellipsis in items:
            index = items.index(ellipsis)
            width = len(sizes) - (len(items) - 1)
            items[index : index + 1] = [("batch", i) for i in range(-width, 0)]
        for item, size in zip(items, sizes):
            if dimensions.get(item, 1) == 1:
                dimensions[item] = size
    return math.prod(dimensions.values())


def multi_dot_macs(shapes: list[tuple[int, ...]]) -> int:
    # NumPy 按最小运算量确定链式矩阵乘的括号顺序。
    n = len(shapes)
    sizes = [shapes[0][0] if len(shapes[0]) == 2 else 1]
    sizes.extend(shape[-1] if len(shape) == 2 or index == 0 else 1 for index, shape in enumerate(shapes))
    costs = [[0] * n for _ in shapes]
    for width in range(2, n + 1):
        for first in range(n - width + 1):
            last = first + width - 1
            costs[first][last] = min(
                costs[first][split] + costs[split + 1][last] + sizes[first] * sizes[split + 1] * sizes[last + 1]
                for split in range(first, last)
            )
    return costs[0][-1]


class _CountedUfunc:
    """调用时计数，保留 ufunc 的其他属性和方法。"""

    def __init__(self, original, wrapped) -> None:
        self.original = original
        self.wrapped = wrapped

    def __call__(self, *args, **kwargs):
        return self.wrapped(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.original, name)


class Instrumentation:
    def __init__(self, counter: Counter) -> None:
        self.counter = counter
        self.numpy = None
        self.user_files = {"<string>", "<stdin>"}

    def _shape(self, value) -> tuple[int, ...]:
        if isinstance(value, self.numpy.ndarray):
            return value.shape
        return self.numpy.shape(value)

    def _operator(self, name, operation, left, right):
        numpy = self.numpy
        measured = numpy is not None and (
            isinstance(left, numpy.ndarray) or isinstance(right, numpy.ndarray)
        )
        result = operation(left, right)
        if measured:
            self.counter.add(name, matmul_macs(self._shape(left), self._shape(right)))
        return result

    def matmul(self, left, right):
        return self._operator("@", operator.matmul, left, right)

    def imatmul(self, left, right):
        return self._operator("@=", operator.imatmul, left, right)

    def dot_method(self, obj):
        method = obj.dot
        if self.numpy is None or not isinstance(obj, self.numpy.ndarray):
            return method

        def wrapped(*args, **kwargs):
            result = method(*args, **kwargs)
            rhs = args[0] if args else kwargs["b"]
            self.counter.add("ndarray.dot", dot_macs(obj.shape, self._shape(rhs)))
            return result

        return wrapped

    def wrap_numpy(self, numpy) -> None:
        self.numpy = numpy
        original = {name: getattr(numpy, name) for name in ("dot", "matmul", "einsum", "tensordot", "inner")}
        linalg = numpy.linalg
        original["multi_dot"] = linalg.multi_dot

        def wrap(name, function):
            @functools.wraps(function)
            def wrapped(*args, **kwargs):
                result = function(*args, **kwargs)
                caller = sys._getframe(1)
                if caller.f_code is _CountedUfunc.__call__.__code__:
                    caller = caller.f_back
                # 只记用户代码直接触发的运算。SciPy 内部即使走被包装的 np.dot 也不计。
                if caller is None or caller.f_code.co_filename not in self.user_files:
                    return result
                if name == "einsum":
                    macs = einsum_macs(args, self._shape)
                elif name == "multi_dot":
                    arrays = args[0] if args else kwargs["arrays"]
                    macs = multi_dot_macs([self._shape(array) for array in arrays])
                else:
                    left = self._shape(args[0] if args else kwargs["a"])
                    right = self._shape(args[1] if len(args) > 1 else kwargs["b"])
                    if name == "tensordot":
                        axes = args[2] if len(args) > 2 else kwargs.get("axes", 2)
                        macs = tensordot_macs(left, right, axes)
                    else:
                        macs = {"dot": dot_macs, "matmul": matmul_macs, "inner": inner_macs}[name](left, right)
                owner = "numpy.linalg" if name == "multi_dot" else "numpy"
                self.counter.add(f"{owner}.{name}", macs)
                return result

            return wrapped

        for name, function in original.items():
            wrapped = wrap(name, function)
            if isinstance(function, numpy.ufunc):
                wrapped = _CountedUfunc(function, wrapped)
            setattr(linalg if name == "multi_dot" else numpy, name, wrapped)


class Rewrite(ast.NodeTransformer):
    def __init__(self) -> None:
        self.temporary = itertools.count()

    def visit_BinOp(self, node: ast.BinOp):
        self.generic_visit(node)
        if not isinstance(node.op, ast.MatMult):
            return node
        call = ast.Call(ast.Name(_MATMUL, ast.Load()), [node.left, node.right], [])
        return ast.copy_location(call, node)

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "dot":
            factory = ast.Call(ast.Name(_DOT, ast.Load()), [node.func.value], [])
            node.func = ast.copy_location(factory, node.func)
        return node

    def _save(self, value: ast.expr) -> tuple[ast.Assign, str]:
        symbol = f"_wspb_temp_{next(self.temporary)}"
        return ast.Assign([ast.Name(symbol, ast.Store())], value), symbol

    def _slice(self, node: ast.expr) -> ast.expr:
        if isinstance(node, ast.Slice):
            components = [part if part is not None else ast.Constant(None) for part in (
                node.lower, node.upper, node.step,
            )]
            return ast.Call(ast.Name(_SLICE, ast.Load()), components, [])
        if isinstance(node, ast.Tuple):
            return ast.Tuple([self._slice(part) for part in node.elts], ast.Load())
        return node

    def visit_AugAssign(self, node: ast.AugAssign):
        self.generic_visit(node)
        if not isinstance(node.op, ast.MatMult):
            return node
        target = node.target
        if isinstance(target, ast.Name):
            prefix = []
            load = ast.Name(target.id, ast.Load())
        else:
            save_object, obj = self._save(target.value)
            prefix = [(save_object, obj)]
            if isinstance(target, ast.Attribute):
                load = ast.Attribute(ast.Name(obj, ast.Load()), target.attr, ast.Load())
                target = ast.Attribute(ast.Name(obj, ast.Load()), target.attr, ast.Store())
            else:
                save_key, key = self._save(self._slice(target.slice))
                prefix.append((save_key, key))
                load = ast.Subscript(ast.Name(obj, ast.Load()), ast.Name(key, ast.Load()), ast.Load())
                target = ast.Subscript(ast.Name(obj, ast.Load()), ast.Name(key, ast.Load()), ast.Store())
        value = ast.Call(ast.Name(_IMATMUL, ast.Load()), [load, node.value], [])
        statements = [ast.Assign([target], value)]
        for saved, name in reversed(prefix):
            cleanup = ast.Delete([ast.Name(name, ast.Del())])
            statements = [saved, ast.Try(statements, [], [], [cleanup])]
        return [ast.copy_location(statement, node) for statement in statements]


def _compile(source, filename, flags=0):
    tree = ast.parse(source, filename=filename)
    tree = ast.fix_missing_locations(Rewrite().visit(tree))
    return compile(tree, filename, "exec", flags=flags, dont_inherit=True)


# 原生 exec 字符串会继承调用方的 __future__ 设置（如延迟求值注解），改写后要照样传下去。
_FUTURE_FLAGS = functools.reduce(
    operator.or_, (getattr(__future__, name).compiler_flag for name in __future__.all_feature_names), 0,
)


class ReplayImports(importlib.abc.MetaPathFinder):
    def __init__(self, workdir: Path, instrumentation: Instrumentation) -> None:
        self.workdir = workdir
        self.instrumentation = instrumentation

    def find_spec(self, fullname, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            return None
        filename = Path(spec.origin)
        if fullname == "numpy":
            # 不管 numpy 从哪导入都要装计数包装（先判，免得放在重放目录里的 numpy 被当会话代码）。
            spec.loader = _NumpyLoader(fullname, str(filename), self.instrumentation)
        # 整个重放根目录（工作目录、TMPDIR、/tmp 镜像）里的源码都是会话自己写的：
        # 11-27 Claude 会话把公共函数放在草稿目录的 common.py 里再导入，只认工作目录会漏数。
        # 装进来的第三方包（site-packages）除外，求解器内部不计。
        elif filename.resolve().is_relative_to(self.workdir.parent) and not (
            {"site-packages", "dist-packages"} & set(filename.parts)
        ):
            self.instrumentation.user_files.add(str(filename))
            spec.loader = _SourceLoader(fullname, str(filename))
        else:
            return None
        return spec


class _SourceLoader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        # 跳过原 pyc，避免从未插桩的缓存执行，也不把插桩版写回缓存。
        filename = self.get_filename(fullname)
        return _compile(self.get_data(filename), filename)


class _NumpyLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname, filename, instrumentation):
        super().__init__(fullname, filename)
        self.instrumentation = instrumentation

    def exec_module(self, module):
        super().exec_module(module)
        self.instrumentation.wrap_numpy(module)


def _counted_exec(original, instrumentation: Instrumentation):
    """会话代码 exec 的源码字符串同样改写 @ 和 .dot。

    11-27 Sonnet 会话用 exec(open('m.py').read()) 加载前向函数，不改写时整段模拟退火一次也没数到。
    只改写会话代码发起的 exec；库内部（如 dataclasses 生成的代码）照原样执行。
    """

    def counted(source, globals=None, locals=None, /, **kwargs):
        caller = sys._getframe(1)
        if isinstance(source, (str, bytes)) and caller.f_code.co_filename in instrumentation.user_files:
            source = _compile(source, "<string>", caller.f_code.co_flags & _FUTURE_FLAGS)
        if globals is None:
            # 包装函数自己是一层栈帧，要显式传入调用方的命名空间才和原生 exec 一致。
            globals = caller.f_globals
            if locals is None:
                locals = caller.f_locals
                if sys.version_info >= (3, 13) and caller.f_code.co_flags & inspect.CO_OPTIMIZED:
                    # 3.13 起函数里的 f_locals 会直接改写局部变量，原生 exec 用的是快照。
                    locals = dict(locals)
        return original(source, globals, locals, **kwargs)

    return counted


def _bootstrap(mode: str, args: list[str]) -> None:
    if mode == "-c":
        source, filename = args[0], "<string>"
        sys.argv = ["-c", *args[1:]]
        first_path = ""
    elif mode == "script":
        filename = os.path.abspath(args[0])
        source = Path(filename).read_bytes()
        sys.argv = args
        first_path = str(Path(filename).resolve().parent)
    else:
        source, filename = sys.stdin.buffer.read(), "<stdin>"
        sys.argv = ["-" if mode == "-" else "", *args]
        first_path = "" if mode == "stdin" else os.getcwd()
    if not sys.flags.safe_path:
        sys.path[0] = first_path
    counter = Counter()
    instrumentation = Instrumentation(counter)
    instrumentation.user_files.add(filename)
    for name, function in {
        _MATMUL: instrumentation.matmul, _IMATMUL: instrumentation.imatmul,
        _DOT: instrumentation.dot_method, _SLICE: slice,
    }.items():
        setattr(builtins, name, function)
    builtins.exec = _counted_exec(builtins.exec, instrumentation)
    sys.meta_path.insert(0, ReplayImports(Path(os.environ[WORKDIR_ENV]), instrumentation))
    main = ModuleType("__main__")
    if mode != "-c":
        main.__file__ = filename
    main.__loader__ = None
    sys.modules["__main__"] = main
    exec(_compile(source, filename), vars(main))


def parse_python_invocation(args: list[str]) -> tuple[list[str], str, list[str]]:
    """拆出解释器选项、源码入口和剩余参数，分类和插桩共用。"""
    remaining = iter(args)
    flags = []
    switches = set("bBdEIPiOqsSuvx")
    for arg in remaining:
        if arg == "--":
            payload = list(remaining)
            return flags, "script" if payload else "stdin", payload
        if arg == "--check-hash-based-pycs":
            flags.extend([arg, *itertools.islice(remaining, 1)])
            continue
        if arg == "-":
            return flags, "-", list(remaining)
        if not arg.startswith("-"):
            return flags, "script", [arg, *remaining]
        for index, letter in enumerate(arg[1:], start=1):
            if letter in switches:
                continue
            if letter not in "cmWX":
                return [], "passthrough", args
            if index > 1:
                flags.append(arg[:index])
            attached = arg[index + 1:]
            operand = attached or next(remaining, None)
            if operand is None:
                return [], "passthrough", args
            if letter in "cm":
                return flags, "-" + letter, [operand, *remaining]
            flags.extend(["-" + letter, operand])
            break
        else:
            flags.append(arg)
    return flags, "stdin", []


def _launch(args: list[str]) -> None:
    flags, mode, payload = parse_python_invocation(args)
    if mode == "-m":
        _write_snapshot({"macs": 0, "calls": {}, "uncounted": args})
    if mode in {"-m", "passthrough"}:
        # 模块模式、帮助、版本以及非法选项交给解释器处理。
        os.execv(sys.executable, [sys.executable, *args])
    os.execv(sys.executable, [sys.executable, *flags, __file__, _BOOTSTRAP, mode, *payload])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == _BOOTSTRAP:
        _bootstrap(sys.argv[2], sys.argv[3:])
    else:
        _launch(sys.argv[1:])
