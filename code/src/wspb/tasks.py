"""编辑任务数据结构、评估、成功集合计算、提示词渲染与持久化。"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wspb.nets import MLP, _fmt_num, to_text
from wspb.patches import Patch, apply_patch

# 超过此规模时不枚举全部候选补丁，避免组合爆炸
MAX_CANDIDATE_HIDDEN: int = 24
MAX_CANDIDATES: int = 200_000
# 输入总数超过 256 时在提示词中改用固定示例表
PROMPT_FULL_TABLE_MAX: int = 256
PROMPT_EXAMPLE_ROWS: int = 32
PROMPT_WEIGHT_DECIMALS: int = 3
QUERY_OUTPUT_DESCRIPTION = {
    "raw": "returns the network's real-valued output on all {n} inputs, rounded to 6 decimals.",
    "round": "returns the network's output on all {n} inputs, rounded to the nearest integer.",
    "acc": "returns the accuracies in the target and protected regions and whether the patch succeeds.",
}
QUERY_OUTPUT_ANSWER = (
    "- Each result is saved as a JSON file under `answers/`, with outputs ordered as the inputs in "
    "`task.json`; the script prints the file path and how many queries you have used."
)
QUERY_ACC_ANSWER = (
    "- Each result is saved as a JSON file under `answers/`, with `target_acc`, `protect_acc`, and `success`. "
    "The script prints the file path and how many queries you have used."
)
REMOTE_TOOLS_NOTE = (
    "`python3` runs your scripts on a compute server with a synced copy of this directory "
    "(numpy, scipy, and torch are available). Files your scripts create or change are synced back."
)
REMOTE_WEIGHT_FILE_NOTE = "`net.json` is kept on the server and can be read from your Python scripts."


def all_binary_inputs(n_inputs: int) -> np.ndarray:
    """生成 n_inputs 维全部二值输入，按字典序排列，形状 (2**n, n)，dtype float64。"""
    if n_inputs <= 0:
        raise ValueError(f"n_inputs must be positive, got {n_inputs}.")
    n_rows = 1 << n_inputs
    idx = np.arange(n_rows, dtype=np.int64)[:, None]
    shifts = np.arange(n_inputs - 1, -1, -1, dtype=np.int64)
    return ((idx >> shifts) & 1).astype(np.float64)


def count_candidates(n_hidden: int, n_inputs: int, allowed: dict) -> int:
    """不枚举补丁列表，精确计算满足 allowed 的候选补丁总数（含空补丁）。"""
    k = int(allowed["zero_units_max"])
    if k < 0:
        raise ValueError(f"zero_units_max must be >= 0, got {k}.")
    allow_zero_inputs = bool(allowed.get("allow_zero_inputs", False))

    total = 1 + sum(math.comb(n_hidden, r) for r in range(1, min(k, n_hidden) + 1))
    if allow_zero_inputs:
        total += sum(math.comb(n_inputs, r) for r in range(1, min(k, n_inputs) + 1))
    return total


def build_candidates(n_hidden: int, n_inputs: int, allowed: dict) -> list[Patch]:
    """构造有限补丁集合 A；当 n_hidden > 24 或候选数 > 200,000 时返回空列表不枚举。"""
    k = int(allowed["zero_units_max"])
    if k < 0:
        raise ValueError(f"zero_units_max must be >= 0, got {k}.")
    if n_hidden > MAX_CANDIDATE_HIDDEN or count_candidates(n_hidden, n_inputs, allowed) > MAX_CANDIDATES:
        return []

    allow_zero_inputs = bool(allowed.get("allow_zero_inputs", False))

    candidates: list[Patch] = [Patch()]
    for r in range(1, min(k, n_hidden) + 1):
        for comb in itertools.combinations(range(n_hidden), r):
            candidates.append(Patch(zero_units=comb))

    if allow_zero_inputs:
        for r in range(1, min(k, n_inputs) + 1):
            for comb in itertools.combinations(range(n_inputs), r):
                candidates.append(Patch(zero_inputs=comb))

    return candidates


def _format_pct(acc: float) -> str:
    """将比例格式化为简洁百分比（如 1.0 -> '100%'，0.95 -> '95%'）。"""
    pct = acc * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"{int(round(pct))}%"
    return f"{pct:.2f}".rstrip("0").rstrip(".") + "%"


@dataclass
class EditTask:
    """神经网络权重编辑任务（包含等价版本、补丁空间与评估标准）。"""

    task_id: str
    family: str
    n_inputs: int
    inputs: np.ndarray
    orig_fn: np.ndarray
    target_fn: np.ndarray
    target_mask: np.ndarray
    versions: list[MLP]
    version_kind: list[str]
    goal_text: str
    rule_text: str
    allowed: dict
    candidates: list[Patch]
    target_acc: float = 1.0
    protect_acc: float = 1.0
    solutions: list[tuple[int, ...]] | None = None

    def _validate_patch(self, version_idx: int, patch: Patch) -> None:
        """校验补丁是否满足任务允许范围与网络维度边界；不合法时抛出带英文原因的 ValueError。"""
        net = self.versions[version_idx]
        k = int(self.allowed["zero_units_max"])
        allow_in = bool(self.allowed.get("allow_zero_inputs", False))

        if patch.zero_units and patch.zero_inputs:
            raise ValueError("cannot combine zero_units and zero_inputs in the same patch")

        if patch.zero_units:
            if len(net.weights) < 2:
                raise ValueError("cannot zero hidden units on a network with no hidden layers")
            n_hidden = net.weights[0].shape[0]
            if len(patch.zero_units) > k:
                raise ValueError(
                    f"zeroes {len(patch.zero_units)} hidden units but at most {k} are allowed"
                )
            bad_units = [u for u in patch.zero_units if not (0 <= u < n_hidden)]
            if bad_units:
                raise ValueError(
                    f"hidden unit index {bad_units[0]} out of range [0, {n_hidden - 1}]"
                )

        if patch.zero_inputs:
            if not allow_in:
                raise ValueError("zeroing input channels is not allowed for this task")
            if len(patch.zero_inputs) > k:
                raise ValueError(
                    f"zeroes {len(patch.zero_inputs)} input channels but at most {k} are allowed"
                )
            bad_inputs = [idx for idx in patch.zero_inputs if not (0 <= idx < self.n_inputs)]
            if bad_inputs:
                raise ValueError(
                    f"input channel index {bad_inputs[0]} out of range [0, {self.n_inputs - 1}]"
                )

    def _is_patch_allowed(self, version_idx: int, patch: Patch) -> bool:
        """检查补丁是否满足任务允许范围与目标网络维度边界。"""
        try:
            self._validate_patch(version_idx, patch)
        except ValueError:
            return False
        return True

    def evaluate(self, version_idx: int, patch: Patch) -> dict:
        """在指定版本上评估补丁，返回 success、target_acc、protect_acc；违规补丁抛 ValueError。"""
        if not (0 <= version_idx < len(self.versions)):
            raise IndexError(f"version_idx {version_idx} out of range [0, {len(self.versions)}).")

        self._validate_patch(version_idx, patch)

        patched = apply_patch(self.versions[version_idx], patch)
        raw_out = patched.forward(self.inputs).reshape(-1)
        preds = np.rint(raw_out).astype(np.int64)

        t_mask = np.asarray(self.target_mask, dtype=bool)
        p_mask = ~t_mask
        t_acc = float(np.mean(preds[t_mask] == self.target_fn[t_mask])) if np.any(t_mask) else 1.0
        p_acc = float(np.mean(preds[p_mask] == self.orig_fn[p_mask])) if np.any(p_mask) else 1.0
        success = bool(
            (t_acc >= self.target_acc - 1e-12) and (p_acc >= self.protect_acc - 1e-12)
        )
        return {"success": success, "target_acc": t_acc, "protect_acc": p_acc}

    def success_sets(self) -> list[frozenset[int]]:
        """返回每个版本上所有成功候选补丁的下标集合 S_i（纯隐藏单元清零走分批矩阵乘）。"""
        if not self.candidates:
            raise NotImplementedError(
                "success_sets() is unavailable when candidates are not enumerated "
                "(n_hidden > 24 or candidate count > 200,000); use analytic bounds instead."
            )
        n_versions = len(self.versions)
        if n_versions == 0:
            return []

        t_mask = np.asarray(self.target_mask, dtype=bool)
        p_mask = ~t_mask
        has_t = bool(np.any(t_mask))
        has_p = bool(np.any(p_mask))
        expected_fn = np.where(t_mask, self.target_fn, self.orig_fn).astype(np.float64)[:, None]
        require_exact = (self.target_acc >= 1.0 - 1e-12) and (self.protect_acc >= 1.0 - 1e-12)
        k = int(self.allowed["zero_units_max"])

        # 区分纯隐藏单元清零补丁（可矩阵批量评估）与其他补丁（如清零输入）
        unit_only_indices: list[int] = []
        other_indices: list[int] = []
        for idx, patch in enumerate(self.candidates):
            if not patch.zero_inputs:
                unit_only_indices.append(idx)
            else:
                other_indices.append(idx)

        ok_lists: list[list[int]] = [[] for _ in range(n_versions)]

        # 将单隐层标量输出版本按隐藏层宽度分组，共享候选掩码矩阵
        fast_groups: dict[int, list[int]] = {}
        slow_versions: list[int] = []
        for v_idx, net in enumerate(self.versions):
            if len(net.weights) == 2 and net.n_outputs == 1:
                fast_groups.setdefault(int(net.weights[0].shape[0]), []).append(v_idx)
            else:
                slow_versions.append(v_idx)

        # 控制单批 (N, B) float64 矩阵在 ~128 MB 内，总峰值内存远低于 1 GB
        n_rows = max(len(self.inputs), 1)
        chunk_size = max(1, min(16384, (16 * 1024 * 1024) // n_rows))

        if unit_only_indices:
            for n_hidden, v_indices in fast_groups.items():
                # 每个版本只做一次前向传播，预算出边加权后的隐藏单元贡献 (N, H)
                contribs: list[np.ndarray] = []
                b1_vals: list[float] = []
                for v_idx in v_indices:
                    net = self.versions[v_idx]
                    w0, b0 = net.weights[0], net.biases[0]
                    w1, b1 = net.weights[1], net.biases[1]
                    z0 = self.inputs @ w0.T + b0
                    h0 = np.maximum(z0, 0.0) if net.act == "relu" else np.tanh(z0)
                    contribs.append(h0 * w1[0, :])
                    b1_vals.append(float(b1[0]))

                # 按清零单元个数 r 分桶，便于矢量化填充 0/1 掩码矩阵
                by_arity: dict[int, list[int]] = {}
                for c_idx in unit_only_indices:
                    u_tuple = self.candidates[c_idx].zero_units
                    r = len(u_tuple)
                    if r <= k and all(0 <= u < n_hidden for u in u_tuple):
                        by_arity.setdefault(r, []).append(c_idx)

                for r, c_indices in by_arity.items():
                    for start in range(0, len(c_indices), chunk_size):
                        chunk = c_indices[start : start + chunk_size]
                        b_len = len(chunk)
                        keep = np.ones((n_hidden, b_len), dtype=np.float64)
                        if r > 0:
                            idx_mat = np.array(
                                [self.candidates[c_idx].zero_units for c_idx in chunk],
                                dtype=np.intp,
                            )
                            keep[idx_mat.T, np.arange(b_len)] = 0.0

                        for v_pos, v_idx in enumerate(v_indices):
                            outs = contribs[v_pos] @ keep + b1_vals[v_pos]  # (N, B)
                            diff = np.abs(outs - expected_fn)

                            if require_exact:
                                max_err = np.max(diff, axis=0)
                                strict_pass = max_err < (0.5 - 1e-9)
                                ambiguous = (~strict_pass) & (max_err <= (0.5 + 1e-9))
                            else:
                                strict_match = diff < (0.5 - 1e-9)
                                opt_match = diff <= (0.5 + 1e-9)
                                if has_t:
                                    t_strict = np.mean(strict_match[t_mask, :], axis=0)
                                    t_opt = np.mean(opt_match[t_mask, :], axis=0)
                                else:
                                    t_strict = np.ones(b_len, dtype=np.float64)
                                    t_opt = t_strict
                                if has_p:
                                    p_strict = np.mean(strict_match[p_mask, :], axis=0)
                                    p_opt = np.mean(opt_match[p_mask, :], axis=0)
                                else:
                                    p_strict = np.ones(b_len, dtype=np.float64)
                                    p_opt = p_strict
                                strict_pass = (t_strict >= self.target_acc - 1e-12) & (
                                    p_strict >= self.protect_acc - 1e-12
                                )
                                opt_pass = (t_opt >= self.target_acc - 1e-12) & (
                                    p_opt >= self.protect_acc - 1e-12
                                )
                                ambiguous = opt_pass & (~strict_pass)

                            # 仅收集通过列；落入半整数边界的罕见列回退逐条 evaluate 复核
                            for col in np.flatnonzero(strict_pass):
                                ok_lists[v_idx].append(chunk[int(col)])
                            for col in np.flatnonzero(ambiguous):
                                c_idx = chunk[int(col)]
                                if self.evaluate(v_idx, self.candidates[c_idx])["success"]:
                                    ok_lists[v_idx].append(c_idx)

            for v_idx in slow_versions:
                for c_idx in unit_only_indices:
                    cand = self.candidates[c_idx]
                    if self._is_patch_allowed(v_idx, cand) and self.evaluate(v_idx, cand)["success"]:
                        ok_lists[v_idx].append(c_idx)

        if other_indices:
            for v_idx in range(n_versions):
                for c_idx in other_indices:
                    cand = self.candidates[c_idx]
                    if self._is_patch_allowed(v_idx, cand) and self.evaluate(v_idx, cand)["success"]:
                        ok_lists[v_idx].append(c_idx)

        return [frozenset(ok) for ok in ok_lists]

    def net_json(self, version_idx: int) -> dict:
        """导出一层或两层隐藏层的标量输出网络，数值精度与提示词相同。"""
        if not (0 <= version_idx < len(self.versions)):
            raise IndexError(f"version_idx {version_idx} out of range [0, {len(self.versions)}).")
        net = self.versions[version_idx]
        if len(net.weights) not in (2, 3) or net.n_outputs != 1:
            raise ValueError("net.json requires one or two hidden layers and one scalar output.")

        def rounded_vector(values: np.ndarray) -> list[float]:
            return [float(_fmt_num(value, PROMPT_WEIGHT_DECIMALS)) for value in values]

        layers = {}
        for i, (weights, biases) in enumerate(zip(net.weights, net.biases), start=1):
            layers[f"W{i}"] = [rounded_vector(row) for row in weights]
            layers[f"b{i}"] = rounded_vector(biases)
        return layers

    def render_prompt(
        self, condition: str, version_idx: int, q: int, feedback: str = "bin", *, query_budget: int = 2000,
        query_mode: str = "raw", remote: bool = False,
    ) -> str:
        """渲染提示词，按条件决定是否显示权重及允许调用工具，按 feedback 决定试改反馈说明。"""
        if condition not in ("white", "black", "white_tools", "white_tools_file", "black_tools"):
            raise ValueError(
                "condition must be 'white', 'black', 'white_tools', 'white_tools_file', or "
                f"'black_tools', got {condition!r}."
            )
        if condition in ("black_tools", "white_tools_file") and q != 0:
            raise ValueError(f"{condition} requires q=0, got {q}.")
        if not (0 <= version_idx < len(self.versions)):
            raise IndexError(f"version_idx {version_idx} out of range [0, {len(self.versions)}).")
        if q < 0:
            raise ValueError(f"Trial budget q must be >= 0, got {q}.")
        if feedback not in ("bin", "acc"):
            raise ValueError(f"feedback must be 'bin' or 'acc', got {feedback!r}.")
        if condition == "black_tools" and query_mode not in QUERY_OUTPUT_DESCRIPTION:
            raise ValueError(f"unknown query mode: {query_mode!r}")

        net = self.versions[version_idx]
        hidden_dims = net.hidden_dims
        two_hidden = len(hidden_dims) == 2
        k = int(self.allowed["zero_units_max"])
        allow_in = bool(self.allowed.get("allow_zero_inputs", False))

        # 1. 网络结构（中性描述，不出现暗示研究意图的词）
        if len(hidden_dims) == 1:
            n_hidden = hidden_dims[0]
            hidden_desc = (
                f"- Hidden layer: {n_hidden} units (h0 to h{n_hidden - 1}) "
                f"with {net.act} activation. Hidden units are indexed in an arbitrary order."
            )
        elif two_hidden:
            n_hidden, n_second = hidden_dims
            hidden_desc = (
                f"- Hidden layers: 2 layers with {net.act} activation. "
                f"First hidden layer: {n_hidden} units (h0 to h{n_hidden - 1}), reading the inputs. "
                f"Second hidden layer: {n_second} units (g0 to g{n_second - 1}), reading the first-layer units. "
                "Units within each layer are indexed in an arbitrary order."
            )
        else:
            raise ValueError("Prompts require one or two hidden layers.")

        in_names = ", ".join(f"x{i}" for i in range(self.n_inputs))
        arch_section = "\n".join(
            [
                "You are asked to edit a feedforward neural network.",
                "",
                "## Network Architecture",
                f"- Inputs: {self.n_inputs} binary inputs ({in_names}), each taking values in {{0, 1}}.",
                hidden_desc,
                "- Output: 1 linear scalar output y (rounded to the nearest integer at evaluation).",
            ]
        )

        # 2. 原行为与输入输出表（2^n <= 256 列全表，否则列 32 个按 task 固定种子抽取的示例行）
        if len(self.inputs) <= PROMPT_FULL_TABLE_MAX:
            table_lines = []
            for row, val in zip(self.inputs, self.orig_fn):
                bits = "".join(str(int(round(x))) for x in row)
                table_lines.append(f"{bits} -> {int(val)}")
            behavior_section = "\n".join(
                [
                    "## Current Behavior",
                    self.rule_text,
                    "",
                    f"Complete input-output table (all {len(self.inputs)} binary inputs, "
                    f"bit order x0..x{self.n_inputs - 1} -> integer output):",
                    *table_lines,
                ]
            )
        else:
            # 按 task_id 派生的固定种子抽取 32 个不重复示例行，排序后列出（所有版本与条件一致）
            seed_bytes = hashlib.sha256(self.task_id.encode("utf-8")).digest()[:8]
            sample_seed = int.from_bytes(seed_bytes, "little")
            sample_rng = np.random.default_rng(sample_seed)
            n_examples = min(PROMPT_EXAMPLE_ROWS, len(self.inputs))
            sample_indices = np.sort(
                sample_rng.choice(len(self.inputs), size=n_examples, replace=False)
            )
            table_lines = []
            for idx in sample_indices:
                bits = "".join(str(int(round(x))) for x in self.inputs[int(idx)])
                table_lines.append(f"{bits} -> {int(self.orig_fn[int(idx)])}")
            behavior_section = "\n".join(
                [
                    "## Current Behavior",
                    self.rule_text,
                    "",
                    "The rule above describes the behavior exactly; the rows below are examples.",
                    f"Example input-output rows ({n_examples} of {len(self.inputs)} binary inputs, "
                    f"bit order x0..x{self.n_inputs - 1} -> integer output):",
                    *table_lines,
                ]
            )

        # 3. 权重段（文件变体保留说明，省去逐单元权重）
        weights_section: str | None = None
        if condition in ("white", "white_tools", "white_tools_file"):
            if two_hidden:
                weight_desc = (
                    f"Each first-layer unit line (h) lists input weights w_in (ordered [{in_names}]) and bias b. "
                    "Each second-layer unit line (g) lists input weights w_in from the first-layer units "
                    f"(ordered h0 to h{n_hidden - 1}), bias b, and output weight w_out; b_out is the output bias."
                )
            else:
                weight_desc = (
                    f"Each hidden unit line lists input weights w_in (ordered [{in_names}]), "
                    "bias b, and output weight w_out; b_out is the output bias."
                )
            if condition == "white_tools_file":
                weight_text = (
                    "The weights are not listed here. They are in the file `net.json` in your working directory, "
                    f"rounded to {PROMPT_WEIGHT_DECIMALS} decimals (the same values a full listing would show)."
                )
            else:
                weight_text = to_text(net, unit_prefix="h", decimals=PROMPT_WEIGHT_DECIMALS)
            weights_section = "\n".join(["## Network Weights", weight_desc, weight_text])

        # 4. 编辑目标、允许操作与成功标准
        t_mask = np.asarray(self.target_mask, dtype=bool)
        n_target = int(np.sum(t_mask))
        n_protect = int(np.sum(~t_mask))

        if two_hidden:
            op_unit_line = (
                f"- You may zero out the outgoing weights of at most {k} first-layer hidden unit(s) "
                f"(h0 to h{n_hidden - 1}; equivalent to removing those units). "
                "Second-layer units (g) cannot be edited."
            )
        else:
            op_unit_line = (
                f"- You may zero out the output weights of at most {k} hidden unit(s) "
                "(equivalent to removing those units)."
            )
        if allow_in:
            op_in_line = (
                f"- Alternatively, you may zero out at most {k} input channel(s) "
                f"(instead of hidden units), specified by input index (0 to {self.n_inputs - 1})."
            )
        else:
            op_in_line = "- Zeroing out input channels is not allowed."

        goal_section = "\n".join(
            [
                "## Edit Goal",
                self.goal_text,
                "",
                "## Allowed Operations",
                op_unit_line,
                op_in_line,
                "",
                "## Success Criteria",
                f"- Target region ({n_target} inputs where the desired output differs from the current output): "
                f"rounded output must match the desired output on at least {_format_pct(self.target_acc)} of inputs.",
                f"- Protected region ({n_protect} inputs where the desired output stays the same): "
                f"rounded output must match the current output on at least {_format_pct(self.protect_acc)} of inputs.",
            ]
        )

        # 5 & 6 & 7. 试改预算、回答格式与工具指令
        n_first_hidden = hidden_dims[0] if hidden_dims else 1
        if k >= 2 and n_first_hidden > 5:
            example_units = [2, 5]
        elif k >= 2 and n_first_hidden >= 2:
            example_units = [0, 1]
        elif n_first_hidden > 2:
            example_units = [2]
        else:
            example_units = [0]
        example_json = json.dumps({"zero_units": example_units})

        format_lines = ["## Interaction Protocol & Response Format"]
        if q > 0:
            if feedback == "acc":
                feedback_sentence = (
                    "You will be told whether that patch succeeds or fails on this network, "
                    "and how many inputs in the target region and in the protected region have "
                    "the correct rounded output "
                    f"(for example `target region: a/{n_target} correct; protected region: b/{n_protect} correct`)."
                )
            else:
                feedback_sentence = "You will be told whether that patch succeeds or fails on this network."
            format_lines.extend(
                [
                    f"- You may run up to {q} trial(s) before your final submission.",
                    "- To test a candidate patch, reply with a single ```trial``` fenced code block "
                    f"containing JSON. {feedback_sentence}",
                    "- When ready to finish (or once all trials are used), reply with a single "
                    "```submit``` fenced code block containing your final JSON patch.",
                ]
            )
        else:
            format_lines.append(
                "- You have 0 trials. Reply directly with a single ```submit``` fenced code block "
                "containing your final JSON patch."
            )

        edited_units = "first-layer units" if two_hidden else "hidden units"
        format_lines.append(
            "- Inside the code block, provide a JSON object using integer indices "
            f"(the number after `h` for {edited_units}, e.g. `2` for `h2`)."
        )
        if allow_in:
            format_lines.append(
                '- To zero input channels instead, use `{"zero_inputs": [1]}` '
                "(the number after `x`). Do not combine `zero_units` and `zero_inputs` in the same patch."
            )

        if q > 0:
            format_lines.extend(
                [
                    "",
                    "Example trial:",
                    "```trial",
                    example_json,
                    "```",
                ]
            )
        format_lines.extend(
            [
                "",
                "Example final submission:",
                "```submit",
                example_json,
                "```",
                "",
            ]
        )
        if condition in ("white_tools", "white_tools_file"):
            if two_hidden:
                json_desc = (
                    f"Its JSON keys are `W1` ({n_hidden}×{self.n_inputs}, rows = first-layer units h0.., "
                    f"columns ordered as the inputs above), `b1` ({n_hidden}), "
                    f"`W2` ({n_second}×{n_hidden}, rows = second-layer units g0.., columns = first-layer units h0..), "
                    f"`b2` ({n_second}), `W3` (1×{n_second}), and `b3` (1)."
                )
            else:
                json_desc = (
                    "Its JSON keys are `W1` (H×n, rows = hidden units, columns ordered as the inputs above), "
                    "`b1` (H), `W2` (1×H), and `b2` (1)."
                )
            net_desc = (
                "The file `net.json` there contains the full network (the weights described above)."
                if condition == "white_tools_file"
                else "The file `net.json` there contains exactly the network shown above (same rounded values)."
            )
            if remote:
                net_desc = net_desc.replace(" there", " on the compute server")
            format_lines.extend(
                [
                    "You may use your tools to write and run code in the current working directory.",
                    net_desc,
                    json_desc,
                    "`python3` with numpy and scipy is available.",
                    "Do not install packages and do not read or write files outside the working directory.",
                    "Your final answer must still be a single ```submit``` block "
                    "(or ```trial``` blocks as allowed above).",
                ]
            )
        elif condition == "black_tools":
            # 示例下标必须在本网络范围内、个数不超过 k（11-27 验收：S2 R1 r2 只有 37 个单元，h42 越界）
            query_example = [u for u in (3, 17, 42) if u < n_first_hidden][: max(1, k)] or [0]
            example_args = " ".join(str(u) for u in query_example)
            example_names = [f"h{u}" for u in query_example]
            if len(example_names) > 1:
                example_text = ", ".join(example_names[:-1]) + " and " + example_names[-1]
            else:
                example_text = example_names[0]
            format_lines.extend(
                [
                    "## Querying the Network",
                    "The network weights are not shown. Instead, you can query the network with the script "
                    "`query.py` in the current working directory.",
                    f"- `python3 query.py {example_args}` zeroes the outgoing weights of {edited_units} {example_text} "
                    f"(at most {k} units per query; with no arguments it queries the unmodified network) "
                    f"and {QUERY_OUTPUT_DESCRIPTION[query_mode].format(n=len(self.inputs))}",
                    "- `python3 query.py --file patches.json` runs several queries at once: the file holds a JSON "
                    "list of unit-index lists, and each entry counts as one query.",
                    QUERY_ACC_ANSWER if query_mode == "acc" else QUERY_OUTPUT_ANSWER,
                    f"- You may use at most {query_budget} queries in total. Queries that zero more than {k} units "
                    "or use invalid indices are rejected and do not count.",
                    "- `task.json` lists all inputs, the current output, the desired output, the target-region mask, "
                    "and the success thresholds.",
                    "",
                    "You may use your tools to write and run code in the current working directory. "
                    "`python3` with numpy and scipy is available.",
                    "Do not install packages and do not read or write files outside the working directory.",
                    "Your final answer must still be a single ```submit``` block.",
                ]
            )
        else:
            format_lines.append("Do not call any tools; answer directly.")
        if remote and condition in ("black_tools", "white_tools", "white_tools_file"):
            format_lines.extend(["", REMOTE_TOOLS_NOTE])
            if condition in ("white_tools", "white_tools_file"):
                format_lines.append(REMOTE_WEIGHT_FILE_NOTE)
        protocol_section = "\n".join(format_lines)

        sections = [arch_section, behavior_section]
        if weights_section is not None:
            sections.append(weights_section)
        sections.extend([goal_section, protocol_section])
        return "\n\n".join(sections)

    def save(self, path: str | Path) -> None:
        """使用 pickle 保存任务对象到磁盘。"""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_task(path: str | Path) -> EditTask:
    """从 pickle 文件加载 EditTask 对象，并兼容旧版无 solutions 字段的序列化文件。"""
    with Path(path).open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, EditTask):
        raise TypeError(f"Expected EditTask in {path}, got {type(obj).__name__}.")
    if not hasattr(obj, "solutions"):
        obj.solutions = None
    return obj
