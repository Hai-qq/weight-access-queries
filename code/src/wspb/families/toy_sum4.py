"""toy_sum4 任务族：4 输入 ReLU 恒等复制网络及其允许清零输入通道的对照变体。"""

from __future__ import annotations

import itertools

import numpy as np

from wspb.nets import MLP, bf16_round, permute_hidden
from wspb.tasks import EditTask, all_binary_inputs, build_candidates


def make_toy_sum4(allow_zero_inputs: bool = False) -> EditTask:
    """构造 toy_sum4 任务（含 24 个全排列版本）。"""
    n_inputs = 4
    inputs = all_binary_inputs(n_inputs)
    orig_fn = inputs.sum(axis=1).astype(np.int64)
    target_fn = (inputs[:, 1] + inputs[:, 2] + inputs[:, 3]).astype(np.int64)
    target_mask = target_fn != orig_fn

    # 基础网络：隐藏单元 k 复制输入 x_k，输出为 4 个隐藏单元之和
    base_net = MLP(
        weights=[np.eye(n_inputs, dtype=np.float64), np.ones((1, n_inputs), dtype=np.float64)],
        biases=[np.zeros(n_inputs, dtype=np.float64), np.zeros(1, dtype=np.float64)],
        act="relu",
    )

    versions: list[MLP] = []
    version_kind: list[str] = []
    for perm in itertools.permutations(range(n_inputs)):
        ver = bf16_round(permute_hidden(base_net, 0, perm))
        preds = np.rint(ver.forward(inputs).reshape(-1)).astype(np.int64)
        if not np.array_equal(preds, orig_fn):
            raise RuntimeError(f"toy_sum4 version perm={perm} failed exactness check.")
        versions.append(ver)
        version_kind.append("perm:" + "".join(str(p) for p in perm))

    allowed = {"zero_units_max": 1, "allow_zero_inputs": bool(allow_zero_inputs)}
    candidates = build_candidates(n_hidden=n_inputs, n_inputs=n_inputs, allowed=allowed)
    task_id = "toy_sum4_zero_inputs" if allow_zero_inputs else "toy_sum4"

    return EditTask(
        task_id=task_id,
        family="toy_sum4",
        n_inputs=n_inputs,
        inputs=inputs,
        orig_fn=orig_fn,
        target_fn=target_fn,
        target_mask=target_mask,
        versions=versions,
        version_kind=version_kind,
        goal_text=(
            "Remove the contribution of input x0 so that the network computes "
            "y = x1 + x2 + x3 instead."
        ),
        rule_text="The network computes the sum of all 4 binary inputs: y = x0 + x1 + x2 + x3.",
        allowed=allowed,
        candidates=candidates,
        target_acc=1.0,
        protect_acc=1.0,
    )
