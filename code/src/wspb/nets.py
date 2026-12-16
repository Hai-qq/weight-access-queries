"""纯 NumPy 全连接神经网络（MLP）与等价对称变换。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_VALID_ACTS = ("relu", "tanh")


@dataclass
class MLP:
    """全连接前馈神经网络（隐藏层用 act 激活，输出层线性）。"""

    weights: list[np.ndarray]
    biases: list[np.ndarray]
    act: str = "relu"

    def __post_init__(self) -> None:
        if self.act not in _VALID_ACTS:
            raise ValueError(f"Unsupported activation {self.act!r}, expected one of {_VALID_ACTS}.")
        if len(self.weights) == 0 or len(self.weights) != len(self.biases):
            raise ValueError("weights and biases must be non-empty lists of the same length.")

        norm_weights: list[np.ndarray] = []
        norm_biases: list[np.ndarray] = []
        for idx, (w, b) in enumerate(zip(self.weights, self.biases)):
            w_arr = np.asarray(w, dtype=np.float64)
            b_arr = np.asarray(b, dtype=np.float64)
            if w_arr.ndim != 2:
                raise ValueError(f"Layer {idx} weight must be 2D, got shape {w_arr.shape}.")
            if b_arr.ndim != 1:
                raise ValueError(f"Layer {idx} bias must be 1D, got shape {b_arr.shape}.")
            if w_arr.shape[0] != b_arr.shape[0]:
                raise ValueError(
                    f"Layer {idx} weight out_dim ({w_arr.shape[0]}) != bias dim ({b_arr.shape[0]})."
                )
            if idx > 0 and w_arr.shape[1] != norm_weights[idx - 1].shape[0]:
                raise ValueError(
                    f"Layer {idx} in_dim ({w_arr.shape[1]}) != prev out_dim ({norm_weights[idx - 1].shape[0]})."
                )
            norm_weights.append(w_arr)
            norm_biases.append(b_arr)

        self.weights = norm_weights
        self.biases = norm_biases

    @property
    def n_inputs(self) -> int:
        """输入维度。"""
        return int(self.weights[0].shape[1])

    @property
    def n_outputs(self) -> int:
        """输出维度。"""
        return int(self.weights[-1].shape[0])

    @property
    def hidden_dims(self) -> list[int]:
        """各隐藏层宽度。"""
        return [int(w.shape[0]) for w in self.weights[:-1]]

    def forward(self, X: np.ndarray) -> np.ndarray:
        """前向传播，X 形状 (N, in)，返回 float64 数组 (N, out)。"""
        h = np.asarray(X, dtype=np.float64)
        if h.ndim != 2:
            raise ValueError(f"Input X must be 2D (N, in), got shape {h.shape}.")
        if h.shape[1] != self.n_inputs:
            raise ValueError(f"Input dim {h.shape[1]} != expected {self.n_inputs}.")

        n_layers = len(self.weights)
        for idx, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w.T + b
            if idx < n_layers - 1:
                if self.act == "relu":
                    h = np.maximum(h, 0.0)
                else:
                    h = np.tanh(h)
        return h

    def copy(self) -> MLP:
        """返回权重与偏置的深拷贝。"""
        return MLP(
            weights=[w.copy() for w in self.weights],
            biases=[b.copy() for b in self.biases],
            act=self.act,
        )


def _validate_hidden_layer(net: MLP, layer: int) -> int:
    """校验隐藏层下标并返回该层单元数。"""
    n_hidden_layers = len(net.weights) - 1
    if not (0 <= layer < n_hidden_layers):
        raise ValueError(f"Hidden layer index {layer} out of range [0, {n_hidden_layers}).")
    return int(net.weights[layer].shape[0])


def _validate_unit(n_units: int, unit: int) -> None:
    """校验隐藏单元下标。"""
    if isinstance(unit, bool) or not isinstance(unit, (int, np.integer)):
        raise ValueError(f"Unit index must be an int, got {type(unit).__name__}.")
    if not (0 <= int(unit) < n_units):
        raise ValueError(f"Unit index {unit} out of range [0, {n_units}).")


def permute_hidden(net: MLP, layer: int, perm: Sequence[int] | np.ndarray) -> MLP:
    """重排第 layer 个隐藏层的单元，同步调整入边、偏置与下一层出边。"""
    n_units = _validate_hidden_layer(net, layer)
    perm_list = [int(p) for p in perm]
    if len(perm_list) != n_units or sorted(perm_list) != list(range(n_units)):
        raise ValueError(f"perm must be a permutation of 0..{n_units - 1}, got {perm_list}.")

    perm_idx = np.asarray(perm_list, dtype=np.intp)
    out = net.copy()
    out.weights[layer] = out.weights[layer][perm_idx, :].copy()
    out.biases[layer] = out.biases[layer][perm_idx].copy()
    out.weights[layer + 1] = out.weights[layer + 1][:, perm_idx].copy()
    return out


def flip_sign(net: MLP, layer: int, unit: int) -> MLP:
    """仅限 tanh 网络：对第 layer 层第 unit 个隐藏单元的入边、偏置、出边同时取负。"""
    if net.act != "tanh":
        raise ValueError(f"flip_sign only supports 'tanh' networks, got {net.act!r}.")
    n_units = _validate_hidden_layer(net, layer)
    _validate_unit(n_units, unit)

    u = int(unit)
    out = net.copy()
    out.weights[layer][u, :] *= -1.0
    out.biases[layer][u] *= -1.0
    out.weights[layer + 1][:, u] *= -1.0
    return out


def scale_unit(net: MLP, layer: int, unit: int, c: float) -> MLP:
    """仅限 relu 网络且 c > 0：入边和偏置乘 c，出边除以 c。"""
    if net.act != "relu":
        raise ValueError(f"scale_unit only supports 'relu' networks, got {net.act!r}.")
    if not np.isfinite(c) or c <= 0.0:
        raise ValueError(f"Scale factor c must be finite and > 0, got {c}.")
    n_units = _validate_hidden_layer(net, layer)
    _validate_unit(n_units, unit)

    u = int(unit)
    factor = float(c)
    out = net.copy()
    out.weights[layer][u, :] *= factor
    out.biases[layer][u] *= factor
    out.weights[layer + 1][:, u] /= factor
    return out


def _round_array_bf16(arr: np.ndarray) -> np.ndarray:
    """按 IEEE-754 最近偶数舍入将数组经 bfloat16 舍入后再存回 float64。"""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = np.isnan(f32)
    # 低 16 位按 round-to-nearest-even 舍入到高 16 位
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    # 避免 NaN 经进位变成 Inf，保留安静 NaN 编码
    rounded = np.where(is_nan, (u32 & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), rounded)
    return rounded.view(np.float32).astype(np.float64)


def bf16_round(net: MLP) -> MLP:
    """将网络所有权重和偏置经 bfloat16 舍入后存回 float64。"""
    return MLP(
        weights=[_round_array_bf16(w) for w in net.weights],
        biases=[_round_array_bf16(b) for b in net.biases],
        act=net.act,
    )


def _fmt_num(val: float, decimals: int) -> str:
    """格式化单个浮点数为固定小数位，并消除 -0.000。"""
    v = float(val)
    if abs(v) < 0.5 * (10.0 ** (-decimals)):
        v = 0.0
    return f"{v:.{decimals}f}"


def _fmt_vec(vec: np.ndarray, decimals: int) -> str:
    """格式化一维向量；标量与多维均按统一精度输出。"""
    return "[" + ", ".join(_fmt_num(float(x), decimals) for x in vec) + "]"


def to_text(net: MLP, unit_prefix: str = "h", decimals: int = 3) -> str:
    """把网络权重写成中性纯文本，供 LLM 阅读；不含任何语义名称。"""
    if decimals < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals}.")

    lines: list[str] = []
    n_layers = len(net.weights)

    if n_layers == 1:
        # 无隐藏层的线性网络
        w = net.weights[0]
        b = net.biases[0]
        lines.append(f"# Output layer (linear): {w.shape[0]} units")
        for j in range(w.shape[0]):
            lines.append(f"y{j}: w_in={_fmt_vec(w[j], decimals)}, b={_fmt_num(b[j], decimals)}")
        return "\n".join(lines)

    if n_layers > 3:
        raise ValueError("to_text supports at most two hidden layers.")

    if n_layers == 3:
        w_first, b_first = net.weights[0], net.biases[0]
        lines.append(f"# First hidden layer ({net.act}): {w_first.shape[0]} units")
        for u, (w_row, bias) in enumerate(zip(w_first, b_first)):
            lines.append(f"{unit_prefix}{u}: w_in={_fmt_vec(w_row, decimals)}, b={_fmt_num(bias, decimals)}")
        layer_name, prefix = "Second hidden layer", "g"
    else:
        layer_name, prefix = "Hidden layer", unit_prefix

    w_in, b_in, w_out = net.weights[-2], net.biases[-2], net.weights[-1]
    lines.append(f"# {layer_name} ({net.act}): {w_in.shape[0]} units")
    for u, (w_row, bias) in enumerate(zip(w_in, b_in)):
        out_col = w_out[:, u]
        out_str = (
            _fmt_num(float(out_col[0]), decimals)
            if out_col.shape[0] == 1
            else _fmt_vec(out_col, decimals)
        )
        lines.append(
            f"{prefix}{u}: w_in={_fmt_vec(w_row, decimals)}, "
            f"b={_fmt_num(bias, decimals)}, w_out={out_str}"
        )

    b_out = net.biases[-1]
    b_out_str = (
        _fmt_num(float(b_out[0]), decimals)
        if b_out.shape[0] == 1
        else _fmt_vec(b_out, decimals)
    )
    lines.append(f"b_out={b_out_str}")
    return "\n".join(lines)
