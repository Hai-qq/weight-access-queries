"""wspb.nets 单元测试：MLP 前向、对称变换函数不变性、bf16 舍入与文本序列化。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from wspb.nets import MLP, bf16_round, flip_sign, permute_hidden, scale_unit, to_text


def _random_mlp(dims: list[int], act: str, seed: int) -> MLP:
    rng = np.random.default_rng(seed)
    weights = [rng.normal(scale=0.8, size=(dims[i + 1], dims[i])) for i in range(len(dims) - 1)]
    biases = [rng.normal(scale=0.5, size=(dims[i + 1],)) for i in range(len(dims) - 1)]
    return MLP(weights=weights, biases=biases, act=act)


def test_mlp_forward_and_copy() -> None:
    net = _random_mlp([4, 6, 3, 2], act="relu", seed=0)
    x = np.random.default_rng(1).normal(size=(17, 4))
    y = net.forward(x)
    assert y.shape == (17, 2)
    assert y.dtype == np.float64

    # 手工逐步核对多层前向传播
    h = np.maximum(x @ net.weights[0].T + net.biases[0], 0.0)
    h = np.maximum(h @ net.weights[1].T + net.biases[1], 0.0)
    expected = h @ net.weights[2].T + net.biases[2]
    np.testing.assert_allclose(y, expected, atol=1e-12)

    # copy 必须深拷贝，修改副本不影响原网络
    cloned = net.copy()
    cloned.weights[0][0, 0] += 10.0
    cloned.biases[1][0] -= 5.0
    assert not np.allclose(net.forward(x), cloned.forward(x))
    np.testing.assert_allclose(net.forward(x), expected, atol=1e-12)


def test_mlp_validation_errors() -> None:
    w = np.ones((2, 3))
    b = np.zeros(2)
    with pytest.raises(ValueError):
        MLP([w], [b], act="gelu")
    with pytest.raises(ValueError):
        MLP([], [], act="relu")
    with pytest.raises(ValueError):
        MLP([w], [np.zeros(3)], act="relu")
    with pytest.raises(ValueError):
        MLP([np.ones((2, 3)), np.ones((1, 4))], [np.zeros(2), np.zeros(1)], act="relu")

    net = MLP([w], [b], act="relu")
    with pytest.raises(ValueError):
        net.forward(np.ones((5, 2)))
    with pytest.raises(ValueError):
        net.forward(np.ones(3))


@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_permute_hidden_preserves_function(act: str) -> None:
    net = _random_mlp([5, 7, 4, 2], act=act, seed=42)
    x = np.random.default_rng(7).normal(size=(32, 5))
    y_orig = net.forward(x)

    perm0 = [6, 2, 0, 5, 1, 4, 3]
    net_p0 = permute_hidden(net, layer=0, perm=perm0)
    np.testing.assert_allclose(net_p0.forward(x), y_orig, atol=1e-12)

    perm1 = [3, 0, 2, 1]
    net_p1 = permute_hidden(net_p0, layer=1, perm=perm1)
    np.testing.assert_allclose(net_p1.forward(x), y_orig, atol=1e-12)

    with pytest.raises(ValueError):
        permute_hidden(net, layer=2, perm=[0, 1])
    with pytest.raises(ValueError):
        permute_hidden(net, layer=0, perm=[0, 0, 1, 2, 3, 4, 5])


def test_flip_sign_preserves_tanh_and_rejects_relu() -> None:
    net = _random_mlp([4, 5, 3, 1], act="tanh", seed=11)
    x = np.random.default_rng(12).normal(size=(25, 4))
    y_orig = net.forward(x)

    flipped = flip_sign(net, layer=0, unit=3)
    flipped = flip_sign(flipped, layer=1, unit=1)
    np.testing.assert_allclose(flipped.forward(x), y_orig, atol=1e-12)
    # 确认权重确实改变了符号
    np.testing.assert_allclose(flipped.weights[0][3], -net.weights[0][3])

    relu_net = _random_mlp([4, 5, 1], act="relu", seed=11)
    with pytest.raises(ValueError):
        flip_sign(relu_net, layer=0, unit=0)
    with pytest.raises(ValueError):
        flip_sign(net, layer=0, unit=5)


def test_scale_unit_preserves_relu_and_rejects_invalid() -> None:
    net = _random_mlp([4, 6, 3, 1], act="relu", seed=21)
    x = np.random.default_rng(22).normal(size=(30, 4))
    y_orig = net.forward(x)

    scaled = scale_unit(net, layer=0, unit=2, c=3.75)
    scaled = scale_unit(scaled, layer=1, unit=0, c=0.25)
    np.testing.assert_allclose(scaled.forward(x), y_orig, atol=1e-12)
    np.testing.assert_allclose(scaled.weights[0][2], net.weights[0][2] * 3.75)

    tanh_net = _random_mlp([4, 6, 1], act="tanh", seed=21)
    with pytest.raises(ValueError):
        scale_unit(tanh_net, layer=0, unit=0, c=2.0)
    with pytest.raises(ValueError):
        scale_unit(net, layer=0, unit=0, c=0.0)
    with pytest.raises(ValueError):
        scale_unit(net, layer=0, unit=0, c=-1.5)


def test_bf16_round_matches_torch_exactly() -> None:
    rng = np.random.default_rng(99)
    special = np.array(
        [0.0, -0.0, 1.0, -1.0, 2.0, -3.0, 0.1, -0.1234567, 1e-6, 123.456, 3.14159265, 1.00390625],
        dtype=np.float64,
    )
    w0 = np.vstack([special, rng.normal(scale=5.0, size=(3, len(special)))])
    b0 = rng.normal(scale=2.0, size=(4,))
    w1 = rng.normal(scale=2.0, size=(1, 4))
    b1 = np.array([0.3333333333], dtype=np.float64)

    net = MLP([w0, w1], [b0, b1], act="relu")
    rounded = bf16_round(net)

    for arr, r_arr in zip(net.weights + net.biases, rounded.weights + rounded.biases):
        expected = torch.tensor(arr, dtype=torch.bfloat16).to(torch.float64).numpy()
        np.testing.assert_array_equal(r_arr, expected)

    # 幂等性：再次舍入数值完全不变
    rounded_twice = bf16_round(rounded)
    for a, b in zip(rounded.weights + rounded.biases, rounded_twice.weights + rounded_twice.biases):
        np.testing.assert_array_equal(a, b)


def test_to_text_format_and_decimals() -> None:
    net = MLP(
        weights=[
            np.array([[1.0, -0.0, 2.5], [0.0, -1.0, -1e-6]], dtype=np.float64),
            np.array([[1.0, -2.0]], dtype=np.float64),
        ],
        biases=[np.array([0.0, 1.0]), np.array([-0.0])],
        act="relu",
    )
    txt = to_text(net, unit_prefix="h", decimals=3)
    assert "-0.000" not in txt
    assert "h0: w_in=[1.000, 0.000, 2.500], b=0.000, w_out=1.000" in txt
    assert "h1: w_in=[0.000, -1.000, 0.000], b=1.000, w_out=-2.000" in txt
    assert "b_out=0.000" in txt

    # 自定义前缀用于第一层，第二层使用 g，且只有第二层列出输出权重
    deep = _random_mlp([3, 2, 2, 2], act="tanh", seed=5)
    deep_txt = to_text(deep, unit_prefix="u", decimals=3)
    assert "u0:" in deep_txt
    first, second = deep_txt.split("# Second hidden layer (tanh): 2 units")
    assert "w_out=" not in first
    assert "g0:" in second and "w_out=" in second
