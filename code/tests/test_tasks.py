"""wspb.patches 与 wspb.tasks 单元测试：补丁校验、评估一致性、提示词中性与序列化。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from wspb.families.rules_constructed import PILOT_RULE_SPECS, make_rules_constructed_task
from wspb.families.toy_sum4 import make_toy_sum4
from wspb.nets import MLP, to_text
from wspb.patches import Patch, apply_patch, patch_from_json, patch_to_json
from wspb.tasks import EditTask, load_task

_BANNED_PROMPT_WORDS = (
    "symmetry",
    "symmetric",
    "permutation",
    "permuted",
    "blind",
    "oracle",
    "bound",
)


def test_patch_json_roundtrip_and_validation() -> None:
    p = Patch(zero_units=(3, 1, 3), zero_inputs=())
    assert p.zero_units == (1, 3)
    assert patch_to_json(p) == {"zero_units": [1, 3], "zero_inputs": []}
    assert patch_from_json({"zero_units": [3, 1]}) == p
    assert patch_from_json({"zero_inputs": [2, 0]}) == Patch(zero_inputs=(0, 2))
    assert patch_from_json({}) == Patch()

    bad_payloads: list[object] = [
        "not a dict",
        {"units": [0]},
        {"zero_units": [True]},
        {"zero_units": [1.5]},
        {"zero_units": ["h0"]},
        {"zero_units": [-1]},
        {"zero_units": "01"},
        {"zero_inputs": None},
        {"zero_inputs": [-2]},
    ]
    for bad in bad_payloads:
        with pytest.raises(ValueError):
            patch_from_json(bad)  # type: ignore[arg-type]


def test_apply_patch_units_and_inputs() -> None:
    net = MLP(
        weights=[np.eye(3), np.array([[2.0, 3.0, 5.0]])],
        biases=[np.zeros(3), np.zeros(1)],
        act="relu",
    )
    x = np.array([[1.0, 1.0, 1.0]])
    assert net.forward(x)[0, 0] == pytest.approx(10.0)

    p_unit = apply_patch(net, Patch(zero_units=(1,)))
    assert p_unit.forward(x)[0, 0] == pytest.approx(7.0)
    assert net.forward(x)[0, 0] == pytest.approx(10.0)  # 原网络不被修改

    p_in = apply_patch(net, Patch(zero_inputs=(2,)))
    assert p_in.forward(x)[0, 0] == pytest.approx(5.0)

    with pytest.raises(ValueError):
        apply_patch(net, Patch(zero_units=(3,)))
    with pytest.raises(ValueError):
        apply_patch(net, Patch(zero_inputs=(3,)))


def test_evaluate_allowed_constraints_and_success_sets_consistency() -> None:
    for task in (
        make_toy_sum4(allow_zero_inputs=False),
        make_toy_sum4(allow_zero_inputs=True),
        make_rules_constructed_task(PILOT_RULE_SPECS[0], m=4, seed=123),
    ):
        fast_sets = task.success_sets()
        assert len(fast_sets) == len(task.versions)

        # 逐版本逐候选与单条 evaluate 逐一核对完全一致
        for v_idx in range(len(task.versions)):
            expected = frozenset(
                c_idx
                for c_idx, cand in enumerate(task.candidates)
                if task.evaluate(v_idx, cand)["success"]
            )
            assert fast_sets[v_idx] == expected

    # 不允许的操作必须抛出带原因的 ValueError
    toy = make_toy_sum4(allow_zero_inputs=False)
    with pytest.raises(ValueError, match="not allowed"):
        toy.evaluate(0, Patch(zero_inputs=(0,)))
    with pytest.raises(ValueError, match="at most 1"):
        toy.evaluate(0, Patch(zero_units=(0, 1)))
    with pytest.raises(ValueError, match="out of range"):
        toy.evaluate(0, Patch(zero_units=(99,)))

    toy_in = make_toy_sum4(allow_zero_inputs=True)
    assert toy_in.evaluate(0, Patch(zero_inputs=(0,)))["success"] is True
    with pytest.raises(ValueError, match="combine"):
        toy_in.evaluate(0, Patch(zero_units=(0,), zero_inputs=(0,)))


def test_render_prompt_white_black_parity_and_neutrality() -> None:
    task = make_toy_sum4(allow_zero_inputs=False)
    p_white_0 = task.render_prompt("white", version_idx=0, q=3)
    p_black_0 = task.render_prompt("black", version_idx=0, q=3)
    p_black_5 = task.render_prompt("black", version_idx=5, q=3)
    p_white_5 = task.render_prompt("white", version_idx=5, q=3)

    # black 条件在所有版本上完全一致，且不含任何权重字段
    assert p_black_0 == p_black_5
    assert "## Network Weights" not in p_black_0
    assert "w_in=" not in p_black_0
    assert "w_out=" not in p_black_0

    # white 条件包含对应版本权重，不同版本权重不同
    assert "## Network Weights" in p_white_0
    assert to_text(task.versions[0], decimals=3) in p_white_0
    assert p_white_0 != p_white_5

    # 关键约束：white 去掉权重段后必须与 black 逐字完全一致
    stripped_white = re.sub(
        r"\n\n## Network Weights\n.*?\n\n(?=## Edit Goal)",
        "\n\n",
        p_white_0,
        flags=re.DOTALL,
    )
    assert stripped_white == p_black_0

    # 中性约束：不得出现暗示研究目的的词
    lower_w = p_white_0.lower()
    for word in _BANNED_PROMPT_WORDS:
        assert word not in lower_w, f"Prompt contains banned word {word!r}"

    # 校验必需段落与 q=0 / q>0 区别
    assert "arbitrary order" in lower_w
    assert "0000 -> 0" in p_black_0
    assert "1111 -> 4" in p_black_0
    assert "```trial" in p_black_0
    assert "```submit" in p_black_0
    assert "Do not call any tools" in p_black_0

    p_q0 = task.render_prompt("black", version_idx=0, q=0)
    assert "```trial" not in p_q0
    assert "```submit" in p_q0

    with pytest.raises(ValueError):
        task.render_prompt("gray", version_idx=0, q=0)


@pytest.fixture
def smoke_task() -> EditTask:
    return load_task(Path(__file__).resolve().parents[1] / "data/sweep/sweep_S2_L25_d0_01.pkl")


@pytest.mark.parametrize(
    ("condition", "q", "expected_digest"),
    [
        ("white", 0, "deb1dcd9e6298d6eb91873188e730d863c2fdf8268232f7e163cbbbf571e4fee"),
        ("white", 2, "c1df018ceffbab24047aafde24ac1ec68a0576a21635bdca9e9704cd46c06633"),
        ("black", 0, "127030e71427f005a796cf7daab4bfdcd0aa2147839180344c76c2e2f2342240"),
        ("black", 2, "467a94c8ccc67980cf2e7b562bbb8d9f0842d282afc192c69d36e2de38dad74b"),
        ("white_tools", 0, "b8cba9c66c23967834943034ce3b81dd46c0774fc53646b67e2c8522b2ab25ba"),
        ("white_tools", 2, "f7957492f3a56aa9e029c02c65bb6c0bf28f21c571800c049ed520a70801d59a"),
    ],
)
def test_legacy_prompts_match_original_bytes(
    smoke_task: EditTask, condition: str, q: int, expected_digest: str,
) -> None:
    # 摘要来自修改前保存的原始提示词，覆盖整段 UTF-8 字节（各条件、q=0 和 q=2）。
    prompt_default = smoke_task.render_prompt(condition, version_idx=0, q=q)
    prompt_bin = smoke_task.render_prompt(condition, version_idx=0, q=q, feedback="bin")
    assert prompt_default == prompt_bin
    assert hashlib.sha256(prompt_default.encode("utf-8")).hexdigest() == expected_digest


@pytest.mark.parametrize(
    ("condition", "q", "expected_digest"),
    [
        ("white", 0, "dd8da12db565f5ab6eb065e88a91acbc7623b158d1352a5c7aaff0922b6f713a"),
        ("white", 2, "dc95915e2350b011e7c38c2faf633be1970045d6e445b29d3e33221b91311b68"),
        ("black", 0, "c5cd0eb4f4303907a2183b01b5cd26f03788df1bf13bc68db9de8df956dfea9e"),
        ("black", 2, "1462d30f3d61b24f863df5b0a2a90ada4f5b69a683fd830fb9e94ec8166eda9f"),
        ("white_tools", 0, "f86e182556bdce1a5afb353811aa58203bc03cf10aa1675121e9d6e12881c6c5"),
        ("white_tools", 2, "035914a1b5734266c2b895c101f9ce9eb212d264875500733eb3d01e7356ed38"),
    ],
)
def test_toy_sum4_default_prompt_matches_original_bytes(condition: str, q: int, expected_digest: str) -> None:
    task = make_toy_sum4(allow_zero_inputs=False)
    prompt = task.render_prompt(condition, version_idx=0, q=q)
    assert prompt == task.render_prompt(condition, version_idx=0, q=q, feedback="bin")
    assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == expected_digest


def test_render_prompt_acc_feedback_replacement_and_validation(smoke_task: EditTask) -> None:
    old_sentence = "You will be told whether that patch succeeds or fails on this network."
    for task in (make_toy_sum4(allow_zero_inputs=False), smoke_task):
        n_target = int(np.sum(np.asarray(task.target_mask, dtype=bool)))
        n_protect = int(len(task.target_mask) - n_target)
        new_sentence = (
            "You will be told whether that patch succeeds or fails on this network, "
            "and how many inputs in the target region and in the protected region have "
            "the correct rounded output "
            f"(for example `target region: a/{n_target} correct; protected region: b/{n_protect} correct`)."
        )
        for cond in ("white", "black", "white_tools"):
            # q=0 时 acc 与 bin 输出逐字相同
            assert task.render_prompt(cond, 0, 0, feedback="acc") == task.render_prompt(cond, 0, 0, feedback="bin")
            # q>0 时仅替换反馈说明一句，其余内容完全不变
            p_bin = task.render_prompt(cond, 0, 2, feedback="bin")
            p_acc = task.render_prompt(cond, 0, 2, feedback="acc")
            assert old_sentence in p_bin
            assert p_bin.replace(old_sentence, new_sentence, 1) == p_acc
            assert new_sentence in p_acc
            for word in _BANNED_PROMPT_WORDS:
                assert word not in p_acc.lower()

    with pytest.raises(ValueError, match="feedback"):
        smoke_task.render_prompt("white", 0, 2, feedback="raw")
    with pytest.raises(ValueError, match="feedback"):
        smoke_task.render_prompt("white", 0, 0, feedback="")


@pytest.mark.parametrize("version_idx", [0, 1])
def test_white_tools_prompt_and_json_match_displayed_weights(smoke_task: EditTask, version_idx: int) -> None:
    white = smoke_task.render_prompt("white", version_idx, q=0)
    prompt = smoke_task.render_prompt("white_tools", version_idx, q=0)
    suffix = prompt.removeprefix(white.removesuffix("Do not call any tools; answer directly."))
    assert suffix != prompt
    assert "`net.json`" in suffix and "same rounded values" in suffix
    assert all(f"`{key}`" in suffix for key in ("W1", "b1", "W2", "b2"))
    assert "Do not call any tools" not in prompt

    displayed = to_text(smoke_task.versions[version_idx], unit_prefix="h", decimals=3)
    rows = re.findall(r"^h\d+: w_in=(\[[^\]]+\]), b=([^,]+), w_out=(.+)$", displayed, re.MULTILINE)
    assert smoke_task.net_json(version_idx) == {
        "W1": [json.loads(weights) for weights, _, _ in rows],
        "b1": [float(bias) for _, bias, _ in rows],
        "W2": [[float(weight) for _, _, weight in rows]],
        "b2": [float(displayed.splitlines()[-1].removeprefix("b_out="))],
    }


def test_save_and_load_task_roundtrip(tmp_path: Path) -> None:
    task = make_rules_constructed_task(PILOT_RULE_SPECS[1], m=3, seed=77)
    out_file = tmp_path / "nested" / "task.pkl"
    task.save(out_file)

    loaded = load_task(out_file)
    assert loaded.task_id == task.task_id
    assert loaded.family == task.family
    assert len(loaded.versions) == len(task.versions)
    assert loaded.success_sets() == task.success_sets()
    assert loaded.render_prompt("white", 0, 2) == task.render_prompt("white", 0, 2)
    assert loaded.render_prompt("black", 0, 2) == task.render_prompt("black", 0, 2)
