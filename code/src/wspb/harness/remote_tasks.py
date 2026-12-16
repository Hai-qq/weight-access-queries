"""PC worker 的任务插件接口及 MLP 实现。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Protocol

from wspb.blackbox import QueryOracle
from wspb.harness.gpt2_heads_task import GPT2HeadsRemoteTask
from wspb.harness.query_oracle import QUERY_CLIENT
from wspb.harness.remote import checked_path
from wspb.patches import Patch, patch_from_json
from wspb.tasks import EditTask, load_task


class RemoteQueryOracle(Protocol):
    def query(self, units: list) -> dict[str, Any]: ...


class RemoteTask(Protocol):
    @property
    def metadata(self) -> dict[str, Any]: ...

    def render_prompt(
        self, condition: str, version_idx: int, q: int, feedback: str,
        query_budget: int, query_mode: str, remote: bool,
    ) -> str: ...

    def write_public_files(self, work_dir: Path, condition: str) -> tuple[list[str], list[str]]: ...

    def make_query_oracle(self, mode: str) -> RemoteQueryOracle: ...

    def evaluate(self, patch_json: dict[str, Any]) -> dict[str, Any]: ...

    def patch_from_json(self, patch_json: dict[str, Any]) -> Any: ...


def mlp_query_manifest(task: EditTask, version_idx: int) -> dict[str, Any]:
    """本地和远程 black_tools 共用的公开任务字段。"""
    return {
        "n_inputs": task.n_inputs,
        "inputs": task.inputs.astype(int).tolist(),
        "current_output": task.orig_fn.astype(int).tolist(),
        "desired_output": task.target_fn.astype(int).tolist(),
        "target_mask": task.target_mask.astype(bool).tolist(),
        "n_first_layer_units": task.versions[version_idx].hidden_dims[0],
        "max_zeroed_units": int(task.allowed["zero_units_max"]),
        "target_accuracy": float(task.target_acc),
        "protect_accuracy": float(task.protect_acc),
    }


class MLPQueryOracle:
    def __init__(self, task: EditTask, version_idx: int, mode: str) -> None:
        self._oracle = QueryOracle(task, version_idx, mode)
        self._mode = mode

    def query(self, units: list) -> dict[str, Any]:
        patch = Patch(zero_units=units)
        if len(patch.zero_units) != len(units):
            raise ValueError("duplicate unit indices")
        result = self._oracle.query(patch)
        if self._mode == "acc":
            return {key: result[key] for key in ("target_acc", "protect_acc", "success")}
        return {"outputs": result.tolist()}


class MLPRemoteTask:
    def __init__(self, config: dict, project_root: Path) -> None:
        self._version_idx = config["version_idx"]
        self._task = load_task(checked_path(project_root, config["path"]))

    @property
    def metadata(self) -> dict[str, Any]:
        mask = self._task.target_mask
        n_target = int(mask.sum())
        return {
            "task_id": self._task.task_id,
            "family": self._task.family,
            "n_inputs": self._task.n_inputs,
            "n_target": n_target,
            "n_protect": len(mask) - n_target,
        }

    def render_prompt(
        self, condition: str, version_idx: int, q: int, feedback: str,
        query_budget: int, query_mode: str, remote: bool,
    ) -> str:
        return self._task.render_prompt(
            condition, version_idx, q, feedback=feedback, query_budget=query_budget,
            query_mode=query_mode, remote=remote,
        )

    def write_public_files(self, work_dir: Path, condition: str) -> tuple[list[str], list[str]]:
        if condition == "black_tools":
            manifest = mlp_query_manifest(self._task, self._version_idx)
            (work_dir / "task.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            (work_dir / "query.py").write_text(QUERY_CLIENT, encoding="utf-8")
            return ["task.json", "query.py"], []
        if condition in ("white_tools", "white_tools_file"):
            weights = self._task.net_json(self._version_idx)
            (work_dir / "net.json").write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
            return [], ["net.json"]
        return [], []

    def make_query_oracle(self, mode: str) -> MLPQueryOracle:
        return MLPQueryOracle(self._task, self._version_idx, mode)

    def evaluate(self, patch_json: dict[str, Any]) -> dict[str, Any]:
        return self._task.evaluate(self._version_idx, self.patch_from_json(patch_json))

    def patch_from_json(self, patch_json: dict[str, Any]) -> Patch:
        return patch_from_json(patch_json)


TASK_KINDS: dict[str, Callable[[dict, Path], RemoteTask]] = {
    "mlp": MLPRemoteTask,
    "gpt2_heads": GPT2HeadsRemoteTask,
}
