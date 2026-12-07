"""Orbax checkpointing for NNX policies.

A checkpoint directory holds ``<step>/state`` (Orbax, model + optimizer) and
``config.json`` (the policy config), so a policy can be rebuilt and restored
for inference without the dataset.
"""

from __future__ import annotations

from pathlib import Path

import orbax.checkpoint as ocp
from flax import nnx

# RNG streams are runtime state, not weights: leave them out so a checkpoint
# restores into a model built with any seed.
_WEIGHTS = nnx.Not(nnx.RngState)


class Checkpointer:
    def __init__(self, directory: str | Path, max_to_keep: int = 3):
        self.directory = Path(directory).absolute()
        self.manager = ocp.CheckpointManager(
            self.directory,
            options=ocp.CheckpointManagerOptions(max_to_keep=max_to_keep, create=True),
            item_names=("model", "optimizer"),
        )

    def save_config(self, config) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "config.json").write_text(config.to_json())

    def save(self, step: int, model: nnx.Module, optimizer: nnx.Optimizer | None = None, wait: bool = False) -> None:
        items = {"model": ocp.args.StandardSave(nnx.to_pure_dict(nnx.state(model, _WEIGHTS)))}
        if optimizer is not None:
            items["optimizer"] = ocp.args.StandardSave(nnx.to_pure_dict(nnx.state(optimizer)))
        self.manager.save(step, args=ocp.args.Composite(**items))
        if wait:
            self.manager.wait_until_finished()

    def latest_step(self) -> int | None:
        return self.manager.latest_step()

    def restore(self, model: nnx.Module, optimizer: nnx.Optimizer | None = None, step: int | None = None) -> int:
        """Restores into ``model`` (and ``optimizer``) in place; returns the step."""
        step = self.latest_step() if step is None else step
        if step is None:
            raise FileNotFoundError(f"no checkpoints in {self.directory}")
        model_state = nnx.state(model, _WEIGHTS)
        items = {"model": ocp.args.StandardRestore(nnx.to_pure_dict(model_state))}
        if optimizer is not None:
            opt_state = nnx.state(optimizer)
            items["optimizer"] = ocp.args.StandardRestore(nnx.to_pure_dict(opt_state))
        restored = self.manager.restore(step, args=ocp.args.Composite(**items))
        nnx.replace_by_pure_dict(model_state, restored["model"])
        nnx.update(model, model_state)
        if optimizer is not None:
            nnx.replace_by_pure_dict(opt_state, restored["optimizer"])
            nnx.update(optimizer, opt_state)
        return step

    def wait(self) -> None:
        self.manager.wait_until_finished()

    def close(self) -> None:
        self.manager.close()


def load_config(directory: str | Path, config_cls):
    return config_cls.from_json((Path(directory) / "config.json").read_text())
