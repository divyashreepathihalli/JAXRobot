"""A minimal, policy-agnostic training loop.

Any NNX policy with ``compute_loss(batch) -> (loss, metrics)`` trains here.
The step is one ``nnx.jit`` call; with a mesh, batches are sharded over the
``"data"`` axis and parameters are replicated (plain data parallelism).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Mapping, Sequence

import jax
import numpy as np
from flax import nnx

from jaxrobot.train.checkpoint import Checkpointer
from jaxrobot.train.sharding import replicate, shard_batch


@dataclass
class TrainConfig:
    steps: int = 100_000
    log_every: int = 100
    save_every: int = 10_000
    output_dir: str | None = None
    max_to_keep: int = 3
    resume: bool = True


@nnx.jit
def train_step(policy: nnx.Module, optimizer: nnx.Optimizer, batch: Mapping[str, jax.Array]):
    def loss_fn(p):
        return p.compute_loss(batch)

    (_, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(policy)
    optimizer.update(policy, grads)
    metrics = dict(metrics)
    metrics["grad_norm"] = _global_norm(grads)
    return metrics


def _global_norm(tree) -> jax.Array:
    leaves = jax.tree.leaves(tree)
    return jax.numpy.sqrt(sum(jax.numpy.sum(x.astype(jax.numpy.float32) ** 2) for x in leaves))


def _select(batch: Mapping[str, np.ndarray], keys: Sequence[str] | None) -> dict:
    if keys is None:
        return {k: v for k, v in batch.items() if np.asarray(v).dtype != np.float64}
    return {k: batch[k] for k in keys if k in batch}


def train(
    policy: nnx.Module,
    optimizer: nnx.Optimizer,
    batches: Iterable[Mapping[str, np.ndarray]],
    config: TrainConfig,
    *,
    mesh=None,
    policy_config=None,
    log_fn: Callable[[int, dict], None] | None = None,
) -> list[dict]:
    """Runs ``config.steps`` optimizer steps and returns the logged metrics.

    Args:
      batches: an iterator of numpy batches; it should not run out (use
        ``DataLoader.forever()``).
      mesh: optional ``jax.sharding.Mesh`` with a ``"data"`` axis.
      policy_config: saved as ``config.json`` next to the checkpoints.
      log_fn: called as ``log_fn(step, metrics)`` every ``log_every`` steps.
    """
    keys = getattr(policy, "batch_keys", None)
    ckpt = Checkpointer(config.output_dir, config.max_to_keep) if config.output_dir else None
    start = 0
    if ckpt is not None:
        if policy_config is not None:
            ckpt.save_config(policy_config)
        if config.resume and ckpt.latest_step() is not None:
            start = ckpt.restore(policy, optimizer)
    if mesh is not None:
        replicate(policy, mesh)
        replicate(optimizer, mesh)

    policy.train()
    history: list[dict] = []
    it: Iterator = iter(batches)
    t0 = time.perf_counter()
    for step in range(start + 1, config.steps + 1):
        batch = _select(next(it), keys)
        batch = shard_batch(batch, mesh) if mesh is not None else batch
        metrics = train_step(policy, optimizer, batch)
        if step % config.log_every == 0 or step == config.steps:
            metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
            dt = time.perf_counter() - t0
            metrics["steps_per_sec"] = config.log_every / dt if step % config.log_every == 0 else float("nan")
            t0 = time.perf_counter()
            metrics["step"] = step
            history.append(metrics)
            (log_fn or _print)(step, metrics)
        if ckpt is not None and (step % config.save_every == 0 or step == config.steps):
            ckpt.save(step, policy, optimizer)
    if ckpt is not None:
        ckpt.wait()
        ckpt.close()
    return history


def _print(step: int, metrics: dict) -> None:
    body = " ".join(f"{k}={v:.4g}" for k, v in metrics.items() if k != "step")
    print(f"step {step}: {body}", flush=True)
