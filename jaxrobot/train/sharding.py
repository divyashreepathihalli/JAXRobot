"""Data-parallel sharding helpers.

The model is replicated on every device and each batch is split along its
leading axis over a ``"data"`` mesh axis. XLA inserts the gradient all-reduce,
so the same jitted train step runs on 1 CPU, 8 GPUs or a TPU pod slice.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
from flax import nnx
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P


def make_mesh(devices=None) -> Mesh:
    devices = np.asarray(devices if devices is not None else jax.devices())
    return Mesh(devices.reshape(-1), ("data",))


def shard_batch(batch: Any, mesh: Mesh) -> Any:
    """Places a host-local numpy batch on the mesh, split along axis 0."""
    sharding = NamedSharding(mesh, P("data"))
    n = mesh.devices.size

    def put(x):
        x = np.asarray(x)
        if x.shape[0] % n:
            raise ValueError(f"batch size {x.shape[0]} is not divisible by {n} devices")
        if jax.process_count() > 1:
            return jax.make_array_from_process_local_data(sharding, x)
        return jax.device_put(x, sharding)

    return jax.tree.map(put, batch)


def replicate(module_or_optimizer: nnx.Module | nnx.Optimizer, mesh: Mesh) -> None:
    """Replicates every array in a module (or optimizer) across the mesh, in place."""
    state = nnx.state(module_or_optimizer)
    state = jax.device_put(state, NamedSharding(mesh, P()))
    nnx.update(module_or_optimizer, state)
