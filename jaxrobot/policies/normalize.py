"""Feature normalization stored inside the policy, so checkpoints are self-contained."""

from __future__ import annotations

from typing import Mapping

import jax.numpy as jnp
import numpy as np
from flax import nnx

from jaxrobot.policies.resnet import Frozen

EPS = 1e-8


def _key(name: str) -> str:
    return name.replace(".", "__")


class Normalizer(nnx.Module):
    """Affine normalization ``(x - shift) / scale`` per feature.

    ``mean_std`` uses the dataset mean and std; ``min_max`` maps [min, max] to
    [-1, 1]; ``identity`` leaves the feature alone. Visual stats are per channel
    and broadcast over a trailing channel axis (images are ``(..., H, W, C)``).

    Args:
      shapes: feature name -> shape of the stats (e.g. ``(14,)`` or ``(3,)``).
      modes: feature name -> normalization mode.
      stats: dataset stats ``{name: {"mean", "std", "min", "max"}}``. May be
        None when building a model only to restore a checkpoint into.
    """

    def __init__(
        self,
        shapes: Mapping[str, tuple[int, ...]],
        modes: Mapping[str, str],
        stats: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    ):
        self.modes = dict(modes)
        self.shift = nnx.Dict()
        self.scale = nnx.Dict()
        for name, shape in shapes.items():
            shift, scale = np.zeros(shape, np.float32), np.ones(shape, np.float32)
            mode = self.modes[name]
            if stats is not None and mode != "identity":
                s = {
                    k: np.asarray(v, np.float32).reshape(shape)
                    for k, v in stats[name].items()
                    if k in ("mean", "std", "min", "max")
                }
                if mode == "mean_std":
                    shift, scale = s["mean"], s["std"] + EPS
                elif mode == "min_max":
                    shift, scale = (s["max"] + s["min"]) / 2, (s["max"] - s["min"]) / 2 + EPS
                else:
                    raise ValueError(f"unknown normalization mode {mode!r}")
            self.shift[_key(name)] = Frozen(jnp.asarray(shift))
            self.scale[_key(name)] = Frozen(jnp.asarray(scale))

    def __contains__(self, name: str) -> bool:
        return _key(name) in self.shift

    def normalize(self, name: str, x):
        return (x - self.shift[_key(name)][...]) / self.scale[_key(name)][...]

    def unnormalize(self, name: str, x):
        return x * self.scale[_key(name)][...] + self.shift[_key(name)][...]
