"""Running a trained policy in a control loop (real robot or Python simulator).

Robot drivers stay in plain Python. ``PolicyRunner`` wraps the jitted policy
and keeps ACT's action queue: it predicts a chunk, plays the first
``n_action_steps`` actions, then predicts again.
"""

from __future__ import annotations

import collections
import time
from typing import Mapping, Protocol

import jax
import numpy as np
from flax import nnx


class PolicyRunner:
    """Stateful single-environment wrapper around ``predict_action_chunk``."""

    def __init__(self, policy: nnx.Module, n_action_steps: int | None = None):
        policy.eval()
        self.cfg = policy.cfg
        self.input_keys = tuple(policy.input_keys)
        self.n_action_steps = n_action_steps or policy.cfg.n_action_steps
        graphdef, state = nnx.split(policy)
        self._state = state
        self._predict = jax.jit(lambda s, obs: nnx.merge(graphdef, s).predict_action_chunk(obs))
        self._queue: collections.deque = collections.deque()

    def reset(self) -> None:
        self._queue.clear()

    def predict_chunk(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        """One observation (no batch axis) -> action chunk ``(chunk_size, A)``."""
        obs = {k: np.asarray(observation[k], np.float32)[None] for k in self.input_keys}
        return np.asarray(self._predict(self._state, obs))[0]

    def select_action(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        if not self._queue:
            self._queue.extend(self.predict_chunk(observation)[: self.n_action_steps])
        return self._queue.popleft()


class Robot(Protocol):
    """What a hardware driver needs to provide to run a policy."""

    def get_observation(self) -> Mapping[str, np.ndarray]:
        """Returns observations keyed like the training dataset's features
        (e.g. ``observation.state``, ``observation.images.top`` as float HWC in [0, 1])."""

    def send_action(self, action: np.ndarray) -> None: ...


def run_control_loop(robot: Robot, runner: PolicyRunner, fps: float, max_steps: int | None = None) -> int:
    """Reads, infers and acts at ``fps`` until ``max_steps`` (or Ctrl-C). Returns steps run."""
    runner.reset()
    period = 1.0 / fps
    step = 0
    try:
        while max_steps is None or step < max_steps:
            t0 = time.perf_counter()
            robot.send_action(runner.select_action(robot.get_observation()))
            step += 1
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    return step
