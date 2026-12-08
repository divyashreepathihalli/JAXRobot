"""Policy evaluation in simulation.

Two paths:

* ``evaluate_gym``: any Gymnasium env, e.g. ``gym_aloha`` for the ALOHA sim
  tasks. One env, Python loop.
* ``jax_rollout``: a pure-JAX env (MuJoCo MJX, Brax, or your own) rolled out
  for many envs at once with ``vmap`` + ``lax.scan``, all inside one ``jit``.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from jaxrobot.data.transforms import resize_image
from jaxrobot.robots.runtime import PolicyRunner


def aloha_obs_adapter(
    obs: Mapping[str, Any],
    camera_key: str = "observation.images.top",
    image_size: tuple[int, int] | None = None,
) -> dict:
    """Maps ``gym_aloha`` ``pixels_agent_pos`` observations to dataset feature names.

    ``image_size`` must match the size the policy was trained on (``cfg.image_size``).
    """
    img = resize_image(np.asarray(obs["pixels"]["top"]), image_size)
    return {
        "observation.state": np.asarray(obs["agent_pos"], np.float32),
        camera_key: img.astype(np.float32) / 255.0,
    }


def evaluate_gym(
    runner: PolicyRunner,
    make_env: Callable[[], Any],
    *,
    n_episodes: int = 50,
    obs_adapter: Callable[[Any], Mapping[str, np.ndarray]] = aloha_obs_adapter,
    max_steps: int | None = None,
    seed: int = 0,
    record_episodes: int = 0,
    render: Callable[[Any], np.ndarray] | None = None,
    log_fn: Callable[[str], None] | None = print,
) -> dict:
    """Success rate and returns over ``n_episodes`` of a Gymnasium env.

    Example (ALOHA insertion)::

        import gymnasium as gym, gym_aloha  # noqa
        make = lambda: gym.make("gym_aloha/AlohaInsertion-v0", obs_type="pixels_agent_pos")
        evaluate_gym(PolicyRunner(policy), make, n_episodes=50)

    With ``record_episodes=k`` the first ``k`` episodes' frames are returned
    under ``"videos"`` (uint8 ``(T, H, W, 3)`` each). ``render(obs)`` picks the
    frame; by default the ``top`` camera of an ALOHA observation.
    """
    env = make_env()
    max_steps = max_steps or getattr(env.spec, "max_episode_steps", None) or 1000
    render = render or (lambda o: np.asarray(o["pixels"]["top"]))
    successes, returns, videos = [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        runner.reset()
        total, success = 0.0, False
        frames = [render(obs)] if ep < record_episodes else None
        for _ in range(max_steps):
            action = runner.select_action(obs_adapter(obs))
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            success = success or bool(info.get("is_success", False))
            if frames is not None:
                frames.append(render(obs))
            if terminated or truncated:
                break
        successes.append(success)
        returns.append(total)
        if frames is not None:
            videos.append(np.stack(frames))
        if log_fn:
            log_fn(f"episode {ep}: success={success} return={total:.1f} "
                   f"(running success rate {np.mean(successes):.2f})")
    env.close()
    return {
        "success_rate": float(np.mean(successes)),
        "avg_return": float(np.mean(returns)),
        "successes": successes,
        "returns": returns,
        "videos": videos,
    }


def jax_rollout(
    predict_chunk: Callable[[Any], jax.Array],
    reset: Callable[[jax.Array], Any],
    step: Callable[[Any, jax.Array], Any],
    observe: Callable[[Any], Mapping[str, jax.Array]],
    reward: Callable[[Any], jax.Array],
    rng: jax.Array,
    *,
    num_envs: int,
    num_chunks: int,
    n_action_steps: int,
):
    """Rolls out ``num_envs`` pure-JAX envs with action chunking, fully jitted.

    Args:
      predict_chunk: batched observations -> actions ``(num_envs, chunk, A)``.
        For an NNX policy: ``lambda obs: policy.predict_action_chunk(obs)``.
      reset: ``rng -> env_state`` for one env (vmapped here).
      step: ``(env_state, action) -> env_state`` for one env.
      observe: ``env_state -> {feature: array}`` for one env.
      reward: ``env_state -> scalar`` for one env.
      num_chunks: chunks to execute; total steps = ``num_chunks * n_action_steps``.

    Returns ``(final_states, rewards)`` with rewards of shape ``(num_envs, T)``.
    MJX fits this directly: ``reset`` builds ``mjx.Data``, ``step`` sets
    ``ctrl`` and calls ``mjx.step``.
    """
    states = jax.vmap(reset)(jax.random.split(rng, num_envs))
    v_step, v_obs, v_rew = jax.vmap(step), jax.vmap(observe), jax.vmap(reward)

    def chunk_body(states, _):
        actions = predict_chunk(v_obs(states))[:, :n_action_steps]  # (N, k, A)

        def act(states, a):
            states = v_step(states, a)
            return states, v_rew(states)

        states, rews = jax.lax.scan(act, states, jnp.swapaxes(actions, 0, 1))
        return states, rews  # rews: (k, N)

    states, rews = jax.lax.scan(chunk_body, states, None, length=num_chunks)
    return states, rews.reshape(-1, num_envs).T
