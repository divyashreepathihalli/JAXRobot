import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from jaxrobot.data import RobotDataset
from jaxrobot.envs import jax_rollout
from jaxrobot.policies import ACTConfig, ACTPolicy
from jaxrobot.robots import PolicyRunner, run_control_loop
from tests.conftest import small_act_overrides


def _policy(root):
    ds = RobotDataset(root)
    cfg = ACTConfig.from_dataset(ds, **small_act_overrides(chunk_size=8, n_action_steps=4))
    return ds, ACTPolicy(cfg, ds.stats, rngs=nnx.Rngs(0))


def test_runner_replans_every_n_action_steps(state_dataset_root):
    ds, policy = _policy(state_dataset_root)
    runner = PolicyRunner(policy)
    calls = []
    orig = runner.predict_chunk
    runner.predict_chunk = lambda obs: calls.append(1) or orig(obs)
    obs = {"observation.state": ds[0]["observation.state"]}
    actions = [runner.select_action(obs) for _ in range(10)]
    assert len(calls) == 3  # steps 0, 4, 8
    assert actions[0].shape == (6,)
    np.testing.assert_allclose(actions[0], orig(obs)[0], rtol=1e-5, atol=1e-6)


class FakeRobot:
    def __init__(self, state):
        self.state = state
        self.sent = []

    def get_observation(self):
        return {"observation.state": self.state}

    def send_action(self, action):
        self.sent.append(action)


def test_control_loop(state_dataset_root):
    ds, policy = _policy(state_dataset_root)
    robot = FakeRobot(ds[0]["observation.state"])
    n = run_control_loop(robot, PolicyRunner(policy), fps=1000, max_steps=6)
    assert n == 6 and len(robot.sent) == 6


def test_jax_rollout_vectorized(state_dataset_root):
    ds, policy = _policy(state_dataset_root)
    policy.eval()
    target = jnp.ones(6)

    # A toy pure-JAX env: state integrates actions; reward is -distance to a target.
    reset = lambda rng: jax.random.normal(rng, (6,)) * 0.1
    step = lambda s, a: s + 0.1 * a
    observe = lambda s: {"observation.state": s}
    reward = lambda s: -jnp.linalg.norm(s - target)

    @nnx.jit
    def run(policy, rng):
        return jax_rollout(policy.predict_action_chunk, reset, step, observe, reward, rng,
                           num_envs=5, num_chunks=3, n_action_steps=4)

    states, rewards = run(policy, jax.random.key(0))
    assert states.shape == (5, 6)
    assert rewards.shape == (5, 12)
    assert np.all(np.isfinite(rewards))
