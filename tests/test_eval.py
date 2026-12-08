import numpy as np
from flax import nnx

from jaxrobot.data import RobotDataset
from jaxrobot.data.transforms import resize_image
from jaxrobot.envs import aloha_obs_adapter, evaluate_gym
from jaxrobot.policies import ACTConfig, ACTPolicy
from jaxrobot.robots import PolicyRunner
from tests.conftest import CAM, small_act_overrides


def test_resize_image_block_average_and_bilinear():
    img = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    small = resize_image(img, (2, 2))
    assert small.shape == (2, 2, 3) and small.dtype == np.uint8
    np.testing.assert_allclose(small[0, 0], img[:2, :2].reshape(-1, 3).mean(0), atol=0.5)
    odd = resize_image(np.zeros((2, 5, 6, 3), np.float32), (3, 4))
    assert odd.shape == (2, 3, 4, 3)
    assert resize_image(img, None) is img


def test_cached_video_matches_direct_decode(video_dataset_root):
    direct = RobotDataset(video_dataset_root, image_size=(16, 16))
    cached = RobotDataset(video_dataset_root, image_size=(16, 16), cache_video=True)
    for i in (0, 19, 20, 45):
        a, b = direct[i][CAM], cached[i][CAM]
        assert a.shape == b.shape == (16, 16, 3)
        np.testing.assert_allclose(a, b, atol=2 / 255)


class FakeAlohaEnv:
    """Gymnasium-like env with ALOHA's observation layout."""

    spec = None

    def __init__(self, success_at=5):
        self.t = 0
        self.success_at = success_at

    def _obs(self):
        return {"agent_pos": np.full(6, 0.1 * self.t, np.float32),
                "pixels": {"top": np.full((64, 64, 3), 10 * self.t, np.uint8)}}

    def reset(self, seed=None):
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        assert action.shape == (6,)
        self.t += 1
        done = self.t >= self.success_at
        return self._obs(), 1.0, done, False, {"is_success": done}

    def close(self):
        pass


def test_evaluate_gym_records_video(video_dataset_root):
    ds = RobotDataset(video_dataset_root, image_size=(16, 16))
    cfg = ACTConfig.from_dataset(ds, **small_act_overrides())
    assert cfg.image_size == (16, 16)
    assert ACTConfig.from_json(cfg.to_json()) == cfg
    runner = PolicyRunner(ACTPolicy(cfg, ds.stats, rngs=nnx.Rngs(0)))
    out = evaluate_gym(
        runner, FakeAlohaEnv, n_episodes=2, max_steps=20, record_episodes=1, log_fn=None,
        obs_adapter=lambda o: aloha_obs_adapter(o, camera_key=CAM, image_size=cfg.image_size),
    )
    assert out["success_rate"] == 1.0
    assert out["returns"] == [5.0, 5.0]
    assert len(out["videos"]) == 1 and out["videos"][0].shape == (6, 64, 64, 3)
