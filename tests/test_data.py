import json

import numpy as np
import pytest

from jaxrobot.data import DataLoader, RobotDataset, make_synthetic_dataset
from tests.conftest import CAM


def test_loads_video_dataset(video_dataset_root):
    ds = RobotDataset(video_dataset_root)
    assert len(ds) == 60
    assert ds.num_episodes == 3
    assert ds.camera_keys == [CAM]
    item = ds[25]
    assert item["observation.state"].shape == (6,)
    assert item["action"].shape == (6,)
    img = item[CAM]
    assert img.shape == (32, 32, 3) and img.dtype == np.float32
    # The synthetic video encodes brightness = clip(0.5 + 0.3 * state[0]).
    expected = np.clip(0.5 + 0.3 * item["observation.state"][0], 0, 1)
    assert abs(img.mean() - expected) < 0.03


def test_action_chunk_and_padding(video_dataset_root):
    fps = 50
    ds = RobotDataset(video_dataset_root, delta_timestamps={"action": [i / fps for i in range(8)]})
    raw = RobotDataset(video_dataset_root)
    # Frame 15 of episode 0 (length 20): offsets 0..4 valid, 5..7 padded.
    item = ds[15]
    assert item["action"].shape == (8, 6)
    np.testing.assert_array_equal(item["action_is_pad"], [False] * 5 + [True] * 3)
    for j in range(5):
        np.testing.assert_allclose(item["action"][j], raw[15 + j]["action"])
    # Padded entries repeat the last frame of the episode, never the next episode.
    np.testing.assert_allclose(item["action"][7], raw[19]["action"])


def test_past_offsets_pad_at_episode_start(state_dataset_root):
    ds = RobotDataset(state_dataset_root, delta_timestamps={"observation.state": [-2 / 50, -1 / 50, 0.0]})
    item = ds[30]  # first frame of episode 1
    np.testing.assert_array_equal(item["observation.state_is_pad"], [True, True, False])


def test_rejects_off_grid_delta_timestamps(state_dataset_root):
    with pytest.raises(ValueError):
        RobotDataset(state_dataset_root, delta_timestamps={"action": [0.0, 0.013]})


def test_episode_subset(state_dataset_root):
    ds = RobotDataset(state_dataset_root, episodes=[1, 3])
    assert len(ds) == 60
    assert ds.episode_indices == [1, 3]
    assert int(ds[0]["episode_index"]) == 1


def test_stats(state_dataset_root):
    ds = RobotDataset(state_dataset_root)
    s = ds.stats["action"]
    a = ds.columns["action"]
    np.testing.assert_allclose(s["mean"], a.mean(0), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(s["std"], a.std(0), rtol=1e-4, atol=1e-5)


def test_episodes_stats_jsonl_aggregation(tmp_path):
    root = make_synthetic_dataset(tmp_path / "ds", num_episodes=3, episode_length=10)
    ds = RobotDataset(root)
    # Replace stats.json with v2.1-style per-episode stats and check pooling.
    (root / "meta/stats.json").unlink()
    with open(root / "meta/episodes_stats.jsonl", "w") as f:
        for ep in range(3):
            x = ds.columns["action"][ds.columns["episode_index"] == ep]
            st = {"mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "min": x.min(0).tolist(),
                  "max": x.max(0).tolist(), "count": [len(x)]}
            f.write(json.dumps({"episode_index": ep, "stats": {"action": st}}) + "\n")
    pooled = RobotDataset(root).stats["action"]
    np.testing.assert_allclose(pooled["mean"], ds.columns["action"].mean(0), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(pooled["std"], ds.columns["action"].std(0), rtol=1e-4, atol=1e-5)


def test_missing_dataset_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download=True"):
        RobotDataset(tmp_path / "nope")


@pytest.mark.parametrize("num_workers", [0, 2])
def test_loader(video_dataset_root, num_workers):
    ds = RobotDataset(video_dataset_root, delta_timestamps={"action": [i / 50 for i in range(4)]})
    dl = DataLoader(ds, batch_size=8, num_workers=num_workers, seed=0)
    batches = list(dl)
    assert len(batches) == len(dl) == 7
    b = batches[0]
    assert b["action"].shape == (8, 4, 6)
    assert b[CAM].shape == (8, 32, 32, 3)
    assert b["action_is_pad"].dtype == bool


def test_loader_host_sharding(state_dataset_root):
    ds = RobotDataset(state_dataset_root)
    seen = []
    for shard in range(2):
        dl = DataLoader(ds, 10, num_workers=0, seed=3, shard_index=shard, num_shards=2)
        seen.append(np.concatenate([b["index"] for b in dl]))
    assert not set(seen[0]) & set(seen[1])


def test_stats_json_extra_keys_are_ignored(tmp_path):
    from flax import nnx

    from jaxrobot.policies import ACTConfig, ACTPolicy

    root = make_synthetic_dataset(tmp_path / "ds", num_episodes=2, episode_length=10)
    stats = json.loads((root / "meta/stats.json").read_text())
    for d in stats.values():
        d["count"] = [20]
        d["q01"] = [0.0] * len(d["mean"])
    (root / "meta/stats.json").write_text(json.dumps(stats))
    ds = RobotDataset(root)
    assert set(ds.stats["action"]) == {"mean", "std", "min", "max"}
    # Raw stats dicts with extra keys are also accepted by the policy.
    cfg = ACTConfig.from_dataset(ds, chunk_size=4, n_action_steps=4, dim_model=32, n_heads=4,
                                 dim_feedforward=64, n_encoder_layers=1, n_vae_encoder_layers=1)
    ACTPolicy(cfg, {k: dict(v, count=np.array([20.0])) for k, v in ds.stats.items()}, rngs=nnx.Rngs(0))
