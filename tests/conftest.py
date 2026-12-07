import os

# Two host CPU devices so data-parallel sharding is exercised without accelerators.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest  # noqa: E402

from jaxrobot.data import make_synthetic_dataset  # noqa: E402

CAM = "observation.images.top"


@pytest.fixture(scope="session", params=["v2.1", "v3.0"])
def video_dataset_root(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"ds_{request.param}")
    return make_synthetic_dataset(
        root, num_episodes=3, episode_length=20, camera_keys=[CAM], image_shape=(32, 32), version=request.param
    )


@pytest.fixture(scope="session")
def state_dataset_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds_state")
    return make_synthetic_dataset(root, num_episodes=4, episode_length=30)


def small_act_overrides(**kw):
    base = dict(
        chunk_size=8, n_action_steps=4, dim_model=32, n_heads=4, dim_feedforward=64,
        n_encoder_layers=1, n_vae_encoder_layers=1, latent_dim=8,
    )
    base.update(kw)
    return base
