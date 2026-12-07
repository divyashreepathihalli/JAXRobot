import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from jaxrobot.data import DataLoader, RobotDataset
from jaxrobot.policies import ACTConfig, ACTPolicy, ResNet, load_torchvision_weights, make_optimizer
from jaxrobot.policies.act.modeling import sinusoidal_2d
from jaxrobot.train import train_step
from tests.conftest import small_act_overrides


def _batch(root, chunk=8, bs=8, cams=True):
    ds = RobotDataset(root, delta_timestamps={"action": [i / 50 for i in range(chunk)]})
    b = next(iter(DataLoader(ds, bs, num_workers=0, shuffle=False)))
    return ds, b


def _policy(ds, **kw):
    cfg = ACTConfig.from_dataset(ds, **small_act_overrides(**kw))
    return ACTPolicy(cfg, ds.stats, rngs=nnx.Rngs(0, noise=1, dropout=2))


def test_forward_shapes(video_dataset_root):
    ds, b = _batch(video_dataset_root)
    policy = _policy(ds)
    loss, metrics = policy.compute_loss({k: b[k] for k in policy.batch_keys})
    assert np.isfinite(float(loss))
    assert set(metrics) == {"loss", "l1_loss", "kld_loss"}
    policy.eval()
    actions = policy.predict_action_chunk({k: b[k] for k in policy.input_keys})
    assert actions.shape == (8, 8, 6)


def test_eval_is_deterministic(video_dataset_root):
    ds, b = _batch(video_dataset_root)
    policy = _policy(ds)
    policy.eval()
    obs = {k: b[k] for k in policy.input_keys}
    np.testing.assert_array_equal(policy.predict_action_chunk(obs), policy.predict_action_chunk(obs))


@pytest.mark.parametrize("use_vae", [True, False])
def test_overfits_one_batch(state_dataset_root, use_vae):
    ds, b = _batch(state_dataset_root, bs=16)
    policy = _policy(ds, use_vae=use_vae, dropout=0.0, optimizer_lr=1e-3)
    opt = make_optimizer(policy)
    batch = {k: b[k] for k in policy.batch_keys}
    first = float(train_step(policy, opt, batch)["l1_loss"])
    for _ in range(150):
        m = train_step(policy, opt, batch)
    assert float(m["l1_loss"]) < 0.3 * first


def test_padded_actions_do_not_affect_loss(state_dataset_root):
    ds, b = _batch(state_dataset_root)
    policy = _policy(ds, use_vae=False, dropout=0.0)
    batch = {k: b[k] for k in policy.batch_keys}
    batch["action_is_pad"] = np.zeros_like(batch["action_is_pad"])
    batch["action_is_pad"][:, -2:] = True
    loss1, _ = policy.compute_loss(batch)
    batch2 = dict(batch, action=batch["action"].copy())
    batch2["action"][:, -2:] += 100.0
    loss2, _ = policy.compute_loss(batch2)
    np.testing.assert_allclose(loss1, loss2, rtol=1e-6)


def test_backbone_gets_its_own_learning_rate(video_dataset_root):
    ds, b = _batch(video_dataset_root)
    policy = _policy(ds, optimizer_lr_backbone=0.0, dropout=0.0)
    opt = make_optimizer(policy)
    before = jax.tree.map(jnp.copy, nnx.state(policy.model.backbone, nnx.Param))
    head_before = jnp.copy(policy.model.action_head.kernel[...])
    train_step(policy, opt, {k: b[k] for k in policy.batch_keys})
    after = nnx.state(policy.model.backbone, nnx.Param)
    jax.tree.map(np.testing.assert_array_equal, before, after)
    assert not np.allclose(head_before, policy.model.action_head.kernel[...])


def test_multiple_cameras(tmp_path):
    from jaxrobot.data import make_synthetic_dataset

    root = make_synthetic_dataset(
        tmp_path / "ds", num_episodes=2, episode_length=10,
        camera_keys=["observation.images.left", "observation.images.right"], image_shape=(64, 64),
    )
    ds, b = _batch(root, bs=4)
    policy = _policy(ds)
    assert policy.cfg.camera_keys == ("observation.images.left", "observation.images.right")
    loss, _ = policy.compute_loss({k: b[k] for k in policy.batch_keys})
    assert np.isfinite(float(loss))


def test_sinusoidal_2d_shape_and_range():
    pe = sinusoidal_2d(3, 4, 32)
    assert pe.shape == (12, 32)
    assert float(jnp.abs(pe).max()) <= 1.0


def test_resnet18_matches_torchvision_layout():
    model = ResNet("resnet18", rngs=nnx.Rngs(0))
    n_conv = sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param)))
    assert n_conv == 11_166_912  # torchvision resnet18 conv weights (no fc, no bn affine)
    # Fake torchvision state_dict with the right keys and shapes round-trips.
    rng = np.random.default_rng(0)
    sd = {}

    def add_conv(key, conv):
        kh, kw, cin, cout = conv.kernel.shape
        sd[key] = rng.normal(size=(cout, cin, kh, kw)).astype(np.float32)

    def add_bn(prefix, c):
        for s in ("weight", "bias", "running_mean"):
            sd[f"{prefix}.{s}"] = rng.normal(size=c).astype(np.float32)
        sd[f"{prefix}.running_var"] = rng.uniform(0.5, 1.5, size=c).astype(np.float32)

    add_conv("conv1.weight", model.conv1)
    add_bn("bn1", 64)
    for li, blocks in enumerate(model.layers):
        for bi, blk in enumerate(blocks):
            p = f"layer{li + 1}.{bi}"
            add_conv(f"{p}.conv1.weight", blk.conv1)
            add_bn(f"{p}.bn1", blk.conv1.kernel.shape[-1])
            add_conv(f"{p}.conv2.weight", blk.conv2)
            add_bn(f"{p}.bn2", blk.conv2.kernel.shape[-1])
            if blk.down_conv is not None:
                add_conv(f"{p}.downsample.0.weight", blk.down_conv)
                add_bn(f"{p}.downsample.1", blk.down_conv.kernel.shape[-1])
    load_torchvision_weights(model, sd)
    np.testing.assert_array_equal(model.conv1.kernel[...], sd["conv1.weight"].transpose(2, 3, 1, 0))
    np.testing.assert_array_equal(model.layers[3][0].down_bn.var[...], sd["layer4.0.downsample.1.running_var"])
    assert model(jnp.ones((1, 64, 64, 3))).shape == (1, 2, 2, 512)
