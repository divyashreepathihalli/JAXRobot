import jax
import numpy as np
from flax import nnx

from jaxrobot.data import DataLoader, RobotDataset
from jaxrobot.policies import ACTConfig, ACTPolicy, make_optimizer
from jaxrobot.train import Checkpointer, TrainConfig, load_config, make_mesh, train
from tests.conftest import small_act_overrides


def _setup(root, seed=0, **kw):
    ds = RobotDataset(root, delta_timestamps={"action": [i / 50 for i in range(8)]})
    cfg = ACTConfig.from_dataset(ds, **small_act_overrides(**kw))
    policy = ACTPolicy(cfg, ds.stats, rngs=nnx.Rngs(seed, noise=seed + 1, dropout=seed + 2))
    return ds, cfg, policy, make_optimizer(policy)


def test_train_checkpoint_and_restore(state_dataset_root, tmp_path):
    ds, cfg, policy, opt = _setup(state_dataset_root, optimizer_lr=1e-3)
    loader = DataLoader(ds, 8, num_workers=0)
    out = tmp_path / "ckpt"
    hist = train(policy, opt, loader.forever(), TrainConfig(steps=20, log_every=10, save_every=10, output_dir=str(out)),
                 policy_config=cfg, log_fn=lambda *_: None)
    assert [h["step"] for h in hist] == [10, 20]
    assert Checkpointer(out).latest_step() == 20

    # Rebuild from config.json alone (no stats) and restore: identical predictions.
    cfg2 = load_config(out, ACTConfig)
    assert cfg2 == cfg
    fresh = ACTPolicy(cfg2, None, rngs=nnx.Rngs(123))
    step = Checkpointer(out).restore(fresh)
    assert step == 20
    obs = {k: next(iter(loader))[k] for k in policy.input_keys}
    policy.eval()
    fresh.eval()
    np.testing.assert_allclose(policy.predict_action_chunk(obs), fresh.predict_action_chunk(obs), rtol=1e-6, atol=1e-6)


def test_resume_continues_from_latest_step(state_dataset_root, tmp_path):
    out = str(tmp_path / "ckpt")
    ds, cfg, policy, opt = _setup(state_dataset_root)
    loader = DataLoader(ds, 8, num_workers=0)
    train(policy, opt, loader.forever(), TrainConfig(steps=5, log_every=5, save_every=5, output_dir=out),
          log_fn=lambda *_: None)
    _, _, policy2, opt2 = _setup(state_dataset_root, seed=7)
    hist = train(policy2, opt2, loader.forever(), TrainConfig(steps=8, log_every=1, save_every=100, output_dir=out),
                 log_fn=lambda *_: None)
    assert [h["step"] for h in hist] == [6, 7, 8]
    assert int(opt2.step[...]) == 8


def test_data_parallel_matches_single_device(state_dataset_root):
    assert jax.device_count() == 2, "conftest sets two host devices"
    ds, cfg, p1, o1 = _setup(state_dataset_root, use_vae=False, dropout=0.0)
    _, _, p2, o2 = _setup(state_dataset_root, use_vae=False, dropout=0.0)
    batches = list(DataLoader(ds, 8, num_workers=0, shuffle=False))[:3]
    h1 = train(p1, o1, iter(batches), TrainConfig(steps=3, log_every=1), log_fn=lambda *_: None)
    h2 = train(p2, o2, iter(batches), TrainConfig(steps=3, log_every=1), mesh=make_mesh(), log_fn=lambda *_: None)
    for a, b in zip(h1, h2):
        np.testing.assert_allclose(a["loss"], b["loss"], rtol=1e-4)
    assert len(p2.model.action_head.kernel[...].sharding.device_set) == 2
