# jaxrobot

[![PyPI](https://img.shields.io/pypi/v/jaxrobot)](https://pypi.org/project/jaxrobot/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/divyashreepathihalli/JAXRobot/blob/main/notebooks/quickstart.ipynb)

Robot learning in JAX: read robot datasets from the Hugging Face Hub as they are
(parquet + video), train policies written in Flax NNX with Optax, checkpoint with
Orbax, and scale the same jitted train step from one CPU to a TPU slice.

> Status: first milestone. The dataset reader and ACT are implemented and tested
> end to end on generated data in the same format. Training on ALOHA sim data and
> measuring success rates is the next step (see [Roadmap](#roadmap)).

## Layout

| Layer | Module | What's there |
|---|---|---|
| Data | `jaxrobot.data` | `RobotDataset` for Hub robot datasets, layout v2.0, v2.1 and v3.0 (parquet + MP4), `delta_timestamps` action chunks with padding masks, stats, a threaded numpy `DataLoader`, a synthetic dataset writer |
| Policies | `jaxrobot.policies` | ACT (CVAE + transformer, ResNet-18 backbone with frozen BN) in Flax NNX, normalization stored in the model, torchvision weight import |
| Training | `jaxrobot.train` | `nnx.jit` train step, data-parallel sharding over a `"data"` mesh axis, Orbax checkpoints with resume |
| Sim / eval | `jaxrobot.envs` | Gymnasium evaluation (e.g. `gym_aloha`), and `jax_rollout` for pure-JAX envs (MJX, Brax) with `vmap` + `lax.scan` |
| Hardware | `jaxrobot.robots` | `PolicyRunner` (jitted inference + action queue) and a fixed-rate control loop over a small `Robot` protocol |

## Install

```bash
pip install "jaxrobot[video,hub]"  # core + PyAV video decoding + Hub download
# or, from a clone: pip install -e ".[video,hub]"
pip install -U "jax[cuda12]"        # or "jax[tpu]" on TPU VMs
```

## Quick start

The fastest way to try it is the [Colab quickstart](https://colab.research.google.com/github/divyashreepathihalli/JAXRobot/blob/main/notebooks/quickstart.ipynb): it installs from PyPI, loads the ALOHA insertion sim dataset, trains ACT for a few hundred steps on a free GPU, and plays the policy in the simulator with an inline video.

Smoke test without downloading anything (about a minute on CPU):

```bash
python scripts/train_act.py --synthetic --small --steps 200 --chunk-size 20 --lr 1e-4
```

Train ACT on a Hub dataset (defaults: 100k steps, batch 8, chunk 100):

```bash
python scripts/train_act.py \
  --repo-id <org>/<dataset> \
  --output-dir outputs/act \
  --pretrained-backbone      # ImageNet ResNet-18 weights via torchvision
```

Add `--data-parallel` to split each batch across all local devices. On a laptop CPU,
`--image-size 120 160 --cache-video` trains on 4x smaller frames decoded once into RAM.

Roll a checkpoint out in the ALOHA simulator and save a video:

```bash
pip install gymnasium gym-aloha
MUJOCO_GL=egl python scripts/eval_act.py   # use MUJOCO_GL=glfw on macOS --checkpoint outputs/act --task AlohaInsertion-v0 \
  --n-episodes 1 --video-dir outputs/act/videos
```

### In Python

```python
from flax import nnx
from jaxrobot.data import RobotDataset, DataLoader
from jaxrobot.policies import ACTConfig, ACTPolicy, make_optimizer
from jaxrobot.train import TrainConfig, train

root, repo = "data/my_dataset", "<org>/<dataset>"
fps = RobotDataset(root, repo_id=repo, download=True).fps
ds = RobotDataset(root, delta_timestamps={"action": [i / fps for i in range(100)]})

cfg = ACTConfig.from_dataset(ds)
policy = ACTPolicy(cfg, ds.stats, rngs=nnx.Rngs(0, noise=1, dropout=2))
optimizer = make_optimizer(policy)

train(policy, optimizer, DataLoader(ds, 8).forever(),
      TrainConfig(steps=100_000, output_dir="outputs/act"), policy_config=cfg)
```

Restore for inference and run in sim:

```python
import gymnasium as gym, gym_aloha  # noqa: F401
from jaxrobot.envs import evaluate_gym
from jaxrobot.robots import PolicyRunner
from jaxrobot.train import Checkpointer, load_config

cfg = load_config("outputs/act", ACTConfig)
policy = ACTPolicy(cfg, rngs=nnx.Rngs(0))          # stats come back from the checkpoint
Checkpointer("outputs/act").restore(policy)

make_env = lambda: gym.make("gym_aloha/AlohaInsertion-v0", obs_type="pixels_agent_pos")
print(evaluate_gym(PolicyRunner(policy), make_env, n_episodes=50)["success_rate"])
```

On a real robot, implement `get_observation()` and `send_action()` and call
`run_control_loop(robot, PolicyRunner(policy), fps=50)`.

## Design notes

- **Datasets stay in their Hub format.** Nothing is converted. Tabular columns load
  into numpy once; video frames decode on demand by timestamp (PyAV). Items are
  dicts of numpy arrays, so the dataset also works as a Grain source:
  `grain.MapDataset.source(ds)`.
- **Images are NHWC float32 in [0, 1]**, the layout XLA convolutions prefer.
- **Checkpoints are self-contained.** Normalization stats live in the policy as
  non-trainable variables, and `config.json` sits next to the Orbax steps, so a
  checkpoint loads without the dataset.
- **ACT defaults** follow the paper: `dim_model=512`, 4 encoder layers, 1 decoder
  layer, `kl_weight=10`, AdamW `lr=1e-5`, weight decay `1e-4`, a separate backbone
  learning rate, and grad clip 10.
- **Scaling** is plain data parallelism today: parameters are replicated and each
  batch is sharded over the `"data"` mesh axis; XLA inserts the gradient all-reduce.
  Multi-host runs shard the input per host with `DataLoader(shard_index=..., num_shards=...)`.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The suite generates v2.1 and v3.0 layout datasets (with MP4 video), and checks
frame decoding, chunk padding at episode edges, stats pooling, ACT training on a
fixed batch, backbone learning rate separation, checkpoint round trips and resume,
two-device data parallelism against single-device training, and the inference
runtimes. It runs on CPU with two simulated devices.

## Roadmap

1. Train ACT on the ALOHA sim insertion and transfer-cube datasets and report
   success rates.
2. Diffusion Policy, then a vision-language-action policy.
3. MJX versions of the ALOHA tasks for vectorized evaluation via `jax_rollout`.
4. Grain-based multi-host input pipeline and FSDP sharding for larger policies.
5. Pushing trained policies to the Hub.

## License

Apache License 2.0. See [LICENSE](https://github.com/divyashreepathihalli/jaxrobot/blob/main/LICENSE). Copyright 2026 Divyashree Sreepathihalli.
