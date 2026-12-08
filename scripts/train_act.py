"""Train ACT on a Hugging Face robot dataset (parquet + video).

    python scripts/train_act.py \
        --repo-id <org>/<dataset> \
        --output-dir outputs/act

Smoke test on a generated dataset (no download, runs on CPU in a minute):

    python scripts/train_act.py --synthetic --steps 200 --small
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import jax
from flax import nnx

from jaxrobot.data import DataLoader, RobotDataset, make_synthetic_dataset
from jaxrobot.policies import ACTConfig, ACTPolicy, make_optimizer
from jaxrobot.train import TrainConfig, make_mesh, train


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-id", default=None, help="Hugging Face Hub dataset id, <org>/<name>")
    p.add_argument("--root", default=None, help="local dataset dir (downloaded here if missing)")
    p.add_argument("--synthetic", action="store_true", help="train on a generated dataset")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--n-action-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lr-backbone", type=float, default=None, help="defaults to --lr")
    p.add_argument("--dim-model", type=int, default=512)
    p.add_argument("--dim-feedforward", type=int, default=3200)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--kl-weight", type=float, default=10.0)
    p.add_argument("--image-size", type=int, nargs=2, default=None, metavar=("H", "W"),
                   help="resize camera frames, e.g. 120 160 (4x smaller than 480x640)")
    p.add_argument("--cache-video", action="store_true",
                   help="decode all video into RAM once (uint8, at --image-size)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--small", action="store_true", help="tiny model for smoke tests")
    p.add_argument(
        "--pretrained-backbone", action="store_true",
        help="load ImageNet ResNet weights from torchvision (needs torch + torchvision)",
    )
    p.add_argument("--data-parallel", action="store_true", help="shard batches over all devices")
    args = p.parse_args(argv)

    if args.synthetic:
        root = Path(args.root or tempfile.mkdtemp(prefix="jaxrobot_synth_"))
        if not (root / "meta/info.json").exists():
            make_synthetic_dataset(
                root, num_episodes=10, episode_length=60, camera_keys=["observation.images.top"], image_shape=(64, 64)
            )
        repo_id = None
    else:
        if not (args.repo_id or args.root):
            p.error("pass --repo-id or --root (or --synthetic)")
        root = Path(args.root or Path("data") / args.repo_id.split("/")[-1])
        repo_id = args.repo_id

    probe = RobotDataset(root, repo_id=repo_id, download=True)
    fps = probe.fps
    dataset = RobotDataset(
        root,
        delta_timestamps={"action": [i / fps for i in range(args.chunk_size)]},
        image_size=args.image_size,
        cache_video=args.cache_video,
    )
    if args.cache_video and dataset.video_keys:
        import time

        t = time.perf_counter()
        dataset.preload_video()
        n_bytes = sum(v.nbytes for v in dataset._frame_cache.values())
        print(f"cached video: {n_bytes / 2**30:.2f} GiB in {time.perf_counter() - t:.0f}s")
    print(f"dataset: {root} ({dataset.num_episodes} episodes, {len(dataset)} frames, {fps} fps)")
    print(f"cameras: {dataset.camera_keys}")

    overrides = dict(
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps or args.chunk_size,
        optimizer_lr=args.lr,
        optimizer_lr_backbone=args.lr_backbone if args.lr_backbone is not None else args.lr,
        dim_model=args.dim_model,
        dim_feedforward=args.dim_feedforward,
        n_heads=args.n_heads,
        kl_weight=args.kl_weight,
    )
    if args.small:
        overrides.update(dim_model=64, n_heads=4, dim_feedforward=256, n_encoder_layers=2, n_vae_encoder_layers=2)
    cfg = ACTConfig.from_dataset(dataset, **overrides)
    policy = ACTPolicy(cfg, dataset.stats, rngs=nnx.Rngs(args.seed, noise=args.seed + 1, dropout=args.seed + 2))
    if args.pretrained_backbone and cfg.camera_keys:
        import torchvision

        from jaxrobot.policies import load_torchvision_weights

        tv = getattr(torchvision.models, cfg.vision_backbone)(weights="IMAGENET1K_V1")
        load_torchvision_weights(policy.model.backbone, {k: v.numpy() for k, v in tv.state_dict().items()})
        print(f"loaded ImageNet {cfg.vision_backbone} weights")
    optimizer = make_optimizer(policy)
    n_params = sum(x.size for x in jax.tree.leaves(nnx.state(policy, nnx.Param)))
    print(f"ACT: {n_params / 1e6:.1f}M parameters on {jax.device_count()} {jax.devices()[0].platform} device(s)")

    loader = DataLoader(
        dataset, args.batch_size, num_workers=args.num_workers, seed=args.seed,
        shard_index=jax.process_index(), num_shards=jax.process_count(),
    )
    history = train(
        policy,
        optimizer,
        loader.forever(),
        TrainConfig(
            steps=args.steps, log_every=args.log_every, save_every=args.save_every,
            output_dir=args.output_dir,
        ),
        mesh=make_mesh() if args.data_parallel else None,
        policy_config=cfg,
    )
    if args.output_dir:
        (Path(args.output_dir) / "history.json").write_text(json.dumps(history, indent=1))
    return history


if __name__ == "__main__":
    main()
