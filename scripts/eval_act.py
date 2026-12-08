"""Roll out a trained ACT checkpoint in the ALOHA simulator.

    pip install gymnasium gym-aloha
    MUJOCO_GL=glfw python scripts/eval_act.py   # glfw on macOS, egl on headless Linux --checkpoint outputs/act --task AlohaInsertion-v0 \
        --n-episodes 1 --video-dir outputs/act/videos

Prints per-episode success and return, writes the first episodes as MP4.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flax import nnx

from jaxrobot.data.video import encode_video
from jaxrobot.envs import aloha_obs_adapter, evaluate_gym
from jaxrobot.policies import ACTConfig, ACTPolicy
from jaxrobot.robots import PolicyRunner
from jaxrobot.train import Checkpointer, load_config


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="training output dir (holds config.json and steps)")
    p.add_argument("--step", type=int, default=None, help="checkpoint step (default: latest)")
    p.add_argument("--task", default="AlohaInsertion-v0", help="gym_aloha task, e.g. AlohaTransferCube-v0")
    p.add_argument("--n-episodes", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--n-action-steps", type=int, default=None)
    p.add_argument("--video-dir", default=None)
    p.add_argument("--record-episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import gym_aloha  # noqa: F401  (registers the envs)
    import gymnasium as gym

    cfg = load_config(args.checkpoint, ACTConfig)
    policy = ACTPolicy(cfg, rngs=nnx.Rngs(0))
    ckpt = Checkpointer(args.checkpoint)
    step = ckpt.restore(policy, step=args.step)
    ckpt.close()
    print(f"restored step {step} from {args.checkpoint}")

    runner = PolicyRunner(policy, n_action_steps=args.n_action_steps)
    camera = cfg.camera_keys[0]
    result = evaluate_gym(
        runner,
        lambda: gym.make(f"gym_aloha/{args.task}", obs_type="pixels_agent_pos"),
        n_episodes=args.n_episodes,
        obs_adapter=lambda o: aloha_obs_adapter(o, camera_key=camera, image_size=cfg.image_size),
        max_steps=args.max_steps,
        seed=args.seed,
        record_episodes=args.record_episodes if args.video_dir else 0,
    )
    if args.video_dir:
        out = Path(args.video_dir)
        out.mkdir(parents=True, exist_ok=True)
        for i, frames in enumerate(result["videos"]):
            path = out / f"{args.task}_ep{i}.mp4"
            encode_video(str(path), frames, fps=50, crf=23, gop=50)
            print(f"wrote {path} ({len(frames)} frames)")
    summary = {k: v for k, v in result.items() if k != "videos"}
    summary.update(task=args.task, checkpoint_step=step)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
