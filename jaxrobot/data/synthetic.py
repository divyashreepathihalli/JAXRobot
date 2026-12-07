"""Writes small robot datasets to disk in the Hub parquet + video layout.

Used by the tests and for smoke-testing training without downloading data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

V2_DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
V2_VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
V3_DATA = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
V3_VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def _fixed_list(x: np.ndarray) -> pa.Array:
    flat = pa.array(x.reshape(-1).astype(np.float32))
    return pa.FixedSizeListArray.from_arrays(flat, x.shape[1])


def make_synthetic_dataset(
    root: str | Path,
    *,
    num_episodes: int = 4,
    episode_length: int = 50,
    state_dim: int = 6,
    action_dim: int = 6,
    camera_keys: Sequence[str] = (),
    image_shape: tuple[int, int] = (32, 32),
    fps: int = 50,
    version: str = "v2.1",
    seed: int = 0,
) -> Path:
    """Creates a dataset whose actions are a smooth function of the state.

    The state follows a random walk and ``action = tanh(state @ W)``, so a
    policy can fit it and tests can check that loss goes down. Cameras, if
    any, are written as MP4 video features whose brightness tracks the state.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(state_dim, action_dim)).astype(np.float32) / np.sqrt(state_dim)
    v3 = version.startswith("v3")

    features = {
        "observation.state": {"dtype": "float32", "shape": [state_dim], "names": None},
        "action": {"dtype": "float32", "shape": [action_dim], "names": None},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for key in camera_keys:
        features[key] = {
            "dtype": "video",
            "shape": [image_shape[0], image_shape[1], 3],
            "names": ["height", "width", "channels"],
        }

    tables, episodes_meta, all_state, all_action = [], [], [], []
    videos: dict[str, list[np.ndarray]] = {k: [] for k in camera_keys}
    index = 0
    for ep in range(num_episodes):
        T = episode_length
        state = np.cumsum(rng.normal(scale=0.1, size=(T, state_dim)), axis=0).astype(np.float32)
        action = np.tanh(state @ W).astype(np.float32)
        all_state.append(state)
        all_action.append(action)
        table = pa.table(
            {
                "observation.state": _fixed_list(state),
                "action": _fixed_list(action),
                "timestamp": pa.array(np.arange(T, dtype=np.float32) / fps),
                "frame_index": pa.array(np.arange(T, dtype=np.int64)),
                "episode_index": pa.array(np.full(T, ep, dtype=np.int64)),
                "index": pa.array(np.arange(index, index + T, dtype=np.int64)),
                "task_index": pa.array(np.zeros(T, dtype=np.int64)),
            }
        )
        tables.append(table)
        for key in camera_keys:
            level = (np.clip(0.5 + 0.3 * state[:, 0], 0, 1) * 255).astype(np.uint8)
            frames = np.broadcast_to(level[:, None, None, None], (T, *image_shape, 3)).copy()
            videos[key].append(frames)
        meta = {
            "episode_index": ep,
            "tasks": ["synthetic"],
            "length": T,
            "dataset_from_index": index,
            "dataset_to_index": index + T,
            "data/chunk_index": 0,
            "data/file_index": 0,
        }
        for key in camera_keys:
            meta.update(
                {
                    f"videos/{key}/chunk_index": 0,
                    f"videos/{key}/file_index": 0,
                    f"videos/{key}/from_timestamp": float(ep * T) / fps,
                    f"videos/{key}/to_timestamp": float((ep + 1) * T) / fps,
                }
            )
        episodes_meta.append(meta)
        index += T

    if v3:
        path = root / V3_DATA.format(chunk_index=0, file_index=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(tables), path)
        mpath = root / "meta/episodes/chunk-000/file-000.parquet"
        mpath.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(episodes_meta), mpath)
    else:
        for ep, t in enumerate(tables):
            path = root / V2_DATA.format(episode_chunk=0, episode_index=ep)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(t, path)
        (root / "meta").mkdir(parents=True, exist_ok=True)
        with open(root / "meta/episodes.jsonl", "w") as f:
            for m in episodes_meta:
                f.write(json.dumps({"episode_index": m["episode_index"], "tasks": m["tasks"], "length": m["length"]}) + "\n")

    if camera_keys:
        from jaxrobot.data.video import encode_video

        for key in camera_keys:
            if v3:
                path = root / V3_VIDEO.format(video_key=key, chunk_index=0, file_index=0)
                path.parent.mkdir(parents=True, exist_ok=True)
                encode_video(str(path), np.concatenate(videos[key]), fps)
            else:
                for ep, frames in enumerate(videos[key]):
                    path = root / V2_VIDEO.format(episode_chunk=0, video_key=key, episode_index=ep)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    encode_video(str(path), frames, fps)

    (root / "meta").mkdir(parents=True, exist_ok=True)
    info = {
        "codebase_version": version,
        "robot_type": "synthetic",
        "total_episodes": num_episodes,
        "total_frames": index,
        "total_tasks": 1,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{num_episodes}"},
        "data_path": V3_DATA if v3 else V2_DATA,
        "video_path": (V3_VIDEO if v3 else V2_VIDEO) if camera_keys else None,
        "features": features,
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2))
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "synthetic"}) + "\n")

    s, a = np.concatenate(all_state), np.concatenate(all_action)
    stats = {
        k: {"mean": v.mean(0).tolist(), "std": v.std(0).tolist(), "min": v.min(0).tolist(), "max": v.max(0).tolist()}
        for k, v in (("observation.state", s), ("action", a))
    }
    (root / "meta/stats.json").write_text(json.dumps(stats))
    return root
