"""Reader for Hugging Face robot datasets stored as parquet + video.

Supports ``codebase_version`` v2.0, v2.1 and v3.0 of the layout. A dataset
directory looks like::

    meta/info.json            # fps, features, path templates
    meta/stats.json           # per-feature mean/std/min/max (v2.0, v3.0)
    meta/episodes_stats.jsonl # per-episode stats (v2.1)
    meta/episodes/...parquet  # per-episode metadata, incl. video offsets (v3.0)
    data/**/*.parquet         # one row per frame
    videos/**/*.mp4           # camera streams (dtype "video")

This module loads the tabular part into numpy once, and decodes video frames
on demand. Items are plain dicts of numpy arrays, so the dataset can feed a
simple numpy loader, ``grain.MapDataset.source(dataset)``, or anything else
that takes ``__len__`` and ``__getitem__``.
"""

from __future__ import annotations

import io
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from jaxrobot.data import video as video_lib
from jaxrobot.data.transforms import resize_image

IMAGENET_STATS = {
    "mean": np.array([0.485, 0.456, 0.406], dtype=np.float32),
    "std": np.array([0.229, 0.224, 0.225], dtype=np.float32),
}
_STAT_KEYS = ("mean", "std", "min", "max")
_META_COLUMNS = ("timestamp", "frame_index", "episode_index", "index", "task_index")


@dataclass(frozen=True)
class Feature:
    name: str
    dtype: str
    shape: tuple[int, ...]

    @property
    def is_visual(self) -> bool:
        return self.dtype in ("video", "image")


def _to_numpy(column: pa.ChunkedArray | pa.Array, shape: tuple[int, ...]) -> np.ndarray:
    """Converts a (possibly nested fixed/variable) list column to a dense array."""
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    n = len(arr)
    while pa.types.is_list(arr.type) or pa.types.is_fixed_size_list(arr.type) or pa.types.is_large_list(arr.type):
        arr = arr.flatten()
    out = arr.to_numpy(zero_copy_only=False)
    if out.dtype == np.float64:
        out = out.astype(np.float32)
    if out.size == n and tuple(shape) in ((), (1,)):
        return out.reshape(n)  # scalar column (e.g. next.reward)
    return out.reshape((n,) + tuple(shape))


def _decode_image(cell) -> np.ndarray:
    """Decodes an "image" cell ({"bytes": ..., "path": ...}) to uint8 HWC."""
    from PIL import Image

    if isinstance(cell, dict):
        data = cell.get("bytes")
        if data is None:
            return np.asarray(Image.open(cell["path"]).convert("RGB"))
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return np.asarray(cell, dtype=np.uint8)


class RobotDataset:
    """Random-access frames from a robot dataset on local disk.

    Args:
      root: dataset directory. With ``repo_id`` and ``download=True`` it is
        filled from the Hugging Face Hub when missing.
      repo_id: Hugging Face Hub dataset id, ``"<org>/<name>"``.
      delta_timestamps: optional ``{feature: [seconds, ...]}``. Each item then
        returns that feature at every offset, stacked on a new leading axis,
        plus a boolean ``"<feature>_is_pad"`` marking offsets that fell outside
        the episode (the value there is clamped to the episode edge). This is
        how ACT gets its action chunk: ``{"action": [i / fps for i in range(100)]}``.
      episodes: optional subset of episode indices to expose.
      image_transform: optional callable applied to each float32 HWC image.
      tolerance_s: allowed timestamp error when decoding video frames.
      image_size: optional ``(height, width)`` to resize camera frames to.
      cache_video: decode each episode's video once (sequentially) and keep
        the frames in memory as uint8, at ``image_size`` if given. Much faster
        training when the decoded dataset fits in RAM.
    """

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        repo_id: str | None = None,
        download: bool = False,
        revision: str | None = None,
        delta_timestamps: Mapping[str, Sequence[float]] | None = None,
        episodes: Sequence[int] | None = None,
        image_transform: Callable[[np.ndarray], np.ndarray] | None = None,
        tolerance_s: float = 1e-4,
        image_size: tuple[int, int] | None = None,
        cache_video: bool = False,
    ):
        self.root = Path(root)
        self.repo_id = repo_id
        if not (self.root / "meta" / "info.json").exists():
            if not (download and repo_id):
                raise FileNotFoundError(
                    f"{self.root}/meta/info.json not found; pass repo_id=... and download=True to fetch it"
                )
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id, repo_type="dataset", local_dir=str(self.root), revision=revision)

        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.version = str(self.info.get("codebase_version", "v2.0"))
        self.fps = int(self.info["fps"])
        self.features: dict[str, Feature] = {
            name: Feature(name, spec["dtype"], tuple(spec.get("shape") or ()))
            for name, spec in self.info["features"].items()
        }
        self.image_transform = image_transform
        self.tolerance_s = tolerance_s
        self.image_size = tuple(image_size) if image_size else None
        self.cache_video = cache_video
        self._frame_cache: dict[tuple[int, str], np.ndarray] = {}
        self._cache_lock = threading.Lock()

        self._load_tables()
        self._load_episode_meta()
        if episodes is not None:
            self._select_episodes(episodes)
        self.stats = self._load_stats()

        self.delta_indices: dict[str, np.ndarray] = {}
        for key, deltas in (delta_timestamps or {}).items():
            if key not in self.features:
                raise KeyError(f"delta_timestamps key {key!r} is not a feature: {list(self.features)}")
            idx = np.round(np.asarray(deltas, dtype=np.float64) * self.fps).astype(np.int64)
            if not np.allclose(idx / self.fps, deltas, atol=self.tolerance_s):
                raise ValueError(f"delta_timestamps[{key!r}] are not multiples of 1/fps={1 / self.fps}")
            self.delta_indices[key] = idx

    # ------------------------------------------------------------------ loading

    def _load_tables(self) -> None:
        files = sorted((self.root / "data").rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files under {self.root / 'data'}")
        table = pa.concat_tables([pq.read_table(f) for f in files], promote_options="default")
        order = np.argsort(table.column("index").to_numpy(), kind="stable")
        table = table.take(pa.array(order))

        self.columns: dict[str, np.ndarray] = {}
        self._images: dict[str, list] = {}
        for name, feat in self.features.items():
            if name not in table.column_names:
                continue  # video features live in videos/
            if feat.dtype == "image":
                self._images[name] = table.column(name).to_pylist()
            elif feat.dtype == "string":
                continue
            else:
                self.columns[name] = _to_numpy(table.column(name), feat.shape)
        for name in _META_COLUMNS:
            if name in table.column_names and name not in self.columns:
                self.columns[name] = table.column(name).to_numpy()
        self.columns["timestamp"] = self.columns["timestamp"].astype(np.float64)
        self._frames = np.arange(len(self.columns["index"]))

        ep = self.columns["episode_index"]
        change = np.flatnonzero(np.diff(ep)) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(ep)]])
        self._ep_bounds = {int(ep[s]): (int(s), int(e)) for s, e in zip(starts, ends)}
        self._row_from = np.empty(len(ep), dtype=np.int64)
        self._row_to = np.empty(len(ep), dtype=np.int64)
        for s, e in zip(starts, ends):
            self._row_from[s:e] = s
            self._row_to[s:e] = e

    def _load_episode_meta(self) -> None:
        """Per-episode video file locations (v3.0 packs many episodes per file)."""
        self._video_loc: dict[tuple[int, str], tuple[str, float]] = {}
        video_keys = self.video_keys
        if not video_keys:
            return
        template = self.info["video_path"]
        if self.version.startswith("v3"):
            files = sorted((self.root / "meta" / "episodes").rglob("*.parquet"))
            eps = pa.concat_tables([pq.read_table(f) for f in files]).to_pylist()
            for row in eps:
                for key in video_keys:
                    path = template.format(
                        video_key=key,
                        chunk_index=row[f"videos/{key}/chunk_index"],
                        file_index=row[f"videos/{key}/file_index"],
                    )
                    self._video_loc[(int(row["episode_index"]), key)] = (
                        str(self.root / path),
                        float(row[f"videos/{key}/from_timestamp"]),
                    )
        else:
            chunks_size = int(self.info.get("chunks_size", 1000))
            for ep in self._ep_bounds:
                for key in video_keys:
                    path = template.format(
                        episode_chunk=ep // chunks_size, video_key=key, episode_index=ep
                    )
                    self._video_loc[(ep, key)] = (str(self.root / path), 0.0)

    def _select_episodes(self, episodes: Sequence[int]) -> None:
        missing = set(episodes) - set(self._ep_bounds)
        if missing:
            raise KeyError(f"episodes not in dataset: {sorted(missing)}")
        self._frames = np.concatenate(
            [np.arange(*self._ep_bounds[e]) for e in sorted(set(episodes))]
        )

    def _load_stats(self) -> dict[str, dict[str, np.ndarray]]:
        stats: dict[str, dict[str, np.ndarray]] = {}
        meta = self.root / "meta"
        if (meta / "stats.json").exists():
            raw = json.loads((meta / "stats.json").read_text())
            # Keep the per-feature moments; other keys (e.g. "count", quantiles) are not used here.
            stats = {
                k: {s: np.asarray(v, dtype=np.float32) for s, v in d.items() if s in _STAT_KEYS}
                for k, d in raw.items()
                if isinstance(d, dict)
            }
        elif (meta / "episodes_stats.jsonl").exists():
            per_ep = [json.loads(l) for l in (meta / "episodes_stats.jsonl").read_text().splitlines() if l.strip()]
            stats = _aggregate_stats([e["stats"] for e in per_ep])
        # Fill anything missing from the loaded data (numeric) or ImageNet (visual).
        for name, feat in self.features.items():
            if name in stats and "mean" in stats[name] and "std" in stats[name]:
                continue
            if feat.is_visual:
                stats[name] = {k: v.reshape(3, 1, 1) for k, v in IMAGENET_STATS.items()}
            elif name in self.columns and self.columns[name].dtype.kind == "f":
                x = self.columns[name].reshape(len(self.columns[name]), -1)
                stats[name] = {
                    "mean": x.mean(0), "std": x.std(0), "min": x.min(0), "max": x.max(0)
                }
        return stats

    # --------------------------------------------------------------- properties

    @property
    def video_keys(self) -> list[str]:
        return [k for k, f in self.features.items() if f.dtype == "video"]

    @property
    def camera_keys(self) -> list[str]:
        return [k for k, f in self.features.items() if f.is_visual]

    @property
    def episode_indices(self) -> list[int]:
        eps = np.unique(self.columns["episode_index"][self._frames])
        return [int(e) for e in eps]

    @property
    def num_episodes(self) -> int:
        return len(self.episode_indices)

    def __len__(self) -> int:
        return len(self._frames)

    # ------------------------------------------------------------------ access

    def _query_rows(self, row: int, key: str) -> tuple[np.ndarray, np.ndarray]:
        deltas = self.delta_indices.get(key)
        if deltas is None:
            return np.array([row]), np.array([False])
        target = row + deltas
        lo, hi = self._row_from[row], self._row_to[row]
        pad = (target < lo) | (target >= hi)
        return np.clip(target, lo, hi - 1), pad

    def _episode_frames(self, ep: int, key: str) -> np.ndarray:
        """All frames of one episode's video, decoded once and cached."""
        cached = self._frame_cache.get((ep, key))
        if cached is not None:
            return cached
        with self._cache_lock:
            if (ep, key) not in self._frame_cache:
                lo, hi = self._ep_bounds[ep]
                path, offset = self._video_loc[(ep, key)]
                start = float(self.columns["timestamp"][lo]) + offset
                frames = video_lib.decode_video_range(path, start, hi - lo, self.fps)
                self._frame_cache[(ep, key)] = resize_image(frames, self.image_size)
            return self._frame_cache[(ep, key)]

    def preload_video(self) -> None:
        """Decodes every episode into the in-memory cache up front."""
        for ep in self.episode_indices:
            for key in self.video_keys:
                self._episode_frames(ep, key)

    def _visual(self, key: str, rows: np.ndarray) -> np.ndarray:
        if key in self._images:
            frames = np.stack([_decode_image(self._images[key][r]) for r in rows])
            frames = resize_image(frames, self.image_size)
        elif self.cache_video:
            ep = int(self.columns["episode_index"][rows[0]])
            frames = self._episode_frames(ep, key)[rows - self._ep_bounds[ep][0]]
        else:
            ep = int(self.columns["episode_index"][rows[0]])
            path, offset = self._video_loc[(ep, key)]
            ts = self.columns["timestamp"][rows] + offset
            frames = resize_image(video_lib.decode_video_frames(path, ts, self.tolerance_s), self.image_size)
        imgs = frames.astype(np.float32) / 255.0
        if self.image_transform is not None:
            imgs = np.stack([self.image_transform(im) for im in imgs])
        return imgs

    def __getitem__(self, i: int) -> dict[str, np.ndarray]:
        row = int(self._frames[i])
        item: dict[str, np.ndarray] = {}
        for name in self.features:
            if name not in self.columns and name not in self.camera_keys:
                continue
            rows, pad = self._query_rows(row, name)
            if name in self.camera_keys:
                value = self._visual(name, rows)
            else:
                value = self.columns[name][rows]
            if name in self.delta_indices:
                item[name] = value
                item[f"{name}_is_pad"] = pad
            else:
                item[name] = value[0]
        return item


def _aggregate_stats(per_episode: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    """Pools per-episode mean/std/min/max (v2.1 episodes_stats.jsonl)."""
    out: dict[str, dict[str, np.ndarray]] = {}
    keys = set().union(*[s.keys() for s in per_episode])
    for k in keys:
        eps = [s[k] for s in per_episode if k in s and "mean" in s[k]]
        if not eps:
            continue
        counts = np.array([float(np.asarray(e.get("count", [1])).reshape(-1)[0]) for e in eps])
        means = np.stack([np.asarray(e["mean"], np.float64) for e in eps])
        stds = np.stack([np.asarray(e["std"], np.float64) for e in eps])
        w = (counts / counts.sum()).reshape((-1,) + (1,) * (means.ndim - 1))
        mean = (w * means).sum(0)
        var = (w * (stds**2 + (means - mean) ** 2)).sum(0)
        out[k] = {
            "mean": mean.astype(np.float32),
            "std": np.sqrt(var).astype(np.float32),
            "min": np.stack([np.asarray(e["min"]) for e in eps]).min(0).astype(np.float32),
            "max": np.stack([np.asarray(e["max"]) for e in eps]).max(0).astype(np.float32),
        }
    return out
