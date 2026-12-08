"""Video frame decoding for robot datasets.

Camera streams are stored as MP4 (AV1 or H.264). Frames are addressed by
timestamp in seconds. We decode with PyAV, which is an optional dependency
(``pip install jaxrobot[video]``).
"""

from __future__ import annotations

import functools
from typing import Sequence

import numpy as np


def _require_av():
    try:
        import av  # noqa: F401
    except ImportError as e:  # pragma: no cover - exercised only without av
        raise ImportError(
            "Decoding video features needs PyAV: pip install 'jaxrobot[video]'"
        ) from e
    import av

    return av


@functools.lru_cache(maxsize=64)
def _frame_index(path: str) -> np.ndarray:
    """Returns the sorted presentation timestamps (seconds) of every frame."""
    av = _require_av()
    with av.open(path) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        pts = [p.pts for p in container.demux(stream) if p.pts is not None]
    return np.sort(np.asarray(pts, dtype=np.float64) * tb)


def decode_video_frames(
    path: str,
    timestamps: Sequence[float],
    tolerance_s: float = 1e-4,
) -> np.ndarray:
    """Decodes the frames closest to ``timestamps`` from the video at ``path``.

    Returns uint8 frames with shape ``(len(timestamps), H, W, 3)``. Raises if a
    requested timestamp is further than ``tolerance_s`` plus half a frame from
    any frame in the file, so camera/state sync errors surface early.
    """
    av = _require_av()
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if timestamps.size == 0:
        raise ValueError("timestamps must be non-empty")
    all_ts = _frame_index(path)
    if all_ts.size == 0:
        raise ValueError(f"no frames in {path}")
    frame_dt = float(np.median(np.diff(all_ts))) if all_ts.size > 1 else 0.0
    nearest = np.abs(all_ts[None, :] - timestamps[:, None]).argmin(axis=1)
    err = np.abs(all_ts[nearest] - timestamps)
    if np.any(err > tolerance_s + frame_dt / 2):
        raise ValueError(
            f"requested timestamps {timestamps[err > tolerance_s + frame_dt / 2]} "
            f"are not within tolerance of any frame in {path}"
        )
    wanted = {float(all_ts[i]): None for i in nearest}

    first, last = min(wanted), max(wanted)
    with av.open(path) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        container.seek(int(first / tb), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            ts = frame.pts * tb
            key = _match(wanted, ts)
            if key is not None and wanted[key] is None:
                wanted[key] = frame.to_ndarray(format="rgb24")
            if ts >= last - 1e-9 and all(v is not None for v in wanted.values()):
                break
    missing = [k for k, v in wanted.items() if v is None]
    if missing:
        raise ValueError(f"failed to decode frames at {missing} from {path}")
    return np.stack([wanted[float(all_ts[i])] for i in nearest])


def _match(wanted: dict, ts: float, eps: float = 1e-6):
    for k in wanted:
        if abs(k - ts) < eps:
            return k
    return None


def encode_video(
    path: str, frames: np.ndarray, fps: int, codec: str = "libx264", crf: int = 0, gop: int = 1
) -> None:
    """Writes uint8 ``frames`` (N, H, W, 3) to an MP4.

    Defaults (lossless, every frame a keyframe) suit test fixtures; pass e.g.
    ``crf=23, gop=50`` for small files meant for viewing.
    """
    av = _require_av()
    frames = np.asarray(frames, dtype=np.uint8)
    with av.open(path, mode="w") as container:
        stream = container.add_stream(codec, rate=fps)
        stream.width = frames.shape[2]
        stream.height = frames.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": str(gop), "crf": str(crf)} if codec == "libx264" else {}
        for img in frames:
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def decode_video_range(path: str, start_s: float, num_frames: int, fps: float) -> np.ndarray:
    """Decodes ``num_frames`` consecutive frames starting at ``start_s`` seconds.

    One seek plus sequential decoding, much faster than per-timestamp lookups
    when a whole episode is needed (e.g. to cache it in memory).
    """
    av = _require_av()
    half = 0.5 / fps
    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        container.seek(int(max(0.0, start_s) / tb), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None or frame.pts * tb < start_s - half:
                continue
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == num_frames:
                break
    if len(frames) != num_frames:
        raise ValueError(f"expected {num_frames} frames from {start_s}s in {path}, decoded {len(frames)}")
    return np.stack(frames)
