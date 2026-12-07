"""A small numpy batch loader with thread-pool prefetch.

JAX consumes numpy batches; per-item work here is parquet lookups and video
decoding, which release the GIL, so threads are enough. For multi-host input
pipelines, wrap the dataset with Grain instead:

    import grain
    ds = grain.MapDataset.source(dataset).shuffle(seed=0).batch(64)
"""

from __future__ import annotations

import concurrent.futures as cf
from typing import Iterator, Mapping

import numpy as np


def collate(items: list[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.stack([np.asarray(it[k]) for it in items]) for k in items[0]}


class DataLoader:
    """Yields collated numpy batches from any ``__len__``/``__getitem__`` dataset.

    Args:
      dataset: map-style dataset returning dicts of arrays.
      batch_size: items per batch.
      shuffle: reshuffle every epoch.
      drop_last: drop the final short batch (keeps shapes static for ``jit``).
      num_workers: threads used to load items; 0 loads inline.
      prefetch: batches to load ahead.
      seed: shuffle seed.
      shard_index, num_shards: for multi-host training, each host reads a
        disjoint slice of every epoch's permutation.
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = True,
        num_workers: int = 4,
        prefetch: int = 2,
        seed: int = 0,
        shard_index: int = 0,
        num_shards: int = 1,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.num_workers = num_workers
        self.prefetch = max(1, prefetch)
        self.rng = np.random.default_rng(seed)
        self.shard_index = shard_index
        self.num_shards = num_shards

    def _batches(self) -> list[np.ndarray]:
        idx = np.arange(len(self.dataset))
        if self.shuffle:
            idx = self.rng.permutation(idx)
        idx = idx[self.shard_index :: self.num_shards]
        n = len(idx) // self.batch_size if self.drop_last else -(-len(idx) // self.batch_size)
        return [idx[i * self.batch_size : (i + 1) * self.batch_size] for i in range(n)]

    def __len__(self) -> int:
        n = len(self.dataset) // self.num_shards
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        batches = self._batches()
        if self.num_workers == 0:
            for b in batches:
                yield collate([self.dataset[int(i)] for i in b])
            return
        with cf.ThreadPoolExecutor(self.num_workers) as pool:
            load = lambda b: collate(list(pool.map(lambda i: self.dataset[int(i)], b)))
            futures: list[cf.Future] = []
            outer = cf.ThreadPoolExecutor(1)
            try:
                for b in batches:
                    futures.append(outer.submit(load, b))
                    if len(futures) > self.prefetch:
                        yield futures.pop(0).result()
                for f in futures:
                    yield f.result()
            finally:
                for f in futures:
                    f.cancel()
                outer.shutdown(wait=True, cancel_futures=True)

    def forever(self) -> Iterator[dict[str, np.ndarray]]:
        """Cycles over epochs indefinitely (training loops count steps, not epochs)."""
        while True:
            yield from self
