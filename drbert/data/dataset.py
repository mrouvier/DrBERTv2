"""Packed, memory-mapped pre-training dataset and resumable distributed samplers.

Sequences are contiguous windows of ``max_seq_length - 2`` tokens taken from the token
stream written by ``drbert.preprocess`` (documents separated by [SEP], RoBERTa
FULL-SENTENCES style), wrapped as ``[CLS] ... [SEP]``. There is no padding.

The sample order is a pure function of (seed, global position in the stream): resuming
at optimizer step ``s`` simply restarts the stream at position ``s * global_batch_size``,
with no state to save, whatever the number of GPUs.
"""
from __future__ import annotations

import bisect
import glob
import json
from typing import Any, Iterator, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def _has_glob(path: str) -> bool:
    return any(c in path for c in "*?[")


def resolve_sources(entries: List[Any]) -> List[Tuple[str, int]]:
    """Turn config entries (prefix, glob or {path, repeat}) into (prefix, repeat) pairs."""
    sources: List[Tuple[str, int]] = []
    for entry in entries:
        if isinstance(entry, str):
            path, repeat = entry, 1
        elif isinstance(entry, dict):
            unknown = set(entry) - {"path", "repeat"}
            if unknown or "path" not in entry:
                raise ValueError(f"Invalid data entry {entry}: expected keys 'path' and optional 'repeat'")
            path, repeat = str(entry["path"]), int(entry.get("repeat", 1))
        else:
            raise ValueError(f"Invalid data entry {entry!r}")
        if repeat < 1:
            raise ValueError(f"{path}: repeat must be >= 1")
        if path.endswith((".bin", ".idx", ".json")):
            path = path.rsplit(".", 1)[0]
        prefixes = sorted(p[: -len(".json")] for p in glob.glob(path + ".json")) if _has_glob(path) else [path]
        if not prefixes:
            raise FileNotFoundError(f"No preprocessed data matches '{path}'")
        sources.extend((p, repeat) for p in prefixes)
    return sources


class TokenSource:
    """Lazily memory-mapped token file (safe to pickle into DataLoader workers)."""

    def __init__(self, prefix: str):
        try:
            with open(prefix + ".json", encoding="utf-8") as f:
                meta = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"{prefix}.json not found: run drbert.preprocess first") from None
        self.prefix = prefix
        self.dtype = np.dtype(meta["dtype"])
        self.num_tokens = int(meta["num_tokens"])
        self._array = None

    @property
    def array(self) -> np.ndarray:
        if self._array is None:
            self._array = np.memmap(self.prefix + ".bin", dtype=self.dtype, mode="r", shape=(self.num_tokens,))
        return self._array

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_array"] = None
        return state


def _splitmix(x: int) -> int:
    x = (x + _GOLDEN) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


class PackedDataset(Dataset):
    """Key space: ``key = epoch * len(self) + window``.

    With ``random_offset`` every epoch shifts all window boundaries by a pseudo-random
    offset, so that multi-epoch training does not always see the same cuts.
    """

    def __init__(self, entries, max_seq_length: int, cls_id: int, sep_id: int, random_offset: bool = True, seed: int = 0):
        if max_seq_length < 3:
            raise ValueError("max_seq_length must be >= 3")
        self.content = max_seq_length - 2
        self.cls_id = int(cls_id)
        self.sep_id = int(sep_id)
        self.random_offset = random_offset
        self.seed = int(seed)
        self.sources: List[TokenSource] = []
        self.windows: List[int] = []
        counts = []
        for prefix, repeat in resolve_sources(entries):
            src = TokenSource(prefix)
            n = src.num_tokens // self.content - (1 if random_offset else 0)
            if n <= 0:
                raise ValueError(f"{prefix}: only {src.num_tokens} tokens, too small for sequences of {max_seq_length}")
            self.sources.append(src)
            self.windows.append(n)
            counts.append(n * repeat)
        if not self.sources:
            raise ValueError("No data source given")
        self.cumulative = np.cumsum([0] + counts).tolist()
        self.length = int(self.cumulative[-1])
        self.num_tokens = sum(s.num_tokens for s in self.sources)

    def __len__(self) -> int:
        return self.length

    def _offset(self, epoch: int, source: int) -> int:
        if not self.random_offset:
            return 0
        return _splitmix((self.seed * 1_000_003 + epoch * 7919 + source) & _MASK64) % self.content

    def __getitem__(self, key) -> torch.Tensor:
        epoch, index = divmod(int(key), self.length)
        s = bisect.bisect_right(self.cumulative, index) - 1
        local = (index - self.cumulative[s]) % self.windows[s]
        start = self._offset(epoch, s) + local * self.content
        out = np.empty(self.content + 2, dtype=np.int64)
        out[0] = self.cls_id
        out[-1] = self.sep_id
        out[1:-1] = self.sources[s].array[start : start + self.content]
        return torch.from_numpy(out)


# ----------------------------------------------------------------------------- shuffling


def _mix64(x: np.ndarray) -> np.ndarray:
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def permute_indices(positions: np.ndarray, n: int, keys: np.ndarray) -> np.ndarray:
    """Evaluate a keyed pseudo-random permutation of [0, n) at ``positions``.

    4-round Feistel network on the smallest even-bit domain >= n, with cycle walking.
    O(1) memory: shuffles billions of windows without materialising a permutation.
    """
    positions = np.asarray(positions, dtype=np.int64)
    if n <= 1:
        return positions.copy()
    bits = max(2, int(n - 1).bit_length())
    bits += bits % 2
    half = np.uint64(bits // 2)
    low_mask = np.uint64((1 << (bits // 2)) - 1)
    keys = np.broadcast_to(np.asarray(keys, dtype=np.uint64), positions.shape).copy()
    round_consts = [np.uint64(((r + 1) * _GOLDEN) & _MASK64) for r in range(4)]

    def feistel(v: np.ndarray, k: np.ndarray) -> np.ndarray:
        left, right = v >> half, v & low_mask
        for const in round_consts:
            f = _mix64(right ^ _mix64(k + const)) & low_mask
            left, right = right, left ^ f
        return (left << half) | right

    with np.errstate(over="ignore"):
        y = feistel(positions.astype(np.uint64), keys)
        bad = y >= np.uint64(n)
        while bad.any():
            y[bad] = feistel(y[bad], keys[bad])
            bad = y >= np.uint64(n)
    return y.astype(np.int64)


class DistributedBatchSampler:
    """Infinite, resumable sampler yielding the micro-batches of one rank.

    Optimizer step ``s`` consumes stream positions ``[s*G, (s+1)*G)`` (G = global batch);
    rank ``r`` takes the contiguous slice of size G/W at offset r*G/W, split into
    ``accumulation_steps`` micro-batches.
    """

    def __init__(self, num_samples: int, global_batch_size: int, micro_batch_size: int, world_size: int,
                 rank: int, seed: int = 0, shuffle: bool = True, start_step: int = 0):
        if global_batch_size % (micro_batch_size * world_size) != 0:
            raise ValueError(
                f"global_batch_size ({global_batch_size}) must be a multiple of "
                f"micro_batch_size x world_size ({micro_batch_size} x {world_size})"
            )
        self.num_samples = int(num_samples)
        self.global_batch_size = global_batch_size
        self.micro_batch_size = micro_batch_size
        self.per_rank = global_batch_size // world_size
        self.accumulation_steps = self.per_rank // micro_batch_size
        self.rank = rank
        self.shuffle = shuffle
        self.seed_key = (int(seed) * _GOLDEN) & _MASK64
        self.start_step = start_step

    def keys_for_positions(self, positions: np.ndarray) -> np.ndarray:
        epoch = positions // self.num_samples
        within = positions % self.num_samples
        if self.shuffle:
            keys = np.uint64(self.seed_key) ^ epoch.astype(np.uint64)
            within = permute_indices(within, self.num_samples, keys)
        return epoch * self.num_samples + within

    def __iter__(self) -> Iterator[List[int]]:
        step = self.start_step
        while True:
            base = step * self.global_batch_size + self.rank * self.per_rank
            for a in range(self.accumulation_steps):
                start = base + a * self.micro_batch_size
                positions = np.arange(start, start + self.micro_batch_size, dtype=np.int64)
                yield self.keys_for_positions(positions).tolist()
            step += 1


class EvalBatchSampler:
    """Deterministic micro-batches over the first windows of a validation set."""

    def __init__(self, num_samples: int, micro_batch_size: int, world_size: int, rank: int, num_batches: int):
        self.num_samples = num_samples
        self.micro_batch_size = micro_batch_size
        self.world_size = world_size
        self.rank = rank
        self.num_batches = num_batches

    def __iter__(self) -> Iterator[List[int]]:
        for b in range(self.num_batches):
            start = (b * self.world_size + self.rank) * self.micro_batch_size
            yield [(start + j) % self.num_samples for j in range(self.micro_batch_size)]

    def __len__(self) -> int:
        return self.num_batches
