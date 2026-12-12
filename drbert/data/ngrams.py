"""Word n-grams of a tokenized corpus: hashing, exact counting, and the counts directories of the masking strategies.

A word is a unit of the tokenizer's pre-tokenization: a token that starts a word (VocabInfo.word_start) begins
one. Special tokens and blank tokens (\\n, \\t) are words of their own that no n-gram contains, and n-grams never
cross a document boundary. An n-gram has a 62-bit key: two polynomial hashes, modulo the primes 2^31-1 and
2^31-19, of the hashes of its words, themselves polynomial hashes of their token ids. The same code runs on the
GPU (masking) and on the CPU (counting), in int64 without overflow; two n-grams share a key with probability
~2^-62.

Counting is exact and goes level by level (n = 1, 2, ...) with the a priori pruning of frequent itemsets: an
n-gram seen min_frequency times has its prefix and suffix (n-1)-grams seen at least as often, so only the
n-grams whose two (n-1)-grams were kept are counted. A counts directory holds, per length n, the sorted keys of
the kept n-grams, their counts, the global position of one occurrence (to decode them) and the keys of their
prefix and suffix (to compute PMI_n), plus meta.json (totals of n-grams per length, sources, tokenizer).
"""
from __future__ import annotations

import datetime
import json
import math
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..tokenization.vocab import VocabInfo
from ..utils import get_logger, human_count
from .dataset import TokenSource

log = get_logger()

MODULI = (2147483647, 2147483629)  # 2^31 - 1 and 2^31 - 19: every product of two residues fits in int64
TOKEN_BASES = (1000003, 972663749)
WORD_BASES = (911382323, 1234567891)
POSITION_BITS = 40  # global position of a token: source index << 40 | offset in the source
COUNTS_FORMAT = "drbert-ngram-counts"
BLANK_TOKENS = ("\n", "\t", "\r", "Ċ", "ĉ", "č")  # WordPiece / SentencePiece, then byte-level spellings


def blank_token_ids(tokenizer) -> List[int]:
    """Ids of the line-break / tab tokens of a Hugging Face tokenizer (words that end n-grams, like [SEP])."""
    return sorted(i for t, i in tokenizer.get_vocab().items() if t in BLANK_TOKENS or (t and not t.strip()))


def boundary_table(vocab: VocabInfo, size: int, blank_ids: Sequence[int] = ()) -> torch.Tensor:
    """Tokens that no n-gram contains: special tokens, blank tokens and the ids past the tokenizer."""
    table = torch.zeros(size, dtype=torch.bool)
    table[torch.tensor(vocab.special_ids, dtype=torch.long)] = True
    if len(blank_ids):
        table[torch.tensor(list(blank_ids), dtype=torch.long)] = True
    table[vocab.size:] = True
    return table


def word_start_table(vocab: VocabInfo, size: int) -> torch.Tensor:
    table = torch.ones(size, dtype=torch.bool)
    table[: vocab.size] = torch.tensor(vocab.word_start, dtype=torch.bool)
    return table


def _power_table(base: int, mod: int, length: int) -> np.ndarray:
    """[base^0, ..., base^(length-1)] mod ``mod``, by doubling."""
    table = np.ones(length, dtype=np.int64)
    filled = 1
    while filled < length:
        step = min(filled, length - filled)
        table[filled:filled + step] = table[:step] * pow(base, filled, mod) % mod
        filled += step
    return table


def _shift_left(x: torch.Tensor, k: int, fill) -> torch.Tensor:
    """x[..., i + k] at position i (``fill`` past the end)."""
    if k == 0:
        return x
    pad = x.new_full(x.shape[:-1] + (min(k, x.shape[-1]),), fill)
    return torch.cat([x[..., k:], pad], dim=-1)


def combine_keys(hashes: torch.Tensor) -> torch.Tensor:
    """(2, ...) hashes modulo the two primes -> 62-bit keys."""
    return (hashes[0] << 31) | hashes[1]


@dataclass
class Words:
    """Words of a (batch, length) tensor of token ids; word arrays are (batch, length), slots >= count unused."""

    index: torch.Tensor  # (B, L) word of each token
    count: torch.Tensor  # (B,) words per row
    hashes: torch.Tensor  # (2, B, L) hash of each word
    ok: torch.Tensor  # (B, L) the word can be part of an n-gram
    first: torch.Tensor  # (B, L) position of the first token of each word
    ntokens: torch.Tensor  # (B, L) tokens per word
    breaks: Optional[torch.Tensor] = None  # (B, L) the word starts a document


class NgramHasher(nn.Module):
    """Word segmentation and n-gram keys of batches of token ids, on any device."""

    def __init__(self, boundary_lut: torch.Tensor, word_start_lut: torch.Tensor):
        super().__init__()
        self.register_buffer("boundary_lut", boundary_lut.bool(), persistent=False)
        self.register_buffer("word_start_lut", word_start_lut.bool(), persistent=False)
        self.register_buffer("moduli", torch.tensor(MODULI, dtype=torch.long).view(2, 1, 1), persistent=False)
        self.register_buffer("word_bases", torch.tensor(WORD_BASES, dtype=torch.long).view(2, 1, 1), persistent=False)
        self._powers: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _power_tables(self, length: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """(2, >= length) tables of B^i and B^-i for the two token bases."""
        cached = self._powers.get(str(device))
        if cached is None or cached[0].shape[1] < length:
            size = 1 << max(length - 1, 1).bit_length()
            powers = np.stack([_power_table(b, m, size) for b, m in zip(TOKEN_BASES, MODULI)])
            inverses = np.stack([_power_table(pow(b, m - 2, m), m, size) for b, m in zip(TOKEN_BASES, MODULI)])
            cached = (torch.from_numpy(powers).to(device), torch.from_numpy(inverses).to(device))
            self._powers[str(device)] = cached
        return cached[0][:, :length], cached[1][:, :length]

    def words(self, ids: torch.Tensor, doc_start: Optional[torch.Tensor] = None) -> Words:
        batch, length = ids.shape
        device = ids.device
        boundary = self.boundary_lut[ids]
        starts = self.word_start_lut[ids] | boundary
        starts[:, 1:] |= boundary[:, :-1]
        starts[:, 0] = True
        if doc_start is not None:
            starts |= doc_start
        index = starts.long().cumsum(1) - 1
        count = index[:, -1] + 1
        positions = torch.arange(length, device=device)
        powers, inverses = self._power_tables(length, device)
        mod = self.moduli
        # prefix[c, b, i] = sum_{j <= i} (t_j + 1) B_c^-j: a word [a, i] hashes to (prefix[i] - prefix[a-1]) B_c^i
        prefix = ((ids + 1).unsqueeze(0) * inverses.unsqueeze(1)).remainder_(mod).cumsum_(2).remainder_(mod)
        first_token = torch.where(starts, positions, 0).cummax(1).values
        before = prefix.gather(2, (first_token - 1).clamp(min=0).unsqueeze(0).expand(2, batch, length))
        before = torch.where(first_token > 0, before, 0)
        partial = (prefix - before).remainder_(mod).mul_(powers.unsqueeze(1)).remainder_(mod)
        ends = torch.ones_like(starts)
        ends[:, :-1] = starts[:, 1:]
        end_slot = torch.where(ends, index, length).unsqueeze(0).expand(2, batch, length)
        hashes = partial.new_zeros(2, batch, length + 1).scatter_(2, end_slot, partial)[..., :length]
        start_slot = torch.where(starts, index, length)
        first = index.new_zeros(batch, length + 1).scatter_(1, start_slot, positions.expand(batch, length))[:, :length]
        word_boundary = starts.new_zeros(batch, length + 1).scatter_(1, start_slot, boundary)[:, :length]
        ntokens = index.new_zeros(batch, length).scatter_add_(1, index, torch.ones_like(index))
        ok = (positions.unsqueeze(0) < count.unsqueeze(1)) & ~word_boundary
        breaks = None
        if doc_start is not None:
            breaks = starts.new_zeros(batch, length + 1).scatter_(1, start_slot, doc_start)[:, :length]
        return Words(index, count, hashes, ok, first, ntokens, breaks)

    def keys(self, words: Words, max_n: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """[(keys, valid)] for n = 1..max_n: the n-gram of words w..w+n-1 is at word slot w."""
        hashes = words.hashes
        joinable = words.ok if words.breaks is None else words.ok & ~words.breaks
        current, valid = hashes, words.ok
        out = [(combine_keys(current), valid)]
        for n in range(2, max_n + 1):
            following = _shift_left(hashes, n - 1, 0)
            current = (current * self.word_bases).remainder_(self.moduli).add_(following).remainder_(self.moduli)
            valid = valid & _shift_left(joinable, n - 1, False)
            out.append((combine_keys(current), valid))
        return out


def isin_sorted(query: torch.Tensor, keys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(index, found) of each query in the sorted 1-D ``keys``."""
    if keys.numel() == 0:
        return torch.zeros_like(query), torch.zeros_like(query, dtype=torch.bool)
    index = torch.searchsorted(keys, query).clamp_(max=keys.numel() - 1)
    return index, keys[index] == query


# =============================================================================
# Counts
# =============================================================================


@dataclass
class Level:
    """The kept n-grams of one length, sorted by key."""

    keys: np.ndarray
    counts: np.ndarray
    position: Optional[np.ndarray] = None
    prefix: Optional[np.ndarray] = None
    suffix: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.keys)

    def lookup(self, query: np.ndarray) -> np.ndarray:
        """Index of each key of ``query`` in this level, -1 when absent."""
        if len(self.keys) == 0:
            return np.full(len(query), -1, dtype=np.int64)
        index = np.minimum(np.searchsorted(self.keys, query), len(self.keys) - 1)
        return np.where(self.keys[index] == query, index, -1)

    def select(self, mask: np.ndarray) -> "Level":
        pick = lambda a: None if a is None else np.ascontiguousarray(a[mask])  # noqa: E731
        return Level(pick(self.keys), pick(self.counts), pick(self.position), pick(self.prefix), pick(self.suffix))


class NgramCounts:
    """Counts of the n-grams of a corpus (see the module docstring); ``totals[n]`` = n-grams of length n."""

    FIELDS = ("keys", "counts", "position", "prefix", "suffix")

    def __init__(self, meta: dict, levels: Dict[int, Level]):
        self.meta = meta
        self.levels = levels

    @property
    def max_n(self) -> int:
        return int(self.meta["max_ngram"])

    @property
    def min_frequency(self) -> int:
        return int(self.meta["min_frequency"])

    @property
    def totals(self) -> List[int]:
        return self.meta["totals"]

    def check_tokenizer(self, vocab: VocabInfo, where: str) -> None:
        tok = self.meta.get("tokenizer", {})
        fingerprint = tok.get("fingerprint")
        if tok.get("size") != vocab.size or (fingerprint and vocab.fingerprint and fingerprint != vocab.fingerprint):
            raise ValueError(f"{where} was counted with another tokenizer ({tok.get('path')}) than {vocab.path}")

    def save(self, directory: str) -> None:
        path = Path(directory)
        tmp = path.with_name(path.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for n, level in self.levels.items():
            for name in self.FIELDS:
                array = getattr(level, name)
                if array is not None:
                    np.save(tmp / f"n{n}_{name}.npy", array)
        (tmp / "meta.json").write_text(json.dumps(self.meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        if path.exists():
            shutil.rmtree(path)
        os.replace(tmp, path)

    @classmethod
    def exists(cls, directory: str) -> bool:
        return (Path(directory) / "meta.json").is_file()

    @classmethod
    def load(cls, directory: str) -> "NgramCounts":
        path = Path(directory)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        if meta.get("format") != COUNTS_FORMAT:
            raise ValueError(f"{directory} is not a directory of n-gram counts written by drbert.masking_vocab")
        levels = {}
        for n in range(1, int(meta["max_ngram"]) + 1):
            arrays = {}
            for name in cls.FIELDS:
                file = path / f"n{n}_{name}.npy"
                arrays[name] = np.load(file, mmap_mode="r") if file.is_file() else None
            if arrays["keys"] is not None:
                levels[n] = Level(**arrays)
        return cls(meta, levels)


def _new_meta(kind: str, vocab: VocabInfo, blank_ids, sources, max_n: int, min_frequency: int) -> dict:
    return {
        "format": COUNTS_FORMAT,
        "version": 1,
        "kind": kind,
        "id": uuid.uuid4().hex,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "tokenizer": {"path": vocab.path, "size": vocab.size, "fingerprint": vocab.fingerprint},
        "boundary_ids": [int(i) for i in blank_ids],
        "sources": [[prefix, repeat] for prefix, repeat in sources],
        "max_ngram": max_n,
        "min_frequency": min_frequency,
    }


@dataclass
class _Chunk:
    source: int
    tokens: TokenSource
    start: int
    end: int
    repeat: int
    doc_starts: np.ndarray  # offsets of the document starts in the chunk


def _chunks(sources: Sequence[Tuple[str, int]], chunk_tokens: int, max_tokens: int = 0) -> List[_Chunk]:
    """Chunks of the sources, cut at document starts; with max_tokens, the same share of every source."""
    tokens = [TokenSource(prefix) for prefix, _ in sources]
    total = sum(t.num_tokens for t in tokens)
    chunks = []
    for index, ((prefix, repeat), src) in enumerate(zip(sources, tokens)):
        limit = src.num_tokens
        if max_tokens > 0 and total > max_tokens:
            limit = min(limit, math.ceil(max_tokens * src.num_tokens / total))
        offsets = np.fromfile(prefix + ".idx", dtype=np.int64)
        start = 0
        while start < limit:
            end = min(start + chunk_tokens, limit)
            if end < limit:
                last_doc = int(offsets[np.searchsorted(offsets, end, side="right") - 1])
                if last_doc > start:
                    end = last_doc
            lo, hi = np.searchsorted(offsets, [start, end])
            chunks.append(_Chunk(index, src, start, end, int(repeat), offsets[lo:hi] - start))
            start = end
    return chunks


def _chunk_words(hasher: NgramHasher, chunk: _Chunk) -> Words:
    ids = torch.from_numpy(np.asarray(chunk.tokens.array[chunk.start:chunk.end], dtype=np.int64)).unsqueeze(0)
    doc_start = torch.zeros_like(ids, dtype=torch.bool)
    doc_start[0, torch.from_numpy(chunk.doc_starts)] = True
    return hasher.words(ids, doc_start)


class _Run:
    """Distinct keys (sorted) with their summed counts, first position, prefix and suffix keys."""

    def __init__(self, keys, counts, position, prefix=None, suffix=None):
        self.keys, self.counts, self.position, self.prefix, self.suffix = keys, counts, position, prefix, suffix

    def __len__(self) -> int:
        return self.keys.numel()

    @classmethod
    def reduce(cls, keys, counts, position, prefix=None, suffix=None) -> "_Run":
        keys, order = torch.sort(keys)
        new = torch.ones_like(keys, dtype=torch.bool)
        new[1:] = keys[1:] != keys[:-1]
        group = new.long().cumsum(0) - 1
        size = int(group[-1]) + 1 if keys.numel() else 0
        summed = counts.new_zeros(size).index_add_(0, group, counts[order])
        first = position.new_full((size,), torch.iinfo(torch.long).max).scatter_reduce_(0, group, position[order], "amin")
        heads = order[new]
        return cls(keys[new], summed, first, None if prefix is None else prefix[heads],
                   None if suffix is None else suffix[heads])

    @classmethod
    def merge(cls, runs: List["_Run"]) -> "_Run":
        cat = lambda name: None if getattr(runs[0], name) is None else torch.cat([getattr(r, name) for r in runs])  # noqa: E731
        return cls.reduce(cat("keys"), cat("counts"), cat("position"), cat("prefix"), cat("suffix"))


class _Runs:
    """Merges the runs of the chunks like a binary counter: O(N log N) in all."""

    def __init__(self):
        self.runs: List[_Run] = []

    def add(self, run: _Run) -> None:
        self.runs.append(run)
        while len(self.runs) > 1 and len(self.runs[-2]) <= 2 * len(self.runs[-1]):
            last = self.runs.pop()
            self.runs[-1] = _Run.merge([self.runs[-1], last])

    def result(self) -> _Run:
        if not self.runs:
            empty = torch.zeros(0, dtype=torch.long)
            return _Run(empty, empty, empty, empty, empty)
        return _Run.merge(self.runs) if len(self.runs) > 1 else self.runs[0]


def _global_positions(chunk: _Chunk, offsets: torch.Tensor) -> torch.Tensor:
    return (chunk.source << POSITION_BITS) | (chunk.start + offsets)


def count_ngrams(sources: Sequence[Tuple[str, int]], vocab: VocabInfo, blank_ids: Sequence[int], max_n: int,
                 min_frequency: int, max_tokens: int = 0, chunk_tokens: int = 1 << 22) -> NgramCounts:
    """Exact counts of the word n-grams (n = 1..max_n) seen at least ``min_frequency`` times in ``sources``
    (prefixes written by drbert.preprocess, with their repeat factor)."""
    hasher = NgramHasher(boundary_table(vocab, vocab.size, blank_ids), word_start_table(vocab, vocab.size))
    chunks = _chunks(sources, chunk_tokens, max_tokens)
    num_tokens = sum((c.end - c.start) * c.repeat for c in chunks)
    log.info("Counting the n-grams (n <= %d, >= %d occurrences) of %s tokens (%d source(s), %d chunk(s))",
             max_n, min_frequency, human_count(num_tokens), len(sources), len(chunks))
    meta = _new_meta("domain", vocab, blank_ids, sources, max_n, min_frequency)
    totals = [0] * (max_n + 1)
    levels: Dict[int, Level] = {}
    for n in range(1, max_n + 1):
        t0 = time.time()
        runs = _Runs()
        previous = torch.from_numpy(np.array(levels[n - 1].keys)) if n > 1 else None
        candidates = 0
        for chunk in chunks:
            words = _chunk_words(hasher, chunk)
            keys = hasher.keys(words, n)
            key, valid = keys[n - 1][0][0], keys[n - 1][1][0]
            totals[n] += int(valid.sum()) * chunk.repeat
            prefix = suffix = None
            if n > 1:
                prefix = keys[n - 2][0][0]
                suffix = _shift_left(prefix, 1, 0)
                valid = valid & isin_sorted(prefix, previous)[1] & isin_sorted(suffix, previous)[1]
            slots = valid.nonzero().squeeze(1)
            candidates += slots.numel()
            runs.add(_Run.reduce(
                key[slots], torch.full_like(slots, chunk.repeat), _global_positions(chunk, words.first[0, slots]),
                None if prefix is None else prefix[slots], None if suffix is None else suffix[slots],
            ))
        run = runs.result()
        keep = run.counts >= min_frequency
        pick = lambda t: None if t is None else t[keep].numpy()  # noqa: E731
        levels[n] = Level(pick(run.keys), pick(run.counts), pick(run.position), pick(run.prefix), pick(run.suffix))
        log.info("  n=%d: %s n-grams, %s candidates, %s distinct, %s kept (%.1f min)", n, human_count(totals[n]),
                 human_count(candidates), human_count(len(run)), human_count(len(levels[n])), (time.time() - t0) / 60)
        if len(levels[n]) == 0:
            for m in range(n + 1, max_n + 1):  # no longer n-gram can be frequent
                levels[m] = Level(*(np.zeros(0, dtype=np.int64) for _ in range(5)))
            break
    meta.update(totals=totals, num_tokens=num_tokens)
    return NgramCounts(meta, levels)


def count_reference_ngrams(sources: Sequence[Tuple[str, int]], vocab: VocabInfo, blank_ids: Sequence[int],
                           domain: NgramCounts, max_n: int, max_tokens: int = 0,
                           chunk_tokens: int = 1 << 22) -> NgramCounts:
    """Counts, in a general corpus, of the n-grams kept in the domain counts (no pruning), in one pass."""
    hasher = NgramHasher(boundary_table(vocab, vocab.size, blank_ids), word_start_table(vocab, vocab.size))
    chunks = _chunks(sources, chunk_tokens, max_tokens)
    num_tokens = sum((c.end - c.start) * c.repeat for c in chunks)
    log.info("Counting the %d-gram(s) of the domain counts in %s tokens of the reference corpus",
             max_n, human_count(num_tokens))
    t0 = time.time()
    domain_keys = {n: torch.from_numpy(np.array(domain.levels[n].keys)) for n in range(1, max_n + 1)}
    counts = {n: torch.zeros(len(domain_keys[n]), dtype=torch.long) for n in domain_keys}
    totals = [0] * (max_n + 1)
    for chunk in chunks:
        words = _chunk_words(hasher, chunk)
        for n, (key, valid) in enumerate(hasher.keys(words, max_n), start=1):
            key, valid = key[0], valid[0]
            totals[n] += int(valid.sum()) * chunk.repeat
            index, found = isin_sorted(key, domain_keys[n])
            index = index[valid & found]
            counts[n].index_add_(0, index, torch.full_like(index, chunk.repeat))
    levels = {}
    for n in range(1, max_n + 1):
        seen = counts[n] > 0
        levels[n] = Level(domain_keys[n][seen].numpy(), counts[n][seen].numpy())
    meta = _new_meta("reference", vocab, blank_ids, sources, max_n, 1)
    meta.update(totals=totals, num_tokens=num_tokens, restricted_to=domain.meta["id"])
    log.info("  done in %.1f min: %s", (time.time() - t0) / 60,
             ", ".join(f"n={n}: {human_count(len(levels[n]))} found" for n in levels))
    return NgramCounts(meta, levels)


def read_frequency_file(path: str) -> List[Tuple[str, float]]:
    """(word, count) pairs of a .json file ({word: count} or [[word, count], ...]) or a text file
    (one ``word<TAB>count`` per line; a single space also separates them when there is no tab)."""
    if str(path).endswith(".json"):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        items = data.items() if isinstance(data, dict) else data
        return [(str(word), float(count)) for word, count in items]
    entries = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.rsplit("\t", 1) if "\t" in line else line.rsplit(" ", 1)
            try:
                entries.append((parts[0].strip(), float(parts[1])))
            except (IndexError, ValueError):
                raise ValueError(f"{path}:{number}: expected 'word<TAB>count', got {line!r}") from None
    return entries


def frequency_file_counts(path: str, tokenizer, vocab: VocabInfo, blank_ids: Sequence[int],
                          batch_size: int = 4096) -> NgramCounts:
    """Reference counts of a word-frequency file: each entry is tokenized and kept if it is one word."""
    entries = read_frequency_file(path)
    hasher = NgramHasher(boundary_table(vocab, vocab.size, blank_ids), word_start_table(vocab, vocab.size))
    special = boundary_table(vocab, vocab.size)
    keys, counts = [], []
    skipped = 0
    for i in range(0, len(entries), batch_size):
        batch = entries[i:i + batch_size]
        encoded = tokenizer([w for w, _ in batch], add_special_tokens=False)["input_ids"]
        width = max(1, max(len(e) for e in encoded))
        ids = torch.full((len(batch), width), vocab.pad_id, dtype=torch.long)
        for row, e in enumerate(encoded):
            ids[row, : len(e)] = torch.tensor(e, dtype=torch.long)
        lengths = torch.tensor([len(e) for e in encoded])
        words = hasher.words(ids)
        inside = torch.arange(width).unsqueeze(0) < lengths.unsqueeze(1)
        clean = ~(special[ids] & inside).any(1) & (lengths > 0)
        single = clean & (words.ok.sum(1) == 1) & words.ok[:, 0]
        skipped += int((~single).sum())
        keys.append(combine_keys(words.hashes[:, :, 0])[single])
        counts.append(torch.tensor([c for _, c in batch], dtype=torch.float64)[single])
    key = torch.cat(keys) if keys else torch.zeros(0, dtype=torch.long)
    count = torch.cat(counts) if counts else torch.zeros(0, dtype=torch.float64)
    run = _Run.reduce(key, count, torch.zeros_like(key))
    meta = _new_meta("reference", vocab, blank_ids, [], 1, 1)
    meta.update(totals=[0, float(count.sum())], num_tokens=float(count.sum()), frequency_file=str(path))
    log.info("Word frequencies %s: %d entries, %s distinct words (%d entries that are not one word skipped)",
             path, len(entries), human_count(len(run)), skipped)
    return NgramCounts(meta, {1: Level(run.keys.numpy(), run.counts.numpy())})


def ngram_texts(counts: NgramCounts, n: int, index: np.ndarray, tokenizer, vocab: VocabInfo,
                window: int = 64, batch_size: int = 65536) -> List[str]:
    """Text of the n-grams ``index`` of level n, decoded from one of their occurrences in the corpus."""
    level = counts.levels[n]
    sources = [TokenSource(prefix) for prefix, _ in counts.meta["sources"]]
    hasher = NgramHasher(boundary_table(vocab, vocab.size, counts.meta.get("boundary_ids", [])),
                         word_start_table(vocab, vocab.size))
    texts: List[str] = []
    span = np.arange(window)
    for i in range(0, len(index), batch_size):
        positions = np.asarray(level.position[index[i:i + batch_size]], dtype=np.int64)
        ids = np.full((len(positions), window), vocab.pad_id, dtype=np.int64)
        source_of = positions >> POSITION_BITS
        offsets = positions & ((1 << POSITION_BITS) - 1)
        for s in np.unique(source_of):
            rows = source_of == s
            src = sources[int(s)]
            grid = offsets[rows, None] + span
            ids[rows] = np.where(grid < src.num_tokens, src.array[np.minimum(grid, src.num_tokens - 1)], vocab.pad_id)
        words = hasher.words(torch.from_numpy(ids))
        inside = words.index < n
        complete = words.count > n
        for row in range(len(positions)):
            text = tokenizer.decode(ids[row][inside[row].numpy()].tolist(), clean_up_tokenization_spaces=False)
            texts.append(text if bool(complete[row]) else text + " …")
    return texts
