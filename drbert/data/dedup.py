"""Remove the exact and near duplicates of a raw corpus, before the tokenizer and the preprocessing.

* Exact duplicates: the same text once its whitespace is normalised.
* Near duplicates: MinHash on word n-grams, as NearDup in Lee et al., "Deduplicating Training Data
  Makes Language Models Better" (ACL 2022). The signatures are cut into bands (LSH): two documents
  that share a band are linked, and the documents linked together, directly or through others, form
  a group of near duplicates. Unlike Lee et al., the linked pairs are not verified with their exact
  similarity (as in FineWeb): a pair of Jaccard similarity s is linked with probability
  1 - (1 - s^rows)^bands, which the run logs.

The first document of each group is kept, in the order of corpus.files (alphabetical within a
pattern) and of the documents in each file. A document is what the tokenizer and the preprocessing
read (corpus.txt_mode, corpus.text_field). The corpus is written to output_dir without its
duplicates, with the same relative paths, formats and compression; report.json and examples.md go
to report_dir.

Pass 1 hashes the files in parallel (one file per process) and writes the band hashes to
report_dir/minhash_tmp (8 bytes per band and document), so that the main process holds one band at
a time. Pass 2 rewrites the files in parallel.
"""
from __future__ import annotations

import array
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import re
import shutil
import time
import unicodedata
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ..config import DedupConfig
from ..utils import get_logger, human_count
from .readers import detect_format, expand_files, iter_records

log = get_logger()

_WORDS = re.compile(r"\w+")
_NUMBERS = re.compile(r"\b\d+\b")  # whole numbers only: BRCA1, H1N1 and CYP3A4 stay as they are
_GLOB_MAGIC = re.compile(r"[*?[]")
_PRIME = np.uint64(0x100000001B3)  # odd multiplier of the polynomial hashes (64-bit FNV prime)
_HIGH = np.uint64(32)
_NO_HASH = 0xFFFFFFFF  # signature of a document without words
BATCH_CHARACTERS = 2_000_000  # documents hashed together
CHUNK_ELEMENTS = 1 << 23  # shingles x hash functions computed at once (64 MB)
LOG_BATCHES = 250  # a process hashing a large file logs its progress every LOG_BATCHES batches
SIMILARITIES = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
KEPT, EXACT, NEAR = 0, 1, 2
EXAMPLE_CHARACTERS = 500
TMP_DIR = "minhash_tmp"


# =============================================================================
# MinHash and LSH
# =============================================================================


def detection_probability(similarity, bands: int, rows: int):
    """Probability that LSH links two documents of Jaccard similarity ``similarity``."""
    return 1.0 - (1.0 - np.asarray(similarity, dtype=np.float64) ** rows) ** bands


def _area(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2.0)


def lsh_parameters(threshold: float, num_perm: int) -> Tuple[int, int]:
    """(bands, rows), with bands x rows <= num_perm, that minimise the probability of linking the pairs
    below ``threshold`` plus that of missing the pairs above it, integrated over the similarity (as
    datasketch's MinHashLSH)."""
    below = np.linspace(0.0, threshold, 201)
    above = np.linspace(threshold, 1.0, 201)
    best = None
    for bands in range(1, num_perm + 1):
        for rows in range(1, num_perm // bands + 1):
            error = (_area(detection_probability(below, bands, rows), below)
                     + _area(1.0 - detection_probability(above, bands, rows), above))
            if best is None or error < best[0]:
                best = (error, bands, rows)
    return best[1], best[2]


def exact_key(text: str) -> int:
    """64-bit hash of the text once its whitespace is normalised."""
    digest = hashlib.blake2b(" ".join(text.split()).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def words_of(text: str, normalize_numbers: bool = True) -> List[str]:
    """The words that MinHash compares: NFKC, lower case, without punctuation, and each number that is a
    word of its own (12, 2021, 3,5) replaced by 0."""
    text = unicodedata.normalize("NFKC", text).lower()
    if normalize_numbers:
        text = _NUMBERS.sub("0", text)
    return _WORDS.findall(text)


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer: spreads the bits of 64-bit hashes."""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def shingle_hashes(word_hashes: np.ndarray, lengths: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Hashes of the word n-grams of documents (their word hashes concatenated, ``lengths`` words each),
    and the document of each, sorted by document. A document of fewer than n words is one shingle (all
    its words); a document without words has none."""
    ends = np.cumsum(lengths)
    starts = ends - lengths
    hashes, owners = [], []
    if len(word_hashes) >= n:
        positions = len(word_hashes) - n + 1
        acc = np.zeros(positions, dtype=np.uint64)
        for k in range(n):
            acc = acc * _PRIME + word_hashes[k:k + positions]
        owner = np.repeat(np.arange(len(lengths)), lengths)[:positions]
        inside = np.arange(positions) + n <= ends[owner]  # the n-gram does not run into the next document
        hashes.append(acc[inside])
        owners.append(owner[inside])
    for m in range(1, n):
        short = np.flatnonzero(lengths == m)
        if len(short):
            acc = np.full(len(short), m, dtype=np.uint64)
            for k in range(m):
                acc = acc * _PRIME + word_hashes[starts[short] + k]
            hashes.append(acc)
            owners.append(short)
    if not hashes:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64)
    x, owner = np.concatenate(hashes), np.concatenate(owners)
    order = np.argsort(owner, kind="stable")
    return _mix64(x[order]), owner[order]


class MinHasher:
    """MinHash signatures of documents, and the hashes of their LSH bands."""

    def __init__(self, num_perm: int, ngram: int, bands: int, rows: int, seed: int = 0, normalize_numbers: bool = True):
        if bands * rows > num_perm:
            raise ValueError("bands x rows must be <= num_perm")
        rng = np.random.default_rng(seed)
        # h_i(x) = high 32 bits of (a_i x + b_i) mod 2^64, a_i odd (multiply-add-shift hashing)
        self.a = rng.integers(0, 2 ** 63, size=num_perm, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
        self.b = rng.integers(0, 2 ** 63, size=num_perm, dtype=np.uint64)
        self.num_perm, self.ngram, self.bands, self.rows = num_perm, ngram, bands, rows
        self.normalize_numbers = normalize_numbers

    def signatures(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Signatures [D, num_perm] (uint32), and whether each document has a word (without, no signature)."""
        words = [words_of(text, self.normalize_numbers) for text in texts]
        lengths = np.fromiter((len(w) for w in words), dtype=np.int64, count=len(words))
        word_hashes = np.fromiter((zlib.crc32(word.encode("utf-8")) for doc in words for word in doc),
                                  dtype=np.uint64, count=int(lengths.sum()))
        shingles, owners = shingle_hashes(word_hashes, lengths, self.ngram)
        signatures = np.full((len(texts), self.num_perm), _NO_HASH, dtype=np.uint32)
        step = max(1, CHUNK_ELEMENTS // self.num_perm)
        for start in range(0, len(shingles), step):
            x, owner = shingles[start:start + step], owners[start:start + step]
            hashed = x[:, None] * self.a
            hashed += self.b
            hashed >>= _HIGH
            first = np.flatnonzero(np.concatenate(([True], owner[1:] != owner[:-1])))
            docs = owner[first]
            minima = np.minimum.reduceat(hashed, first, axis=0).astype(np.uint32)
            signatures[docs] = np.minimum(signatures[docs], minima)
        return signatures, lengths > 0

    def band_hashes(self, signatures: np.ndarray) -> np.ndarray:
        """[D, bands] (uint64): a hash of the ``rows`` values of each band."""
        values = signatures[:, : self.bands * self.rows].astype(np.uint64).reshape(len(signatures), self.bands, self.rows)
        hashes = np.zeros((len(signatures), self.bands), dtype=np.uint64)
        for k in range(self.rows):
            hashes = hashes * _PRIME + values[:, :, k]
        return _mix64(hashes)


# =============================================================================
# Groups of duplicates
# =============================================================================


def _find(parent: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Roots of ``nodes`` in the forest ``parent``."""
    roots = parent[nodes]
    while True:
        up = parent[roots]
        if np.array_equal(up, roots):
            return roots
        roots = up


def union(parent: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
    """Merges in place the trees of u[i] and v[i] in the forest ``parent``. Each tree stays rooted at its
    smallest node: a root only ever goes under a smaller root."""
    while len(u):
        root_u, root_v = _find(parent, u), _find(parent, v)
        linked = root_u != root_v
        if not linked.any():
            return
        u, v, root_u, root_v = u[linked], v[linked], root_u[linked], root_v[linked]
        # a root linked to several roots goes under one of them; the other links are redone in the next round
        parent[np.maximum(root_u, root_v)] = np.minimum(root_u, root_v)


def band_groups(columns: Iterable[np.ndarray], n: int) -> np.ndarray:
    """Groups of n documents, given their hashes in each LSH band (one array of n hashes per band): for
    each document, the smallest document that an equal band hash links to it, directly or not."""
    parent = np.arange(n)
    for values in columns:
        order = np.argsort(values)
        ordered = values[order]
        repeat = np.zeros(n, dtype=bool)
        repeat[1:] = ordered[1:] == ordered[:-1]
        del ordered
        run_first = order[np.maximum.accumulate(np.where(repeat, 0, np.arange(n)))]
        union(parent, order[repeat], run_first[repeat])  # each document to the first one of its run
    return _find(parent, np.arange(n))


def find_duplicates(n: int, keys: Optional[np.ndarray] = None, columns: Optional[Iterable[np.ndarray]] = None,
                    has_words: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Duplicates among n documents in corpus order. Exact duplicates have the same ``keys``. Near
    duplicates are searched among the other documents that have words: they share an LSH band hash
    (``columns``: for each band, the hashes of the n documents).

    Returns (status, original): status KEPT, EXACT or NEAR; original, for an exact duplicate, its first
    copy, for a near duplicate, the document kept for its group, and for a kept document, itself."""
    status = np.full(n, KEPT, dtype=np.int8)
    original = np.arange(n)
    if keys is not None and n:
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        original = first[inverse.reshape(-1)]
        status[original != np.arange(n)] = EXACT
    if columns is not None:
        candidates = np.flatnonzero((status == KEPT) & has_words)
        if len(candidates):
            roots = band_groups((column[candidates] for column in columns), len(candidates))
            status[candidates[roots != np.arange(len(candidates))]] = NEAR
            original[candidates] = candidates[roots]
    return status, original


# =============================================================================
# Files
# =============================================================================


def glob_base(pattern: str) -> str:
    """Directory that a glob pattern searches: its part before the first wildcard."""
    path = os.path.abspath(os.path.expanduser(pattern))
    magic = _GLOB_MAGIC.search(path)
    return os.path.dirname(path[: magic.start()] if magic else path)


def _open_write(path: str, name: str):
    """Text file written at ``path``, compressed as the name ``name`` says (.gz, .zst)."""
    if name.endswith(".gz"):
        return gzip.open(path, "wt", encoding="utf-8", compresslevel=6)
    if name.endswith(".zst"):
        import zstandard

        return io.TextIOWrapper(zstandard.ZstdCompressor().stream_writer(open(path, "wb")), encoding="utf-8")
    return open(path, "w", encoding="utf-8")


def _hash_batch(hasher: MinHasher, texts: List[str], out) -> np.ndarray:
    signatures, has_words = hasher.signatures(texts)
    out.write(np.ascontiguousarray(hasher.band_hashes(signatures).T).tobytes())  # band after band
    return has_words


def _scan(task):
    """Pass 1 over one file: per document, its exact key, length and whether it has words. The hashes of
    its LSH bands go to ``band_path``, per batch of documents and band after band."""
    index, path, name, corpus, exact, minhash, band_path = task
    hasher = MinHasher(**minhash) if minhash is not None else None
    keys, characters = array.array("Q"), array.array("q")
    has_words: List[np.ndarray] = []
    sizes: List[int] = []
    batch: List[str] = []
    batch_characters = 0
    out = open(band_path, "wb") if hasher is not None else None
    try:
        for text, _ in iter_records(path, corpus):
            if exact:
                keys.append(exact_key(text))
            characters.append(len(text))
            if hasher is None:
                continue
            batch.append(text)
            batch_characters += len(text)
            if batch_characters >= BATCH_CHARACTERS:
                has_words.append(_hash_batch(hasher, batch, out))
                sizes.append(len(batch))
                batch, batch_characters = [], 0
                if len(sizes) % LOG_BATCHES == 0:
                    log.info("%s: %s documents hashed", name, human_count(len(characters)))
        if batch:
            has_words.append(_hash_batch(hasher, batch, out))
            sizes.append(len(batch))
    finally:
        if out is not None:
            out.close()
    return (index, np.asarray(keys, dtype=np.uint64) if exact else None, np.asarray(characters, dtype=np.int64),
            np.concatenate(has_words) if has_words else np.zeros(0, dtype=bool), sizes)


def _band_columns(paths: Sequence[Optional[str]], sizes: Sequence[List[int]], bands: int, t0: float) -> Iterator[np.ndarray]:
    """For each LSH band, the hashes of all the documents, read from the files written by _scan."""
    for band in range(bands):
        parts = []
        for path, batch_sizes in zip(paths, sizes):
            if not batch_sizes:
                continue
            with open(path, "rb") as f:
                start = 0
                for size in batch_sizes:
                    f.seek((start + band * size) * 8)
                    parts.append(np.frombuffer(f.read(size * 8), dtype=np.uint64))
                    start += bands * size
        column = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64)
        del parts
        yield column
        if (band + 1) % 5 == 0 or band + 1 == bands:
            log.info("Near duplicates: %d/%d bands compared (%.1f min)", band + 1, bands, (time.time() - t0) / 60)


def _write_parquet(path: str, out: str, rows: np.ndarray) -> None:
    """Copies the rows ``rows`` of a parquet file, with all their columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = pq.ParquetFile(path)
    mask = np.zeros(source.metadata.num_rows, dtype=bool)
    mask[rows] = True
    with pq.ParquetWriter(out, source.schema_arrow) as writer:
        start = 0
        for batch in source.iter_batches(batch_size=65536):
            keep = mask[start:start + batch.num_rows]
            start += batch.num_rows
            if keep.any():
                writer.write_table(pa.Table.from_batches([batch.filter(pa.array(keep))]))


def _write(task):
    """Pass 2 over one file: writes its kept documents and returns the texts of the documents in
    ``capture`` (examples of the report). A file without duplicates is copied as it is."""
    index, path, out_path, corpus, keep, capture = task
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if keep.all() and not capture:
        shutil.copyfile(path, out_path)
        return index, {}
    fmt = corpus.format if corpus.format != "auto" else detect_format(path)
    tmp = out_path + ".tmp"
    captured, count = {}, 0
    try:
        if fmt == "parquet":
            rows = []
            for count, (text, row) in enumerate(iter_records(path, corpus), 1):
                rows.append(row)
                if count - 1 in capture:
                    captured[count - 1] = text
            if count == len(keep):
                _write_parquet(path, tmp, np.asarray(rows, dtype=np.int64)[keep])
        else:
            separator = {"line": "\n", "paragraph": "\n\n", "file": ""}[corpus.txt_mode] if fmt == "txt" else "\n"
            kept = keep.tolist()
            with _open_write(tmp, out_path) as f:
                for count, (text, record) in enumerate(iter_records(path, corpus), 1):
                    if count - 1 in capture:
                        captured[count - 1] = text
                    if count <= len(kept) and kept[count - 1]:
                        f.write(record)
                        f.write(separator)
        if count != len(keep):
            raise RuntimeError(f"{path} changed during the deduplication: {count} documents instead of {len(keep)}")
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return index, captured


def _workers(requested: int) -> int:
    if requested > 0:
        return requested
    try:
        return len(os.sched_getaffinity(0))  # the CPUs of the SLURM job
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def _map(function: Callable, tasks: list, workers: int) -> Iterator:
    """``function`` over ``tasks``, in worker processes when workers > 1; results in completion order."""
    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield function(task)
        return
    # spawn: forking a process that runs threads can deadlock the children. A worker that dies raises
    # BrokenProcessPool here, and the tasks not started yet are cancelled.
    pool = ProcessPoolExecutor(min(workers, len(tasks)), mp_context=multiprocessing.get_context("spawn"))
    try:
        for future in as_completed([pool.submit(function, task) for task in tasks]):
            yield future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _inside(path: str, directory: str) -> bool:
    return os.path.commonpath([path, directory]) == directory


def _check_output(directory: str, bases: Sequence[str]) -> None:
    directory = os.path.abspath(directory)
    for base in bases:
        if _inside(directory, base):
            raise ValueError(f"{directory} is inside {base}, where corpus.files looks for the corpus: the next "
                             "runs would read it with the corpus. Choose a directory outside it")
    if os.path.exists(directory) and (not os.path.isdir(directory) or os.listdir(directory)):
        raise ValueError(f"{directory} already exists and is not an empty directory: delete it or choose another one")


# =============================================================================
# Report
# =============================================================================


def _share(part: float, total: float) -> str:
    return f"{100.0 * part / total:.2f} %" if total else "0 %"


def _select_examples(status: np.ndarray, original: np.ndarray, count: int, seed: int) -> Dict[str, list]:
    """Groups to show: the most copied exact duplicates, the largest and some random groups of near
    duplicates. A group: (original, number removed, up to 2 removed documents)."""
    groups: Dict[str, list] = {"exact": [], "near_largest": [], "near_random": []}
    if count <= 0:
        return groups
    removed = np.flatnonzero(status == EXACT)
    if len(removed):
        heads, sizes = np.unique(original[removed], return_counts=True)
        for i in np.argsort(-sizes, kind="stable")[:count]:
            groups["exact"].append((int(heads[i]), int(sizes[i]), []))
    removed = np.flatnonzero(status == NEAR)
    if len(removed):
        heads, sizes = np.unique(original[removed], return_counts=True)
        largest = np.argsort(-sizes, kind="stable")[: max(1, count // 2)]
        rest = np.setdiff1d(np.arange(len(heads)), largest)
        rng = np.random.default_rng(seed)
        chosen = {"near_largest": largest,
                  "near_random": np.sort(rng.choice(rest, size=min(len(rest), count - len(largest)), replace=False))}
        selected = heads[np.concatenate(list(chosen.values()))]
        members = defaultdict(list)
        for doc in removed[np.isin(original[removed], selected)]:
            if len(members[int(original[doc])]) < 2:
                members[int(original[doc])].append(int(doc))
        for name, indices in chosen.items():
            for i in indices:
                groups[name].append((int(heads[i]), int(sizes[i]), members[int(heads[i])]))
    return groups


def _quote(text: Optional[str]) -> str:
    if text is None:
        return "> (not read)"
    text = text if len(text) <= EXAMPLE_CHARACTERS else text[:EXAMPLE_CHARACTERS] + " […]"
    return "\n".join("> " + line for line in text.splitlines() or [""])


def _write_examples(path: str, groups: Dict[str, list], texts: Dict[int, str], where: Callable[[int], str]) -> None:
    lines = ["# Duplicates removed by python -m drbert.dedup", ""]
    if groups["exact"]:
        lines += ["## Most copied exact duplicates", ""]
    for rank, (head, size, _) in enumerate(groups["exact"], 1):
        lines += [f"### {rank}. {size} {'copy' if size == 1 else 'copies'} removed of {where(head)}", "", _quote(texts.get(head)), ""]
    titles = {"near_largest": "Largest groups of near duplicates", "near_random": "Random groups of near duplicates"}
    for name, title in titles.items():
        if groups[name]:
            lines += [f"## {title}", ""]
        for rank, (head, size, members) in enumerate(groups[name], 1):
            lines += [f"### {rank}. {size} removed, kept: {where(head)}", "", _quote(texts.get(head)), ""]
            for member in members:
                lines += [f"Removed: {where(member)}", "", _quote(texts.get(member)), ""]
    if not any(groups.values()):
        lines += ["No duplicate found.", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# =============================================================================
# Run
# =============================================================================


def _corpus_duplicates(cfg: DedupConfig, files: List[str], relative: List[str], minhash: Optional[dict],
                       band_paths: List[Optional[str]], workers: int, t0: float):
    """Pass 1 (hashes of every document) then the duplicates: (status, original, characters, offsets),
    offsets[i] being the index of the first document of files[i]."""
    scans = [None] * len(files)
    tasks = [(i, path, relative[i], cfg.corpus, cfg.exact, minhash, band_paths[i]) for i, path in enumerate(files)]
    hashed = 0
    for done, result in enumerate(_map(_scan, tasks, workers), 1):
        scans[result[0]] = result
        hashed += int(result[2].sum())
        if done == len(files) or done % max(1, len(files) // 20) == 0:
            seconds = time.time() - t0
            log.info("Hashed %d/%d files, %s characters (%.1f min, %.1f M characters/s)", done, len(files),
                     human_count(hashed), seconds / 60, hashed / max(seconds, 1e-9) / 1e6)
    offsets = np.concatenate(([0], np.cumsum([len(scan[2]) for scan in scans]))).astype(np.int64)
    characters = np.concatenate([scan[2] for scan in scans])
    keys = np.concatenate([scan[1] for scan in scans]) if cfg.exact else None
    has_words = np.concatenate([scan[3] for scan in scans]) if cfg.near else None
    sizes = [scan[4] for scan in scans]
    del scans
    columns = _band_columns(band_paths, sizes, minhash["bands"], t0) if cfg.near else None
    status, original = find_duplicates(len(characters), keys, columns, has_words)
    return status, original, characters, offsets


def run_dedup(cfg: DedupConfig) -> dict:
    """Writes the corpus of ``cfg.corpus`` without its duplicates to ``cfg.output_dir``; returns the report."""
    if not cfg.output_dir:
        raise ValueError("dedup: output_dir is required")
    corpus = cfg.corpus
    ignored = [name for name, default in (("min_chars", 1), ("max_documents", None), ("max_characters", None),
                                          ("sample_rate", 1.0)) if getattr(corpus, name) != default]
    if ignored:
        log.warning("Ignored: corpus.%s (the whole corpus is deduplicated)", ", corpus.".join(ignored))
    files = expand_files(corpus.files)
    if not files:
        raise ValueError("dedup: corpus.files is empty")
    root = os.path.commonpath([os.path.dirname(os.path.abspath(f)) for f in files])
    relative = [os.path.relpath(os.path.abspath(f), root) for f in files]
    outputs = [os.path.join(cfg.output_dir, rel) for rel in relative]
    report_dir = cfg.report_dir or cfg.output_dir.rstrip("/\\") + "_report"
    bases = [glob_base(pattern) for pattern in corpus.files]
    for directory in (cfg.output_dir, report_dir):
        _check_output(directory, bases)
    out_abs, report_abs = os.path.abspath(cfg.output_dir), os.path.abspath(report_dir)
    if _inside(out_abs, report_abs) or _inside(report_abs, out_abs):
        raise ValueError("dedup: output_dir and report_dir must be two separate directories")
    workers = _workers(cfg.num_workers)

    minhash, curve, band_paths = None, None, [None] * len(files)
    if cfg.near:
        bands, rows = lsh_parameters(cfg.threshold, cfg.num_perm)
        minhash = dict(num_perm=cfg.num_perm, ngram=cfg.ngram, bands=bands, rows=rows, seed=cfg.seed,
                       normalize_numbers=cfg.normalize_numbers)
        curve = {f"{s:g}": round(float(detection_probability(s, bands, rows)), 4) for s in SIMILARITIES}
        log.info("MinHash: %d-grams of words, %d hash functions, %d bands of %d rows. Probability that a pair "
                 "is found, by Jaccard similarity: %s", cfg.ngram, cfg.num_perm, bands, rows,
                 ", ".join(f"{s}: {p:.2f}" for s, p in curve.items()))
        os.makedirs(os.path.join(report_dir, TMP_DIR), exist_ok=True)
        band_paths = [os.path.join(report_dir, TMP_DIR, f"{i:06d}.bin") for i in range(len(files))]
    os.makedirs(report_dir, exist_ok=True)
    log.info("Deduplicating %d file(s) under %s with %d process(es) -> %s", len(files), root, workers, cfg.output_dir)
    t0 = time.time()

    try:
        status, original, characters, offsets = _corpus_duplicates(cfg, files, relative, minhash, band_paths, workers, t0)
    except BaseException:
        shutil.rmtree(os.path.join(report_dir, TMP_DIR), ignore_errors=True)
        try:
            os.rmdir(report_dir)  # left empty: the run can be started again as it is
        except OSError:
            pass
        raise
    if cfg.near:
        shutil.rmtree(os.path.join(report_dir, TMP_DIR))

    # pass 2: the corpus without its duplicates
    groups = _select_examples(status, original, cfg.num_examples, cfg.seed)
    capture: Dict[int, set] = defaultdict(set)
    for doc in {doc for entries in groups.values() for head, _, members in entries for doc in [head, *members]}:
        file_index = int(np.searchsorted(offsets, doc, side="right")) - 1
        capture[file_index].add(doc - int(offsets[file_index]))
    tasks = [(i, path, outputs[i], corpus, status[offsets[i]:offsets[i + 1]] == KEPT, capture.get(i, set()))
             for i, path in enumerate(files)]
    texts: Dict[int, str] = {}
    for done, (i, captured) in enumerate(_map(_write, tasks, workers), 1):
        texts.update({int(offsets[i]) + local: text for local, text in captured.items()})
        if done == len(files) or done % max(1, len(files) // 20) == 0:
            log.info("Written %d/%d files (%.1f min)", done, len(files), (time.time() - t0) / 60)

    # report
    def where(doc: int) -> str:
        file_index = int(np.searchsorted(offsets, doc, side="right")) - 1
        return f"{relative[file_index]}, document {doc - int(offsets[file_index]) + 1}"

    def totals(mask) -> dict:
        return {"documents": int(mask.sum()), "characters": int(characters[mask].sum())}

    sources = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    per_file = []
    for i, rel in enumerate(relative):
        c = np.bincount(status[offsets[i]:offsets[i + 1]], minlength=3)
        per_file.append({"file": rel, "documents": int(c.sum()), "exact": int(c[EXACT]), "near": int(c[NEAR]),
                         "kept": int(c[KEPT])})
        sources[rel.split(os.sep)[0] if os.sep in rel else "."] += c
    n_docs, n_chars = len(status), int(characters.sum())
    report = {
        "corpus": {"files": len(files), "root": root, "documents": n_docs, "characters": n_chars},
        "output_dir": cfg.output_dir,
        "exact_duplicates": dict(totals(status == EXACT), groups=int(len(np.unique(original[status == EXACT])))),
        "near_duplicates": dict(totals(status == NEAR), groups=int(len(np.unique(original[status == NEAR])))),
        "kept": totals(status == KEPT),
        "minhash": None if minhash is None else dict(minhash, threshold=cfg.threshold, detection_probability=curve),
        "sources": {name: {"documents": int(c.sum()), "exact": int(c[EXACT]), "near": int(c[NEAR]), "kept": int(c[KEPT])}
                    for name, c in sorted(sources.items())},
        "files": per_file,
        "minutes": round((time.time() - t0) / 60, 2),
    }
    with open(os.path.join(report_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    _write_examples(os.path.join(report_dir, "examples.md"), groups, texts, where)

    log.info("Documents: %s (%s characters) in %d file(s)", human_count(n_docs), human_count(n_chars), len(files))
    for name in ("exact_duplicates", "near_duplicates", "kept"):
        part = report[name]
        log.info("%s: %s documents (%s), %s characters (%s)", name.replace("_", " ").capitalize(),
                 human_count(part["documents"]), _share(part["documents"], n_docs),
                 human_count(part["characters"]), _share(part["characters"], n_chars))
    if len(sources) > 1:
        for name, c in sorted(sources.items(), key=lambda item: -(item[1][EXACT] + item[1][NEAR]) / max(1, item[1].sum())):
            log.info("  %s: %s documents, %s removed (exact %s, near %s)", name, human_count(int(c.sum())),
                     _share(c[EXACT] + c[NEAR], c.sum()), _share(c[EXACT], c.sum()), _share(c[NEAR], c.sum()))
    log.info("Done in %.1f min. Report: %s", report["minutes"], report_dir)
    return report
