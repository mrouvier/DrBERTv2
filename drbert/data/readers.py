"""Readers for raw text corpora (txt, jsonl, parquet; optionally gzip-compressed)."""
from __future__ import annotations

import glob
import gzip
import io
import json
import os
import random
from typing import Iterable, Iterator, List, Optional

from ..config import CorpusConfig


def expand_files(patterns: Iterable[str]) -> List[str]:
    """Expand glob patterns (``**`` allowed) into a sorted, de-duplicated file list."""
    files: List[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern, recursive=True))
        if not matches and os.path.isfile(pattern):
            matches = [pattern]
        if not matches:
            raise FileNotFoundError(f"No file matches '{pattern}'")
        files.extend(m for m in matches if os.path.isfile(m))
    seen = set()
    unique = []
    for f in files:
        if f not in seen:
            seen.add(f)
            unique.append(f)
    return unique


def detect_format(path: str) -> str:
    name = path.lower()
    for suffix in (".gz", ".zst"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    if name.endswith((".jsonl", ".json", ".ndjson")):
        return "jsonl"
    if name.endswith(".parquet"):
        return "parquet"
    return "txt"


def _open_text(path: str):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace")
    if path.endswith(".zst"):
        try:
            import zstandard
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Reading .zst files requires the `zstandard` package") from exc
        stream = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
        return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _iter_txt(path: str, mode: str) -> Iterator[str]:
    with _open_text(path) as f:
        if mode == "file":
            text = f.read()
            if text.strip():
                yield text
        elif mode == "line":
            for line in f:
                line = line.rstrip("\r\n")
                if line.strip():
                    yield line
        else:  # paragraph: documents separated by blank lines
            buffer: List[str] = []
            for line in f:
                line = line.rstrip("\r\n")
                if line.strip():
                    buffer.append(line)
                elif buffer:
                    yield "\n".join(buffer)
                    buffer = []
            if buffer:
                yield "\n".join(buffer)


def _iter_jsonl(path: str, field: str) -> Iterator[str]:
    with _open_text(path) as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            text = obj.get(field) if isinstance(obj, dict) else None
            if isinstance(text, str) and text:
                yield text


def _iter_parquet(path: str, field: str) -> Iterator[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Reading parquet files requires `pyarrow`") from exc
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(columns=[field], batch_size=4096):
        for text in batch.column(0).to_pylist():
            if isinstance(text, str) and text:
                yield text


def iter_file(path: str, cfg: CorpusConfig) -> Iterator[str]:
    fmt = cfg.format if cfg.format != "auto" else detect_format(path)
    if fmt == "txt":
        return _iter_txt(path, cfg.txt_mode)
    if fmt == "jsonl":
        return _iter_jsonl(path, cfg.text_field)
    return _iter_parquet(path, cfg.text_field)


def iter_documents(cfg: CorpusConfig, files: Optional[List[str]] = None) -> Iterator[str]:
    """Yield documents, applying min_chars / sample_rate / max_documents / max_characters."""
    rng = random.Random(cfg.seed)
    n_docs = 0
    n_chars = 0
    for path in files if files is not None else expand_files(cfg.files):
        for text in iter_file(path, cfg):
            if len(text) < cfg.min_chars:
                continue
            if cfg.sample_rate < 1.0 and rng.random() >= cfg.sample_rate:
                continue
            yield text
            n_docs += 1
            n_chars += len(text)
            if cfg.max_documents is not None and n_docs >= cfg.max_documents:
                return
            if cfg.max_characters is not None and n_chars >= cfg.max_characters:
                return


def batched(iterable: Iterable, size: int) -> Iterator[list]:
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
