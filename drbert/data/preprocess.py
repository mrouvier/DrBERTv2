"""Tokenize a raw corpus into a flat binary token stream (memory-mappable).

Output for a prefix P:
  P.bin   token ids (uint16 if the vocabulary fits, else uint32), documents concatenated,
          each followed by [SEP] (data.append_sep)
  P.idx   int64 document offsets (num_docs + 1 values)
  P.json  metadata (dtype, counts, tokenizer)
"""
from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..config import PreprocessConfig
from ..tokenization.vocab import VocabInfo
from ..utils import get_logger, human_count
from .readers import batched, expand_files, iter_documents

log = get_logger()


class TokenFileWriter:
    def __init__(self, prefix: str, dtype):
        self.prefix = prefix
        self.dtype = np.dtype(dtype)
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        self._bin = open(prefix + ".bin.tmp", "wb")
        self._idx = open(prefix + ".idx.tmp", "wb")
        np.zeros(1, dtype=np.int64).tofile(self._idx)
        self.num_tokens = 0
        self.num_docs = 0

    def add(self, docs: List[List[int]]) -> None:
        if not docs:
            return
        lengths = np.fromiter((len(d) for d in docs), dtype=np.int64, count=len(docs))
        total = int(lengths.sum())
        flat = np.fromiter(itertools.chain.from_iterable(docs), dtype=self.dtype, count=total)
        flat.tofile(self._bin)
        (self.num_tokens + np.cumsum(lengths)).astype(np.int64).tofile(self._idx)
        self.num_tokens += total
        self.num_docs += len(docs)

    def close(self, meta: dict) -> None:
        self._bin.close()
        self._idx.close()
        os.replace(self.prefix + ".bin.tmp", self.prefix + ".bin")
        os.replace(self.prefix + ".idx.tmp", self.prefix + ".idx")
        meta = dict(meta, dtype=self.dtype.name, num_tokens=self.num_tokens, num_docs=self.num_docs)
        with open(self.prefix + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def run_preprocess(cfg: PreprocessConfig, shard_index: int = 0, num_shards: int = 1) -> List[str]:
    from tokenizers import Tokenizer

    tok_file = Path(cfg.tokenizer) / "tokenizer.json"
    if not tok_file.is_file():
        raise FileNotFoundError(f"{tok_file} not found (train the tokenizer first)")
    tok = Tokenizer.from_file(str(tok_file))
    tok.no_padding()
    tok.no_truncation()
    vocab = VocabInfo.from_pretrained(cfg.tokenizer)
    dtype = np.uint16 if vocab.size <= 65536 else np.uint32
    encode = getattr(tok, "encode_batch_fast", tok.encode_batch)

    files = expand_files(cfg.corpus.files)
    prefix = cfg.output_prefix
    if num_shards > 1:
        files = files[shard_index::num_shards]
        prefix = f"{prefix}_{shard_index:05d}"
    if not files:
        raise ValueError(f"Shard {shard_index}/{num_shards} has no input file")
    log.info("Preprocessing %d file(s) -> %s.{bin,idx,json} (%s)", len(files), prefix, np.dtype(dtype).name)

    train_writer = TokenFileWriter(prefix, dtype)
    valid_writer: Optional[TokenFileWriter] = TokenFileWriter(prefix + "_valid", dtype) if cfg.valid_every > 0 else None
    t0 = time.time()
    doc_counter = 0
    n_chars = 0
    for i, batch in enumerate(batched(iter_documents(cfg.corpus, files), cfg.batch_size)):
        encodings = encode(batch, add_special_tokens=False)
        train_docs, valid_docs = [], []
        for text, enc in zip(batch, encodings):
            ids = enc.ids
            if len(ids) < cfg.min_tokens:
                continue
            if cfg.append_sep:
                ids.append(vocab.sep_id)
            if valid_writer is not None and doc_counter % cfg.valid_every == cfg.valid_every - 1:
                valid_docs.append(ids)
            else:
                train_docs.append(ids)
            doc_counter += 1
            n_chars += len(text)
        train_writer.add(train_docs)
        if valid_writer is not None:
            valid_writer.add(valid_docs)
        if (i + 1) % cfg.log_every == 0:
            elapsed = time.time() - t0
            log.info(
                "%s docs | %s tokens | %.1f MB/s of text",
                human_count(doc_counter), human_count(train_writer.num_tokens), n_chars / 1e6 / max(elapsed, 1e-6),
            )
    meta = {"tokenizer": str(cfg.tokenizer), "vocab_size": vocab.size, "append_sep": cfg.append_sep, "files": files}
    train_writer.close(meta)
    outputs = [prefix]
    if valid_writer is not None:
        valid_writer.close(meta)
        outputs.append(prefix + "_valid")
    log.info(
        "Done in %.1f min: %s documents, %s tokens (train) %s",
        (time.time() - t0) / 60, human_count(train_writer.num_docs), human_count(train_writer.num_tokens),
        f"| {human_count(valid_writer.num_tokens)} tokens (valid)" if valid_writer is not None else "",
    )
    return outputs
