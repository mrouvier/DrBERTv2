"""Vocabulary information needed by masking and the objectives."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

# The generic fast tokenizer of transformers (the class of this toolkit's tokenizers), as
# tokenizer_config.json names it. transformers 5 writes "TokenizersBackend", a name that
# AutoTokenizer of transformers 4 does not know (DrBenchmark needs transformers < 5).
GENERIC_TOKENIZER_CLASSES = ("PreTrainedTokenizerFast", "TokenizersBackend")


def _tokenizer_class(path):
    config = Path(path) / "tokenizer_config.json"
    if not config.is_file():
        return None
    return json.loads(config.read_text(encoding="utf-8")).get("tokenizer_class")


def _is_local_path(path: str) -> bool:
    """A path of the disk, which no name of the HuggingFace Hub (`name`, `namespace/name`) can be."""
    return os.path.isabs(path) or path.startswith((".", "~")) or path.count("/") > 1


def load_tokenizer(path):
    """A fast tokenizer, whichever version of transformers saved it: the generic class is loaded by name."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    path = str(path)
    if _is_local_path(path) and not os.path.isdir(path):
        # transformers would take the path for a name of the Hub, and only say that this name is malformed
        raise FileNotFoundError(
            f"Tokenizer directory not found: {path}. It is the `tokenizer` of the config, the output_dir of drbert.train_tokenizer"
        )
    if _tokenizer_class(path) in GENERIC_TOKENIZER_CLASSES:
        return PreTrainedTokenizerFast.from_pretrained(path)
    return AutoTokenizer.from_pretrained(path, use_fast=True)


def make_portable(directory) -> None:
    """Name the generic class in tokenizer_config.json as both transformers 4 and 5 load it with AutoTokenizer."""
    path = Path(directory) / "tokenizer_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("tokenizer_class") == "TokenizersBackend":
        config["tokenizer_class"] = "PreTrainedTokenizerFast"
        path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass
class VocabInfo:
    size: int  # len(tokenizer), added tokens included
    pad_id: int
    cls_id: int
    sep_id: int
    mask_id: int
    unk_id: int
    special_ids: List[int] = field(default_factory=list)
    word_start: List[bool] = field(default_factory=list)  # token id -> starts a new word
    path: str = ""
    fingerprint: str = ""  # hash of the vocabulary (token -> id): the masking tables check they match it

    @classmethod
    def from_pretrained(cls, path: str) -> "VocabInfo":
        """Load from any Hugging Face *fast* tokenizer directory (ours or e.g. camembertav2-base)."""
        if not path:
            raise ValueError("No tokenizer path given (set `tokenizer:` in the config)")
        tok = load_tokenizer(path)
        if not tok.is_fast:
            raise ValueError(f"{path}: a fast tokenizer (tokenizer.json) is required")
        for name in ("pad_token", "cls_token", "sep_token", "mask_token"):
            if getattr(tok, name) is None:
                raise ValueError(f"{path}: the tokenizer has no {name}")
        size = len(tok)
        special = set(tok.all_special_ids)
        for idx, added in tok.added_tokens_decoder.items():
            if getattr(added, "special", False):
                special.add(idx)
        return cls(
            size=size,
            pad_id=tok.pad_token_id,
            cls_id=tok.cls_token_id,
            sep_id=tok.sep_token_id,
            mask_id=tok.mask_token_id,
            unk_id=tok.unk_token_id if tok.unk_token_id is not None else -1,
            special_ids=sorted(i for i in special if i is not None and 0 <= i < size),
            word_start=_word_start_table(tok, size, special),
            path=str(path),
            fingerprint=vocabulary_fingerprint(tok),
        )


def vocabulary_fingerprint(tok) -> str:
    items = sorted(tok.get_vocab().items(), key=lambda item: item[1])
    return hashlib.sha1(json.dumps(items, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _word_start_table(tok, size: int, special: set) -> List[bool]:
    """For whole-word masking: does token ``i`` start a new word?"""
    backend = json.loads(tok.backend_tokenizer.to_str())
    model_type = backend.get("model", {}).get("type", "")
    pre_tokenizer = json.dumps(backend.get("pre_tokenizer") or {})
    id_to_token = {i: t for t, i in tok.get_vocab().items()}

    if model_type == "WordPiece":
        prefix = backend["model"].get("continuing_subword_prefix") or "##"

        def starts(t: str) -> bool:
            return not t.startswith(prefix)

    elif "Metaspace" in pre_tokenizer:

        def starts(t: str) -> bool:
            return t.startswith("▁")

    elif "ByteLevel" in pre_tokenizer:

        def starts(t: str) -> bool:
            return t.startswith("Ġ") or t in ("Ċ", "ĉ")  # Ġ, Ċ (\n), ĉ (\t)

    else:

        def starts(t: str) -> bool:
            return True

    table = []
    for i in range(size):
        token = id_to_token.get(i)
        table.append(True if (token is None or i in special) else starts(token))
    return table
