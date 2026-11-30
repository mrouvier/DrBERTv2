"""Vocabulary information needed by masking and the objectives."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List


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

    @classmethod
    def from_pretrained(cls, path: str) -> "VocabInfo":
        """Load from any Hugging Face *fast* tokenizer directory (ours or e.g. camembertav2-base)."""
        from transformers import AutoTokenizer

        if not path:
            raise ValueError("No tokenizer path given (set `tokenizer:` in the config)")
        tok = AutoTokenizer.from_pretrained(path, use_fast=True)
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
        )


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
