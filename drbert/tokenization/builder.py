"""Tokenizer training with the Hugging Face `tokenizers` library.

The default ``wordpiece`` recipe follows CamemBERTaV2: WordPiece, [PAD]/[CLS]/[SEP]/[UNK]/[MASK]
with ids 0..4, newline and tab tokens, emoji sequences split into single emojis, numbers
split into groups of (at most) two digits, French elisions (l', qu', lorsqu'...) kept as
single tokens with their apostrophe.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import List

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

from ..config import TokenizerTrainConfig, save_config
from ..data.readers import expand_files, iter_documents
from ..utils import get_logger
from .vocab import make_portable

log = get_logger()

# French elisions, matched only at a word boundary ("aujourd'hui" is left untouched).
ELISION_PATTERN = r"(?i:\b(?:jusqu|lorsqu|puisqu|quoiqu|presqu|qu|[cdjlmnst])['\x{2019}])"
PUNCTUATION_PATTERN = r"[\p{P}\p{S}]"
METASPACE = "\u2581"


def build_normalizer(cfg: TokenizerTrainConfig):
    steps = []
    if cfg.unicode_normalization != "none":
        steps.append(getattr(normalizers, cfg.unicode_normalization.upper())())
    steps.append(normalizers.Replace(Regex(r"\r\n?"), "\n"))
    # control characters (\t and \n excepted) and zero-width spaces / BOM
    steps.append(normalizers.Replace(Regex(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F\x{200B}\x{2060}\x{FEFF}]"), ""))
    if cfg.clean_emojis:  # zero-width joiners and variation selectors: emoji sequences -> single emojis
        steps.append(normalizers.Replace(Regex(r"[\x{200D}\x{FE0E}\x{FE0F}]"), ""))
    if cfg.normalize_apostrophes:
        steps.append(normalizers.Replace(Regex(r"[\x{2019}\x{02BC}]"), "'"))
    if not cfg.keep_newlines:
        steps.append(normalizers.Replace(Regex(r"[\n\t]"), " "))
    if cfg.strip_accents:
        steps += [normalizers.NFD(), normalizers.StripAccents(), normalizers.NFC()]
    if cfg.lowercase:
        steps.append(normalizers.Lowercase())
    return normalizers.Sequence(steps)


def build_pre_tokenizer(cfg: TokenizerTrainConfig):
    digits = rf"\d{{1,{cfg.max_digits}}}" if cfg.max_digits > 0 else None
    if cfg.type == "wordpiece":
        steps = []
        if cfg.keep_newlines:
            steps.append(pre_tokenizers.Split(Regex(r"[^\S\n\t]+"), behavior="removed"))
            steps.append(pre_tokenizers.Split(Regex(r"[\n\t]"), behavior="isolated"))
        else:
            steps.append(pre_tokenizers.WhitespaceSplit())
        alternatives = []
        if cfg.split_elisions:
            alternatives.append(ELISION_PATTERN)
        if digits:
            alternatives.append(digits)
        if cfg.split_punctuation:
            alternatives.append(PUNCTUATION_PATTERN)
        if alternatives:
            steps.append(pre_tokenizers.Split(Regex("|".join(alternatives)), behavior="isolated"))
        return pre_tokenizers.Sequence(steps)
    if cfg.type in ("unigram", "bpe"):  # SentencePiece-like (DeBERTaV3)
        steps = [pre_tokenizers.Metaspace(replacement=METASPACE, prepend_scheme="always", split=True)]
        alternatives = []
        if cfg.keep_newlines:
            alternatives.append(r"[\n\t]")
        if digits:
            alternatives.append(digits)
        if alternatives:
            steps.append(pre_tokenizers.Split(Regex("|".join(alternatives)), behavior="isolated"))
        return pre_tokenizers.Sequence(steps)
    # byte-level BPE (RoBERTa / ModernBERT-like)
    steps = []
    if digits:
        steps.append(pre_tokenizers.Split(Regex(digits), behavior="isolated"))
    steps.append(pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True))
    return pre_tokenizers.Sequence(steps)


def build_tokenizer_and_trainer(cfg: TokenizerTrainConfig):
    specials = cfg.special_tokens.ordered()
    unk = cfg.special_tokens.unk
    vocab_size = cfg.vocab_size - cfg.num_reserved_tokens
    initial_alphabet = ["\n", "\t"] if cfg.keep_newlines else []
    if cfg.type == "wordpiece":
        tok = Tokenizer(models.WordPiece(unk_token=unk, continuing_subword_prefix="##", max_input_chars_per_word=100))
        trainer = trainers.WordPieceTrainer(
            vocab_size=vocab_size,
            min_frequency=cfg.min_frequency,
            special_tokens=specials,
            limit_alphabet=cfg.limit_alphabet,
            initial_alphabet=initial_alphabet,
            continuing_subword_prefix="##",
            show_progress=True,
        )
        tok.decoder = decoders.WordPiece(prefix="##")
    elif cfg.type == "unigram":
        tok = Tokenizer(models.Unigram())
        trainer = trainers.UnigramTrainer(
            vocab_size=vocab_size,
            special_tokens=specials,
            unk_token=unk,
            initial_alphabet=initial_alphabet,
            shrinking_factor=0.75,
            max_piece_length=16,
            n_sub_iterations=2,
            show_progress=True,
        )
        tok.decoder = decoders.Metaspace(replacement=METASPACE, prepend_scheme="always", split=True)
    elif cfg.type == "bpe":
        tok = Tokenizer(models.BPE(unk_token=unk))
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=cfg.min_frequency,
            special_tokens=specials,
            limit_alphabet=cfg.limit_alphabet,
            initial_alphabet=initial_alphabet,
            show_progress=True,
        )
        tok.decoder = decoders.Metaspace(replacement=METASPACE, prepend_scheme="always", split=True)
    else:  # bytelevel_bpe
        tok = Tokenizer(models.BPE())
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=cfg.min_frequency,
            special_tokens=specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        tok.decoder = decoders.ByteLevel()
    tok.normalizer = build_normalizer(cfg)
    tok.pre_tokenizer = build_pre_tokenizer(cfg)
    return tok, trainer


def _add_post_processor(tok: Tokenizer, cfg: TokenizerTrainConfig) -> None:
    cls_tok, sep_tok = cfg.special_tokens.cls, cfg.special_tokens.sep
    tok.post_processor = processors.TemplateProcessing(
        single=f"{cls_tok} $A {sep_tok}",
        pair=f"{cls_tok} $A {sep_tok} $B:1 {sep_tok}:1",
        special_tokens=[(cls_tok, tok.token_to_id(cls_tok)), (sep_tok, tok.token_to_id(sep_tok))],
    )


def tokenizer_stats(tok: Tokenizer, texts: List[str], unk_id: int) -> dict:
    """Fertility (tokens per whitespace-separated word) and unknown-token rate on a sample."""
    n_words = sum(len(t.split()) for t in texts)
    encodings = tok.encode_batch(texts, add_special_tokens=False)
    n_tokens = sum(len(e.ids) for e in encodings)
    n_unk = sum(e.ids.count(unk_id) for e in encodings)
    return {
        "sample_documents": len(texts),
        "tokens_per_word": n_tokens / max(n_words, 1),
        "unk_rate": n_unk / max(n_tokens, 1),
    }


def train_tokenizer(cfg: TokenizerTrainConfig) -> Path:
    from transformers import PreTrainedTokenizerFast

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = expand_files(cfg.corpus.files)
    log.info("Training a %s tokenizer (vocab %d) on %d file(s)", cfg.type, cfg.vocab_size, len(files))
    tok, trainer = build_tokenizer_and_trainer(cfg)

    t0 = time.time()
    counter = {"docs": 0, "chars": 0}

    def texts():
        for text in iter_documents(cfg.corpus, files):
            counter["docs"] += 1
            counter["chars"] += len(text)
            yield text

    tok.train_from_iterator(texts(), trainer=trainer)
    log.info(
        "Trained on %d documents / %.2f GB of text in %.1f min",
        counter["docs"], counter["chars"] / 1e9, (time.time() - t0) / 60,
    )

    expected = cfg.special_tokens.ordered()
    for i, token in enumerate(expected):
        if tok.token_to_id(token) != i:
            raise RuntimeError(f"Special token {token} got id {tok.token_to_id(token)} instead of {i}")
    if cfg.num_reserved_tokens:
        tok.add_special_tokens([f"[unused{i}]" for i in range(cfg.num_reserved_tokens)])
    _add_post_processor(tok, cfg)

    special = cfg.special_tokens
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token=special.pad,
        cls_token=special.cls,
        sep_token=special.sep,
        unk_token=special.unk,
        mask_token=special.mask,
        bos_token=special.cls,
        eos_token=special.sep,
        model_max_length=cfg.model_max_length,
        padding_side="right",
    )
    hf_tok.save_pretrained(str(out))
    make_portable(out)
    save_config(cfg, out / "drbert_tokenizer_config.yaml")

    sample = []
    for text in iter_documents(cfg.corpus, files):
        sample.append(text)
        if len(sample) >= 2000:
            break
    stats = {"vocab_size": tok.get_vocab_size(with_added_tokens=True), "type": cfg.type}
    stats.update(tokenizer_stats(tok, sample, tok.token_to_id(special.unk)))
    with open(out / "drbert_tokenizer_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    log.info("Tokenizer saved to %s | %s", out, json.dumps(stats))
    if sample:
        example = sample[0][:200]
        log.info("Example: %r -> %s", example, tok.encode(example).tokens[:40])
    return out
