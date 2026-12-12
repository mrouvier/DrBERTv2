"""Masking tables of the pmi, difference and domain_pmi strategies (``python -m drbert.masking_vocab``).

A table lists n-gram keys (see ngrams.py) with their length in words and a weight:
  pmi         n-grams (min_ngram..max_ngram) of highest PMI_n, the same top share of each length; weight 1
              (units are sampled uniformly, as in Levine et al. 2021);
  difference  words with a weight = rank of their cosine to the nearest anchor (Wilf et al. 2023), the
              anchors being the words of highest TF-ICF; or, without semantic anchors, rank of their own TF-ICF;
  domain_pmi  n-grams of highest S = (pmi_weight x rank(PMI_n) + domain_weight x rank(domain score)) / sum of
              the weights, with weight S, plus the words, whose PMI rank is set to 0.5.
Ranks are percentiles in (0, 1], computed within each length; a word absent from the table weighs 0.5 (the median).
The domain score of an n-gram is log((p_domain + e) / (p_reference + e)), p = count / n-grams of that length,
e = 1 / n-grams of that length in the reference (one pseudo-occurrence); with a word-frequency file as
reference, the score of an n-gram is the mean of the scores of its words.
"""
from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config import (ConfigError, DifferenceMaskingConfig, DomainPMIMaskingConfig, MaskingConfig, PMIMaskingConfig,
                      PretrainConfig)
from ..tokenization.vocab import VocabInfo, load_tokenizer
from ..utils import get_logger, human_count
from .dataset import resolve_sources
from .ngrams import (NgramCounts, blank_token_ids, count_ngrams, count_reference_ngrams, frequency_file_counts,
                     ngram_texts)

log = get_logger()

TABLE_FORMAT = "drbert-masking-table"
DEFAULT_WEIGHT = 0.5  # weight of the words absent from a table: the median rank
FREQUENCY_FILE_SUFFIXES = (".tsv", ".txt", ".json", ".csv")


# =============================================================================
# Scores
# =============================================================================


def percentile_ranks(values: np.ndarray) -> np.ndarray:
    """Rank of each value / number of values, in (0, 1]; equal values share their mean rank."""
    values = np.asarray(values)
    size = len(values)
    if size == 0:
        return np.zeros(0)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    new = np.ones(size, dtype=bool)
    new[1:] = ordered[1:] != ordered[:-1]
    group = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], size)
    ranks = np.empty(size)
    ranks[order] = ((starts + 1 + ends) / 2.0)[group]
    return ranks / size


def pmi_statistics(counts: NgramCounts, max_n: int) -> Dict[int, np.ndarray]:
    """PMI_n (Levine et al. 2021) of every counted n-gram, n = 2..max_n:
    log p(w1..wn) - max over the segmentations into >= 2 contiguous spans of sum log p(span),
    p = count / number of n-grams of that length. NaN when a span was not counted.

    Dynamic programming over lengths: a segmentation is a first span w1..wk followed by any segmentation of
    the rest (itself included), whose best score the suffix (n-1)-gram already holds."""
    totals = counts.totals
    unigrams = counts.levels[1]
    with np.errstate(divide="ignore"):
        logp = np.log(np.asarray(unigrams.counts, dtype=np.float64) / max(totals[1], 1))
    prefix_logp = logp[:, None]  # log p of the prefixes of length 1..n
    suffix_best = logp[:, None]  # best segmentation score (identity included) of the suffixes of length 1..n
    out = {}
    for n in range(2, max_n + 1):
        level, previous = counts.levels[n], counts.levels[n - 1]
        if len(level) == 0:
            out[n] = np.zeros(0)
            prefix_logp = suffix_best = np.zeros((0, n))
            continue
        ip, is_ = previous.lookup(np.asarray(level.prefix)), previous.lookup(np.asarray(level.suffix))
        found = (ip >= 0) & (is_ >= 0)
        prefixes = prefix_logp[np.maximum(ip, 0)]
        suffixes = suffix_best[np.maximum(is_, 0)]
        prefixes[~found] = np.nan
        suffixes[~found] = np.nan
        best = (prefixes + suffixes[:, ::-1]).max(axis=1)  # first span of length k + best of the n - k others
        with np.errstate(divide="ignore"):
            logp = np.log(np.asarray(level.counts, dtype=np.float64) / max(totals[n], 1))
        out[n] = logp - best
        prefix_logp = np.concatenate([prefixes, logp[:, None]], axis=1)
        suffix_best = np.concatenate([suffixes, np.maximum(logp, best)[:, None]], axis=1)
    return out


def _gather(values: np.ndarray, index: np.ndarray, default: float) -> np.ndarray:
    """values[index], ``default`` where index < 0 (``values`` may be empty)."""
    if len(values) == 0:
        return np.full(len(index), default, dtype=np.float64)
    return np.where(index >= 0, values[np.maximum(index, 0)], default)


def domain_scores(domain: NgramCounts, reference: NgramCounts, max_n: int) -> Dict[int, np.ndarray]:
    """log((p_domain + e) / (p_reference + e)) of every counted n-gram, n = 1..max_n (see the module docstring)."""
    out = {}
    word_scores = None  # (M, n) scores of the words of each n-gram, for the lengths the reference lacks
    for n in range(1, max_n + 1):
        level = domain.levels[n]
        ref = reference.levels.get(n)
        if ref is not None and reference.totals[n] > 0:
            index = ref.lookup(np.asarray(level.keys))
            ref_counts = _gather(np.asarray(ref.counts, dtype=np.float64), index, 0.0)
            eps = 1.0 / reference.totals[n]
            p_domain = np.asarray(level.counts, dtype=np.float64) / max(domain.totals[n], 1)
            out[n] = np.log((p_domain + eps) / (ref_counts / reference.totals[n] + eps))
            if n == 1:
                word_scores = out[1][:, None]
            continue
        if n == 1:
            raise ValueError("the reference frequencies have no word counts")
        previous = domain.levels[n - 1]
        ip, is_ = previous.lookup(np.asarray(level.prefix)), previous.lookup(np.asarray(level.suffix))
        prefixes = word_scores[np.maximum(ip, 0)]
        last = word_scores[np.maximum(is_, 0)][:, -1:]
        word_scores = np.concatenate([prefixes, last], axis=1)
        word_scores[(ip < 0) | (is_ < 0)] = np.nan
        out[n] = word_scores.mean(axis=1)
    return out


# =============================================================================
# Tables
# =============================================================================


@dataclass
class MaskingTable:
    keys: np.ndarray  # int64, sorted
    lengths: np.ndarray  # int8, words per entry
    weights: np.ndarray  # float32
    meta: dict

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "wb") as f:
            np.savez(f, keys=self.keys, lengths=self.lengths, weights=self.weights,
                     meta=np.array(json.dumps(self.meta, ensure_ascii=False)))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "MaskingTable":
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Masking table {path} not found: build it with `python -m drbert.masking_vocab --config <config>`"
            )
        with np.load(path, allow_pickle=False) as f:
            table = cls(f["keys"], f["lengths"], f["weights"], json.loads(str(f["meta"])))
        if table.meta.get("format") != TABLE_FORMAT:
            raise ValueError(f"{path} is not a masking table written by drbert.masking_vocab")
        return table

    def check(self, cfg: MaskingConfig, vocab: VocabInfo) -> None:
        """Raise if the table was not built for this strategy, these settings and this tokenizer."""
        path = cfg.vocabulary_path
        rebuild = "rebuild it with `python -m drbert.masking_vocab --config <config>` or change masking.vocabulary_path"
        if self.meta["strategy"] != cfg.strategy:
            raise ConfigError(f"{path} was built for masking.strategy={self.meta['strategy']}, not {cfg.strategy}: {rebuild}")
        expected, built = cfg.build_parameters(), self.meta["parameters"]
        changed = sorted(k for k in set(expected) | set(built) if expected.get(k) != built.get(k))
        if changed:
            detail = ", ".join(f"{k}: {built.get(k)!r} -> {expected.get(k)!r}" for k in changed)
            raise ConfigError(f"{path} was built with other settings ({detail}): {rebuild}")
        tok = self.meta["tokenizer"]
        if tok["size"] != vocab.size or (tok.get("fingerprint") and vocab.fingerprint and tok["fingerprint"] != vocab.fingerprint):
            raise ConfigError(f"{path} was built with another tokenizer ({tok['path']}) than {vocab.path}: {rebuild}")


def _table(keys_by_entry: List[np.ndarray], lengths: List[np.ndarray], weights: List[np.ndarray], meta: dict) -> MaskingTable:
    keys = np.concatenate(keys_by_entry).astype(np.int64)
    length = np.concatenate(lengths).astype(np.int8)
    weight = np.concatenate(weights).astype(np.float32)
    order = np.argsort(keys, kind="stable")
    keys, length, weight = keys[order], length[order], weight[order]
    duplicate = np.zeros(len(keys), dtype=bool)
    duplicate[1:] = keys[1:] == keys[:-1]
    if duplicate.any():  # two n-grams of different lengths with the same 62-bit key: probability ~1e-7
        log.warning("%d key collision(s) between lengths: entries dropped", int(duplicate.sum()))
        keys, length, weight = keys[~duplicate], length[~duplicate], weight[~duplicate]
    meta["entries"] = {str(n): int((length == n).sum()) for n in np.unique(length)}
    return MaskingTable(keys, length, weight, meta)


def _ngram_candidates(counts: NgramCounts, pmi: Dict[int, np.ndarray], min_ngram: int, max_ngram: int,
                      min_frequency: int) -> List[Tuple[int, np.ndarray]]:
    out = []
    for n in range(min_ngram, max_ngram + 1):
        level = counts.levels[n]
        keep = (np.asarray(level.counts) >= min_frequency) & np.isfinite(pmi[n])
        out.append((n, np.flatnonzero(keep)))
    return out


def pmi_table(domain: NgramCounts, cfg: PMIMaskingConfig) -> Tuple[MaskingTable, Dict]:
    pmi = pmi_statistics(domain, cfg.max_ngram)
    rows = []
    for n, index in _ngram_candidates(domain, pmi, cfg.min_ngram, cfg.max_ngram, cfg.min_frequency):
        rows.append((np.full(len(index), n), index, percentile_ranks(pmi[n][index]), pmi[n][index]))
    n_all, index_all, rank_all, pmi_all = (np.concatenate(c) for c in zip(*rows))
    order = np.lexsort((-pmi_all, -rank_all))[: cfg.vocabulary_size]
    picked = {"n": n_all[order], "index": index_all[order], "pmi": pmi_all[order]}
    table = _table([_keys_of(domain, picked["n"], picked["index"])], [picked["n"]], [np.ones(len(order))], {})
    return table, picked


def _keys_of(counts: NgramCounts, ns: np.ndarray, index: np.ndarray) -> np.ndarray:
    keys = np.zeros(len(index), dtype=np.int64)
    for n in np.unique(ns):
        rows = ns == n
        keys[rows] = np.asarray(counts.levels[int(n)].keys)[index[rows]]
    return keys


def domain_pmi_table(domain: NgramCounts, reference: NgramCounts, cfg: DomainPMIMaskingConfig) -> Tuple[MaskingTable, Dict]:
    pmi = pmi_statistics(domain, cfg.max_ngram)
    dom = domain_scores(domain, reference, cfg.max_ngram)
    total_weight = cfg.pmi_weight + cfg.domain_weight
    rows = []
    for n, index in _ngram_candidates(domain, pmi, cfg.min_ngram, cfg.max_ngram, cfg.min_frequency):
        domain_rank = percentile_ranks(np.nan_to_num(dom[n][index], nan=-np.inf))
        score = (cfg.pmi_weight * percentile_ranks(pmi[n][index]) + cfg.domain_weight * domain_rank) / total_weight
        rows.append((np.full(len(index), n), index, score, pmi[n][index], dom[n][index]))
    n_all, index_all, score_all, pmi_all, dom_all = (np.concatenate(c) for c in zip(*rows))
    order = np.lexsort((-pmi_all, -score_all))[: cfg.vocabulary_size]
    picked = {"n": n_all[order], "index": index_all[order], "score": score_all[order], "pmi": pmi_all[order],
              "domain": dom_all[order]}
    words = np.flatnonzero(np.asarray(domain.levels[1].counts) >= cfg.min_frequency)
    word_score = (cfg.pmi_weight * DEFAULT_WEIGHT + cfg.domain_weight * percentile_ranks(dom[1][words])) / total_weight
    table = _table(
        [_keys_of(domain, picked["n"], picked["index"]), np.asarray(domain.levels[1].keys)[words]],
        [picked["n"], np.ones(len(words))],
        [picked["score"], word_score],
        {},
    )
    picked["words"] = {"index": words, "score": word_score, "domain": dom[1][words]}
    return table, picked


def embed_words(texts: List[str], model_name: str, batch_size: int = 256, max_length: int = 32) -> np.ndarray:
    """L2-normalised embeddings of isolated words by a frozen encoder: mean of its last hidden states over the
    word's tokens (special tokens excluded), as the Difference-Masking code embeds words alone with a frozen BERT."""
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    log.info("Embedding %s words with %s on %s", human_count(len(texts)), model_name, device)
    vectors = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], padding=True, truncation=True, max_length=max_length,
                            return_tensors="pt", return_special_tokens_mask=True)
            special = enc.pop("special_tokens_mask").bool().to(device)
            enc = {k: v.to(device) for k, v in enc.items()}
            hidden = model(**enc).last_hidden_state.float()
            attended = enc["attention_mask"].bool()
            keep = attended & ~special
            keep = torch.where(keep.any(1, keepdim=True), keep, attended)
            mean = (hidden * keep.unsqueeze(-1)).sum(1) / keep.sum(1, keepdim=True)
            vectors.append(F.normalize(mean, dim=-1).cpu())
    return torch.cat(vectors).numpy()


def difference_table(domain: NgramCounts, reference: NgramCounts, cfg: DifferenceMaskingConfig, tokenizer,
                     vocab: VocabInfo) -> Tuple[MaskingTable, Dict]:
    level = domain.levels[1]
    counts = np.asarray(level.counts)
    tficf = domain_scores(domain, reference, 1)[1]
    words = np.flatnonzero(counts >= cfg.min_frequency)
    if not cfg.use_semantic_anchors:
        weight = percentile_ranks(tficf[words])
        table = _table([np.asarray(level.keys)[words]], [np.ones(len(words))], [weight], {})
        return table, {"index": words, "weight": weight, "tficf": tficf[words]}
    by_tficf = words[np.lexsort((-counts[words], -tficf[words]))]
    anchors = by_tficf[: cfg.num_anchors]
    frequent = words[np.argsort(-counts[words], kind="stable")[: cfg.embedded_words]]
    embedded = np.union1d(frequent, anchors)
    texts = ngram_texts(domain, 1, embedded, tokenizer, vocab)
    vectors = torch.from_numpy(embed_words(texts, cfg.embedding_model))
    anchor_vectors = vectors[torch.from_numpy(np.searchsorted(embedded, anchors))]
    similarity = torch.cat([(chunk @ anchor_vectors.T).max(1).values for chunk in vectors.split(8192)]).numpy()
    similarity = np.round(np.minimum(similarity, 1.0), 6)  # an anchor is at 1, whatever the rounding
    weight = percentile_ranks(similarity)
    table = _table([np.asarray(level.keys)[embedded]], [np.ones(len(embedded))], [weight], {})
    anchor_set = set(anchors.tolist())
    return table, {"index": embedded, "weight": weight, "tficf": tficf[embedded], "similarity": similarity,
                   "anchor": np.array([i in anchor_set for i in embedded.tolist()]), "texts": texts,
                   "anchors": anchors}


# =============================================================================
# Counts files and the build command
# =============================================================================


def domain_counts(cfg: PretrainConfig, vocab: VocabInfo, blank_ids: List[int]) -> NgramCounts:
    m = cfg.objective.masking
    max_n, min_frequency = m.counting_requirements()
    path = m.domain_frequencies
    if not path:
        raise ConfigError("masking.domain_frequencies: directory where the n-gram counts of the domain corpus go")
    if NgramCounts.exists(path):
        counts = NgramCounts.load(path)
        counts.check_tokenizer(vocab, path)
        if counts.meta["kind"] != "domain" or counts.max_n < max_n or counts.min_frequency > min_frequency:
            raise ConfigError(
                f"{path} holds counts up to n={counts.max_n} seen >= {counts.min_frequency} times; this strategy needs "
                f"n <= {max_n} and >= {min_frequency}: delete the directory or choose another masking.domain_frequencies"
            )
        log.info("Domain counts: %s (n <= %d, >= %d occurrences, %s tokens)", path, counts.max_n,
                 counts.min_frequency, human_count(counts.meta["num_tokens"]))
        return counts
    sources = resolve_sources(m.domain_data or cfg.data.train)
    counts = count_ngrams(sources, vocab, blank_ids, max_n, min_frequency, m.max_tokens)
    counts.save(path)
    log.info("Domain counts written to %s", path)
    return counts


def reference_counts(cfg: PretrainConfig, vocab: VocabInfo, blank_ids: List[int], tokenizer,
                     domain: NgramCounts, max_n: int) -> NgramCounts:
    m = cfg.objective.masking
    path = m.reference_frequencies
    if not path:
        raise ConfigError(
            f"masking.strategy={m.strategy} needs masking.reference_frequencies: directory of the counts of a general "
            "corpus (counted from masking.reference_data), or a word-frequency file (.tsv: word<TAB>count, .json)"
        )
    if os.path.isfile(path):
        if not path.endswith(FREQUENCY_FILE_SUFFIXES):
            raise ConfigError(f"{path}: a word-frequency file must end with one of {FREQUENCY_FILE_SUFFIXES}")
        return frequency_file_counts(path, tokenizer, vocab, blank_ids)
    if NgramCounts.exists(path):
        counts = NgramCounts.load(path)
        counts.check_tokenizer(vocab, path)
        if counts.meta.get("restricted_to") != domain.meta["id"] or counts.max_n < max_n:
            raise ConfigError(
                f"{path} was counted for other domain counts or up to n={counts.max_n}: delete the directory "
                "(it is counted again from masking.reference_data) or choose another masking.reference_frequencies"
            )
        log.info("Reference counts: %s", path)
        return counts
    if not m.reference_data:
        raise ConfigError(
            f"masking.reference_frequencies={path} does not exist: set masking.reference_data (a general corpus "
            "preprocessed with the same tokenizer) to count it, or give a word-frequency file"
        )
    counts = count_reference_ngrams(resolve_sources(m.reference_data), vocab, blank_ids, domain, domain.max_n,
                                    m.max_tokens)
    counts.save(path)
    log.info("Reference counts written to %s", path)
    return counts


def _write_listing(path: str, header: List[str], columns: List[List], limit: Optional[int] = None) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        for row in zip(*columns):
            f.write("\t".join(f"{v:.4f}" if isinstance(v, float) else str(v).replace("\t", " ").replace("\n", "\\n")
                              for v in row) + "\n")


def build_masking_vocabulary(cfg: PretrainConfig) -> str:
    """Count what the strategy needs (reusing existing counts), then write masking.vocabulary_path and a .tsv listing."""
    m = cfg.objective.masking
    if m.strategy == "standard":
        raise ConfigError("masking.strategy=standard needs no table (pmi, difference or domain_pmi do)")
    vocab = VocabInfo.from_pretrained(cfg.tokenizer)
    tokenizer = load_tokenizer(cfg.tokenizer)
    blank_ids = blank_token_ids(tokenizer)
    domain = domain_counts(cfg, vocab, blank_ids)
    listing = os.path.splitext(m.vocabulary_path)[0] + ".tsv"
    if m.strategy == "pmi":
        table, picked = pmi_table(domain, m.pmi)
        texts = _texts(domain, picked["n"], picked["index"], tokenizer, vocab)
        counts = _counts_of(domain, picked["n"], picked["index"])
        _write_listing(listing, ["rank", "n", "count", "pmi", "text"],
                       [range(1, len(texts) + 1), picked["n"].tolist(), counts.tolist(),
                        picked["pmi"].tolist(), texts])
    elif m.strategy == "domain_pmi":
        reference = reference_counts(cfg, vocab, blank_ids, tokenizer, domain, m.domain_pmi.max_ngram)
        table, picked = domain_pmi_table(domain, reference, m.domain_pmi)
        texts = _texts(domain, picked["n"], picked["index"], tokenizer, vocab)
        counts = _counts_of(domain, picked["n"], picked["index"])
        _write_listing(listing, ["rank", "n", "count", "pmi", "domain_score", "weight", "text"],
                       [range(1, len(texts) + 1), picked["n"].tolist(), counts.tolist(), picked["pmi"].tolist(),
                        picked["domain"].tolist(), picked["score"].tolist(), texts])
    else:
        reference = reference_counts(cfg, vocab, blank_ids, tokenizer, domain, 1)
        table, picked = difference_table(domain, reference, m.difference, tokenizer, vocab)
        order = np.argsort(-picked["weight"], kind="stable")
        texts = picked.get("texts") or ngram_texts(domain, 1, picked["index"], tokenizer, vocab)
        texts = [texts[i] for i in order]
        counts = np.asarray(domain.levels[1].counts)[picked["index"][order]]
        header = ["rank", "count", "tficf", "weight", "text"]
        columns = [range(1, len(order) + 1), counts.tolist(), picked["tficf"][order].tolist(),
                   picked["weight"][order].tolist(), texts]
        if "similarity" in picked:
            header[3:3] = ["similarity", "anchor"]
            columns[3:3] = [picked["similarity"][order].tolist(), picked["anchor"][order].astype(int).tolist()]
            anchors = ngram_texts(domain, 1, picked["anchors"][:20], tokenizer, vocab)
            log.info("Top anchors (TF-ICF): %s", ", ".join(anchors))
        _write_listing(listing, header, columns)
    table.meta.update({
        "format": TABLE_FORMAT,
        "version": 1,
        "strategy": m.strategy,
        "parameters": m.build_parameters(),
        "tokenizer": {"path": vocab.path, "size": vocab.size, "fingerprint": vocab.fingerprint},
        "boundary_ids": domain.meta["boundary_ids"],
        "default_weight": DEFAULT_WEIGHT,
        "domain_frequencies": m.domain_frequencies,
        "reference_frequencies": m.reference_frequencies if m.strategy != "pmi" else "",
        "domain_tokens": domain.meta["num_tokens"],
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    })
    table.save(m.vocabulary_path)
    log.info("Masking table (%s): %s -> %s (listing: %s)", m.strategy,
             ", ".join(f"{human_count(c)} {n}-grams" for n, c in table.meta["entries"].items()),
             m.vocabulary_path, listing)
    _log_coverage(cfg, vocab, domain)
    return m.vocabulary_path


def _texts(domain: NgramCounts, ns: np.ndarray, index: np.ndarray, tokenizer, vocab: VocabInfo) -> List[str]:
    texts = [""] * len(index)
    for n in np.unique(ns):
        rows = np.flatnonzero(ns == n)
        for row, text in zip(rows, ngram_texts(domain, int(n), index[rows], tokenizer, vocab)):
            texts[row] = text
    return texts


def _counts_of(domain: NgramCounts, ns: np.ndarray, index: np.ndarray) -> np.ndarray:
    out = np.zeros(len(index), dtype=np.int64)
    for n in np.unique(ns):
        rows = ns == n
        out[rows] = np.asarray(domain.levels[int(n)].counts)[index[rows]]
    return out


def _log_coverage(cfg: PretrainConfig, vocab: VocabInfo, domain: NgramCounts, sequences: int = 256) -> None:
    """Masking units of the new table on sequences of the domain corpus: share of the tokens in multi-word units,
    tokens per unit (the PMI-Masking vocabulary covers about half of the tokens of its corpus)."""
    from .dataset import TokenSource
    from .masking import Masker

    masker = Masker(cfg.objective.masking, vocab, vocab.size)
    source = TokenSource(domain.meta["sources"][0][0])
    length = cfg.data.max_seq_length
    if source.num_tokens < length:
        return
    starts = np.linspace(0, source.num_tokens - length, num=min(sequences, source.num_tokens // length), dtype=np.int64)
    ids = torch.from_numpy(np.stack([np.asarray(source.array[s:s + length], dtype=np.int64) for s in starts]))
    unit_of_token, unit_tokens, unit_weight, selectable = masker.units(ids, torch.Generator().manual_seed(0))
    tokens_of_unit = unit_tokens.gather(1, unit_of_token)
    maskable = ~masker.special_lut[ids]
    words_of_unit = None
    if masker.lengths and max(masker.lengths) > 1:
        words = masker.hasher.words(ids)
        first_word = torch.zeros_like(unit_tokens).scatter_reduce_(1, unit_of_token, words.index, "amin", include_self=False)
        last_word = torch.zeros_like(unit_tokens).scatter_reduce_(1, unit_of_token, words.index, "amax", include_self=False)
        words_of_unit = (last_word - first_word + 1).gather(1, unit_of_token)
        multi = (words_of_unit > 1) & maskable
        log.info("On %d sequences of %d tokens: %.1f%% of the tokens are in multi-word units", len(starts), length,
                 100.0 * float(multi.sum()) / max(int(maskable.sum()), 1))
    weights = unit_weight[selectable]
    if masker.weighted and weights.numel():
        log.info("Unit weights: mean %.3f, quartiles %s", float(weights.mean()),
                 ", ".join(f"{float(q):.3f}" for q in torch.quantile(weights, torch.tensor([0.25, 0.5, 0.75]))))
