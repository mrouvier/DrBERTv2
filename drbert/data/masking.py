"""Dynamic (on-GPU) token masking for MLM and RTD generators.

objective.masking.strategy:
  standard    each token (each word with whole_word) is selected with probability mask_prob;
  pmi         PMI-Masking (Levine et al. 2021): the n-grams of the table found in the sequence are units (the
              longest wins when nested, a random one when two overlap), the other words are units of their own;
              units are drawn uniformly until mask_prob of the tokens are selected;
  difference  Difference-Masking (Wilf et al. 2023): units are words, drawn without replacement with
              probability proportional to their weight in the table (closeness to the anchors);
  domain_pmi  units as pmi, drawn in proportion to their weight (rank of PMI and domain specificity);
              a random_ratio share of the budget is then drawn uniformly among the remaining units.
The tables are built by `python -m drbert.masking_vocab`. For the last three strategies the [MASK] / random /
unchanged choice (mask_token_prob, random_token_prob) is made per unit, and the number of selected tokens is
mask_prob of the non-special tokens in expectation (the unit that crosses the budget is kept with the
probability that makes it so).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..config import MaskingConfig
from ..tokenization.vocab import VocabInfo
from .ngrams import NgramHasher, Words, _shift_left, boundary_table, isin_sorted, word_start_table

OVERLAP_ROUNDS = 3  # rounds of local maxima resolving the partial overlaps; spans still in conflict are dropped


def _shift_right(x: torch.Tensor, k: int, fill) -> torch.Tensor:
    """x[..., i - k] at position i (``fill`` before the start)."""
    if k == 0:
        return x
    pad = x.new_full(x.shape[:-1] + (min(k, x.shape[-1]),), fill)
    return torch.cat([pad, x[..., :-k]], dim=-1)


class Masker(nn.Module):
    """Select the positions to predict and corrupt them (see the module docstring)."""

    def __init__(self, cfg: MaskingConfig, vocab: VocabInfo, model_vocab_size: int):
        super().__init__()
        if model_vocab_size < vocab.size:
            raise ValueError(f"model vocab ({model_vocab_size}) smaller than the tokenizer ({vocab.size})")
        special = torch.zeros(model_vocab_size, dtype=torch.bool)
        special[torch.tensor(vocab.special_ids, dtype=torch.long)] = True
        special[vocab.size:] = True  # rows added to round the embedding matrix up
        word_start = word_start_table(vocab, model_vocab_size)
        self.register_buffer("special_lut", special, persistent=False)
        self.register_buffer("word_start_lut", word_start, persistent=False)
        self.register_buffer("random_candidates", (~special).nonzero().squeeze(1), persistent=False)
        self.mask_prob = cfg.mask_prob
        self.mask_token_prob = cfg.mask_token_prob
        self.random_token_prob = cfg.random_token_prob
        self.whole_word = cfg.whole_word
        self.mask_id = vocab.mask_id
        self.strategy = cfg.strategy
        if self.strategy == "standard":
            return
        from .masking_vocab import MaskingTable

        table = MaskingTable.load(cfg.vocabulary_path)
        table.check(cfg, vocab)
        self.hasher = NgramHasher(boundary_table(vocab, model_vocab_size, table.meta["boundary_ids"]), word_start)
        self.register_buffer("table_keys", torch.from_numpy(table.keys.astype("int64")), persistent=False)
        self.register_buffer("table_lengths", torch.from_numpy(table.lengths.astype("int8")), persistent=False)
        self.register_buffer("table_weights", torch.from_numpy(table.weights.astype("float32")), persistent=False)
        lengths = set(int(n) for n in table.lengths.tolist()) if len(table.lengths) else set()
        self.lengths = sorted(lengths)
        self.max_n = max([1] + self.lengths)
        self.default_weight = float(table.meta["default_weight"])
        self.weighted = self.strategy != "pmi"
        self.random_ratio = {"difference": cfg.difference.random_ratio, "domain_pmi": cfg.domain_pmi.random_ratio}.get(
            self.strategy, 0.0)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (corrupted input ids, boolean mask of the selected positions)."""
        if self.strategy != "standard":
            return self._mask_units(input_ids, generator)
        batch, length = input_ids.shape
        device = input_ids.device
        special = self.special_lut[input_ids]
        if self.whole_word:
            starts = self.word_start_lut[input_ids] | special
            word_ids = starts.long().cumsum(dim=1)  # in [0, length]
            per_word = torch.rand((batch, length + 1), device=device, generator=generator)
            score = per_word.gather(1, word_ids)
        else:
            score = torch.rand((batch, length), device=device, generator=generator)
        selected = (score < self.mask_prob) & ~special
        r = torch.rand((batch, length), device=device, generator=generator)
        to_mask = selected & (r < self.mask_token_prob)
        to_random = selected & (r >= self.mask_token_prob) & (r < self.mask_token_prob + self.random_token_prob)
        corrupted = input_ids.masked_fill(to_mask, self.mask_id)
        if self.random_token_prob > 0:
            idx = torch.randint(len(self.random_candidates), (batch, length), device=device, generator=generator)
            corrupted = torch.where(to_random, self.random_candidates[idx], corrupted)
        return corrupted, selected

    # ------------------------------------------------------------------ units
    def units(self, input_ids: torch.Tensor, generator: Optional[torch.Generator] = None):
        """Masking units of each sequence: (unit of each token, tokens per unit, weight per unit, selectable unit)."""
        words = self.hasher.words(input_ids)
        batch, length = input_ids.shape
        device = input_ids.device
        word_weight = torch.full((batch, length), self.default_weight, device=device)
        span = torch.zeros((batch, length), dtype=torch.long, device=device)  # longest table n-gram at each word
        span_weight = torch.zeros((batch, length), device=device)
        for n, (keys, valid) in enumerate(self.hasher.keys(words, self.max_n), start=1):
            if n not in self.lengths:
                continue
            index, found = isin_sorted(keys, self.table_keys)
            hit = valid & found & (self.table_lengths[index] == n)
            if n == 1:
                word_weight = torch.where(hit, self.table_weights[index], word_weight)
            else:
                span = torch.where(hit, n, span)
                span_weight = torch.where(hit, self.table_weights[index], span_weight)
        kept, covered = self._resolve_overlaps(span, generator)
        slots = torch.arange(length, device=device)
        exists = slots.unsqueeze(0) < words.count.unsqueeze(1)
        unit_start = (kept | ~covered) & exists  # a kept span, or a word outside the kept spans
        unit_of_word = unit_start.long().cumsum(1) - 1
        unit_of_token = unit_of_word.gather(1, words.index)
        start_slot = torch.where(unit_start, unit_of_word, length)
        weight = torch.where(kept, span_weight, word_weight)
        unit_weight = weight.new_zeros(batch, length + 1).scatter_(1, start_slot, weight)[:, :length]
        unit_tokens = torch.zeros((batch, length), dtype=torch.long, device=device).scatter_add_(
            1, unit_of_word, torch.where(exists, words.ntokens, 0))
        special_word = self.special_lut[input_ids.gather(1, words.first)] & exists  # [CLS], [SEP]... (one token)
        unit_special = special_word.new_zeros(batch, length + 1).scatter_(1, start_slot, special_word)[:, :length]
        selectable = (slots.unsqueeze(0) <= unit_of_word[:, -1:]) & ~unit_special
        return unit_of_token, unit_tokens, unit_weight, selectable

    def _resolve_overlaps(self, span: torch.Tensor, generator: Optional[torch.Generator]):
        """Keep non-overlapping spans: a span inside a longer one (starting earlier) is dropped, then partial overlaps
        are won at random (rounds of local maxima of random priorities). Returns (kept span starts, covered words)."""
        batch, length = span.shape
        slots = torch.arange(length, device=span.device)
        has = span > 0
        end = torch.where(has, slots + span - 1, -1)
        previous_end = _shift_right(end, 1, -1).cummax(1).values
        has &= previous_end < end  # not nested in a span starting earlier
        priority = torch.rand((batch, length), device=span.device, generator=generator)
        kept = torch.zeros_like(has)
        covered = torch.zeros_like(has)
        for _ in range(OVERLAP_ROUNDS):  # no early exit: it would synchronize the GPU with the CPU
            live = has & ~kept
            for d in range(self.max_n):  # a live span may not touch a word already covered
                live &= ~((span > d) & _shift_left(covered, d, False))
            best = torch.full_like(priority, -1.0)
            for d in range(self.max_n):
                best = torch.maximum(best, _shift_right(torch.where(live & (span > d), priority, -1.0), d, -1.0))
            wins = live.clone()
            for d in range(self.max_n):
                wins &= ~((span > d) & (_shift_left(best, d, -1.0) > priority))
            kept |= wins
            for d in range(self.max_n):
                covered |= _shift_right(wins & (span > d), d, False)
        return kept, covered

    @staticmethod
    def _take_within_budget(key: torch.Tensor, tokens: torch.Tensor, budget: torch.Tensor,
                            generator: Optional[torch.Generator]) -> torch.Tensor:
        """Units in decreasing ``key`` order (-inf: never) until ``budget`` tokens; the unit that crosses the budget
        is kept with probability (budget - tokens before it) / its tokens."""
        key, order = torch.sort(key, dim=1, descending=True)
        size = torch.where(torch.isfinite(key), tokens.gather(1, order), 0)
        after = size.cumsum(1)
        before = after - size
        budget = budget.unsqueeze(1)
        take = after <= budget
        crossing = (before < budget) & (after > budget)
        draw = torch.rand(budget.shape, device=key.device, generator=generator)
        take |= crossing & (draw * size < budget - before)
        take &= size > 0
        return torch.zeros_like(take).scatter_(1, order, take)

    def _mask_units(self, input_ids: torch.Tensor, generator: Optional[torch.Generator]):
        batch, length = input_ids.shape
        device = input_ids.device
        unit_of_token, unit_tokens, unit_weight, selectable = self.units(input_ids, generator)
        special = self.special_lut[input_ids]
        budget = self.mask_prob * (~special).sum(1).float()
        chosen = torch.zeros_like(selectable)
        if self.weighted:
            # Efraimidis-Spirakis: u^(1/w) orders the units like successive draws in proportion to w
            weighted_budget = (1.0 - self.random_ratio) * budget
            eligible = selectable & (unit_weight > 0)
            u = torch.rand((batch, length), device=device, generator=generator).clamp_min_(1e-12)
            key = torch.where(eligible, u.log() / unit_weight.clamp_min(1e-12), float("-inf"))
            chosen = self._take_within_budget(key, unit_tokens, weighted_budget, generator)
            taken = (unit_tokens * chosen).sum(1)
            exhausted = ~(eligible & ~chosen).any(1)  # no weighted unit left: the uniform draw gets the rest
            budget = budget - weighted_budget + torch.where(exhausted, (weighted_budget - taken).clamp_min(0), 0.0)
            selectable = selectable & ~chosen
        uniform = torch.rand((batch, length), device=device, generator=generator)
        chosen |= self._take_within_budget(torch.where(selectable, uniform, float("-inf")), unit_tokens, budget, generator)
        selected = chosen.gather(1, unit_of_token) & ~special
        r = torch.rand((batch, length), device=device, generator=generator).gather(1, unit_of_token)
        to_mask = selected & (r < self.mask_token_prob)
        to_random = selected & (r >= self.mask_token_prob) & (r < self.mask_token_prob + self.random_token_prob)
        corrupted = input_ids.masked_fill(to_mask, self.mask_id)
        if self.random_token_prob > 0:
            idx = torch.randint(len(self.random_candidates), (batch, length), device=device, generator=generator)
            corrupted = torch.where(to_random, self.random_candidates[idx], corrupted)
        return corrupted, selected
