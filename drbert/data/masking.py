"""Dynamic (on-GPU) token masking for MLM and RTD generators."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..config import MaskingConfig
from ..tokenization.vocab import VocabInfo


class Masker(nn.Module):
    """Select ``mask_prob`` of the (non special) tokens, or of the words with whole-word
    masking; selected tokens become [MASK] (mask_token_prob), a random token
    (random_token_prob) or stay unchanged (the rest)."""

    def __init__(self, cfg: MaskingConfig, vocab: VocabInfo, model_vocab_size: int):
        super().__init__()
        if model_vocab_size < vocab.size:
            raise ValueError(f"model vocab ({model_vocab_size}) smaller than the tokenizer ({vocab.size})")
        special = torch.zeros(model_vocab_size, dtype=torch.bool)
        special[torch.tensor(vocab.special_ids, dtype=torch.long)] = True
        special[vocab.size:] = True  # rows added to round the embedding matrix up
        word_start = torch.ones(model_vocab_size, dtype=torch.bool)
        word_start[: vocab.size] = torch.tensor(vocab.word_start, dtype=torch.bool)
        self.register_buffer("special_lut", special, persistent=False)
        self.register_buffer("word_start_lut", word_start, persistent=False)
        self.register_buffer("random_candidates", (~special).nonzero().squeeze(1), persistent=False)
        self.mask_prob = cfg.mask_prob
        self.mask_token_prob = cfg.mask_token_prob
        self.random_token_prob = cfg.random_token_prob
        self.whole_word = cfg.whole_word
        self.mask_id = vocab.mask_id

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (corrupted input ids, boolean mask of the selected positions)."""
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
