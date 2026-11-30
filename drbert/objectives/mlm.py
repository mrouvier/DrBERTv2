"""Masked Language Modeling objective."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import ModelConfig, PretrainConfig
from ..data.masking import Masker
from ..model.heads import MaskedLMModel
from ..tokenization.vocab import VocabInfo
from .common import masked_lm_loss, moe_auxiliary_loss


class MLMObjective(nn.Module):
    def __init__(self, cfg: PretrainConfig, vocab: VocabInfo):
        super().__init__()
        self.model_config: ModelConfig = cfg.model
        self.model = MaskedLMModel(cfg.model, cfg.objective.mlm.enhanced_mask_decoder)
        self.masker = Masker(cfg.objective.masking, vocab, cfg.model.vocab_size)

    def backbones(self):
        return [self.model.backbone]

    def export_info(self) -> dict:
        return {"objective": "mlm", "enhanced_mask_decoder": self.model.enhanced_mask_decoder}

    def forward(self, input_ids: torch.Tensor, step: int = 0, generator: Optional[torch.Generator] = None,
                attention_mask: Optional[torch.Tensor] = None) -> dict:
        corrupted, positions = self.masker(input_ids, generator)
        logits, aux = self.model(corrupted, positions, attention_mask)
        loss, acc = masked_lm_loss(logits, input_ids[positions])
        metrics = {"mlm_loss": loss.detach(), "mlm_acc": acc}
        moe_loss, moe_metrics = moe_auxiliary_loss(aux, self.model_config.moe)
        metrics.update(moe_metrics)
        total = loss if moe_loss is None else loss + moe_loss
        return {"loss": total, "metrics": metrics}
