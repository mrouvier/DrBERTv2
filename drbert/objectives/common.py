"""Helpers shared by the pre-training objectives."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from ..config import MoEConfig
from ..model.moe import weighted_auxiliary_loss


def moe_auxiliary_loss(aux: List[torch.Tensor], moe: MoEConfig, prefix: str = "") -> Tuple[Optional[torch.Tensor], Dict[str, torch.Tensor]]:
    """Weighted MoE auxiliary loss averaged over MoE layers, plus logging metrics."""
    if not aux:
        return None, {}
    loss = weighted_auxiliary_loss(aux, moe.aux_loss_weight, moe.z_loss_weight)
    stacked = torch.stack(aux).float()  # [n_moe_layers, 3]
    lb, z, _ = stacked.mean(dim=0)
    metrics = {
        f"{prefix}moe_balance_loss": lb.detach(),
        f"{prefix}moe_z_loss": z.detach(),
        f"{prefix}moe_max_load": stacked[:, 2].max().detach(),
    }
    return loss, metrics


def masked_lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean cross-entropy over the masked tokens and accuracy (robust to zero masked tokens)."""
    n = max(targets.numel(), 1)
    loss = torch.nn.functional.cross_entropy(logits.float(), targets, reduction="sum") / n
    with torch.no_grad():
        acc = (logits.argmax(dim=-1) == targets).sum().float() / n
    return loss, acc
