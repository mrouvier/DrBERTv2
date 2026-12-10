"""Optimizer (AdamW or Muon) and learning-rate schedules."""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn

from ..config import OptimizerConfig, SchedulerConfig
from ..utils import get_logger, human_count
from .muon import Muon

log = get_logger()


def uses_muon(name: str, param: torch.Tensor, cfg: OptimizerConfig) -> bool:
    """With optimizer.name=muon: the weight matrices (2-D, 3-D for MoE experts), except biases and the
    parameters named in optimizer.muon.adamw_params (embeddings, routers, hyper-connections, classifier)."""
    if cfg.name != "muon" or param.ndim < 2 or name.endswith("bias"):
        return False
    return not any(pattern in name for pattern in cfg.muon.adamw_params)


def build_optimizer(model: nn.Module, cfg: OptimizerConfig, device_type: str) -> torch.optim.Optimizer:
    """AdamW, or Muon for the weight matrices and AdamW for the rest (optimizer.name=muon). No weight decay
    on biases / LayerNorm / 1-D parameters, nor on the static part of the hyper-connections (HC paper,
    Sec. 4: their dynamic part has weight decay).

    ``lr_multipliers`` maps substrings of parameter names to lr multipliers, e.g.
    ``{rel_embeddings: 3.0, rtd_head: 3.0}`` (ModernELECTRA long-context phase).
    """
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # biases, LayerNorm weights, MoE expert biases, mHC biases, static [A_m | A_r] of HC
        no_decay = param.ndim < 2 or name.endswith("bias") or name.endswith("static_alpha")
        multiplier = 1.0
        for pattern, value in cfg.lr_multipliers.items():
            if pattern in name:
                multiplier = float(value)
        key = (not no_decay, multiplier, uses_muon(name, param, cfg))
        groups.setdefault(key, []).append(param)
    param_groups = [
        {"params": params, "weight_decay": cfg.weight_decay if decay else 0.0, "lr": cfg.lr * mult, "lr_multiplier": mult}
        for (decay, mult, _), params in groups.items()
    ]
    if cfg.name == "muon":
        for group, (_, _, muon) in zip(param_groups, groups):
            group["use_muon"] = muon
        matrices = [p for group in param_groups if group["use_muon"] for p in group["params"]]
        others = [p for group in param_groups if not group["use_muon"] for p in group["params"]]
        log.info("Muon: %d matrices, %s parameters | AdamW: %d tensors, %s parameters", len(matrices),
                 human_count(sum(p.numel() for p in matrices)), len(others), human_count(sum(p.numel() for p in others)))
        m = cfg.muon
        return Muon(param_groups, lr=cfg.lr, momentum=m.momentum, nesterov=m.nesterov, ns_steps=m.ns_steps,
                    update_scale=m.update_scale, betas=(cfg.betas[0], cfg.betas[1]), eps=cfg.eps)
    kwargs = dict(lr=cfg.lr, betas=(cfg.betas[0], cfg.betas[1]), eps=cfg.eps)
    if cfg.fused and device_type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(param_groups, **kwargs)


def lr_lambda(cfg: SchedulerConfig, max_steps: int) -> Callable[[int], float]:
    warmup = max(0, cfg.warmup_steps)
    floor = cfg.min_lr_ratio

    def scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if cfg.type == "constant":
            return 1.0
        if cfg.type == "wsd":
            decay_steps = max(1, int(round(cfg.decay_ratio * max_steps)))
            start = max(warmup, max_steps - decay_steps)
            if step < start:
                return 1.0
            p = min(1.0, (step - start) / max(1, max_steps - start))
            if cfg.decay_shape == "linear":
                shape = 1.0 - p
            elif cfg.decay_shape == "sqrt":
                shape = 1.0 - math.sqrt(p)
            else:
                shape = 0.5 * (1.0 + math.cos(math.pi * p))
            return floor + (1.0 - floor) * shape
        p = min(1.0, max(0.0, (step - warmup) / max(1, max_steps - warmup)))
        if cfg.type == "linear":
            shape = 1.0 - p
        elif cfg.type == "cosine":
            shape = 0.5 * (1.0 + math.cos(math.pi * p))
        else:  # polynomial
            shape = (1.0 - p) ** cfg.power
        return floor + (1.0 - floor) * shape

    return scale


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: SchedulerConfig, max_steps: int):
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(cfg, max_steps))
