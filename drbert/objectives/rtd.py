"""Replaced Token Detection (ELECTRA / DeBERTaV3) and RTD + Boundary-Window Reconstruction
(ModernELECTRA).

Generator modes
* ``joint``  : the MLM generator is trained together with the discriminator
               (loss = gen_weight * L_MLM + rtd_weight * L_RTD, DeBERTaV3 uses 1 and 50).
* ``frozen`` : a generator pre-trained with the ``mlm`` objective of this toolkit is loaded
               and frozen (ModernELECTRA, loss = L_RTD + bwr_weight * L_BWR).

Embedding sharing between generator (G) and discriminator (D)
* ``gdes`` : gradient-disentangled sharing, E_D = sg(E_G) + E_delta (DeBERTaV3)
* ``es``   : D uses E_G directly, gradients of both losses flow into it (ELECTRA)
* ``copy`` : E_D (and D's embedding projection) initialised from G, then independent
             (ModernELECTRA; with a frozen generator ``gdes`` is equivalent and mapped to it)
* ``none`` : independent embeddings
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ConfigError, ModelConfig, PretrainConfig, from_dict, load_config, model_config_with_overrides, to_dict
from ..data.masking import Masker
from ..model.deberta import DebertaModel
from ..model.heads import BWRHead, MaskedLMModel, RTDHead, sample_boundary_windows
from ..tokenization.vocab import VocabInfo
from ..training.checkpoint import resolve_checkpoint_dir
from ..utils import get_logger
from .common import masked_lm_loss, moe_auxiliary_loss

log = get_logger()


def load_pretrained_generator(path: str) -> Tuple[ModelConfig, bool, dict]:
    """Generator (model config, EMD flag, state dict) from an MLM or RTD run of this toolkit."""
    ckpt = resolve_checkpoint_dir(path)
    if ckpt is None:
        raise FileNotFoundError(f"No checkpoint found at '{path}' for the frozen generator")
    run_cfg = load_config(PretrainConfig, ckpt / "config.yaml")
    state = torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True)
    if run_cfg.objective.type == "mlm":
        prefix, model_cfg, emd = "model.", run_cfg.model, run_cfg.objective.mlm.enhanced_mask_decoder
    else:
        with open(ckpt / "objective_info.json", encoding="utf-8") as f:
            info = json.load(f)
        prefix = "generator."
        model_cfg = from_dict(ModelConfig, info["generator_model"])
        emd = bool(info["generator_emd"])
    weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not weights:
        raise ValueError(f"{ckpt}: no generator weights found (prefix '{prefix}')")
    log.info("Loaded frozen generator from %s (%d layers, hidden %d)", ckpt, model_cfg.num_hidden_layers, model_cfg.hidden_size)
    return model_cfg, emd, weights


def sample_from_logits(logits: torch.Tensor, temperature: float, exclude: Optional[torch.Tensor] = None,
                       generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Gumbel-max sampling from softmax(logits / temperature)."""
    logits = logits.float() / temperature
    if exclude is not None:
        logits = logits.masked_fill(exclude, float("-inf"))
    u = torch.rand(logits.shape, device=logits.device, generator=generator).clamp_(1e-10, 1.0 - 1e-7)
    return (logits - torch.log(-torch.log(u))).argmax(dim=-1)


class RTDObjective(nn.Module):
    def __init__(self, cfg: PretrainConfig, vocab: VocabInfo):
        super().__init__()
        obj = cfg.objective
        self.model_config: ModelConfig = cfg.model
        self.rtd_cfg = obj.rtd
        self.gen_cfg = obj.generator
        self.bwr_cfg = obj.bwr
        self.frozen_generator = obj.generator.mode == "frozen"

        # ------------------------------------------------------------ generator
        if self.frozen_generator:
            if not obj.generator.checkpoint:
                raise ConfigError("objective.generator.checkpoint is required when generator.mode=frozen")
            gen_cfg, gen_emd, gen_weights = load_pretrained_generator(obj.generator.checkpoint)
            if gen_cfg.vocab_size != cfg.model.vocab_size:
                raise ConfigError(
                    f"Generator vocabulary ({gen_cfg.vocab_size}) != discriminator vocabulary "
                    f"({cfg.model.vocab_size}): use the same tokenizer and pad_vocab_multiple"
                )
        else:
            gen_cfg = model_config_with_overrides(cfg.model, obj.generator.model)
            gen_emd, gen_weights = obj.generator.enhanced_mask_decoder, None
        self.generator = MaskedLMModel(gen_cfg, gen_emd)
        if gen_weights is not None:
            self.generator.load_state_dict(gen_weights, strict=True)
            self.generator.requires_grad_(False)
            self.generator.eval()

        # ------------------------------------------------------------ embeddings sharing
        sharing = obj.rtd.embedding_sharing
        if self.frozen_generator and sharing == "gdes":
            sharing = "copy"  # sg(E_G) + delta with a constant E_G == a trainable copy of E_G
        if sharing != "none" and gen_cfg.emb_size != cfg.model.emb_size:
            raise ConfigError(
                f"embedding_sharing={sharing} needs the same embedding size for generator ({gen_cfg.emb_size}) "
                f"and discriminator ({cfg.model.emb_size}); set model.embedding_size"
            )
        self.sharing = sharing
        self.discriminator = DebertaModel(cfg.model, has_word_embeddings=(sharing != "es"))
        with torch.no_grad():
            if sharing == "gdes":
                self.discriminator.embeddings.word_embeddings.weight.zero_()
            elif sharing == "copy":
                self.discriminator.embeddings.word_embeddings.weight.copy_(self.generator.word_embedding_weight())
                g_proj = self.generator.backbone.embeddings.embed_proj
                d_proj = self.discriminator.embeddings.embed_proj
                if g_proj is not None and d_proj is not None and g_proj.weight.shape == d_proj.weight.shape:
                    d_proj.weight.copy_(g_proj.weight)
        self.rtd_head = RTDHead(cfg.model, obj.rtd.head)

        # ------------------------------------------------------------ BWR
        self.bwr_head = None
        if obj.type == "rtd_bwr":
            transform = obj.bwr.transform
            same_dims = gen_cfg.hidden_size == cfg.model.hidden_size and gen_cfg.emb_size == cfg.model.emb_size
            if transform == "auto":
                transform = "generator" if (self.frozen_generator and same_dims) else "new"
            if transform == "generator" and not same_dims:
                raise ConfigError("bwr.transform=generator needs identical hidden/embedding sizes for G and D")
            self.bwr_head = BWRHead(cfg.model, self.generator.mlm_head if transform == "generator" else None)
            self.bwr_transform = transform

        self.masker = Masker(obj.masking, vocab, cfg.model.vocab_size)
        self.register_buffer("sampling_exclude", self.masker.special_lut.clone(), persistent=False)
        self._generator_model_config = gen_cfg
        self._generator_emd = gen_emd
        log.info(
            "RTD objective: generator=%s (%d layers, hidden %d), sharing=%s, head=%s%s",
            self.gen_cfg.mode, gen_cfg.num_hidden_layers, gen_cfg.hidden_size, sharing, obj.rtd.head,
            f", BWR (transform={self.bwr_transform})" if self.bwr_head is not None else "",
        )

    # ------------------------------------------------------------------ helpers
    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen_generator:
            self.generator.eval()
        return self

    def backbones(self):
        return [self.generator.backbone, self.discriminator]

    def export_info(self) -> dict:
        return {
            "objective": "rtd_bwr" if self.bwr_head is not None else "rtd",
            "generator_mode": self.gen_cfg.mode,
            "embedding_sharing": self.sharing,
            "generator_model": to_dict(self._generator_model_config),
            "generator_emd": self._generator_emd,
        }

    def discriminator_word_embeddings(self) -> torch.Tensor:
        if self.sharing == "gdes":
            return self.generator.word_embedding_weight().detach() + self.discriminator.embeddings.word_embeddings.weight
        if self.sharing == "es":
            return self.generator.word_embedding_weight()
        return self.discriminator.embeddings.word_embeddings.weight

    def temperature(self, step: int) -> float:
        sched = self.rtd_cfg.temperature_schedule
        if sched is None:
            return self.rtd_cfg.temperature
        return max(sched.t_min, sched.t0 - sched.c * math.log1p(step / sched.s0))

    # ------------------------------------------------------------------ forward
    def forward(self, input_ids: torch.Tensor, step: int = 0, generator: Optional[torch.Generator] = None,
                attention_mask: Optional[torch.Tensor] = None) -> dict:
        corrupted, positions = self.masker(input_ids, generator)
        targets = input_ids[positions]
        metrics = {}
        losses = []

        # generator: MLM on the masked positions
        if self.frozen_generator:
            with torch.no_grad():
                gen_logits, _ = self.generator(corrupted, positions, attention_mask)
                _, gen_acc = masked_lm_loss(gen_logits, targets)
        else:
            gen_logits, gen_aux = self.generator(corrupted, positions, attention_mask)
            gen_loss, gen_acc = masked_lm_loss(gen_logits, targets)
            losses.append(self.gen_cfg.loss_weight * gen_loss)
            metrics["gen_loss"] = gen_loss.detach()
            moe_loss, moe_metrics = moe_auxiliary_loss(gen_aux, self.generator.config.moe, prefix="gen_")
            if moe_loss is not None:
                losses.append(moe_loss)
                metrics.update(moe_metrics)
        metrics["gen_acc"] = gen_acc

        # corruption: replace every masked position by a sample of the generator
        temperature = self.temperature(step)
        with torch.no_grad():
            exclude = self.sampling_exclude if self.rtd_cfg.exclude_special_tokens else None
            sampled = sample_from_logits(gen_logits.detach(), temperature, exclude, generator)
            disc_input = input_ids.masked_scatter(positions, sampled)
            replaced = disc_input != input_ids

        # discriminator
        word_weight = self.discriminator_word_embeddings()
        out = self.discriminator(
            disc_input, attention_mask, word_embeddings_weight=word_weight if self.sharing in ("gdes", "es") else None
        )
        hidden = out.last_hidden_state
        logits = self.rtd_head(hidden).float()
        labels = replaced.float()
        if attention_mask is not None:
            valid = attention_mask.bool()
            rtd_loss = F.binary_cross_entropy_with_logits(logits[valid], labels[valid])
        else:
            valid = None
            rtd_loss = F.binary_cross_entropy_with_logits(logits, labels)
        losses.append(self.rtd_cfg.loss_weight * rtd_loss)
        with torch.no_grad():
            pred = logits > 0
            if valid is not None:
                pred, replaced_v = pred[valid], replaced[valid]
            else:
                replaced_v = replaced
            true_pos = (pred & replaced_v).sum().float()
            metrics.update(
                rtd_loss=rtd_loss.detach(),
                rtd_acc=(pred == replaced_v).float().mean(),
                rtd_precision=true_pos / pred.sum().clamp(min=1).float(),
                rtd_recall=true_pos / replaced_v.sum().clamp(min=1).float(),
                replaced_ratio=replaced_v.float().mean(),
                temperature=torch.tensor(temperature, device=input_ids.device),
            )
        moe_loss, moe_metrics = moe_auxiliary_loss(out.aux, self.model_config.moe)
        if moe_loss is not None:
            losses.append(moe_loss)
            metrics.update(moe_metrics)

        # boundary-window reconstruction
        if self.bwr_head is not None:
            bwr_loss, bwr_acc = self._bwr(hidden, input_ids, word_weight, attention_mask, generator)
            losses.append(self.bwr_cfg.loss_weight * bwr_loss)
            metrics.update(bwr_loss=bwr_loss.detach(), bwr_acc=bwr_acc)

        return {"loss": torch.stack(losses).sum(), "metrics": metrics}

    def _bwr(self, hidden, input_ids, embedding_weight, attention_mask, generator):
        cfg = self.bwr_cfg
        if attention_mask is not None:
            valid = attention_mask.bool()
        else:
            valid = torch.ones_like(input_ids, dtype=torch.bool)
        target_mask = valid & ~self.masker.special_lut[input_ids]
        has_window, left, right, alpha = sample_boundary_windows(valid, target_mask, cfg.min_width, cfg.max_width, generator)
        if cfg.target_fraction < 1.0:
            keep = torch.rand(has_window.shape, device=hidden.device, generator=generator) < cfg.target_fraction
            has_window = has_window & keep
        b_idx, i_idx = has_window.nonzero(as_tuple=True)
        n = b_idx.numel()
        if n == 0:  # keep every head parameter in the graph (DDP)
            zero = torch.stack([p.sum() for p in self.bwr_head.parameters() if p.requires_grad]).sum() * 0.0
            return zero, zero.detach()
        h_left = hidden[b_idx, left[b_idx, i_idx]]
        h_right = hidden[b_idx, right[b_idx, i_idx]]
        a = alpha[b_idx, i_idx].unsqueeze(-1).to(hidden.dtype)
        loss_sum, correct = self.bwr_head.loss(h_left, h_right, a, embedding_weight, input_ids[b_idx, i_idx], cfg.chunk_size)
        return loss_sum / n, correct.float() / n
