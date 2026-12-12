"""Pre-training heads: MLM (with optional Enhanced Mask Decoder), RTD, BWR."""
from __future__ import annotations

import copy
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from .deberta import ACT2FN, DebertaModel, init_weights


class MLMHead(nn.Module):
    """dense -> act -> LayerNorm -> tied decoder + bias (= transformers' ``cls.predictions``)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.emb_size)
        self.act = ACT2FN[cfg.hidden_act]
        self.LayerNorm = nn.LayerNorm(cfg.emb_size, eps=cfg.layer_norm_eps)
        self.bias = nn.Parameter(torch.zeros(cfg.vocab_size))

    def transform(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.LayerNorm(self.act(self.dense(hidden_states)))

    def forward(self, hidden_states: torch.Tensor, embedding_weight: torch.Tensor) -> torch.Tensor:
        return F.linear(self.transform(hidden_states), embedding_weight, self.bias)


class MaskedLMModel(nn.Module):
    """DeBERTa backbone + MLM head. Used by the MLM objective and as RTD generator.

    With ``enhanced_mask_decoder`` (DeBERTa EMD, as in the official DeBERTaV3 generator) the
    last layer is applied twice on top of layer L-1, its queries receiving absolute position
    embeddings: q = z + h_{L-1}, then q = layer(h_{L-1}, query=q) twice.
    """

    def __init__(self, cfg: ModelConfig, enhanced_mask_decoder: bool = False):
        super().__init__()
        if enhanced_mask_decoder and cfg.residual != "post_norm":
            raise ValueError(f"The Enhanced Mask Decoder needs model.residual: post_norm (got {cfg.residual})")
        self.config = cfg
        self.backbone = DebertaModel(cfg)
        self.mlm_head = MLMHead(cfg)
        self.enhanced_mask_decoder = enhanced_mask_decoder
        if enhanced_mask_decoder:
            self.emd_position_embeddings = nn.Embedding(cfg.max_position_embeddings, cfg.hidden_size)
        for module in (self.mlm_head, getattr(self, "emd_position_embeddings", None)):
            if module is not None:
                module.apply(lambda m: init_weights(m, cfg.initializer_range))

    def word_embedding_weight(self) -> torch.Tensor:
        return self.backbone.embeddings.word_embeddings.weight

    def hidden_states(self, input_ids, attention_mask=None) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        out = self.backbone(input_ids, attention_mask, skip_last_layer=self.enhanced_mask_decoder)
        aux = list(out.aux)
        hidden = out.last_hidden_state
        if self.enhanced_mask_decoder:
            length = hidden.shape[1]
            if length > self.config.max_position_embeddings:
                raise ValueError("Enhanced mask decoder: sequence longer than max_position_embeddings")
            query = self.emd_position_embeddings.weight[:length].unsqueeze(0) + hidden
            last_layer = self.backbone.encoder.layer[-1]
            for _ in range(2):  # residual attention: both reruns of the last layer add the scores of layer L-1
                query, layer_aux, _ = self.backbone.encoder.run_layer(
                    last_layer, hidden, out.context, query_states=query, prev_scores=out.context.attention_scores
                )
                if layer_aux is not None:
                    aux.append(layer_aux)
            hidden = query
        return hidden, aux

    def forward(self, input_ids, positions: torch.Tensor, attention_mask=None) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """MLM logits at the selected ``positions`` only ([M, V]) and MoE auxiliary tensors."""
        hidden, aux = self.hidden_states(input_ids, attention_mask)
        logits = self.mlm_head(hidden[positions], self.word_embedding_weight())
        return logits, aux


class RTDHead(nn.Module):
    """Replaced-token-detection head producing one logit per token.

    * ``debertav3``     : LayerNorm(h + h_[CLS]) -> dense -> act -> linear(1) (official DeBERTaV3)
    * ``electra``       : dense -> act -> linear(1)
    * ``modernelectra`` : LayerNorm(h) -> dense -> GELU -> linear(1)
    """

    def __init__(self, cfg: ModelConfig, style: str = "debertav3"):
        super().__init__()
        self.style = style
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps) if style != "electra" else None
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.act = F.gelu if style == "modernelectra" else ACT2FN[cfg.hidden_act]
        self.classifier = nn.Linear(cfg.hidden_size, 1)
        self.apply(lambda m: init_weights(m, cfg.initializer_range))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states
        if self.style == "debertav3":
            x = self.LayerNorm(x + x[:, :1])
        elif self.style == "modernelectra":
            x = self.LayerNorm(x)
        x = self.act(self.dense(x))
        return self.classifier(x).squeeze(-1)


class BWRHead(nn.Module):
    """Boundary-Window Reconstruction head (ModernELECTRA, Eq. 5-6).

    b_i = LN((1 - a_i) h_l + a_i h_r),  a_i = (i - l) / (w - 1)
    logits = E_D . tau(phi(b_i)) + beta,  phi: d -> 4d -> d MLP,  tau: dense -> GELU -> LN
    tau (and beta's initial value) can be copied from the generator LM head and frozen.
    The head is discarded after pre-training.
    """

    def __init__(self, cfg: ModelConfig, transform_from: Optional[MLMHead] = None):
        super().__init__()
        d = cfg.hidden_size
        self.window_norm = nn.LayerNorm(d, eps=cfg.layer_norm_eps)
        self.ffn_in = nn.Linear(d, 4 * d)
        self.ffn_out = nn.Linear(4 * d, d)
        self.act = F.gelu
        self.apply(lambda m: init_weights(m, cfg.initializer_range))
        if transform_from is not None:
            self.transform = copy.deepcopy(transform_from)  # dense + act + LayerNorm (+ bias, unused)
            self.transform.requires_grad_(False)
            self.bias = nn.Parameter(transform_from.bias.detach().clone())
            del self.transform.bias
        else:
            self.transform = MLMHead(cfg)
            self.transform.apply(lambda m: init_weights(m, cfg.initializer_range))
            self.bias = nn.Parameter(torch.zeros(cfg.vocab_size))
            del self.transform.bias

    def forward(self, h_left, h_right, alpha, embedding_weight) -> torch.Tensor:
        b = self.window_norm((1.0 - alpha) * h_left + alpha * h_right)
        z = self.ffn_out(self.act(self.ffn_in(b)))
        return F.linear(self.transform.transform(z), embedding_weight, self.bias)

    def _chunk_loss(self, h_left, h_right, alpha, embedding_weight, targets):
        logits = self(h_left, h_right, alpha, embedding_weight).float()
        loss = F.cross_entropy(logits, targets, reduction="sum")
        correct = (logits.argmax(dim=-1) == targets).sum()
        return loss, correct

    def loss(self, h_left, h_right, alpha, embedding_weight, targets, chunk_size: int = 8192):
        """Summed cross-entropy and number of correct predictions over all targets.

        Computed by chunks with activation checkpointing: the [chunk, V] logits are never
        kept in memory for the backward pass.
        """
        total = h_left.new_zeros((), dtype=torch.float32)
        correct = torch.zeros((), dtype=torch.long, device=h_left.device)
        n = targets.shape[0]
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            args = (h_left[start:end], h_right[start:end], alpha[start:end], embedding_weight, targets[start:end])
            if torch.is_grad_enabled():
                chunk_loss, chunk_correct = checkpoint(self._chunk_loss, *args, use_reentrant=False)
            else:
                chunk_loss, chunk_correct = self._chunk_loss(*args)
            total = total + chunk_loss
            correct = correct + chunk_correct
        return total, correct


def sample_boundary_windows(valid: torch.Tensor, target_mask: torch.Tensor, min_width: int, max_width: int,
                            generator: Optional[torch.Generator] = None):
    """Sample one window [l, r] strictly containing each target position (ModernELECTRA, Eq. 4).

    valid:       [B, L] real (non padding) tokens, assumed left-aligned
    target_mask: [B, L] positions to reconstruct (real, non special tokens)
    The width w is uniform over the feasible widths in [min_width, max_width], then l is
    uniform in {i - w + 2, ..., i - 1} such that the whole window lies on real tokens.
    Returns (has_window [B, L] bool, left [B, L], right [B, L], alpha [B, L] float).
    """
    batch, length = valid.shape
    device = valid.device
    n_real = valid.sum(dim=1)
    pos = torch.arange(length, device=device).view(1, length, 1)
    widths = torch.arange(min_width, max_width + 1, device=device).view(1, 1, -1)
    lo = (pos - widths + 2).clamp(min=0).expand(batch, -1, -1)
    hi = torch.minimum(pos - 1, n_real.view(batch, 1, 1) - widths)
    feasible = (lo <= hi) & target_mask.unsqueeze(-1)
    scores = torch.rand(feasible.shape, device=device, generator=generator).masked_fill(~feasible, -1.0)
    choice = scores.argmax(dim=-1, keepdim=True)
    has_window = feasible.any(dim=-1)
    width = (min_width + choice).squeeze(-1)
    lo_c = lo.gather(-1, choice).squeeze(-1)
    hi_c = hi.gather(-1, choice).squeeze(-1)
    count = (hi_c - lo_c + 1).clamp(min=1)
    u = torch.rand((batch, length), device=device, generator=generator)
    left = lo_c + torch.minimum((u * count).long(), count - 1)
    right = left + width - 1
    alpha = (pos.view(1, length) - left).float() / (width - 1).float()
    return has_window, left, right, alpha
