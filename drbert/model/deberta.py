"""DeBERTa-v2/v3 encoder with disentangled attention (CamemBERTaV2 / DeBERTaV3 architecture).

Numerically equivalent to ``transformers.DebertaV2Model`` and using the same parameter
names, so dense checkpoints export to Hugging Face without conversion code. Differences
are purely implementation choices:
* the content->position (c2p) and position->content (p2c) terms are computed on the small
  [B, H, L, 2k] tensors and gathered with precomputed flat indices shared by all layers;
* ``attention_implementation: sdpa`` feeds them as an additive bias to
  ``F.scaled_dot_product_attention`` (fused memory-efficient kernel, no stored softmax);
* any FFN can be replaced by a Mixture-of-Experts layer (``model.moe``).

This file and moe.py are shipped with the exported MoE models, whose Hugging Face code
(modeling_drbert_moe.py) builds the encoder with them: they import nothing else from the toolkit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .moe import MoEFeedForward

# A drbert.config.ModelConfig, or any object with its attributes (the exported MoE models build one
# from their Hugging Face config). Not imported: see the module docstring.
ModelConfig = Any


def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


ACT2FN = {"gelu": F.gelu, "gelu_tanh": _gelu_tanh, "gelu_new": _gelu_tanh, "relu": F.relu, "silu": F.silu}


# =============================================================================
# Relative positions
# =============================================================================


def make_log_bucket_position(relative_pos: torch.Tensor, bucket_size: int, max_position: int) -> torch.Tensor:
    """Log-bucketed relative positions (same float32 arithmetic as transformers' DeBERTa-v2)."""
    sign = torch.sign(relative_pos)
    mid = bucket_size // 2
    abs_pos = torch.where(
        (relative_pos < mid) & (relative_pos > -mid),
        torch.tensor(mid - 1).type_as(relative_pos),
        torch.abs(relative_pos),
    )
    log_pos = torch.ceil(torch.log(abs_pos / mid) / torch.log(torch.tensor((max_position - 1) / mid)) * (mid - 1)) + mid
    return torch.where(abs_pos <= mid, relative_pos.type_as(log_pos), log_pos * sign)


def relative_position_indices(seq_len: int, cfg: ModelConfig, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flat gather indices of the c2p and p2c terms, each of shape [L * L].

    c2p[i, j] = C[i, clamp(r(i, j) + k)]        with C = q . pos_k^T   ([L, 2k])
    p2c[i, j] = P[j, clamp(-r(j, i) + k)]       with P = k . pos_q^T   ([L, 2k])
    where r(i, j) is the (bucketed) relative position i - j and k the attention span.
    """
    ids = torch.arange(seq_len, device=device)
    rel = ids[:, None] - ids[None, :]
    if cfg.position_buckets > 0 and cfg.resolved_max_relative_positions > 0:
        rel = make_log_bucket_position(rel, cfg.position_buckets, cfg.resolved_max_relative_positions)
    rel = rel.to(torch.long)
    span = cfg.pos_ebd_size
    c2p = torch.clamp(rel + span, 0, 2 * span - 1)
    p2c = torch.clamp(-rel + span, 0, 2 * span - 1)
    row = ids[:, None] * (2 * span)
    col = ids[None, :] * (2 * span)
    return (row + c2p).reshape(-1), (col + p2c.t()).reshape(-1)


# =============================================================================
# Building blocks (parameter names follow transformers' DebertaV2*)
# =============================================================================


class DisentangledSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        all_head = self.num_heads * self.head_dim
        self.query_proj = nn.Linear(cfg.hidden_size, all_head)
        self.key_proj = nn.Linear(cfg.hidden_size, all_head)
        self.value_proj = nn.Linear(cfg.hidden_size, all_head)
        self.share_att_key = cfg.share_att_key
        self.relative_attention = cfg.relative_attention
        self.use_c2p = cfg.relative_attention and "c2p" in cfg.pos_att_type
        self.use_p2c = cfg.relative_attention and "p2c" in cfg.pos_att_type
        if self.relative_attention:
            self.pos_ebd_size = cfg.pos_ebd_size
            self.pos_dropout = nn.Dropout(cfg.hidden_dropout_prob)
            if not self.share_att_key:
                if "c2p" in cfg.pos_att_type:
                    self.pos_key_proj = nn.Linear(cfg.hidden_size, all_head)
                if "p2c" in cfg.pos_att_type:
                    self.pos_query_proj = nn.Linear(cfg.hidden_size, all_head)
        scale_factor = 1 + int("c2p" in cfg.pos_att_type) + int("p2c" in cfg.pos_att_type)
        self.scale = math.sqrt(self.head_dim * scale_factor)
        self.dropout = nn.Dropout(cfg.attention_probs_dropout_prob)
        self.implementation = cfg.attention_implementation

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, H*D] -> [B, H, L, D]
        b, length, _ = x.shape
        return x.view(b, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _project_positions(self, proj: nn.Linear, rel_embeddings: torch.Tensor) -> torch.Tensor:  # -> [H, 2k, D]
        return proj(rel_embeddings).view(-1, self.num_heads, self.head_dim).transpose(0, 1)

    def relative_bias(self, q, k, rel_index, rel_embeddings) -> Optional[torch.Tensor]:
        """c2p + p2c scores, already divided by the attention scale: [B, H, L, L]."""
        b, h, length, _ = q.shape
        c2p_index, p2c_index = rel_index
        two_span = rel_embeddings.shape[0]
        bias = None
        if self.use_c2p:
            pos_key = self._project_positions(self.key_proj if self.share_att_key else self.pos_key_proj, rel_embeddings)
            c2p = torch.matmul(q, pos_key.transpose(-1, -2)) / self.scale  # [B, H, L, 2k]
            index = c2p_index.view(1, 1, -1).expand(b, h, -1)
            bias = c2p.reshape(b, h, length * two_span).gather(-1, index).view(b, h, length, length)
        if self.use_p2c:
            pos_query = self._project_positions(
                self.query_proj if self.share_att_key else self.pos_query_proj, rel_embeddings
            )
            p2c = torch.matmul(k, pos_query.transpose(-1, -2)) / self.scale  # [B, H, L, 2k]
            index = p2c_index.view(1, 1, -1).expand(b, h, -1)
            p2c = p2c.reshape(b, h, length * two_span).gather(-1, index).view(b, h, length, length)
            bias = p2c if bias is None else bias + p2c
        return bias

    def forward(self, hidden_states, key_mask, rel_index, rel_embeddings, query_states=None) -> torch.Tensor:
        if query_states is None:
            query_states = hidden_states
        q = self._split_heads(self.query_proj(query_states))
        k = self._split_heads(self.key_proj(hidden_states))
        v = self._split_heads(self.value_proj(hidden_states))
        b, h, length, d = q.shape
        bias = None
        if self.relative_attention and (self.use_c2p or self.use_p2c):
            rel_embeddings = self.pos_dropout(rel_embeddings)[: 2 * self.pos_ebd_size]
            bias = self.relative_bias(q, k, rel_index, rel_embeddings)
        if self.implementation == "sdpa":
            attn_mask = bias
            if key_mask is not None:
                if attn_mask is None:
                    attn_mask = key_mask
                else:
                    attn_mask = attn_mask.masked_fill(~key_mask, torch.finfo(attn_mask.dtype).min)
            context = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.dropout.p if self.training else 0.0, scale=1.0 / self.scale
            )
        else:
            scores = torch.matmul(q, k.transpose(-1, -2) / self.scale)
            if bias is not None:
                scores = scores + bias
            if key_mask is not None:
                scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
            probs = self.dropout(torch.softmax(scores, dim=-1))
            context = torch.matmul(probs, v)
        return context.transpose(1, 2).reshape(b, length, h * d)


class DebertaSelfOutput(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        return self.LayerNorm(self.dropout(self.dense(hidden_states)) + input_tensor)


class DebertaAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self = DisentangledSelfAttention(cfg)
        self.output = DebertaSelfOutput(cfg)

    def forward(self, hidden_states, key_mask, rel_index, rel_embeddings, query_states=None):
        context = self.self(hidden_states, key_mask, rel_index, rel_embeddings, query_states)
        return self.output(context, hidden_states if query_states is None else query_states)


class DebertaIntermediate(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.act = ACT2FN[cfg.hidden_act]

    def forward(self, hidden_states):
        return self.act(self.dense(hidden_states))


class DebertaOutput(nn.Module):
    def __init__(self, cfg: ModelConfig, with_dense: bool = True):
        super().__init__()
        self.dense = nn.Linear(cfg.intermediate_size, cfg.hidden_size) if with_dense else None
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        if self.dense is not None:
            hidden_states = self.dense(hidden_states)
        return self.LayerNorm(self.dropout(hidden_states) + input_tensor)


class DebertaLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, use_moe: bool = False):
        super().__init__()
        self.attention = DebertaAttention(cfg)
        self.use_moe = use_moe
        if use_moe:
            moe = cfg.moe
            self.moe = MoEFeedForward(
                hidden_size=cfg.hidden_size,
                intermediate_size=moe.expert_intermediate_size or cfg.intermediate_size,
                num_experts=moe.num_experts,
                top_k=moe.top_k,
                activation=ACT2FN[cfg.hidden_act],
                implementation=moe.implementation,
                capacity_factor=moe.capacity_factor,
                normalize_top_k=moe.normalize_top_k,
                router_jitter=moe.router_jitter,
                num_shared_experts=moe.num_shared_experts,
                initializer_range=cfg.initializer_range,
            )
            self.output = DebertaOutput(cfg, with_dense=False)
        else:
            self.intermediate = DebertaIntermediate(cfg)
            self.output = DebertaOutput(cfg)

    def forward(self, hidden_states, key_mask, rel_index, rel_embeddings, query_states=None, token_mask=None):
        attention_output = self.attention(hidden_states, key_mask, rel_index, rel_embeddings, query_states)
        if self.use_moe:
            ffn, aux = self.moe(attention_output, token_mask)
            return self.output(ffn, attention_output), aux
        return self.output(self.intermediate(attention_output), attention_output), None


class DebertaEmbeddings(nn.Module):
    def __init__(self, cfg: ModelConfig, has_word_embeddings: bool = True):
        super().__init__()
        self.pad_token_id = cfg.pad_token_id
        emb = cfg.emb_size
        self.word_embeddings = (
            nn.Embedding(cfg.vocab_size, emb, padding_idx=cfg.pad_token_id) if has_word_embeddings else None
        )
        self.position_embeddings = nn.Embedding(cfg.max_position_embeddings, emb) if cfg.position_biased_input else None
        self.embed_proj = nn.Linear(emb, cfg.hidden_size, bias=False) if emb != cfg.hidden_size else None
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, input_ids, mask=None, word_embeddings_weight=None):
        weight = word_embeddings_weight if word_embeddings_weight is not None else self.word_embeddings.weight
        x = F.embedding(input_ids, weight, padding_idx=self.pad_token_id)
        if self.position_embeddings is not None:
            x = x + self.position_embeddings.weight[: input_ids.shape[1]].unsqueeze(0)
        if self.embed_proj is not None:
            x = self.embed_proj(x)
        x = self.LayerNorm(x)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return self.dropout(x)


@dataclass
class EncoderContext:
    """What a layer needs besides its input (reused by the Enhanced Mask Decoder)."""

    key_mask: Optional[torch.Tensor]
    token_mask: Optional[torch.Tensor]
    rel_index: Optional[Tuple[torch.Tensor, torch.Tensor]]
    rel_embeddings: Optional[torch.Tensor]


@dataclass
class EncoderOutput:
    last_hidden_state: torch.Tensor
    hidden_states: Optional[List[torch.Tensor]]
    aux: List[torch.Tensor]  # one [3] tensor per MoE layer (load balancing, z-loss, max load)
    context: EncoderContext


class DebertaEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        n = cfg.num_hidden_layers
        self.layer = nn.ModuleList([DebertaLayer(cfg, cfg.moe.is_moe_layer(i, n)) for i in range(n)])
        self.relative_attention = cfg.relative_attention
        if self.relative_attention:
            self.rel_embeddings = nn.Embedding(cfg.pos_ebd_size * 2, cfg.hidden_size)
        self.norm_rel_ebd = [x.strip() for x in cfg.norm_rel_ebd.lower().split("|")]
        if "layer_norm" in self.norm_rel_ebd:
            self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.gradient_checkpointing = cfg.gradient_checkpointing

    def get_rel_embedding(self) -> Optional[torch.Tensor]:
        if not self.relative_attention:
            return None
        rel = self.rel_embeddings.weight
        if "layer_norm" in self.norm_rel_ebd:
            rel = self.LayerNorm(rel)
        return rel

    def run_layer(self, layer, hidden_states, context: EncoderContext, query_states=None):
        args = (hidden_states, context.key_mask, context.rel_index, context.rel_embeddings, query_states, context.token_mask)
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(layer, *args, use_reentrant=False)
        return layer(*args)

    def forward(self, hidden_states, key_mask=None, token_mask=None, skip_last_layer=False, output_hidden_states=False):
        rel_index = None
        if self.relative_attention:
            rel_index = relative_position_indices(hidden_states.shape[1], self.config, hidden_states.device)
        context = EncoderContext(key_mask, token_mask, rel_index, self.get_rel_embedding())
        layers = self.layer[:-1] if skip_last_layer else self.layer
        all_hidden = [hidden_states] if output_hidden_states else None
        aux = []
        for layer in layers:
            hidden_states, layer_aux = self.run_layer(layer, hidden_states, context)
            if layer_aux is not None:
                aux.append(layer_aux)
            if all_hidden is not None:
                all_hidden.append(hidden_states)
        return EncoderOutput(hidden_states, all_hidden, aux, context)


def init_weights(module: nn.Module, std: float) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, MoEFeedForward):
        module.reset_parameters()


class DebertaModel(nn.Module):
    """Embeddings + encoder (the backbone exported as ``DebertaV2Model``)."""

    def __init__(self, cfg: ModelConfig, has_word_embeddings: bool = True):
        super().__init__()
        if cfg.vocab_size is None:
            raise ValueError("model.vocab_size must be resolved before building the model")
        self.config = cfg
        self.embeddings = DebertaEmbeddings(cfg, has_word_embeddings)
        self.encoder = DebertaEncoder(cfg)
        self.apply(lambda m: init_weights(m, cfg.initializer_range))

    def forward(self, input_ids, attention_mask=None, word_embeddings_weight=None, skip_last_layer=False,
                output_hidden_states=False) -> EncoderOutput:
        key_mask = token_mask = None
        if attention_mask is not None:
            token_mask = attention_mask.bool()
            key_mask = token_mask[:, None, None, :]
        x = self.embeddings(input_ids, attention_mask, word_embeddings_weight)
        return self.encoder(x, key_mask, token_mask, skip_last_layer, output_hidden_states)
