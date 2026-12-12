"""DeBERTa-v2/v3 encoder with disentangled attention (CamemBERTaV2 / DeBERTaV3 architecture).

Numerically equivalent to ``transformers.DebertaV2Model`` and using the same parameter
names, so dense checkpoints export to Hugging Face without conversion code. Differences
are purely implementation choices:
* the content->position (c2p) and position->content (p2c) terms are computed on the small
  [B, H, L, 2k] tensors and gathered with precomputed flat indices shared by all layers;
* ``attention_implementation: sdpa`` feeds them as an additive bias to
  ``F.scaled_dot_product_attention`` (fused memory-efficient kernel, no stored softmax);
* any FFN can be replaced by a Mixture-of-Experts layer (``model.moe``).

``model.residual`` chooses the connection around each sub-layer (attention, FFN): ``post_norm``
(DeBERTa, the only one that transformers' DebertaV2Model computes), ``pre_norm``, or the
hyper-connections ``hc`` / ``mhc`` (hyper_connections.py), pre-norm with several residual streams.

``model.ffn_type`` chooses the FFN (MoE experts included): ``standard`` (DeBERTa, act(x W1) W2), or the
gated FFNs of Shazeer 2020, ``geglu`` (GELU(x W) * x V) W2 and ``swiglu`` (SiLU(x W) * x V) W2.

``model.residual_attention`` adds to the attention scores of each layer those of the previous one
(RealFormer, He et al. 2021): softmax(R_l) with R_l = a_l S_l + b_l R_(l-1), where S_l are the scores of
layer l (q k^T + c2p + p2c, scaled) and (a_l, b_l) = (1, 0) for ``none``, (1, 1) for ``sum``,
(1/l, (l-1)/l) for ``mean``, (1, alpha_l) for ``learned``. R_l is computed and passed on in float32,
without the padding mask, which every layer applies itself (as in the official code of RealFormer).

This file, moe.py and hyper_connections.py are shipped with the models exported with their code
(MoE, pre-norm, hyper-connections, gated FFN, residual attention), whose Hugging Face code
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

from .hyper_connections import HyperConnection
from .moe import MoEFeedForward

# A drbert.config.ModelConfig, or any object with its attributes (the exported MoE models build one
# from their Hugging Face config). Not imported: see the module docstring.
ModelConfig = Any
HYPER_CONNECTIONS = ("hc", "mhc")
RESIDUAL_ATTENTIONS = ("none", "sum", "mean", "learned")


def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


ACT2FN = {"gelu": F.gelu, "gelu_tanh": _gelu_tanh, "gelu_new": _gelu_tanh, "relu": F.relu, "silu": F.silu}

# model.ffn_type -> activation of the gated FFNs (None: the standard FFN, which uses model.hidden_act).
# GEGLU and SwiGLU of Shazeer 2020: GELU, and Swish with beta = 1, i.e. SiLU.
FFN_GATE_ACTIVATIONS = {"standard": None, "geglu": "gelu", "swiglu": "silu"}


def ffn_activation(cfg: ModelConfig) -> Tuple[Any, bool]:
    """The activation of the FFNs (and MoE experts) of ``cfg``, and whether they are gated."""
    if cfg.ffn_type not in FFN_GATE_ACTIVATIONS:
        raise ValueError(f"Unknown ffn_type '{cfg.ffn_type}': choose among {list(FFN_GATE_ACTIVATIONS)}")
    gate = FFN_GATE_ACTIVATIONS[cfg.ffn_type]
    return ACT2FN[gate or cfg.hidden_act], gate is not None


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
    """``index``: the position of the layer in the encoder (residual attention: l = index + 1)."""

    def __init__(self, cfg: ModelConfig, index: int = 0):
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
        self.residual_attention = cfg.residual_attention
        if self.residual_attention not in RESIDUAL_ATTENTIONS:
            raise ValueError(f"Unknown residual_attention '{self.residual_attention}': choose among {list(RESIDUAL_ATTENTIONS)}")
        self.layer_number = index + 1
        # The scores R_l go to the next layer: the last one has none (nor its reruns by the Enhanced Mask Decoder)
        self.return_scores = self.residual_attention != "none" and index < cfg.num_hidden_layers - 1
        # learned: alpha_l, from the second layer on (the first one has no previous scores)
        learned = self.residual_attention == "learned" and index > 0
        self.residual_alpha = nn.Parameter(torch.ones(1)) if learned else None

    def residual_coefficients(self) -> Tuple[float, Any]:
        """(a_l, b_l) of the residual attention R_l = a_l S_l + b_l R_(l-1)."""
        if self.residual_attention == "mean":
            return 1.0 / self.layer_number, (self.layer_number - 1) / self.layer_number
        if self.residual_alpha is not None:
            return 1.0, self.residual_alpha
        return 1.0, 1.0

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

    def residual(self, q, k, v, bias, key_mask, prev_scores) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Residual attention: the context [B, H, L, D] for softmax(R_l), and R_l = a S_l + b R_(l-1) for the next
        layer ([B, H, L, L] in float32, without the mask, which every layer applies; None for the last layer)."""
        a, b = self.residual_coefficients()
        # M = a (c2p + p2c) / scale + b R_(l-1) in float32: R_l without its content-to-content term a q k^T / scale
        # (the additions promote the bfloat16 terms to float32 without a copy of their own)
        m = None
        if prev_scores is not None:
            m = prev_scores if isinstance(b, float) and b == 1.0 else b * prev_scores
            if bias is not None:
                m = torch.add(m, bias, alpha=a)
        elif bias is not None:
            m = bias.float() if a == 1.0 else a * bias.float()
        scores = None
        if self.return_scores or self.implementation != "sdpa":
            content = torch.matmul(q, k.transpose(-1, -2))
            scores = content.float().mul_(a / self.scale) if m is None else torch.add(m, content, alpha=a / self.scale)
        if self.implementation == "sdpa":
            if prev_scores is None:  # no previous scores (the first layer): the mask of DeBERTa
                attn_mask = None if bias is None else (bias if a == 1.0 else a * bias)
            else:
                # The fused kernel adds the mask M to a q k^T / scale, which it computes itself. Softmax is
                # invariant to a shift of each row: M minus its maximum over the real keys keeps, in bfloat16, the
                # precision of the largest scores (those which make the probabilities), whatever the size of the
                # scores accumulated over the layers.
                reference = m.detach()
                if key_mask is not None:
                    reference = reference.masked_fill(~key_mask, float("-inf"))
                attn_mask = (m - reference.amax(dim=-1, keepdim=True)).to(q.dtype)
            if key_mask is not None:
                attn_mask = key_mask if attn_mask is None else attn_mask.masked_fill(
                    ~key_mask, torch.finfo(attn_mask.dtype).min)
            context = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.dropout.p if self.training else 0.0, scale=a / self.scale
            )
        else:
            logits = scores if key_mask is None else scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
            probs = self.dropout(torch.softmax(logits, dim=-1))
            context = torch.matmul(probs.to(v.dtype), v)
        return context, scores if self.return_scores else None

    def forward(self, hidden_states, key_mask, rel_index, rel_embeddings, query_states=None,
                prev_scores=None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns the context [B, L, H*D] and, with residual attention, the scores R_l of the layer for the next
        one (``prev_scores`` of the next layer; None for the first layer and without residual attention)."""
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
        if self.residual_attention != "none":
            context, scores = self.residual(q, k, v, bias, key_mask, prev_scores)
            return context.transpose(1, 2).reshape(b, length, h * d), scores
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
        return context.transpose(1, 2).reshape(b, length, h * d), None


class DebertaSelfOutput(nn.Module):
    """dense -> dropout, then post-norm: LayerNorm(+ input). Without ``with_norm`` (pre-norm), the
    residual connection is left to the layer."""

    def __init__(self, cfg: ModelConfig, with_norm: bool = True):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps) if with_norm else None
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor=None):
        hidden_states = self.dropout(self.dense(hidden_states))
        if self.LayerNorm is None:
            return hidden_states
        return self.LayerNorm(hidden_states + input_tensor)


class DebertaAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, with_norm: bool = True, index: int = 0):
        super().__init__()
        self.self = DisentangledSelfAttention(cfg, index)
        self.output = DebertaSelfOutput(cfg, with_norm)

    def forward(self, hidden_states, key_mask, rel_index, rel_embeddings, query_states=None, prev_scores=None):
        """Returns the output and the residual attention scores of the layer (see DisentangledSelfAttention)."""
        context, scores = self.self(hidden_states, key_mask, rel_index, rel_embeddings, query_states, prev_scores)
        return self.output(context, hidden_states if query_states is None else query_states), scores


class DebertaIntermediate(nn.Module):
    """First part of the FFN: act(x W1 + b1), or with a gated FFN (``ffn_type`` geglu / swiglu)
    act(x W + b) * (x V + c), where W is ``dense`` and V is ``up_proj``. ``DebertaOutput`` applies the
    last matrix (W2)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.act, gated = ffn_activation(cfg)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size) if gated else None

    def forward(self, hidden_states):
        h = self.act(self.dense(hidden_states))
        if self.up_proj is not None:
            h = h * self.up_proj(hidden_states)
        return h


class DebertaOutput(nn.Module):
    """Second linear of the FFN (absent after MoE experts) -> dropout, then post-norm as DebertaSelfOutput."""

    def __init__(self, cfg: ModelConfig, with_dense: bool = True, with_norm: bool = True):
        super().__init__()
        self.dense = nn.Linear(cfg.intermediate_size, cfg.hidden_size) if with_dense else None
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps) if with_norm else None
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor=None):
        if self.dense is not None:
            hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        if self.LayerNorm is None:
            return hidden_states
        return self.LayerNorm(hidden_states + input_tensor)


class DebertaLayer(nn.Module):
    """Attention then FFN (or MoE), with the connection of ``cfg.residual`` around each of them.

    ``index`` is the position of the layer in the encoder (hyper-connections: which stream each
    sub-layer reads at initialisation; residual attention: the coefficients of ``mean``, and whether
    the layer passes its scores on).
    """

    def __init__(self, cfg: ModelConfig, use_moe: bool = False, index: int = 0):
        super().__init__()
        self.residual = cfg.residual
        post_norm = self.residual == "post_norm"
        self.attention = DebertaAttention(cfg, with_norm=post_norm, index=index)
        self.use_moe = use_moe
        if use_moe:
            moe = cfg.moe
            activation, gated = ffn_activation(cfg)
            self.moe = MoEFeedForward(
                hidden_size=cfg.hidden_size,
                intermediate_size=moe.expert_intermediate_size or cfg.intermediate_size,
                num_experts=moe.num_experts,
                top_k=moe.top_k,
                activation=activation,
                gated=gated,
                implementation=moe.implementation,
                capacity_factor=moe.capacity_factor,
                normalize_top_k=moe.normalize_top_k,
                router_jitter=moe.router_jitter,
                num_shared_experts=moe.num_shared_experts,
                initializer_range=cfg.initializer_range,
            )
            self.output = DebertaOutput(cfg, with_dense=False, with_norm=post_norm)
        else:
            self.intermediate = DebertaIntermediate(cfg)
            self.output = DebertaOutput(cfg, with_norm=post_norm)
        if not post_norm:  # pre-norm: each sub-layer normalises its input
            self.attention_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
            self.ffn_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        if self.residual in HYPER_CONNECTIONS:
            hc = cfg.hyper_connections
            options = dict(kind=self.residual, dynamic=hc.dynamic, gate_init=hc.gate_init,
                           sinkhorn_iterations=hc.sinkhorn_iterations, eps=cfg.layer_norm_eps)
            self.attention_hc = HyperConnection(cfg.hidden_size, hc.rate, 2 * index, **options)
            self.ffn_hc = HyperConnection(cfg.hidden_size, hc.rate, 2 * index + 1, **options)

    def output_projections(self) -> List[torch.Tensor]:
        """The weights that write to the residual stream: attention output, second linear of the FFN or experts."""
        weights = [self.attention.output.dense.weight]
        if self.use_moe:
            weights.append(self.moe.w2)
            if self.moe.shared_out is not None:
                weights.append(self.moe.shared_out.weight)
        else:
            weights.append(self.output.dense.weight)
        return weights

    def _feed_forward(self, hidden_states, token_mask):
        if self.use_moe:
            return self.moe(hidden_states, token_mask)
        return self.intermediate(hidden_states), None

    def forward(self, hidden_states, key_mask, rel_index, rel_embeddings, query_states=None, token_mask=None,
                prev_scores=None):
        """hidden_states: [B, L, C], or the streams [B, L, n, C] with hyper-connections. ``prev_scores``: the
        residual attention scores of the previous layer. Returns (output, MoE aux or None, the residual
        attention scores of this layer for the next one or None)."""
        if self.residual == "post_norm":
            attention_output, scores = self.attention(
                hidden_states, key_mask, rel_index, rel_embeddings, query_states, prev_scores
            )
            ffn, aux = self._feed_forward(attention_output, token_mask)
            return self.output(ffn, attention_output), aux, scores
        if query_states is not None:
            raise ValueError("The Enhanced Mask Decoder (query_states) needs model.residual: post_norm")

        def attention(x):
            return self.attention(self.attention_norm(x), key_mask, rel_index, rel_embeddings, prev_scores=prev_scores)

        def feed_forward(x):
            ffn, aux = self._feed_forward(self.ffn_norm(x), token_mask)
            return self.output(ffn), aux

        if self.residual == "pre_norm":
            attention_output, scores = attention(hidden_states)
            hidden_states = hidden_states + attention_output
            ffn, aux = feed_forward(hidden_states)
            return hidden_states + ffn, aux, scores
        x, mix, post = self.attention_hc.width(hidden_states)
        attention_output, scores = attention(x)
        streams = self.attention_hc.depth(hidden_states, mix, post, attention_output)
        x, mix, post = self.ffn_hc.width(streams)
        ffn, aux = feed_forward(x)
        return self.ffn_hc.depth(streams, mix, post, ffn), aux, scores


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
    # Residual attention: the scores that the last layer run by the encoder passes on (when the encoder
    # skips the last layer, those of layer L-1, with which the Enhanced Mask Decoder reruns the last layer)
    attention_scores: Optional[torch.Tensor] = None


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
        self.layer = nn.ModuleList([DebertaLayer(cfg, cfg.moe.is_moe_layer(i, n), i) for i in range(n)])
        self.relative_attention = cfg.relative_attention
        if self.relative_attention:
            self.rel_embeddings = nn.Embedding(cfg.pos_ebd_size * 2, cfg.hidden_size)
        self.norm_rel_ebd = [x.strip() for x in cfg.norm_rel_ebd.lower().split("|")]
        if "layer_norm" in self.norm_rel_ebd:
            self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.residual = cfg.residual
        self.num_streams = cfg.hyper_connections.rate if self.residual in HYPER_CONNECTIONS else 1
        if self.residual != "post_norm":  # pre-norm: the residual stream is normalised after the last layer
            self.final_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.gradient_checkpointing = cfg.gradient_checkpointing

    def get_rel_embedding(self) -> Optional[torch.Tensor]:
        if not self.relative_attention:
            return None
        rel = self.rel_embeddings.weight
        if "layer_norm" in self.norm_rel_ebd:
            rel = self.LayerNorm(rel)
        return rel

    def run_layer(self, layer, hidden_states, context: EncoderContext, query_states=None, prev_scores=None):
        """Returns (output, MoE aux or None, residual attention scores or None): see DebertaLayer."""
        args = (hidden_states, context.key_mask, context.rel_index, context.rel_embeddings, query_states,
                context.token_mask, prev_scores)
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
        hyper = self.residual in HYPER_CONNECTIONS
        if hyper:  # the embedding is copied into the n streams [B, L, n, C], kept in float32
            hidden_states = hidden_states.float().unsqueeze(-2).expand(-1, -1, self.num_streams, -1).contiguous()
        aux = []
        scores = None  # residual attention: the scores R of the previous layer
        for layer in layers:
            hidden_states, layer_aux, scores = self.run_layer(layer, hidden_states, context, prev_scores=scores)
            if layer_aux is not None:
                aux.append(layer_aux)
            if all_hidden is not None:
                all_hidden.append(self.merge_streams(hidden_states) if hyper else hidden_states)
        context.attention_scores = scores
        if self.residual != "post_norm":
            if hyper:
                hidden_states = self.merge_streams(hidden_states)
            hidden_states = self.final_norm(hidden_states.to(self.final_norm.weight.dtype))
            if all_hidden is not None:
                all_hidden[-1] = hidden_states  # as in the pre-norm models of transformers: the last one is normalised
        return EncoderOutput(hidden_states, all_hidden, aux, context)

    @staticmethod
    def merge_streams(streams: torch.Tensor) -> torch.Tensor:
        """The mean of the streams. HC sums them: the same output through the final LayerNorm (up to its eps),
        and hidden states on the scale of one stream (equal to those of pre_norm at initialisation)."""
        return streams.mean(dim=-2)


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
        if cfg.residual in HYPER_CONNECTIONS and cfg.hyper_connections.scale_output_init:
            # HC paper, Sec. 4: the init std of the output modules multiplied by sqrt(n), in all layers
            factor = math.sqrt(cfg.hyper_connections.rate)
            with torch.no_grad():
                for layer in self.encoder.layer:
                    for weight in layer.output_projections():
                        weight.mul_(factor)

    def forward(self, input_ids, attention_mask=None, word_embeddings_weight=None, skip_last_layer=False,
                output_hidden_states=False) -> EncoderOutput:
        key_mask = token_mask = None
        if attention_mask is not None:
            token_mask = attention_mask.bool()
            key_mask = token_mask[:, None, None, :]
        x = self.embeddings(input_ids, attention_mask, word_embeddings_weight)
        return self.encoder(x, key_mask, token_mask, skip_last_layer, output_hidden_states)
