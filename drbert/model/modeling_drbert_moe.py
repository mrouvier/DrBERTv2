"""Hugging Face models of the checkpoints exported with their code: a DeBERTa-v2/v3 encoder in which
the feed-forward layer of some layers is a Mixture of Experts (top-k routing), and/or with pre-norm or
hyper-connections (HC, mHC) around its sub-layers (``residual`` in config.json), and/or with gated
feed-forward layers, GeGLU or SwiGLU (``ffn_type`` in config.json), and/or with residual attention,
RealFormer (``residual_attention`` in config.json).

    model = AutoModelForTokenClassification.from_pretrained(path, trust_remote_code=True, num_labels=9)

Shipped with the exported models, with configuration_drbert_moe.py, deberta.py, moe.py and
hyper_connections.py: the encoder is the one of the toolkit, so that the exported model computes what
was pre-trained. These files only import each other, by relative imports, which transformers copies next
to this one (it copies the files that this one imports: moe.py and hyper_connections.py are imported
here for that reason too).

While a task is trained, its loss includes the auxiliary loss of the MoE layers, weighted as in
pre-training (``moe.aux_loss_weight`` and ``moe.z_loss_weight`` of config.json, 0 to leave it out).
With ``moe.freeze`` true in config.json, the MoE layers (router and experts) are not trained: their
weights are loaded with ``requires_grad`` False, which the Trainer leaves out of its optimizer, and
only the other weights and the head of the task learn.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput, MaskedLMOutput, SequenceClassifierOutput, TokenClassifierOutput

from .configuration_drbert_moe import DrBertMoEConfig
from .deberta import ACT2FN, DebertaEmbeddings, DebertaEncoder, DisentangledSelfAttention
from .hyper_connections import HyperConnection
from .moe import MoEFeedForward, weighted_auxiliary_loss

try:  # transformers >= 5: these functions leave alone the weights that were loaded
    from transformers import initialization as init
except ImportError:
    from torch.nn import init


def backbone_config(config: DrBertMoEConfig) -> SimpleNamespace:
    """What deberta.py and moe.py read: the attributes of the toolkit's ModelConfig."""
    moe = config.moe
    moe_layers = {int(i) for i in moe["layers"]}
    max_relative = config.max_relative_positions if config.max_relative_positions >= 1 else config.max_position_embeddings
    return SimpleNamespace(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        emb_size=config.embedding_size or config.hidden_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        intermediate_size=config.intermediate_size,
        hidden_act=config.hidden_act,
        ffn_type=getattr(config, "ffn_type", "standard"),
        hidden_dropout_prob=config.hidden_dropout_prob,
        attention_probs_dropout_prob=config.attention_probs_dropout_prob,
        max_position_embeddings=config.max_position_embeddings,
        relative_attention=config.relative_attention,
        position_buckets=config.position_buckets,
        resolved_max_relative_positions=max_relative,
        pos_ebd_size=config.position_buckets if config.position_buckets > 0 else max_relative,
        pos_att_type=list(config.pos_att_type),
        share_att_key=config.share_att_key,
        norm_rel_ebd=config.norm_rel_ebd,
        position_biased_input=config.position_biased_input,
        layer_norm_eps=config.layer_norm_eps,
        initializer_range=config.initializer_range,
        pad_token_id=config.pad_token_id,
        attention_implementation=config.attention_implementation,
        gradient_checkpointing=False,  # gradient_checkpointing_enable() sets it on the encoder
        residual=getattr(config, "residual", "post_norm"),
        residual_attention=getattr(config, "residual_attention", "none"),
        hyper_connections=SimpleNamespace(**config.hyper_connections),
        moe=SimpleNamespace(
            num_experts=moe["num_experts"],
            top_k=moe["top_k"],
            expert_intermediate_size=moe["expert_intermediate_size"],
            num_shared_experts=moe["num_shared_experts"],
            implementation=moe["implementation"],
            capacity_factor=moe["capacity_factor"],
            normalize_top_k=moe["normalize_top_k"],
            router_jitter=moe["router_jitter"],
            is_moe_layer=lambda index, num_layers: index in moe_layers,
        ),
    )


@dataclass
class DrBertMoEModelOutput(BaseModelOutput):
    """The outputs of the encoder, and the weighted auxiliary loss of its MoE layers."""

    aux_loss: Optional[torch.FloatTensor] = None


class DrBertMoEPreTrainedModel(PreTrainedModel):
    config_class = DrBertMoEConfig
    base_model_prefix = "deberta"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DebertaLayer"]
    # The losses are means over the batch: the Trainer divides them itself for gradient accumulation
    accepts_loss_kwargs = False

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.LayerNorm):
            init.ones_(module.weight)
            init.zeros_(module.bias)
        elif isinstance(module, MoEFeedForward):
            for weight in (module.w1, module.w2, module.w3):  # w3: gated experts only
                if weight is not None:
                    init.normal_(weight, mean=0.0, std=std)
            for bias in (module.w1_bias, module.w2_bias, module.w3_bias):
                if bias is not None:
                    init.zeros_(bias)
        elif isinstance(module, MaskedLMHead):
            init.zeros_(module.bias)
        elif isinstance(module, HyperConnection):
            pass  # its weights are set by its constructor (connections close to the identity)
        elif isinstance(module, DisentangledSelfAttention) and module.residual_alpha is not None:
            init.ones_(module.residual_alpha)  # residual attention learned: alpha_l = 1, i.e. RealFormer's sum

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        loaded = super().from_pretrained(*args, **kwargs)
        # transformers >= 5 loads every weight with requires_grad True: the MoE layers are frozen again
        (loaded[0] if isinstance(loaded, tuple) else loaded)._freeze_moe_layers()
        return loaded

    def _freeze_moe_layers(self):
        """With ``moe.freeze``, the MoE layers do not require gradients: the Trainer leaves them out of its optimizer."""
        if self.config.moe.get("freeze"):  # absent from the config.json of the exports made before the option
            for module in self.modules():
                if isinstance(module, MoEFeedForward):
                    module.requires_grad_(False)

    def _return_dict(self, return_dict):
        return return_dict if return_dict is not None else getattr(self.config, "use_return_dict", True)

    def _with_aux_loss(self, loss, outputs):
        """The loss of a task, plus the auxiliary loss of the MoE layers while the model is trained."""
        if self.training and outputs.aux_loss is not None:
            loss = loss + outputs.aux_loss
        return loss

    def _output(self, output_class, loss, logits, outputs, return_dict):
        if not self._return_dict(return_dict):
            rest = (logits,) if outputs.hidden_states is None else (logits, outputs.hidden_states)
            return rest if loss is None else (loss,) + rest
        return output_class(loss=loss, logits=logits, hidden_states=outputs.hidden_states)


class DrBertMoEModel(DrBertMoEPreTrainedModel):
    def __init__(self, config: DrBertMoEConfig):
        super().__init__(config)
        cfg = backbone_config(config)
        self.embeddings = DebertaEmbeddings(cfg)
        self.encoder = DebertaEncoder(cfg)
        self.post_init()
        self._freeze_moe_layers()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                output_attentions=None, output_hidden_states=None, return_dict=None):
        """``token_type_ids`` and ``position_ids`` are accepted and not used: the model has no token types,
        and its positions are relative. The attentions are not returned."""
        if input_ids is None or inputs_embeds is not None:
            raise ValueError("DrBertMoEModel takes input_ids (inputs_embeds is not supported)")
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states
        key_mask = token_mask = None
        if attention_mask is not None:
            token_mask = attention_mask.bool()
            key_mask = token_mask[:, None, None, :]
        out = self.encoder(self.embeddings(input_ids, attention_mask), key_mask, token_mask,
                           output_hidden_states=bool(output_hidden_states))
        moe = self.config.moe
        aux_loss = weighted_auxiliary_loss(out.aux, moe["aux_loss_weight"], moe["z_loss_weight"]) if out.aux else None
        hidden_states = tuple(out.hidden_states) if out.hidden_states is not None else None
        if not self._return_dict(return_dict):
            return tuple(v for v in (out.last_hidden_state, hidden_states, aux_loss) if v is not None)
        return DrBertMoEModelOutput(last_hidden_state=out.last_hidden_state, hidden_states=hidden_states, aux_loss=aux_loss)


class MaskedLMHead(nn.Module):
    """dense -> activation -> LayerNorm -> decoder tied to the word embeddings + bias (the toolkit's MLM head)."""

    def __init__(self, config: DrBertMoEConfig):
        super().__init__()
        embedding_size = config.embedding_size or config.hidden_size
        self.dense = nn.Linear(config.hidden_size, embedding_size)
        self.act = ACT2FN[config.hidden_act]
        self.LayerNorm = nn.LayerNorm(embedding_size, eps=config.layer_norm_eps)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, hidden_states, word_embeddings):
        return F.linear(self.LayerNorm(self.act(self.dense(hidden_states))), word_embeddings, self.bias)


class DrBertMoEForMaskedLM(DrBertMoEPreTrainedModel):
    def __init__(self, config: DrBertMoEConfig):
        super().__init__(config)
        self.deberta = DrBertMoEModel(config)
        self.mlm_head = MaskedLMHead(config)  # not `lm_head`, which transformers would tie to the word embeddings
        self.post_init()

    def get_output_embeddings(self):
        return None  # the head reads the word embeddings itself: nothing to tie

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                labels=None, output_attentions=None, output_hidden_states=None, return_dict=None):
        outputs = self.deberta(input_ids, attention_mask, inputs_embeds=inputs_embeds,
                               output_hidden_states=output_hidden_states, return_dict=True)
        logits = self.mlm_head(outputs.last_hidden_state, self.deberta.embeddings.word_embeddings.weight)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]).float(), labels.view(-1))
            loss = self._with_aux_loss(loss, outputs)
        return self._output(MaskedLMOutput, loss, logits, outputs, return_dict)


class DrBertMoEForTokenClassification(DrBertMoEPreTrainedModel):
    def __init__(self, config: DrBertMoEConfig):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.deberta = DrBertMoEModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                labels=None, output_attentions=None, output_hidden_states=None, return_dict=None):
        outputs = self.deberta(input_ids, attention_mask, inputs_embeds=inputs_embeds,
                               output_hidden_states=output_hidden_states, return_dict=True)
        logits = self.classifier(self.dropout(outputs.last_hidden_state))
        loss = None
        if labels is not None:  # -100: a sub-token without label
            loss = F.cross_entropy(logits.view(-1, self.num_labels).float(), labels.view(-1))
            loss = self._with_aux_loss(loss, outputs)
        return self._output(TokenClassifierOutput, loss, logits, outputs, return_dict)


class ContextPooler(nn.Module):
    """The pooler of DeBERTa: the [CLS] vector -> dropout -> dense -> activation."""

    def __init__(self, config: DrBertMoEConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.pooler_hidden_size)
        self.dropout = nn.Dropout(config.pooler_dropout)
        self.act = ACT2FN[config.pooler_hidden_act]

    def forward(self, hidden_states):
        return self.act(self.dense(self.dropout(hidden_states[:, 0])))


def sequence_classification_loss(config, logits, labels):
    """Regression (one label), classes (integer labels) or several classes per example (float labels), as in transformers."""
    num_labels = logits.shape[-1]
    if config.problem_type is None:
        if num_labels == 1:
            config.problem_type = "regression"
        elif labels.dtype in (torch.long, torch.int):
            config.problem_type = "single_label_classification"
        else:
            config.problem_type = "multi_label_classification"
    if config.problem_type == "regression":
        if num_labels == 1:
            return F.mse_loss(logits.view(-1).float(), labels.view(-1).float())
        return F.mse_loss(logits.float(), labels.float())
    if config.problem_type == "single_label_classification":
        return F.cross_entropy(logits.view(-1, num_labels).float(), labels.view(-1))
    return F.binary_cross_entropy_with_logits(logits.float(), labels.float())


class DrBertMoEForSequenceClassification(DrBertMoEPreTrainedModel):
    def __init__(self, config: DrBertMoEConfig):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.deberta = DrBertMoEModel(config)
        self.pooler = ContextPooler(config)
        dropout = getattr(config, "cls_dropout", None)
        self.dropout = nn.Dropout(config.hidden_dropout_prob if dropout is None else dropout)
        self.classifier = nn.Linear(config.pooler_hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                labels=None, output_attentions=None, output_hidden_states=None, return_dict=None):
        outputs = self.deberta(input_ids, attention_mask, inputs_embeds=inputs_embeds,
                               output_hidden_states=output_hidden_states, return_dict=True)
        logits = self.classifier(self.dropout(self.pooler(outputs.last_hidden_state)))
        loss = None
        if labels is not None:
            loss = self._with_aux_loss(sequence_classification_loss(self.config, logits, labels), outputs)
        return self._output(SequenceClassifierOutput, loss, logits, outputs, return_dict)
