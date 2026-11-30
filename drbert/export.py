"""Export a checkpoint of this toolkit to the Hugging Face ``deberta-v2`` format.

Dense models only: the backbone uses the exact parameter names of
``transformers.DebertaV2Model``. Parts:
* ``model``         : MLM run          -> DebertaV2ForMaskedLM
* ``discriminator`` : RTD / RTD+BWR run -> DebertaV2Model (GDES / ES embeddings merged)
* ``generator``     : RTD / RTD+BWR run -> DebertaV2ForMaskedLM
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch

from .config import ModelConfig, PretrainConfig, from_dict, load_config
from .model.deberta import DebertaModel
from .model.heads import MaskedLMModel
from .tokenization.vocab import VocabInfo
from .training.checkpoint import load_state, resolve_checkpoint_dir
from .utils import get_logger

log = get_logger()

HF_ACT = {"gelu": "gelu", "gelu_tanh": "gelu_pytorch_tanh", "gelu_new": "gelu_pytorch_tanh", "relu": "relu", "silu": "silu"}


def to_hf_config(model_cfg: ModelConfig, vocab: VocabInfo):
    from transformers import DebertaV2Config

    return DebertaV2Config(
        vocab_size=model_cfg.vocab_size,
        hidden_size=model_cfg.hidden_size,
        num_hidden_layers=model_cfg.num_hidden_layers,
        num_attention_heads=model_cfg.num_attention_heads,
        intermediate_size=model_cfg.intermediate_size,
        hidden_act=HF_ACT[model_cfg.hidden_act],
        hidden_dropout_prob=model_cfg.hidden_dropout_prob,
        attention_probs_dropout_prob=model_cfg.attention_probs_dropout_prob,
        max_position_embeddings=model_cfg.max_position_embeddings,
        type_vocab_size=0,
        initializer_range=model_cfg.initializer_range,
        layer_norm_eps=model_cfg.layer_norm_eps,
        relative_attention=model_cfg.relative_attention,
        max_relative_positions=model_cfg.max_relative_positions,
        position_buckets=model_cfg.position_buckets,
        pos_att_type=list(model_cfg.pos_att_type),
        share_att_key=model_cfg.share_att_key,
        norm_rel_ebd=model_cfg.norm_rel_ebd,
        position_biased_input=model_cfg.position_biased_input,
        embedding_size=model_cfg.emb_size,
        pad_token_id=vocab.pad_id,
        bos_token_id=vocab.cls_id,
        eos_token_id=vocab.sep_id,
        pooler_hidden_size=model_cfg.hidden_size,
        pooler_dropout=0.0,
        pooler_hidden_act="gelu",
        legacy=True,
    )


def _strip(state: dict, prefix: str) -> dict:
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def extract_part(checkpoint, part: str = "auto"):
    """Return (model config, part, backbone state dict, MLM head state dict or None, objective info, run config)."""
    ckpt = resolve_checkpoint_dir(checkpoint)
    if ckpt is None:
        raise FileNotFoundError(f"No checkpoint found at {checkpoint}")
    cfg = load_config(PretrainConfig, ckpt / "config.yaml")
    with open(ckpt / "objective_info.json", encoding="utf-8") as f:
        info = json.load(f)
    state = load_state(ckpt / "model.pt")
    objective = info["objective"]
    if part == "auto":
        part = "model" if objective == "mlm" else "discriminator"
    if (part == "model") != (objective == "mlm"):
        raise ValueError(f"part={part} is not available for a '{objective}' checkpoint")
    if part == "model":
        sub = _strip(state, "model.")
        return cfg.model, part, _strip(sub, "backbone."), _strip(sub, "mlm_head."), info, cfg
    if part == "generator":
        sub = _strip(state, "generator.")
        model_cfg = from_dict(ModelConfig, info["generator_model"])
        return model_cfg, part, _strip(sub, "backbone."), _strip(sub, "mlm_head."), info, cfg
    if part != "discriminator":
        raise ValueError(f"Unknown part '{part}'")
    backbone = _strip(state, "discriminator.")
    generator_words = state["generator.backbone.embeddings.word_embeddings.weight"]
    key = "embeddings.word_embeddings.weight"
    if info["embedding_sharing"] == "gdes":
        backbone[key] = generator_words + backbone[key]
    elif info["embedding_sharing"] == "es":
        backbone[key] = generator_words.clone()
    return cfg.model, part, backbone, None, info, cfg


def export_to_hf(checkpoint, output_dir, part: str = "auto", tokenizer: Optional[str] = None, verify: bool = True) -> Path:
    from transformers import AutoTokenizer, DebertaV2ForMaskedLM, DebertaV2Model

    model_cfg, part, backbone_state, head_state, info, run_cfg = extract_part(checkpoint, part)
    if model_cfg.moe.enabled:
        raise NotImplementedError(
            "MoE checkpoints cannot be expressed with transformers' DebertaV2 classes; use the native checkpoint"
        )
    tokenizer_path = tokenizer or run_cfg.tokenizer
    vocab = VocabInfo.from_pretrained(tokenizer_path)
    hf_config = to_hf_config(model_cfg, vocab)
    if head_state is not None:
        hf_model = DebertaV2ForMaskedLM(hf_config)
        hf_state = {f"deberta.{k}": v for k, v in backbone_state.items()}
        hf_state.update({
            "cls.predictions.transform.dense.weight": head_state["dense.weight"],
            "cls.predictions.transform.dense.bias": head_state["dense.bias"],
            "cls.predictions.transform.LayerNorm.weight": head_state["LayerNorm.weight"],
            "cls.predictions.transform.LayerNorm.bias": head_state["LayerNorm.bias"],
            "cls.predictions.bias": head_state["bias"],
            "cls.predictions.decoder.bias": head_state["bias"],
            "cls.predictions.decoder.weight": backbone_state["embeddings.word_embeddings.weight"],
        })
        emd = info.get("enhanced_mask_decoder") if part == "model" else info.get("generator_emd")
        if emd:
            log.warning("The Enhanced Mask Decoder does not exist in transformers: the exported MLM head is "
                        "applied directly to the last layer (the encoder itself is exact)")
    else:
        hf_model = DebertaV2Model(hf_config)
        hf_state = backbone_state
    missing, unexpected = hf_model.load_state_dict(hf_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch. Missing: {missing} Unexpected: {unexpected}")

    if verify:
        reference = DebertaModel(model_cfg)
        reference.load_state_dict(backbone_state, strict=True)
        reference.eval()
        hf_model.eval()
        torch.manual_seed(0)
        ids = torch.randint(5, vocab.size, (2, min(64, model_cfg.max_position_embeddings)))
        with torch.no_grad():
            ours = reference(ids).last_hidden_state
            base = hf_model.deberta if head_state is not None else hf_model
            theirs = base(ids).last_hidden_state
        diff = (ours - theirs).abs().max().item()
        log.info("Verification: max |ours - transformers| = %.2e", diff)
        if diff > 1e-3:
            raise RuntimeError(f"Exported model differs from the checkpoint (max diff {diff})")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(str(output_dir))
    AutoTokenizer.from_pretrained(tokenizer_path).save_pretrained(str(output_dir))
    log.info("Exported %s (%s) to %s", part, type(hf_model).__name__, output_dir)
    return output_dir


def load_native_model(checkpoint, part: str = "auto"):
    """Rebuild a backbone (dense or MoE) from a native checkpoint, e.g. for fine-tuning experiments."""
    model_cfg, part, backbone_state, head_state, info, _ = extract_part(checkpoint, part)
    if head_state is not None:
        emd = info.get("enhanced_mask_decoder") if part == "model" else info.get("generator_emd")
        model = MaskedLMModel(model_cfg, bool(emd))
        model.backbone.load_state_dict(backbone_state, strict=True)
        model.mlm_head.load_state_dict(head_state, strict=True)
        return model
    model = DebertaModel(model_cfg)
    model.load_state_dict(backbone_state, strict=True)
    return model
