"""Export a checkpoint of this toolkit to the Hugging Face format.

Dense models become ``deberta-v2`` models of transformers (the backbone uses the exact parameter
names of ``transformers.DebertaV2Model``). Parts:
* ``model``         : MLM run          -> DebertaV2ForMaskedLM
* ``discriminator`` : RTD / RTD+BWR run -> DebertaV2Model (GDES / ES embeddings merged)
* ``generator``     : RTD / RTD+BWR run -> DebertaV2ForMaskedLM

transformers has no DeBERTa with Mixture-of-Experts layers, pre-norm, hyper-connections, gated FFN
(GeGLU, SwiGLU) or residual attention (RealFormer): those models are exported with the code of their
classes (``trust_remote_code``, see model/modeling_drbert_moe.py), as DrBertMoEForMaskedLM or
DrBertMoEModel, which AutoModelForTokenClassification / ForSequenceClassification also load.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path
from typing import Optional

import torch

from .config import ModelConfig, PretrainConfig, from_dict, load_config
from .model.deberta import DebertaModel
from .model.heads import MaskedLMModel
from .tokenization.vocab import VocabInfo, load_tokenizer, make_portable
from .training.checkpoint import load_state, resolve_checkpoint_dir
from .training.lawa import averaged_run_weights
from .utils import get_logger

log = get_logger()

HF_ACT = {"gelu": "gelu", "gelu_tanh": "gelu_pytorch_tanh", "gelu_new": "gelu_pytorch_tanh", "relu": "relu", "silu": "silu"}

# The code shipped with a model exported with its code (MoE, pre-norm, hyper-connections, gated FFN,
# residual attention), and the classes that its config.json names
MOE_CODE_DIR = Path(__file__).resolve().parent / "model"
MOE_CODE_FILES = ("configuration_drbert_moe.py", "modeling_drbert_moe.py", "deberta.py", "moe.py", "hyper_connections.py")
MOE_AUTO_MAP = {
    "AutoConfig": "configuration_drbert_moe.DrBertMoEConfig",
    "AutoModel": "modeling_drbert_moe.DrBertMoEModel",
    "AutoModelForMaskedLM": "modeling_drbert_moe.DrBertMoEForMaskedLM",
    "AutoModelForTokenClassification": "modeling_drbert_moe.DrBertMoEForTokenClassification",
    "AutoModelForSequenceClassification": "modeling_drbert_moe.DrBertMoEForSequenceClassification",
}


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


def extract_part(checkpoint, part: str = "auto", average: Optional[str] = None, average_last: int = 0):
    """Return (model config, part, backbone state dict, MLM head state dict or None, objective info, run config).

    ``average``: the weights are the average of the LAWA snapshots ("lawa") or of the checkpoints
    ("checkpoints") of the run up to this checkpoint, the ``average_last`` latest ones (0: all)."""
    ckpt = resolve_checkpoint_dir(checkpoint)
    if ckpt is None:
        raise FileNotFoundError(f"No checkpoint found at {checkpoint}")
    cfg = load_config(PretrainConfig, ckpt / "config.yaml")
    with open(ckpt / "objective_info.json", encoding="utf-8") as f:
        info = json.load(f)
    state = load_state(ckpt / "model.pt") if average is None else averaged_run_weights(ckpt, average, average_last)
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


def needs_custom_code(model_cfg: ModelConfig) -> bool:
    """transformers' DebertaV2Model computes the dense post-norm encoder with the standard FFN and the
    attention of DeBERTa only."""
    return (model_cfg.moe.enabled or model_cfg.residual != "post_norm" or model_cfg.ffn_type != "standard"
            or model_cfg.residual_attention != "none")


def to_moe_config(model_cfg: ModelConfig):
    """The Hugging Face config of a model exported with its code (configuration_drbert_moe.py)."""
    from .model.configuration_drbert_moe import DrBertMoEConfig

    n, moe = model_cfg.num_hidden_layers, model_cfg.moe
    return DrBertMoEConfig(
        vocab_size=model_cfg.vocab_size,
        hidden_size=model_cfg.hidden_size,
        embedding_size=model_cfg.embedding_size,
        num_hidden_layers=n,
        num_attention_heads=model_cfg.num_attention_heads,
        intermediate_size=model_cfg.intermediate_size,
        hidden_act=model_cfg.hidden_act,
        ffn_type=model_cfg.ffn_type,
        hidden_dropout_prob=model_cfg.hidden_dropout_prob,
        attention_probs_dropout_prob=model_cfg.attention_probs_dropout_prob,
        max_position_embeddings=model_cfg.max_position_embeddings,
        relative_attention=model_cfg.relative_attention,
        position_buckets=model_cfg.position_buckets,
        max_relative_positions=model_cfg.max_relative_positions,
        pos_att_type=list(model_cfg.pos_att_type),
        share_att_key=model_cfg.share_att_key,
        norm_rel_ebd=model_cfg.norm_rel_ebd,
        position_biased_input=model_cfg.position_biased_input,
        layer_norm_eps=model_cfg.layer_norm_eps,
        initializer_range=model_cfg.initializer_range,
        attention_implementation=model_cfg.attention_implementation,
        residual=model_cfg.residual,
        residual_attention=model_cfg.residual_attention,
        hyper_connections=dataclasses.asdict(model_cfg.hyper_connections),
        moe={
            "num_experts": moe.num_experts,
            "top_k": moe.top_k,
            "layers": [i for i in range(n) if moe.is_moe_layer(i, n)],
            "expert_intermediate_size": moe.expert_intermediate_size,
            "num_shared_experts": moe.num_shared_experts,
            "implementation": moe.implementation,
            "capacity_factor": moe.capacity_factor,
            "normalize_top_k": moe.normalize_top_k,
            "router_jitter": moe.router_jitter,
            "aux_loss_weight": moe.aux_loss_weight,
            "z_loss_weight": moe.z_loss_weight,
        },
        pad_token_id=model_cfg.pad_token_id,
        auto_map=dict(MOE_AUTO_MAP),
    )


def _dense_model(model_cfg: ModelConfig, vocab: VocabInfo, backbone_state: dict, head_state: Optional[dict]):
    from transformers import DebertaV2ForMaskedLM, DebertaV2Model

    hf_config = to_hf_config(model_cfg, vocab)
    if head_state is None:
        return DebertaV2Model(hf_config), backbone_state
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
    return DebertaV2ForMaskedLM(hf_config), hf_state


def _moe_model(model_cfg: ModelConfig, backbone_state: dict, head_state: Optional[dict]):
    from .model.modeling_drbert_moe import DrBertMoEForMaskedLM, DrBertMoEModel

    hf_config = to_moe_config(model_cfg)
    if head_state is None:
        return DrBertMoEModel(hf_config), backbone_state
    hf_state = {f"deberta.{k}": v for k, v in backbone_state.items()}
    hf_state.update({f"mlm_head.{k}": v for k, v in head_state.items()})
    return DrBertMoEForMaskedLM(hf_config), hf_state


def _verification_inputs(vocab: VocabInfo, model_cfg: ModelConfig):
    """Two random sequences, the second one ending with padding."""
    generator = torch.Generator().manual_seed(0)
    length = min(64, model_cfg.max_position_embeddings)
    ids = torch.randint(5, vocab.size, (2, length), generator=generator)
    mask = torch.ones_like(ids)
    mask[1, length // 2:] = 0
    ids[1, length // 2:] = vocab.pad_id
    return ids, mask


def _max_difference(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    """On the real tokens: padding positions are not outputs (transformers' DeBERTa masks their queries too)."""
    return (a - b)[mask.bool()].abs().max().item()


def export_to_hf(checkpoint, output_dir, part: str = "auto", tokenizer: Optional[str] = None, verify: bool = True,
                 average: Optional[str] = None, average_last: int = 0) -> Path:
    model_cfg, part, backbone_state, head_state, info, run_cfg = extract_part(checkpoint, part, average, average_last)
    tokenizer_path = tokenizer or run_cfg.tokenizer
    vocab = VocabInfo.from_pretrained(tokenizer_path)
    custom_code = needs_custom_code(model_cfg)
    if model_cfg.moe.enabled and model_cfg.moe.implementation != "dropless":
        # With the capacity of the experts, the output of a token would depend on the other tokens of its batch
        log.info("MoE layers exported with dropless routing (pre-trained with %s)", model_cfg.moe.implementation)
        model_cfg = dataclasses.replace(model_cfg, moe=dataclasses.replace(model_cfg.moe, implementation="dropless"))
    if custom_code:
        hf_model, hf_state = _moe_model(model_cfg, backbone_state, head_state)
    else:
        hf_model, hf_state = _dense_model(model_cfg, vocab, backbone_state, head_state)
    if head_state is not None:
        emd = info.get("enhanced_mask_decoder") if part == "model" else info.get("generator_emd")
        if emd:
            log.warning("The Enhanced Mask Decoder does not exist in transformers: the exported MLM head is "
                        "applied directly to the last layer (the encoder itself is exact)")
    missing, unexpected = hf_model.load_state_dict(hf_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch. Missing: {missing} Unexpected: {unexpected}")
    hf_model.eval()
    base = hf_model.deberta if head_state is not None else hf_model
    ids, mask = _verification_inputs(vocab, model_cfg)

    if verify:
        reference = DebertaModel(model_cfg)
        reference.load_state_dict(backbone_state, strict=True)
        reference.eval()
        with torch.no_grad():
            diff = _max_difference(reference(ids, mask).last_hidden_state, base(ids, attention_mask=mask).last_hidden_state, mask)
        log.info("Verification: max |ours - transformers| = %.2e", diff)
        if diff > 1e-3:
            raise RuntimeError(f"Exported model differs from the checkpoint (max diff {diff})")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(str(output_dir))
    if custom_code:
        for name in MOE_CODE_FILES:
            shutil.copyfile(MOE_CODE_DIR / name, output_dir / name)
    load_tokenizer(tokenizer_path).save_pretrained(str(output_dir))
    make_portable(output_dir)  # DrBenchmark loads it with transformers < 5

    if verify and custom_code:
        # The model as transformers loads it from the directory, with the code that was copied there
        from transformers import AutoModel, AutoModelForMaskedLM

        auto_class = AutoModelForMaskedLM if head_state is not None else AutoModel
        reloaded = auto_class.from_pretrained(str(output_dir), trust_remote_code=True).eval()
        reloaded_base = reloaded.deberta if head_state is not None else reloaded
        with torch.no_grad():
            diff = _max_difference(reloaded_base(ids, attention_mask=mask).last_hidden_state,
                                   base(ids, attention_mask=mask).last_hidden_state, mask)
        log.info("Verification of the exported code (trust_remote_code): max difference = %.2e", diff)
        if diff > 1e-5:
            raise RuntimeError(f"The model loaded from {output_dir} differs from the export (max diff {diff})")
    log.info("Exported %s (%s) to %s", part, type(hf_model).__name__, output_dir)
    return output_dir


def load_native_model(checkpoint, part: str = "auto", average: Optional[str] = None, average_last: int = 0):
    """Rebuild a backbone (dense or MoE) from a native checkpoint, e.g. for fine-tuning experiments."""
    model_cfg, part, backbone_state, head_state, info, _ = extract_part(checkpoint, part, average, average_last)
    if head_state is not None:
        emd = info.get("enhanced_mask_decoder") if part == "model" else info.get("generator_emd")
        model = MaskedLMModel(model_cfg, bool(emd))
        model.backbone.load_state_dict(backbone_state, strict=True)
        model.mlm_head.load_state_dict(head_state, strict=True)
        return model
    model = DebertaModel(model_cfg)
    model.load_state_dict(backbone_state, strict=True)
    return model
