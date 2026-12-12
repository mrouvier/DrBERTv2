"""YAML configuration system.

* Every section is a dataclass with defaults; unknown keys raise an error, so typos are
  caught at launch instead of being silently ignored.
* ``inherit: base.yaml`` (or a list of files) deep-merges base files; relative paths are
  resolved from the file that declares them.
* Environment variables are expanded in every string (``$SCRATCH``, ``${WORK}``...).
* Command-line overrides use dotted keys: ``training.max_steps=1000 model.moe.enabled=true``.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import re
import types
import typing
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml


class ConfigError(ValueError):
    """Raised for invalid configuration files or values."""


# =============================================================================
# Generic loading utilities
# =============================================================================


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_yaml(path) -> dict:
    """Load a YAML file and resolve its ``inherit`` chain."""
    path = Path(os.path.expandvars(str(path))).expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level of a config must be a mapping")
    bases = data.pop("inherit", None)
    if bases is None:
        return data
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for base in bases:
        base_path = Path(os.path.expandvars(str(base))).expanduser()
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        merged = deep_merge(merged, load_yaml(base_path))
    return deep_merge(merged, data)


def apply_overrides(data: dict, overrides) -> dict:
    """Apply ``a.b.c=value`` overrides (values are parsed as YAML)."""
    data = copy.deepcopy(data)
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"Invalid override '{item}': expected key=value")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw) if raw.strip() != "" else ""
        parts = key.strip().split(".")
        node = data
        for part in parts[:-1]:
            if node.get(part) is None:
                node[part] = {}
            node = node[part]
            if not isinstance(node, dict):
                raise ConfigError(f"Override '{item}': '{part}' is not a section")
        node[parts[-1]] = value
    return data


def expand_env(value):
    """Expand environment variables (and a leading ``~/``) in all strings."""
    if isinstance(value, str):
        value = os.path.expandvars(value)
        if value.startswith("~/"):
            value = os.path.expanduser(value)
        return value
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def _is_union(tp) -> bool:
    origin = typing.get_origin(tp)
    if origin is Union:
        return True
    union_type = getattr(types, "UnionType", None)
    return union_type is not None and origin is union_type


def _convert(tp, value, where: str):
    if tp is Any or tp is object:
        return value
    if _is_union(tp):
        args = typing.get_args(tp)
        if value is None and type(None) in args:
            return None
        for arg in args:
            if arg is type(None):
                continue
            try:
                return _convert(arg, value, where)
            except ConfigError:
                continue
        raise ConfigError(f"{where}: cannot interpret {value!r} as {tp}")
    if dataclasses.is_dataclass(tp):
        return from_dict(tp, value, where)
    origin = typing.get_origin(tp)
    if origin in (list, List):
        args = typing.get_args(tp)
        item_tp = args[0] if args else Any
        if value is None:
            return []
        if not isinstance(value, (list, tuple)):
            value = [value]
        return [_convert(item_tp, v, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin in (dict, Dict):
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        return dict(value)
    if tp is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "yes", "on", "1"):
            return True
        if isinstance(value, str) and value.lower() in ("false", "no", "off", "0"):
            return False
        raise ConfigError(f"{where}: expected a boolean, got {value!r}")
    if tp is int:
        if isinstance(value, bool):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                as_float = float(value.replace("_", ""))
            except ValueError:
                as_float = math.nan
            if not math.isnan(as_float) and as_float.is_integer():
                return int(as_float)
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if tp is float:
        if isinstance(value, bool):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.replace("_", ""))
            except ValueError:
                pass
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    if tp is str:
        if isinstance(value, (dict, list)) or value is None:
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return str(value)
    return value


def from_dict(cls, data, where: str = ""):
    """Build dataclass ``cls`` from a (nested) mapping with strict key checking."""
    if isinstance(data, cls):
        return data
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping for {cls.__name__}, got {data!r}")
    hints = typing.get_type_hints(cls)
    names = [f.name for f in dataclasses.fields(cls)]
    unknown = sorted(set(data) - set(names))
    if unknown:
        raise ConfigError(
            f"Unknown key(s) {unknown} in section '{where or 'root'}' ({cls.__name__}). "
            f"Valid keys: {names}"
        )
    kwargs = {}
    for name in names:
        if name in data:
            kwargs[name] = _convert(hints[name], data[name], f"{where}.{name}" if where else name)
    try:
        return cls(**kwargs)
    except ConfigError as exc:
        raise ConfigError(f"[{where or 'root'}] {exc}") from None


def to_dict(obj) -> dict:
    return dataclasses.asdict(obj)


def _unexpanded_variables(value, where="") -> List[str]:
    if isinstance(value, str):
        return [f"{where}={value}"] if re.search(r"\$\{?[A-Za-z_]", value) else []
    if isinstance(value, dict):
        return [v for k, item in value.items() for v in _unexpanded_variables(item, f"{where}.{k}" if where else k)]
    if isinstance(value, list):
        return [v for i, item in enumerate(value) for v in _unexpanded_variables(item, f"{where}[{i}]")]
    return []


def load_config(cls, path, overrides=None):
    """Load a YAML config file (with inheritance, overrides and env expansion) into ``cls``."""
    data = load_yaml(path)
    data = apply_overrides(data, overrides)
    data = expand_env(data)
    unexpanded = _unexpanded_variables(data)
    if unexpanded:
        warnings.warn(
            "Undefined environment variable(s) in: " + ", ".join(unexpanded[:5]) + (" ..." if len(unexpanded) > 5 else ""),
            stacklevel=2,
        )
    return from_dict(cls, data)


def save_config(obj, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(to_dict(obj), f, sort_keys=False, allow_unicode=True)


def _check_choice(name: str, value, choices) -> None:
    if value not in choices:
        raise ConfigError(f"{name}={value!r} is invalid; choose among {list(choices)}")


# =============================================================================
# Corpus / tokenizer / preprocessing schemas
# =============================================================================


@dataclass
class CorpusConfig:
    """Raw text corpus, used by tokenizer training and by preprocessing."""

    files: List[str] = field(default_factory=list)  # glob patterns (** allowed)
    format: str = "auto"  # auto | txt | jsonl | parquet  (.gz accepted for txt/jsonl)
    text_field: str = "text"  # field/column holding the text (jsonl, parquet)
    txt_mode: str = "line"  # line: 1 doc per line | paragraph: blank-line separated | file
    min_chars: int = 1
    max_documents: Optional[int] = None
    max_characters: Optional[int] = None
    sample_rate: float = 1.0  # random sub-sampling of documents
    seed: int = 1234

    def __post_init__(self):
        _check_choice("corpus.format", self.format, ("auto", "txt", "jsonl", "parquet"))
        _check_choice("corpus.txt_mode", self.txt_mode, ("line", "paragraph", "file"))
        if not 0.0 < self.sample_rate <= 1.0:
            raise ConfigError("corpus.sample_rate must be in (0, 1]")


@dataclass
class SpecialTokensConfig:
    pad: str = "[PAD]"
    cls: str = "[CLS]"
    sep: str = "[SEP]"
    unk: str = "[UNK]"
    mask: str = "[MASK]"

    def ordered(self) -> List[str]:
        """Special tokens in id order: [PAD]=0, [CLS]=1, [SEP]=2, [UNK]=3, [MASK]=4."""
        return [self.pad, self.cls, self.sep, self.unk, self.mask]


@dataclass
class TokenizerTrainConfig:
    output_dir: str = "tokenizer"
    type: str = "wordpiece"  # wordpiece | unigram | bpe | bytelevel_bpe
    vocab_size: int = 32768
    min_frequency: int = 2
    limit_alphabet: int = 1000
    num_reserved_tokens: int = 0  # [unused0..N-1], counted in vocab_size
    special_tokens: SpecialTokensConfig = field(default_factory=SpecialTokensConfig)
    unicode_normalization: str = "nfkc"  # nfc | nfkc | nfd | nfkd | none
    lowercase: bool = False
    strip_accents: bool = False
    normalize_apostrophes: bool = True  # ’ -> '
    clean_emojis: bool = True  # drop zero-width joiners / variation selectors
    keep_newlines: bool = True  # "\n" and "\t" become tokens
    split_elisions: bool = True  # (wordpiece) l', d', qu', lorsqu'... kept as one pre-token
    split_punctuation: bool = True  # (wordpiece) punctuation / symbols isolated
    max_digits: int = 2  # numbers split in groups of <= max_digits digits (0 = no split)
    model_max_length: int = 512
    num_threads: Optional[int] = None  # RAYON_NUM_THREADS for the HF tokenizers library
    corpus: CorpusConfig = field(default_factory=CorpusConfig)

    def __post_init__(self):
        _check_choice("type", self.type, ("wordpiece", "unigram", "bpe", "bytelevel_bpe"))
        _check_choice(
            "unicode_normalization", self.unicode_normalization, ("nfc", "nfkc", "nfd", "nfkd", "none")
        )
        if self.num_reserved_tokens < 0 or self.num_reserved_tokens >= self.vocab_size:
            raise ConfigError("num_reserved_tokens must be in [0, vocab_size)")


@dataclass
class PreprocessConfig:
    tokenizer: str = ""
    output_prefix: str = "data/train"  # writes <prefix>.bin / .idx / .json
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    batch_size: int = 2000  # documents per tokenizer batch
    append_sep: bool = True  # [SEP] after each document (document separator in packed sequences)
    min_tokens: int = 1
    valid_every: int = 0  # > 0: every n-th document goes to <prefix>_valid
    log_every: int = 50  # batches


@dataclass
class DedupConfig:
    """Removal of the exact and near duplicates of a raw corpus (python -m drbert.dedup)."""

    corpus: CorpusConfig = field(default_factory=CorpusConfig)  # files, format, text_field, txt_mode
    output_dir: str = ""  # the corpus without its duplicates: same relative paths, formats and compression
    report_dir: Optional[str] = None  # report.json and examples.md (default: <output_dir>_report)
    exact: bool = True  # same text once its whitespace is normalised
    near: bool = True  # MinHash LSH on word n-grams
    ngram: int = 5  # words per shingle (Lee et al. 2022: 5)
    num_perm: int = 256  # MinHash hash functions
    threshold: float = 0.7  # Jaccard similarity for which bands x rows are chosen (detection curve logged)
    normalize_numbers: bool = True  # numbers -> 0 before shingling: templates that differ by their values match
    seed: int = 0
    num_workers: int = 0  # processes (0: the CPUs available to the job)
    num_examples: int = 20  # duplicate groups shown in examples.md

    def __post_init__(self):
        if not (self.exact or self.near):
            raise ConfigError("dedup: enable exact and/or near")
        if self.ngram < 1:
            raise ConfigError("dedup.ngram must be >= 1")
        if self.num_perm < 2:
            raise ConfigError("dedup.num_perm must be >= 2")
        if not 0.0 < self.threshold < 1.0:
            raise ConfigError("dedup.threshold must be in (0, 1)")
        if self.num_workers < 0:
            raise ConfigError("dedup.num_workers must be >= 0")


@dataclass
class StyleConfig:
    """One way of rewriting a document (synthesize.styles): the instruction and the checks of the output."""

    prompt: str = ""  # instruction; the chunk to rewrite follows it after a blank line
    length_ratio: List[float] = field(default_factory=lambda: [0.5, 2.0])  # output / input characters
    required: List[str] = field(default_factory=list)  # regular expressions the output must match

    def __post_init__(self):
        if not self.prompt.strip():
            raise ConfigError("the prompt is empty")
        if len(self.length_ratio) != 2 or not 0.0 <= self.length_ratio[0] < self.length_ratio[1]:
            raise ConfigError("length_ratio must be [min, max] with 0 <= min < max")
        for pattern in self.required:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ConfigError(f"required: invalid regular expression {pattern!r} ({exc})") from None


@dataclass
class LLMConfig:
    """The LLM that rewrites the documents (synthesize.llm)."""

    backend: str = "vllm"  # vllm (GPU, fast) | transformers (any device, slow: tests, small runs)
    model: str = ""  # local directory of an instruct model with a chat template (no internet on compute nodes)
    dtype: str = "bfloat16"
    tensor_parallel_size: int = 1  # vllm: GPUs per model
    gpu_memory_utilization: float = 0.9  # vllm
    max_model_len: int = 4096  # vllm: prompt + output tokens
    temperature: float = 0.7  # 0: greedy decoding
    top_p: float = 0.9
    top_k: int = 0  # 0: all tokens
    max_new_tokens: int = 1024  # longer outputs are truncated, hence dropped
    batch_size: int = 8  # transformers: prompts per generate() call (vllm schedules them itself)
    chat_template_kwargs: Dict[str, Any] = field(default_factory=lambda: {"enable_thinking": False})
    seed: int = 0

    def __post_init__(self):
        _check_choice("llm.backend", self.backend, ("vllm", "transformers"))
        if self.max_new_tokens < 1 or self.batch_size < 1 or self.tensor_parallel_size < 1:
            raise ConfigError("llm.max_new_tokens, batch_size and tensor_parallel_size must be >= 1")


@dataclass
class SynthesizeConfig:
    """Rewriting of documents by an LLM (python -m drbert.synthesize): rephrasing in the manner of WRAP
    (Maini et al. 2024) or translation, e.g. of PubMed abstracts into French."""

    corpus: CorpusConfig = field(default_factory=CorpusConfig)  # files, format, text_field, txt_mode, min_chars
    id_field: Optional[str] = None  # jsonl field naming a document in the output (default: file:number)
    output_dir: str = ""  # jsonl.gz parts (text field: text), to preprocess like the corpus
    fraction: float = 1.0  # share of the documents rewritten, chosen by a hash of their text and the seed
    styles: Dict[str, Any] = field(default_factory=dict)  # name -> StyleConfig; one style per document
    system_prompt: Optional[str] = None
    chunk_tokens: int = 300  # documents are rewritten by chunks of at most this many LLM tokens (WRAP: 300)
    min_words: int = 20  # shorter documents are not rewritten
    check_french: bool = True  # drop the outputs that do not look French
    docs_per_file: int = 1000  # documents per output part: the unit of resumption
    num_examples: int = 20  # (chunk, output) pairs shown in examples-<shard>.md, kept and dropped
    seed: int = 0
    llm: LLMConfig = field(default_factory=LLMConfig)

    def __post_init__(self):
        if not 0.0 < self.fraction <= 1.0:
            raise ConfigError("fraction must be in (0, 1]")
        if not self.styles:
            raise ConfigError("styles: give at least one style (name: {prompt: ...})")
        self.styles = {name: from_dict(StyleConfig, value, f"styles.{name}") for name, value in self.styles.items()}
        if self.chunk_tokens < 16 or self.docs_per_file < 1:
            raise ConfigError("chunk_tokens must be >= 16 and docs_per_file >= 1")
        corpus = self.corpus
        if corpus.sample_rate != 1.0 or corpus.max_documents is not None or corpus.max_characters is not None:
            raise ConfigError("corpus.sample_rate / max_documents / max_characters: use fraction instead")


# =============================================================================
# Model schemas
# =============================================================================

ACTIVATIONS = ("gelu", "gelu_tanh", "gelu_new", "relu", "silu")
FFN_TYPES = ("standard", "geglu", "swiglu")
RESIDUAL_ATTENTIONS = ("none", "sum", "mean", "learned")


@dataclass
class MoEConfig:
    """Mixture-of-Experts FFN layers. The experts, shared ones included, are FFNs of type ``model.ffn_type``."""

    enabled: bool = False
    num_experts: int = 8
    top_k: int = 2
    every_n_layers: int = 2  # MoE FFN in layers i such that (i + 1) % every_n_layers == 0
    layers: Optional[List[int]] = None  # explicit list of layer indices (overrides every_n_layers)
    expert_intermediate_size: Optional[int] = None  # default: model.intermediate_size
    num_shared_experts: int = 0  # always-active experts (DeepSeek-MoE style)
    implementation: str = "dropless"  # dropless (exact) | capacity (static shapes, torch.compile friendly)
    capacity_factor: float = 1.25  # only for implementation=capacity
    normalize_top_k: bool = True  # renormalise the top-k gate probabilities
    router_jitter: float = 0.0  # multiplicative noise on router inputs during training
    aux_loss_weight: float = 0.01  # load-balancing loss (Switch Transformer)
    z_loss_weight: float = 0.001  # router z-loss (ST-MoE)

    def __post_init__(self):
        _check_choice("moe.implementation", self.implementation, ("dropless", "capacity"))
        if self.enabled:
            if not 1 <= self.top_k <= self.num_experts:
                raise ConfigError("moe.top_k must be in [1, num_experts]")
            if self.every_n_layers < 1:
                raise ConfigError("moe.every_n_layers must be >= 1")

    def is_moe_layer(self, index: int, num_layers: int) -> bool:
        if not self.enabled:
            return False
        if self.layers is not None:
            return index in {i % num_layers for i in self.layers}
        return (index + 1) % self.every_n_layers == 0


RESIDUALS = ("post_norm", "pre_norm", "hc", "mhc")


@dataclass
class HyperConnectionsConfig:
    """Hyper-connections (``model.residual: hc | mhc``): ``rate`` residual streams instead of one."""

    rate: int = 4  # n, the number of residual streams (expansion rate)
    dynamic: bool = True  # connections computed from each token (DHC, mHC); false: static connections (SHC)
    gate_init: float = 0.01  # initial scale of the dynamic part: s_alpha and s_beta (hc), alpha (mhc)
    sinkhorn_iterations: int = 20  # mhc: Sinkhorn-Knopp iterations making H^res doubly stochastic
    scale_output_init: bool = True  # init std of the sub-layer output projections x sqrt(rate) (HC paper, Sec. 4)

    def __post_init__(self):
        if self.rate < 1:
            raise ConfigError("model.hyper_connections.rate must be >= 1")
        if self.sinkhorn_iterations < 1:
            raise ConfigError("model.hyper_connections.sinkhorn_iterations must be >= 1")


@dataclass
class ModelConfig:
    """DeBERTa-v2/v3 encoder (defaults = DeBERTaV3-base / CamemBERTaV2-base)."""

    vocab_size: Optional[int] = None  # null: tokenizer size rounded up to pad_vocab_multiple
    pad_vocab_multiple: int = 64
    hidden_size: int = 768
    embedding_size: Optional[int] = None  # factorised embeddings when != hidden_size
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu"
    # Feed-forward network of each layer, MoE experts included (Shazeer 2020, "GLU Variants Improve Transformer"):
    #   standard : act(x W1 + b1) W2 + b2                     DeBERTa / CamemBERTaV2, act = hidden_act
    #   geglu    : (GELU(x W + b) * (x V + c)) W2 + b2        ModernBERT
    #   swiglu   : (SiLU(x W + b) * (x V + c)) W2 + b2        SiLU = Swish with beta = 1 (LLaMA)
    # A gated FFN has three matrices instead of two: intermediate_size x 2/3 (2048 instead of 3072) keeps the
    # parameters and the compute of the standard FFN, as in the article.
    ffn_type: str = "standard"
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 512
    relative_attention: bool = True
    position_buckets: int = 256
    max_relative_positions: int = -1
    pos_att_type: List[str] = field(default_factory=lambda: ["p2c", "c2p"])
    share_att_key: bool = True
    norm_rel_ebd: str = "layer_norm"
    position_biased_input: bool = False
    layer_norm_eps: float = 1e-7
    initializer_range: float = 0.02
    pad_token_id: int = 0
    attention_implementation: str = "sdpa"  # sdpa (fused kernel, less memory) | eager
    # Residual attention (RealFormer, He et al. 2021): the attention of layer l is softmax(R_l), where S_l are the
    # scores of the layer (q k^T + c2p + p2c, scaled, before the mask) and
    #   none    : R_l = S_l                            DeBERTa
    #   sum     : R_l = S_l + R_(l-1)                  RealFormer
    #   mean    : R_l = (S_l + (l - 1) R_(l-1)) / l    running mean (RealFormer's option for 30+ layers)
    #   learned : R_l = S_l + alpha_l R_(l-1)          alpha_l learned, one per layer, 1 at initialisation
    residual_attention: str = "none"
    gradient_checkpointing: bool = False
    # Around each sub-layer (attention, FFN):
    #   post_norm : x = LN(x + f(x))              DeBERTa / CamemBERTaV2
    #   pre_norm  : x = x + f(LN(x))              + LayerNorm after the last layer
    #   hc / mhc  : pre_norm with `hyper_connections.rate` residual streams (Hyper-Connections / mHC)
    residual: str = "post_norm"
    hyper_connections: HyperConnectionsConfig = field(default_factory=HyperConnectionsConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)

    def __post_init__(self):
        if self.hidden_size % self.num_attention_heads != 0:
            raise ConfigError("model.hidden_size must be a multiple of model.num_attention_heads")
        _check_choice("model.residual", self.residual, RESIDUALS)
        for t in self.pos_att_type:
            _check_choice("model.pos_att_type", t, ("c2p", "p2c"))
        _check_choice("model.attention_implementation", self.attention_implementation, ("eager", "sdpa"))
        _check_choice("model.residual_attention", self.residual_attention, RESIDUAL_ATTENTIONS)
        _check_choice("model.hidden_act", self.hidden_act, ACTIVATIONS)
        self.ffn_type = self.ffn_type.lower()  # SwiGLU, GeGLU accepted
        _check_choice("model.ffn_type", self.ffn_type, FFN_TYPES)
        if not self.relative_attention and not self.position_biased_input:
            raise ConfigError("model needs relative_attention and/or position_biased_input")

    @property
    def emb_size(self) -> int:
        return self.embedding_size or self.hidden_size

    @property
    def resolved_max_relative_positions(self) -> int:
        if self.max_relative_positions >= 1:
            return self.max_relative_positions
        return self.max_position_embeddings

    @property
    def pos_ebd_size(self) -> int:
        if self.position_buckets > 0:
            return self.position_buckets
        return self.resolved_max_relative_positions


# =============================================================================
# Objective schemas
# =============================================================================


# standard: tokens (or whole words) drawn independently | pmi: PMI-Masking (Levine et al. 2021), the
# collocations of highest PMI_n are masked as one unit | difference: Difference-Masking (Wilf et al. 2023),
# the words close to the anchors (words most specific to the domain) are masked more often | domain_pmi:
# the two, units = collocations ranked by PMI and domain specificity. All but standard need the table
# built by `python -m drbert.masking_vocab` (vocabulary_path).
MASKING_STRATEGIES = ("standard", "pmi", "difference", "domain_pmi")


def _check_ngram_range(where: str, min_ngram: int, max_ngram: int, min_frequency: int) -> None:
    if not 2 <= min_ngram <= max_ngram <= 8:
        raise ConfigError(f"{where}: need 2 <= min_ngram <= max_ngram <= 8")
    if min_frequency < 1:
        raise ConfigError(f"{where}.min_frequency must be >= 1")


def _check_ratio(where: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ConfigError(f"{where} must be in [0, 1]")


@dataclass
class PMIMaskingConfig:
    """PMI-Masking: units are the word n-grams of highest PMI_n, sampled uniformly (with the other words)."""

    min_ngram: int = 2
    max_ngram: int = 5
    min_frequency: int = 10  # n-grams seen fewer times in the corpus are ignored (paper: more than 10)
    vocabulary_size: int = 800000  # n-grams kept, the same top share of each length (paper: 800K)

    def __post_init__(self):
        _check_ngram_range("masking.pmi", self.min_ngram, self.max_ngram, self.min_frequency)
        if self.vocabulary_size < 1:
            raise ConfigError("masking.pmi.vocabulary_size must be >= 1")


@dataclass
class DifferenceMaskingConfig:
    """Difference-Masking: whole words sampled with a weight = rank of their closeness to the anchors."""

    use_semantic_anchors: bool = True  # weight from the cosine to the nearest anchor; false: from the word's own TF-ICF
    num_anchors: int = 1000  # anchors = words of highest TF-ICF (paper: 20 was best on its two tasks)
    embedding_model: str = ""  # frozen encoder (Hugging Face directory or name) that embeds the words
    embedded_words: int = 100000  # most frequent words embedded; the others get the median weight
    min_frequency: int = 10
    random_ratio: float = 0.0  # share of the masking budget drawn uniformly (paper: 0)

    def __post_init__(self):
        if self.num_anchors < 1 or self.embedded_words < 1:
            raise ConfigError("masking.difference: num_anchors and embedded_words must be >= 1")
        if self.min_frequency < 1:
            raise ConfigError("masking.difference.min_frequency must be >= 1")
        _check_ratio("masking.difference.random_ratio", self.random_ratio)


@dataclass
class DomainPMIMaskingConfig:
    """Domain-aware PMI-Masking: n-grams ranked by pmi_weight x rank(PMI_n) + domain_weight x rank(domain score),
    sampled with that weight, except a random_ratio share of the budget drawn uniformly."""

    pmi_weight: float = 0.5
    domain_weight: float = 0.5
    random_ratio: float = 0.3
    min_frequency: int = 10
    min_ngram: int = 2
    max_ngram: int = 5
    vocabulary_size: int = 800000

    def __post_init__(self):
        _check_ngram_range("masking.domain_pmi", self.min_ngram, self.max_ngram, self.min_frequency)
        if self.pmi_weight < 0 or self.domain_weight < 0 or self.pmi_weight + self.domain_weight <= 0:
            raise ConfigError("masking.domain_pmi: pmi_weight and domain_weight must be >= 0, with a positive sum")
        if self.vocabulary_size < 1:
            raise ConfigError("masking.domain_pmi.vocabulary_size must be >= 1")
        _check_ratio("masking.domain_pmi.random_ratio", self.random_ratio)


@dataclass
class MaskingConfig:
    strategy: str = "standard"  # standard | pmi | difference | domain_pmi
    mask_prob: float = 0.15  # standard: probability of each token (word); others: budget, share of the tokens
    mask_token_prob: float = 0.8  # share of selected tokens replaced by [MASK] (per unit, except standard)
    random_token_prob: float = 0.1  # share replaced by a random token (the rest is unchanged)
    whole_word: bool = False  # standard only: the other strategies always mask whole words
    # Files of pmi | difference | domain_pmi, all written by `python -m drbert.masking_vocab --config <this file>`
    vocabulary_path: str = ""  # masking table (.npz) read by the training
    domain_frequencies: str = ""  # directory of the n-gram counts of the domain corpus
    domain_data: List[Any] = field(default_factory=list)  # corpus counted there (as data.train; default: data.train)
    reference_frequencies: str = ""  # directory of the counts of a general corpus, or word-frequency file (.tsv, .json)
    reference_data: List[Any] = field(default_factory=list)  # general corpus counted there (same tokenizer)
    max_tokens: int = 0  # tokens counted per corpus, spread over its sources (0 = all)
    pmi: PMIMaskingConfig = field(default_factory=PMIMaskingConfig)
    difference: DifferenceMaskingConfig = field(default_factory=DifferenceMaskingConfig)
    domain_pmi: DomainPMIMaskingConfig = field(default_factory=DomainPMIMaskingConfig)

    def __post_init__(self):
        _check_choice("masking.strategy", self.strategy, MASKING_STRATEGIES)
        if not 0.0 < self.mask_prob < 1.0:
            raise ConfigError("masking.mask_prob must be in (0, 1)")
        if self.mask_token_prob < 0 or self.random_token_prob < 0 or self.mask_token_prob + self.random_token_prob > 1:
            raise ConfigError("masking: mask_token_prob + random_token_prob must be <= 1")
        if self.max_tokens < 0:
            raise ConfigError("masking.max_tokens must be >= 0")
        if self.strategy != "standard" and not self.vocabulary_path:
            raise ConfigError(
                f"masking.strategy={self.strategy} needs masking.vocabulary_path, the table built by "
                "`python -m drbert.masking_vocab --config <config>`"
            )
        if self.strategy == "difference" and self.difference.use_semantic_anchors and not self.difference.embedding_model:
            raise ConfigError(
                "masking.difference.use_semantic_anchors needs masking.difference.embedding_model, the frozen encoder "
                "that embeds the words (e.g. a local copy of Dr-BERT/DrBERT-7GB); or set use_semantic_anchors: false"
            )

    def build_parameters(self) -> Dict[str, Any]:
        """The settings the table of ``vocabulary_path`` depends on (the training checks they did not change)."""
        if self.strategy == "pmi":
            return {"strategy": "pmi", **to_dict(self.pmi)}
        if self.strategy == "difference":
            params = to_dict(self.difference)
            params.pop("random_ratio")
            if not self.difference.use_semantic_anchors:
                for name in ("num_anchors", "embedding_model", "embedded_words"):
                    params.pop(name)
            return {"strategy": "difference", **params}
        if self.strategy == "domain_pmi":
            params = to_dict(self.domain_pmi)
            params.pop("random_ratio")
            return {"strategy": "domain_pmi", **params}
        return {"strategy": self.strategy}

    def counting_requirements(self) -> Tuple[int, int]:
        """(longest n-gram, minimum frequency) of the counts: those of the three strategies, so that counts made
        for one of them serve the others."""
        max_n = max(self.pmi.max_ngram, self.domain_pmi.max_ngram)
        return max_n, min(self.pmi.min_frequency, self.difference.min_frequency, self.domain_pmi.min_frequency)


@dataclass
class MLMConfig:
    enhanced_mask_decoder: bool = False  # DeBERTa EMD (absolute positions + last layer applied twice)


@dataclass
class GeneratorConfig:
    mode: str = "joint"  # joint: trained with the discriminator (ELECTRA/DeBERTaV3) | frozen: pretrained MLM (ModernELECTRA)
    checkpoint: Optional[str] = None  # frozen mode: MLM run directory or checkpoint directory
    model: Dict[str, Any] = field(default_factory=dict)  # joint mode: overrides of `model` (e.g. num_hidden_layers: 6)
    loss_weight: float = 1.0  # weight of the generator MLM loss (joint mode)
    enhanced_mask_decoder: bool = False

    def __post_init__(self):
        _check_choice("generator.mode", self.mode, ("joint", "frozen"))


@dataclass
class TemperatureScheduleConfig:
    """T(step) = max(t_min, t0 - c * ln(1 + step / s0))   (ModernELECTRA, Eq. 2)."""

    t0: float = 1.5
    c: float = 0.1
    s0: float = 460.0
    t_min: float = 0.9


@dataclass
class RTDConfig:
    loss_weight: float = 50.0  # lambda of DeBERTaV3 / ELECTRA (1.0 for ModernELECTRA)
    embedding_sharing: str = "gdes"  # gdes | es | none | copy
    head: str = "debertav3"  # debertav3 | electra | modernelectra
    temperature: float = 1.0  # sampling temperature when no schedule is given
    temperature_schedule: Optional[TemperatureScheduleConfig] = None
    exclude_special_tokens: bool = True  # never sample special / padding-vocabulary tokens

    def __post_init__(self):
        _check_choice("rtd.embedding_sharing", self.embedding_sharing, ("gdes", "es", "none", "copy"))
        _check_choice("rtd.head", self.head, ("debertav3", "electra", "modernelectra"))
        if self.temperature <= 0:
            raise ConfigError("rtd.temperature must be > 0")


@dataclass
class BWRConfig:
    """Boundary-Window Reconstruction (ModernELECTRA)."""

    loss_weight: float = 0.003
    min_width: int = 3
    max_width: int = 12
    transform: str = "auto"  # auto | generator (frozen copy of the generator LM transform) | new
    target_fraction: float = 1.0  # sub-sample BWR targets to save compute
    chunk_size: int = 8192  # vocabulary projection computed by chunks with activation checkpointing

    def __post_init__(self):
        _check_choice("bwr.transform", self.transform, ("auto", "generator", "new"))
        if not 3 <= self.min_width <= self.max_width:
            raise ConfigError("bwr: need 3 <= min_width <= max_width")
        if not 0.0 < self.target_fraction <= 1.0:
            raise ConfigError("bwr.target_fraction must be in (0, 1]")


@dataclass
class ObjectiveConfig:
    type: str = "mlm"  # mlm | rtd | rtd_bwr
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    mlm: MLMConfig = field(default_factory=MLMConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    rtd: RTDConfig = field(default_factory=RTDConfig)
    bwr: BWRConfig = field(default_factory=BWRConfig)

    def __post_init__(self):
        _check_choice("objective.type", self.type, ("mlm", "rtd", "rtd_bwr"))


# =============================================================================
# Data / optimisation / training schemas
# =============================================================================


@dataclass
class DataConfig:
    # Each entry: a prefix produced by `drbert.preprocess` (glob allowed), or a mapping
    # {path: <prefix or glob>, repeat: <int>} to up-sample a source.
    train: List[Any] = field(default_factory=list)
    valid: List[Any] = field(default_factory=list)
    max_seq_length: int = 512
    shuffle: bool = True
    random_offset: bool = True  # shift window boundaries at every epoch
    num_workers: int = 2
    prefetch_factor: int = 4


@dataclass
class MuonConfig:
    """optimizer.name: muon (Liu et al. 2025, "Muon is Scalable for LLM Training"). The weight matrices are
    updated by Muon; embeddings, biases, norms and the parameters matching ``adamw_params`` by AdamW
    (optimizer.betas, optimizer.eps). Both use optimizer.lr, lr_multipliers and weight_decay."""

    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5  # Newton-Schulz iterations
    update_scale: float = 0.2  # update x update_scale x sqrt(max(rows, cols)): RMS of an AdamW update
    # substrings of parameter names left to AdamW: embeddings, MoE routers, hyper-connections, RTD classifier
    adamw_params: List[str] = field(default_factory=lambda: ["embeddings", "router", "_hc.", "classifier"])

    def __post_init__(self):
        if not 0.0 <= self.momentum < 1.0:
            raise ConfigError("optimizer.muon.momentum must be in [0, 1)")
        if self.ns_steps < 1:
            raise ConfigError("optimizer.muon.ns_steps must be >= 1")


@dataclass
class OptimizerConfig:
    name: str = "adamw"  # adamw | muon
    lr: float = 6e-4
    betas: List[float] = field(default_factory=lambda: [0.9, 0.98])
    eps: float = 1e-6
    weight_decay: float = 0.01
    fused: bool = True  # fused CUDA kernel when available (AdamW)
    lr_multipliers: Dict[str, float] = field(default_factory=dict)  # {substring of param name: multiplier}
    muon: MuonConfig = field(default_factory=MuonConfig)

    def __post_init__(self):
        _check_choice("optimizer.name", self.name, ("adamw", "muon"))
        if len(self.betas) != 2:
            raise ConfigError("optimizer.betas must contain two values")


@dataclass
class SchedulerConfig:
    type: str = "linear"  # constant | linear | cosine | polynomial | wsd
    warmup_steps: int = 10000
    min_lr_ratio: float = 0.0  # final lr = min_lr_ratio * peak lr
    power: float = 1.0  # polynomial decay power (CamemBERTaV2: 0.5)
    decay_ratio: float = 0.1  # wsd: fraction of max_steps used by the final decay
    decay_shape: str = "sqrt"  # wsd decay: linear | sqrt (1 - sqrt) | cosine

    def __post_init__(self):
        _check_choice("scheduler.type", self.type, ("constant", "linear", "cosine", "polynomial", "wsd"))
        _check_choice("scheduler.decay_shape", self.decay_shape, ("linear", "sqrt", "cosine"))


@dataclass
class LawaConfig:
    """Latest weight averaging (LAWA, Kaddour 2022): every ``every`` steps, the weights are saved to
    <output_dir>/lawa/ (the last ``k`` snapshots are kept). Training goes on with the raw weights; the
    average of the snapshots is evaluated (metrics lawa_*) and exported with export_hf --average lawa."""

    enabled: bool = False
    k: int = 6  # snapshots averaged (Kaddour 2022: 6, worse beyond 16)
    every: int = 0  # steps between two snapshots (0: training.save_every)
    eval: bool = True  # evaluate the average at each evaluation, besides the raw weights

    def __post_init__(self):
        if self.k < 1:
            raise ConfigError("training.lawa.k must be >= 1")
        if self.every < 0:
            raise ConfigError("training.lawa.every must be >= 0")


@dataclass
class TrainingConfig:
    max_steps: int = 100000
    global_batch_size: int = 2048  # sequences per optimizer step, all GPUs together
    micro_batch_size: int = 32  # sequences per GPU per forward pass
    precision: str = "bf16"  # bf16 | fp16 | fp32
    grad_clip: float = 1.0  # <= 0 disables clipping
    compile: bool = False  # torch.compile the encoder backbones
    tf32: bool = True
    seed: int = 42
    log_every: int = 50
    eval_every: int = 2000
    eval_batches: int = 20  # micro-batches per GPU for each evaluation
    save_every: int = 2000
    keep_last: int = 3
    resume: str = "auto"  # auto | none | <checkpoint path>
    init_from: Optional[str] = None  # load model weights only (e.g. stage 2 from stage 1)
    ddp_find_unused_parameters: bool = False
    ddp_bucket_cap_mb: int = 100
    lawa: LawaConfig = field(default_factory=LawaConfig)

    def __post_init__(self):
        _check_choice("training.precision", self.precision, ("bf16", "fp16", "fp32"))
        if self.global_batch_size % self.micro_batch_size != 0:
            raise ConfigError("training.global_batch_size must be a multiple of micro_batch_size")
        if self.lawa.enabled and (self.lawa.every or self.save_every) <= 0:
            raise ConfigError("training.lawa.every must be > 0 when training.save_every is not")


@dataclass
class LoggingConfig:
    tensorboard: bool = True
    jsonl: bool = True
    wandb: bool = False
    wandb_project: str = "drbert"
    wandb_entity: Optional[str] = None
    wandb_mode: str = "offline"  # compute nodes of Jean Zay have no internet access


@dataclass
class PretrainConfig:
    run_name: str = "drbert"
    output_dir: str = "runs/drbert"
    tokenizer: str = ""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def model_config_with_overrides(base: ModelConfig, overrides: Optional[dict]) -> ModelConfig:
    """Return a copy of ``base`` updated with a (nested) override mapping."""
    data = deep_merge(to_dict(base), overrides or {})
    return from_dict(ModelConfig, data, "generator.model")
