"""Hugging Face configuration of the models exported with their code: a DeBERTa-v2/v3 encoder in which
the feed-forward layer of some layers is a Mixture of Experts, and/or with pre-norm or hyper-connections
around its sub-layers (``residual``), and/or with gated feed-forward layers (``ffn_type``: geglu, swiglu),
and/or with residual attention (RealFormer, ``residual_attention``: sum, mean, learned).

Shipped with the exported models (``trust_remote_code``), with modeling_drbert_moe.py, deberta.py,
moe.py and hyper_connections.py: it imports nothing from the toolkit.
"""
from transformers import PretrainedConfig

# What the MoE layers are, as the toolkit's model.moe says (``layers``: the indices of the MoE layers)
MOE_DEFAULTS = {
    "num_experts": 8,
    "top_k": 2,
    "layers": [],
    "expert_intermediate_size": None,  # None: intermediate_size
    "num_shared_experts": 0,
    "implementation": "dropless",
    "capacity_factor": 1.25,
    "normalize_top_k": True,
    "router_jitter": 0.0,
    # Weights of the auxiliary losses, added to the loss of a task while it is trained (0 to leave them out)
    "aux_loss_weight": 0.01,
    "z_loss_weight": 0.001,
    # True: the MoE layers (router and experts) keep their pre-trained weights while a task is trained
    "freeze": False,
}

# The hyper-connections, as the toolkit's model.hyper_connections says (used with residual hc or mhc)
HYPER_CONNECTIONS_DEFAULTS = {
    "rate": 4,
    "dynamic": True,
    "gate_init": 0.01,
    "sinkhorn_iterations": 20,
    "scale_output_init": True,
}


class DrBertMoEConfig(PretrainedConfig):
    model_type = "drbert-moe"

    def __init__(
        self,
        vocab_size=32000,
        hidden_size=768,
        embedding_size=None,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        hidden_act="gelu",
        ffn_type="standard",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=512,
        relative_attention=True,
        position_buckets=256,
        max_relative_positions=-1,
        pos_att_type=("p2c", "c2p"),
        share_att_key=True,
        norm_rel_ebd="layer_norm",
        position_biased_input=False,
        layer_norm_eps=1e-7,
        initializer_range=0.02,
        attention_implementation="sdpa",
        residual="post_norm",
        residual_attention="none",
        hyper_connections=None,
        moe=None,
        pooler_hidden_size=None,
        pooler_dropout=0.0,
        pooler_hidden_act="gelu",
        pad_token_id=0,
        **kwargs,
    ):
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embedding_size = embedding_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.ffn_type = ffn_type  # standard | geglu | swiglu (absent from the exports made before: standard)
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.relative_attention = relative_attention
        self.position_buckets = position_buckets
        self.max_relative_positions = max_relative_positions
        self.pos_att_type = list(pos_att_type)
        self.share_att_key = share_att_key
        self.norm_rel_ebd = norm_rel_ebd
        self.position_biased_input = position_biased_input
        self.layer_norm_eps = layer_norm_eps
        self.initializer_range = initializer_range
        self.attention_implementation = attention_implementation
        self.residual = residual  # post_norm | pre_norm | hc | mhc (absent from the exports made before: post_norm)
        # none | sum | mean | learned (absent from the exports made before: none)
        self.residual_attention = residual_attention
        self.hyper_connections = {**HYPER_CONNECTIONS_DEFAULTS, **(hyper_connections or {})}
        self.moe = {**MOE_DEFAULTS, **(moe or {})}
        self.pooler_hidden_size = pooler_hidden_size or hidden_size
        self.pooler_dropout = pooler_dropout
        self.pooler_hidden_act = pooler_hidden_act
