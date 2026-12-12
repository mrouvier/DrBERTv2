"""Gated feed-forward layers (model.ffn_type: geglu, swiglu), Shazeer 2020, "GLU Variants Improve Transformer"."""
import math

import pytest
import torch
import torch.nn.functional as F

from drbert.config import (ConfigError, HyperConnectionsConfig, ModelConfig, MoEConfig, OptimizerConfig, from_dict,
                           model_config_with_overrides)
from drbert.model.deberta import DebertaModel
from drbert.model.heads import MaskedLMModel
from drbert.model.moe import MoEFeedForward
from drbert.training.optim import build_optimizer

BASE = dict(vocab_size=500, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
            max_position_embeddings=128, position_buckets=16, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)


def gelu(x):  # GELU(x) = x Phi(x)
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def swish(x, beta=1.0):  # Swish_beta(x) = x sigmoid(beta x); SwiGLU uses Swish_1
    return x * torch.sigmoid(beta * x)


GATES = {"geglu": gelu, "swiglu": swish}


@pytest.mark.parametrize("ffn_type", ["geglu", "swiglu"])
def test_gated_ffn_computes_the_article_formula(ffn_type):
    """FFN(x) = (act(x W + b) * (x V + c)) W2 + b2, the activation on W (Shazeer 2020, with biases here)."""
    torch.manual_seed(0)
    model = DebertaModel(ModelConfig(ffn_type=ffn_type, **BASE))
    layer = model.encoder.layer[0]
    w, v, w2 = layer.intermediate.dense, layer.intermediate.up_proj, layer.output.dense
    x = torch.randn(2, 7, BASE["hidden_size"])
    with torch.no_grad():
        expected = (GATES[ffn_type](x @ w.weight.T + w.bias) * (x @ v.weight.T + v.bias)) @ w2.weight.T + w2.bias
        got = layer.output.dense(layer.intermediate(x))
    assert torch.allclose(got, expected, atol=1e-6)


def test_standard_ffn_is_unchanged():
    """The default: DeBERTa's FFN, with the parameter names of transformers (test_model.py checks the outputs)."""
    cfg = ModelConfig(**BASE)
    assert cfg.ffn_type == "standard"
    torch.manual_seed(0)
    layer = DebertaModel(cfg).encoder.layer[0]
    assert layer.intermediate.up_proj is None
    assert sorted(name for name, _ in layer.intermediate.named_parameters()) == ["dense.bias", "dense.weight"]
    x = torch.randn(2, 7, BASE["hidden_size"])
    with torch.no_grad():
        assert torch.equal(layer.intermediate(x), F.gelu(layer.intermediate.dense(x)))


def test_two_thirds_of_the_hidden_units_keep_the_parameters():
    """Three matrices instead of two: d_ff x 2/3 (3072 -> 2048 for a base model) keeps the weights of the FFN."""
    def ffn_weights(cfg):
        layer = DebertaModel(cfg).encoder.layer[0]
        return sum(p.numel() for name, p in layer.named_parameters()
                   if name.startswith(("intermediate.", "output.dense.")) and name.endswith("weight"))

    dims = dict(vocab_size=100, hidden_size=768, num_hidden_layers=1, num_attention_heads=12)
    standard = ffn_weights(ModelConfig(intermediate_size=3072, **dims))
    for ffn_type in ("geglu", "swiglu"):
        assert ffn_weights(ModelConfig(ffn_type=ffn_type, intermediate_size=2048, **dims)) == standard == 2 * 768 * 3072


def test_configuration():
    assert from_dict(ModelConfig, {"ffn_type": "SwiGLU"}).ffn_type == "swiglu"
    assert from_dict(ModelConfig, {"ffn_type": "GeGLU"}).ffn_type == "geglu"
    with pytest.raises(ConfigError, match="ffn_type"):
        from_dict(ModelConfig, {"ffn_type": "reglu"})
    # the joint RTD generator is the model with its overrides: it keeps the FFN of the discriminator unless told
    cfg = ModelConfig(ffn_type="geglu")
    assert model_config_with_overrides(cfg, {"num_hidden_layers": 6}).ffn_type == "geglu"
    assert model_config_with_overrides(cfg, {"ffn_type": "standard"}).ffn_type == "standard"


def _moe(implementation, capacity_factor=1.25, gated=True, activation=F.silu):
    torch.manual_seed(0)
    return MoEFeedForward(32, 48, num_experts=4, top_k=2, activation=activation, implementation=implementation,
                          capacity_factor=capacity_factor, num_shared_experts=1, gated=gated)


def test_gated_experts_match_a_naive_reference():
    moe = _moe("dropless")
    x = torch.randn(3, 10, 32)
    with torch.no_grad():
        y, _ = moe(x)
        flat = x.reshape(-1, 32)
        probs = F.linear(flat, moe.router.weight).softmax(-1)
        w, idx = probs.topk(2, dim=-1)
        w = w / w.sum(-1, keepdim=True)
        ref = (swish(moe.shared_in(flat)) * moe.shared_up(flat)) @ moe.shared_out.weight.T + moe.shared_out.bias
        for t in range(flat.shape[0]):
            for s in range(2):
                e = idx[t, s].item()
                h = swish(flat[t] @ moe.w1[e] + moe.w1_bias[e]) * (flat[t] @ moe.w3[e] + moe.w3_bias[e])
                ref[t] += w[t, s] * (h @ moe.w2[e] + moe.w2_bias[e])
    assert torch.allclose(y.reshape(-1, 32), ref, atol=1e-5)


def test_gated_experts_capacity_equals_dropless_and_ungated_has_no_w3():
    dropless = _moe("dropless")
    capacity = _moe("capacity", capacity_factor=4.0)  # nothing dropped
    capacity.load_state_dict(dropless.state_dict())
    x = torch.randn(2, 16, 32)
    assert torch.allclose(dropless(x)[0], capacity(x)[0], atol=1e-5)
    plain = _moe("dropless", gated=False)
    assert plain.w3 is None and plain.w3_bias is None and plain.shared_up is None
    assert not any("w3" in name or "shared_up" in name for name in plain.state_dict())


@pytest.mark.parametrize("ffn_type,activation", [("geglu", F.gelu), ("swiglu", F.silu)])
def test_moe_layers_of_a_gated_model(ffn_type, activation):
    """The experts (shared ones included) have the FFN of the dense layers, and every weight gets a gradient."""
    moe = MoEConfig(enabled=True, num_experts=4, top_k=2, every_n_layers=2, num_shared_experts=1)
    model = MaskedLMModel(ModelConfig(ffn_type=ffn_type, moe=moe, **BASE))
    layers = model.backbone.encoder.layer
    assert layers[0].intermediate.act is activation and layers[0].intermediate.up_proj is not None
    assert layers[1].moe.act is activation and layers[1].moe.w3.shape == layers[1].moe.w1.shape
    assert layers[1].moe.shared_up is not None
    ids = torch.randint(5, 500, (2, 20))
    positions = torch.zeros_like(ids, dtype=torch.bool)
    positions[:, 2:8] = True
    logits, aux = model(ids, positions)
    (logits.logsumexp(-1).mean() + torch.stack(aux).sum()).backward()
    assert [name for name, p in model.named_parameters() if p.grad is None] == []


def test_muon_updates_both_input_matrices():
    """W and V are separate matrices, each orthogonalised by Muon; their biases stay on AdamW."""
    moe = MoEConfig(enabled=True, num_experts=4, top_k=2, every_n_layers=2)
    model = MaskedLMModel(ModelConfig(ffn_type="swiglu", moe=moe, **BASE))
    optimizer = build_optimizer(model, OptimizerConfig(name="muon", lr=1e-3), "cpu")
    muon = {id(p) for group in optimizer.param_groups if group["use_muon"] for p in group["params"]}
    layers = model.backbone.encoder.layer
    assert {id(layers[0].intermediate.dense.weight), id(layers[0].intermediate.up_proj.weight),
            id(layers[1].moe.w1), id(layers[1].moe.w3)} <= muon
    assert id(layers[0].intermediate.up_proj.bias) not in muon and id(layers[1].moe.w3_bias) not in muon


@pytest.mark.parametrize("residual,ffn_type", [("hc", "geglu"), ("mhc", "swiglu")])
def test_gated_ffn_with_hyper_connections(residual, ffn_type):
    """ffn_type and residual are independent: at initialisation HC / mHC compute the pre-norm connection around
    the gated FFN too (the streams stay equal), and every weight gets a gradient."""
    def build(kind, **hyper_connections):
        torch.manual_seed(0)
        cfg = ModelConfig(ffn_type=ffn_type, residual=kind, hyper_connections=HyperConnectionsConfig(**hyper_connections),
                          **BASE)
        return MaskedLMModel(cfg)

    reference = build("pre_norm").eval()
    model = build(residual, scale_output_init=False).eval()
    missing, unexpected = model.load_state_dict(reference.state_dict(), strict=False)
    assert not unexpected and missing and all("_hc." in key for key in missing)
    ids = torch.randint(5, 500, (3, 30))
    mask = torch.ones_like(ids)
    mask[1, 20:] = 0
    with torch.no_grad():
        a = reference.backbone(ids, mask).last_hidden_state
        b = model.backbone(ids, mask).last_hidden_state
    assert (a - b)[mask.bool()].abs().max().item() < 1e-5
    model.train()
    positions = torch.zeros_like(ids, dtype=torch.bool)
    positions[:, 2:8] = True
    logits, _ = model(ids, positions, mask)
    F.cross_entropy(logits, ids[positions]).backward()
    assert [name for name, p in model.named_parameters() if p.grad is None] == []


def test_hyper_connections_scale_the_output_matrix_only():
    """scale_output_init multiplies the matrices that write to the streams: W2, not the gated input W and V."""
    def build(scale):
        torch.manual_seed(0)
        cfg = ModelConfig(ffn_type="geglu", residual="hc", hyper_connections=HyperConnectionsConfig(scale_output_init=scale),
                          **BASE)
        return DebertaModel(cfg).state_dict()

    plain, scaled = build(False), build(True)
    assert torch.allclose(scaled["encoder.layer.0.output.dense.weight"], 2.0 * plain["encoder.layer.0.output.dense.weight"])
    for name in ("encoder.layer.0.intermediate.dense.weight", "encoder.layer.0.intermediate.up_proj.weight"):
        assert torch.equal(plain[name], scaled[name]), name
