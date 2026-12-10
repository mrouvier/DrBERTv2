"""Pre-norm and hyper-connections (HC, mHC) around the sub-layers of the encoder."""
import math

import pytest
import torch

from drbert.config import ConfigError, HyperConnectionsConfig, ModelConfig, MoEConfig, OptimizerConfig
from drbert.model.deberta import DebertaModel
from drbert.model.heads import MaskedLMModel
from drbert.model.hyper_connections import HyperConnection, sinkhorn_knopp
from drbert.training.optim import build_optimizer

BASE = dict(vocab_size=500, hidden_size=64, num_hidden_layers=3, num_attention_heads=4, intermediate_size=128,
            max_position_embeddings=128, position_buckets=16, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)


def _inputs():
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(5, 500, (3, 40), generator=generator)
    mask = torch.ones_like(ids)
    mask[1, 25:] = 0
    return ids, mask


def _model(residual, seed=0, **hyper_connections):
    torch.manual_seed(seed)
    return DebertaModel(ModelConfig(residual=residual, hyper_connections=HyperConnectionsConfig(**hyper_connections), **BASE))


@pytest.mark.parametrize("dynamic", [True, False])
@pytest.mark.parametrize("kind", ["hc", "mhc"])
def test_hyper_connections_start_as_pre_norm(kind, dynamic):
    """At initialisation the n streams stay equal: the encoder computes the pre-norm residual connection."""
    reference = _model("pre_norm").eval()
    model = _model(kind, dynamic=dynamic, scale_output_init=False).eval()
    missing, unexpected = model.load_state_dict(reference.state_dict(), strict=False)
    assert not unexpected and missing and all("_hc." in key for key in missing)
    ids, mask = _inputs()
    with torch.no_grad():
        a = reference(ids, mask, output_hidden_states=True)
        b = model(ids, mask, output_hidden_states=True)
    valid = mask.bool()
    assert len(a.hidden_states) == len(b.hidden_states) == BASE["num_hidden_layers"] + 1
    for x, y in zip(a.hidden_states, b.hidden_states):
        assert (x - y)[valid].abs().max().item() < 1e-5
    assert torch.equal(b.hidden_states[-1], b.last_hidden_state)  # the last one is normalised


def test_sinkhorn_knopp_is_doubly_stochastic():
    """Rows exactly (normalised last), columns up to a gap: 20 iterations (mHC's t_max) leave a few % on very
    peaked matrices, a gap that more iterations close."""
    generator = torch.Generator().manual_seed(0)
    m = sinkhorn_knopp(torch.randn(500, 4, 4, generator=generator), 20)
    assert (m >= 0).all()
    assert torch.allclose(m.sum(-1), torch.ones(500, 4), atol=1e-6)
    assert torch.allclose(m.sum(-2), torch.ones(500, 4), atol=1e-3)
    peaked = 4.0 * torch.randn(500, 4, 4, generator=generator)
    gaps = [(sinkhorn_knopp(peaked, iterations).sum(-2) - 1).abs().max().item() for iterations in (5, 20, 100)]
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.02


@pytest.mark.parametrize("iterations,column_gap", [(20, 2e-2), (100, 1e-3)])
def test_mhc_mixing_is_doubly_stochastic_for_every_token(iterations, column_gap):
    """Close to the identity (the initialisation), the matrices are peaked: 20 iterations leave ~1 % on the columns."""
    torch.manual_seed(0)
    hc = HyperConnection(16, 4, index=1, kind="mhc", sinkhorn_iterations=iterations)
    with torch.no_grad():  # away from the initialisation
        hc.phi.normal_(std=0.1)
        hc.gate.fill_(1.0)
    streams = torch.randn(2, 5, 4, 16)
    x, mix, post = hc.width(streams)
    assert x.shape == (2, 5, 16) and mix.shape == (2, 5, 4, 4) and post.shape == (2, 5, 4)
    assert torch.allclose(mix.sum(-1), torch.ones(2, 5, 4), atol=1e-5)
    assert torch.allclose(mix.sum(-2), torch.ones(2, 5, 4), atol=column_gap)
    assert ((post > 0) & (post < 2)).all()
    assert (mix.amax(dim=(-1, -2)) < 0.999).all()  # tokens mix their streams


@pytest.mark.parametrize("kind", ["hc", "mhc"])
def test_every_weight_learns_and_the_streams_separate(kind):
    """No weight without a gradient (DDP runs with find_unused_parameters False), and the streams, equal at
    initialisation, differ after a few steps: each sub-layer reads its own stream (A_m = e_(k mod n))."""
    model = MaskedLMModel(ModelConfig(residual=kind, **BASE))
    ids, mask = _inputs()
    positions = torch.zeros_like(ids, dtype=torch.bool)
    positions[:, 3:9] = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for step in range(4):
        logits, _ = model(ids, positions, mask)
        loss = torch.nn.functional.cross_entropy(logits, ids[positions])
        optimizer.zero_grad()
        loss.backward()
        if step == 0:
            assert [name for name, p in model.named_parameters() if p.grad is None] == []
        optimizer.step()
    captured = {}
    model.backbone.encoder.layer[1].register_forward_hook(lambda module, args, output: captured.update(streams=output[0]))
    with torch.no_grad():
        model.backbone(ids, mask)
    streams = captured["streams"][mask.bool()]  # [tokens, n, C]
    assert streams.shape[1] == 4
    assert (streams[:, 0] - streams[:, 1]).abs().max().item() > 1e-3


def test_output_projections_scaled_at_initialisation():
    """HC paper, Sec. 4: init std of the attention output and of the second FFN linear (experts included) x sqrt(n)."""
    moe = MoEConfig(enabled=True, num_experts=4, top_k=2, every_n_layers=2, num_shared_experts=1)

    def build(scale):
        torch.manual_seed(0)
        cfg = ModelConfig(residual="mhc", moe=moe, hyper_connections=HyperConnectionsConfig(rate=4, scale_output_init=scale),
                          **{**BASE, "num_hidden_layers": 2})
        return DebertaModel(cfg)

    plain, scaled = build(False).state_dict(), build(True).state_dict()
    names = ["encoder.layer.0.attention.output.dense.weight", "encoder.layer.0.output.dense.weight",
             "encoder.layer.1.attention.output.dense.weight", "encoder.layer.1.moe.w2", "encoder.layer.1.moe.shared_out.weight"]
    for name in names:
        assert torch.allclose(scaled[name], math.sqrt(4) * plain[name]), name
    for name in plain:
        if name not in names:
            assert torch.equal(plain[name], scaled[name]), name


def test_gradient_checkpointing_gives_the_same_gradients():
    ids, mask = _inputs()
    grads = []
    for checkpointing in (False, True):
        torch.manual_seed(0)
        cfg = ModelConfig(residual="mhc", gradient_checkpointing=checkpointing, **BASE)
        model = DebertaModel(cfg).train()
        with torch.no_grad():  # far from the initialisation, so that the Sinkhorn iterations matter
            for layer in model.encoder.layer:
                for hc in (layer.attention_hc, layer.ffn_hc):
                    hc.phi.normal_(std=0.1)
        model(ids, mask).last_hidden_state.pow(2).mean().backward()
        grads.append({name: p.grad.clone() for name, p in model.named_parameters()})
    for name, grad in grads[0].items():
        assert torch.allclose(grad, grads[1][name], atol=1e-6), name


@pytest.mark.parametrize("kind", ["pre_norm", "hc", "mhc"])
def test_weights_in_bfloat16(kind):
    """A model cast to bfloat16 (inference): the streams and the coefficients stay in float32."""
    model = _model(kind).to(torch.bfloat16).eval()
    ids, mask = _inputs()
    with torch.no_grad():
        out = model(ids, mask).last_hidden_state
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()


def test_weight_decay_groups():
    model = MaskedLMModel(ModelConfig(residual="hc", **BASE))
    optimizer = build_optimizer(model, OptimizerConfig(lr=1e-3, weight_decay=0.01, fused=False), "cpu")
    decayed = {id(p) for group in optimizer.param_groups if group["weight_decay"] > 0 for p in group["params"]}
    hc = model.backbone.encoder.layer[0].attention_hc
    assert id(hc.dynamic_alpha) in decayed and id(hc.dynamic_beta) in decayed  # dynamic part (HC paper, Sec. 4)
    assert id(hc.static_alpha) not in decayed and id(hc.static_beta) not in decayed  # static part
    mhc = MaskedLMModel(ModelConfig(residual="mhc", **BASE)).backbone.encoder.layer[0].ffn_hc
    optimizer = build_optimizer(mhc, OptimizerConfig(lr=1e-3, weight_decay=0.01, fused=False), "cpu")
    decayed = {id(p) for group in optimizer.param_groups if group["weight_decay"] > 0 for p in group["params"]}
    assert decayed == {id(mhc.phi)}


def test_configuration_errors():
    with pytest.raises(ConfigError):
        ModelConfig(residual="sandwich")
    with pytest.raises(ConfigError):
        HyperConnectionsConfig(rate=0)
    with pytest.raises(ValueError, match="post_norm"):
        MaskedLMModel(ModelConfig(residual="hc", **BASE), enhanced_mask_decoder=True)
