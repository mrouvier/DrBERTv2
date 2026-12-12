"""Residual attention (model.residual_attention), He et al. 2021, "RealFormer: Transformer Likes Residual
Attention": the attention of layer l is softmax(R_l), with S_l the scores of DeBERTa (q k^T + c2p + p2c, scaled) and
none R_l = S_l, sum R_l = S_l + R_(l-1), mean R_l = (S_l + (l-1) R_(l-1)) / l, learned R_l = S_l + alpha_l R_(l-1)."""
import pytest
import torch
import torch.nn.functional as F

from drbert.config import ConfigError, ModelConfig, OptimizerConfig, from_dict, model_config_with_overrides
from drbert.model.deberta import DebertaModel, DisentangledSelfAttention, relative_position_indices
from drbert.model.heads import MaskedLMModel
from drbert.training.optim import build_optimizer

BASE = dict(vocab_size=500, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=128,
            max_position_embeddings=128, position_buckets=16, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
LAYERS = BASE["num_hidden_layers"]
MODES = ("sum", "mean", "learned")


def attentions(model):
    return [m for m in model.modules() if isinstance(m, DisentangledSelfAttention)]


def build(mode, residual="post_norm", implementation="eager", emd=False):
    torch.manual_seed(0)
    cfg = ModelConfig(residual_attention=mode, residual=residual, attention_implementation=implementation, **BASE)
    model = MaskedLMModel(cfg, enhanced_mask_decoder=emd)
    with torch.no_grad():
        for att in attentions(model):
            # scores of a few units: at initialisation they are close to 0, with or without residual attention
            att.query_proj.weight.mul_(8)
            att.key_proj.weight.mul_(8)
            if att.residual_alpha is not None:  # learned: other values than the initial 1
                att.residual_alpha.fill_(0.5 + 0.25 * att.layer_number)
    return model


def inputs():
    torch.manual_seed(1)
    ids = torch.randint(5, 500, (3, 30))
    mask = torch.ones_like(ids)
    mask[1, 20:] = 0
    mask[2, 11:] = 0
    return ids, mask


def reference_attention(att, mode, hidden_states, key_mask, rel_index, rel_embeddings, query_states, prev):
    """The context of one layer and its R_l, computed as the table of residual_attention defines them."""
    query = hidden_states if query_states is None else query_states
    q = att._split_heads(att.query_proj(query))
    k = att._split_heads(att.key_proj(hidden_states))
    v = att._split_heads(att.value_proj(hidden_states))
    s = q @ k.transpose(-1, -2) / att.scale + att.relative_bias(q, k, rel_index, rel_embeddings[: 2 * att.pos_ebd_size])
    n = att.layer_number
    if prev is None:
        r = s
    elif mode == "sum":
        r = s + prev
    elif mode == "mean":
        r = (s + (n - 1) * prev) / n
    else:
        r = s + att.residual_alpha * prev
    probs = torch.softmax(r.masked_fill(~key_mask, float("-inf")), dim=-1)
    b, h, length, d = q.shape
    return (probs @ v).transpose(1, 2).reshape(b, length, h * d), r


def record(model):
    """The calls of the attention modules: (module, its arguments, its outputs (context, scores))."""
    calls = []
    for att in attentions(model):
        att.register_forward_hook(lambda module, args, output: calls.append((module, args, output)))
    return calls


def test_configuration():
    assert ModelConfig().residual_attention == "none"
    with pytest.raises(ConfigError, match="residual_attention"):
        from_dict(ModelConfig, {"residual_attention": "max"})
    # the joint RTD generator is the model with its overrides: it keeps the attention of the discriminator unless told
    cfg = ModelConfig(residual_attention="mean")
    assert model_config_with_overrides(cfg, {"num_hidden_layers": 6}).residual_attention == "mean"
    assert model_config_with_overrides(cfg, {"residual_attention": "none"}).residual_attention == "none"


def test_parameters():
    """sum and mean add no weight (a dense post-norm model keeps the parameter names of DebertaV2Model); learned adds
    alpha_l to the layers 2 .. L, equal to 1 at initialisation: RealFormer's sum."""
    keys = {mode: set(DebertaModel(ModelConfig(residual_attention=mode, **BASE)).state_dict())
            for mode in ("none",) + MODES}
    assert keys["sum"] == keys["mean"] == keys["none"]
    assert keys["learned"] - keys["none"] == {f"encoder.layer.{i}.attention.self.residual_alpha" for i in range(1, LAYERS)}
    model = DebertaModel(ModelConfig(residual_attention="learned", **BASE))
    assert [att.residual_alpha is None for att in attentions(model)] == [True] + [False] * (LAYERS - 1)
    assert all(torch.equal(att.residual_alpha, torch.ones(1)) for att in attentions(model)[1:])


@pytest.mark.parametrize("residual", ["post_norm", "pre_norm", "hc", "mhc"])
@pytest.mark.parametrize("mode", MODES)
def test_each_layer_adds_the_scores_of_the_previous_one(mode, residual):
    """Layer by layer: the scores that a layer receives are those that the previous one returned, R_l follows the
    formula (in float32, without the padding mask) and the attention is softmax(R_l). The last layer returns none."""
    ids, mask = inputs()
    for implementation in ("eager", "sdpa"):
        model = build(mode, residual, implementation).eval()
        calls = record(model)
        with torch.no_grad():
            model.backbone(ids, mask)
        assert [att.layer_number for att, _, _ in calls] == list(range(1, LAYERS + 1))
        for i, (att, args, (context, scores)) in enumerate(calls):
            assert args[5] is (None if i == 0 else calls[i - 1][2][1])
            expected_context, expected_scores = reference_attention(att, mode, *args)
            assert torch.allclose(context, expected_context, atol=1e-5)
            if i == LAYERS - 1:
                assert scores is None
            else:
                assert scores.dtype == torch.float32 and torch.allclose(scores, expected_scores, atol=1e-5)


def test_none_is_deberta_and_learned_starts_as_the_sum():
    ids, mask = inputs()

    def output(model):
        with torch.no_grad():
            return model.backbone(ids, mask).last_hidden_state[mask.bool()]

    deberta, total = output(build("none").eval()), output(build("sum").eval())
    assert (deberta - total).abs().max() > 1e-2  # the scores of the previous layers change the attention
    learned = build("learned").eval()
    alphas = [att.residual_alpha for att in attentions(learned)[1:]]
    with torch.no_grad():
        for alpha in alphas:
            alpha.fill_(1.0)
        assert torch.equal(output(learned), total)  # alpha = 1: the sum
        for alpha in alphas:
            alpha.zero_()
        assert torch.allclose(output(learned), deberta, atol=1e-5)  # alpha = 0: each layer with its own scores


@pytest.mark.parametrize("mode", MODES)
def test_enhanced_mask_decoder_reruns_the_last_layer_with_the_scores_of_layer_L_minus_1(mode):
    """The encoder runs the layers 1 .. L-1, then the decoder runs the last layer twice: both times on top of
    layer L-1, whose scores it adds, as the last layer does in the encoder."""
    ids, mask = inputs()
    model = build(mode, emd=True).eval()
    calls = record(model)
    with torch.no_grad():
        model.hidden_states(ids, mask)
    assert [att.layer_number for att, _, _ in calls] == list(range(1, LAYERS)) + [LAYERS, LAYERS]
    scores_of_layer_before = calls[LAYERS - 2][2][1]
    for att, args, (context, scores) in calls[LAYERS - 1:]:
        assert args[4] is not None and args[5] is scores_of_layer_before and scores is None
        expected_context, _ = reference_attention(att, mode, *args)
        assert torch.allclose(context, expected_context, atol=1e-5)


def test_gradients_of_eager_sdpa_and_checkpointing_are_equal():
    """The fused kernel receives the scores of the previous layers as a mask (shifted on each row): the gradients are
    those of the eager attention, with or without gradient checkpointing (which reruns the layers), EMD included."""
    ids, mask = inputs()
    positions = torch.zeros_like(ids, dtype=torch.bool)
    positions[:, 2:8] = True
    grads = []
    for implementation in ("eager", "sdpa"):
        for checkpointing in (False, True):
            model = build("learned", implementation=implementation, emd=True).train()
            model.backbone.encoder.gradient_checkpointing = checkpointing
            logits, _ = model(ids, positions, mask)
            F.cross_entropy(logits, ids[positions]).backward()
            assert [name for name, p in model.named_parameters() if p.grad is None] == []
            assert all(att.residual_alpha.grad.abs().item() > 0 for att in attentions(model)[1:])
            grads.append({name: p.grad for name, p in model.named_parameters()})
    for other in grads[1:]:
        for name, grad in grads[0].items():
            assert torch.allclose(other[name], grad, atol=1e-5, rtol=1e-4), name


def test_bfloat16_keeps_the_precision_of_large_accumulated_scores():
    """In bfloat16 the scores of the previous layers lose their precision when their size grows (spacing 1 above
    128): shifted by their maximum on each row before they enter the fused kernel, the largest ones keep it."""
    torch.manual_seed(0)
    cfg = ModelConfig(residual_attention="sum", attention_implementation="sdpa", **BASE)
    model = DebertaModel(cfg).eval()
    att = attentions(model)[1]
    with torch.no_grad():
        att.value_proj.weight.mul_(20)
    ids, mask = inputs()
    hidden = torch.randn(3, 30, 64)
    key_mask = mask.bool()[:, None, None, :]
    rel_index, rel = relative_position_indices(30, cfg, "cpu"), model.encoder.get_rel_embedding()
    # a few units between the keys of a row, around offsets of hundreds (which softmax ignores)
    prev = torch.randn(3, 4, 30, 30) * 3 + torch.randn(3, 4, 30, 1) * 300
    with torch.no_grad():
        expected, _ = reference_attention(att, "sum", hidden, key_mask, rel_index, rel, None, prev)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            context, _ = att(hidden, key_mask, rel_index, rel, None, prev)
    error = (context.float() - expected)[mask.bool()].abs().max() / expected[mask.bool()].abs().max()
    assert error < 0.02


def test_alphas_are_on_adamw_without_weight_decay():
    model = MaskedLMModel(ModelConfig(residual_attention="learned", **BASE))
    alphas = {id(att.residual_alpha) for att in attentions(model)[1:]}
    for name in ("adamw", "muon"):
        optimizer = build_optimizer(model, OptimizerConfig(name=name, lr=1e-3, weight_decay=0.01), "cpu")
        groups = [g for g in optimizer.param_groups if alphas & {id(p) for p in g["params"]}]
        assert alphas <= {id(p) for g in groups for p in g["params"]}
        assert all(g["weight_decay"] == 0.0 and not g.get("use_muon", False) for g in groups)
