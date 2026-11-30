"""The DeBERTa backbone must match transformers' DebertaV2Model (same weights, same outputs)."""
import pytest
import torch

from drbert.config import ModelConfig
from drbert.model.deberta import DebertaModel, make_log_bucket_position
from drbert.model.heads import MaskedLMModel

transformers = pytest.importorskip("transformers")
from transformers import DebertaV2Config, DebertaV2Model  # noqa: E402
from transformers.models.deberta_v2 import modeling_deberta_v2 as hf_deberta  # noqa: E402

BASE = dict(vocab_size=500, hidden_size=64, num_hidden_layers=3, num_attention_heads=4, intermediate_size=128,
            max_position_embeddings=128, position_buckets=16, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)


def _hf_config(cfg: ModelConfig) -> DebertaV2Config:
    return DebertaV2Config(
        vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_size, num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads, intermediate_size=cfg.intermediate_size,
        max_position_embeddings=cfg.max_position_embeddings, position_buckets=cfg.position_buckets,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, type_vocab_size=0,
        relative_attention=cfg.relative_attention, max_relative_positions=cfg.max_relative_positions,
        pos_att_type=cfg.pos_att_type, share_att_key=cfg.share_att_key, norm_rel_ebd=cfg.norm_rel_ebd,
        position_biased_input=cfg.position_biased_input, layer_norm_eps=cfg.layer_norm_eps, embedding_size=cfg.emb_size,
    )


@pytest.mark.parametrize("bucket,max_position", [(256, 512), (256, 1024), (512, 2048), (16, 64)])
def test_log_buckets_match_transformers(bucket, max_position):
    rel = torch.arange(-4 * max_position, 4 * max_position)
    ours = make_log_bucket_position(rel, bucket, max_position)
    theirs = hf_deberta.make_log_bucket_position(rel, bucket, max_position)
    assert torch.equal(ours.long(), theirs.long())


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("variant", [
    {}, {"share_att_key": False}, {"embedding_size": 32}, {"position_buckets": -1},
    {"position_biased_input": True}, {"pos_att_type": ["c2p"]}, {"max_relative_positions": 64},
])
def test_backbone_matches_transformers(implementation, variant):
    cfg = ModelConfig(attention_implementation=implementation, **{**BASE, **variant})
    torch.manual_seed(0)
    ours = DebertaModel(cfg).eval()
    theirs = DebertaV2Model(_hf_config(cfg)).eval()
    missing, unexpected = theirs.load_state_dict(ours.state_dict(), strict=False)
    assert not missing and not unexpected
    ids = torch.randint(5, cfg.vocab_size, (3, 100))
    mask = torch.ones_like(ids)
    mask[1, 70:] = 0
    mask[2, 33:] = 0
    with torch.no_grad():
        for attention_mask in (None, mask):
            a = ours(ids, attention_mask).last_hidden_state
            b = theirs(ids, attention_mask=attention_mask).last_hidden_state
            valid = (attention_mask if attention_mask is not None else torch.ones_like(ids)).bool()
            assert (a - b).abs()[valid].max().item() < 1e-5


def test_sdpa_and_eager_gradients_agree():
    torch.manual_seed(0)
    eager = DebertaModel(ModelConfig(attention_implementation="eager", **BASE))
    sdpa = DebertaModel(ModelConfig(attention_implementation="sdpa", **BASE))
    sdpa.load_state_dict(eager.state_dict())
    ids = torch.randint(5, 500, (2, 50))
    for model in (eager, sdpa):
        model(ids).last_hidden_state.pow(2).mean().backward()
    for (name, p1), (_, p2) in zip(eager.named_parameters(), sdpa.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), name


def test_enhanced_mask_decoder_runs_and_uses_last_layer():
    cfg = ModelConfig(**BASE)
    model = MaskedLMModel(cfg, enhanced_mask_decoder=True)
    ids = torch.randint(5, 500, (2, 40))
    positions = torch.zeros_like(ids, dtype=torch.bool)
    positions[:, 5:10] = True
    logits, aux = model(ids, positions)
    assert logits.shape == (10, cfg.vocab_size) and aux == []
    logits.sum().backward()
    assert model.backbone.encoder.layer[-1].attention.self.query_proj.weight.grad.abs().sum() > 0
    assert model.emd_position_embeddings.weight.grad.abs().sum() > 0


def test_gradient_checkpointing_same_gradients():
    torch.manual_seed(0)
    plain = DebertaModel(ModelConfig(**BASE))
    ckpt = DebertaModel(ModelConfig(gradient_checkpointing=True, **BASE))
    ckpt.load_state_dict(plain.state_dict())
    ids = torch.randint(5, 500, (2, 30))
    for model in (plain, ckpt):
        model.train()
        model(ids).last_hidden_state.sum().backward()
    for (name, p1), (_, p2) in zip(plain.named_parameters(), ckpt.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), name
