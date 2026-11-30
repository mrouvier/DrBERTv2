import torch
import torch.nn.functional as F

from drbert.config import ModelConfig, MoEConfig
from drbert.model.deberta import DebertaModel
from drbert.model.moe import MoEFeedForward


def _moe(implementation, capacity_factor=1.25, shared=0):
    torch.manual_seed(0)
    return MoEFeedForward(32, 64, num_experts=4, top_k=2, activation=F.gelu, implementation=implementation,
                          capacity_factor=capacity_factor, num_shared_experts=shared)


def test_dropless_matches_dense_reference():
    moe = _moe("dropless")
    x = torch.randn(3, 10, 32)
    y, aux = moe(x)
    flat = x.reshape(-1, 32)
    probs = F.linear(flat, moe.router.weight).softmax(-1)
    w, idx = probs.topk(2, dim=-1)
    w = w / w.sum(-1, keepdim=True)
    ref = torch.zeros_like(flat)
    for t in range(flat.shape[0]):
        for s in range(2):
            e = idx[t, s].item()
            h = F.gelu(flat[t] @ moe.w1[e] + moe.w1_bias[e]) @ moe.w2[e] + moe.w2_bias[e]
            ref[t] += w[t, s] * h
    assert torch.allclose(y.reshape(-1, 32), ref, atol=1e-5)
    assert aux.shape == (3,) and aux[0] >= 0.99  # load-balancing loss >= 1 (its minimum)


def test_capacity_equals_dropless_without_overflow():
    dropless = _moe("dropless")
    capacity = _moe("capacity", capacity_factor=4.0)  # capacity >= all assignments: nothing dropped
    capacity.load_state_dict(dropless.state_dict())
    x = torch.randn(2, 16, 32)
    y1, a1 = dropless(x)
    y2, a2 = capacity(x)
    assert torch.allclose(y1, y2, atol=1e-5)
    assert torch.allclose(a1, a2)


def test_capacity_drops_overflow():
    moe = _moe("capacity", capacity_factor=0.25)
    x = torch.randn(2, 16, 32)
    y, _ = moe(x)
    assert torch.isfinite(y).all()
    assert (y.abs().sum(-1) == 0).any()  # some tokens dropped -> zero FFN output


def test_every_expert_receives_a_gradient_even_without_tokens():
    moe = _moe("dropless")
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0] = 10.0  # route everything to experts 0 and another one
    x = torch.ones(1, 4, 32)
    y, aux = moe(x)
    (y.sum() + aux[0]).backward()
    assert moe.w1.grad is not None and moe.w1.grad.shape == moe.w1.shape


def test_moe_backbone_layers_and_aux():
    cfg = ModelConfig(vocab_size=200, hidden_size=32, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64,
                      max_position_embeddings=64, moe=MoEConfig(enabled=True, num_experts=4, top_k=2, every_n_layers=2,
                                                                num_shared_experts=1))
    model = DebertaModel(cfg)
    flags = [layer.use_moe for layer in model.encoder.layer]
    assert flags == [False, True, False, True]
    out = model(torch.randint(5, 200, (2, 20)), torch.ones(2, 20, dtype=torch.long))
    assert len(out.aux) == 2
