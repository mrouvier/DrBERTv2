"""Muon: Newton-Schulz, which parameters it updates, CPU pre-training runs."""
import json

import pytest
import torch

from drbert.config import ConfigError, OptimizerConfig, PretrainConfig, from_dict
from drbert.objectives import build_objective
from drbert.tokenization.vocab import VocabInfo
from drbert.training.muon import Muon, orthogonalize
from drbert.training.optim import build_optimizer, uses_muon
from drbert.training.trainer import pretrain

from .conftest import pretrain_config, tiny_model


@pytest.mark.parametrize("shape", [(32, 96), (96, 32), (3, 32, 96)])
def test_orthogonalize_brings_singular_values_near_one(shape):
    matrix = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
    result = orthogonalize(matrix)
    assert result.shape == matrix.shape and result.dtype == matrix.dtype
    singular = torch.linalg.svdvals(result)
    assert singular.min() > 0.6 and singular.max() < 1.25
    if matrix.ndim == 3:  # MoE experts: each matrix on its own
        assert torch.allclose(result[1], orthogonalize(matrix[1]), atol=1e-5)
    # same directions as the matrix: U V^T of its SVD, up to the singular values
    u, _, vh = torch.linalg.svd(matrix, full_matrices=False)
    assert torch.nn.functional.cosine_similarity(result.flatten(), (u @ vh).flatten(), dim=0) > 0.98


def test_update_has_the_rms_of_adamw():
    """Liu et al. 2025: 0.2 x sqrt(max(A, B)) gives the update an RMS of about 0.2, like AdamW's."""
    weight = torch.nn.Parameter(torch.zeros(64, 256))
    optimizer = Muon([{"params": [weight], "use_muon": True}], lr=1.0, momentum=0.0)
    weight.grad = torch.randn(64, 256, generator=torch.Generator().manual_seed(0))
    optimizer.step()
    rms = weight.detach().pow(2).mean().sqrt().item()
    assert 0.15 < rms < 0.25


def test_adamw_groups_match_torch_adamw():
    torch.manual_seed(0)
    a, b = torch.nn.Parameter(torch.randn(10)), torch.nn.Parameter(torch.randn(10))
    with torch.no_grad():
        b.copy_(a)
    ours = Muon([{"params": [a], "weight_decay": 0.1}], lr=1e-2, betas=(0.9, 0.98), eps=1e-6)
    reference = torch.optim.AdamW([b], lr=1e-2, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.1)
    for _ in range(5):
        grad = torch.randn(10)
        a.grad, b.grad = grad.clone(), grad.clone()
        ours.step()
        reference.step()
    assert torch.allclose(a, b, atol=1e-6)


def test_muon_refuses_vectors():
    with pytest.raises(ValueError, match="matrices"):
        Muon([{"params": [torch.nn.Parameter(torch.zeros(4))], "use_muon": True}], lr=1e-3)


def _model(model_overrides, objective):
    vocab = VocabInfo(size=1000, pad_id=0, cls_id=1, sep_id=2, mask_id=4, unk_id=3,
                      special_ids=[0, 1, 2, 3, 4], word_start=[True] * 1000)
    cfg = from_dict(PretrainConfig, {"tokenizer": "x", "model": tiny_model(**model_overrides), "objective": objective})
    cfg.model.vocab_size = vocab.size
    return build_objective(cfg, vocab)


def test_which_parameters_muon_updates():
    model = _model({"moe": {"enabled": True, "num_experts": 4, "top_k": 1, "every_n_layers": 2}, "residual": "mhc"},
                   {"type": "mlm"})
    cfg = OptimizerConfig(name="muon")
    muon = {name for name, param in model.named_parameters() if uses_muon(name, param, cfg)}
    assert "model.backbone.encoder.layer.0.attention.self.query_proj.weight" in muon
    assert "model.backbone.encoder.layer.0.intermediate.dense.weight" in muon
    assert "model.backbone.encoder.layer.1.moe.w1" in muon  # [experts, in, out]: one Muon update per expert
    assert "model.mlm_head.dense.weight" in muon
    adamw = {name for name, _ in model.named_parameters()} - muon
    for name in ("model.backbone.embeddings.word_embeddings.weight",  # also the MLM decoder (tied)
                 "model.backbone.encoder.rel_embeddings.weight",
                 "model.backbone.encoder.layer.1.moe.router.weight",
                 "model.backbone.encoder.layer.1.moe.w1_bias",
                 "model.backbone.encoder.layer.0.attention_hc.phi",
                 "model.backbone.encoder.layer.0.attention_hc.res_bias",
                 "model.backbone.encoder.layer.0.attention_norm.weight"):
        assert name in adamw
    assert not any(uses_muon(name, param, OptimizerConfig()) for name, param in model.named_parameters())

    rtd = _model({}, {"type": "rtd", "generator": {"model": {"num_hidden_layers": 1}}})
    names = {name for name, param in rtd.named_parameters() if uses_muon(name, param, cfg)}
    assert "rtd_head.classifier.weight" not in names and "rtd_head.dense.weight" in names
    assert "generator.backbone.encoder.layer.0.attention.self.key_proj.weight" in names

    optimizer = build_optimizer(model, cfg, "cpu")
    assert isinstance(optimizer, Muon)
    by_group = [(group["use_muon"], group["weight_decay"]) for group in optimizer.param_groups]
    assert (True, 0.01) in by_group and (False, 0.0) in by_group
    assert sum(len(g["params"]) for g in optimizer.param_groups) == len(list(model.parameters()))


def test_muon_config_is_checked():
    with pytest.raises(ConfigError):
        from_dict(OptimizerConfig, {"name": "muon", "muon": {"momentum": 1.0}})
    with pytest.raises(ConfigError):
        from_dict(OptimizerConfig, {"name": "lion"})


@pytest.mark.parametrize("objective,model", [
    ({"type": "mlm", "masking": {"mask_prob": 0.3}}, {"moe": {"enabled": True, "num_experts": 4, "top_k": 2}}),
    ({"type": "rtd", "generator": {"model": {"num_hidden_layers": 1}}}, {"residual": "hc"}),
])
def test_pretraining_with_muon_learns_and_resumes(workdir, tokenizer_dir, data_prefix, objective, model):
    run_dir = workdir / "runs" / f"muon-{objective['type']}"
    cfg = pretrain_config(run_dir, tokenizer_dir, data_prefix, objective, tiny_model(**model), max_steps=30)
    cfg["optimizer"]["name"] = "muon"
    pretrain(from_dict(PretrainConfig, cfg))
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if r["split"] == "train"]
    assert train[-1]["loss"] < train[0]["loss"] and train[-1]["skipped_steps"] == 0
    cfg["training"]["max_steps"] = 40  # resumes from step 30 with the momentum buffers
    pretrain(from_dict(PretrainConfig, cfg))
    assert (run_dir / "latest").read_text().strip() == "checkpoint-00000040"
    state = torch.load(run_dir / "checkpoint-00000040" / "optimizer.pt", weights_only=True)
    assert any("momentum_buffer" in s for s in state["state"].values())
    assert any("exp_avg" in s for s in state["state"].values())
