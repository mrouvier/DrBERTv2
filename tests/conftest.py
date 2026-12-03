import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# transformers copies there the code of the exported MoE models that it loads (not in ~/.cache)
os.environ.setdefault("HF_MODULES_CACHE", tempfile.mkdtemp(prefix="drbert-hf-modules-"))

from drbert.config import CorpusConfig, PreprocessConfig, TokenizerTrainConfig  # noqa: E402
from drbert.data.toy import write_toy_corpus, write_toy_jsonl  # noqa: E402


@pytest.fixture(scope="session")
def workdir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("drbert")


@pytest.fixture(scope="session")
def corpus(workdir) -> Path:
    write_toy_corpus(workdir / "corpus" / "part1.txt", num_documents=3000, seed=0)
    write_toy_jsonl(workdir / "corpus" / "part2.jsonl", num_documents=1000, seed=1)
    return workdir / "corpus"


@pytest.fixture(scope="session")
def tokenizer_dir(workdir, corpus) -> Path:
    from drbert.tokenization.builder import train_tokenizer

    cfg = TokenizerTrainConfig(
        output_dir=str(workdir / "tokenizer"),
        vocab_size=1000,
        num_reserved_tokens=8,
        corpus=CorpusConfig(files=[str(corpus / "*")]),
    )
    return train_tokenizer(cfg)


@pytest.fixture(scope="session")
def data_prefix(workdir, corpus, tokenizer_dir) -> str:
    from drbert.data.preprocess import run_preprocess

    cfg = PreprocessConfig(
        tokenizer=str(tokenizer_dir),
        output_prefix=str(workdir / "data" / "train"),
        corpus=CorpusConfig(files=[str(corpus / "*")]),
        batch_size=500,
        valid_every=20,
    )
    run_preprocess(cfg)
    return str(workdir / "data" / "train")


def tiny_model(**overrides) -> dict:
    model = dict(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
        max_position_embeddings=64, position_buckets=16, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
    )
    model.update(overrides)
    return model


def pretrain_config(output_dir, tokenizer_dir, data_prefix, objective: dict, model: dict = None, **training):
    """Build a PretrainConfig dict for tiny CPU runs."""
    train = dict(max_steps=30, global_batch_size=16, micro_batch_size=8, precision="fp32", log_every=10,
                 eval_every=15, eval_batches=2, save_every=15, keep_last=2)
    train.update(training)
    return {
        "run_name": "test",
        "output_dir": str(output_dir),
        "tokenizer": str(tokenizer_dir),
        "data": {"train": [data_prefix], "valid": [data_prefix + "_valid"], "max_seq_length": 64, "num_workers": 0},
        "model": model or tiny_model(),
        "objective": objective,
        "optimizer": {"lr": 2e-3, "fused": False},
        "scheduler": {"type": "linear", "warmup_steps": 3},
        "training": train,
        "logging": {"tensorboard": False},
    }
