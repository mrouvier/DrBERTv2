import shutil

import pytest
import yaml

from drbert.config import ConfigError, PretrainConfig, load_config

ROOT_CONFIGS = __import__("pathlib").Path(__file__).resolve().parents[1] / "configs"


def test_inheritance_overrides_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_SCRATCH", "/scratch/me")
    base = tmp_path / "base.yaml"
    base.write_text("output_dir: $MY_SCRATCH/run\nmodel:\n  hidden_size: 256\n  num_attention_heads: 4\ntraining:\n  max_steps: 10\n")
    child = tmp_path / "child.yaml"
    child.write_text("inherit: base.yaml\nmodel:\n  num_hidden_layers: 3\noptimizer:\n  lr: 1e-4\n")
    cfg = load_config(PretrainConfig, child, ["training.max_steps=20", "model.moe.enabled=true"])
    assert cfg.output_dir == "/scratch/me/run"
    assert cfg.model.hidden_size == 256 and cfg.model.num_hidden_layers == 3
    assert cfg.optimizer.lr == 1e-4  # "1e-4" (a string for PyYAML) converted to float
    assert cfg.training.max_steps == 20 and cfg.model.moe.enabled


def test_unknown_key_is_an_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("model:\n  hiden_size: 12\n")
    with pytest.raises(ConfigError, match="hiden_size"):
        load_config(PretrainConfig, path)


def test_invalid_choice(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("objective:\n  type: clm\n")
    with pytest.raises(ConfigError):
        load_config(PretrainConfig, path)


PRETRAIN_DIR = ROOT_CONFIGS / "pretrain"
# Every config that can be run: configs/pretrain and its sub-directories (debertav3/...), not the fragments
PRETRAIN_CONFIGS = sorted(
    path.relative_to(PRETRAIN_DIR).as_posix() for path in PRETRAIN_DIR.rglob("*.yaml")
    if path.relative_to(PRETRAIN_DIR).parts[0] != "fragments"
)


@pytest.mark.parametrize("name", PRETRAIN_CONFIGS)
def test_shipped_pretrain_configs_are_valid(name, monkeypatch):
    monkeypatch.setenv("SCRATCH", "/scratch")
    monkeypatch.setenv("WORK", "/work")
    cfg = load_config(PretrainConfig, ROOT_CONFIGS / "pretrain" / name)
    assert cfg.output_dir.startswith("/scratch/")
    assert cfg.training.global_batch_size % cfg.training.micro_batch_size == 0


def test_debertav3_configs_take_the_paths_of_base(tmp_path, monkeypatch):
    """debertav3/ only changes the training recipe: the tokenizer and the data are the ones that the user set in base.yaml."""
    monkeypatch.setenv("SCRATCH", "/scratch")
    monkeypatch.setenv("WORK", "/work")
    configs = tmp_path / "pretrain"
    shutil.copytree(PRETRAIN_DIR, configs)
    base = yaml.safe_load((configs / "base.yaml").read_text(encoding="utf-8"))
    base["tokenizer"] = "/my/tokenizer"
    base["data"]["train"], base["data"]["valid"] = ["/my/data/train_?????"], ["/my/data/train_?????_valid"]
    (configs / "base.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    cfg = load_config(PretrainConfig, configs / "debertav3" / "mlm.yaml")
    assert cfg.tokenizer == "/my/tokenizer"
    assert cfg.data.train == ["/my/data/train_?????"] and cfg.data.valid == ["/my/data/train_?????_valid"]
    assert (cfg.optimizer.lr, cfg.optimizer.betas, cfg.scheduler.type, cfg.scheduler.min_lr_ratio) == (6e-4, [0.9, 0.98], "linear", 0.0)
    assert (cfg.training.max_steps, cfg.training.global_batch_size, cfg.objective.masking.mask_prob) == (500000, 8192, 0.15)
    assert cfg.model.max_position_embeddings == 512 and cfg.output_dir == "/scratch/drbertv2/runs/debertav3-base-mlm"
