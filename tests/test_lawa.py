"""LAWA: snapshots during training, evaluation and export of their average, average of checkpoints."""
import json

import pytest
import torch

from drbert.config import ConfigError, PretrainConfig, TrainingConfig, from_dict
from drbert.export import extract_part
from drbert.training.checkpoint import load_state
from drbert.training.distributed import DistEnv
from drbert.training.lawa import average_state_dicts, averaged_weights, list_snapshots, snapshot_step
from drbert.training.trainer import pretrain

from .conftest import pretrain_config


def test_average_state_dicts(tmp_path):
    paths = []
    for i in range(3):
        state = {"w": torch.full((2, 2), float(i)), "h": torch.full((3,), float(i), dtype=torch.bfloat16),
                 "count": torch.tensor(i)}
        paths.append(tmp_path / f"{i}.pt")
        torch.save(state, paths[-1])
    average = average_state_dicts(paths)
    assert torch.equal(average["w"], torch.ones(2, 2))
    assert average["h"].dtype == torch.bfloat16 and torch.equal(average["h"], torch.ones(3, dtype=torch.bfloat16))
    assert average["count"].item() == 2  # integer buffers: the last ones
    torch.save({"other": torch.zeros(1)}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="same tensors"):
        average_state_dicts(paths + [tmp_path / "bad.pt"])


def test_averaged_weights_are_restored(tmp_path):
    model = torch.nn.Linear(3, 2)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    paths = []
    for value in (1.0, 3.0):
        paths.append(tmp_path / f"{value}.pt")
        torch.save({k: torch.full_like(v, value) for k, v in original.items()}, paths[-1])
    env = DistEnv(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"))
    with averaged_weights(model, paths, env):
        assert torch.equal(model.weight, torch.full((2, 3), 2.0))
    assert all(torch.equal(model.state_dict()[k], v) for k, v in original.items())


def test_lawa_config_is_checked():
    with pytest.raises(ConfigError):
        from_dict(TrainingConfig, {"lawa": {"enabled": True}, "save_every": 0})
    with pytest.raises(ConfigError):
        from_dict(TrainingConfig, {"lawa": {"k": 0}})


def _lawa_run(workdir, tokenizer_dir, data_prefix, max_steps):
    objective = {"type": "mlm", "masking": {"mask_prob": 0.3}}
    cfg = pretrain_config(workdir / "runs" / "lawa", tokenizer_dir, data_prefix, objective, max_steps=max_steps,
                          lawa={"enabled": True, "every": 5, "k": 3})
    pretrain(from_dict(PretrainConfig, cfg))
    return workdir / "runs" / "lawa"


def test_lawa_training_evaluation_export_and_resume(workdir, tokenizer_dir, data_prefix):
    run_dir = _lawa_run(workdir, tokenizer_dir, data_prefix, max_steps=30)
    assert [snapshot_step(p) for p in list_snapshots(run_dir)] == [20, 25, 30]
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    valid = [r for r in rows if r["split"] == "valid"]
    assert [r["step"] for r in valid] == [15, 30]
    assert all("mlm_loss" in r and "lawa_mlm_loss" in r for r in valid)

    snapshots = [load_state(p) for p in list_snapshots(run_dir)]
    assert snapshots[-1].keys() == load_state(run_dir / "checkpoint-00000030" / "model.pt").keys()
    key = "model.backbone.encoder.layer.0.attention.self.query_proj.weight"
    expected = sum(s[key] for s in snapshots) / 3
    _, _, backbone, _, _, _ = extract_part(run_dir, "auto", average="lawa")
    assert torch.allclose(backbone["encoder.layer.0.attention.self.query_proj.weight"], expected, atol=1e-6)
    _, _, backbone, _, _, _ = extract_part(run_dir, "auto", average="lawa", average_last=1)
    assert torch.equal(backbone["encoder.layer.0.attention.self.query_proj.weight"], snapshots[-1][key])
    checkpoints = [load_state(run_dir / f"checkpoint-000000{s}" / "model.pt") for s in (15, 30)]
    _, _, backbone, _, _, _ = extract_part(run_dir, "auto", average="checkpoints")
    assert torch.allclose(backbone["encoder.layer.0.attention.self.query_proj.weight"],
                          (checkpoints[0][key] + checkpoints[1][key]) / 2, atol=1e-6)

    # A job that stopped after its last checkpoint left a snapshot of step 35: the resumed run saves it again
    stale = {k: torch.zeros_like(v) for k, v in snapshots[-1].items()}
    torch.save(stale, run_dir / "lawa" / "step-00000035.pt")
    _lawa_run(workdir, tokenizer_dir, data_prefix, max_steps=40)
    assert [snapshot_step(p) for p in list_snapshots(run_dir)] == [30, 35, 40]
    assert load_state(run_dir / "lawa" / "step-00000035.pt")[key].abs().sum() > 0


def test_export_hf_average_option(workdir):
    import shutil

    from drbert.export_hf import main

    run_dir = workdir / "runs" / "lawa"
    if not run_dir.exists():
        pytest.skip("needs the run of test_lawa_training_evaluation_export_and_resume")
    main(["--checkpoint", str(run_dir), "--output", str(workdir / "hf" / "lawa"), "--average", "lawa"])
    assert (workdir / "hf" / "lawa" / "config.json").exists()
    # a run without snapshots
    copy = workdir / "runs" / "no-lawa" / "checkpoint-00000040"
    shutil.copytree(run_dir / "checkpoint-00000040", copy)
    with pytest.raises(FileNotFoundError, match="No weights to average"):
        extract_part(copy, "auto", average="lawa")
