"""End-to-end CPU runs of every objective (tiny models)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from drbert.config import PretrainConfig, from_dict
from drbert.training.trainer import pretrain

from .conftest import ROOT, pretrain_config, tiny_model


def _run(cfg_dict) -> Path:
    pretrain(from_dict(PretrainConfig, cfg_dict))
    return Path(cfg_dict["output_dir"])


def _train_logs(run_dir: Path):
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "valid"]


@pytest.fixture(scope="module")
def mlm_run(workdir, tokenizer_dir, data_prefix):
    objective = {"type": "mlm", "masking": {"mask_prob": 0.3}}
    return _run(pretrain_config(workdir / "runs" / "mlm", tokenizer_dir, data_prefix, objective, max_steps=40))


def test_mlm_learns_and_checkpoints(mlm_run):
    train, valid = _train_logs(mlm_run)
    assert train[-1]["mlm_loss"] < train[0]["mlm_loss"] - 0.5
    assert valid and "mlm_acc" in valid[-1]
    assert (mlm_run / "DONE").exists() and (mlm_run / "latest").read_text().strip() == "checkpoint-00000040"
    assert len(list(mlm_run.glob("checkpoint-*"))) == 2  # keep_last


def test_mlm_resume(mlm_run, workdir, tokenizer_dir, data_prefix):
    objective = {"type": "mlm", "masking": {"mask_prob": 0.3}}
    cfg = pretrain_config(mlm_run, tokenizer_dir, data_prefix, objective, max_steps=50)
    _run(cfg)
    train, _ = _train_logs(mlm_run)
    assert train[-1]["step"] == 50 and (mlm_run / "latest").read_text().strip() == "checkpoint-00000050"


def test_mlm_export_to_transformers(mlm_run, workdir):
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    from drbert.export import export_to_hf

    out = export_to_hf(mlm_run, workdir / "hf" / "mlm")
    assert json.loads((out / "tokenizer_config.json").read_text())["tokenizer_class"] == "PreTrainedTokenizerFast"
    model = AutoModelForMaskedLM.from_pretrained(out).eval()
    tok = AutoTokenizer.from_pretrained(out)
    enc = tok("Le patient présente une [MASK] artérielle.", return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    assert logits.shape[-1] == model.config.vocab_size


def test_rtd_joint_gdes(workdir, tokenizer_dir, data_prefix):
    objective = {"type": "rtd", "masking": {"mask_prob": 0.2},
                 "generator": {"mode": "joint", "model": {"num_hidden_layers": 1}, "enhanced_mask_decoder": True},
                 "rtd": {"embedding_sharing": "gdes", "head": "debertav3"}}
    run = _run(pretrain_config(workdir / "runs" / "rtd", tokenizer_dir, data_prefix, objective))
    train, valid = _train_logs(run)
    assert train[-1]["gen_loss"] < train[0]["gen_loss"]
    assert 0.0 < train[-1]["replaced_ratio"] < 0.2 and "rtd_acc" in valid[-1]
    from transformers import AutoModel

    from drbert.export import export_to_hf

    disc = export_to_hf(run, workdir / "hf" / "rtd-disc", part="discriminator")
    assert AutoModel.from_pretrained(disc).config.model_type == "deberta-v2"
    # As DrBenchmark fine-tunes it: only the head of the task is new, words given one by one
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    _, loading = AutoModelForTokenClassification.from_pretrained(disc, num_labels=3, output_loading_info=True)
    assert sorted(loading["missing_keys"]) == ["classifier.bias", "classifier.weight"] and not loading["unexpected_keys"]
    enc = AutoTokenizer.from_pretrained(disc)(["L'", "hôpital", "a", "admis", "le", "patient"], is_split_into_words=True)
    assert enc.word_ids()[0] is None and enc.word_ids()[-1] is None and set(enc.word_ids()[1:-1]) == set(range(6))
    export_to_hf(run, workdir / "hf" / "rtd-gen", part="generator")


@pytest.mark.parametrize("sharing", ["es", "none"])
def test_rtd_other_sharings(workdir, tokenizer_dir, data_prefix, sharing):
    objective = {"type": "rtd", "generator": {"model": {"num_hidden_layers": 1, "hidden_size": 32,
                                                         "num_attention_heads": 2, "intermediate_size": 64}},
                 "rtd": {"embedding_sharing": sharing, "head": "electra"}}
    model = tiny_model(embedding_size=64)
    run = _run(pretrain_config(workdir / "runs" / f"rtd-{sharing}", tokenizer_dir, data_prefix, objective, model,
                               max_steps=6, eval_every=0))
    assert (run / "DONE").exists()


def test_rtd_bwr_with_frozen_generator(mlm_run, workdir, tokenizer_dir, data_prefix):
    objective = {"type": "rtd_bwr", "masking": {"mask_prob": 0.3},
                 "generator": {"mode": "frozen", "checkpoint": str(mlm_run)},
                 "rtd": {"loss_weight": 1.0, "embedding_sharing": "gdes", "head": "modernelectra",
                         "temperature_schedule": {"t0": 1.5, "c": 0.1, "s0": 10, "t_min": 0.9}},
                 "bwr": {"loss_weight": 0.003, "chunk_size": 100}}
    run = _run(pretrain_config(workdir / "runs" / "rtd-bwr", tokenizer_dir, data_prefix, objective, model=tiny_model(num_hidden_layers=3)))
    train, valid = _train_logs(run)
    assert "bwr_loss" in train[-1] and "gen_loss" not in train[-1]
    assert train[-1]["temperature"] < 1.5
    assert train[-1]["bwr_loss"] < train[0]["bwr_loss"]
    info = json.loads((run / "latest").read_text() and (run / (run / "latest").read_text().strip() / "objective_info.json").read_text())
    assert info["embedding_sharing"] == "copy" and info["generator_mode"] == "frozen"
    # the frozen generator did not move
    gen_ckpt = torch.load(mlm_run / (mlm_run / "latest").read_text().strip() / "model.pt")
    rtd_ckpt = torch.load(run / (run / "latest").read_text().strip() / "model.pt")
    key = "backbone.encoder.layer.0.attention.self.query_proj.weight"
    assert torch.equal(gen_ckpt["model." + key], rtd_ckpt["generator." + key])


@pytest.mark.parametrize("objective_type,implementation", [("mlm", "capacity"), ("rtd_bwr", "dropless")])
def test_moe_objectives(workdir, tokenizer_dir, data_prefix, objective_type, implementation):
    objective = {"type": objective_type}
    if objective_type != "mlm":
        objective["generator"] = {"model": {"num_hidden_layers": 1, "moe": {"enabled": False}}}
    model = tiny_model(moe={"enabled": True, "num_experts": 4, "top_k": 2, "every_n_layers": 1,
                            "implementation": implementation, "num_shared_experts": 1})
    run = _run(pretrain_config(workdir / "runs" / f"moe-{objective_type}", tokenizer_dir, data_prefix, objective, model,
                               max_steps=12, eval_every=6, save_every=12))
    train, _ = _train_logs(run)
    assert "moe_balance_loss" in train[-1] and train[-1]["moe_max_load"] >= 1.0
    from drbert.export import MOE_CODE_FILES, export_to_hf, load_native_model

    assert load_native_model(run) is not None
    # Exported with the code of its classes; the export compares the outputs, also once reloaded from the directory
    out = export_to_hf(run, workdir / "hf" / f"moe-{objective_type}")
    assert all((out / name).is_file() for name in MOE_CODE_FILES)
    moe = json.loads((out / "config.json").read_text())["moe"]
    assert moe["implementation"] == "dropless" and moe["layers"] == [0, 1] and moe["num_shared_experts"] == 1

    # As DrBenchmark fine-tunes it: only the head of the task is new
    from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

    enc = AutoTokenizer.from_pretrained(out)(["Le patient présente une fièvre.", "Bilan normal."], padding=True,
                                             return_tensors="pt")
    model, loading = AutoModelForTokenClassification.from_pretrained(out, trust_remote_code=True, num_labels=3,
                                                                     output_loading_info=True)
    assert sorted(loading["missing_keys"]) == ["classifier.bias", "classifier.weight"]
    labels = torch.zeros_like(enc["input_ids"])
    model.train()  # no dropout in the tiny model: training only adds the auxiliary loss of the MoE layers
    loss = model(**enc, labels=labels).loss
    loss.backward()
    assert model.deberta.encoder.layer[0].moe.w1.grad is not None
    model.eval()
    with torch.no_grad():
        aux = model.deberta(enc["input_ids"], enc["attention_mask"]).aux_loss
        assert torch.allclose(loss.detach(), model(**enc, labels=labels).loss + aux)
    # Classes, regression and several classes per example
    for num_labels, labels in ((3, torch.tensor([0, 2])), (1, torch.tensor([0.5, 1.0])), (2, torch.tensor([[1.0, 0.0], [1.0, 1.0]]))):
        model = AutoModelForSequenceClassification.from_pretrained(out, trust_remote_code=True, num_labels=num_labels)
        output = model(**enc, labels=labels)
        assert output.logits.shape == (2, num_labels) and torch.isfinite(output.loss)
        output.loss.backward()

    # moe.freeze: the MoE layers (router, experts, shared expert) keep their weights, the rest of the model learns
    config = json.loads((out / "config.json").read_text())
    config["moe"]["freeze"] = True
    (out / "config.json").write_text(json.dumps(config))
    model = AutoModelForTokenClassification.from_pretrained(out, trust_remote_code=True, num_labels=3)
    model.train()
    model(**enc, labels=torch.zeros_like(enc["input_ids"])).loss.backward()
    layer = model.deberta.encoder.layer[0]
    assert all(not p.requires_grad and p.grad is None for p in layer.moe.parameters())
    assert layer.attention.self.query_proj.weight.grad is not None and model.classifier.weight.grad is not None


@pytest.mark.parametrize("residual", ["pre_norm", "hc", "mhc"])
def test_mlm_pre_norm_and_hyper_connections(workdir, tokenizer_dir, data_prefix, residual):
    objective = {"type": "mlm", "masking": {"mask_prob": 0.3}}
    model = tiny_model(residual=residual, hyper_connections={"rate": 4})
    run = _run(pretrain_config(workdir / "runs" / f"mlm-{residual}", tokenizer_dir, data_prefix, objective, model,
                               max_steps=40, eval_every=20, save_every=40))
    train, valid = _train_logs(run)
    assert train[-1]["mlm_loss"] < train[0]["mlm_loss"] - 0.5 and "mlm_acc" in valid[-1]
    from drbert.export import MOE_CODE_FILES, export_to_hf

    # Exported with the code of its classes; the export compares the outputs, also once reloaded from the directory
    out = export_to_hf(run, workdir / "hf" / f"mlm-{residual}")
    assert all((out / name).is_file() for name in MOE_CODE_FILES)
    config = json.loads((out / "config.json").read_text())
    assert config["residual"] == residual and config["hyper_connections"]["rate"] == 4 and config["moe"]["layers"] == []

    from transformers import AutoModelForMaskedLM, AutoModelForTokenClassification, AutoTokenizer

    enc = AutoTokenizer.from_pretrained(out)(["Le patient présente une [MASK] artérielle.", "Bilan normal."],
                                             padding=True, return_tensors="pt")
    mlm = AutoModelForMaskedLM.from_pretrained(out, trust_remote_code=True).eval()
    with torch.no_grad():
        assert mlm(**enc).logits.shape[-1] == mlm.config.vocab_size
    # As DrBenchmark fine-tunes it: only the head of the task is new, and every weight learns
    model, loading = AutoModelForTokenClassification.from_pretrained(out, trust_remote_code=True, num_labels=3,
                                                                     output_loading_info=True)
    assert sorted(loading["missing_keys"]) == ["classifier.bias", "classifier.weight"]
    assert {key.split(".")[0] for key in loading["unexpected_keys"]} <= {"mlm_head"}
    model.train()
    model(**enc, labels=torch.zeros_like(enc["input_ids"])).loss.backward()
    assert [name for name, p in model.named_parameters() if p.grad is None] == []


@pytest.mark.parametrize("ffn_type,objective_type", [("geglu", "mlm"), ("swiglu", "rtd")])
def test_gated_ffn_runs_and_exports(workdir, tokenizer_dir, data_prefix, ffn_type, objective_type):
    """GeGLU / SwiGLU (model.ffn_type), dense and MoE layers; the joint RTD generator inherits the FFN."""
    objective = {"type": objective_type, "masking": {"mask_prob": 0.3}}
    if objective_type == "rtd":
        objective["generator"] = {"model": {"num_hidden_layers": 1}}
    model = tiny_model(ffn_type=ffn_type, intermediate_size=96,
                       moe={"enabled": objective_type == "rtd", "num_experts": 4, "top_k": 2, "num_shared_experts": 1})
    run = _run(pretrain_config(workdir / "runs" / f"{objective_type}-{ffn_type}", tokenizer_dir, data_prefix, objective,
                               model, max_steps=40, eval_every=20, save_every=40))
    train, _ = _train_logs(run)
    loss = "mlm_loss" if objective_type == "mlm" else "gen_loss"
    assert train[-1][loss] < train[0][loss] - 0.3
    from drbert.export import MOE_CODE_FILES, export_to_hf

    # Exported with the code of its classes; the export compares the outputs, also once reloaded from the directory
    out = export_to_hf(run, workdir / "hf" / f"{objective_type}-{ffn_type}")
    assert all((out / name).is_file() for name in MOE_CODE_FILES)
    config = json.loads((out / "config.json").read_text())
    assert config["ffn_type"] == ffn_type and config["intermediate_size"] == 96
    assert config["moe"]["layers"] == ([1] if objective_type == "rtd" else [])
    if objective_type == "rtd":
        generator = export_to_hf(run, workdir / "hf" / f"{objective_type}-{ffn_type}-gen", part="generator")
        assert json.loads((generator / "config.json").read_text())["ffn_type"] == ffn_type

    from transformers import AutoModelForTokenClassification, AutoTokenizer

    enc = AutoTokenizer.from_pretrained(out)(["Le patient présente une fièvre.", "Bilan normal."], padding=True,
                                             return_tensors="pt")
    # As DrBenchmark fine-tunes it: only the head of the task is new, and every weight learns
    model, loading = AutoModelForTokenClassification.from_pretrained(out, trust_remote_code=True, num_labels=3,
                                                                     output_loading_info=True)
    assert sorted(loading["missing_keys"]) == ["classifier.bias", "classifier.weight"]
    layer = model.deberta.encoder.layer[0]
    assert layer.intermediate.up_proj is not None and layer.intermediate.up_proj.weight.shape == (96, 64)
    model.train()
    model(**enc, labels=torch.zeros_like(enc["input_ids"])).loss.backward()
    assert [name for name, p in model.named_parameters() if p.grad is None] == []


@pytest.mark.parametrize("mode,objective_type", [("sum", "mlm"), ("learned", "rtd")])
def test_residual_attention_runs_and_exports(workdir, tokenizer_dir, data_prefix, mode, objective_type):
    """RealFormer (model.residual_attention): MLM with the Enhanced Mask Decoder, RTD whose generator inherits it."""
    objective = {"type": objective_type, "masking": {"mask_prob": 0.3}}
    if objective_type == "mlm":
        objective["mlm"] = {"enhanced_mask_decoder": True}
    else:
        objective["generator"] = {"model": {"num_hidden_layers": 1}}
    model = tiny_model(residual_attention=mode, num_hidden_layers=3)
    run = _run(pretrain_config(workdir / "runs" / f"{objective_type}-{mode}", tokenizer_dir, data_prefix, objective,
                               model, max_steps=40, eval_every=20, save_every=40))
    train, _ = _train_logs(run)
    loss = "mlm_loss" if objective_type == "mlm" else "gen_loss"
    assert train[-1][loss] < train[0][loss] - 0.3
    from drbert.export import MOE_CODE_FILES, export_to_hf

    # Exported with the code of its classes; the export compares the outputs, also once reloaded from the directory
    out = export_to_hf(run, workdir / "hf" / f"{objective_type}-{mode}")
    assert all((out / name).is_file() for name in MOE_CODE_FILES)
    assert json.loads((out / "config.json").read_text())["residual_attention"] == mode
    if objective_type == "rtd":
        generator = export_to_hf(run, workdir / "hf" / f"{objective_type}-{mode}-gen", part="generator")
        assert json.loads((generator / "config.json").read_text())["residual_attention"] == mode

    from transformers import AutoModelForTokenClassification, AutoTokenizer

    enc = AutoTokenizer.from_pretrained(out)(["Le patient présente une fièvre.", "Bilan normal."], padding=True,
                                             return_tensors="pt")
    # As DrBenchmark fine-tunes it: only the head of the task is new, and every weight learns
    model, loading = AutoModelForTokenClassification.from_pretrained(out, trust_remote_code=True, num_labels=3,
                                                                     output_loading_info=True)
    assert sorted(loading["missing_keys"]) == ["classifier.bias", "classifier.weight"]
    alphas = [layer.attention.self.residual_alpha for layer in model.deberta.encoder.layer]
    if mode == "learned":  # the pre-trained alpha_l, not the initial 1
        assert alphas[0] is None and all(a is not None and a.item() != 1.0 for a in alphas[1:])
    else:
        assert all(a is None for a in alphas)
    model.train()
    model(**enc, labels=torch.zeros_like(enc["input_ids"])).loss.backward()
    assert [name for name, p in model.named_parameters() if p.grad is None] == []


def test_ddp_two_processes(workdir, tokenizer_dir, data_prefix):
    """torchrun with 2 CPU processes (gloo): RTD+BWR with MoE, parameters must stay synchronised."""
    objective = {"type": "rtd_bwr", "generator": {"model": {"num_hidden_layers": 1}}}
    model = tiny_model(moe={"enabled": True, "num_experts": 4, "top_k": 1, "every_n_layers": 2})
    cfg = pretrain_config(workdir / "runs" / "ddp", tokenizer_dir, data_prefix, objective, model,
                          max_steps=8, eval_every=4, save_every=8, global_batch_size=16, micro_batch_size=4)
    cfg_path = workdir / "ddp.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, DRBERT_CHECK_SYNC="1", PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
           "-m", "drbert.pretrain", "--config", str(cfg_path)]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "identical on all ranks" in result.stdout + result.stderr
    assert "2 GPU(s) x micro-batch 4 x 2 accumulation" in result.stdout + result.stderr


def test_sigusr1_checkpoints_and_resumes(workdir, tokenizer_dir, data_prefix):
    """SLURM `--signal=USR1@...` hits every process of the step (DataLoader workers included):
    the run must save a checkpoint, exit cleanly, and a resubmitted job must finish the run."""
    import signal
    import time

    objective = {"type": "mlm"}
    run_dir = workdir / "runs" / "signal"
    cfg = pretrain_config(run_dir, tokenizer_dir, data_prefix, objective, max_steps=100000, log_every=1,
                          eval_every=0, save_every=100000)
    cfg["data"]["num_workers"] = 2
    cfg_path = workdir / "signal.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "drbert.pretrain", "--config", str(cfg_path)]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    deadline = time.time() + 300
    metrics = run_dir / "metrics.jsonl"
    while time.time() < deadline and proc.poll() is None:
        if metrics.exists() and len(metrics.read_text().splitlines()) >= 3:
            break
        time.sleep(0.5)
    os.killpg(proc.pid, signal.SIGUSR1)  # like slurmstepd: the whole process group
    out, _ = proc.communicate(timeout=300)
    assert proc.returncode == 0, out[-3000:]
    assert "Stop signal received" in out
    step = int((run_dir / "latest").read_text().strip().split("-")[1])
    assert 3 <= step < 100000 and not (run_dir / "DONE").exists()
    # resubmission: resumes from the checkpoint and finishes
    result = subprocess.run(cmd + [f"training.max_steps={step + 3}"], env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert f"(step {step})" in result.stdout + result.stderr and (run_dir / "DONE").exists()
