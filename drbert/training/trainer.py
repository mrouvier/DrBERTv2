"""Distributed pre-training loop (DDP, bf16, gradient accumulation, auto-resume)."""
from __future__ import annotations

import inspect
import math
import os
import signal
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from ..config import PretrainConfig, save_config, to_dict
from ..data.dataset import DistributedBatchSampler, EvalBatchSampler, PackedDataset
from ..objectives import build_objective
from ..tokenization.vocab import VocabInfo
from ..utils import get_logger, human_count
from .checkpoint import CheckpointManager, load_state, resolve_checkpoint_dir
from .distributed import DistEnv, all_reduce_mean, any_rank_true, barrier, cleanup, init_distributed
from .lawa import LawaSnapshots, averaged_weights
from .logger import MetricLogger, format_metrics
from .optim import build_optimizer, build_scheduler

log = get_logger()


class StopRequest:
    """Set when SLURM announces the end of the allocation (``#SBATCH --signal=USR1@...``) or on SIGTERM."""

    def __init__(self):
        self.signum: Optional[int] = None
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            try:
                signal.signal(sig, self._handler)
            except (ValueError, OSError, AttributeError):
                pass

    def _handler(self, signum, frame):
        self.signum = signum


def resolve_vocab_size(cfg: PretrainConfig, vocab: VocabInfo) -> None:
    if cfg.model.vocab_size is None:
        multiple = max(1, cfg.model.pad_vocab_multiple)
        cfg.model.vocab_size = int(math.ceil(vocab.size / multiple) * multiple)
    elif cfg.model.vocab_size < vocab.size:
        raise ValueError(f"model.vocab_size={cfg.model.vocab_size} < tokenizer size {vocab.size}")
    if cfg.model.pad_token_id != vocab.pad_id:
        log.warning("model.pad_token_id=%d differs from the tokenizer pad id %d: using the tokenizer's",
                    cfg.model.pad_token_id, vocab.pad_id)
        cfg.model.pad_token_id = vocab.pad_id


def autocast_context(precision: str, device: torch.device):
    if precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_grad_scaler(precision: str, device: torch.device):
    if precision != "fp16":
        return None
    try:
        return torch.amp.GradScaler(device.type)
    except (AttributeError, TypeError):  # older torch
        return torch.cuda.amp.GradScaler()


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def _ddp_buffer_kwargs() -> dict:
    """Our buffers are constant lookup tables (identical on every rank): no sync at each forward.
    Recent torch renamed `broadcast_buffers` to `forward_sync_buffers` (which still syncs once at
    init, harmless here)."""
    if "forward_sync_buffers" in inspect.signature(DDP.__init__).parameters:
        return {"forward_sync_buffers": False}
    return {"broadcast_buffers": False}


def _worker_init(_worker_id: int) -> None:
    # SLURM signals every process of the job step: DataLoader workers must survive the
    # SIGUSR1 that asks the main process to checkpoint before the time limit.
    try:
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    except (ValueError, OSError, AttributeError):
        pass


def build_loader(dataset, sampler, cfg: PretrainConfig, env: DistEnv, num_workers: Optional[int] = None) -> DataLoader:
    workers = cfg.data.num_workers if num_workers is None else num_workers
    kwargs = dict(batch_sampler=sampler, num_workers=workers, pin_memory=env.device.type == "cuda")
    if workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=cfg.data.prefetch_factor, worker_init_fn=_worker_init)
    return DataLoader(dataset, **kwargs)


@torch.no_grad()
def evaluate(model, dataset, cfg: PretrainConfig, env: DistEnv, step: int) -> Dict[str, float]:
    sampler = EvalBatchSampler(len(dataset), cfg.training.micro_batch_size, env.world_size, env.rank, cfg.training.eval_batches)
    workers = min(2, cfg.data.num_workers)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=workers, worker_init_fn=_worker_init if workers else None)
    generator = torch.Generator(device=env.device)
    generator.manual_seed(1234 + env.rank)  # same masks at every evaluation
    model.eval()
    sums: Dict[str, torch.Tensor] = {}
    n = 0
    for input_ids in loader:
        with autocast_context(cfg.training.precision, env.device):
            out = model(input_ids.to(env.device, non_blocking=True), step=step, generator=generator)
        for key, value in [("loss", out["loss"].detach())] + list(out["metrics"].items()):
            sums[key] = sums.get(key, 0.0) + value.float()
        n += 1
    model.train()
    return all_reduce_mean({k: v / max(n, 1) for k, v in sums.items()}, env)


def pretrain(cfg: PretrainConfig) -> None:
    env = init_distributed()
    if not env.is_main:
        log.setLevel("WARNING")
    output_dir = Path(cfg.output_dir)
    if env.is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    barrier(env)
    if cfg.training.tf32 and env.device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vocab = VocabInfo.from_pretrained(cfg.tokenizer)
    resolve_vocab_size(cfg, vocab)
    tcfg = cfg.training
    if tcfg.global_batch_size % (tcfg.micro_batch_size * env.world_size) != 0:
        raise ValueError(
            f"training.global_batch_size={tcfg.global_batch_size} is not divisible by micro_batch_size "
            f"({tcfg.micro_batch_size}) x number of GPUs ({env.world_size})"
        )
    accumulation = tcfg.global_batch_size // (tcfg.micro_batch_size * env.world_size)
    if cfg.data.max_seq_length > cfg.model.max_position_embeddings:
        log.warning("data.max_seq_length (%d) > model.max_position_embeddings (%d)",
                    cfg.data.max_seq_length, cfg.model.max_position_embeddings)
    if env.is_main:
        save_config(cfg, output_dir / "config.yaml")

    # ------------------------------------------------------------------ model
    torch.manual_seed(tcfg.seed)
    model = build_objective(cfg, vocab)
    if tcfg.init_from:
        source = resolve_checkpoint_dir(tcfg.init_from)
        if source is None:
            raise FileNotFoundError(f"training.init_from={tcfg.init_from}: no checkpoint found")
        missing, unexpected = model.load_state_dict(load_state(source / "model.pt"), strict=False)
        log.info("Initialised weights from %s (missing: %d, unexpected: %d)", source, len(missing), len(unexpected))
    model.to(env.device)
    params = count_parameters(model)
    log.info(
        "Objective %s | parameters: %s total, %s trainable | %d GPU(s) x micro-batch %d x %d accumulation = %d sequences of %d tokens",
        cfg.objective.type, human_count(params["total"]), human_count(params["trainable"]), env.world_size,
        tcfg.micro_batch_size, accumulation, tcfg.global_batch_size, cfg.data.max_seq_length,
    )

    optimizer = build_optimizer(model, cfg.optimizer, env.device.type)
    scheduler = build_scheduler(optimizer, cfg.scheduler, tcfg.max_steps)
    scaler = make_grad_scaler(tcfg.precision, env.device)
    checkpoints = CheckpointManager(output_dir, tcfg.keep_last, env.is_main)
    step = 0
    resume_from = checkpoints.resolve_resume(tcfg.resume)
    if resume_from is not None:
        step = CheckpointManager.load(resume_from, model, optimizer, scheduler, scaler)
        log.info("Resumed from %s (step %d)", resume_from, step)
    if step >= tcfg.max_steps:
        log.info("Training already finished (step %d >= max_steps %d)", step, tcfg.max_steps)
        if env.is_main:
            (output_dir / "DONE").touch()
        cleanup(env)
        return

    lawa, lawa_every = None, 0
    if tcfg.lawa.enabled:
        lawa = LawaSnapshots(output_dir, tcfg.lawa.k, env.is_main)
        lawa_every = tcfg.lawa.every or tcfg.save_every
        lawa.discard_after(step)
        barrier(env)
        log.info("LAWA: weights saved every %d steps to %s, average of the last %d%s", lawa_every,
                 output_dir / "lawa", tcfg.lawa.k, " evaluated at each evaluation" if tcfg.lawa.eval else "")

    if tcfg.compile:
        for backbone in model.backbones():
            backbone.compile()
    train_model = model
    if env.distributed:
        train_model = DDP(
            model,
            device_ids=[env.device.index] if env.device.type == "cuda" else None,
            find_unused_parameters=tcfg.ddp_find_unused_parameters,
            **_ddp_buffer_kwargs(),
            bucket_cap_mb=tcfg.ddp_bucket_cap_mb,
            gradient_as_bucket_view=True,
        )

    # ------------------------------------------------------------------ data
    train_set = PackedDataset(cfg.data.train, cfg.data.max_seq_length, vocab.cls_id, vocab.sep_id,
                              cfg.data.random_offset, seed=tcfg.seed)
    valid_set = None
    if cfg.data.valid:
        valid_set = PackedDataset(cfg.data.valid, cfg.data.max_seq_length, vocab.cls_id, vocab.sep_id, random_offset=False)
    sampler = DistributedBatchSampler(len(train_set), tcfg.global_batch_size, tcfg.micro_batch_size, env.world_size,
                                      env.rank, seed=tcfg.seed, shuffle=cfg.data.shuffle, start_step=step)
    tokens_per_step = tcfg.global_batch_size * cfg.data.max_seq_length
    log.info(
        "Train data: %s tokens, %s sequences/epoch | %s tokens per step | %.2f epochs planned",
        human_count(train_set.num_tokens), human_count(len(train_set)), human_count(tokens_per_step),
        tcfg.max_steps * tcfg.global_batch_size / len(train_set),
    )
    stop = StopRequest()  # before forking DataLoader workers
    loader_iter = iter(build_loader(train_set, sampler, cfg, env))

    metric_logger = MetricLogger(cfg.logging, output_dir, cfg.run_name, to_dict(cfg), env.is_main)
    torch.manual_seed(tcfg.seed + 1000 * env.rank + step)  # masking / dropout randomness, per rank
    trainable = [p for p in model.parameters() if p.requires_grad]
    model.train()

    running: Dict[str, torch.Tensor] = {}
    running_steps = 0
    skipped = 0
    t_last = time.time()
    stopped_early = False
    while step < tcfg.max_steps:
        for micro in range(accumulation):
            input_ids = next(loader_iter).to(env.device, non_blocking=True)
            sync = nullcontext() if (not env.distributed or micro == accumulation - 1) else train_model.no_sync()
            with sync:
                with autocast_context(tcfg.precision, env.device):
                    out = train_model(input_ids, step=step)
                loss = out["loss"] / accumulation
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            for key, value in [("loss", out["loss"].detach())] + list(out["metrics"].items()):
                running[key] = running.get(key, 0.0) + value.detach().float() / accumulation

        if scaler is not None:
            scaler.unscale_(optimizer)
        if tcfg.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, tcfg.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, float("inf"))
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        elif torch.isfinite(grad_norm):
            optimizer.step()
        else:
            skipped += 1
            log.warning("Non-finite gradient norm at step %d: update skipped", step)
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        running["grad_norm"] = running.get("grad_norm", 0.0) + grad_norm.detach().float()
        running_steps += 1

        if step % tcfg.log_every == 0 or step == tcfg.max_steps:
            metrics = all_reduce_mean({k: v / running_steps for k, v in running.items()}, env)
            elapsed = time.time() - t_last
            metrics["lr"] = scheduler.get_last_lr()[0]
            metrics["tokens_per_sec"] = tokens_per_step * running_steps / max(elapsed, 1e-9)
            metrics["sec_per_step"] = elapsed / running_steps
            if env.device.type == "cuda":
                metrics["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            metrics["skipped_steps"] = float(skipped)
            log.info("step %d/%d | %s", step, tcfg.max_steps, format_metrics(metrics))
            metric_logger.log(step, metrics, "train")
            running, running_steps, t_last = {}, 0, time.time()

        if lawa is not None and (step % lawa_every == 0 or step == tcfg.max_steps):
            lawa.save(step, model)
            barrier(env)

        if valid_set is not None and tcfg.eval_every > 0 and (step % tcfg.eval_every == 0 or step == tcfg.max_steps):
            t_eval = time.time()
            metrics = evaluate(model, valid_set, cfg, env, step)
            log.info("eval step %d | %s (%.1fs)", step, format_metrics(metrics), time.time() - t_eval)
            snapshots = lawa.paths() if lawa is not None and tcfg.lawa.eval else []
            if any_rank_true(len(snapshots) >= 2, env):  # one snapshot: the average is the current weights
                t_lawa = time.time()
                with averaged_weights(model, snapshots, env):
                    averaged = evaluate(model, valid_set, cfg, env, step)  # same masks as the raw weights
                log.info("eval step %d, LAWA of %d snapshots | %s (%.1fs)", step, len(snapshots),
                         format_metrics(averaged), time.time() - t_lawa)
                metrics.update({f"lawa_{key}": value for key, value in averaged.items()})
            metric_logger.log(step, metrics, "valid")
            t_last += time.time() - t_eval

        stop_now = any_rank_true(stop.signum is not None, env)
        if step % tcfg.save_every == 0 or step == tcfg.max_steps or stop_now:
            checkpoints.save(step, model, optimizer, scheduler, scaler, cfg, model.export_info(),
                             {"world_size": env.world_size, "tokens_seen": step * tokens_per_step})
            barrier(env)
        if stop_now:
            log.info("Stop signal received: checkpoint saved at step %d, exiting (resubmit to continue)", step)
            stopped_early = True
            break

    if env.is_main and not stopped_early and step >= tcfg.max_steps:
        (output_dir / "DONE").touch()
        log.info("Training finished: %d steps", step)
    if os.environ.get("DRBERT_CHECK_SYNC") == "1" and env.distributed:
        checksum = torch.stack([p.detach().float().sum() for p in model.parameters()]).sum().reshape(1)
        gathered = [torch.zeros_like(checksum) for _ in range(env.world_size)]
        dist.all_gather(gathered, checksum)
        values = [g.item() for g in gathered]
        if max(values) - min(values) > 1e-3 * max(1.0, abs(values[0])):
            raise RuntimeError(f"Parameters differ across ranks: {values}")
        log.info("Parameters are identical on all ranks (checksum %.6f)", values[0])
    metric_logger.close()
    cleanup(env)
