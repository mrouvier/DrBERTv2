"""Latest weight averaging (LAWA, Kaddour 2022, "Stop Wasting My Time! Saving Days of ImageNet and BERT
Training with Latest Weight Averaging").

Every ``training.lawa.every`` steps the weights are saved to <output_dir>/lawa/step-<step>.pt and only
the last ``k`` snapshots are kept: like the checkpoints, they survive the end of a job. Training goes on
with the raw weights. The average of the snapshots is evaluated during training (metrics lawa_*) and
exported by ``export_hf --average lawa``; ``--average checkpoints`` averages the saved checkpoints
instead (runs trained without LAWA).
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import torch.distributed as dist

from ..utils import get_logger
from .checkpoint import complete_checkpoints, load_state
from .distributed import DistEnv

log = get_logger()

LAWA_DIR = "lawa"
SNAPSHOT_PREFIX = "step-"


def snapshot_step(path: Path) -> int:
    return int(path.name[len(SNAPSHOT_PREFIX):-len(".pt")])


def list_snapshots(run_dir) -> List[Path]:
    """The LAWA snapshots of a run, oldest first."""
    directory = Path(run_dir) / LAWA_DIR
    if not directory.is_dir():
        return []
    return sorted(directory.glob(f"{SNAPSHOT_PREFIX}*.pt"), key=snapshot_step)


def average_state_dicts(paths: Sequence[Path]) -> Dict[str, torch.Tensor]:
    """Mean of the floating-point tensors of state dicts, computed in float32 and returned in their dtype.
    Other tensors (integer buffers) are taken from the last state dict."""
    if not paths:
        raise ValueError("No weights to average")
    total: Dict[str, torch.Tensor] = {}
    dtypes = {}
    for i, path in enumerate(paths):
        state = load_state(path)
        if i == 0:
            dtypes = {key: value.dtype for key, value in state.items()}
            total = {key: value.float() if value.is_floating_point() else value for key, value in state.items()}
            continue
        if state.keys() != total.keys():
            raise ValueError(f"{path} does not hold the same tensors as {paths[0]}")
        for key, value in state.items():
            if value.is_floating_point():
                total[key] += value.float()
            else:
                total[key] = value
    return {key: (value / len(paths)).to(dtypes[key]) if dtypes[key].is_floating_point else value
            for key, value in total.items()}


def averaged_run_weights(checkpoint: Path, average: str, last: int = 0) -> Dict[str, torch.Tensor]:
    """The average of the LAWA snapshots (``average="lawa"``) or of the checkpoints (``"checkpoints"``) of
    the run of ``checkpoint``, up to its step: the ``last`` latest ones (0: all those found)."""
    checkpoint = Path(checkpoint)
    with open(checkpoint / "trainer_state.json", encoding="utf-8") as f:
        step = int(json.load(f)["step"])
    run_dir = checkpoint.parent
    if average == "lawa":
        paths = [p for p in list_snapshots(run_dir) if snapshot_step(p) <= step]
    elif average == "checkpoints":
        paths = [c / "model.pt" for c, c_step in complete_checkpoints(run_dir) if c_step <= step]
    else:
        raise ValueError(f"Unknown average '{average}' (lawa | checkpoints)")
    if last > 0:
        paths = paths[-last:]
    if not paths:
        where = run_dir / LAWA_DIR if average == "lawa" else run_dir
        raise FileNotFoundError(f"No weights to average in {where} (up to step {step})")
    names = [p.name if average == "lawa" else p.parent.name for p in paths]
    log.info("Average of %d %s: %s", len(paths), "LAWA snapshots" if average == "lawa" else "checkpoints", ", ".join(names))
    return average_state_dicts(paths)


class LawaSnapshots:
    """The snapshots of a run being trained."""

    def __init__(self, run_dir, k: int, is_main: bool):
        self.run_dir = Path(run_dir)
        self.k = k
        self.is_main = is_main

    def paths(self) -> List[Path]:
        return list_snapshots(self.run_dir)

    def save(self, step: int, model: torch.nn.Module) -> None:
        """Rank 0 saves the weights of ``step`` and deletes the snapshots beyond the last k."""
        if not self.is_main:
            return
        directory = self.run_dir / LAWA_DIR
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{SNAPSHOT_PREFIX}{step:08d}.pt"
        tmp = directory / (path.name + ".tmp")
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, tmp)
        os.replace(tmp, path)
        for old in self.paths()[: -self.k]:
            old.unlink()

    def discard_after(self, step: int) -> None:
        """The snapshots after the step a run resumes from were saved by a job that stopped before its next
        checkpoint: the resumed run saves them again."""
        if not self.is_main:
            return
        for path in self.paths():
            if snapshot_step(path) > step:
                path.unlink()


@contextmanager
def averaged_weights(model: torch.nn.Module, paths: Sequence[Path], env: DistEnv):
    """``model`` holds the average of the snapshots ``paths`` inside the block (rank 0 reads them and sends
    the result to the other ranks), and its own weights again after it."""
    backup = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}
    if env.is_main:
        model.load_state_dict(average_state_dicts(paths), strict=True)
    if env.distributed:
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)
    try:
        yield model
    finally:
        model.load_state_dict(backup, strict=True)
