"""Checkpoint saving / resuming.

A checkpoint is a directory ``<output_dir>/checkpoint-<step>/`` holding
``model.pt`` (state dict of the pre-training module), ``optimizer.pt``,
``trainer_state.pt`` (scheduler, grad scaler, step), ``config.yaml`` (resolved config),
``objective_info.json`` and ``trainer_state.json``. Directories are written under a
temporary name and renamed when complete; ``<output_dir>/latest`` names the last one.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from ..config import save_config
from ..utils import get_logger

log = get_logger()

CHECKPOINT_PREFIX = "checkpoint-"


def _is_complete(path: Path) -> bool:
    return path.is_dir() and (path / "model.pt").is_file() and (path / "trainer_state.json").is_file()


def complete_checkpoints(run_dir) -> List[Tuple[Path, int]]:
    """(directory, step) of the complete checkpoints of a run, oldest first."""
    found = [(p, int(p.name[len(CHECKPOINT_PREFIX):])) for p in Path(run_dir).glob(f"{CHECKPOINT_PREFIX}*")
             if not p.name.endswith(".tmp") and _is_complete(p)]
    return sorted(found, key=lambda item: item[1])


def latest_checkpoint(run_dir: Path) -> Optional[Path]:
    run_dir = Path(run_dir)
    pointer = run_dir / "latest"
    if pointer.is_file():
        candidate = run_dir / pointer.read_text().strip()
        if _is_complete(candidate):
            return candidate
    candidates = complete_checkpoints(run_dir)
    return candidates[-1][0] if candidates else None


def resolve_checkpoint_dir(path) -> Optional[Path]:
    """A checkpoint directory, or a run directory (-> its latest checkpoint)."""
    if path is None:
        return None
    path = Path(os.path.expandvars(str(path))).expanduser()
    if _is_complete(path):
        return path
    if path.is_dir():
        return latest_checkpoint(path)
    return None


def load_state(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 1.13
        return torch.load(path, map_location="cpu")


class CheckpointManager:
    def __init__(self, output_dir, keep_last: int, is_main: bool):
        self.output_dir = Path(output_dir)
        self.keep_last = keep_last
        self.is_main = is_main

    def resolve_resume(self, resume: str) -> Optional[Path]:
        if resume in ("", "none", "None", None):
            return None
        if resume == "auto":
            return latest_checkpoint(self.output_dir) if self.output_dir.is_dir() else None
        found = resolve_checkpoint_dir(resume)
        if found is None:
            raise FileNotFoundError(f"training.resume={resume}: no checkpoint found")
        return found

    def save(self, step: int, model, optimizer, scheduler, scaler, cfg, objective_info: dict, extra: dict) -> Optional[Path]:
        if not self.is_main:
            return None
        name = f"{CHECKPOINT_PREFIX}{step:08d}"
        final = self.output_dir / name
        tmp = self.output_dir / (name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        t0 = time.time()
        torch.save(model.state_dict(), tmp / "model.pt")
        torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
        torch.save(
            {"step": step, "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict() if scaler is not None else None},
            tmp / "trainer_state.pt",
        )
        save_config(cfg, tmp / "config.yaml")
        with open(tmp / "objective_info.json", "w", encoding="utf-8") as f:
            json.dump(objective_info, f, indent=2)
        with open(tmp / "trainer_state.json", "w", encoding="utf-8") as f:
            json.dump(dict(extra, step=step, saved_at=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        pointer_tmp = self.output_dir / "latest.tmp"
        pointer_tmp.write_text(name)
        os.replace(pointer_tmp, self.output_dir / "latest")
        log.info("Saved %s (%.1fs)", final, time.time() - t0)
        self._cleanup()
        return final

    def _cleanup(self) -> None:
        if self.keep_last <= 0:
            return
        for old, _ in complete_checkpoints(self.output_dir)[: -self.keep_last]:
            shutil.rmtree(old, ignore_errors=True)

    @staticmethod
    def load(path: Path, model, optimizer=None, scheduler=None, scaler=None) -> int:
        model.load_state_dict(load_state(path / "model.pt"), strict=True)
        state = load_state(path / "trainer_state.pt")
        if optimizer is not None:
            optimizer.load_state_dict(load_state(path / "optimizer.pt"))
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        return int(state["step"])
