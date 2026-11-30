"""Metric logging: stdout, metrics.jsonl, TensorBoard and (offline) Weights & Biases."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Dict, Optional

from ..config import LoggingConfig
from ..utils import get_logger

log = get_logger()


class MetricLogger:
    def __init__(self, cfg: LoggingConfig, output_dir: Path, run_name: str, config_dict: dict, is_main: bool):
        self.is_main = is_main
        self.jsonl = None
        self.tensorboard = None
        self.wandb = None
        if not is_main:
            return
        output_dir = Path(output_dir)
        if cfg.jsonl:
            self.jsonl = open(output_dir / "metrics.jsonl", "a", encoding="utf-8")
        if cfg.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tensorboard = SummaryWriter(str(output_dir / "tensorboard"))
            except ImportError:
                log.warning("tensorboard is not installed: TensorBoard logging disabled")
        if cfg.wandb:
            try:
                import wandb

                id_file = output_dir / "wandb_id.txt"
                if not id_file.exists():
                    id_file.write_text(uuid.uuid4().hex[:12])
                self.wandb = wandb.init(
                    project=cfg.wandb_project, entity=cfg.wandb_entity, name=run_name, id=id_file.read_text().strip(),
                    resume="allow", dir=str(output_dir), mode=cfg.wandb_mode, config=config_dict,
                )
            except ImportError:
                log.warning("wandb is not installed: W&B logging disabled")

    def log(self, step: int, metrics: Dict[str, float], split: str = "train") -> None:
        if not self.is_main:
            return
        if self.jsonl is not None:
            self.jsonl.write(json.dumps({"step": step, "split": split, "time": time.time(), **metrics}) + "\n")
            self.jsonl.flush()
        if self.tensorboard is not None:
            for key, value in metrics.items():
                self.tensorboard.add_scalar(f"{split}/{key}", value, step)
        if self.wandb is not None:
            self.wandb.log({f"{split}/{k}": v for k, v in metrics.items()}, step=step)

    def close(self) -> None:
        if self.jsonl is not None:
            self.jsonl.close()
        if self.tensorboard is not None:
            self.tensorboard.close()
        if self.wandb is not None:
            self.wandb.finish()


def format_metrics(metrics: Dict[str, float], order=("loss",)) -> str:
    keys = [k for k in order if k in metrics] + sorted(k for k in metrics if k not in order)
    parts = []
    for key in keys:
        value = metrics[key]
        if key == "lr":
            parts.append(f"lr {value:.3e}")
        elif abs(value) >= 1000 or (0 < abs(value) < 1e-3):
            parts.append(f"{key} {value:.3e}")
        else:
            parts.append(f"{key} {value:.4f}")
    return " | ".join(parts)
