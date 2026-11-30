"""Pre-train an encoder (MLM, RTD, RTD+BWR; dense or MoE).

    # 1 GPU / CPU
    python -m drbert.pretrain --config configs/pretrain/rtd.yaml [key=value ...]
    # several GPUs on one node
    torchrun --nproc_per_node=4 -m drbert.pretrain --config ...
    # SLURM (one task per GPU, e.g. Jean Zay): srun python -m drbert.pretrain --config ...
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml

from .config import PretrainConfig, load_config, to_dict


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file")
    parser.add_argument("--print-config", action="store_true", help="print the resolved config and exit")
    parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. training.max_steps=1000")
    args = parser.parse_args(argv)
    cfg = load_config(PretrainConfig, args.config, args.overrides)
    if args.print_config:
        yaml.safe_dump(to_dict(cfg), sys.stdout, sort_keys=False, allow_unicode=True)
        return
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from .training.trainer import pretrain

    pretrain(cfg)


if __name__ == "__main__":
    main()
