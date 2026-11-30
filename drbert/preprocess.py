"""Tokenize a corpus into packed binary files used by pre-training.

    python -m drbert.preprocess --config configs/preprocess/corpus.yaml [key=value ...]
    # sharded (e.g. SLURM job array): files are split round-robin between shards
    python -m drbert.preprocess --config ... --num-shards 16 --shard-index $SLURM_ARRAY_TASK_ID
"""
from __future__ import annotations

import argparse
import os

from .config import PreprocessConfig, load_config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=None, help="default: $SLURM_ARRAY_TASK_ID or 0")
    parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. output_prefix=/path/train")
    args = parser.parse_args(argv)
    cfg = load_config(PreprocessConfig, args.config, args.overrides)
    shard = args.shard_index
    if shard is None:
        shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) if args.num_shards > 1 else 0
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    from .data.preprocess import run_preprocess

    run_preprocess(cfg, shard_index=shard, num_shards=args.num_shards)


if __name__ == "__main__":
    main()
