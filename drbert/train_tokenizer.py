"""Train a tokenizer.

    python -m drbert.train_tokenizer --config configs/tokenizer/wordpiece_32k.yaml [key=value ...]
"""
from __future__ import annotations

import argparse
import os

from .config import TokenizerTrainConfig, load_config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file")
    parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. vocab_size=50000")
    args = parser.parse_args(argv)
    cfg = load_config(TokenizerTrainConfig, args.config, args.overrides)
    if cfg.num_threads:
        os.environ["RAYON_NUM_THREADS"] = str(cfg.num_threads)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    from .tokenization.builder import train_tokenizer

    train_tokenizer(cfg)


if __name__ == "__main__":
    main()
