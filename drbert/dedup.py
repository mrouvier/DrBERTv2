"""Remove the exact and near duplicates (MinHash) of a raw corpus, before the tokenizer and the preprocessing.

    python -m drbert.dedup --config configs/dedup/corpus.yaml [key=value ...]

Writes the corpus without its duplicates to output_dir (same relative paths and formats), and
report.json / examples.md to report_dir (default: <output_dir>_report).
"""
from __future__ import annotations

import argparse

from .config import DedupConfig, load_config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file")
    parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. output_dir=/path/corpus_dedup threshold=0.8")
    args = parser.parse_args(argv)
    cfg = load_config(DedupConfig, args.config, args.overrides)
    from .data.dedup import run_dedup

    run_dedup(cfg)


if __name__ == "__main__":
    main()
