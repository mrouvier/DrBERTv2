"""Rewrite documents with an LLM: rephrasing in the manner of WRAP (Maini et al. 2024), or translation
into French (e.g. PubMed abstracts, see drbert.pubmed).

    python -m drbert.synthesize --config configs/synthetic/rephrase.yaml [key=value ...]
    # one GPU per shard (SLURM job array); resubmit the same array to resume the shards that did not finish:
    sbatch --array=0-15 slurm/jz_synthesize.slurm configs/synthetic/rephrase.yaml 16

Writes part-<shard>-<batch>.jsonl.gz to output_dir (text field: text), to preprocess like the corpus.
"""
from __future__ import annotations

import argparse
import os

from .config import SynthesizeConfig, load_config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=None, help="default: $SLURM_ARRAY_TASK_ID or 0")
    parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. fraction=0.1 llm.model=/path/model")
    args = parser.parse_args(argv)
    shard = args.shard_index
    if shard is None:
        shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) if args.num_shards > 1 else 0
    cfg = load_config(SynthesizeConfig, args.config, args.overrides)
    from .data.synthesize import run_synthesize

    run_synthesize(cfg, shard_index=shard, num_shards=args.num_shards)


if __name__ == "__main__":
    main()
