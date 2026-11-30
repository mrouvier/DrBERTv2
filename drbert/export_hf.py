"""Export a checkpoint to the Hugging Face format (deberta-v2), with the tokenizer.

    python -m drbert.export_hf --checkpoint runs/rtd [--part discriminator|generator|model] --output hf/drbertv2-base
"""
from __future__ import annotations

import argparse

from .export import export_to_hf


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="checkpoint directory or run directory (latest checkpoint)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--part", default="auto", choices=["auto", "model", "discriminator", "generator"])
    parser.add_argument("--tokenizer", default=None, help="default: the tokenizer of the run config")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)
    export_to_hf(args.checkpoint, args.output, args.part, args.tokenizer, verify=not args.no_verify)


if __name__ == "__main__":
    main()
