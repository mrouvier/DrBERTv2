"""Build the masking table of the pmi, difference and domain_pmi strategies (objective.masking.strategy).

    python -m drbert.masking_vocab --config configs/pretrain/mlm_pmi.yaml [key=value ...]

Reads the pre-training config itself. Counts the word n-grams of the domain corpus (objective.masking.domain_data,
default data.train) into masking.domain_frequencies; for difference and domain_pmi, those of a general corpus
(masking.reference_data, preprocessed with the same tokenizer) into masking.reference_frequencies, which may
instead be a word-frequency file (.tsv: word<TAB>count, .json: {word: count}). Existing counts are reused, so
the three strategies can share them. Then writes masking.vocabulary_path (read by the training) and, next to it,
a .tsv listing of its entries.
"""
from __future__ import annotations

import argparse

from .config import PretrainConfig, load_config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="pre-training YAML file")
    parser.add_argument("overrides", nargs="*",
                        help="dotted overrides, e.g. objective.masking.max_tokens=2000000000")
    args = parser.parse_args(argv)
    cfg = load_config(PretrainConfig, args.config, args.overrides)
    from .data.masking_vocab import build_masking_vocabulary

    build_masking_vocabulary(cfg)


if __name__ == "__main__":
    main()
