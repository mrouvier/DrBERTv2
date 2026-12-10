"""Extract PubMed abstracts from baseline files (XML) into jsonl: the English ones, input of the translation
(drbert.synthesize), or with --language fre the French abstracts that PubMed already holds.

    python -m drbert.pubmed --input "$SCRATCH/drbertv2/pubmed/baseline/*.xml.gz" \
        --output $SCRATCH/drbertv2/pubmed/abstracts_en [--min-year 2000] [--min-words 50]
    python -m drbert.pubmed --language fre --input "..." --output $SCRATCH/drbertv2/pubmed/abstracts_fr

One <name>.jsonl.gz per input file: {"pmid", "year", "journal", "title", "text", "words", "language"},
where text is the title followed by one line per section of the abstract. Files already converted are
skipped. The citations that have a French abstract are left out of the English extraction.
"""
from __future__ import annotations

import argparse

from .data.pubmed import convert_pubmed


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, nargs="+", help="PubMed XML files (.xml or .xml.gz), glob patterns allowed")
    parser.add_argument("--output", required=True, help="directory of the jsonl.gz files")
    parser.add_argument("--language", default="eng", choices=["eng", "fre"],
                        help="eng: the English abstracts (to translate) | fre: the French abstracts of PubMed")
    parser.add_argument("--min-year", type=int, default=None, help="keep the articles published this year or later")
    parser.add_argument("--min-words", type=int, default=50, help="keep the abstracts of at least this many words")
    parser.add_argument("--num-workers", type=int, default=0, help="processes (0: the CPUs available to the job)")
    args = parser.parse_args(argv)
    convert_pubmed(args.input, args.output, args.language, args.min_year, args.min_words, args.num_workers)


if __name__ == "__main__":
    main()
