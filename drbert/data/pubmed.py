"""PubMed abstracts (baseline XML files) as jsonl: the English ones, to translate (drbert.synthesize), or
the French ones that PubMed already holds, to add to the corpus as they are.

The <Abstract> of a citation is always in English; abstracts in other languages are <OtherAbstract
Language="fre">, with the original title in <VernacularTitle>. In English mode, the citations that also
have a French abstract are skipped: extract it with language="fre" rather than translating its English
version.

One output file per input file, written once the input is fully read: a run that stops is resumed by
running it again. Each line: {"pmid", "year", "journal", "title", "text", "words", "language"}, where text
is the title, then one line per section of the abstract ("BACKGROUND: ...").
"""
from __future__ import annotations

import gzip
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Iterator, List, Optional

from ..utils import get_logger, human_count
from .dedup import _map, _workers
from .readers import expand_files

log = get_logger()

LANGUAGES = ("eng", "fre")
SKIP_REASONS = ("no_abstract", "has_french", "retracted", "too_old", "too_short")
MARKER_FILE = "pubmed.json"
_YEAR = re.compile(r"\b(1[89]\d\d|2\d\d\d)\b")
_TRUNCATED = re.compile(r"\s*\(?ABSTRACT TRUNCATED AT \d+ WORDS\)?\.?$", re.IGNORECASE)  # older citations


def _text(element) -> str:
    """Text of an element with its inline markup (<i>, <sup>, MathML...), whitespace normalised."""
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _sections(abstract) -> List[str]:
    sections = []
    for part in abstract.findall("AbstractText") if abstract is not None else []:
        text = _TRUNCATED.sub("", _text(part))
        if text:
            label = part.get("Label")
            sections.append(f"{label}: {text}" if label else text)
    return sections


def _year(article) -> Optional[int]:
    date = article.find("Journal/JournalIssue/PubDate")
    if date is None:
        return None
    match = _YEAR.search(date.findtext("Year") or date.findtext("MedlineDate") or "")
    return int(match.group(1)) if match else None


def parse_article(element) -> dict:
    """The fields of a <PubmedArticle> that the conversion uses."""
    citation = element.find("MedlineCitation")
    article = citation.find("Article")
    french = next((other for other in citation.findall("OtherAbstract") if other.get("Language") == "fre"), None)
    return {
        "pmid": citation.findtext("PMID"),
        "year": _year(article),
        "journal": _text(article.find("Journal/Title")),
        "title": _text(article.find("ArticleTitle")),  # in English (between brackets for other languages)
        "vernacular_title": _text(article.find("VernacularTitle")),
        "sections": _sections(article.find("Abstract")),
        "french_sections": _sections(french),
        "types": [kind.text for kind in article.findall("PublicationTypeList/PublicationType")],
    }


def iter_articles(path: str) -> Iterator[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        for _, element in ET.iterparse(f, events=("end",)):
            if element.tag == "PubmedArticle":
                yield parse_article(element)
                element.clear()


def to_record(article: dict, language: str, min_year: Optional[int], min_words: int, counts: Counter) -> Optional[dict]:
    if language == "eng":
        sections, title = article["sections"], article["title"]
    else:
        sections, title = article["french_sections"], article["vernacular_title"]
    if not sections:
        counts["no_abstract"] += 1
        return None
    if language == "eng" and article["french_sections"]:
        counts["has_french"] += 1
        return None
    if "Retracted Publication" in article["types"]:
        counts["retracted"] += 1
        return None
    if min_year is not None and (article["year"] is None or article["year"] < min_year):
        counts["too_old"] += 1
        return None
    words = sum(len(section.split()) for section in sections)
    if words < min_words:
        counts["too_short"] += 1
        return None
    text = "\n".join(([title] if title else []) + sections)
    return {"pmid": article["pmid"], "year": article["year"], "journal": article["journal"], "title": title,
            "text": text, "words": words, "language": language}


def _output_name(path: str) -> str:
    name = os.path.basename(path)
    for suffix in (".gz", ".xml"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name + ".jsonl.gz"


def _convert(task) -> dict:
    path, output, language, min_year, min_words = task
    counts: Counter = Counter()
    tmp = output + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        for article in iter_articles(path):
            counts["articles"] += 1
            record = to_record(article, language, min_year, min_words, counts)
            if record is not None:
                counts["kept"] += 1
                counts["words"] += record["words"]
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, output)
    return dict(counts)


def convert_pubmed(inputs: List[str], output_dir, language: str = "eng", min_year: Optional[int] = None,
                   min_words: int = 50, num_workers: int = 0) -> dict:
    if language not in LANGUAGES:
        raise ValueError(f"language={language!r}: choose among {list(LANGUAGES)}")
    files = expand_files(inputs)
    if not files:
        raise FileNotFoundError(f"No PubMed XML file matches {inputs}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = {"language": language, "min_year": min_year, "min_words": min_words}
    marker = output_dir / MARKER_FILE
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"{output_dir} holds abstracts extracted with other settings ({marker}): choose another directory")
    marker.write_text(json.dumps(settings), encoding="utf-8")
    outputs = [str(output_dir / _output_name(path)) for path in files]
    if len(set(outputs)) != len(outputs):
        raise ValueError("Two input files have the same name: convert them into different directories")
    tasks = [(path, out, language, min_year, min_words) for path, out in zip(files, outputs) if not os.path.exists(out)]
    log.info("%d PubMed files, %d already converted, %d to convert into %s (%s abstracts)", len(files),
             len(files) - len(tasks), len(tasks), output_dir, "English" if language == "eng" else "French")
    totals: Counter = Counter()
    t0 = time.time()
    for i, counts in enumerate(_map(_convert, tasks, _workers(num_workers)), 1):
        totals.update(counts)
        if i % 50 == 0 or i == len(tasks):
            log.info("%d/%d files | %s articles, %s abstracts kept (%s words) | %.1f min", i, len(tasks),
                     human_count(totals["articles"]), human_count(totals["kept"]), human_count(totals["words"]),
                     (time.time() - t0) / 60)
    if tasks:
        skipped = ", ".join(f"{reason} {human_count(totals[reason])}" for reason in SKIP_REASONS if totals[reason])
        log.info("Done: %s abstracts kept out of %s articles (skipped: %s)", human_count(totals["kept"]),
                 human_count(totals["articles"]), skipped or "none")
    return {"files": len(files), "converted_now": len(tasks),
            **{key: totals[key] for key in ("articles", "kept", "words", *SKIP_REASONS)}}
