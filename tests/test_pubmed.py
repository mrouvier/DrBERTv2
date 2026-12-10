"""PubMed abstracts: English ones to translate, French ones as they are; filters, resumption, CLI."""
import gzip
import json

import pytest

from drbert.data.pubmed import convert_pubmed

LONG = " ".join(["The cohort included adult patients treated for heart failure in tertiary hospitals."] * 6)


def _article(pmid, abstract="", year="<Year>2020</Year>", language="eng", types=("Journal Article",), french="",
             vernacular=""):
    other = f'<OtherAbstract Type="Publisher" Language="fre"><AbstractText>{french}</AbstractText></OtherAbstract>' if french else ""
    kinds = "".join(f'<PublicationType UI="D0">{kind}</PublicationType>' for kind in types)
    return f"""<PubmedArticle><MedlineCitation Status="MEDLINE" Owner="NLM"><PMID Version="1">{pmid}</PMID>
  <Article PubModel="Print"><Journal><JournalIssue><PubDate>{year}</PubDate></JournalIssue><Title>Journal {pmid}</Title></Journal>
  <ArticleTitle>Title <i>of</i> {pmid}.</ArticleTitle>{f"<Abstract>{abstract}</Abstract>" if abstract else ""}
  <Language>{language}</Language><PublicationTypeList>{kinds}</PublicationTypeList>
  {f"<VernacularTitle>{vernacular}</VernacularTitle>" if vernacular else ""}</Article>{other}
</MedlineCitation><PubmedData/></PubmedArticle>"""


def _write(path, articles):
    xml = ('<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, '
           '1st January 2025//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">\n<PubmedArticleSet>'
           + "".join(articles) + "</PubmedArticleSet>")
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(xml)


@pytest.fixture
def baseline(tmp_path):
    directory = tmp_path / "baseline"
    directory.mkdir()
    structured = (f'<AbstractText Label="BACKGROUND" NlmCategory="BACKGROUND">Heart failure is <i>frequent</i>. {LONG}</AbstractText>'
                  f'<AbstractText Label="RESULTS" NlmCategory="RESULTS">Mortality was 12 % (p &lt; 0.05). ABSTRACT TRUNCATED AT 250 WORDS</AbstractText>')
    _write(directory / "pubmed26n0001.xml.gz", [
        _article(1, structured, year="<MedlineDate>1998 Dec-1999 Jan</MedlineDate>"),
        _article(2),  # no abstract
        _article(3, f"<AbstractText>{LONG}</AbstractText>", types=("Journal Article", "Retracted Publication")),
        _article(4, f"<AbstractText>{LONG}</AbstractText>", language="fre", vernacular="Maladies à prions.",
                 french="Les maladies à prions sont rares. " * 12),
    ])
    _write(directory / "pubmed26n0002.xml.gz", [
        _article(5, f"<AbstractText>{LONG}</AbstractText>", year="<Year>1985</Year>"),
        _article(6, "<AbstractText>Too short.</AbstractText>"),
        _article(7, f"<AbstractText>{LONG}</AbstractText>", language="ger"),  # the abstract is in English anyway
    ])
    return directory


def _read(directory):
    records = []
    for path in sorted(directory.glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            records += [json.loads(line) for line in f]
    return records


def test_english_abstracts(baseline, tmp_path):
    out = tmp_path / "en"
    report = convert_pubmed([str(baseline / "*.xml.gz")], out, min_year=1990, num_workers=2)
    assert {k: report[k] for k in ("articles", "kept", "no_abstract", "has_french", "retracted", "too_old", "too_short")} == \
        {"articles": 7, "kept": 2, "no_abstract": 1, "has_french": 1, "retracted": 1, "too_old": 1, "too_short": 1}
    first, other = _read(out)
    assert first["pmid"] == "1" and first["year"] == 1998 and first["journal"] == "Journal 1"
    assert first["text"].split("\n") == ["Title of 1.", f"BACKGROUND: Heart failure is frequent. {LONG}",
                                         "RESULTS: Mortality was 12 % (p < 0.05)."]
    assert other["pmid"] == "7" and other["language"] == "eng"
    again = convert_pubmed([str(baseline / "*.xml.gz")], out, min_year=1990)
    assert again["converted_now"] == 0
    with pytest.raises(ValueError, match="other settings"):
        convert_pubmed([str(baseline / "*.xml.gz")], out, language="fre")


def test_french_abstracts_cli(baseline, tmp_path):
    from drbert.pubmed import main

    out = tmp_path / "fr"
    main(["--input", str(baseline / "pubmed26n0001.xml.gz"), str(baseline / "pubmed26n0002.xml.gz"), "--output", str(out),
          "--language", "fre", "--num-workers", "1"])
    (record,) = _read(out)
    assert record["pmid"] == "4" and record["language"] == "fre"
    assert record["text"].startswith("Maladies à prions.\nLes maladies à prions sont rares.")
