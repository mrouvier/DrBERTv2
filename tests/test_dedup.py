import gzip
import json
import random
from pathlib import Path

import numpy as np
import pytest

from drbert.config import ConfigError, CorpusConfig, DedupConfig, load_config
from drbert.data import dedup
from drbert.data.dedup import (EXACT, KEPT, NEAR, MinHasher, detection_probability, find_duplicates, glob_base,
                               lsh_parameters, run_dedup, union, words_of)
from drbert.data.readers import iter_documents

ROOT = Path(__file__).resolve().parents[1]
VOCAB = [f"mot{i}" for i in range(5000)]


def random_doc(rng: random.Random, n: int = 200) -> str:
    return " ".join(rng.choice(VOCAB) for _ in range(n))


def substitute(text: str, *positions: int) -> str:
    words = text.split()
    for position in positions:
        words[position] = "autre"
    return " ".join(words)


def jaccard(a: str, b: str, n: int = 5) -> float:
    def shingles(text):
        words = words_of(text)
        return {tuple(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}

    sa, sb = shingles(a), shingles(b)
    return len(sa & sb) / len(sa | sb)


def test_lsh_parameters_and_detection_curve():
    bands, rows = lsh_parameters(0.7, 256)
    assert (bands, rows) == (25, 10)
    p = detection_probability([0.5, 0.7, 0.8, 0.9], bands, rows)
    assert p[0] < 0.05 and 0.4 < p[1] < 0.6 and p[2] > 0.9 and p[3] > 0.999
    assert np.all(np.diff(detection_probability(np.linspace(0, 1, 50), bands, rows)) >= 0)
    for threshold, num_perm in [(0.5, 64), (0.8, 128), (0.9, 256)]:
        b, r = lsh_parameters(threshold, num_perm)
        assert b * r <= num_perm and 0.3 < detection_probability(threshold, b, r) < 0.7


def test_minhash_estimates_the_jaccard_similarity():
    rng = random.Random(0)
    hasher = MinHasher(num_perm=256, ngram=5, bands=25, rows=10, seed=0)
    base = random_doc(rng)
    variants = [substitute(base, *rng.sample(range(200), k)) for k in (0, 2, 5, 10, 20, 40)]
    signatures, has_words = hasher.signatures([base] + variants)
    assert has_words.all() and (signatures[0] == signatures[1]).all()
    for i, text in enumerate(variants, 1):
        assert abs(np.mean(signatures[0] == signatures[i]) - jaccard(base, text)) < 0.1
    unrelated, _ = hasher.signatures([random_doc(rng)])
    assert np.mean(signatures[0] == unrelated[0]) < 0.05


def test_signatures_do_not_depend_on_the_batch(monkeypatch):
    rng = random.Random(1)
    texts = [random_doc(rng, n) for n in (0, 1, 3, 4, 5, 6, 50, 300)] + ["!!! ...", "Le patient"]
    hasher = MinHasher(num_perm=64, ngram=5, bands=8, rows=8, seed=3)
    together, has_words = hasher.signatures(texts)
    assert has_words.tolist() == [False, True, True, True, True, True, True, True, False, True]
    assert (together[0] == dedup._NO_HASH).all()
    monkeypatch.setattr(dedup, "CHUNK_ELEMENTS", 64 * 7)  # 7 shingles per chunk: documents cut between chunks
    assert (hasher.signatures(texts)[0] == together).all()
    for i, text in enumerate(texts):
        assert (hasher.signatures([text])[0][0] == together[i]).all()


def test_words_and_numbers():
    assert words_of("COVID-19 : lot 12, BRCA1 et H1N1 à 3,5 mg") == ["covid", "0", "lot", "0", "brca1", "et", "h1n1", "à", "0", "0", "mg"]
    texts = ["Le patient.", "le PATIENT", "Le patient est sorti le 12 mars", "Le patient est sorti le 3 mars"]
    signatures, _ = MinHasher(num_perm=64, ngram=5, bands=8, rows=8).signatures(texts)
    assert (signatures[0] == signatures[1]).all() and (signatures[2] == signatures[3]).all()
    raw, _ = MinHasher(num_perm=64, ngram=5, bands=8, rows=8, normalize_numbers=False).signatures(texts[2:])
    assert not (raw[0] == raw[1]).all()


def reference_roots(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    return [find(x) for x in range(n)]


def test_union_find_matches_a_reference():
    rng = np.random.default_rng(0)
    for n, m in [(1, 0), (10, 5), (200, 150), (1000, 3000)]:
        u, v = rng.integers(0, n, m), rng.integers(0, n, m)
        parent = np.arange(n)
        union(parent, u[: m // 2], v[: m // 2])  # in two calls, as band after band
        union(parent, u[m // 2:], v[m // 2:])
        roots = dedup._find(parent, np.arange(n))
        assert roots.tolist() == reference_roots(n, zip(u.tolist(), v.tolist()))  # the smallest document of each group


def test_find_duplicates():
    keys = np.array([5, 7, 5, 9, 7, 5, 11, 12], dtype=np.uint64)
    # band 0: 3 = 6, and 5 = 7 but 5 is an exact duplicate; band 1: 6 = 7
    columns = [np.array([1, 2, 3, 4, 5, 8, 4, 8], dtype=np.uint64), np.array([10, 11, 12, 13, 14, 15, 16, 16], dtype=np.uint64)]
    status, original = find_duplicates(8, keys, iter(columns), np.ones(8, dtype=bool))
    assert status.tolist() == [KEPT, KEPT, EXACT, KEPT, EXACT, EXACT, NEAR, NEAR]
    assert original.tolist() == [0, 1, 0, 3, 1, 0, 3, 3]
    has_words = np.ones(8, dtype=bool)
    has_words[7] = False  # no words: never a near duplicate
    status, original = find_duplicates(8, keys, iter(columns), has_words)
    assert status.tolist() == [KEPT, KEPT, EXACT, KEPT, EXACT, EXACT, NEAR, KEPT] and original[6] == 3
    status, original = find_duplicates(8, None, iter(columns), np.ones(8, dtype=bool))  # near only: 5 = 7 = 6 = 3
    assert status.tolist() == [KEPT, KEPT, KEPT, KEPT, KEPT, NEAR, NEAR, NEAR] and original[5] == 3


def make_corpus(root: Path) -> dict:
    """a/part.txt, b/part.txt.gz and c/part.jsonl with exact duplicates, near duplicates and a template."""
    rng = random.Random(0)
    base = [random_doc(rng) for _ in range(120)]
    template = [f"Notice : lot {i}, {i % 4 + 1} comprimés de {250 * (i % 3 + 1)} mg par jour pendant {i + 2} jours, "
                "à prendre au cours du repas avec un grand verre d'eau." for i in range(15)]
    unique = [random_doc(rng) for _ in range(3)]
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    (root / "c").mkdir()
    (root / "a" / "part.txt").write_text("\n".join(base[:60] + template[:5] + ["", "   "]) + "\n", encoding="utf-8")
    b = base[60:] + base[:5] + ["  " + base[5].replace(" ", "  ") + " "] + [substitute(t, 50, 150) for t in base[:10]] + template[5:]
    with gzip.open(root / "b" / "part.txt.gz", "wt", encoding="utf-8") as f:
        f.write("\n".join(b) + "\n")
    records = [{"id": 0, "text": base[10], "source": "c"}, {"id": 1}, {"id": 2, "text": substitute(base[11], 100)}]
    records += [{"id": 3 + i, "text": text, "source": "c"} for i, text in enumerate(unique)]
    (root / "c" / "part.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return {"kept": base[:60] + template[:1] + base[60:] + unique, "jsonl": records[3:]}


def test_dedup_corpus(tmp_path):
    expected = make_corpus(tmp_path / "corpus")
    files = [str(tmp_path / "corpus" / "**" / "*.txt*"), str(tmp_path / "corpus" / "c" / "*.jsonl")]
    report = run_dedup(DedupConfig(corpus=CorpusConfig(files=files), output_dir=str(tmp_path / "out"), num_workers=1))
    assert report["corpus"]["documents"] == 156
    assert report["exact_duplicates"]["documents"] == 7  # 5 copies, 1 with other spaces, 1 in the jsonl
    assert report["near_duplicates"]["documents"] == 25  # 10 with 2 words changed, 14 notices, 1 in the jsonl
    assert report["near_duplicates"]["groups"] == 12 and report["kept"]["documents"] == 124
    assert (report["minhash"]["bands"], report["minhash"]["rows"]) == (25, 10)
    assert {name: s["kept"] for name, s in report["sources"].items()} == {"a": 61, "b": 60, "c": 3}

    out = tmp_path / "out"
    docs = list(iter_documents(CorpusConfig(files=[str(out / "**" / "*.txt*"), str(out / "c" / "*.jsonl")])))
    assert docs == expected["kept"]
    with gzip.open(out / "b" / "part.txt.gz", "rt", encoding="utf-8") as f:
        assert f.read().splitlines() == expected["kept"][61:121]
    lines = (out / "c" / "part.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == expected["jsonl"]  # every field kept

    report_dir = tmp_path / "out_report"
    assert sorted(p.name for p in report_dir.iterdir()) == ["examples.md", "report.json"]  # minhash_tmp removed
    assert json.loads((report_dir / "report.json").read_text())["kept"]["documents"] == 124
    examples = (report_dir / "examples.md").read_text(encoding="utf-8")
    assert "14 removed, kept: a/part.txt, document 61" in examples and "> Notice : lot 0" in examples
    assert "copy removed of a/part.txt, document 1" in examples

    # the same corpus with 2 processes
    run_dedup(DedupConfig(corpus=CorpusConfig(files=files), output_dir=str(tmp_path / "out2"), num_workers=2))
    for name in ("a/part.txt", "b/part.txt.gz", "c/part.jsonl"):
        first, second = (out / name).read_bytes(), (tmp_path / "out2" / name).read_bytes()
        if name.endswith(".gz"):
            first, second = gzip.decompress(first), gzip.decompress(second)
        assert first == second, name


def test_dedup_parquet_keeps_the_other_columns(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = random.Random(2)
    docs = [random_doc(rng) for _ in range(4)]
    texts = docs + [None, docs[1], "", substitute(docs[2], 7)]
    table = pa.table({"id": list(range(8)), "text": texts, "lang": ["fr"] * 8})
    (tmp_path / "corpus").mkdir()
    pq.write_table(table, tmp_path / "corpus" / "part.parquet", row_group_size=3)
    report = run_dedup(DedupConfig(corpus=CorpusConfig(files=[str(tmp_path / "corpus" / "*.parquet")]),
                                   output_dir=str(tmp_path / "out"), num_workers=1))
    assert (report["exact_duplicates"]["documents"], report["near_duplicates"]["documents"]) == (1, 1)
    kept = pq.read_table(tmp_path / "out" / "part.parquet")
    assert kept.column_names == ["id", "text", "lang"] and kept.column("id").to_pylist() == [0, 1, 2, 3]


def test_dedup_paragraph_and_file_modes(tmp_path):
    rng = random.Random(3)
    p1, p2, p3 = (random_doc(rng, 80) for _ in range(3))

    def paragraph(text):
        words = text.split()
        return " ".join(words[:40]) + "\n" + " ".join(words[40:])

    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "p.txt").write_text("\n\n".join(paragraph(p) for p in (p1, p2)) + "\n\n\n"
                                               + "\n\n".join(paragraph(p) for p in (p1, p3)) + "\n")
    corpus = CorpusConfig(files=[str(tmp_path / "corpus" / "p.txt")], txt_mode="paragraph")
    report = run_dedup(DedupConfig(corpus=corpus, output_dir=str(tmp_path / "out"), num_workers=1))
    assert report["exact_duplicates"]["documents"] == 1
    output = CorpusConfig(files=[str(tmp_path / "out" / "p.txt")], txt_mode="paragraph")
    assert list(iter_documents(output)) == [paragraph(p) for p in (p1, p2, p3)]

    (tmp_path / "files").mkdir()
    (tmp_path / "files" / "f1.txt").write_text(p1 + "\n")
    (tmp_path / "files" / "f2.txt").write_text(p1.replace(" ", "\n") + "\n")  # the same words, other spaces
    (tmp_path / "files" / "f3.txt").write_text(p2)
    corpus = CorpusConfig(files=[str(tmp_path / "files" / "*.txt")], txt_mode="file")
    report = run_dedup(DedupConfig(corpus=corpus, output_dir=str(tmp_path / "out_files"), num_workers=1))
    assert report["exact_duplicates"]["documents"] == 1
    assert [(tmp_path / "out_files" / f).read_text() for f in ("f1.txt", "f2.txt", "f3.txt")] == [p1 + "\n", "", p2]


def test_dedup_refuses_unsafe_directories(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "x.txt").write_text("un document\n")
    corpus = CorpusConfig(files=[str(tmp_path / "corpus" / "**" / "*.txt")])
    with pytest.raises(ValueError, match="inside"):  # the next runs would read it with the corpus
        run_dedup(DedupConfig(corpus=corpus, output_dir=str(tmp_path / "corpus" / "dedup")))
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "f").write_text("x")
    with pytest.raises(ValueError, match="not an empty directory"):
        run_dedup(DedupConfig(corpus=corpus, output_dir=str(tmp_path / "full")))
    with pytest.raises(ValueError, match="separate"):
        run_dedup(DedupConfig(corpus=corpus, output_dir=str(tmp_path / "out"), report_dir=str(tmp_path / "out" / "r")))
    assert not (tmp_path / "out").exists()
    assert glob_base("/data/corpus/**/*.txt") == glob_base("/data/corpus/part*.txt") == glob_base("/data/corpus/a.txt") == "/data/corpus"
    with pytest.raises(ConfigError):
        DedupConfig(exact=False, near=False)
    with pytest.raises(ConfigError):
        DedupConfig(threshold=1.0)


def test_dedup_command_and_shipped_config(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRATCH", "/scratch")
    config = ROOT / "configs" / "dedup" / "corpus.yaml"
    cfg = load_config(DedupConfig, config)
    assert cfg.corpus.files == ["/scratch/drbertv2/corpus/**/*.txt"] and cfg.output_dir == "/scratch/drbertv2/corpus_dedup"
    from drbert.dedup import main

    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "x.txt").write_text("un document\nun  document\nun autre document\n")
    main(["--config", str(config), f"corpus.files=['{tmp_path}/corpus/*.txt']", f"output_dir={tmp_path}/out", "num_workers=1"])
    assert (tmp_path / "out" / "x.txt").read_text() == "un document\nun autre document\n"
    assert json.loads((tmp_path / "out_report" / "report.json").read_text())["exact_duplicates"]["documents"] == 1


def test_a_failing_worker_stops_the_run(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "a.jsonl").write_text('{"text": "un document"}\n')
    (tmp_path / "corpus" / "b.jsonl").write_text('{"text": "un autre document"}\n{"text": \n')  # malformed line
    corpus = CorpusConfig(files=[str(tmp_path / "corpus" / "*.jsonl")])
    with pytest.raises(json.JSONDecodeError):
        run_dedup(DedupConfig(corpus=corpus, output_dir=str(tmp_path / "out"), num_workers=2))
    assert not (tmp_path / "out_report").exists()  # nothing left: the run can be started again as it is
