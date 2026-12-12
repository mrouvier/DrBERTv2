"""Masking strategies pmi / difference / domain_pmi: n-gram counting, scores, tables, masker, training runs."""
import collections
import itertools
import json
import math
import random

import numpy as np
import pytest
import torch

from drbert.config import ConfigError, CorpusConfig, MaskingConfig, PreprocessConfig, PretrainConfig, from_dict
from drbert.data.dataset import TokenSource
from drbert.data.masking import Masker
from drbert.data.masking_vocab import (DEFAULT_WEIGHT, MaskingTable, TABLE_FORMAT, build_masking_vocabulary,
                                       percentile_ranks, pmi_statistics)
from drbert.data.ngrams import (NgramCounts, NgramHasher, blank_token_ids, boundary_table, count_ngrams,
                                word_start_table)
from drbert.tokenization.vocab import VocabInfo, load_tokenizer

from .conftest import pretrain_config

GENERAL_SENTENCES = [
    "Le match de football a lieu ce soir au stade.", "La ville organise un marché le samedi matin.",
    "Le patient attend le bus depuis une heure.", "Les élèves de la classe partent en voyage.",
    "Le gouvernement présente un nouveau projet de loi.", "Il fait beau aujourd'hui sur la côte.",
    "La tension monte entre les deux équipes.", "On prescrit du repos et de la patience.",
]
SMALL = {"min_frequency": 3, "vocabulary_size": 2000}


@pytest.fixture(scope="module")
def vocab(tokenizer_dir):
    return VocabInfo.from_pretrained(str(tokenizer_dir))


@pytest.fixture(scope="module")
def tokenizer(tokenizer_dir):
    return load_tokenizer(tokenizer_dir)


@pytest.fixture(scope="module")
def hasher(vocab, tokenizer):
    return NgramHasher(boundary_table(vocab, vocab.size, blank_token_ids(tokenizer)), word_start_table(vocab, vocab.size))


@pytest.fixture(scope="module")
def general_prefix(workdir, tokenizer_dir):
    from drbert.data.preprocess import run_preprocess

    rng = random.Random(0)
    path = workdir / "general" / "general.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(" ".join(rng.choice(GENERAL_SENTENCES) for _ in range(rng.randint(2, 6)))
                              for _ in range(1500)) + "\n", encoding="utf-8")
    prefix = workdir / "general_data" / "train"
    run_preprocess(PreprocessConfig(tokenizer=str(tokenizer_dir), output_prefix=str(prefix),
                                    corpus=CorpusConfig(files=[str(path)]), valid_every=0))
    return str(prefix)


def _config(workdir, tokenizer_dir, data_prefix, general_prefix, strategy, **masking) -> PretrainConfig:
    m = {"strategy": strategy, "vocabulary_path": str(workdir / "masking" / f"{strategy}.npz"),
         "domain_frequencies": str(workdir / "masking" / "counts-domain"),
         "reference_frequencies": str(workdir / "masking" / "counts-general"), "reference_data": [general_prefix],
         "pmi": dict(SMALL), "domain_pmi": dict(SMALL),
         "difference": {"min_frequency": 3, "use_semantic_anchors": False}}
    for key, value in masking.items():
        if isinstance(value, dict):
            m[key].update(value)
        else:
            m[key] = value
    cfg = pretrain_config(workdir / "unused", tokenizer_dir, data_prefix, {"type": "mlm", "masking": m})
    return from_dict(PretrainConfig, cfg)


@pytest.fixture(scope="module")
def tables(workdir, tokenizer_dir, data_prefix, general_prefix):
    """The three tables built from the toy corpus (the domain counts are shared)."""
    out = {}
    for strategy in ("pmi", "domain_pmi", "difference"):
        cfg = _config(workdir, tokenizer_dir, data_prefix, general_prefix, strategy)
        build_masking_vocabulary(cfg)
        out[strategy] = cfg
    return out


def _sequences(prefix, vocab, count=48, length=128, stride=300):
    src = TokenSource(prefix)
    ids = torch.from_numpy(np.stack([np.asarray(src.array[s:s + length], dtype=np.int64)
                                     for s in range(0, count * stride, stride)]))
    ids[:, 0], ids[:, -1] = vocab.cls_id, vocab.sep_id
    return ids


# ----------------------------------------------------------------------------- counting


def _brute_force_counts(prefix, vocab, blank, max_n):
    """Word n-grams of every document, as tuples of token-id tuples."""
    tokens = np.fromfile(prefix + ".bin", dtype=np.uint16).astype(np.int64)
    offsets = np.fromfile(prefix + ".idx", dtype=np.int64)
    boundary = boundary_table(vocab, vocab.size, blank).numpy()
    starts = word_start_table(vocab, vocab.size).numpy()
    counts = {n: collections.Counter() for n in range(1, max_n + 1)}
    for d in range(len(offsets) - 1):
        words, previous_boundary = [], True
        for t in tokens[offsets[d]:offsets[d + 1]]:
            if boundary[t] or starts[t] or previous_boundary:
                words.append([bool(boundary[t]), [int(t)]])
            else:
                words[-1][1].append(int(t))
            previous_boundary = bool(boundary[t])
        for n in range(1, max_n + 1):
            for i in range(len(words) - n + 1):
                if not any(w[0] for w in words[i:i + n]):
                    counts[n][tuple(tuple(w[1]) for w in words[i:i + n])] += 1
    return counts


def _key(hasher, words):
    ids = torch.tensor([[t for w in words for t in w]])
    return int(hasher.keys(hasher.words(ids), len(words))[len(words) - 1][0][0, 0])


def test_counts_are_exact(data_prefix, vocab, tokenizer, hasher):
    blank = blank_token_ids(tokenizer)
    assert blank, "the toy tokenizer has a \\n token"
    counts = count_ngrams([(data_prefix, 1)], vocab, blank, max_n=4, min_frequency=3, chunk_tokens=20000)
    brute = _brute_force_counts(data_prefix, vocab, blank, 4)
    for n in range(1, 5):
        assert counts.totals[n] == sum(brute[n].values())
        frequent = {g: c for g, c in brute[n].items() if c >= 3}
        level = counts.levels[n]
        assert len(level) == len(frequent)
        keys = np.array([_key(hasher, g) for g in frequent])
        index = level.lookup(keys)
        assert (index >= 0).all()  # the key of an n-gram does not depend on its context
        assert (np.asarray(level.counts)[index] == np.array(list(frequent.values()))).all()


def test_counts_save_load_and_repeat(data_prefix, vocab, tokenizer, tmp_path):
    blank = blank_token_ids(tokenizer)
    once = count_ngrams([(data_prefix, 1)], vocab, blank, max_n=2, min_frequency=2)
    twice = count_ngrams([(data_prefix, 2)], vocab, blank, max_n=2, min_frequency=4)
    assert twice.totals[2] == 2 * once.totals[2]
    once.save(str(tmp_path / "counts"))
    loaded = NgramCounts.load(str(tmp_path / "counts"))
    assert loaded.max_n == 2 and loaded.totals == once.totals
    for n in (1, 2):
        np.testing.assert_array_equal(loaded.levels[n].keys, once.levels[n].keys)
        np.testing.assert_array_equal(loaded.levels[n].counts, once.levels[n].counts)
    assert list(np.asarray(twice.levels[1].counts)) == [2 * c for c in np.asarray(once.levels[1].counts)
                                                         [once.levels[1].lookup(np.asarray(twice.levels[1].keys))]]


def test_pmi_is_the_minimum_over_segmentations(data_prefix, vocab, tokenizer, hasher):
    counts = count_ngrams([(data_prefix, 1)], vocab, blank_token_ids(tokenizer), max_n=4, min_frequency=3)
    pmi = pmi_statistics(counts, 4)
    src = TokenSource(data_prefix)
    rng = np.random.default_rng(0)
    for n in (2, 3, 4):
        level = counts.levels[n]
        for i in rng.choice(len(level), size=40, replace=False):
            offset = int(level.position[i]) & ((1 << 40) - 1)
            window = torch.from_numpy(np.asarray(src.array[offset:offset + 48], dtype=np.int64)).unsqueeze(0)
            index = hasher.words(window).index[0]
            words = [tuple(window[0][index == j].tolist()) for j in range(n)]
            assert _key(hasher, words) == int(level.keys[i])

            def logp(span):
                lv = counts.levels[len(span)]
                return math.log(int(lv.counts[lv.lookup(np.array([_key(hasher, span)]))[0]]) / counts.totals[len(span)])

            best = -math.inf
            for cuts in itertools.product([False, True], repeat=n - 1):
                if any(cuts):
                    bounds = [0] + [j + 1 for j, c in enumerate(cuts) if c] + [n]
                    best = max(best, sum(logp(words[a:b]) for a, b in zip(bounds, bounds[1:])))
            assert pmi[n][i] == pytest.approx(logp(words) - best, abs=1e-9)


def test_percentile_ranks_share_ties():
    np.testing.assert_allclose(percentile_ranks(np.array([3.0, 1.0, 2.0, 2.0, 5.0])), [0.8, 0.2, 0.5, 0.5, 1.0])
    assert len(percentile_ranks(np.zeros(0))) == 0


# ----------------------------------------------------------------------------- tables


def test_tables_are_built_and_listed(tables, workdir):
    pmi = MaskingTable.load(tables["pmi"].objective.masking.vocabulary_path)
    assert pmi.meta["format"] == TABLE_FORMAT and pmi.meta["strategy"] == "pmi"
    assert set(pmi.lengths.tolist()) <= {2, 3, 4, 5} and (pmi.weights == 1).all()
    assert (np.diff(pmi.keys) > 0).all()
    listing = (workdir / "masking" / "pmi.tsv").read_text(encoding="utf-8").splitlines()
    assert listing[0] == "rank\tn\tcount\tpmi\ttext" and len(listing) == len(pmi.keys) + 1
    texts = [line.split("\t")[-1] for line in listing[1:]]
    assert any(t in texts for t in ("hépatite virale", "anémie ferriprive", "fibrillation auriculaire"))

    domain_pmi = MaskingTable.load(tables["domain_pmi"].objective.masking.vocabulary_path)
    assert 1 in domain_pmi.lengths and (domain_pmi.lengths > 1).any()
    assert ((domain_pmi.weights > 0) & (domain_pmi.weights <= 1)).all()
    words = domain_pmi.weights[domain_pmi.lengths == 1]
    assert words.max() <= 0.75 + 1e-6 and words.min() >= 0.25  # PMI rank of a word: 0.5

    difference = MaskingTable.load(tables["difference"].objective.masking.vocabulary_path)
    assert set(difference.lengths.tolist()) == {1}
    reference = NgramCounts.load(str(workdir / "masking" / "counts-general"))
    domain = NgramCounts.load(str(workdir / "masking" / "counts-domain"))
    assert reference.meta["restricted_to"] == domain.meta["id"] and domain.max_n == 5


def test_existing_counts_are_reused(tables, workdir, tokenizer_dir, data_prefix, general_prefix):
    meta = workdir / "masking" / "counts-domain" / "meta.json"
    before = json.loads(meta.read_text())["id"]
    cfg = _config(workdir, tokenizer_dir, data_prefix, general_prefix, "pmi",
                  vocabulary_path=str(workdir / "masking" / "pmi_small.npz"), pmi={"vocabulary_size": 10})
    build_masking_vocabulary(cfg)
    assert json.loads(meta.read_text())["id"] == before
    assert len(MaskingTable.load(str(workdir / "masking" / "pmi_small.npz")).keys) == 10
    too_long = _config(workdir, tokenizer_dir, data_prefix, general_prefix, "pmi", pmi={"max_ngram": 6})
    with pytest.raises(ConfigError, match="delete the directory"):
        build_masking_vocabulary(too_long)


def test_word_frequency_file_as_reference(tables, workdir, tokenizer_dir, data_prefix, general_prefix):
    path = workdir / "masking" / "general_freq.tsv"
    path.write_text("le\t5000\nde\t8000\npatient\t30\ntraitement\t40\nl'admission\t2\n", encoding="utf-8")
    for strategy in ("difference", "domain_pmi"):
        cfg = _config(workdir, tokenizer_dir, data_prefix, general_prefix, strategy, reference_frequencies=str(path),
                      vocabulary_path=str(workdir / "masking" / f"{strategy}_freq.npz"))
        build_masking_vocabulary(cfg)
        table = MaskingTable.load(cfg.objective.masking.vocabulary_path)
        assert len(table.keys) > 0 and np.isfinite(table.weights).all()
    (workdir / "masking" / "general.json").write_text(json.dumps({"le": 5000, "de": 8000}), encoding="utf-8")
    cfg = _config(workdir, tokenizer_dir, data_prefix, general_prefix, "difference",
                  reference_frequencies=str(workdir / "masking" / "general.json"),
                  vocabulary_path=str(workdir / "masking" / "difference_json.npz"))
    build_masking_vocabulary(cfg)


def test_table_must_match_the_config(tables, vocab):
    pmi = tables["pmi"].objective.masking
    Masker(pmi, vocab, 1024)
    changed = from_dict(MaskingConfig, dict(_masking_dict(pmi), pmi=dict(SMALL, vocabulary_size=5)))
    with pytest.raises(ConfigError, match="vocabulary_size"):
        Masker(changed, vocab, 1024)
    wrong = from_dict(MaskingConfig, dict(_masking_dict(pmi), strategy="domain_pmi"))
    with pytest.raises(ConfigError, match="built for masking.strategy=pmi"):
        Masker(wrong, vocab, 1024)
    other_tokenizer = VocabInfo(**dict(vocab.__dict__, fingerprint="0" * 16))
    with pytest.raises(ConfigError, match="another tokenizer"):
        Masker(pmi, other_tokenizer, 1024)
    # random_ratio is read at training time only: no rebuild
    domain_pmi = tables["domain_pmi"].objective.masking
    Masker(from_dict(MaskingConfig, dict(_masking_dict(domain_pmi), domain_pmi=dict(SMALL, random_ratio=0.0))), vocab, 1024)


def _masking_dict(m: MaskingConfig) -> dict:
    import dataclasses

    return dataclasses.asdict(m)


def test_config_validation():
    with pytest.raises(ConfigError, match="needs masking.vocabulary_path"):
        MaskingConfig(strategy="pmi")
    with pytest.raises(ConfigError, match="embedding_model"):
        MaskingConfig(strategy="difference", vocabulary_path="x.npz")
    with pytest.raises(ConfigError, match="choose among"):
        MaskingConfig(strategy="random")
    with pytest.raises(ConfigError, match="random_ratio"):
        from_dict(MaskingConfig, {"strategy": "domain_pmi", "vocabulary_path": "x", "domain_pmi": {"random_ratio": 1.5}})
    with pytest.raises(ConfigError, match="min_ngram"):
        from_dict(MaskingConfig, {"pmi": {"min_ngram": 1}})
    params = from_dict(MaskingConfig, {"strategy": "difference", "vocabulary_path": "x",
                                       "difference": {"use_semantic_anchors": False}}).build_parameters()
    assert "random_ratio" not in params and "num_anchors" not in params


# ----------------------------------------------------------------------------- masker


@pytest.mark.parametrize("strategy,options", [("pmi", {}), ("domain_pmi", {}), ("domain_pmi", {"random_ratio": 0.0}),
                                              ("difference", {}), ("difference", {"random_ratio": 0.5})])
def test_units_are_masked_whole_within_the_budget(tables, vocab, data_prefix, strategy, options):
    m = _masking_dict(tables[strategy].objective.masking)
    m[strategy] = dict(m[strategy], **options)
    masker = Masker(from_dict(MaskingConfig, m), vocab, 1024)
    ids = _sequences(data_prefix, vocab)
    special = masker.special_lut[ids]
    rates = []
    for seed in range(20):
        unit_of_token, unit_tokens, _, selectable = masker.units(ids, torch.Generator().manual_seed(seed))
        corrupted, selected = masker(ids, torch.Generator().manual_seed(seed))
        again = masker(ids, torch.Generator().manual_seed(seed))
        assert torch.equal(corrupted, again[0]) and torch.equal(selected, again[1])
        assert not (selected & special).any()
        per_unit = torch.zeros_like(unit_tokens).scatter_add_(1, unit_of_token, selected.long())
        assert ((per_unit == 0) | (per_unit == unit_tokens)).all()  # a unit is masked whole or not at all
        masked = torch.zeros_like(unit_tokens).scatter_add_(1, unit_of_token, (selected & (corrupted == vocab.mask_id)).long())
        assert ((masked == 0) | (masked == per_unit)).all()  # [MASK] / random / unchanged chosen per unit
        assert torch.equal(corrupted[~selected], ids[~selected])
        rates.append((selected.sum(1) / (~special).sum(1)).mean().item())
    assert np.mean(rates) == pytest.approx(0.15, abs=0.004)
    if strategy != "difference":
        assert (unit_tokens[selectable] > 1).float().mean() > 0.2  # collocations are units


def _custom_table(path, hasher, vocab, entries, strategy, cfg: MaskingConfig):
    """A table of the given ([words], weight) entries, words being lists of token ids."""
    keys = [_key(hasher, words) for words, _ in entries]
    order = np.argsort(keys)
    meta = {"format": TABLE_FORMAT, "version": 1, "strategy": strategy, "parameters": cfg.build_parameters(),
            "tokenizer": {"path": vocab.path, "size": vocab.size, "fingerprint": vocab.fingerprint},
            "boundary_ids": hasher_boundary_blank(hasher, vocab), "default_weight": DEFAULT_WEIGHT}
    MaskingTable(np.array(keys, dtype=np.int64)[order], np.array([len(w) for w, _ in entries], dtype=np.int8)[order],
                 np.array([w for _, w in entries], dtype=np.float32)[order], meta).save(str(path))


def hasher_boundary_blank(hasher, vocab):
    boundary = hasher.boundary_lut.clone()
    boundary[torch.tensor(vocab.special_ids)] = False
    return boundary[: vocab.size].nonzero().squeeze(1).tolist()


def test_nested_and_overlapping_ngrams(tmp_path, tokenizer, vocab, hasher):
    """A B C D E with the entries A B C, B C (inside A B C) and C D (overlaps A B C): the units are
    [A B C] [D] [E] or [A] [B] [C D] [E], each about half of the time; B C never is."""
    word_ids = [tokenizer(w, add_special_tokens=False)["input_ids"] for w in
                ("hypertension", "artérielle", "chronique", "sévère", "aujourd")]
    a, b, c, d, e = word_ids
    cfg = MaskingConfig(strategy="pmi", vocabulary_path=str(tmp_path / "t.npz"))
    _custom_table(tmp_path / "t.npz", hasher, vocab, [([a, b, c], 1.0), ([b, c], 1.0), ([c, d], 1.0)], "pmi", cfg)
    masker = Masker(cfg, vocab, 1024)
    ids = torch.tensor([[vocab.cls_id] + a + b + c + d + e + [vocab.sep_id]] * 400)
    unit_of_token, unit_tokens, _, _ = masker.units(ids, torch.Generator().manual_seed(0))
    sizes = [tuple(row[: int(u[-1])].tolist()) for row, u in zip(unit_tokens, unit_of_token)]  # units between [CLS] and [SEP]
    first = (1, sum(map(len, (a, b, c))), len(d), len(e))
    second = (1, len(a), len(b), len(c) + len(d), len(e))
    assert set(sizes) == {first, second}
    assert 0.4 < sum(s == first for s in sizes) / len(sizes) < 0.6


def test_weighted_draw_prefers_heavy_units(tmp_path, tokenizer, vocab, hasher):
    heavy, light = (tokenizer(w, add_special_tokens=False)["input_ids"] for w in ("insuffisance", "patient"))
    cfg = from_dict(MaskingConfig, {"strategy": "difference", "vocabulary_path": str(tmp_path / "w.npz"),
                                    "difference": {"use_semantic_anchors": False, "random_ratio": 0.0}})
    _custom_table(tmp_path / "w.npz", hasher, vocab, [([heavy], 1.0), ([light], 0.05)], "difference", cfg)
    masker = Masker(cfg, vocab, 1024)
    row = [vocab.cls_id] + (heavy + light) * 20 + [vocab.sep_id]
    ids = torch.tensor([row] * 200)
    _, selected = masker(ids, torch.Generator().manual_seed(0))
    is_heavy = torch.tensor([t in heavy for t in row])
    is_light = torch.tensor([t in light for t in row])
    assert selected[:, is_heavy].float().mean() > 5 * selected[:, is_light].float().mean()
    uniform = from_dict(MaskingConfig, dict(_masking_dict(cfg), difference=dict(_masking_dict(cfg)["difference"], random_ratio=1.0)))
    _, selected = Masker(uniform, vocab, 1024)(ids, torch.Generator().manual_seed(0))
    ratio = selected[:, is_heavy].float().mean() / selected[:, is_light].float().mean()
    assert 0.8 < ratio < 1.25


def test_semantic_anchors(tables, workdir, tokenizer_dir, data_prefix, general_prefix, tokenizer, vocab):
    from transformers import BertConfig, BertModel

    torch.manual_seed(0)
    encoder = BertModel(BertConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, intermediate_size=64))
    encoder.save_pretrained(workdir / "encoder")
    tokenizer.save_pretrained(workdir / "encoder")
    cfg = _config(workdir, tokenizer_dir, data_prefix, general_prefix, "difference",
                  vocabulary_path=str(workdir / "masking" / "difference_semantic.npz"),
                  difference={"use_semantic_anchors": True, "num_anchors": 5, "embedded_words": 60,
                              "embedding_model": str(workdir / "encoder")})
    build_masking_vocabulary(cfg)
    table = MaskingTable.load(cfg.objective.masking.vocabulary_path)
    assert 60 <= len(table.keys) <= 65 and table.meta["parameters"]["num_anchors"] == 5
    rows = [line.split("\t") for line in (workdir / "masking" / "difference_semantic.tsv").read_text().splitlines()]
    header, rows = rows[0], rows[1:]
    anchors = [r for r in rows if r[header.index("anchor")] == "1"]
    assert len(anchors) == 5 and all(float(r[header.index("similarity")]) == 1.0 for r in anchors)
    assert rows[:5] == anchors  # the anchors weigh the most
    Masker(cfg.objective.masking, vocab, 1024)(_sequences(data_prefix, vocab))


# ----------------------------------------------------------------------------- training


@pytest.mark.parametrize("strategy,objective_type", [("pmi", "mlm"), ("domain_pmi", "rtd"), ("difference", "mlm")])
def test_pretrain_with_masking_strategy(tables, workdir, tokenizer_dir, data_prefix, strategy, objective_type):
    import dataclasses

    from drbert.training.trainer import pretrain

    masking = dataclasses.asdict(tables[strategy].objective.masking)
    masking["mask_prob"] = 0.15
    objective = {"type": objective_type, "masking": masking}
    if objective_type == "rtd":
        objective["generator"] = {"model": {"num_hidden_layers": 1}}
    run = workdir / "runs" / f"masking-{strategy}"
    pretrain(from_dict(PretrainConfig, pretrain_config(run, tokenizer_dir, data_prefix, objective, max_steps=30)))
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if r["split"] == "train"]
    loss = "mlm_loss" if objective_type == "mlm" else "gen_loss"
    assert train[-1][loss] < train[0][loss]
    assert any(r["split"] == "valid" for r in rows)
