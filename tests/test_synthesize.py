"""Rewriting by an LLM (WRAP rephrasing, translation): chunks, checks, shards, resumption, backends."""
import gzip
import json
import random
import re
from collections import Counter

import pytest

from drbert.config import ConfigError, LLMConfig, StyleConfig, SynthesizeConfig, from_dict
from drbert.data.llm import Generation, make_backend
from drbert.data.synthesize import (assign, check_output, chunk_document, clean_output, looks_french, run_synthesize,
                                    split_sentences)

FRENCH = ("Le patient de {n} ans présente une douleur thoracique depuis {d} jours. "
          "Il est hospitalisé dans le service de cardiologie pour une surveillance. "
          "Les examens montrent une élévation de la troponine et des anomalies de l'électrocardiogramme. "
          "Un traitement par aspirine est mis en place avec une bonne évolution.")
ENGLISH = "The patient was treated with the drug and the results of the study were good for all of the groups."
STYLES = {
    "wikipedia": {"prompt": "Reformule le texte suivant comme dans une encyclopédie.", "length_ratio": [0.5, 2.0]},
    "qa": {"prompt": "Transforme le texte suivant en questions et réponses.", "length_ratio": [0.5, 3.0],
           "required": [r"(?im)^\W*question\s*:", r"(?im)^\W*réponse\s*:"]},
}


def words(texts):
    return [len(text.split()) for text in texts]


class FakeBackend:
    """Rewrites a chunk by reversing its words (with a preamble to clean) or as questions and answers.
    Chunks with ANGLAIS come back in English, chunks with TRONQUÉ truncated. Fails after ``fail_after`` calls."""

    def __init__(self, fail_after=None):
        self.prompts, self.calls, self.fail_after = [], 0, fail_after

    def count_tokens(self, texts):
        return words(texts)

    def prompt_ids(self, messages):
        self.prompts.append(messages[-1]["content"])
        return [len(self.prompts) - 1]

    def generate(self, prompts):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("job killed")
        results = []
        for ids in prompts:
            instruction, chunk = self.prompts[ids[0]].split("\n\n", 1)
            if "TRONQUÉ" in chunk:
                results.append(Generation(chunk, True, 100))
            elif "ANGLAIS" in chunk:
                results.append(Generation(" ".join([ENGLISH] * 3), False, 60))
            elif "questions" in instruction:
                results.append(Generation(f"**Question :** De quoi parle le texte ?\n**Réponse :** {chunk}", False, 50))
            else:
                results.append(Generation("Voici la reformulation du texte :\n" + " ".join(reversed(chunk.split())), False, 40))
        return results


def test_split_sentences_and_chunks():
    text = "Première phrase du texte. Deuxième phrase, plus longue que la première. Dr. Martin\nNouveau paragraphe ici."
    assert split_sentences(text) == [("Première phrase du texte.", " "), ("Deuxième phrase, plus longue que la première.", " "),
                                     ("Dr.", " "), ("Martin", " "), ("Nouveau paragraphe ici.", "\n")]
    sentences = [f"Phrase numéro {i} avec quelques mots de plus." for i in range(12)]  # 8 words each
    chunks = chunk_document(" ".join(sentences[:6]) + "\n" + " ".join(sentences[6:]), words, 40)
    assert [len(chunk.split()) for chunk in chunks] == [40, 40, 16]  # 5, 5 and 2 sentences
    assert " ".join(" ".join(chunks).split()) == " ".join(" ".join(sentences).split())  # nothing lost or added
    assert chunks[1] == sentences[5] + "\n" + " ".join(sentences[6:10])  # paragraph break kept
    long = " ".join(f"mot{i}" for i in range(95)) + "."
    pieces = chunk_document(long, words, 30)
    assert [len(p.split()) for p in pieces] == [24, 24, 24, 23] and " ".join(pieces) == long
    assert chunk_document("Une phrase de cinq mots. " * 5 + "Fin.", words, 26) == ["Une phrase de cinq mots. " * 5 + "Fin."]


def test_clean_output():
    assert clean_output("<think>\nhmm\n</think>\n\nVoici la traduction du texte :\nLe texte.\n\nJ'espère que cela aide !") == "Le texte."
    assert clean_output("```\n## Titre\n**Question :** Pourquoi ?\n```") == "Titre\nQuestion : Pourquoi ?"
    assert clean_output("« Une citation. »") == "Une citation."
    assert clean_output("Voici les symptômes principaux :\n- fièvre") == "Voici les symptômes principaux :\n- fièvre"
    assert clean_output("Here is the rephrased text:\nUn texte.") == "Un texte."


def test_looks_french():
    assert looks_french(FRENCH.format(n=50, d=3))
    assert not looks_french(ENGLISH)
    assert not looks_french("Le patient. " + ENGLISH)
    assert looks_french("Trop court pour juger.")


def test_check_output():
    style = from_dict(StyleConfig, STYLES["qa"])
    required = [re.compile(p) for p in style.required]
    chunk = FRENCH.format(n=50, d=3)
    qa = f"Question : De quoi souffre le patient ?\nRéponse : {chunk}"
    assert check_output(chunk, qa, False, style, required, True) == (qa, None)
    assert check_output(chunk, qa, True, style, required, True)[1] == "truncated"
    assert check_output(chunk, chunk, False, style, required, True)[1] == "copy"
    assert check_output(chunk, "Question : Quoi ?\nRéponse : Rien.", False, style, required, True)[1] == "length"
    assert check_output(chunk, "Question : x\nRéponse : " + ENGLISH * 3, False, style, required, True)[1] == "language"
    assert check_output(chunk, "Réponse : " + chunk + " Oui.", False, style, required, True)[1] == "format"
    assert check_output(chunk, "<think>" + chunk, False, style, required, True)[1] == "thinking"


def test_selection_and_shards_are_deterministic():
    cfg = from_dict(SynthesizeConfig, {"styles": STYLES, "fraction": 0.3})
    texts = [f"document numéro {i}" for i in range(3000)]
    assigned = [assign(text, cfg, 3) for text in texts]
    chosen = [a for a in assigned if a is not None]
    assert 0.27 < len(chosen) / len(texts) < 0.33
    assert all(0.28 < n / len(chosen) < 0.39 for n in Counter(shard for shard, _ in chosen).values())
    assert 0.45 < Counter(style for _, style in chosen)["qa"] / len(chosen) < 0.55
    assert assigned == [assign(text, cfg, 3) for text in texts]
    # selection and style do not depend on the number of shards
    assert [a and a[1] for a in assigned] == [(lambda r: r and r[1])(assign(text, cfg, 5)) for text in texts]


def test_config_is_checked():
    with pytest.raises(ConfigError, match="styles"):
        from_dict(SynthesizeConfig, {})
    with pytest.raises(ConfigError, match="prompt"):
        from_dict(SynthesizeConfig, {"styles": {"a": {"prompt": " "}}})
    with pytest.raises(ConfigError, match="regular expression"):
        from_dict(SynthesizeConfig, {"styles": {"a": {"prompt": "x", "required": ["("]}}})
    with pytest.raises(ConfigError, match="fraction"):
        from_dict(SynthesizeConfig, {"styles": STYLES, "fraction": 0})
    with pytest.raises(ConfigError, match="fraction instead"):
        from_dict(SynthesizeConfig, {"styles": STYLES, "corpus": {"sample_rate": 0.5}})
    with pytest.raises(ConfigError):
        from_dict(LLMConfig, {"backend": "openai"})


def _corpus(root):
    rng = random.Random(0)
    lines = []
    for i in range(60):
        text = " ".join(FRENCH.format(n=20 + i, d=rng.randint(1, 9)) for _ in range(rng.randint(1, 3)))
        if i % 10 == 3:
            text = "Résumé ANGLAIS. " + text
        if i % 10 == 7:
            text = "Texte TRONQUÉ. " + text
        if i % 15 == 0:
            text = "Trop court."
        lines.append(text)
    (root / "a").mkdir(parents=True)
    (root / "a" / "part.txt").write_text("\n".join(lines[:40]) + "\n", encoding="utf-8")
    (root / "b").mkdir()
    with gzip.open(root / "b" / "part.jsonl.gz", "wt", encoding="utf-8") as f:
        for i, text in enumerate(lines[40:]):
            f.write(json.dumps({"text": text, "pmid": f"PM{i}"}, ensure_ascii=False) + "\n")
    return lines


def _config(root, output, **overrides):
    cfg = {"corpus": {"files": [str(root / "*" / "part.*")]}, "output_dir": str(output), "styles": STYLES,
           "fraction": 0.7, "chunk_tokens": 60, "docs_per_file": 5, "min_words": 20, "llm": {"model": "fake"}}
    cfg.update(overrides)
    return from_dict(SynthesizeConfig, cfg)


def _records(output):
    records = []
    for path in sorted(output.glob("part-*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            records += [json.loads(line) for line in f]
    return sorted(records, key=lambda r: r["id"])


def test_rewrite_corpus_with_shards_and_resumption(tmp_path):
    lines = _corpus(tmp_path / "corpus")
    single = tmp_path / "single"
    report = run_synthesize(_config(tmp_path / "corpus", single), backend=FakeBackend())
    records = _records(single)
    assert report["documents_read"] == 60 and report["too_short"] > 0
    assert report["chunks"] == report["kept_chunks"] + sum(report[r] for r in ("truncated", "language"))
    assert report["truncated"] > 0 and report["language"] > 0 and report["kept_chunks"] > report["chunks"] / 2
    assert report["written_documents"] == len(records) > 10
    assert {r["style"] for r in records} == {"wikipedia", "qa"}
    for record in records:
        assert "TRONQUÉ" not in record["text"] and "Voici" not in record["text"] and "**" not in record["text"]
        if record["style"] == "qa":
            assert record["text"].startswith("Question : De quoi parle le texte ?\nRéponse : ")
    assert any(r["id"].startswith("a/part.txt:") for r in records)
    examples = (single / "examples-00000.md").read_text(encoding="utf-8")
    assert "## Kept" in examples and "dropped: truncated" in examples

    # Two shards: the same documents, each rewritten once
    sharded = tmp_path / "sharded"
    for shard in (0, 1):
        run_synthesize(_config(tmp_path / "corpus", sharded), shard_index=shard, num_shards=2, backend=FakeBackend())
    assert _records(sharded) == records

    # A job killed after 2 parts: the next one writes only the parts that are missing
    resumed = tmp_path / "resumed"
    with pytest.raises(RuntimeError, match="killed"):
        run_synthesize(_config(tmp_path / "corpus", resumed), backend=FakeBackend(fail_after=2))
    assert len(list(resumed.glob("part-*.stats.json"))) == 2
    backend = FakeBackend()
    run_synthesize(_config(tmp_path / "corpus", resumed), backend=backend)
    assert backend.calls == report["parts"] - 2
    assert _records(resumed) == records
    assert not list(resumed.glob("*.tmp"))

    # Finished: nothing to do, the backend is not even loaded
    again = run_synthesize(_config(tmp_path / "corpus", resumed), backend=FakeBackend(fail_after=0))
    assert again == json.loads((resumed / "report-00000.json").read_text())
    with pytest.raises(ValueError, match="other settings.*fraction"):
        run_synthesize(_config(tmp_path / "corpus", resumed, fraction=0.5), backend=FakeBackend())
    with pytest.raises(ValueError, match="other settings.*num_shards"):
        run_synthesize(_config(tmp_path / "corpus", resumed), num_shards=2, backend=FakeBackend())


def test_ids_from_a_field_and_unsafe_outputs(tmp_path):
    _corpus(tmp_path / "corpus")
    jsonl = {"files": [str(tmp_path / "corpus" / "b" / "*.jsonl.gz")]}
    run_synthesize(_config(tmp_path, tmp_path / "out", corpus=jsonl, id_field="pmid"), backend=FakeBackend())
    assert all(r["id"].startswith("PM") for r in _records(tmp_path / "out"))
    with pytest.raises(ValueError, match="id_field needs jsonl"):
        run_synthesize(_config(tmp_path / "corpus", tmp_path / "out2", id_field="pmid"), backend=FakeBackend())
    with pytest.raises(ValueError, match="inside"):
        run_synthesize(_config(tmp_path / "corpus", tmp_path / "corpus" / "a" / "out"), backend=FakeBackend())


def test_make_backend_errors():
    with pytest.raises(ValueError, match="llm.model"):
        make_backend(LLMConfig())
    try:
        import vllm  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pip install vllm"):
            make_backend(LLMConfig(model="any"))


@pytest.fixture(scope="module")
def tiny_llm(tmp_path_factory, tokenizer_dir):
    """A random 1-layer Llama with the test tokenizer and a chat template."""
    import torch
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    tok.chat_template = ("{% for m in messages %}[CLS] {{ m['content'] }} [SEP] {% endfor %}"
                         "{% if add_generation_prompt %}[MASK]{% endif %}")
    tok.eos_token = "[SEP]"
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=1024,
                         bos_token_id=tok.cls_token_id, eos_token_id=tok.sep_token_id, pad_token_id=tok.pad_token_id)
    path = tmp_path_factory.mktemp("tiny_llm")
    LlamaForCausalLM(config).save_pretrained(str(path))
    tok.save_pretrained(str(path))
    return path


def test_transformers_backend_and_cli(tmp_path, tiny_llm):
    from drbert.data.llm import TransformersBackend
    from drbert.synthesize import main

    backend = TransformersBackend(LLMConfig(backend="transformers", model=str(tiny_llm), dtype="float32",
                                            max_new_tokens=6, batch_size=2, temperature=0.0))
    prompts = [backend.prompt_ids([{"role": "user", "content": text}]) for text in ("Le patient.", "Une phrase bien plus longue que la première.", "Oui.")]
    assert prompts[0][-1] == backend.tokenizer.mask_token_id  # generation prompt of the template
    results = backend.generate(prompts)
    assert [r.tokens <= 6 for r in results] == [True] * 3
    assert all(r.truncated == (r.tokens == 6) for r in results)
    assert results == backend.generate(prompts)  # greedy, padding does not change the answers

    _corpus(tmp_path / "corpus")
    out = tmp_path / "out"
    main(["--config", "configs/synthetic/rephrase.yaml", f"corpus.files=[{tmp_path / 'corpus' / 'a' / 'part.txt'}]",
          f"output_dir={out}", "fraction=0.2", "llm.backend=transformers", f"llm.model={tiny_llm}", "llm.dtype=float32",
          "llm.max_new_tokens=4"])
    report = json.loads((out / "report-00000.json").read_text())
    assert report["chunks"] > 0
    assert report["chunks"] == report["kept_chunks"] + sum(report[r] for r in ("truncated", "too_long", "thinking", "empty",
                                                                                 "copy", "length", "language", "format"))
