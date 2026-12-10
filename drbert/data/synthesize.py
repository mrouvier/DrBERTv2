"""Rewriting of documents by an LLM: rephrasing (WRAP, Maini et al. 2024) or translation.

A hash of the text of each document decides whether it is rewritten (``fraction``), which shard
rewrites it and which style it gets, so the jobs of an array rewrite disjoint documents and a resumed
job makes the same choices. A document is cut into chunks of at most ``chunk_tokens`` tokens of the LLM
at sentence boundaries; each chunk is rewritten on its own, and the rewritten chunks that pass the
checks are joined back into one document.

output_dir:
  part-<shard>-<batch>.jsonl.gz    one line per document: {"id", "style", "text", "chunks", "kept_chunks"}
  part-<shard>-<batch>.stats.json  counters of the batch; the batch is done once this file exists
  report-<shard>.json              counters of the shard, once it is finished (with done-<shard>)
  examples-<shard>.md              rewritten chunks, kept and dropped, of the last job
  synthesize.json                  the settings of the parts: resuming with other settings is refused
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Pattern, Sequence, Tuple

from ..config import StyleConfig, SynthesizeConfig, to_dict
from ..utils import get_logger, human_count
from .dedup import glob_base
from .readers import batched, detect_format, expand_files, iter_records

log = get_logger()

SETTINGS_FILE = "synthesize.json"
REASONS = ("truncated", "too_long", "thinking", "empty", "copy", "length", "language", "format")
EXAMPLE_CHARACTERS = 3000

# A sentence ends with . ! ? or … followed by a space and a capital, a digit, a quote or a bracket.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+(?=[«\"“(\[0-9A-ZÀ-ÖØ-Þ])")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
# "Voici la traduction :", "Here is the rephrased text:", "Texte reformulé :"
_PREAMBLE = re.compile(
    r"^((voici|ci-dessous|here)\b.{0,120}\b(reformul|tradu|translat|paraphras|réécri|rewrit|rephras|questions?)\w*.{0,80}"
    r"|(texte reformulé|reformulation|traduction|translation|version reformulée))\s*:?$", re.IGNORECASE)
_CLOSING = re.compile(r"^\(?(j'espère|j’espère|n'hésitez|n’hésitez|i hope|note ?:|remarque ?:)", re.IGNORECASE)
_FENCE = re.compile(r"^```\w*$")
_HEADING = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_LETTERS = re.compile(r"[^\W\d_]+")
# function words: unambiguous between French and English
_FRENCH = frozenset("le la les l de des du d et est un une en dans pour par sur au aux à que qu qui ne pas avec "
                    "sont ont été être cette ces son sa ses mais ou où il elle ils elles nous leur leurs chez entre "
                    "sans selon lors après avant".split())
_ENGLISH = frozenset("the of and to is was for with that are by this be were from at which these or we have has been "
                     "their it its after before between without among".split())


# =============================================================================
# Selection
# =============================================================================


def _hash(text: str, seed: int, purpose: bytes) -> int:
    digest = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=8,
                             key=seed.to_bytes(8, "little", signed=True), person=purpose).digest()
    return int.from_bytes(digest, "little")


def assign(text: str, cfg: SynthesizeConfig, num_shards: int) -> Optional[Tuple[int, str]]:
    """(shard, style) of a document, or None when it is not rewritten."""
    if _hash(text, cfg.seed, b"fraction") / 2.0 ** 64 >= cfg.fraction:
        return None
    styles = list(cfg.styles)
    return _hash(text, 0, b"shard") % num_shards, styles[_hash(text, cfg.seed, b"style") % len(styles)]


def _documents(cfg: SynthesizeConfig, files: Sequence[str], names: Sequence[str]) -> Iterator[Tuple[str, str]]:
    for path, name in zip(files, names):
        for index, (text, record) in enumerate(iter_records(path, cfg.corpus)):
            if len(text) < cfg.corpus.min_chars:
                continue
            doc_id = f"{name}:{index}"
            if cfg.id_field:
                value = json.loads(record).get(cfg.id_field)
                if value is not None:
                    doc_id = str(value)
            yield doc_id, text


def selected_documents(cfg: SynthesizeConfig, files: Sequence[str], names: Sequence[str], shard_index: int,
                       num_shards: int, counts: Counter) -> Iterator[Tuple[str, str, str]]:
    """(id, text, style) of the documents the shard rewrites, in corpus order."""
    for doc_id, text in _documents(cfg, files, names):
        counts["documents"] += 1
        assigned = assign(text, cfg, num_shards)
        if assigned is None or assigned[0] != shard_index:
            continue
        counts["selected"] += 1
        if len(text.split()) < cfg.min_words:
            counts["too_short"] += 1
            continue
        yield doc_id, text, assigned[1]


# =============================================================================
# Chunks, prompts and checks
# =============================================================================


def split_sentences(text: str) -> List[Tuple[str, str]]:
    """Sentences of a document, each with the separator before it: a space, or a newline between paragraphs."""
    units: List[Tuple[str, str]] = []
    for paragraph in text.split("\n"):
        for k, sentence in enumerate(_SENTENCE_BREAK.split(paragraph.strip())):
            sentence = sentence.strip()
            if sentence:
                units.append((sentence, "\n" if k == 0 and units else " "))
    return units


def chunk_document(text: str, count_tokens: Callable[[List[str]], List[int]], max_tokens: int) -> List[str]:
    """Consecutive sentences grouped into chunks of at most max_tokens tokens. A longer sentence is cut
    between words; a last chunk under a quarter of max_tokens joins the one before it."""
    units = split_sentences(text)
    if not units:
        return []
    pieces = []
    for (unit, separator), size in zip(units, count_tokens([unit for unit, _ in units])):
        if size <= max_tokens:
            pieces.append((unit, separator, size))
            continue
        words = unit.split()
        step = math.ceil(len(words) / math.ceil(size / max_tokens))
        for k in range(0, len(words), step):
            part = words[k:k + step]
            pieces.append((" ".join(part), separator if k == 0 else " ", math.ceil(size * len(part) / len(words))))
    chunks: List[list] = []
    sizes: List[int] = []
    for unit, separator, size in pieces:
        if chunks and sizes[-1] + size <= max_tokens:
            chunks[-1].append((unit, separator))
            sizes[-1] += size
        else:
            chunks.append([(unit, separator)])
            sizes.append(size)
    if len(chunks) > 1 and sizes[-1] < max_tokens // 4:
        chunks[-2].extend(chunks.pop())
    return ["".join((separator if i else "") + unit for i, (unit, separator) in enumerate(chunk)) for chunk in chunks]


def messages(cfg: SynthesizeConfig, style: StyleConfig, chunk: str) -> List[dict]:
    conversation = [{"role": "system", "content": cfg.system_prompt}] if cfg.system_prompt else []
    conversation.append({"role": "user", "content": f"{style.prompt.strip()}\n\n{chunk}"})
    return conversation


def clean_output(text: str) -> str:
    """Without reasoning block, Markdown emphasis and headings, code fences, a first line that introduces
    the answer ("Voici la traduction :") and closing remarks ("J'espère que…")."""
    text = _HEADING.sub("", _THINK.sub("", text).replace("**", ""))
    lines = [line.rstrip() for line in text.strip().split("\n")]
    while lines and (not lines[0].strip() or _FENCE.match(lines[0].strip())):
        lines.pop(0)
    if lines and _PREAMBLE.match(lines[0].strip()):
        lines.pop(0)
    while lines and (not lines[-1].strip() or _FENCE.match(lines[-1].strip()) or _CLOSING.match(lines[-1].strip())):
        lines.pop()
    text = "\n".join(lines).strip()
    for left, right in (("«", "»"), ('"', '"'), ("“", "”")):
        if len(text) > 2 and text.startswith(left) and text.endswith(right) and text.count(left) == 1:
            text = text[1:-1].strip()
    return text


def looks_french(text: str) -> bool:
    words = _LETTERS.findall(text.lower())
    if len(words) < 10:  # too short to tell
        return True
    french = sum(word in _FRENCH for word in words)
    english = sum(word in _ENGLISH for word in words)
    return french >= 0.08 * len(words) and french > 2 * english


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def check_output(chunk: str, generated: str, truncated: bool, style: StyleConfig, required: Sequence[Pattern],
                 check_french: bool) -> Tuple[str, Optional[str]]:
    """(cleaned output, None) when the output is kept, else (cleaned output, reason)."""
    if truncated:
        return generated, "truncated"
    text = clean_output(generated)
    if "<think>" in text or "</think>" in text:
        return text, "thinking"
    if not text:
        return text, "empty"
    if _normalized(text) == _normalized(chunk):
        return text, "copy"
    if not style.length_ratio[0] <= len(text) / max(len(chunk), 1) <= style.length_ratio[1]:
        return text, "length"
    if check_french and not looks_french(text):
        return text, "language"
    if any(pattern.search(text) is None for pattern in required):
        return text, "format"
    return text, None


class Examples:
    """The first rewritten chunks of a job, kept and dropped, for examples-<shard>.md."""

    def __init__(self, count: int):
        self.count = count
        self.items: Dict[bool, list] = {True: [], False: []}

    def add(self, style: str, chunk: str, output: str, reason: Optional[str]) -> None:
        items = self.items[reason is None]
        if len(items) < self.count:
            items.append((style, reason, chunk, output))

    def write(self, path: Path) -> None:
        def quote(text: str) -> str:
            text = text if len(text) <= EXAMPLE_CHARACTERS else text[:EXAMPLE_CHARACTERS] + " […]"
            return "\n".join("> " + line for line in text.split("\n"))

        lines = ["# Rewritten chunks", "", "The first chunks of the last job, kept and dropped.", ""]
        for kept, title in ((True, "Kept"), (False, "Dropped")):
            lines += [f"## {title}", ""]
            for i, (style, reason, chunk, output) in enumerate(self.items[kept], 1):
                lines += [f"### {i}. {style}" + (f", dropped: {reason}" if reason else ""), "", "Chunk:", "", quote(chunk),
                          "", "Output:", "", quote(output) if output else "(empty)", ""]
        _write_text(path, "\n".join(lines))


# =============================================================================
# Batches and files
# =============================================================================


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_part(path: Path, records: List[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def rewrite_batch(docs: List[Tuple[str, str, str]], cfg: SynthesizeConfig, backend, required: Dict[str, list],
                  examples: Examples) -> Tuple[List[dict], Counter]:
    stats: Counter = Counter(documents=len(docs))
    prompts, owners, chunks = [], [], []
    counts = [0] * len(docs)
    for d, (_, text, style) in enumerate(docs):
        for chunk in chunk_document(text, backend.count_tokens, cfg.chunk_tokens):
            counts[d] += 1
            ids = backend.prompt_ids(messages(cfg, cfg.styles[style], chunk))
            if len(ids) >= cfg.llm.max_model_len:
                stats["too_long"] += 1
                continue
            prompts.append(ids)
            owners.append(d)
            chunks.append(chunk)
    stats["chunks"] = sum(counts)
    generations = backend.generate(prompts) if prompts else []
    kept: List[List[str]] = [[] for _ in docs]
    for chunk, d, ids, generation in zip(chunks, owners, prompts, generations):
        style = docs[d][2]
        text, reason = check_output(chunk, generation.text, generation.truncated, cfg.styles[style], required[style],
                                    cfg.check_french)
        stats["prompt_tokens"] += len(ids)
        stats["output_tokens"] += generation.tokens
        stats[reason or "kept_chunks"] += 1
        if reason is None:
            kept[d].append(text)
        examples.add(style, chunk, text, reason)
    records = [{"id": doc_id, "style": style, "text": "\n".join(kept[d]), "chunks": counts[d], "kept_chunks": len(kept[d])}
               for d, (doc_id, _, style) in enumerate(docs) if kept[d]]
    stats["written_documents"] = len(records)
    stats["written_characters"] = sum(len(record["text"]) for record in records)
    return records, stats


def _settings(cfg: SynthesizeConfig, num_shards: int) -> dict:
    """What decides the content of the parts (not where they go nor how the LLM is run)."""
    settings = to_dict(cfg)
    llm = settings.pop("llm")
    for key in ("output_dir", "num_examples"):
        settings.pop(key)
    settings["llm"] = {key: llm[key] for key in ("model", "temperature", "top_p", "top_k", "max_new_tokens",
                                                 "chat_template_kwargs", "seed")}
    settings["num_shards"] = num_shards
    return json.loads(json.dumps(settings))


def _check_settings(output_dir: Path, cfg: SynthesizeConfig, num_shards: int) -> None:
    path = output_dir / SETTINGS_FILE
    settings = _settings(cfg, num_shards)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != settings:
            changed = sorted(key for key in set(saved) | set(settings) if saved.get(key) != settings.get(key))
            raise ValueError(f"{output_dir} holds parts written with other settings ({', '.join(changed)}, see "
                             f"{SETTINGS_FILE}): choose another output_dir, or go back to these settings")
        return
    _write_text(path, json.dumps(settings, indent=2, ensure_ascii=False))


def _summary(stats: Counter) -> str:
    chunks = stats["chunks"]
    dropped = ", ".join(f"{reason} {100.0 * stats[reason] / chunks:.1f} %" for reason in REASONS if stats[reason]) if chunks else ""
    kept = f"{100.0 * stats['kept_chunks'] / chunks:.1f} %" if chunks else "-"
    return f"{stats['documents']} documents, {chunks} chunks, {kept} kept" + (f" (dropped: {dropped})" if dropped else "")


def run_synthesize(cfg: SynthesizeConfig, shard_index: int = 0, num_shards: int = 1, backend=None) -> dict:
    """Rewrite the documents of one shard. ``backend`` (tests): an object with count_tokens, prompt_ids and
    generate, instead of the LLM of cfg.llm."""
    if not cfg.output_dir:
        raise ValueError("output_dir is empty")
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"shard index {shard_index} is not in [0, {num_shards})")
    files = expand_files(cfg.corpus.files)
    if not files:
        raise FileNotFoundError(f"No file matches corpus.files {cfg.corpus.files}")
    if cfg.id_field and any((cfg.corpus.format if cfg.corpus.format != "auto" else detect_format(f)) != "jsonl" for f in files):
        raise ValueError("id_field needs jsonl files")
    output_dir = Path(os.path.abspath(cfg.output_dir))
    for pattern in cfg.corpus.files:
        base = glob_base(pattern)
        if os.path.commonpath([str(output_dir), base]) == base:
            raise ValueError(f"{output_dir} is inside {base}, where corpus.files looks for the corpus: the next "
                             "runs would read the outputs with the corpus. Choose a directory outside it")
    output_dir.mkdir(parents=True, exist_ok=True)
    _check_settings(output_dir, cfg, num_shards)
    tag = f"{shard_index:05d}"
    report_path = output_dir / f"report-{tag}.json"
    if (output_dir / f"done-{tag}").exists() and report_path.exists():
        log.info("Shard %d/%d already finished (%s)", shard_index, num_shards, report_path)
        return json.loads(report_path.read_text(encoding="utf-8"))

    common = os.path.commonpath([os.path.dirname(os.path.abspath(f)) for f in files])
    names = [os.path.relpath(os.path.abspath(f), common) for f in files]
    log.info("Shard %d/%d: counting the documents to rewrite in %d files...", shard_index, num_shards, len(files))
    counts: Counter = Counter()
    total = sum(1 for _ in selected_documents(cfg, files, names, shard_index, num_shards, counts))
    num_parts = math.ceil(total / cfg.docs_per_file)
    done = {i for i in range(num_parts) if (output_dir / f"part-{tag}-{i:06d}.stats.json").exists()}
    log.info("%s documents, %s for this shard (fraction %g), %s under %d words: %s documents to rewrite in %d parts, "
             "%d already written", human_count(counts["documents"]), human_count(counts["selected"]), cfg.fraction,
             human_count(counts["too_short"]), cfg.min_words, human_count(total), num_parts, len(done))

    if len(done) < num_parts:
        backend = backend or _make_backend(cfg)
        required = {name: [re.compile(p) for p in style.required] for name, style in cfg.styles.items()}
        examples = Examples(cfg.num_examples)
        t0, parts_done = time.time(), 0
        docs = selected_documents(cfg, files, names, shard_index, num_shards, Counter())
        for part, batch in enumerate(batched(docs, cfg.docs_per_file)):
            if part in done:
                continue
            t_part = time.time()
            records, stats = rewrite_batch(batch, cfg, backend, required, examples)
            stats["seconds"] = round(time.time() - t_part, 3)
            _write_part(output_dir / f"part-{tag}-{part:06d}.jsonl.gz", records)
            _write_text(output_dir / f"part-{tag}-{part:06d}.stats.json", json.dumps(dict(stats), indent=1))
            examples.write(output_dir / f"examples-{tag}.md")
            done.add(part)
            parts_done += 1
            eta = (time.time() - t0) / parts_done * (num_parts - len(done))
            log.info("part %d/%d | %s | %s tokens generated, %.0f tokens/s | ETA %.1f h", len(done), num_parts,
                     _summary(stats), human_count(stats["output_tokens"]), stats["output_tokens"] / max(stats["seconds"], 1e-9),
                     eta / 3600)

    totals: Counter = Counter()
    for part in range(num_parts):
        totals.update(json.loads((output_dir / f"part-{tag}-{part:06d}.stats.json").read_text(encoding="utf-8")))
    report = {"shard": shard_index, "num_shards": num_shards, "documents_read": counts["documents"],
              "selected": counts["selected"], "too_short": counts["too_short"], "rewritten": total, "parts": num_parts,
              **{key: totals[key] for key in ("chunks", "kept_chunks", *REASONS, "written_documents",
                                              "written_characters", "prompt_tokens", "output_tokens")},
              "gpu_hours": round(totals["seconds"] / 3600 * cfg.llm.tensor_parallel_size, 3)}
    _write_text(report_path, json.dumps(report, indent=2))
    (output_dir / f"done-{tag}").touch()
    log.info("Shard %d/%d finished | %s | %s documents written (%s characters) | report: %s", shard_index, num_shards,
             _summary(totals), human_count(totals["written_documents"]), human_count(totals["written_characters"]),
             report_path)
    return report


def _make_backend(cfg: SynthesizeConfig):
    from .llm import make_backend

    return make_backend(cfg.llm)
