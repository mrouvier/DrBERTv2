import json

import numpy as np
import pytest
import torch

from drbert.config import MaskingConfig
from drbert.data.dataset import DistributedBatchSampler, PackedDataset, permute_indices
from drbert.data.masking import Masker
from drbert.model.heads import sample_boundary_windows
from drbert.tokenization.vocab import VocabInfo


def test_tokenizer_camembertav2_like(tokenizer_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    assert [tok.pad_token_id, tok.cls_token_id, tok.sep_token_id, tok.unk_token_id, tok.mask_token_id] == [0, 1, 2, 3, 4]
    assert len(tok) <= 1000  # a tiny corpus cannot fill the whole vocabulary
    assert tok.convert_ids_to_tokens(len(tok) - 1) == "[unused7]"
    pieces = tok.tokenize("L'enfant lorsqu'il a 2024 ans\nfin")
    assert "L'" in pieces and "lorsqu'" in pieces and "\n" in pieces
    assert "20" in pieces and "24" in pieces  # numbers split in groups of two digits
    enc = tok("Le patient")
    assert enc["input_ids"][0] == tok.cls_token_id and enc["input_ids"][-1] == tok.sep_token_id
    stats = json.loads((tokenizer_dir / "drbert_tokenizer_stats.json").read_text())
    assert stats["unk_rate"] < 0.01


def test_vocab_info(tokenizer_dir):
    vocab = VocabInfo.from_pretrained(str(tokenizer_dir))
    assert vocab.mask_id == 4
    assert {0, 1, 2, 3, 4, vocab.size - 1}.issubset(set(vocab.special_ids))  # [unused7] is special
    assert len(vocab.word_start) == vocab.size


def test_tokenizer_saved_by_transformers_5(tokenizer_dir, tmp_path):
    """transformers 5 names the generic tokenizer "TokenizersBackend", which transformers 4 (DrBenchmark) does not know."""
    import dataclasses
    import shutil

    from transformers import AutoTokenizer

    from drbert.tokenization.vocab import make_portable

    assert json.loads((tokenizer_dir / "tokenizer_config.json").read_text())["tokenizer_class"] == "PreTrainedTokenizerFast"
    saved_by_v5 = tmp_path / "tokenizer"
    shutil.copytree(tokenizer_dir, saved_by_v5)
    config_file = saved_by_v5 / "tokenizer_config.json"
    config_file.write_text(json.dumps({**json.loads(config_file.read_text()), "tokenizer_class": "TokenizersBackend"}))

    def fields(vocab):
        return {k: v for k, v in dataclasses.asdict(vocab).items() if k != "path"}

    assert fields(VocabInfo.from_pretrained(str(saved_by_v5))) == fields(VocabInfo.from_pretrained(str(tokenizer_dir)))
    make_portable(saved_by_v5)
    assert json.loads(config_file.read_text())["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert AutoTokenizer.from_pretrained(saved_by_v5)("Le patient")["input_ids"] == AutoTokenizer.from_pretrained(tokenizer_dir)("Le patient")["input_ids"]


def test_missing_tokenizer_directory_is_named(tmp_path):
    """A path that does not exist is reported as such, not as a malformed name of the HuggingFace Hub."""
    missing = tmp_path / "tokenizers" / "wordpiece-32k"
    with pytest.raises(FileNotFoundError, match=f"Tokenizer directory not found: {missing}"):
        VocabInfo.from_pretrained(str(missing))


def test_preprocess_and_packed_dataset(data_prefix, tokenizer_dir):
    meta = json.loads(open(data_prefix + ".json").read())
    assert meta["dtype"] == "uint16" and meta["num_tokens"] > 10000
    idx = np.fromfile(data_prefix + ".idx", dtype=np.int64)
    assert idx[0] == 0 and idx[-1] == meta["num_tokens"] and len(idx) == meta["num_docs"] + 1
    tokens = np.memmap(data_prefix + ".bin", dtype=np.uint16, mode="r")
    assert tokens[idx[1] - 1] == 2  # each document ends with [SEP]
    ds = PackedDataset([data_prefix], 64, cls_id=1, sep_id=2, random_offset=True, seed=0)
    x = ds[0]
    assert x.shape == (64,) and x[0] == 1 and x[-1] == 2
    assert not torch.equal(ds[0], ds[len(ds)])  # next epoch: shifted windows
    ds_repeat = PackedDataset([{"path": data_prefix, "repeat": 3}], 64, 1, 2)
    assert len(ds_repeat) == 3 * len(ds)


@pytest.mark.parametrize("n", [1, 2, 7, 64, 1000, 12345])
def test_permutation_is_a_bijection(n):
    out = permute_indices(np.arange(n), n, np.full(n, 42, dtype=np.uint64))
    assert sorted(out.tolist()) == list(range(n))
    if n > 10:
        assert not np.array_equal(out, np.arange(n))


def test_sampler_partitions_and_resumes():
    world, n = 4, 1000
    samplers = [DistributedBatchSampler(n, 64, 8, world, r, seed=3) for r in range(world)]
    seen = []
    for s in samplers:
        it = iter(s)
        seen.append([k for _ in range(2 * s.accumulation_steps) for k in next(it)])  # 2 optimizer steps
    flat = [k for keys in seen for k in keys]
    assert len(flat) == len(set(flat)) == 128  # disjoint across ranks
    resumed = iter(DistributedBatchSampler(n, 64, 8, world, 1, seed=3, start_step=1))
    assert [k for _ in range(2) for k in next(resumed)] == seen[1][16:]


def test_masking_statistics(tokenizer_dir):
    vocab = VocabInfo.from_pretrained(str(tokenizer_dir))
    masker = Masker(MaskingConfig(mask_prob=0.3), vocab, 1024)
    ids = torch.randint(10, vocab.size - 10, (64, 128))
    ids[:, 0], ids[:, -1] = 1, 2
    corrupted, selected = masker(ids)
    assert not selected[:, 0].any() and not selected[:, -1].any()
    rate = selected.float().mean().item()
    assert 0.27 < rate < 0.33
    masked = (corrupted == vocab.mask_id) & selected
    assert 0.75 < masked.sum().item() / selected.sum().item() < 0.85
    assert torch.equal(corrupted[~selected], ids[~selected])


def test_whole_word_masking(tokenizer_dir):
    from transformers import AutoTokenizer

    vocab = VocabInfo.from_pretrained(str(tokenizer_dir))
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    masker = Masker(MaskingConfig(mask_prob=0.4, whole_word=True), vocab, 1024)
    ids = torch.tensor([tok("hypertension artérielle insuffisance rénale chronique " * 8)["input_ids"]] * 16)
    _, selected = masker(ids)
    starts = torch.tensor(vocab.word_start)[ids]
    for b in range(ids.shape[0]):
        for i in range(1, ids.shape[1]):
            if not starts[b, i]:  # continuation token: same decision as the previous token
                assert selected[b, i] == selected[b, i - 1]


def test_boundary_windows():
    torch.manual_seed(0)
    valid = torch.ones(4, 50, dtype=torch.bool)
    valid[2, 30:] = False
    targets = valid.clone()
    targets[:, 0] = False
    has, left, right, alpha = sample_boundary_windows(valid, targets, 3, 12)
    n_real = valid.sum(1)
    for b, i in has.nonzero().tolist():
        l, r = left[b, i].item(), right[b, i].item()
        assert 0 <= l < i < r <= n_real[b].item() - 1
        assert 3 <= r - l + 1 <= 12
        assert abs(alpha[b, i].item() - (i - l) / (r - l)) < 1e-6
    assert not has[0, 0] and not has[0, 49] and not has[2, 29] and has[0, 25]
