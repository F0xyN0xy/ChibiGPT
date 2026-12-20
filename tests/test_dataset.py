from pathlib import Path

import numpy as np
import torch

from src.dataset import TokenBatchDataset, prepare_corpus
from src.tokenizer import train_tokenizer


def test_prepare_corpus_and_sample_batches(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "English text is useful for training a tiny language model.\n" * 300,
        encoding="utf-8",
    )
    tokenizer = train_tokenizer([corpus], tmp_path / "tokenizer.json", vocab_size=300)
    output = tmp_path / "processed"
    metadata = prepare_corpus(
        [corpus], tokenizer, output, validation_fraction=0.1
    )
    train_tokens = metadata["train_tokens"]
    val_tokens = metadata["val_tokens"]
    assert isinstance(train_tokens, int)
    assert isinstance(val_tokens, int)
    assert train_tokens > val_tokens
    dataset = TokenBatchDataset(output / "train.bin", block_size=8)
    x, y = dataset.get_batch(batch_size=3)
    assert x.shape == (3, 8)
    assert y.shape == (3, 8)
    assert (x[:, 1:] == y[:, :-1]).all()


def test_preloaded_batches_match_sequential_token_windows(tmp_path: Path) -> None:
    token_path = tmp_path / "tokens.bin"
    tokens = np.arange(100, dtype=np.uint16)
    tokens.tofile(token_path)
    (tmp_path / "metadata.json").write_text(
        '{"dtype": "uint16"}', encoding="utf-8"
    )

    dataset = TokenBatchDataset(
        token_path, block_size=8, device="cpu", preload_to_device=True
    )
    assert dataset.device_tokens is not None
    x, y = dataset.get_batch(batch_size=4)
    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert int(x.min()) >= 0
    assert int(y.max()) < 100
