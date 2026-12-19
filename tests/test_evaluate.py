import json
import math

import numpy as np
import pytest
import torch

from src.config import ModelConfig
from src.dataset import TokenBatchDataset
from src.evaluate import evaluate_split
from src.model import ChibiGPT


def make_dataset(tmp_path, block_size: int = 4) -> TokenBatchDataset:
    tokens = np.arange(64, dtype=np.uint16)
    tokens.tofile(tmp_path / "train.bin")
    (tmp_path / "metadata.json").write_text(
        json.dumps({"dtype": "uint16"}), encoding="utf-8"
    )
    return TokenBatchDataset(tmp_path / "train.bin", block_size, "cpu")


def test_evaluate_split_returns_finite_loss_and_perplexity(tmp_path) -> None:
    config = ModelConfig(
        vocab_size=64, block_size=4, n_layer=1, n_head=2, n_embd=16,
        dropout=0.0,
    )
    model = ChibiGPT(config)
    model.train()

    loss, perplexity = evaluate_split(
        model, make_dataset(tmp_path), batch_size=2, batches=3,
        device=torch.device("cpu"), precision="fp32",
    )

    assert math.isfinite(loss)
    assert math.isclose(perplexity, math.exp(loss), rel_tol=1e-6)
    assert model.training


@pytest.mark.parametrize(
    ("batch_size", "batches"),
    [(0, 1), (1, 0)],
)
def test_evaluate_split_rejects_invalid_counts(
    tmp_path, batch_size: int, batches: int
) -> None:
    config = ModelConfig(
        vocab_size=64, block_size=4, n_layer=1, n_head=2, n_embd=16,
    )
    model = ChibiGPT(config)

    with pytest.raises(ValueError):
        evaluate_split(
            model, make_dataset(tmp_path), batch_size, batches,
            torch.device("cpu"), "fp32",
        )
