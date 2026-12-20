import pytest

from src.benchmark import (
    count_parameters,
    parse_batch_sizes,
    select_recommendation,
)
from src.config import ModelConfig
from src.model import ChibiGPT


def test_parse_batch_sizes_sorts_and_validates_candidates() -> None:
    assert parse_batch_sizes("16,4,8", 64) == [4, 8, 16]


@pytest.mark.parametrize(
    ("value", "effective"),
    [("", 64), ("0,4", 64), ("4,7", 64), ("128", 64), ("4,4", 64)],
)
def test_parse_batch_sizes_rejects_invalid_candidates(
    value: str, effective: int
) -> None:
    with pytest.raises(ValueError):
        parse_batch_sizes(value, effective)


def test_recommendation_chooses_fastest_within_vram_budget() -> None:
    results = [
        {"status": "ok", "batch_size": 8, "tokens_per_second": 80, "vram_fraction": 0.4},
        {"status": "ok", "batch_size": 16, "tokens_per_second": 120, "vram_fraction": 0.7},
        {"status": "ok", "batch_size": 32, "tokens_per_second": 150, "vram_fraction": 0.95},
        {"status": "out_of_memory", "batch_size": 64},
    ]
    selected = select_recommendation(results, 0.9)
    assert selected is not None
    assert selected["batch_size"] == 16


def test_recommendation_returns_none_when_no_candidate_fits() -> None:
    results = [
        {"status": "ok", "tokens_per_second": 100, "vram_fraction": 0.95}
    ]
    assert select_recommendation(results, 0.9) is None


def test_parameter_count_matches_model() -> None:
    config = ModelConfig(
        vocab_size=32, block_size=8, n_layer=2, n_head=2, n_embd=16
    )
    assert count_parameters(config) == ChibiGPT(config).parameter_count()
