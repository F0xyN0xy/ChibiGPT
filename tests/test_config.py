import json
from pathlib import Path

from src.config import ModelConfig


def test_medium_model_config_is_valid() -> None:
    path = Path("configs/medium.json")
    values = json.loads(path.read_text(encoding="utf-8"))
    config = ModelConfig(**values)

    assert config.vocab_size == 4096
    assert config.block_size == 512
    assert config.n_layer == 8
    assert config.n_head == 8
    assert config.n_embd == 512
    assert config.n_embd % config.n_head == 0
