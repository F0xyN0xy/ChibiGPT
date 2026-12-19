import math

import torch

from src.config import ModelConfig, TrainConfig
from src.model import ChibiGPT
from src.train import (
    choose_precision,
    learning_rate_at_step,
    load_checkpoint,
    make_optimizer,
    save_checkpoint,
)


def test_learning_rate_warmup_and_cosine_decay() -> None:
    config = TrainConfig(
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        max_steps=11,
        warmup_steps=2,
    )
    assert math.isclose(learning_rate_at_step(0, config), 5e-4)
    assert math.isclose(learning_rate_at_step(1, config), 1e-3)
    assert math.isclose(learning_rate_at_step(10, config), 1e-4)


def test_learning_rate_rejects_invalid_step_count() -> None:
    config = TrainConfig(max_steps=0)
    try:
        learning_rate_at_step(0, config)
    except ValueError as error:
        assert "max_steps" in str(error)
    else:
        raise AssertionError("Expected invalid max_steps to be rejected")


def test_optimizer_separates_decay_and_no_decay_parameters() -> None:
    model = ChibiGPT(ModelConfig(
        vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16
    ))
    optimizer = make_optimizer(model, TrainConfig(), torch.device("cpu"))
    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["weight_decay"] > 0
    assert optimizer.param_groups[1]["weight_decay"] == 0


def test_cpu_precision_resolves_to_fp32() -> None:
    assert choose_precision("auto", torch.device("cpu")) == "fp32"
    assert choose_precision("fp32", torch.device("cpu")) == "fp32"


def test_cpu_rejects_mixed_precision_request() -> None:
    try:
        choose_precision("bf16", torch.device("cpu"))
    except ValueError as error:
        assert "CUDA" in str(error)
    else:
        raise AssertionError("Expected CPU mixed precision to be rejected")



def test_checkpoint_round_trip_restores_step_and_model(
    tmp_path,
) -> None:
    config = ModelConfig(
        vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16
    )
    train_config = TrainConfig(max_steps=20, warmup_steps=3)
    model = ChibiGPT(config)
    optimizer = make_optimizer(model, train_config, torch.device("cpu"))
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    path = tmp_path / "latest.pt"

    save_checkpoint(
        path, model, optimizer, scaler, 7, 1.234,
        config, train_config, "fp32",
    )
    restored_model = ChibiGPT(config)
    restored_optimizer = make_optimizer(
        restored_model, train_config, torch.device("cpu")
    )
    restored_scaler = torch.amp.GradScaler("cuda", enabled=False)
    step, best_loss, warmup_steps = load_checkpoint(
        path, restored_model, restored_optimizer, restored_scaler, config
    )

    assert step == 7
    assert math.isclose(best_loss, 1.234)
    assert warmup_steps == 3
    for original, restored in zip(model.parameters(), restored_model.parameters()):
        assert torch.equal(original, restored)
