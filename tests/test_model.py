import pytest
import torch

from src.config import ModelConfig
from src.model import ChibiGPT


def tiny_model() -> ChibiGPT:
    return ChibiGPT(ModelConfig(
        vocab_size=128, block_size=16, n_layer=2,
        n_head=2, n_embd=32, dropout=0.0,
    ))


def test_forward_shapes_and_loss() -> None:
    model = tiny_model()
    tokens = torch.randint(0, 128, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, 128)
    assert loss is not None and torch.isfinite(loss)


def test_backward_produces_gradients() -> None:
    model = tiny_model()
    tokens = torch.randint(0, 128, (2, 12))
    _, loss = model(tokens, tokens)
    assert loss is not None
    loss.backward()
    assert model.token_embedding.weight.grad is not None
    assert torch.isfinite(model.token_embedding.weight.grad).all()


def test_generation_adds_requested_tokens() -> None:
    model = tiny_model()
    prompt = torch.randint(0, 128, (1, 4))
    result = model.generate(prompt, max_new_tokens=5, top_k=10)
    assert result.shape == (1, 9)


def test_context_limit_is_enforced() -> None:
    model = tiny_model()
    with pytest.raises(ValueError, match="block_size"):
        model(torch.randint(0, 128, (1, 17)))


def test_invalid_head_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ChibiGPT(ModelConfig(
            vocab_size=64, block_size=8, n_layer=1, n_head=3, n_embd=32
        ))


def test_embeddings_are_weight_tied() -> None:
    model = tiny_model()
    assert model.lm_head.weight is model.token_embedding.weight
