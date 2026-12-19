"""BPE tokenizer training and persistence using Hugging Face tokenizers."""

from pathlib import Path
from typing import Protocol, cast

import importlib

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

# Tokenizers 0.x exposes trainers as a submodule. ChibiGPT pins this
# dependency below 1.0 because v1 removed tokenizer training APIs.
trainers = importlib.import_module("tokenizers.trainers")


class EncodingLike(Protocol):
    ids: list[int]


class TokenizerLike(Protocol):
    """Public methods used by ChibiGPT's data pipeline.

    Hugging Face's Rust-backed tokenizers extension exposes incomplete type
    information to some Pylance versions, so this protocol describes the API
    we actually depend on without weakening type checking elsewhere.
    """

    def encode(self, sequence: str) -> EncodingLike: ...

    def decode(self, ids: list[int]) -> str: ...

    def get_vocab_size(self, with_added_tokens: bool = True) -> int: ...

    def train(self, files: list[str], trainer: object) -> None: ...

    def save(self, path: str) -> None: ...


SPECIAL_TOKENS = ["<|unk|>", "<|bos|>", "<|eos|>", "<|pad|>"]


def train_tokenizer(
    text_files: list[str | Path],
    output_file: str | Path,
    vocab_size: int = 4096,
) -> TokenizerLike:
    if vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError("vocab_size must be larger than the special-token count")
    paths = [str(Path(path)) for path in text_files]
    if not paths:
        raise ValueError("At least one training text file is required")
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Training text files not found: {missing}")

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    byte_level = getattr(pre_tokenizers, "ByteLevel")
    trainer_type = getattr(trainers, "BpeTrainer")
    tokenizer.pre_tokenizer = byte_level(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainer_type(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=byte_level.alphabet(),
    )
    tokenizer_api = cast(TokenizerLike, tokenizer)
    tokenizer_api.train(paths, trainer)
    target = Path(output_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_api.save(str(target))
    return tokenizer_api


def load_tokenizer(path: str | Path) -> TokenizerLike:
    return cast(TokenizerLike, Tokenizer.from_file(str(path)))
