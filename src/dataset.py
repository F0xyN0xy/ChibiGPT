"""Prepare plain-text corpora and expose efficient next-token batches."""

from pathlib import Path
import json

import numpy as np
import torch

from src.tokenizer import TokenizerLike


def prepare_corpus(
    text_files: list[str | Path],
    tokenizer: TokenizerLike,
    output_dir: str | Path,
    validation_fraction: float = 0.02,
) -> dict[str, int | str]:
    """Encode a deterministic chronological split.

    The supplied tokenizer should already have been trained on the training
    portion only. Use src.prepare_data for the end-to-end safe workflow.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    texts: list[str] = []
    for file_path in text_files:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        texts.append(path.read_text(encoding="utf-8", errors="replace"))

    combined = "\n\n".join(texts)
    split_at = int(len(combined) * (1.0 - validation_fraction))
    train_text, val_text = combined[:split_at], combined[split_at:]
    return encode_text_splits(train_text, val_text, tokenizer, output_dir)


def encode_text_splits(
    train_text: str,
    val_text: str,
    tokenizer: TokenizerLike,
    output_dir: str | Path,
) -> dict[str, int | str]:
    if not train_text.strip() or not val_text.strip():
        raise ValueError("Training and validation text must both be non-empty")
    train_ids = tokenizer.encode(train_text).ids
    val_ids = tokenizer.encode(val_text).ids
    if len(train_ids) < 2 or len(val_ids) < 2:
        raise ValueError("Not enough tokens after tokenization")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    vocab_size = tokenizer.get_vocab_size()
    dtype = np.uint16 if vocab_size < 65_536 else np.uint32
    np.asarray(train_ids, dtype=dtype).tofile(output / "train.bin")
    np.asarray(val_ids, dtype=dtype).tofile(output / "val.bin")
    metadata = {
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "vocab_size": vocab_size,
        "dtype": np.dtype(dtype).name,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


class TokenBatchDataset:
    def __init__(
        self,
        file_path: str | Path,
        block_size: int,
        device: str | torch.device = "cpu",
        preload_to_device: bool | None = None,
    ) -> None:
        self.path = Path(file_path)
        self.block_size = block_size
        self.device = torch.device(device)
        if block_size < 1:
            raise ValueError("block_size must be positive")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        metadata_path = self.path.parent / "metadata.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            dtype = np.dtype(metadata.get("dtype", "uint16"))
        else:
            dtype = np.dtype("uint16")
        self.tokens = np.memmap(self.path, dtype=dtype, mode="r")
        if len(self.tokens) <= block_size:
            raise ValueError("Token file must contain more tokens than block_size")

        if preload_to_device is None:
            preload_to_device = self.device.type == "cuda"
        self.device_tokens: torch.Tensor | None = None
        if preload_to_device:
            # int32 halves the storage needed by int64; batches are converted
            # to long only after gathering the selected token windows.
            host_tokens = np.asarray(self.tokens, dtype=np.int32)
            self.device_tokens = torch.from_numpy(host_tokens).to(self.device)

    def get_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        if self.device_tokens is not None:
            starts = torch.randint(
                len(self.device_tokens) - self.block_size,
                (batch_size,),
                device=self.device,
            )
            offsets = torch.arange(self.block_size, device=self.device)
            positions = starts[:, None] + offsets[None, :]
            x = self.device_tokens[positions].long()
            y = self.device_tokens[positions + 1].long()
            return x, y

        starts = torch.randint(
            len(self.tokens) - self.block_size, (batch_size,)
        ).tolist()
        x = np.stack([self.tokens[i : i + self.block_size] for i in starts])
        y = np.stack([
            self.tokens[i + 1 : i + self.block_size + 1] for i in starts
        ])
        return (
            torch.from_numpy(x.astype(np.int64)).to(self.device),
            torch.from_numpy(y.astype(np.int64)).to(self.device),
        )
