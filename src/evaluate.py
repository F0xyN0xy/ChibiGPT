"""Evaluate a trained ChibiGPT checkpoint on the held-out corpus."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .config import ModelConfig
from .dataset import TokenBatchDataset
from .model import ChibiGPT
from .tokenizer import load_tokenizer
from .train import autocast_context, choose_precision


@torch.inference_mode()
def evaluate_split(
    model: ChibiGPT,
    dataset: TokenBatchDataset,
    batch_size: int,
    batches: int,
    device: torch.device,
    precision: str,
) -> tuple[float, float]:
    """Return mean next-token loss and perplexity for sampled batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if batches < 1:
        raise ValueError("batches must be positive")

    was_training = model.training
    model.eval()
    total_loss = 0.0
    try:
        for _ in range(batches):
            inputs, targets = dataset.get_batch(batch_size)
            with autocast_context(device, precision):
                _, loss = model(inputs, targets)
            if loss is None:
                raise RuntimeError("Model did not return a loss")
            total_loss += float(loss.float().item())
    finally:
        model.train(was_training)

    mean_loss = total_loss / batches
    perplexity = math.exp(mean_loss) if mean_loss < 700 else math.inf
    return mean_loss, perplexity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a ChibiGPT checkpoint on train and validation data."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--sample-prompt", default="Once upon a time")
    parser.add_argument("--sample-tokens", type=int, default=150)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.eval_batches < 1:
        raise ValueError("--eval-batches must be positive")
    if args.sample_tokens < 0:
        raise ValueError("--sample-tokens cannot be negative")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "model_config" not in checkpoint or "model_state_dict" not in checkpoint:
        raise ValueError("File is not a ChibiGPT training checkpoint")

    model_config = ModelConfig(**checkpoint["model_config"])
    train_config = checkpoint.get("train_config", {})
    batch_size = (int(train_config.get("batch_size", 4))
                  if args.batch_size is None
                  else args.batch_size)
    if batch_size < 1:
        raise ValueError("--batch-size must be positive")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    precision = choose_precision(args.precision, device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata["vocab_size"]) != model_config.vocab_size:
        raise ValueError("Dataset vocabulary does not match checkpoint model vocabulary")

    tokenizer = load_tokenizer(args.tokenizer)
    if tokenizer.get_vocab_size() != model_config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match checkpoint model vocabulary")

    model = ChibiGPT(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    train_data = TokenBatchDataset(
        args.data_dir / "train.bin", model_config.block_size, device
    )
    val_data = TokenBatchDataset(
        args.data_dir / "val.bin", model_config.block_size, device
    )

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Training step: {int(checkpoint.get('step', 0)):,}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Precision: {precision}")
    print(f"Evaluation batches: {args.eval_batches} | batch size: {batch_size}")

    for name, dataset in (("train", train_data), ("validation", val_data)):
        loss, perplexity = evaluate_split(
            model, dataset, batch_size, args.eval_batches, device, precision
        )
        print(f"{name.capitalize():10s} loss: {loss:.4f} | perplexity: {perplexity:.2f}")

    if args.sample_tokens:
        encoded = tokenizer.encode(args.sample_prompt).ids
        if not encoded:
            raise ValueError("The sample prompt produced no tokens")
        input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
        with torch.inference_mode():
            with autocast_context(device, precision):
                generated = model.generate(
                    input_ids,
                    max_new_tokens=args.sample_tokens,
                    temperature=0.8,
                    top_k=40,
                )
        print("\nGenerated sample:")
        print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
