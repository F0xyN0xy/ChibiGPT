"""Training loop for ChibiGPT's decoder-only language model."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from tqdm import trange

from .config import ModelConfig, TrainConfig
from .dataset import TokenBatchDataset
from .model import ChibiGPT
from .tokenizer import load_tokenizer


def load_model_config(path: str | Path) -> ModelConfig:
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    return ModelConfig(**values)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_precision(requested: str, device: torch.device) -> str:
    """Resolve auto precision and reject unsupported explicit CUDA modes."""
    if device.type != "cuda":
        if requested not in ("auto", "fp32"):
            raise ValueError("BF16/FP16 mixed precision requires a CUDA device")
        return "fp32"
    if requested == "auto":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if requested == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not report BF16 support")
    return requested


def learning_rate_at_step(
    step: int, config: TrainConfig
) -> float:
    """Linear warmup followed by cosine decay to min_learning_rate."""
    if config.max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    decay_steps = max(1, config.max_steps - 1 - config.warmup_steps)
    progress = min(1.0, max(0.0, (step - config.warmup_steps) / decay_steps))
    coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + coefficient * (
        config.learning_rate - config.min_learning_rate
    )


def make_optimizer(model: ChibiGPT, config: TrainConfig, device: torch.device):
    """Apply weight decay to matrix-like parameters, not biases or norms."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)

    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def estimate_loss(
    model: ChibiGPT,
    train_data: TokenBatchDataset,
    val_data: TokenBatchDataset,
    config: TrainConfig,
    device: torch.device,
    precision: str,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    results: dict[str, float] = {}
    try:
        for name, dataset in (("train", train_data), ("val", val_data)):
            losses = torch.zeros(config.eval_batches, device=device)
            for index in range(config.eval_batches):
                inputs, targets = dataset.get_batch(config.batch_size)
                with autocast_context(device, precision):
                    _, loss = model(inputs, targets)
                if loss is None:
                    raise RuntimeError("Model did not return a loss")
                losses[index] = loss.float()
            results[name] = float(losses.mean().item())
    finally:
        model.train(was_training)
    return results


def save_checkpoint(
    path: Path,
    model: ChibiGPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_loss: float,
    model_config: ModelConfig,
    train_config: TrainConfig,
    precision: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint: dict[str, Any] = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "precision": precision,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path,
    model: ChibiGPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    expected_model_config: ModelConfig,
) -> tuple[int, float, int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_config") != asdict(expected_model_config):
        raise ValueError("Checkpoint model configuration does not match the selected model config")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler.load_state_dict(checkpoint.get("scaler_state_dict", {}))
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
    saved_train_config = checkpoint.get("train_config", {})
    saved_warmup_steps = int(saved_train_config.get("warmup_steps", 0))
    return (
        int(checkpoint["step"]),
        float(checkpoint.get("best_val_loss", math.inf)),
        saved_warmup_steps,
    )


def generate_sample(
    model: ChibiGPT,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    device: torch.device,
    precision: str,
) -> str:
    encoded = tokenizer.encode(prompt).ids
    if not encoded:
        raise ValueError("The sample prompt produced no tokens")
    input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    try:
        with autocast_context(device, precision):
            generated = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                top_k=40,
            )
    finally:
        model.train(was_training)
    return tokenizer.decode(generated[0].tolist())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train ChibiGPT from random initialization."
    )
    parser.add_argument("--model-config", type=Path, default=Path("configs/small.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument(
        "--preload-data", dest="preload_data", action="store_true", default=None,
        help="Preload token arrays onto the selected device for faster batch sampling",
    )
    parser.add_argument(
        "--no-preload-data", dest="preload_data", action="store_false", default=None,
        help="Keep token arrays in memory-mapped files and transfer each batch",
    )
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from out-dir/latest.pt")
    parser.add_argument("--sample-prompt", default="Once upon a time")
    parser.add_argument("--sample-tokens", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_config = load_model_config(args.model_config)
    train_config = TrainConfig()
    overrides = {
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "eval_interval": args.eval_interval,
        "eval_batches": args.eval_batches,
        "learning_rate": args.learning_rate,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(train_config, key, value)

    if train_config.max_steps < 1:
        raise ValueError("--max-steps must be at least 1")
    if train_config.batch_size < 1 or train_config.gradient_accumulation_steps < 1:
        raise ValueError("Batch size and gradient accumulation must be positive")
    if train_config.eval_interval < 1 or train_config.eval_batches < 1:
        raise ValueError("Evaluation interval and evaluation batches must be positive")
    if args.sample_tokens < 0:
        raise ValueError("--sample-tokens cannot be negative")
    if train_config.learning_rate <= 0 or train_config.min_learning_rate < 0:
        raise ValueError("Learning rates must be positive (minimum may be zero)")
    if train_config.min_learning_rate > train_config.learning_rate:
        raise ValueError("min_learning_rate cannot exceed learning_rate")
    if train_config.grad_clip <= 0:
        raise ValueError("grad_clip must be positive")
    # Keep short smoke-test runs from spending all their steps in warmup.
    if train_config.warmup_steps > 0:
        train_config.warmup_steps = min(
            train_config.warmup_steps, max(1, train_config.max_steps // 10)
        )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    precision = choose_precision(args.precision, device)
    set_seed(train_config.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    train_path = args.data_dir / "train.bin"
    val_path = args.data_dir / "val.bin"
    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata["vocab_size"]) != model_config.vocab_size:
        raise ValueError(
            f"Dataset vocabulary ({metadata['vocab_size']}) does not match "
            f"model vocabulary ({model_config.vocab_size}); prepare the corpus again."
        )

    tokenizer = load_tokenizer(args.tokenizer)
    if tokenizer.get_vocab_size() != model_config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match model configuration")

    preload_data = (
        args.preload_data if args.preload_data is not None else device.type == "cuda"
    )
    train_data = TokenBatchDataset(
        train_path, model_config.block_size, device, preload_to_device=preload_data
    )
    val_data = TokenBatchDataset(
        val_path, model_config.block_size, device, preload_to_device=preload_data
    )
    model = ChibiGPT(model_config).to(device)
    optimizer = make_optimizer(model, train_config, device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(f"VRAM: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.1f} GiB")
    print(f"Precision: {precision}")
    print(f"Dataset preloaded to device: {preload_data}")
    print(f"Parameters: {model.parameter_count():,}")
    print(f"Training tokens: {metadata['train_tokens']:,}")
    print(f"Validation tokens: {metadata['val_tokens']:,}")
    print(
        f"Steps: {train_config.max_steps:,} | batch: {train_config.batch_size} | "
        f"accumulation: {train_config.gradient_accumulation_steps}"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = args.out_dir / "latest.pt"
    start_step = 0
    best_val_loss = math.inf
    if args.resume:
        if not latest_path.is_file():
            raise FileNotFoundError(f"No checkpoint to resume: {latest_path}")
        start_step, best_val_loss, saved_warmup_steps = load_checkpoint(
            latest_path, model, optimizer, scaler, model_config
        )
        if saved_warmup_steps:
            train_config.warmup_steps = saved_warmup_steps
        print(f"Resumed from step {start_step:,} (best val loss {best_val_loss:.4f})")

    if start_step >= train_config.max_steps:
        print("Checkpoint has already reached max_steps; increase --max-steps to continue.")
        return

    initial = estimate_loss(
        model, train_data, val_data, train_config, device, precision
    )
    print(
        f"Initial loss | train {initial['train']:.4f} | "
        f"val {initial['val']:.4f}"
    )

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    progress = trange(start_step + 1, train_config.max_steps + 1, desc="Training")
    last_completed_step = start_step
    interval_start = time.perf_counter()
    interval_start_step = start_step
    try:
        for step in progress:
            current_lr = learning_rate_at_step(step - 1, train_config)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0

            for _ in range(train_config.gradient_accumulation_steps):
                inputs, targets = train_data.get_batch(train_config.batch_size)
                with autocast_context(device, precision):
                    _, loss = model(inputs, targets)
                    if loss is None:
                        raise RuntimeError("Model did not return a loss")
                    scaled_loss = loss / train_config.gradient_accumulation_steps
                scaler.scale(scaled_loss).backward()
                accumulated_loss += float(loss.detach().float().item())

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            last_completed_step = step
            mean_loss = accumulated_loss / train_config.gradient_accumulation_steps
            progress.set_postfix(loss=f"{mean_loss:.4f}", lr=f"{current_lr:.2e}")

            if step % train_config.eval_interval == 0 or step == train_config.max_steps:
                interval_seconds = max(time.perf_counter() - interval_start, 1e-9)
                interval_tokens = (
                    (step - interval_start_step)
                    * train_config.batch_size
                    * train_config.gradient_accumulation_steps
                    * model_config.block_size
                )
                tokens_per_second = interval_tokens / interval_seconds
                metrics = estimate_loss(
                    model, train_data, val_data, train_config, device, precision
                )
                print(
                    f"\nStep {step:,}: train loss {metrics['train']:.4f}, "
                    f"val loss {metrics['val']:.4f}, lr {current_lr:.2e}"
                )
                print(f"Training throughput: {tokens_per_second:,.0f} tokens/sec")
                if device.type == "cuda":
                    peak_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
                    peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
                    print(
                        f"Peak VRAM: {peak_allocated:.2f} GiB allocated / "
                        f"{peak_reserved:.2f} GiB reserved"
                    )
                if metrics["val"] < best_val_loss:
                    best_val_loss = metrics["val"]
                    save_checkpoint(
                        args.out_dir / "best.pt", model, optimizer, scaler, step,
                        best_val_loss, model_config, train_config, precision,
                    )
                    print(f"New best validation loss: {best_val_loss:.4f}")
                save_checkpoint(
                    latest_path, model, optimizer, scaler, step, best_val_loss,
                    model_config, train_config, precision,
                )
                if args.sample_tokens:
                    sample = generate_sample(
                        model, tokenizer, args.sample_prompt, args.sample_tokens,
                        device, precision,
                    )
                    print(f"\nSample at step {step}:\n{sample}\n")
                # Save again after sampling so the checkpoint captures the RNG
                # state that follows sample generation for a consistent resume.
                save_checkpoint(
                    latest_path, model, optimizer, scaler, step, best_val_loss,
                    model_config, train_config, precision,
                )
                model.train()
                interval_start = time.perf_counter()
                interval_start_step = step
    except KeyboardInterrupt:
        print("\nTraining interrupted; saving the latest completed step.")
        save_checkpoint(
            latest_path, model, optimizer, scaler, last_completed_step, best_val_loss,
            model_config, train_config, precision,
        )
        return

    print(f"Training finished. Latest checkpoint: {latest_path}")


if __name__ == "__main__":
    main()
