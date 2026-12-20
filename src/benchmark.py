"""Hardware-aware training throughput benchmark for ChibiGPT."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig, TrainConfig
from .dataset import TokenBatchDataset
from .model import ChibiGPT
from .train import (
    autocast_context,
    choose_precision,
    load_model_config,
    make_optimizer,
    set_seed,
)


def count_parameters(config: ModelConfig) -> int:
    """Count unique trainable parameters without allocating a model."""
    embedding = config.vocab_size * config.n_embd
    positions = config.block_size * config.n_embd
    per_block = 12 * config.n_embd**2 + 13 * config.n_embd
    final_norm = 2 * config.n_embd
    return embedding + positions + config.n_layer * per_block + final_norm


def parse_batch_sizes(value: str, effective_batch_size: int) -> list[int]:
    """Parse candidate micro-batches that divide the effective batch exactly."""
    if effective_batch_size < 1:
        raise ValueError("effective_batch_size must be positive")
    try:
        candidates = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError("Batch sizes must be comma-separated positive integers") from exc
    if not candidates:
        raise ValueError("At least one candidate batch size is required")
    if len(set(candidates)) != len(candidates):
        raise ValueError("Candidate batch sizes must not contain duplicates")
    for batch_size in candidates:
        if batch_size < 1 or batch_size > effective_batch_size:
            raise ValueError("Each candidate must be between 1 and effective_batch_size")
        if effective_batch_size % batch_size:
            raise ValueError(
                f"Candidate {batch_size} does not divide effective batch "
                f"{effective_batch_size} exactly"
            )
    return sorted(candidates)


def select_recommendation(
    results: list[dict[str, Any]], max_vram_fraction: float
) -> dict[str, Any] | None:
    """Choose the fastest successful candidate that stays within the VRAM budget."""
    eligible = [
        item for item in results
        if item.get("status") == "ok"
        and (
            item.get("vram_fraction") is None
            or item["vram_fraction"] <= max_vram_fraction
        )
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda item: float(item["tokens_per_second"]))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _train_step(
    model: ChibiGPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    train_data: TokenBatchDataset,
    batch_size: int,
    accumulation_steps: int,
    device: torch.device,
    precision: str,
    grad_clip: float,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    for _ in range(accumulation_steps):
        inputs, targets = train_data.get_batch(batch_size)
        with autocast_context(device, precision):
            _, loss = model(inputs, targets)
            if loss is None:
                raise RuntimeError("Model did not return a training loss")
            scaled_loss = loss / accumulation_steps
        scaler.scale(scaled_loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()


def benchmark_candidate(
    model_config: ModelConfig,
    train_data: TokenBatchDataset,
    device: torch.device,
    precision: str,
    batch_size: int,
    effective_batch_size: int,
    warmup_steps: int,
    benchmark_steps: int,
    seed: int,
) -> dict[str, Any]:
    accumulation_steps = effective_batch_size // batch_size
    model: ChibiGPT | None = None
    optimizer: torch.optim.Optimizer | None = None
    try:
        set_seed(seed)
        model = ChibiGPT(model_config).to(device)
        train_config = TrainConfig(
            batch_size=batch_size,
            gradient_accumulation_steps=accumulation_steps,
        )
        optimizer = make_optimizer(model, train_config, device)
        scaler = torch.amp.GradScaler(
            "cuda", enabled=device.type == "cuda" and precision == "fp16"
        )
        model.train()

        for _ in range(warmup_steps):
            _train_step(
                model, optimizer, scaler, train_data, batch_size,
                accumulation_steps, device, precision, train_config.grad_clip,
            )
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        started = time.perf_counter()
        for _ in range(benchmark_steps):
            _train_step(
                model, optimizer, scaler, train_data, batch_size,
                accumulation_steps, device, precision, train_config.grad_clip,
            )
        _sync(device)
        elapsed = max(time.perf_counter() - started, 1e-9)
        tokens = (
            benchmark_steps * effective_batch_size * model_config.block_size
        )
        result: dict[str, Any] = {
            "status": "ok",
            "batch_size": batch_size,
            "gradient_accumulation_steps": accumulation_steps,
            "effective_batch_size": effective_batch_size,
            "tokens_per_second": tokens / elapsed,
            "seconds": elapsed,
            "tokens_measured": tokens,
            "peak_vram_allocated_gib": None,
            "peak_vram_reserved_gib": None,
            "vram_fraction": None,
        }
        if device.type == "cuda":
            allocated = torch.cuda.max_memory_allocated(device) / 1024**3
            reserved = torch.cuda.max_memory_reserved(device) / 1024**3
            total = torch.cuda.get_device_properties(device).total_memory / 1024**3
            result.update({
                "peak_vram_allocated_gib": allocated,
                "peak_vram_reserved_gib": reserved,
                "vram_fraction": reserved / total if total else None,
            })
        return result
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
        if not is_oom:
            raise
        return {
            "status": "out_of_memory",
            "batch_size": batch_size,
            "gradient_accumulation_steps": accumulation_steps,
            "effective_batch_size": effective_batch_size,
            "error": str(exc).splitlines()[0][:300],
        }
    finally:
        del optimizer
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark ChibiGPT micro-batch sizes on the selected hardware."
    )
    parser.add_argument("--model-config", type=Path, default=Path("configs/small.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--effective-batch-size", type=int, default=64)
    parser.add_argument("--candidate-batch-sizes", default=None)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--benchmark-steps", type=int, default=10)
    parser.add_argument("--max-vram-fraction", type=float, default=0.90)
    parser.add_argument("--no-preload-data", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/latest.json"))
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.effective_batch_size < 1:
        raise ValueError("--effective-batch-size must be positive")
    if args.warmup_steps < 0 or args.benchmark_steps < 1:
        raise ValueError("Warmup steps must be non-negative and benchmark steps positive")
    if not 0.0 < args.max_vram_fraction <= 1.0:
        raise ValueError("--max-vram-fraction must be in (0, 1]")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    precision = choose_precision(args.precision, device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            args.max_vram_fraction, torch.cuda.current_device()
        )
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    model_config = load_model_config(args.model_config)
    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata["vocab_size"]) != model_config.vocab_size:
        raise ValueError("Dataset vocabulary does not match model configuration")

    if args.candidate_batch_sizes is None:
        candidate_pool = (
            [1, 2, 4, 8, 16, 32, 64]
            if device.type == "cuda" else [1, 2, 4, 8]
        )
        candidates_text = ",".join(
            str(size) for size in candidate_pool
            if size <= args.effective_batch_size
            and args.effective_batch_size % size == 0
        )
    else:
        candidates_text = args.candidate_batch_sizes
    candidates = parse_batch_sizes(candidates_text, args.effective_batch_size)

    preload = device.type == "cuda" and not args.no_preload_data
    train_data = TokenBatchDataset(
        args.data_dir / "train.bin",
        model_config.block_size,
        device,
        preload_to_device=preload,
    )

    print("ChibiGPT hardware benchmark")
    print(f"Device: {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(f"GPU: {props.name} | VRAM: {props.total_memory / 1024**3:.2f} GiB")
    print(f"Precision: {precision} | Dataset preloaded: {preload}")
    print(f"Model parameters: {count_parameters(model_config):,}")
    print(f"Context: {model_config.block_size} | Effective batch: {args.effective_batch_size}")
    print(
        f"Warmup: {args.warmup_steps} steps | Measurement: {args.benchmark_steps} steps "
        f"per candidate"
    )

    results: list[dict[str, Any]] = []
    for batch_size in candidates:
        accumulation = args.effective_batch_size // batch_size
        print(f"\nTesting micro-batch {batch_size} × accumulation {accumulation} ...")
        result = benchmark_candidate(
            model_config, train_data, device, precision, batch_size,
            args.effective_batch_size, args.warmup_steps, args.benchmark_steps,
            args.seed,
        )
        results.append(result)
        if result["status"] == "ok":
            memory = (
                f" | peak VRAM {result['peak_vram_allocated_gib']:.2f}/"
                f"{result['peak_vram_reserved_gib']:.2f} GiB"
                if device.type == "cuda" else ""
            )
            print(f"  {result['tokens_per_second']:,.0f} tokens/sec{memory}")
        else:
            print("  Out of memory; candidate skipped.")

    recommendation = select_recommendation(results, args.max_vram_fraction)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": precision,
        "model_config": str(args.model_config),
        "model_parameters": count_parameters(model_config),
        "block_size": model_config.block_size,
        "dataset_dir": str(args.data_dir),
        "dataset_preloaded_to_device": preload,
        "seed": args.seed,
        "optimizer": "AdamW",
        "learning_rate": TrainConfig.learning_rate,
        "weight_decay": TrainConfig.weight_decay,
        "gradient_clip_norm": TrainConfig.grad_clip,
        "effective_batch_size": args.effective_batch_size,
        "warmup_steps": args.warmup_steps,
        "benchmark_steps": args.benchmark_steps,
        "max_vram_fraction": args.max_vram_fraction,
        "results": results,
        "recommendation": recommendation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nResults")
    print("Micro-batch | Accumulation | Tokens/sec | Peak reserved VRAM")
    for item in results:
        if item["status"] == "ok":
            reserved = item["peak_vram_reserved_gib"]
            memory = f"{reserved:.2f} GiB" if reserved is not None else "n/a"
            print(
                f"{item['batch_size']:>11} | {item['gradient_accumulation_steps']:>12} | "
                f"{item['tokens_per_second']:>10,.0f} | {memory}"
            )
        else:
            print(
                f"{item['batch_size']:>11} | {item['gradient_accumulation_steps']:>12} | "
                "OOM"
            )

    if recommendation is None:
        print(
            "\nNo candidate met the configured VRAM budget. Try a smaller "
            "effective batch size or lower --max-vram-fraction only if you "
            "understand the memory risk."
        )
    else:
        print(
            "\nRecommended starting point: "
            f"--batch-size {recommendation['batch_size']} "
            f"--gradient-accumulation-steps "
            f"{recommendation['gradient_accumulation_steps']}"
        )
        print(
            "This is a throughput/VRAM recommendation, not an automatic "
            "learning-rate or model-quality optimizer."
        )
    print(f"JSON report: {args.output}")


if __name__ == "__main__":
    main()
