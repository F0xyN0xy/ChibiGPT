"""End-to-end corpus preparation; tokenizer learns from training text only."""

import argparse
import re
from pathlib import Path

from src.dataset import encode_text_splits
from src.tokenizer import train_tokenizer


def split_text_at_boundary(text: str, validation_fraction: float) -> tuple[str, str]:
    """Split one work near the requested ratio without cutting a paragraph."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if not text.strip():
        raise ValueError("Cannot split empty text")

    target = int(len(text) * (1.0 - validation_fraction))
    # Prefer paragraph boundaries, then line boundaries, then word boundaries.
    patterns = (r"\n[ \t]*\n+", r"\n+", r"\s+")
    split_positions: list[int] = []
    for pattern in patterns:
        split_positions = [
            match.end() for match in re.finditer(pattern, text)
            if 0 < match.end() < len(text)
        ]
        if split_positions:
            break

    split_at = min(split_positions, key=lambda position: abs(position - target)) \
        if split_positions else target
    train_text, val_text = text[:split_at], text[split_at:]
    if not train_text.strip() or not val_text.strip():
        raise ValueError("Text is too small to create non-empty train/validation splits")
    return train_text, val_text


def split_files(
    files: list[Path], validation_fraction: float
) -> tuple[str, str]:
    """Split every source independently so validation covers every book."""
    train_parts: list[str] = []
    val_parts: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            train_part, val_part = split_text_at_boundary(text, validation_fraction)
        except ValueError as exc:
            raise ValueError(f"Could not split {path.name}: {exc}") from exc
        train_parts.append(train_part)
        val_parts.append(val_part)
    return "\n\n".join(train_parts), "\n\n".join(val_parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    args = parser.parse_args()

    files = sorted(args.input_dir.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files found in {args.input_dir}")

    try:
        train_text, val_text = split_files(files, args.validation_fraction)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    # Validation text is excluded from tokenizer training to prevent leakage.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.tokenizer.parent.mkdir(parents=True, exist_ok=True)
    train_source = args.output_dir / "_tokenizer_training_text.txt"
    train_source.write_text(train_text, encoding="utf-8")
    try:
        tokenizer = train_tokenizer([train_source], args.tokenizer, args.vocab_size)
    finally:
        train_source.unlink(missing_ok=True)

    metadata = encode_text_splits(train_text, val_text, tokenizer, args.output_dir)
    print("Corpus preparation complete.")
    print(f"Input files: {len(files)}")
    print(f"Validation split: {args.validation_fraction:.1%} from each source")
    print(f"Tokenizer vocabulary: {metadata['vocab_size']}")
    print(f"Training tokens: {metadata['train_tokens']:,}")
    print(f"Validation tokens: {metadata['val_tokens']:,}")
    print(f"Tokenizer saved to: {args.tokenizer}")
    print(f"Encoded data saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
