"""End-to-end corpus preparation; tokenizer learns from training text only."""

import argparse
import json
import re
from collections.abc import Mapping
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


def attach_source_metadata(
    metadata: Mapping[str, int | str],
    files: list[Path],
    common_voice_sources: dict[str, str],
    validation_fraction: float,
) -> dict[str, object]:
    """Add the selected corpus inputs to the encoded dataset metadata."""
    enriched: dict[str, object] = dict(metadata)
    enriched["source_files"] = [path.as_posix() for path in files]
    enriched["common_voice_source_files"] = {
        label: Path(path).as_posix()
        for label, path in common_voice_sources.items()
    }
    enriched["validation_fraction"] = validation_fraction
    return enriched


def select_input_files(input_dir: Path, include_files: list[str]) -> list[Path]:
    """Select exact raw text filenames, or all .txt files when no allowlist is given."""
    if not include_files:
        return sorted(input_dir.glob("*.txt"))

    selected: list[Path] = []
    seen: set[str] = set()
    for name in include_files:
        candidate = Path(name)
        if candidate.name != name or candidate.suffix.lower() != ".txt":
            raise ValueError(f"Expected a .txt filename without a directory: {name!r}")
        if name in seen:
            raise ValueError(f"Input filename was selected more than once: {name!r}")
        seen.add(name)
        path = input_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Selected input file not found: {path}")
        selected.append(path)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument(
        "--include-input-file", action="append", default=[],
        help="Exact .txt filename in input-dir; repeat to build an explicit corpus allowlist.",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument(
        "--common-voice-source-dir", type=Path, default=None,
        help="Directory created by import_common_voice --split-by-source.",
    )
    parser.add_argument(
        "--include-common-voice-source", action="append", default=[],
        help="Exact source label from manifest.json; repeat to include multiple labels.",
    )
    args = parser.parse_args()

    try:
        files = select_input_files(args.input_dir, args.include_input_file)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.include_common_voice_source and args.common_voice_source_dir is None:
        parser.error("--include-common-voice-source requires --common-voice-source-dir")
    selected_sources: list[str] = []
    selected_source_files: dict[str, str] = {}
    if args.common_voice_source_dir is not None:
        manifest_path = args.common_voice_source_dir / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Common Voice source manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_files = manifest.get("source_files", {})
        if not args.include_common_voice_source:
            raise SystemExit(
                "Specify at least one --include-common-voice-source label; "
                "source-separated files are never included implicitly."
            )
        for label in args.include_common_voice_source:
            if label in selected_source_files:
                raise SystemExit(f"Common Voice source label selected more than once: {label!r}")
            entry = source_files.get(label)
            if entry is None:
                raise SystemExit(f"Unknown Common Voice source label: {label!r}")
            source_path = args.common_voice_source_dir / entry["file"]
            if not source_path.is_file():
                raise SystemExit(f"Source file missing for {label!r}: {source_path}")
            files.append(source_path)
            selected_sources.append(label)
            selected_source_files[label] = str(source_path)
    files = sorted(files)
    if not args.include_input_file and (args.input_dir / "Common Voice English.txt").is_file():
        print(
            "WARNING: the flattened Common Voice English file is included by default. "
            "Use --include-input-file to build an explicit, source-reviewed corpus."
        )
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
    metadata = attach_source_metadata(
        metadata, files, selected_source_files, args.validation_fraction
    )
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("Corpus preparation complete.")
    print(f"Input files: {len(files)}")
    if selected_sources:
        print("Included Common Voice source labels: " + ", ".join(selected_sources))
    print(f"Validation split: {args.validation_fraction:.1%} from each source")
    print(f"Tokenizer vocabulary: {metadata['vocab_size']}")
    print(f"Training tokens: {metadata['train_tokens']:,}")
    print(f"Validation tokens: {metadata['val_tokens']:,}")
    print(f"Tokenizer saved to: {args.tokenizer}")
    print(f"Encoded data saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
