"""Report raw-source and tokenizer-level composition of the current corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.prepare_data import split_text_at_boundary
from src.tokenizer import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument(
        "--common-voice-metadata",
        type=Path,
        default=Path("data/raw/Common Voice English.sources.json"),
    )
    parser.add_argument("--top-sources", type=int, default=15)
    args = parser.parse_args()

    if args.top_sources < 1:
        parser.error("--top-sources must be at least 1")
    if not args.tokenizer.is_file():
        raise SystemExit(f"Tokenizer not found: {args.tokenizer}")

    files = sorted(args.input_dir.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files found in {args.input_dir}")

    tokenizer = load_tokenizer(args.tokenizer)
    rows: list[dict[str, int | str]] = []

    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            train_text, val_text = split_text_at_boundary(text, 0.02)
        except ValueError as exc:
            raise SystemExit(f"Could not split {path.name}: {exc}") from exc

        rows.append({
            "file": path.name,
            "bytes": path.stat().st_size,
            "characters": len(text),
            "lines": len(text.splitlines()),
            "nonempty_lines": sum(bool(line.strip()) for line in text.splitlines()),
            "train_tokens": len(tokenizer.encode(train_text).ids),
            "validation_tokens": len(tokenizer.encode(val_text).ids),
        })

    total_bytes = sum(int(row["bytes"]) for row in rows)
    total_train_tokens = sum(int(row["train_tokens"]) for row in rows)
    total_val_tokens = sum(int(row["validation_tokens"]) for row in rows)

    print("CORPUS SOURCE BREAKDOWN")
    print(f"Files: {len(rows)}")
    print(f"Raw bytes: {total_bytes:,}")
    print(f"Per-file token totals (separately tokenized): "
          f"{total_train_tokens:,} train / {total_val_tokens:,} validation")
    print()
    print(
        f"{'Source':42} {'Raw %':>8} {'Train tokens':>14} "
        f"{'Train %':>9} {'Val tokens':>12}"
    )
    print("-" * 91)
    for row in sorted(rows, key=lambda item: int(item["train_tokens"]), reverse=True):
        raw_pct = 100 * int(row["bytes"]) / total_bytes if total_bytes else 0
        train_pct = (
            100 * int(row["train_tokens"]) / total_train_tokens
            if total_train_tokens else 0
        )
        print(
            f"{str(row['file'])[:42]:42} {raw_pct:7.2f}% "
            f"{int(row['train_tokens']):14,} {train_pct:8.2f}% "
            f"{int(row['validation_tokens']):12,}"
        )

    if args.common_voice_metadata.is_file():
        metadata = json.loads(
            args.common_voice_metadata.read_text(encoding="utf-8")
        )
        sentence_total = int(metadata.get("english_sentences_written", 0))
        print("\nCOMMON VOICE PROVENANCE")
        print(f"English sentences: {sentence_total:,}")
        print(f"License recorded by importer: {metadata.get('license', 'unknown')}")
        print("Styles:")
        for name, count in sorted(
            metadata.get("styles", {}).items(),
            key=lambda item: item[1],
            reverse=True,
        ):
            pct = 100 * count / sentence_total if sentence_total else 0
            print(f"  {name}: {count:,} ({pct:.2f}%)")

        sources = metadata.get("reported_sentence_sources", {})
        print(f"Distinct reported source labels: {len(sources):,}")
        print(f"Top {args.top_sources} reported source labels:")
        for name, count in sorted(
            sources.items(), key=lambda item: item[1], reverse=True
        )[:args.top_sources]:
            pct = 100 * count / sentence_total if sentence_total else 0
            print(f"  {count:>9,} ({pct:6.2f}%)  {name}")

    print(
        "\nNote: each file is tokenized separately for attribution, so per-file "
        "token totals can differ slightly from the combined train.bin/val.bin "
        "totals because BPE tokenization can merge across file separators."
    )


if __name__ == "__main__":
    main()
