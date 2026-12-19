"""Import the English rows from Mozilla Common Voice's text-only TSV export."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path


DATASET_NAME = "Mozilla Common Voice Text Language Identification dataset"
DATASET_URL = "https://mozilladatacollective.com/datasets/cmj8ddapc02c8mb07l6wyr882"
DATASET_ID = "cmj8ddapc02c8mb07l6wyr882"
DATASET_LICENSE = "CC0-1.0"


def import_english_sentences(
    input_tsv: str | Path,
    output_txt: str | Path,
    metadata_json: str | Path | None = None,
) -> dict[str, object]:
    """Filter validated English rows into a UTF-8 line-oriented text corpus."""
    source = Path(input_tsv)
    output = Path(output_txt)
    if not source.is_file():
        raise FileNotFoundError(f"Input TSV not found: {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = (
        Path(metadata_json)
        if metadata_json is not None
        else output.with_suffix(".sources.json")
    )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    row_count = 0
    written_count = 0
    styles: Counter[str] = Counter()
    sources: Counter[str] = Counter()

    with source.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file, delimiter="\t")
        required = {"sentence", "lang"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                "Input TSV must contain at least 'sentence' and 'lang' columns"
            )

        with output.open("w", encoding="utf-8", newline="\n") as output_file:
            for row in reader:
                row_count += 1
                language = (row.get("lang") or "").strip().lower()
                if language != "en":
                    continue
                sentence = " ".join((row.get("sentence") or "").split())
                if not sentence:
                    continue

                output_file.write(sentence + "\n")
                written_count += 1
                style = (row.get("style") or "unknown").strip() or "unknown"
                source_name = (row.get("source") or "unknown").strip() or "unknown"
                styles[style] += 1
                sources[source_name] += 1

    if written_count == 0:
        output.unlink(missing_ok=True)
        raise ValueError("No non-empty English sentences were found in the TSV")

    metadata: dict[str, object] = {
        "dataset": DATASET_NAME,
        "dataset_id": DATASET_ID,
        "source_url": DATASET_URL,
        "license": DATASET_LICENSE,
        "accessed_date": date.today().isoformat(),
        "input_file": source.name,
        "output_file": output.name,
        "language_filter": "en",
        "input_rows_scanned": row_count,
        "english_sentences_written": written_count,
        "styles": dict(sorted(styles.items())),
        "reported_sentence_sources": dict(sorted(sources.items())),
        "notes": [
            "The source dataset contains validated text rows from Common Voice scripted (v23) and spontaneous (v1) projects.",
            "Only rows whose lang field is exactly 'en' were imported.",
            "The source dataset is CC0-1.0; retain this provenance record with the derived text.",
        ],
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to mcv_text_lid.tsv")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/Common Voice English.txt"),
    )
    parser.add_argument("--metadata", type=Path, default=None)
    args = parser.parse_args()

    try:
        metadata = import_english_sentences(args.input, args.output, args.metadata)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print("Common Voice import complete.")
    print(f"English sentences: {metadata['english_sentences_written']:,}")
    print(f"Output: {args.output}")
    print(f"Provenance: {args.metadata or args.output.with_suffix('.sources.json')}")


if __name__ == "__main__":
    main()
