"""Import English rows from Mozilla Common Voice's text-only TSV export."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, OrderedDict
from datetime import date
from pathlib import Path
from typing import Any, TextIO


DATASET_NAME = "Mozilla Common Voice Text Language Identification dataset"
DATASET_URL = "https://mozilladatacollective.com/datasets/cmj8ddapc02c8mb07l6wyr882"
DATASET_ID = "cmj8ddapc02c8mb07l6wyr882"
DATASET_LICENSE = "CC0-1.0"


def _metadata_base(source: Path, row_count: int) -> dict[str, Any]:
    return {
        "dataset": DATASET_NAME,
        "dataset_id": DATASET_ID,
        "source_url": DATASET_URL,
        "license": DATASET_LICENSE,
        "accessed_date": date.today().isoformat(),
        "input_file": source.name,
        "language_filter": "en",
        "input_rows_scanned": row_count,
        "notes": [
            "The source dataset contains validated text rows from Common Voice scripted (v23) and spontaneous (v1) projects.",
            "Only rows whose lang field is exactly 'en' were imported.",
            "The source dataset is CC0-1.0; retain this provenance record with the derived text.",
            "The TSV source label is provenance metadata, not an independent license verification for every upstream work.",
        ],
    }


def _source_filename(source_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", source_name.casefold()).strip("-")
    slug = slug[:64].strip("-") or "unknown"
    # A short stable digest prevents distinct labels collapsing to one filename.
    import hashlib

    digest = hashlib.sha256(source_name.encode("utf-8")).hexdigest()[:10]
    return f"source-{slug}-{digest}.txt"


def import_english_sentences(
    input_tsv: str | Path,
    output_txt: str | Path,
    metadata_json: str | Path | None = None,
) -> dict[str, Any]:
    """Filter English rows into a UTF-8 line-oriented text corpus."""
    source = Path(input_tsv)
    output = Path(output_txt)
    if not source.is_file():
        raise FileNotFoundError(f"Input TSV not found: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = (
        Path(metadata_json) if metadata_json is not None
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
                if (row.get("lang") or "").strip().lower() != "en":
                    continue
                sentence = " ".join((row.get("sentence") or "").split())
                if not sentence:
                    continue
                output_file.write(sentence + "\n")
                written_count += 1
                styles[(row.get("style") or "unknown").strip() or "unknown"] += 1
                sources[(row.get("source") or "unknown").strip() or "unknown"] += 1

    if not written_count:
        output.unlink(missing_ok=True)
        raise ValueError("No non-empty English sentences were found in the TSV")

    metadata = _metadata_base(source, row_count)
    metadata.update({
        "output_file": output.name,
        "english_sentences_written": written_count,
        "styles": dict(sorted(styles.items())),
        "reported_sentence_sources": dict(sorted(sources.items())),
    })
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def import_english_by_source(
    input_tsv: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    """Write one English text file per exact TSV source label and a manifest."""
    source = Path(input_tsv)
    output = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Input TSV not found: {source}")
    output.mkdir(parents=True, exist_ok=True)

    row_count = 0
    styles: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    source_files: dict[str, str] = {}
    handles: OrderedDict[str, TextIO] = OrderedDict()
    max_open_files = 128
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.DictReader(input_file, delimiter="\t")
            required = {"sentence", "lang"}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError(
                    "Input TSV must contain at least 'sentence' and 'lang' columns"
                )
            for row in reader:
                row_count += 1
                if (row.get("lang") or "").strip().lower() != "en":
                    continue
                sentence = " ".join((row.get("sentence") or "").split())
                if not sentence:
                    continue
                style = (row.get("style") or "unknown").strip() or "unknown"
                source_name = (row.get("source") or "unknown").strip() or "unknown"
                if source_name not in source_files:
                    filename = _source_filename(source_name)
                    source_files[source_name] = filename
                    (output / filename).write_text("", encoding="utf-8")
                handle = handles.pop(source_name, None)
                if handle is None:
                    handle = (output / source_files[source_name]).open(
                        "a", encoding="utf-8", newline="\n"
                    )
                handles[source_name] = handle
                if len(handles) > max_open_files:
                    _, oldest = handles.popitem(last=False)
                    oldest.close()
                handle.write(sentence + "\n")
                source_counts[source_name] += 1
                styles[style] += 1
    finally:
        for handle in handles.values():
            handle.close()

    total = sum(source_counts.values())
    if not total:
        for filename in source_files.values():
            (output / filename).unlink(missing_ok=True)
        raise ValueError("No non-empty English sentences were found in the TSV")

    manifest = _metadata_base(source, row_count)
    manifest.update({
        "english_sentences_written": total,
        "styles": dict(sorted(styles.items())),
        "source_files": {
            name: {
                "file": source_files[name],
                "sentences": count,
            }
            for name, count in sorted(source_counts.items())
        },
        "reported_sentence_sources": dict(sorted(source_counts.items())),
    })
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to mcv_text_lid.tsv")
    parser.add_argument(
        "--output", type=Path, default=Path("data/raw/Common Voice English.txt")
    )
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument(
        "--split-by-source", action="store_true",
        help="Write one file per exact source label instead of one flattened corpus.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("data/experiments/common_voice_by_source"),
        help="Directory used with --split-by-source.",
    )
    args = parser.parse_args()

    try:
        if args.split_by_source:
            metadata = import_english_by_source(args.input, args.output_dir)
            print("Common Voice source-separated import complete.")
            print(f"English sentences: {metadata['english_sentences_written']:,}")
            print(f"Distinct source labels: {len(metadata['source_files']):,}")
            print(f"Output directory: {args.output_dir}")
            print(f"Manifest: {args.output_dir / 'manifest.json'}")
        else:
            metadata = import_english_sentences(args.input, args.output, args.metadata)
            print("Common Voice import complete.")
            print(f"English sentences: {metadata['english_sentences_written']:,}")
            print(f"Output: {args.output}")
            print(f"Provenance: {args.metadata or args.output.with_suffix('.sources.json')}")
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
