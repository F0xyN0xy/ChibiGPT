import json
from pathlib import Path

import pytest

from src.import_common_voice import (
    import_english_by_source,
    import_english_sentences,
)


def test_import_filters_english_and_writes_provenance(tmp_path: Path) -> None:
    source = tmp_path / "sample.tsv"
    source.write_text(
        "id\tsentence\tlang\tsource\tstyle\n"
        "1\tHello   there.\ten\tsentence-collector\tscripted\n"
        "2\tGuten Tag.\tde\twiki\tscripted\n"
        "3\t\ten\tself\tspontaneous\n"
        "4\tHow are you?\ten\tcovost2-xx_en\tspontaneous\n",
        encoding="utf-8",
    )
    output = tmp_path / "Common Voice English.txt"

    metadata = import_english_sentences(source, output)

    assert output.read_text(encoding="utf-8") == "Hello there.\nHow are you?\n"
    assert metadata["input_rows_scanned"] == 4
    assert metadata["english_sentences_written"] == 2
    assert metadata["styles"] == {"scripted": 1, "spontaneous": 1}
    saved = json.loads(output.with_suffix(".sources.json").read_text(encoding="utf-8"))
    assert saved["license"] == "CC0-1.0"
    assert saved["dataset_id"] == "cmj8ddapc02c8mb07l6wyr882"


def test_import_by_source_preserves_exact_labels_and_separates_rows(tmp_path: Path) -> None:
    source = tmp_path / "sample.tsv"
    source.write_text(
        "sentence\tlang\tsource\n"
        "A wiki sentence.\ten\twiki\n"
        "Another wiki sentence.\ten\twiki\n"
        "A collected sentence.\ten\tsentence-collector\n"
        "Nicht Englisch.\tde\twiki\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "separated"

    manifest = import_english_by_source(source, output_dir)

    assert manifest["english_sentences_written"] == 3
    assert set(manifest["source_files"]) == {"wiki", "sentence-collector"}
    wiki_file = output_dir / manifest["source_files"]["wiki"]["file"]
    collector_file = output_dir / manifest["source_files"]["sentence-collector"]["file"]
    assert wiki_file.read_text(encoding="utf-8") == (
        "A wiki sentence.\nAnother wiki sentence.\n"
    )
    assert collector_file.read_text(encoding="utf-8") == "A collected sentence.\n"
    saved = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert saved["source_files"]["wiki"]["sentences"] == 2
    assert saved["license"] == "CC0-1.0"


def test_import_rejects_missing_required_columns(tmp_path: Path) -> None:
    source = tmp_path / "bad.tsv"
    source.write_text("id\ttext\n1\tHello\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sentence.*lang"):
        import_english_sentences(source, tmp_path / "out.txt")


def test_import_rejects_no_english_rows(tmp_path: Path) -> None:
    source = tmp_path / "non_english.tsv"
    source.write_text(
        "sentence\tlang\nBonjour\tfr\nHallo\tde\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="No non-empty English"):
        import_english_sentences(source, tmp_path / "out.txt")

    assert not (tmp_path / "out.txt").exists()


def test_import_by_source_handles_more_labels_than_open_file_limit(tmp_path: Path) -> None:
    source = tmp_path / "many_sources.tsv"
    rows = ["sentence\tlang\tsource\n"]
    for index in range(140):
        rows.append(f"Sentence {index}.\ten\tsource-{index}\n")
    source.write_text("".join(rows), encoding="utf-8")

    manifest = import_english_by_source(source, tmp_path / "separated")

    assert len(manifest["source_files"]) == 140
    assert manifest["english_sentences_written"] == 140
