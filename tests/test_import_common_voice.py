import json
from pathlib import Path

import pytest

from src.import_common_voice import import_english_sentences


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
