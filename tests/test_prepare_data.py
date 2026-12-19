from pathlib import Path

import pytest

from src.prepare_data import split_files, split_text_at_boundary


def test_split_text_prefers_paragraph_boundary() -> None:
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    train, validation = split_text_at_boundary(text, 0.34)
    assert train == "First paragraph.\n\nSecond paragraph.\n\n"
    assert validation == "Third paragraph."


def test_split_files_keeps_validation_from_every_source(tmp_path: Path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("A1 paragraph.\n\nA2 paragraph.\n\nA3 paragraph.", encoding="utf-8")
    second.write_text("B1 paragraph.\n\nB2 paragraph.\n\nB3 paragraph.", encoding="utf-8")

    train, validation = split_files([first, second], 0.34)

    assert "A1 paragraph." in train
    assert "B1 paragraph." in train
    assert "A3 paragraph." in validation
    assert "B3 paragraph." in validation


def test_split_rejects_invalid_fraction() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        split_text_at_boundary("Some text.", 1.0)


def test_split_rejects_tiny_or_empty_text() -> None:
    with pytest.raises(ValueError):
        split_text_at_boundary("", 0.1)
