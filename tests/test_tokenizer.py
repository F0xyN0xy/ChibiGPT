from pathlib import Path

from src.tokenizer import load_tokenizer, train_tokenizer


def test_train_and_reload_tokenizer(tmp_path: Path) -> None:
    corpus = tmp_path / "sample.txt"
    corpus.write_text(
        "The little model learns language from examples. " * 100,
        encoding="utf-8",
    )
    output = tmp_path / "tokenizer.json"
    tokenizer = train_tokenizer([corpus], output, vocab_size=300)
    loaded = load_tokenizer(output)
    encoded = loaded.encode("The model learns.")
    assert encoded.ids
    assert loaded.decode(encoded.ids) == "The model learns."
    assert tokenizer.get_vocab_size() <= 300
