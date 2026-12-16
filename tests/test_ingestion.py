
import pytest
from src.ingestion import load_document


def test_load_document(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Hello RAG!", encoding="utf-8")

    assert load_document(str(file)) == "Hello RAG!"


def test_missing_document(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_document(str(tmp_path / "missing.txt"))


def test_unicode_document(tmp_path):
    file = tmp_path / "unicode.txt"
    file.write_text("München, Türkiye", encoding="utf-8")

    assert load_document(str(file)) == "München, Türkiye"
