
import pymupdf
import pytest

from src.document_loader import load_file


def test_load_txt(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Cloud computing", encoding="utf-8")

    results = load_file(str(file))

    assert len(results) == 1
    assert results[0]["text"] == "Cloud computing"
    assert results[0]["source"] == "sample.txt"
    assert results[0]["page"] is None


def test_load_pdf(tmp_path):
    file = tmp_path / "sample.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Docker containers")

        page = document.new_page()
        page.insert_text((72, 72), "Kubernetes orchestration")

        document.save(str(file))

    results = load_file(str(file))

    assert len(results) == 2
    assert results[0]["page"] == 1
    assert results[1]["page"] == 2
    assert "Docker" in results[0]["text"]
    assert "Kubernetes" in results[1]["text"]
    assert results[0]["source"] == "sample.pdf"


def test_empty_txt(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("")

    assert load_file(str(file)) == []


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_file(str(tmp_path / "missing.txt"))


def test_unsupported_format(tmp_path):
    file = tmp_path / "sample.csv"
    file.write_text("name,value")

    with pytest.raises(ValueError):
        load_file(str(file))
