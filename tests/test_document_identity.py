
from src.document_identity import (
    generate_document_id,
    calculate_content_hash
)


def test_document_id_is_deterministic(tmp_path):
    file = tmp_path / "example.txt"
    file.write_text("Cloud computing")

    assert generate_document_id(str(file)) == (
        generate_document_id(str(file))
    )


def test_same_filename_different_paths(tmp_path):
    first = tmp_path / "engineering" / "report.txt"
    second = tmp_path / "finance" / "report.txt"

    first.parent.mkdir()
    second.parent.mkdir()

    first.write_text("Same content")
    second.write_text("Same content")

    assert generate_document_id(str(first)) != (
        generate_document_id(str(second))
    )


def test_same_content_same_hash(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"

    first.write_text("Same content")
    second.write_text("Same content")

    assert calculate_content_hash(str(first)) == (
        calculate_content_hash(str(second))
    )


def test_content_change_updates_hash(tmp_path):
    file = tmp_path / "example.txt"

    file.write_text("Original content")
    old_hash = calculate_content_hash(str(file))

    file.write_text("Updated content")
    new_hash = calculate_content_hash(str(file))

    assert old_hash != new_hash


def test_content_change_preserves_document_id(tmp_path):
    file = tmp_path / "example.txt"

    file.write_text("Original content")
    old_id = generate_document_id(str(file))

    file.write_text("Updated content")
    new_id = generate_document_id(str(file))

    assert old_id == new_id


def test_hash_length(tmp_path):
    file = tmp_path / "example.txt"
    file.write_text("Test content")

    assert len(calculate_content_hash(str(file))) == 64
    assert len(generate_document_id(str(file))) == 64
