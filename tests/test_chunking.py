import pytest
from src.chunking import chunk_text


def test_basic_chunking():
    assert chunk_text("one two three four", 2) == [
        "one two", "three four"
    ]


def test_overlap():
    assert chunk_text(
        "one two three four five six", 3, 1
    ) == [
        "one two three",
        "three four five",
        "five six"
    ]


def test_empty_text():
    assert chunk_text("", 3) == []


def test_short_text():
    assert chunk_text("hello world", 5) == [
        "hello world"
    ]


@pytest.mark.parametrize(
    "size, overlap",
    [(0, 0), (3, 3), (3, -1), (-1, 0)]
)
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("hello world", size, overlap)