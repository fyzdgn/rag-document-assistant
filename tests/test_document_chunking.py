
from src.document_chunking import chunk_documents


def test_metadata_preserved():
    documents = [
        {
            "text": "Docker runs applications in containers.",
            "source": "sample.pdf",
            "page": 2
        }
    ]

    chunks = chunk_documents(
        documents,
        chunk_size=3,
        overlap=1
    )

    assert len(chunks) > 0

    for chunk in chunks:
        assert chunk["source"] == "sample.pdf"
        assert chunk["page"] == 2


def test_unique_chunk_ids_across_pages():
    documents = [
        {
            "text": "Docker containers",
            "source": "sample.pdf",
            "page": 1
        },
        {
            "text": "Kubernetes orchestration",
            "source": "sample.pdf",
            "page": 2
        }
    ]

    chunks = chunk_documents(documents)

    ids = [chunk["chunk_id"] for chunk in chunks]

    assert ids == [0, 1]


def test_multiple_documents():
    documents = [
        {
            "text": "Cloud computing",
            "source": "aws.txt",
            "page": None
        },
        {
            "text": "Docker containers",
            "source": "sample.pdf",
            "page": 1
        }
    ]

    chunks = chunk_documents(documents)

    assert len(chunks) == 2
    assert chunks[0]["source"] == "aws.txt"
    assert chunks[1]["source"] == "sample.pdf"


def test_chunk_size_limit():
    documents = [
        {
            "text": "cloud " * 250,
            "source": "sample.txt",
            "page": None
        }
    ]

    chunks = chunk_documents(
        documents,
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) == 3

    assert all(
        len(chunk["text"].split()) <= 100
        for chunk in chunks
    )


def test_empty_documents():
    assert chunk_documents([]) == []
