
import numpy as np
import pytest

from src.multi_document_store import MultiDocumentStore


@pytest.fixture
def store(tmp_path):
    return MultiDocumentStore(
        db_path=str(tmp_path / "chroma")
    )


def make_chunks(
    document_id="doc_1",
    source="sample.pdf",
    count=3,
    content_hash="hash_v1",
    index_signature="pipeline_v1"
):
    return [
        {
            "text": f"Example chunk {i}",
            "document_id": document_id,
            "source": source,
            "content_hash": content_hash,
            "index_signature": index_signature,
            "chunk_id": i,
            "page": i + 1
        }
        for i in range(count)
    ]


def make_embeddings(count):
    return np.tile(
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        (count, 1)
    )


def test_insert_chunks(store):
    store.add_chunks(
        make_chunks(),
        make_embeddings(3)
    )

    assert store.count() == 3


def test_duplicate_prevention(store):
    chunks = make_chunks()
    embeddings = make_embeddings(3)

    store.add_chunks(chunks, embeddings)
    store.add_chunks(chunks, embeddings)

    assert store.count() == 3


def test_unchanged_document(store):
    store.add_chunks(
        make_chunks(),
        make_embeddings(3)
    )

    assert store.is_unchanged(
        "doc_1",
        "hash_v1",
        "pipeline_v1"
    )


def test_changed_content(store):
    store.add_chunks(
        make_chunks(),
        make_embeddings(3)
    )

    assert not store.is_unchanged(
        "doc_1",
        "hash_v2",
        "pipeline_v1"
    )


def test_changed_index_signature(store):
    store.add_chunks(
        make_chunks(),
        make_embeddings(3)
    )

    assert not store.is_unchanged(
        "doc_1",
        "hash_v1",
        "pipeline_v2"
    )


def test_stale_chunk_removal(store):
    store.add_chunks(
        make_chunks(count=5),
        make_embeddings(5)
    )

    removed = store.replace_document(
        "doc_1",
        make_chunks(
            count=2,
            content_hash="hash_v2"
        ),
        make_embeddings(2)
    )

    assert removed == 3
    assert store.count() == 2

    assert set(store.get_document_ids("doc_1")) == {
        "doc_1_0",
        "doc_1_1"
    }


def test_same_filename_different_documents(store):
    store.add_chunks(
        make_chunks(document_id="doc_1"),
        make_embeddings(3)
    )

    store.add_chunks(
        make_chunks(document_id="doc_2"),
        make_embeddings(3)
    )

    assert store.count() == 6
    assert len(store.list_documents()) == 2


def test_document_deletion_isolation(store):
    store.add_chunks(
        make_chunks(document_id="doc_1"),
        make_embeddings(3)
    )

    store.add_chunks(
        make_chunks(document_id="doc_2"),
        make_embeddings(3)
    )

    deleted = store.delete_document("doc_1")

    assert deleted == 3
    assert store.count() == 3
    assert store.get_document_ids("doc_1") == []
    assert len(store.get_document_ids("doc_2")) == 3


def test_search_metadata(store):
    store.add_chunks(
        make_chunks(count=1),
        make_embeddings(1)
    )

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=1
    )

    assert len(results) == 1
    assert results[0]["source"] == "sample.pdf"
    assert results[0]["page"] == 1
    assert results[0]["document_id"] == "doc_1"
    assert results[0]["chunk_id"] == 0
    assert results[0]["score"] == pytest.approx(1.0)


def test_metadata_filtering(store):
    store.add_chunks(
        make_chunks(document_id="doc_1"),
        make_embeddings(3)
    )

    store.add_chunks(
        make_chunks(document_id="doc_2"),
        make_embeddings(3)
    )

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=5,
        document_id="doc_2"
    )

    assert len(results) == 3

    assert all(
        result["document_id"] == "doc_2"
        for result in results
    )


def test_empty_store_search(store):
    results = store.search(
        np.array([1.0, 0.0, 0.0])
    )

    assert results == []


def test_invalid_embedding_count(store):
    with pytest.raises(ValueError):
        store.add_chunks(
            make_chunks(count=3),
            make_embeddings(2)
        )
