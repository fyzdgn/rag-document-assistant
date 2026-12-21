
import numpy as np
import pytest

from src.document_indexer import DocumentIndexer
from src.document_identity import generate_document_id
from src.multi_document_store import MultiDocumentStore


class FakeEmbeddingModel:

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1

        return np.tile(
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            (len(texts), 1)
        )


@pytest.fixture
def indexer(tmp_path):
    store = MultiDocumentStore(
        db_path=str(tmp_path / "chroma")
    )

    indexer = DocumentIndexer(store)
    indexer.embedding_model = FakeEmbeddingModel()

    return indexer


def test_new_document_indexing(indexer, tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Cloud computing provides virtual servers.")

    result = indexer.index_file(str(file))

    assert result["status"] == "indexed"
    assert result["embedded_chunks"] == 1
    assert indexer.store.count() == 1


def test_unchanged_document_skips_embedding(indexer, tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Cloud computing provides virtual servers.")

    indexer.index_file(str(file))
    result = indexer.index_file(str(file))

    assert result["status"] == "skipped"
    assert result["embedded_chunks"] == 0
    assert indexer.embedding_model.calls == 1
    assert indexer.store.count() == 1


def test_modified_document_is_reindexed(indexer, tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Cloud computing provides virtual servers.")

    indexer.index_file(str(file))

    file.write_text("Docker runs applications in containers.")

    result = indexer.index_file(str(file))

    assert result["status"] == "indexed"
    assert indexer.embedding_model.calls == 2
    assert indexer.store.count() == 1


def test_empty_document_is_rejected(indexer, tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("")

    with pytest.raises(ValueError, match="No extractable text"):
        indexer.index_file(str(file))

    assert indexer.store.count() == 0
    assert indexer.embedding_model.calls == 0


def test_empty_update_preserves_existing_index(indexer, tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Cloud computing provides virtual servers.")

    indexer.index_file(str(file))

    document_id = generate_document_id(str(file))

    original_ids = indexer.store.get_document_ids(document_id)

    file.write_text("")

    with pytest.raises(ValueError, match="No extractable text"):
        indexer.index_file(str(file))

    assert indexer.store.count() == 1
    assert indexer.store.get_document_ids(document_id) == original_ids
    assert indexer.embedding_model.calls == 1

    results = indexer.store.search(
        np.array([1.0, 0.0, 0.0]),
        document_id=document_id
    )

    assert results[0]["text"] == (
        "Cloud computing provides virtual servers."
    )
