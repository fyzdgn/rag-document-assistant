
from tempfile import TemporaryDirectory

import numpy as np

from src.multi_document_store import MultiDocumentStore


def create_chunks(
    document_id,
    source,
    count,
    content_hash="version_1"
):
    return [
        {
            "text": f"Sample content {i}",
            "document_id": document_id,
            "source": source,
            "content_hash": content_hash,
            "index_signature": "demo_pipeline_v1",
            "page": i + 1,
            "chunk_id": i
        }
        for i in range(count)
    ]


def create_embeddings(count):
    rng = np.random.default_rng(42)

    return rng.random(
        (count, 384)
    ).astype(np.float32)


with TemporaryDirectory() as directory:

    store = MultiDocumentStore(db_path=directory)

    print("Document Lifecycle Demo")

    # 1. Insert first document

    store.add_chunks(
        create_chunks("doc_1", "example.pdf", 5),
        create_embeddings(5)
    )

    print("\nAfter first document:", store.count())

    # 2. Insert second document

    store.add_chunks(
        create_chunks("doc_2", "another.pdf", 2),
        create_embeddings(2)
    )

    print("After second document:", store.count())

    # 3. Replace first document

    removed = store.replace_document(
        "doc_1",
        create_chunks(
            "doc_1",
            "example.pdf",
            3,
            content_hash="version_2"
        ),
        create_embeddings(3)
    )

    print("\nStale chunks removed:", removed)
    print("After replacement:", store.count())

    # 4. List indexed documents

    print("\nIndexed documents:")

    for document in store.list_documents():
        print(
            document["document_id"],
            document["source"]
        )

    # 5. Delete first document

    deleted = store.delete_document("doc_1")

    print("\nDeleted chunks:", deleted)
    print("Remaining chunks:", store.count())

    print("\nRemaining documents:")

    for document in store.list_documents():
        print(document["source"])
