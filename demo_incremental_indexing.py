
from pathlib import Path
from tempfile import TemporaryDirectory

from src.document_indexer import DocumentIndexer
from src.multi_document_store import MultiDocumentStore


with TemporaryDirectory() as temp_dir:

    root = Path(temp_dir)

    file = root / "example.txt"

    file.write_text(
        "Cloud computing provides scalable resources. " * 50,
        encoding="utf-8"
    )

    store = MultiDocumentStore(
        db_path=str(root / "chroma")
    )

    indexer = DocumentIndexer(store)

    print("\n--- FIRST INDEXING ---")
    print(indexer.index_file(str(file)))
    print("Total records:", store.count())

    print("\n--- SAME DOCUMENT ---")
    print(indexer.index_file(str(file)))
    print("Total records:", store.count())

    file.write_text(
        "Cloud computing provides scalable resources.",
        encoding="utf-8"
    )

    print("\n--- UPDATED DOCUMENT ---")
    print(indexer.index_file(str(file)))
    print("Total records:", store.count())

    print("\n--- UNCHANGED DOCUMENT ---")
    print(indexer.index_file(str(file)))
    print("Total records:", store.count())
