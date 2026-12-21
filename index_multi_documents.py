
from src.document_indexer import DocumentIndexer
from src.multi_document_store import MultiDocumentStore


store = MultiDocumentStore()
indexer = DocumentIndexer(store)

print("Multi-Document Indexer")
print("Records before indexing:", store.count())

print("\nIndexing AWS sample:")
print(indexer.index_file("data/raw/aws_intro.txt"))

while True:

    path = input(
        "\nEnter document path (or 'exit'): "
    ).strip()

    if path.lower() == "exit":
        break

    if not path:
        continue

    try:
        result = indexer.index_file(path)
        print(result)

    except Exception as error:
        print(f"Indexing failed: {error}")

print("\nTotal records:", store.count())

print("\nIndexed documents:")

for document in store.list_documents():
    print(
        document["source"],
        "| ID:",
        document["document_id"][:12]
    )
