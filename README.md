
# RAG Document Assistant

A local Retrieval-Augmented Generation (RAG) system with semantic search, vector storage, cross-encoder reranking and systematic retrieval evaluation.

## Features

- Document ingestion and overlapping text chunking
- Semantic search using 384-dimensional embeddings
- Persistent vector storage with ChromaDB
- Cosine similarity and relevance filtering
- Cross-encoder reranking
- Local LLM integration with Ollama
- Context-based answer generation
- Retrieval performance evaluation

## Architecture

```mermaid
flowchart TD
    A[Documents] --> B[Chunking]
    B --> C[Embeddings]
    C --> D[(ChromaDB)]
    E[User Question] --> F[Query Embedding]
    F --> G[Vector Search]
    D --> G
    G --> H[Reranking]
    H --> I[Local LLM]
    E --> I
    I --> J[Answer and Sources]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python 3.12 |
| Embeddings | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Reranking | Cross-Encoder MiniLM |
| LLM | Qwen2.5 3B |
| Local Inference | Ollama |
| Testing | pytest |

## Initial Evaluation Results

| Metric | Before Reranking | After Reranking |
|---|---:|---:|
| Precision@2 | 50% | 50% |
| Recall@2 | 100% | 100% |
| Hit@2 | 100% | 100% |
| MRR@2 | 1.00 | 1.00 |

No-answer retrieval rejection rate: 66.67%.

The initial evaluation uses nine questions and five document chunks. These results are preliminary and do not establish general system accuracy. Reranking did not improve the measured metrics on this small dataset.

## Getting Started

Install Python 3.12 and Ollama.

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b
```

With the Ollama server running:

```bash
python index_documents.py
python demo_rag.py
```

Run evaluation and tests:

```bash
python evaluate_retrieval.py
python -m pytest -q
```

## Roadmap

- [x] Document ingestion
- [x] Text chunking
- [x] Vector embeddings
- [x] Cosine similarity
- [x] Semantic retrieval
- [x] Relevance filtering
- [x] Vector database
- [x] Cross-encoder reranking
- [x] Local LLM integration
- [x] Retrieval evaluation
- [ ] Generation evaluation
- [ ] Citation and grounding improvements
- [ ] Performance benchmarking
- [ ] Extended test coverage
- [ ] Streamlit interface
- [ ] CI pipeline

## Development Approach

Developed as a hands-on AI engineering portfolio project using AI-assisted pair programming, experimentation and evaluation. Documentation drafted with AI assistance.

## License

MIT


## Generation Evaluation

The project includes a generation evaluation framework
for measuring the reliability of locally generated answers.

### Evaluation Features

- Answer keyword matching with accepted aliases
- Citation extraction and validation
- Manual claim-level groundedness evaluation
- Retrieval-level and generation-level abstention
- Duplicate claim prevention
- Structured JSON evaluation reports

### Prompt Optimization Results

The original prompt was compared with an improved
few-shot prompt using the same Qwen2.5 3B model.

| Metric | Baseline | Improved |
|---|---:|---:|
| Keyword Match Rate | 100% | 100% |
| Mean Groundedness | 54.17% | 100% |
| Citation Coverage (answerable) | 0% | 100% |
| Clean Abstention Rate | 66.67% | 100% |
| Unsupported Claims | 6 | 0 |

The baseline groundedness score was manually corrected
to account for inconsistent claim annotations.

These preliminary results are based on a small
development dataset containing six questions and five
document chunks. They do not represent general model
performance.

### Run Generation Evaluation

```bash
python evaluate_generation.py
```

### Run Unit Tests

```bash
python -m pytest -v
```

Current test suite: 37 passing unit tests.


## PDF & Multi-Document Support

The RAG pipeline supports TXT and text-based PDF documents, including page-level metadata and cross-document question answering.

### Features

- Unified document loading for TXT and PDF files
- Page-aware document chunking
- SHA-256-based document identity and content hashing
- Incremental indexing of new and modified documents
- Duplicate prevention through deterministic chunk identifiers
- Automatic removal of stale chunks after document updates
- Document-level deletion and metadata filtering
- Protection against accidental index replacement with empty documents
- Cross-document answer generation with source citations
- Local inference using Qwen2.5 3B through Ollama

### Incremental Indexing

The indexing pipeline checks three properties before generating embeddings:

1. Document identity
2. Document content hash
3. Index configuration signature

Unchanged documents are skipped, avoiding unnecessary embedding computation. Modified documents are reindexed, and outdated chunks are removed.

### Multi-Document Usage

Create a synthetic sample PDF:

```bash
python create_sample_pdf.py
```

Index documents:

```bash
python index_multi_documents.py
```

Start the multi-document RAG assistant:

```bash
python demo_multi_rag.py
```

Demonstrate document lifecycle management:

```bash
python demo_document_management.py
```

### Testing

The project currently contains 70 passing automated tests covering document ingestion, chunking, document identity, PDF loading, generation evaluation, vector storage, metadata filtering and incremental indexing.

```bash
python -m pytest -v
```

### Generation Regression Results

| Metric | Result |
|---|---:|
| Keyword match rate | 100% |
| Mean manually evaluated groundedness | 100% |
| Citation validity | 100% |
| Correct abstention | 3/3 |
| Missing citations | 0 |

These results are based on a small six-question development dataset and should not be interpreted as general model accuracy.

### Known Limitations

- Scanned PDFs requiring OCR are not currently supported.
- Complex PDF layouts and character encoding may affect text extraction.
- The local language model remains sensitive to question phrasing and may occasionally abstain despite sufficient evidence.
- Document replacement is not fully transactional.
- Moving a document to another path creates a new document identity.
- Local vector databases are not encrypted.
- PyMuPDF dependency licensing requires further review before distribution.
- Larger independent evaluation datasets are needed to assess generalization.

Private documents and generated vector databases are excluded from version control.