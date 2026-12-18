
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
