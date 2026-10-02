"""Production RAG pipeline package.

Modules map directly to the pipeline's design steps:

    1-3  ingestion.py         Document loading, chunking, metadata
    4    vector_store.py      Embeddings + Chroma persistence
    5    retrieval.py         Hybrid (BM25 + vector) retriever
    6    memory.py            Conversation history
    7    security.py          Basic query safety checks
    8    query_rewriting.py   Standalone-query rewriting
    9    reranking.py         Cross-encoder re-ranking
    10   citations.py         Context formatting + source display
    11   prompts.py           System/human prompt templates
    12   chain.py             LCEL chain assembly
    14   evaluation.py        Simple evaluation/logging hook

    13 (streaming) and the orchestration loop live in main.py.
"""

__version__ = "1.0.0"
