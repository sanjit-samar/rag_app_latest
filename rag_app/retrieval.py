"""Step 5: Hybrid search (BM25 keyword + vector semantic retrieval).

WHY?
Vector search is good for semantic meaning; BM25 is good for exact
keyword matches. EnsembleRetriever combines both via weighted
reciprocal-rank fusion, covering more query types than either alone.

NOTE: EnsembleRetriever and BM25Retriever live in `langchain.retrievers`
(not `langchain_community.retrievers`, which doesn't export them). If
you're on LangChain 1.0+, they may have moved to
`langchain_classic.retrievers` -- adjust the import below if it fails.
"""

from typing import List

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain.retrievers import BM25Retriever, EnsembleRetriever

from . import config


def build_hybrid_retriever(
    split_docs: List[Document],
    vector_store: VectorStore,
    vector_top_k: int = config.VECTOR_TOP_K,
    vector_fetch_k: int = config.VECTOR_FETCH_K,
    vector_lambda_mult: float = config.VECTOR_LAMBDA_MULT,
    bm25_top_k: int = config.BM25_TOP_K,
    weights: tuple = config.HYBRID_WEIGHTS,
) -> EnsembleRetriever:
    vector_retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": vector_top_k,
            "fetch_k": vector_fetch_k,
            "lambda_mult": vector_lambda_mult,
        },
    )

    bm25_retriever = BM25Retriever.from_documents(split_docs)
    bm25_retriever.k = bm25_top_k

    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=list(weights),
    )
