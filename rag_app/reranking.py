"""Step 9: Re-ranking.

WHY?
The retriever may return partially relevant chunks. A cross-encoder
scores each (query, chunk) pair directly, which is a more reliable
relevance signal than the initial retrieval score alone.
"""

from typing import List

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from . import config


def load_reranker(model_name: str = config.RERANKER_MODEL_NAME) -> CrossEncoder:
    return CrossEncoder(model_name)


def rerank_documents(
    reranker: CrossEncoder,
    query: str,
    docs: List[Document],
    top_n: int = config.RERANK_TOP_N,
) -> List[Document]:
    if not docs:
        return []
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)
    scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored_docs[:top_n]]
