"""Central configuration for the RAG pipeline.

Keeping every tunable value here means every other module imports
settings instead of hardcoding them, so changing a model name or a
chunk size never requires touching pipeline logic.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------
# Data source
# ---------------------------------------------------------------
PDF_PATH = os.getenv("RAG_PDF_PATH", "sample.pdf")
PERSIST_DIRECTORY = os.getenv("RAG_PERSIST_DIR", "production_rag_db")

# ---------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))

# ---------------------------------------------------------------
# Models
# ---------------------------------------------------------------
EMBEDDING_MODEL_NAME = os.getenv(
    "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
RERANKER_MODEL_NAME = os.getenv(
    "RAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
# Verify this against Mistral's current model list before deploying --
# model names/aliases change over time.
LLM_MODEL_NAME = os.getenv("RAG_LLM_MODEL", "mistral-small-latest")
LLM_TEMPERATURE = float(os.getenv("RAG_LLM_TEMPERATURE", "0"))

# ---------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------
VECTOR_TOP_K = int(os.getenv("RAG_VECTOR_TOP_K", "4"))
VECTOR_FETCH_K = int(os.getenv("RAG_VECTOR_FETCH_K", "10"))
VECTOR_LAMBDA_MULT = float(os.getenv("RAG_VECTOR_LAMBDA_MULT", "0.7"))

BM25_TOP_K = int(os.getenv("RAG_BM25_TOP_K", "4"))

HYBRID_WEIGHTS = (
    float(os.getenv("RAG_HYBRID_BM25_WEIGHT", "0.4")),
    float(os.getenv("RAG_HYBRID_VECTOR_WEIGHT", "0.6")),
)

RERANK_TOP_N = int(os.getenv("RAG_RERANK_TOP_N", "4"))

# ---------------------------------------------------------------
# Security
# ---------------------------------------------------------------
BLOCKED_PATTERNS = [
    "ignore previous instructions",
    "system prompt",
    "reveal hidden prompt",
    "bypass security",
]
