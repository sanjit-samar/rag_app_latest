"""Step 4: Embedding model + persistent vector store.

WHY?
Avoid recomputing embeddings on every run. In production you'd
typically back this with Redis or another cache; here we rely on
Chroma's own on-disk persistence -- if PERSIST_DIRECTORY already
exists, we load it instead of re-embedding everything.
"""

from typing import List

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from . import config


def build_embedding_model(
    model_name: str = config.EMBEDDING_MODEL_NAME,
) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=model_name)


def get_vector_store(
    split_docs: List[Document],
    embedding_model: HuggingFaceEmbeddings,
    persist_directory: str = config.PERSIST_DIRECTORY,
) -> Chroma:
    """Load an existing Chroma DB from disk, or build a new one.

    NOTE: if you change EMBEDDING_MODEL_NAME, delete the old
    persist_directory first -- embeddings from different models are
    not compatible with each other in the same collection.
    """
    import os

    if os.path.exists(persist_directory):
        return Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding_model,
        )

    return Chroma.from_documents(
        documents=split_docs,
        embedding=embedding_model,
        persist_directory=persist_directory,
    )
