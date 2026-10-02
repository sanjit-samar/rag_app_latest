"""Steps 1-3: Document loading, chunking, and metadata support.

WHY?
Large documents cannot be embedded efficiently as a single blob, so
they're split into overlapping chunks that preserve context across
boundaries. Metadata is attached so later steps (citations, filtering)
can trace each chunk back to its source.
"""

import os
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


def load_documents(pdf_path: str = config.PDF_PATH) -> List[Document]:
    """Step 1: Load a PDF into LangChain Document objects (one per page)."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"Could not find '{pdf_path}'. Place the file there, or set "
            f"RAG_PDF_PATH to point at it."
        )
    loader = PyPDFLoader(pdf_path)
    return loader.load()


def chunk_documents(
    documents: List[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> List[Document]:
    """Step 2: Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    split_docs = splitter.split_documents(documents)
    if not split_docs:
        raise ValueError(
            "No chunks were produced. Is the PDF empty or scanned "
            "(image-only) with no extractable text?"
        )
    return split_docs


def attach_metadata(split_docs: List[Document], source: str) -> List[Document]:
    """Step 3: Tag each chunk with a stable chunk_id and its source file."""
    for idx, doc in enumerate(split_docs):
        doc.metadata["chunk_id"] = idx
        doc.metadata["source"] = source
    return split_docs


def ingest(pdf_path: str = config.PDF_PATH) -> List[Document]:
    """Convenience wrapper running Steps 1-3 in order."""
    documents = load_documents(pdf_path)
    split_docs = chunk_documents(documents)
    return attach_metadata(split_docs, source=pdf_path)
