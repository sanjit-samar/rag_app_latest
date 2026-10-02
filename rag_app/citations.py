"""Step 10: Source citations.

WHY?
Users should be able to trace an answer back to its source file and
chunk for verification, so retrieved chunks are formatted with their
metadata before being handed to the LLM, and again for display.
"""

from typing import List

from langchain_core.documents import Document


def format_context(docs: List[Document]) -> str:
    """Render retrieved chunks (with source/chunk_id) for the LLM prompt."""
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        chunk_id = doc.metadata.get("chunk_id", "NA")
        formatted.append(
            f"SOURCE: {source}\nCHUNK_ID: {chunk_id}\n\nCONTENT:\n{doc.page_content}"
        )
    return "\n\n".join(formatted)


def print_sources(docs: List[Document]) -> None:
    """Print a human-readable list of the sources used for an answer."""
    print("\n📚 SOURCES USED:")
    for doc in docs:
        print(f"  Source File : {doc.metadata.get('source')}")
        print(f"  Chunk ID    : {doc.metadata.get('chunk_id')}\n")
