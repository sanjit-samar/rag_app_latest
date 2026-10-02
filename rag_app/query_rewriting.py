"""Step 8: Query rewriting.

WHY?
Users often ask vague or context-dependent questions. Rewriting the
raw question into a clear, standalone search query improves
retrieval quality before it ever hits the retriever.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_mistralai import ChatMistralAI

REWRITE_PROMPT = ChatPromptTemplate.from_template(
    """Rewrite the user question into a clear standalone search query.

Question:
{question}
"""
)


def build_rewrite_chain(llm: ChatMistralAI) -> Runnable:
    return REWRITE_PROMPT | llm | StrOutputParser()


def rewrite_query(rewrite_chain: Runnable, question: str) -> str:
    """Rewrite a question, falling back to the original on any failure."""
    try:
        return rewrite_chain.invoke({"question": question})
    except Exception:
        return question
