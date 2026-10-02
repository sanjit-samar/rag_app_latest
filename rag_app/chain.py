"""Step 12: Structured retrieval chain (LCEL).

WHY?
A declarative chain (prompt | llm | parser) is cleaner and easier to
extend (add tools, branch, add fallbacks) than manual orchestration.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_mistralai import ChatMistralAI

from . import config
from .prompts import MAIN_PROMPT


def build_llm(
    model_name: str = config.LLM_MODEL_NAME,
    temperature: float = config.LLM_TEMPERATURE,
    streaming: bool = True,
) -> ChatMistralAI:
    return ChatMistralAI(
        model=model_name, temperature=temperature, streaming=streaming
    )


def build_rag_chain(llm: ChatMistralAI) -> Runnable:
    return MAIN_PROMPT | llm | StrOutputParser()
