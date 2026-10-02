"""Step 11: Prompt engineering.

WHY?
A strong, constrained system prompt reduces hallucination and keeps
the model grounded in the retrieved context rather than its own
prior knowledge.
"""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_INSTRUCTIONS = """You are a helpful AI assistant.

Use ONLY the provided context to answer.

Rules:
- Do not make assumptions
- Do not hallucinate
- If the answer is unavailable, say:
  "I could not find the answer in the provided documents."

Always provide source references if available."""

HUMAN_TEMPLATE = """Conversation History:
{history}

Context:
{context}

Question:
{question}"""

MAIN_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTIONS),
        ("human", HUMAN_TEMPLATE),
    ]
)
