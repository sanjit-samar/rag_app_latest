"""Step 6: Conversation memory.

WHY?
Makes the assistant stateful within a session -- it remembers
previous questions and answers. Uses ChatMessageHistory, the current
non-deprecated replacement for ConversationBufferMemory.
"""

from langchain_community.chat_message_histories import ChatMessageHistory


def new_history() -> ChatMessageHistory:
    return ChatMessageHistory()


def format_history(history: ChatMessageHistory) -> str:
    """Render stored messages as plain text for the prompt's {history} slot."""
    if not history.messages:
        return "(no previous conversation)"

    lines = []
    for msg in history.messages:
        role = "User" if msg.type == "human" else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


def save_turn(history: ChatMessageHistory, question: str, answer: str) -> None:
    history.add_user_message(question)
    history.add_ai_message(answer)
