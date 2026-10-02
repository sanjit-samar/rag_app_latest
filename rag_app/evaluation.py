"""Step 14: Evaluation hooks.

WHY?
Production systems need evaluation. Frameworks like Ragas, DeepEval,
or TruLens can replace this simple logging hook when you're ready
for real metrics (faithfulness, answer relevance, context precision).
"""

from typing import List

from langchain_core.documents import Document


def evaluate_response(question: str, answer: str, docs: List[Document]) -> None:
    print("\n========== EVALUATION ==========")
    print(f"Question: {question}")
    print(f"Retrieved Chunks: {len(docs)}")
    print(f"Answer Length: {len(answer)}")
    print("================================")
