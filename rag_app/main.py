"""Entrypoint: wires every module together and runs the chat loop.

Run with:
    python -m rag_app.main

Step 13 (streaming) lives here: the chain is invoked with .stream()
and each token is printed as it arrives, instead of blocking on
.invoke() and printing the full answer at once.
"""

import sys

from . import config
from . import ingestion
from . import vector_store as vs
from . import retrieval
from . import memory
from . import security
from . import query_rewriting
from . import reranking
from . import citations
from . import chain as chain_module
from . import evaluation


def setup():
    """Run Steps 1-4, 5, 9, 6, 8, 12 once at startup and return the
    objects the chat loop needs on every turn."""

    print("⏳ Loading and indexing documents...")
    try:
        split_docs = ingestion.ingest(config.PDF_PATH)
    except (FileNotFoundError, ValueError) as e:
        print(f"❌ {e}")
        sys.exit(1)

    try:
        embedding_model = vs.build_embedding_model()
        vector_store = vs.get_vector_store(split_docs, embedding_model)
    except Exception as e:
        print(f"❌ Failed to initialize the vector store: {e}")
        sys.exit(1)

    hybrid_retriever = retrieval.build_hybrid_retriever(split_docs, vector_store)

    try:
        reranker = reranking.load_reranker()
    except Exception as e:
        print(f"❌ Failed to load the reranker model: {e}")
        sys.exit(1)

    chat_memory = memory.new_history()

    rewriter_llm = chain_module.build_llm(streaming=False)
    rewrite_chain = query_rewriting.build_rewrite_chain(rewriter_llm)

    main_llm = chain_module.build_llm(streaming=True)
    rag_chain = chain_module.build_rag_chain(main_llm)

    print("✅ Ready.\n")

    return {
        "hybrid_retriever": hybrid_retriever,
        "reranker": reranker,
        "chat_memory": chat_memory,
        "rewrite_chain": rewrite_chain,
        "rag_chain": rag_chain,
    }


def run_chat_loop(components: dict) -> None:
    hybrid_retriever = components["hybrid_retriever"]
    reranker = components["reranker"]
    chat_memory = components["chat_memory"]
    rewrite_chain = components["rewrite_chain"]
    rag_chain = components["rag_chain"]

    print("✅ Production Ready RAG System Started")
    print("🔥 Press 0 to Exit\n")

    while True:
        try:
            query = input("You : ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if query == "0":
            break
        if not query:
            continue

        # Step 7: security check
        if not security.is_safe_query(query):
            print("\nAI: Unsafe query detected.")
            continue

        # Step 8: query rewriting
        rewritten_query = query_rewriting.rewrite_query(rewrite_chain, query)
        print(f"\n🔍 Rewritten Query: {rewritten_query}")

        # Step 5: hybrid retrieval
        try:
            retrieved_docs = hybrid_retriever.invoke(rewritten_query)
        except Exception as e:
            print(f"\n❌ Retrieval failed: {e}")
            continue

        if not retrieved_docs:
            print("\nAI: No relevant documents found.")
            continue

        # Step 9: re-ranking
        reranked_docs = reranking.rerank_documents(reranker, rewritten_query, retrieved_docs)

        # Step 10: context formatting
        context = citations.format_context(reranked_docs)

        # Step 6: memory fetch
        history_text = memory.format_history(chat_memory)

        # Step 12 + 13: invoke chain with real streaming
        print("\nAI: ", end="", flush=True)
        response_chunks = []
        try:
            for token in rag_chain.stream(
                {"history": history_text, "context": context, "question": query}
            ):
                print(token, end="", flush=True)
                response_chunks.append(token)
        except Exception as e:
            print(f"\n❌ Generation failed: {e}")
            continue

        response = "".join(response_chunks)
        print()

        # Step 6: save memory
        memory.save_turn(chat_memory, query, response)

        # Step 10: source display
        citations.print_sources(reranked_docs)

        # Step 14: evaluation
        evaluation.evaluate_response(query, response, reranked_docs)


def main():
    components = setup()
    run_chat_loop(components)


if __name__ == "__main__":
    main()
