# Production RAG Pipeline

A modular retrieval-augmented generation pipeline: hybrid (BM25 +
vector) retrieval, cross-encoder re-ranking, conversation memory,
basic query-safety checks, query rewriting, and streamed answers with
source citations.

# | Step | Component                    | Purpose                   |
# | ---- | ----------------------------- | -------------------------|
# | 1    | Document Loading             | Load PDFs, docs           |
# | 2    | Document Chunking            | Split large docs          |
# | 3    | Metadata Support             | Add source/chunk metadata |
# | 4    | Embedding Caching            | Create/store embeddings   |
# | 5    | Hybrid Search                | BM25 + Vector retrieval   |
# | 6    | Conversation Memory          | Store chat history        |
# | 7    | Security / Prompt Protection | Validate query            |
# | 8    | Query Rewriting              | Improve retrieval query   |
# | 9    | Re-ranking                   | Improve retrieved results |
# | 10   | Source Citations             | Format retrieved chunks   |
# | 11   | Better Prompt Engineering    | Create prompt             |
# | 12   | Structured Retrieval Chain   | LCEL chain                |
# | 13   | Streaming Responses          | Stream answer             |
# | 14   | Evaluation Hooks             | Logging / metrics         |

## Project layout

```
rag_app/
├── rag_app/
│   ├── __init__.py
│   ├── config.py            # all tunables (env-driven)
│   ├── ingestion.py         # Steps 1-3: load, chunk, tag metadata
│   ├── vector_store.py      # Step 4: embeddings + Chroma
│   ├── retrieval.py         # Step 5: hybrid BM25 + vector retriever
│   ├── memory.py            # Step 6: conversation history
│   ├── security.py          # Step 7: query safety checks
│   ├── query_rewriting.py   # Step 8: standalone-query rewriting
│   ├── reranking.py         # Step 9: cross-encoder re-ranking
│   ├── citations.py         # Step 10: context formatting + sources
│   ├── prompts.py           # Step 11: prompt templates
│   ├── chain.py             # Step 12: LCEL chain assembly
│   ├── evaluation.py        # Step 14: logging/eval hook
│   └── main.py              # Step 13 + orchestration: chat loop
├── requirements.txt
├── .env.example
└── README.md
```

## Setup (VS Code)

1. Open this folder in VS Code.
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate    # Windows: .venv\Scripts\activate
   ```
   In VS Code, select this interpreter via
   `Python: Select Interpreter` (Ctrl/Cmd+Shift+P) so linting and
   debugging use it too.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and add your Mistral API key:
   ```bash
   cp .env.example .env
   ```
5. Place the PDF you want to query as `sample.pdf` in this folder
   (or set `RAG_PDF_PATH` in `.env` to point elsewhere).

## Run

```bash
python -m rag_app.main
```

Type a question at the `You :` prompt; type `0` to exit.

## Notes / things to verify before deploying

- **Model name**: `RAG_LLM_MODEL` defaults to `mistral-small-latest`
  in `config.py` — confirm this against Mistral's current model
  catalog.
- **Re-embedding**: if you change `RAG_EMBEDDING_MODEL`, delete the
  `RAG_PERSIST_DIR` folder first; embeddings from different models
  aren't compatible within the same Chroma collection.
- **Security**: `security.py` is a plain keyword filter, not a real
  prompt-injection defense. Swap in a moderation/guardrail model for
  production traffic.
- **Evaluation**: `evaluation.py` just logs counts. Swap in Ragas,
  DeepEval, or TruLens when you want real quality metrics.
- **Imports**: `retrieval.py` imports `EnsembleRetriever` and
  `BM25Retriever` from `langchain.retrievers`. If you're on
  LangChain 1.0+, these may have moved to
  `langchain_classic.retrievers`.
