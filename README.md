# Knowledge-Prior Retrieval

A minimal RAG service that indexes the `knowledge-priors/` into **ChromaDB** and exposes two HTTP endpoints for external consumption.

## Prerequisites

All dependencies are already present in the project `requirements.txt`:

```
chromadb
openai
fastapi
uvicorn
python-dotenv
```

### Provider Keys

The embedding and completion clients pick up API keys from the root `.env`:

| Provider | Key used |
|---|---|
| `openai` | `OPENAI_API_KEY` |
| `asi` | `ASI_API_KEY` (ASICloud OpenAI-compatible endpoint) |
| `local` | *(no key needed — uses sentence-transformers)* |


## Quick Start

### 1 Ingest documents

```bash
python -m rag.scripts.ingest
```

### 2 Start the API server

```bash
python -m rag
```

The server starts on `http://0.0.0.0:8080` (override with `RAG_API_PORT`).

## API Reference

Interactive docs: `http://localhost:8080/docs`

### `POST /query`

Answer a specific question from the knowledge base.

**Request body**
```json
{
  "question": "What is MORK and how does it differ from DAS?",
  "top_k": 5
}
```

**Response**
```json
{
  "question": "What is MORK and how does it differ from DAS?",
  "answer": "MORK is the high-performance in-memory …",
  "sources": ["KB-01-hyperon-technical.md"]
}
```

---

### `GET /summary`

Return a structured summary of the entire knowledge base.  
Pass an optional `query` parameter to focus the summary on a specific topic.

**Examples**
```
GET /summary
GET /summary?query=tokenomics
```

**Response**
```json
{
  "query": null,
  "summary": "The knowledge base covers the following main topics …",
  "sources": ["GLOSSARY.md", "KB-01-hyperon-technical.md", "…"]
}
```

---

### `GET /health`

Returns `{"status": "ok", "chunks_in_store": <n>}` — useful for liveness probes.

## Using ASI Cloud Instead of OpenAI

```env
RAG_EMBEDDING_PROVIDER=asi
RAG_EMBEDDING_MODEL=the_model
RAG_LLM_PROVIDER=asi
RAG_LLM_MODEL=minimax/minimax-m2.7
ASI_API_KEY=your-key-here
```

## Using a Local Embedding Model

```env
RAG_EMBEDDING_PROVIDER=local
RAG_EMBEDDING_MODEL=intfloat/e5-large-v2
```

> Install: `pip install sentence-transformers`

---

## Architecture

```
knowledge-priors/*.md
        │
        ▼  loader.py (chunk)
   list[Chunk]
        │
        ▼  embedder.py (embed)
   ChromaDB  ◄──────────────────── vectorstore.py
        │
        │  on query
        ▼
   top-k chunks ──► engine.py ──► llm.py ──► answer / summary
                                    │
                              FastAPI api.py
                          POST /query  GET /summary
```
