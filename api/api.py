"""
FastAPI application exposing two RAG endpoints:

  POST /query    — answer a specific question from the knowledge base
  GET  /summary  — return a summary of the knowledge base (optional focus query)
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rag.components.embedder import get_embedder
from rag.components.llm import get_completer
from rag.components.vectorstore import VectorStore
from rag.core.engine import RAGEngine
from rag.core import config

_engine: RAGEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    embed = get_embedder()
    store = VectorStore(embed_fn=embed)
    if store.count() == 0:
        raise RuntimeError(
            "ChromaDB collection is empty. Run `python -m rag.ingest` first."
        )
    complete = get_completer()
    _engine = RAGEngine(store=store, complete_fn=complete)
    yield
    _engine = None


app = FastAPI(
    title="Knowledge-Prior RAG API",
    description="Query or summarise the knowledge-prior documents via LLM-powered retrieval.",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = config.TOP_K

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]


class SummaryResponse(BaseModel):
    query: Optional[str]
    summary: str
    sources: list[str]


# Endpoints

@app.post("/query", response_model=QueryResponse, summary="Answer a question")
def query_endpoint(req: QueryRequest) -> QueryResponse:
    """
    Retrieve the most relevant chunks from the knowledge base and use the LLM
    to answer the provided question.
    """
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialised")
    result = _engine.answer(req.question, top_k=req.top_k)
    return QueryResponse(**result)


@app.get("/summary", response_model=SummaryResponse, summary="Summarise the knowledge base")
def summary_endpoint(query: Optional[str] = None) -> SummaryResponse:
    """
    Return a structured summary of everything in the knowledge base.
    Pass an optional `query` parameter to focus the summary on a specific topic.
    """
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialised")
    result = _engine.summarize(query=query)
    return SummaryResponse(**result)


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok", "chunks_in_store": _engine._store.count() if _engine else 0}
