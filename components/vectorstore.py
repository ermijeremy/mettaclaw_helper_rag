"""
ChromaDB vector store wrapper.
Handles collection creation, upserting chunks, and similarity search.
"""
from __future__ import annotations
from typing import Callable

import chromadb
from chromadb.config import Settings

from rag.core import config
from rag.components.loader import Chunk


class VectorStore:
    def __init__(self, embed_fn: Callable[[str], list[float]]):
        self._embed = embed_fn
        self._client = chromadb.PersistentClient(
            path=config.CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self._col = self._client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def upsert(self, chunks: list[Chunk]) -> int:
        """Embed and upsert chunks; returns number of chunks added."""
        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        metas = [{"source": c.source} for c in chunks]
        embeddings = [self._embed(c.text) for c in chunks]
        self._col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
        return len(chunks)

    def count(self) -> int:
        return self._col.count()

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def query(self, text: str, top_k: int = config.TOP_K) -> list[dict]:
        """Return top_k most similar chunks as dicts with text, source, distance."""
        results = self._col.query(
            query_embeddings=[self._embed(text)],
            n_results=min(top_k, self._col.count() or 1),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({"text": doc, "source": meta.get("source", ""), "distance": dist})
        return hits

    def all_documents(self) -> list[dict]:
        """Return all stored documents (for summary building)."""
        result = self._col.get(include=["documents", "metadatas"])
        docs = []
        for doc, meta in zip(result["documents"], result["metadatas"]):
            docs.append({"text": doc, "source": meta.get("source", "")})
        return docs
