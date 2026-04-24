"""
Ingestion script — load .md docs → chunk → embed → upsert into ChromaDB.

    python -m rag.ingest
"""
import sys
import time

from rag.core.config import DOCS_DIR, CHROMA_DIR, COLLECTION_NAME
from rag.components.loader import load_chunks
from rag.components.embedder import get_embedder
from rag.components.vectorstore import VectorStore


def ingest() -> None:
    print(f"[ingest] Loading documents from: {DOCS_DIR}")
    chunks = load_chunks()
    print(f"[ingest] {len(chunks)} chunks loaded")

    print(f"[ingest] Initialising embedder …")
    embed = get_embedder()

    store = VectorStore(embed_fn=embed)
    before = store.count()
    print(f"[ingest] Collection '{COLLECTION_NAME}' has {before} existing chunks")

    print("[ingest] Upserting chunks (this may take a while) …")
    t0 = time.time()
    added = store.upsert(chunks)
    elapsed = time.time() - t0

    after = store.count()
    print(f"[ingest] Done — {added} chunks upserted in {elapsed:.1f}s  |  total in store: {after}")
    print(f"[ingest] ChromaDB persisted at: {CHROMA_DIR}")


if __name__ == "__main__":
    ingest()
