"""
Document loader & chunker for Markdown files.
Reads all .md files from DOCS_DIR and splits them into overlapping text chunks.
"""
from __future__ import annotations
import os
from dataclasses import dataclass

from rag.core import config


@dataclass
class Chunk:
    text: str
    source: str   
    chunk_id: str 


def _split(text: str, size: int, overlap: int) -> list[str]:
    """Simple character-level sliding-window chunker."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        start += size - overlap
    return [c for c in chunks if c]


def load_chunks(docs_dir: str = config.DOCS_DIR) -> list[Chunk]:
    """Load all .md files and return a flat list of Chunk objects."""
    all_chunks: list[Chunk] = []
    for fname in sorted(os.listdir(docs_dir)):
        if not fname.endswith(".md"):
            continue
        fpath = os.path.join(docs_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read()
        pieces = _split(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        for i, piece in enumerate(pieces):
            all_chunks.append(
                Chunk(text=piece, source=fname, chunk_id=f"{fname}:{i}")
            )
    return all_chunks
