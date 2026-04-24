"""
Embedding module — returns a callable embed(text: str) -> list[float].
"""
from __future__ import annotations
from typing import Callable
import os

from rag.core import config


def _openai_embedder(base_url: str | None = None, api_key: str | None = None) -> Callable[[str], list[float]]:
    import openai

    if not api_key:
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ASI_API_KEY")
    client = openai.OpenAI(
        api_key=api_key,
        **({"base_url": base_url} if base_url else {}),
    )

    def embed(text: str) -> list[float]:
        resp = client.embeddings.create(
            model=config.EMBEDDING_MODEL,
            input=text,
        )
        return resp.data[0].embedding

    return embed


def _local_embedder() -> Callable[[str], list[float]]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.EMBEDDING_MODEL or "intfloat/e5-large-v2")

    def embed(text: str) -> list[float]:
        return model.encode(text, normalize_embeddings=True).tolist()

    return embed


def get_embedder() -> Callable[[str], list[float]]:
    """Return an embed function matching the configured provider."""
    provider = config.EMBEDDING_PROVIDER.lower()
    if provider == "asi":
        return _openai_embedder(base_url="https://inference.asicloud.cudos.org/v1")
    elif provider == "mistral":
        return _openai_embedder(base_url="https://api.mistral.ai/v1", api_key=os.environ.get("MISTRAL_API_KEY"))
    elif provider == "local":
        return _local_embedder()
    else:  # default: openai
        return _openai_embedder()
