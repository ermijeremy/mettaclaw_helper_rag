"""
LLM completion module — returns a callable complete(prompt: str) -> str.
"""
from __future__ import annotations
from typing import Callable
import os

from rag.core import config


def _openai_completer(base_url: str | None = None, api_key: str | None = None) -> Callable[[str], str]:
    import openai

    if not api_key:
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ASI_API_KEY")
    client = openai.OpenAI(
        api_key=api_key,
        **({"base_url": base_url} if base_url else {}),
    )

    def complete(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        return resp.choices[0].message.content.strip()

    return complete


def get_completer() -> Callable[[str], str]:
    """Return a complete function matching the configured provider."""
    provider = config.LLM_PROVIDER.lower()
    if provider == "asi":
        return _openai_completer(base_url="https://inference.asicloud.cudos.org/v1")
    elif provider == "mistral":
        return _openai_completer(base_url="https://api.mistral.ai/v1", api_key=os.environ.get("MISTRAL_API_KEY"))
    else:  # default: openai
        return _openai_completer()
