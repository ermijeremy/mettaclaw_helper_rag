from __future__ import annotations
from typing import Callable

from rag.core import config
from rag.components.vectorstore import VectorStore


_QA_PROMPT = """\
You are a knowledgeable assistant. Answer the question using ONLY the context below.
If the context does not contain enough information, say so honestly.

Context:
{context}

Question: {question}

Answer:"""

_SUMMARY_PROMPT = """\
You are a knowledgeable assistant. Based on the following knowledge-base excerpts, \
write a clear, structured summary of all the main topics covered.
{filter_note}

Knowledge base excerpts:
{context}

Summary:"""


class RAGEngine:
    def __init__(
        self,
        store: VectorStore,
        complete_fn: Callable[[str], str],
    ):
        self._store = store
        self._complete = complete_fn


    def answer(self, question: str, top_k: int = config.TOP_K) -> dict:
        """Retrieve relevant chunks and answer the question."""
        hits = self._store.query(question, top_k=top_k)
        context = self._build_context(hits)
        prompt = _QA_PROMPT.format(context=context, question=question)
        answer = self._complete(prompt)
        return {
            "question": question,
            "answer": answer,
            "sources": list({h["source"] for h in hits}),
        }

    def summarize(self, query: str | None = None, top_k: int = 20) -> dict:
        """
        Summarize the knowledge base.
        If query is provided, focus the summary on chunks relevant to that query;
        otherwise sample broadly from all stored documents.
        """
        if query:
            hits = self._store.query(query, top_k=top_k)
            filter_note = f'Focus your summary on topics related to: "{query}".'
        else:
            all_docs = self._store.all_documents()
            # Sample evenly across sources to keep the prompt manageable
            hits = self._sample_docs(all_docs, max_chunks=top_k)
            filter_note = ""

        context = self._build_context(hits)
        prompt = _SUMMARY_PROMPT.format(
            context=context, filter_note=filter_note
        )
        summary = self._complete(prompt)
        return {
            "query": query,
            "summary": summary,
            "sources": list({h["source"] for h in hits}),
        }

    @staticmethod
    def _build_context(hits: list[dict]) -> str:
        parts = []
        for i, h in enumerate(hits, 1):
            parts.append(f"[{i}] ({h['source']})\n{h['text']}")
        return "\n\n".join(parts)

    @staticmethod
    def _sample_docs(docs: list[dict], max_chunks: int) -> list[dict]:
        """Evenly sample up to max_chunks documents from the full collection."""
        if not docs:
            return []
        step = max(1, len(docs) // max_chunks)
        return docs[::step][:max_chunks]
