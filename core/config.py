"""
RAG Configuration — all settings loaded from environment variables.
Override any value via .env or shell environment.
"""
import os
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))


DOCS_DIR: str = os.getenv(
    "RAG_DOCS_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "knowledge-priors")),
)
CHROMA_DIR: str = os.getenv(
    "RAG_CHROMA_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chroma_store")),
)
COLLECTION_NAME: str = os.getenv("RAG_COLLECTION", "knowledge_priors")

# Chunking
CHUNK_SIZE: int = int(os.getenv("RAG_CHUNK_SIZE", "800"))       # chars
CHUNK_OVERLAP: int = int(os.getenv("RAG_CHUNK_OVERLAP", "100")) # chars

# Embedding
# Provider: "openai" | "asi" | "local" | "mistral"
EMBEDDING_PROVIDER: str = os.getenv("RAG_EMBEDDING_PROVIDER", "openai")
EMBEDDING_MODEL: str = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")

# LLM completion
# Provider: "openai" | "asi" | "mistral"
LLM_PROVIDER: str = os.getenv("RAG_LLM_PROVIDER", "openai")
LLM_MODEL: str = os.getenv("RAG_LLM_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE: float = float(os.getenv("RAG_LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS: int = int(os.getenv("RAG_LLM_MAX_TOKENS", "2048"))

# Retrieval
TOP_K: int = int(os.getenv("RAG_TOP_K", "5"))

# API
API_HOST: str = os.getenv("RAG_API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("RAG_API_PORT", "8080"))
