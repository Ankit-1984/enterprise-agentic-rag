"""Settings, read from environment variables (all prefixed RAG_)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.getenv(f"RAG_{name}", default)


@dataclass
class Settings:
    db_path: str = field(default_factory=lambda: _env("DB_PATH", "rag.db"))
    secret_key: str = field(default_factory=lambda: _env("SECRET_KEY", ""))
    token_ttl_minutes: int = field(default_factory=lambda: int(_env("TOKEN_TTL_MINUTES", "60")))

    # LLM: offline | openai | anthropic | ollama
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "offline"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", ""))
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", ""))

    # Embeddings: hashing | sentence-transformers
    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "hashing"))
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    # Reranker: lexical | cross-encoder
    reranker: str = field(default_factory=lambda: _env("RERANKER", "lexical"))
    reranker_model: str = field(
        default_factory=lambda: _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))

    chunk_words: int = field(default_factory=lambda: int(_env("CHUNK_WORDS", "120")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "30")))
    candidates: int = field(default_factory=lambda: int(_env("CANDIDATES", "20")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    max_retries: int = field(default_factory=lambda: int(_env("MAX_RETRIES", "2")))
    # Fraction of question keywords that the retrieved evidence must cover.
    min_coverage: float = field(default_factory=lambda: float(_env("MIN_COVERAGE", "0.5")))
    # Fraction of a claim's keywords that its cited source must contain.
    min_support: float = field(default_factory=lambda: float(_env("MIN_SUPPORT", "0.6")))
