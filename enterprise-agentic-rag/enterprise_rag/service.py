"""Application facade used by the API, CLI, UI and tests."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .agent import Agent
from .chunking import chunk_text
from .config import Settings
from .embeddings import build_embedder
from .llm import build_llm
from .loaders import SUPPORTED, load_text
from .models import Answer, Principal
from .rerank import build_reranker
from .retrieval import HybridRetriever
from .security import LEVELS
from .store import Store


class RAGService:
    def __init__(self, settings: Settings | None = None, llm=None):
        self.settings = settings or Settings()
        self.store = Store(self.settings.db_path)
        self.embedder = build_embedder(self.settings)
        indexed = self.store.get_meta("embedder")
        if indexed and indexed != self.embedder.name:
            raise RuntimeError(f"Index was built with '{indexed}' but '{self.embedder.name}' is "
                               "configured. Use a new RAG_DB_PATH and re-ingest.")
        self.retriever = HybridRetriever(self.store, self.embedder)
        self.agent = Agent(self.retriever, build_reranker(self.settings),
                           llm or build_llm(self.settings), self.settings)

    def ingest_text(self, text: str, title: str, source: str, roles: list[str],
                    classification: str = "internal") -> tuple[str, int]:
        if classification not in LEVELS:
            raise ValueError(f"classification must be one of {sorted(LEVELS)}")
        roles = [r.strip() for r in roles if r.strip()]
        if not roles:
            raise ValueError("at least one role is required ('*' means any role)")
        chunks = chunk_text(text, self.settings.chunk_words, self.settings.chunk_overlap)
        if not chunks:
            raise ValueError(f"no text could be extracted from {source}")
        doc_id = hashlib.sha256(source.encode()).hexdigest()[:16]
        vectors = self.embedder.encode([f"{title}. {c}" for c in chunks])
        self.store.set_meta("embedder", self.embedder.name)
        self.store.upsert_document(doc_id, title, source, roles, LEVELS[classification],
                                   chunks, vectors)
        return doc_id, len(chunks)

    def ingest_file(self, path, roles, classification="internal", title=None, source=None):
        path = Path(path)
        title = title or path.stem.replace("_", " ").replace("-", " ").title()
        return self.ingest_text(load_text(path), title, source or path.name, roles, classification)

    def ingest_manifest(self, manifest_path) -> int:
        """Ingest a JSON list of {file, roles, classification, title?}."""
        import json
        manifest_path = Path(manifest_path)
        count = 0
        for entry in json.loads(manifest_path.read_text()):
            path = manifest_path.parent / entry["file"]
            if path.suffix.lower() in SUPPORTED:
                self.ingest_file(path, entry["roles"], entry.get("classification", "internal"),
                                 entry.get("title"), entry["file"])
                count += 1
        return count

    def ask(self, question: str, user: Principal) -> Answer:
        answer = self.agent.ask(question, user)
        self.store.audit(user.username, "ask", {
            "question": question, "abstained": answer.abstained,
            "sources": [c.chunk_id for c in answer.citations]})
        return answer
