"""Embedding back-ends. All return L2-normalised float32 matrices."""
from __future__ import annotations

import hashlib

import numpy as np

from .text import tokenize


class HashingEmbedder:
    """Dependency-free baseline: hashed words + character trigrams.

    It captures spelling variants, NOT meaning. Use sentence-transformers
    for real semantic search.
    """

    def __init__(self, dim: int = 768):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                self._add(out[row], "w:" + token, 1.0)
                padded = f"^{token}$"
                for i in range(len(padded) - 2):
                    self._add(out[row], "g:" + padded[i:i + 3], 0.3)
        return _normalise(out)

    def _add(self, vec: np.ndarray, feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        vec[value % self.dim] += weight if (value >> 63) else -weight


class SentenceTransformerEmbedder:
    def __init__(self, model: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("pip install -r requirements-ml.txt") from exc
        self.model = SentenceTransformer(model)
        self.name = model

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


def build_embedder(settings):
    if settings.embedding_provider == "hashing":
        return HashingEmbedder()
    if settings.embedding_provider == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embedding_model)
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")
