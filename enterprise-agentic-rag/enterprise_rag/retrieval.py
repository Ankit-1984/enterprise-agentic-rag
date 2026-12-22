"""Permission-aware hybrid retrieval: BM25 + vector + graph, fused with RRF."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .graph import KnowledgeGraph
from .models import Chunk, Hit, Principal
from .security import can_read


@dataclass
class View:
    """Everything one permission set can see."""
    chunks: list[Chunk]
    vectors: np.ndarray
    bm25: BM25
    graph: KnowledgeGraph


class HybridRetriever:
    RRF_K = 60

    def __init__(self, store, embedder, cache_size: int = 32):
        self.store, self.embedder = store, embedder
        self._views: OrderedDict = OrderedDict()
        self._cache_size = cache_size

    def view(self, user: Principal) -> View:
        # Filtering happens BEFORE indexing: forbidden text is never scored.
        key = (self.store.version(), user.is_admin, user.roles, user.clearance)
        with self.store.lock:
            if key not in self._views:
                chunks, vectors = self.store.all_chunks()
                keep = [i for i, c in enumerate(chunks) if can_read(user, c)]
                visible = [chunks[i] for i in keep]
                self._views[key] = View(
                    visible, vectors[keep] if keep else np.zeros((0, 0), np.float32),
                    BM25([f"{c.title}. {c.text}" for c in visible]), KnowledgeGraph(visible))
                while len(self._views) > self._cache_size:
                    self._views.popitem(last=False)
            self._views.move_to_end(key)
            return self._views[key]

    def search(self, query: str, user: Principal, k: int, use_graph: bool = True,
               use_vector: bool = True, use_bm25: bool = True) -> list[Hit]:
        view = self.view(user)
        if not view.chunks:
            return []
        rankings: dict[str, tuple[float, list[int]]] = {}
        if use_bm25:
            rankings["bm25"] = (1.0, [i for i, _ in view.bm25.search(query, k)])
        if use_vector:
            sims = view.vectors @ self.embedder.encode([query])[0]
            rankings["vector"] = (1.0, [int(i) for i in np.argsort(-sims)[:k] if sims[i] > 0.05])
        if use_graph:
            rankings["graph"] = (0.5, [i for i, _ in view.graph.search(query, k)])

        hits: dict[int, Hit] = {}
        for origin, (weight, ranking) in rankings.items():
            for rank, index in enumerate(ranking):
                hit = hits.setdefault(index, Hit(view.chunks[index], 0.0))
                hit.score += weight / (self.RRF_K + rank + 1)
                hit.origins.add(origin)
        return sorted(hits.values(), key=lambda h: (-h.score, h.chunk.id))[:k]
