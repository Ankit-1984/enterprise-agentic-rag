"""Okapi BM25 over an in-memory inverted index."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .text import tokenize


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        for index, doc in enumerate(documents):
            counts = Counter(tokenize(doc))
            self.lengths.append(sum(counts.values()))
            for term, freq in counts.items():
                self.postings[term].append((index, freq))
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0

    def idf(self, term: str) -> float:
        n, df = len(self.lengths), len(self.postings.get(term, ()))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for index, freq in self.postings.get(term, ()):
                norm = 1 - self.b + self.b * self.lengths[index] / (self.avg_len or 1)
                scores[index] += idf * freq * (self.k1 + 1) / (freq + self.k1 * norm)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
