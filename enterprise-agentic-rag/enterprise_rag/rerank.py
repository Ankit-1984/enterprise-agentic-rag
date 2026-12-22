"""Second-stage reranking."""
from __future__ import annotations

from .models import Hit
from .text import keywords, split_sentences, tokenize


class LexicalReranker:
    """Query-term coverage, best-sentence coverage, phrase overlap and fusion score."""

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        terms = keywords(query)
        if not hits or not terms:
            return hits[:k]
        q_tokens = tokenize(query)
        bigrams = set(zip(q_tokens, q_tokens[1:]))
        top = max(h.score for h in hits) or 1.0
        scored = []
        for hit in hits:
            body = f"{hit.chunk.title}. {hit.chunk.text}"
            tokens = tokenize(body)
            coverage = len(terms & set(tokens)) / len(terms)
            sentence = max((len(terms & keywords(s)) / len(terms)
                            for s in split_sentences(hit.chunk.text)), default=0.0)
            phrase = len(bigrams & set(zip(tokens, tokens[1:]))) / len(bigrams) if bigrams else 0.0
            score = 0.4 * coverage + 0.3 * sentence + 0.15 * phrase + 0.15 * hit.score / top
            scored.append(Hit(hit.chunk, score, hit.origins))
        return sorted(scored, key=lambda h: (-h.score, h.chunk.id))[:k]


class CrossEncoderReranker:
    def __init__(self, model: str):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("pip install -r requirements-ml.txt") from exc
        self.model = CrossEncoder(model)

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.chunk.text) for h in hits])
        scored = [Hit(h.chunk, float(s), h.origins) for h, s in zip(hits, scores)]
        return sorted(scored, key=lambda h: -h.score)[:k]


def build_reranker(settings):
    if settings.reranker == "lexical":
        return LexicalReranker()
    if settings.reranker == "cross-encoder":
        return CrossEncoderReranker(settings.reranker_model)
    raise ValueError(f"Unknown reranker: {settings.reranker}")
