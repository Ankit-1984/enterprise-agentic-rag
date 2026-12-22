"""The agentic loop: route -> retrieve -> rerank -> grade -> correct -> answer -> verify."""
from __future__ import annotations

import re
from collections import Counter

from .llm import ABSTAIN
from .models import Answer, Citation, Hit, Principal
from .text import keywords, tokenize
from .verify import verify

NO_ANSWER = "I could not find enough verified evidence in the documents you can access."
_OVERVIEW = re.compile(r"\b(main|key|overall|common)\s+(themes?|topics?|entities)\b|\boverview of\b", re.I)


class Agent:
    def __init__(self, retriever, reranker, llm, settings):
        self.retriever, self.reranker, self.llm, self.settings = retriever, reranker, llm, settings

    def ask(self, question: str, user: Principal) -> Answer:
        question = question.strip()
        trace: list[str] = []
        parts = self._decompose(question)
        if len(parts) > 1:
            trace.append(f"decomposed into {len(parts)} sub-questions")
        if _OVERVIEW.search(question):
            overview = self._overview(question, user, trace)
            if overview:
                return overview

        queries, pool, attempts = [question], {}, 0
        hits: list[Hit] = []
        coverage = 0.0
        for attempts in range(1, self.settings.max_retries + 2):
            query = queries[-1]
            searches = [query] + (parts if attempts == 1 and len(parts) > 1 else [])
            for q in searches:
                for hit in self.retriever.search(q, user, self.settings.candidates):
                    old = pool.get(hit.chunk.id)
                    if old is None or hit.score > old.score:
                        pool[hit.chunk.id] = hit
            hits = self._select(question, parts, list(pool.values()))
            coverage = self._coverage(question, hits)
            trace.append(f"attempt {attempts}: query={query!r} evidence_coverage={coverage:.2f}")
            if self._sufficient(question, hits, coverage) or attempts > self.settings.max_retries:
                break
            rewritten = self._rewrite(question, queries, hits)
            if not rewritten or rewritten in queries:
                break
            queries.append(rewritten)
            trace.append("self-correction: rewrote query")

        # Remote LLMs can judge paraphrased evidence; only the offline path gates on words.
        if not hits or (not self.llm.is_remote and coverage < self.settings.min_coverage):
            trace.append("abstained: weak evidence")
            return self._abstain(question, attempts, trace)
        return self._finish(question, hits, attempts, trace)

    # ---- steps ----
    def _sufficient(self, question, hits, coverage) -> bool:
        """Grade retrieved evidence: LLM judgement when available, else keyword coverage."""
        if not hits:
            return False
        if self.llm.is_remote:
            return self.llm.sufficient(question, [h.chunk.text for h in hits])
        return coverage >= self.settings.min_coverage

    def _finish(self, question, hits, attempts, trace) -> Answer:
        passages = [h.chunk.text for h in hits]
        judge = self.llm.supports if self.llm.is_remote else None
        for strict in (False, True):
            draft = self.llm.answer(question, passages, strict=strict)
            if not draft or ABSTAIN in draft:
                trace.append("model reported insufficient evidence")
                break
            result = verify(draft, passages, self.settings.min_support, judge)
            trace.append(f"citation check: {result.support:.0%} of claims supported")
            # Regenerate once if anything failed; after that keep only verified claims.
            if result.text and (result.support == 1.0 or strict):
                return Answer(question, result.text, self._citations(hits, result.cited), True,
                              False, round(result.support, 3), attempts, trace)
        return self._abstain(question, attempts, trace)

    def _abstain(self, question, attempts, trace) -> Answer:
        return Answer(question, NO_ANSWER, [], False, True, 0.0, attempts, trace)

    @staticmethod
    def _citations(hits, numbers) -> list[Citation]:
        return [Citation(n, hits[n - 1].chunk.id, hits[n - 1].chunk.title,
                         hits[n - 1].chunk.source, hits[n - 1].chunk.text[:240]) for n in numbers]

    @staticmethod
    def _decompose(question: str) -> list[str]:
        parts = re.split(r"\?\s+|;\s+|,?\s+and\s+(?=(?:what|who|how|when|where|which)\b)",
                         question, flags=re.I)
        return [p.strip(" ?") for p in parts if len(p.split()) >= 3]

    def _select(self, question: str, parts: list[str], pool: list[Hit]) -> list[Hit]:
        k = self.settings.top_k
        if len(parts) <= 1:
            return self.reranker.rerank(question, pool, k)
        # Guarantee each sub-question its best passage, then fill by overall relevance.
        chosen: dict[str, Hit] = {}
        for part in parts[:k]:
            for hit in self.reranker.rerank(part, pool, 1):
                chosen[hit.chunk.id] = hit
        for hit in self.reranker.rerank(question, pool, len(pool)):
            if len(chosen) >= k:
                break
            chosen.setdefault(hit.chunk.id, hit)
        return list(chosen.values())

    @staticmethod
    def _coverage(question: str, hits: list[Hit]) -> float:
        terms = keywords(question)
        if not terms:
            return 0.0
        found = set()
        for hit in hits:
            found |= keywords(f"{hit.chunk.title} {hit.chunk.text}")
        return len(terms & found) / len(terms)

    def _rewrite(self, question: str, tried: list[str], hits: list[Hit]) -> str:
        if self.llm.is_remote:
            return self.llm.rewrite(question, tried)
        # Offline: pseudo-relevance feedback from the best passage.
        base = " ".join(dict.fromkeys(tokenize(question)))
        if not hits:
            return base
        extra = [t for t in dict.fromkeys(tokenize(hits[0].chunk.title)) if t not in base.split()]
        return f"{base} {' '.join(extra[:4])}".strip()

    def _overview(self, question: str, user: Principal, trace: list[str]) -> Answer | None:
        """GraphRAG global search over entity communities the user is allowed to see."""
        view = self.retriever.view(user)
        groups = view.graph.communities()[:5]
        if not groups:
            return None
        hits: list[Hit] = []
        lines = []
        for group in groups:
            # Representative passage: the one mentioning most of this community.
            counts = Counter(i for name in group for i in view.graph.mentions[name])
            index = min(counts, key=lambda i: (-counts[i], i))
            chunk = view.chunks[index]
            number = next((n for n, h in enumerate(hits, 1) if h.chunk.id == chunk.id), 0)
            if not number:
                hits.append(Hit(chunk, 1.0, {"graph"}))
                number = len(hits)
            names = sorted(group, key=lambda n: -len(view.graph.mentions[n]))[:6]
            lines.append(f"Theme {len(lines) + 1} ({chunk.title}): {', '.join(names)} [{number}]")
        trace.append(f"global question: summarised {len(groups)} graph communities")
        if self.llm.is_remote:
            return self._finish(question, hits, 1, trace)
        # A structural listing of extracted entities, not verified prose claims.
        return Answer(question, "\n".join(lines), self._citations(hits, range(1, len(hits) + 1)),
                      False, False, 0.0, 1, trace)
