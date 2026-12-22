"""GraphRAG: entity co-occurrence graph, multi-hop expansion and communities.

The graph is built ONLY from chunks the current user may read, so entity links
from restricted documents can never influence (or leak into) their results.
"""
from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict

import networkx as nx

from .models import Chunk
from .text import STOPWORDS, split_sentences

# Capitalised phrases ("Project Atlas", "Priya Sharma") and acronyms/codes ("VPN", "SEC-7").
_ENTITY = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)(?:[ \t]+(?:of[ \t]+)?[A-Z0-9][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)*\b")
_GENERIC = {"however", "every", "each", "all", "no", "yes", "only", "new", "employee", "employees",
            "staff", "monday", "tuesday", "wednesday", "thursday", "friday", "january", "february",
            "march", "april", "june", "july", "august", "september", "october", "november",
            "december"}


def extract_entities(text: str) -> set[str]:
    entities: set[str] = set()
    for sentence in split_sentences(text):
        for match in _ENTITY.finditer(sentence):
            words = match.group().split()
            while words and words[0].lower() in STOPWORDS | _GENERIC:
                words = words[1:]
            if not words:
                continue
            # A lone capitalised word at a sentence start is usually not a name.
            if (len(words) == 1 and match.start() == 0 and not words[0].isupper()
                    and not any(c.isdigit() for c in words[0])):
                continue
            name = " ".join(words).lower()
            if len(name) > 1 and not name.isdigit():
                entities.add(name)
    return entities


class KnowledgeGraph:
    def __init__(self, chunks: list[Chunk]):
        self.graph = nx.Graph()
        self.mentions: dict[str, set[int]] = defaultdict(set)
        for index, chunk in enumerate(chunks):
            found = sorted(extract_entities(f"{chunk.title}.\n\n{chunk.text}"))
            for name in found:
                self.mentions[name].add(index)
                self.graph.add_node(name)
            for a, b in itertools.combinations(found, 2):
                weight = self.graph.get_edge_data(a, b, {}).get("weight", 0)
                self.graph.add_edge(a, b, weight=weight + 1)
        self.n_chunks = len(chunks)

    def match(self, query: str) -> list[str]:
        q = f" {re.sub(r'[^a-z0-9-]+', ' ', query.lower())} "
        return [name for name in self.graph if f" {name} " in q]

    def search(self, query: str, k: int, hops: int = 2) -> list[tuple[int, float]]:
        seeds = self.match(query)
        weights = {name: 1.0 for name in seeds}
        frontier = list(seeds)
        for hop in range(1, hops + 1):
            nxt = []
            for node in frontier:
                neighbours = sorted(self.graph[node].items(), key=lambda x: -x[1]["weight"])[:10]
                for other, _ in neighbours:
                    if other not in weights:
                        weights[other] = 0.4 ** hop
                        nxt.append(other)
            frontier = nxt
        scores: dict[int, float] = defaultdict(float)
        for name, weight in weights.items():
            rarity = math.log(1 + self.n_chunks / max(len(self.mentions[name]), 1))
            for index in self.mentions[name]:
                scores[index] += weight * rarity
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]

    def communities(self) -> list[list[str]]:
        if not self.graph:
            return []
        groups = nx.community.louvain_communities(self.graph, weight="weight", seed=42)
        return sorted((sorted(g) for g in groups if len(g) > 1), key=len, reverse=True)
